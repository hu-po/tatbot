"""Job bookkeeping, with a fake generator.

Everything here is a **bookkeeping** test: no model runs, no image is drawn, no
GPU is touched. It proves the ledger survives crashes, resume, corruption,
duplicates and a second worker — not that any picture is any good.
"""
import json
import os
from pathlib import Path

import pytest
from batch import (  # noqa: E402
    BatchError,
    ConversionRefusedError,
    Job,
    JobBusyError,
    freeze_request,
    load_job,
    plan_items,
    replan,
)
from contracts import GenerationSettings  # noqa: E402

SETTINGS = GenerationSettings(model="test/model", model_revision="a" * 40, steps=2, width=128, height=128)
SUBJECTS = ["a heron", "a fern", "a koi"]


def make_request(count=6, budget=0, subjects=SUBJECTS, settings=SETTINGS, seed=17):
    return freeze_request(plan_items(subjects, count, seed=seed), settings=settings, seed=seed,
                          backend="endpoint", replacement_budget=budget)


class FakeGenerator:
    """Deterministic bytes per request, with scripted failures and repeats."""

    def __init__(self, *, fail=(), refuse=(), repeat=None, crash_after=None):
        self.calls = []
        self.fail = set(fail)
        self.refuse = set(refuse)
        self.repeat = repeat or {}
        self.crash_after = crash_after

    def generate(self, request):
        self.calls.append(request)
        if self.crash_after is not None and len(self.calls) > self.crash_after:
            raise KeyboardInterrupt("simulated crash")
        if request.subject in self.fail:
            raise TimeoutError("generator did not answer")
        body = self.repeat.get(request.subject, f"{request.subject}:{request.seed}")
        png = b"\x89PNG\r\n\x1a\n" + body.encode()
        return png, {"seed": request.seed, "prompt": request.prompt, "seconds": 0.5,
                     "model": request.settings.model, "model_revision": request.settings.model_revision}

    def convert(self, png, meta, item):
        if item.subject in self.refuse:
            raise ConversionRefusedError("the model drew nothing usable")
        name = f"{item.ordinal:04d}-{item.key}"
        return {"artifacts": {f"{name}.svg": f"<svg data='{item.key}'/>", f"{name}.png": png},
                "record": {"id": item.key, "png_sha256": meta["png_sha256"]}}


def run(root, request, fake, **kwargs):
    with Job.open(root, request) as job:
        return job.run(generate=fake.generate, convert=fake.convert, **kwargs)


# ---- identity -------------------------------------------------------------
def test_item_keys_and_seeds_do_not_move_when_the_pool_changes():
    before = {item.key: item.seed for item in plan_items(["a heron", "a fern"], 4, seed=3)}
    after = {item.key: item.seed for item in plan_items(["a heron", "a fern", "a koi"], 6, seed=3)}
    assert before and all(after[key] == seed for key, seed in before.items())


@pytest.mark.parametrize(("subject", "style", "field"), [
    ("a" * 121, "linework", "subject"),
    ("a heron", "s" * 161, "style"),
])
def test_batch_plan_refuses_overlong_text_before_freezing_the_job(tmp_path, subject, style, field):
    import batch
    from contracts import RequestError

    root = tmp_path / "job"
    with pytest.raises(RequestError, match=field):
        batch.main(["plan", str(root), "--subject", subject, "--style", style, "--count", "1"])
    assert not root.exists()


def test_reordering_the_item_list_leaves_the_job_identical():
    items = plan_items(SUBJECTS, 6, seed=17)
    a = freeze_request(items, settings=SETTINGS, seed=17, backend="endpoint")
    b = freeze_request(list(reversed(items)), settings=SETTINGS, seed=17, backend="endpoint")
    assert a["job_id"] == b["job_id"]


def test_changed_model_settings_make_a_different_job():
    base = make_request()
    assert replan(base, settings=SETTINGS)["job_id"] == base["job_id"]
    other = replan(base, settings=SETTINGS.pinned("b" * 40))
    assert other["job_id"] != base["job_id"]


def test_generation_cache_keys_bind_every_setting():
    items = plan_items(["a heron"], 1, seed=1)
    digest = items[0].request(SETTINGS).digest
    assert items[0].request(SETTINGS.pinned("b" * 40)).digest != digest
    assert items[0].request(GenerationSettings(**{**SETTINGS.as_json(), "steps": 3})).digest != digest


# ---- the run --------------------------------------------------------------
def test_a_clean_run_publishes_a_library_and_a_ledger(tmp_path):
    fake = FakeGenerator()
    status = run(tmp_path / "job", make_request(), fake)
    assert status["accepted"] == 6 and status["complete"] is True
    assert len(list((tmp_path / "job").glob("*.svg"))) == 6
    ledger = json.loads((tmp_path / "job/.job/ledger.json").read_text())
    assert {row["state"] for row in ledger["items"]} == {"accepted"}
    assert len(fake.calls) == 6


def test_retry_after_a_publish_error_leaves_no_abandoned_image(tmp_path, monkeypatch):
    root = tmp_path / "job"
    fake = FakeGenerator()
    request = make_request(count=1)
    replace = Path.replace

    def fail_png_publish(path, target):
        if target.parent == root and target.suffix == ".png":
            raise OSError("could not publish image")
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_png_publish)
        assert run(root, request, fake, max_attempts=1)["counts"]["failed"] == 1
    assert run(root, request, fake)["complete"]
    assert len(fake.calls) == 1
    assert sorted(path.suffix for path in root.iterdir() if path.is_file()) == [".png", ".svg"]


def test_resume_after_a_crash_keeps_completed_bytes_exactly(tmp_path):
    root = tmp_path / "job"
    request = make_request()
    crashing = FakeGenerator(crash_after=3)
    with pytest.raises(KeyboardInterrupt):
        run(root, request, crashing)
    done = sorted(root.glob("*.svg"))
    assert 0 < len(done) < 6
    before = {path.name: path.read_bytes() for path in done}

    resumed = FakeGenerator()
    status = run(root, request, resumed)
    assert status["accepted"] == 6
    after = {path.name: path.read_bytes() for path in root.glob("*.svg")}
    assert all(after[name] == data for name, data in before.items())
    # Completed work is not asked for a second time.
    assert len(resumed.calls) == 6 - len(before)


@pytest.mark.parametrize("damage", [None, "different-request", "changed-png"])
def test_resume_after_retaining_raster_before_ledger_save(tmp_path, monkeypatch, damage):
    root = tmp_path / "job"
    request = make_request(count=1)
    worker = FakeGenerator()
    with Job.open(root, request) as job:
        save = job._save_ledger

        def interrupt_generated_save():
            if job.counts()["generated"]:
                raise KeyboardInterrupt
            save()

        monkeypatch.setattr(job, "_save_ledger", interrupt_generated_save)
        with pytest.raises(KeyboardInterrupt):
            job.run(generate=worker.generate, convert=worker.convert)

    assert Job.peek(root).counts()["running"] == 1
    raw = next((root / ".job/raw").glob("*.png"))
    original = raw.read_bytes()
    if damage == "different-request":
        sidecar = raw.with_suffix(".json")
        meta = json.loads(sidecar.read_text())
        meta["request"]["seed"] += 1
        sidecar.write_text(json.dumps(meta))
    elif damage == "changed-png":
        raw.write_bytes(b"damaged")
    status = run(root, request, worker)
    assert status["complete"] and status["generation_seconds"] == 0.5
    assert next(root.glob("*.png")).read_bytes() == original
    assert len(worker.calls) == (1 if damage is None else 2)


def test_tracing_resumes_without_asking_the_generator_again(tmp_path):
    """A conversion failure must not cost another GPU request."""
    root = tmp_path / "job"
    request = make_request(count=3, subjects=["a heron"])

    class Flaky(FakeGenerator):
        def __init__(self):
            super().__init__()
            self.conversions = 0

        def convert(self, png, meta, item):
            self.conversions += 1
            if self.conversions <= 2:
                raise OSError("the tracer crashed")
            return super().convert(png, meta, item)

    flaky = Flaky()
    status = run(root, request, flaky, max_attempts=5)
    assert status["accepted"] == 3
    # Three images, five conversions: the retried rasters came off disk.
    assert len(flaky.calls) == 3 and flaky.conversions == 5


def test_a_corrupt_retained_raster_is_regenerated_not_accepted(tmp_path):
    root = tmp_path / "job"
    request = make_request(count=2, subjects=["a heron"])
    run(root, request, FakeGenerator())
    raw = next((root / ".job/raw").glob("*.png"))
    raw.write_bytes(b"\x89PNG\r\n\x1a\ntampered")

    fake = FakeGenerator()
    status = run(root, request, fake)
    assert status["accepted"] == 2
    assert len(fake.calls) == 1  # exactly the damaged one
    assert raw.read_bytes() != b"\x89PNG\r\n\x1a\ntampered"


@pytest.mark.parametrize("interrupt_retry", [False, True], ids=["failed", "interrupted"])
def test_resume_after_conversion_failure_does_not_publish_corrupt_cached_bytes(tmp_path, interrupt_retry):
    root = tmp_path / "job"
    request = make_request(count=1)

    def fail_conversion(png, meta, item):
        raise OSError("tracer unavailable")

    with Job.open(root, request) as job:
        status = job.run(generate=FakeGenerator().generate, convert=fail_conversion, max_attempts=1)
    assert status["counts"]["failed"] == 1

    if interrupt_retry:
        def interrupt_conversion(png, meta, item):
            raise KeyboardInterrupt

        with Job.open(root, request) as job, pytest.raises(KeyboardInterrupt):
            job.run(generate=FakeGenerator().generate, convert=interrupt_conversion)
        assert Job.peek(root).counts()["running"] == 1

    raw = next((root / ".job/raw").glob("*.png"))
    original = raw.read_bytes()
    raw.write_bytes(b"damaged between runs")

    resumed = FakeGenerator()
    assert run(root, request, resumed)["complete"]
    assert next(root.glob("*.png")).read_bytes() == original
    assert len(resumed.calls) == 1


def test_a_deleted_published_artifact_is_rebuilt(tmp_path):
    root = tmp_path / "job"
    request = make_request(count=2, subjects=["a heron"])
    run(root, request, FakeGenerator())
    victim = sorted(root.glob("*.svg"))[0]
    victim.unlink()
    fake = FakeGenerator()
    assert run(root, request, fake)["accepted"] == 2
    assert victim.is_file() and len(fake.calls) == 1


def test_a_refusal_is_terminal_and_counted_not_retried(tmp_path):
    fake = FakeGenerator(refuse={"a fern"})
    with Job.open(tmp_path / "job", make_request()) as job:
        job.run(generate=fake.generate, convert=fake.convert)
        report = job.report()
    assert report["accepted"] == 4 and report["refused"] == 2
    assert report["requested"] == 6
    assert not job.is_complete()


def test_transport_failures_are_retried_to_a_bound_then_recorded(tmp_path):
    fake = FakeGenerator(fail={"a fern"})
    with Job.open(tmp_path / "job", make_request()) as job:
        job.run(generate=fake.generate, convert=fake.convert, max_attempts=2)
        report = job.report()
    assert report["failed"] == 2 and report["accepted"] == 4
    assert sum(1 for call in fake.calls if call.subject == "a fern") == 4  # 2 items x 2 attempts


def test_identical_output_is_deduplicated_and_both_requests_are_kept(tmp_path):
    fake = FakeGenerator(repeat={"a heron": "same", "a fern": "same", "a koi": "same"})
    with Job.open(tmp_path / "job", make_request(count=3)) as job:
        job.run(generate=fake.generate, convert=fake.convert)
        report = job.report()
    assert report["accepted"] == 1 and report["duplicate"] == 2
    ledger = json.loads((tmp_path / "job/.job/ledger.json").read_text())
    assert sum(1 for row in ledger["items"] if row["duplicate_of"]) == 2
    assert len(list((tmp_path / "job").glob("*.svg"))) == 1


def test_a_replacement_budget_fills_a_refused_slot_without_adding_items(tmp_path):
    class Once(FakeGenerator):
        def convert(self, png, meta, item):
            # Only the first candidate for the slot is refused; its replacement
            # is a different seed and passes.
            if item.subject == "a fern" and not item.replaces:
                raise ConversionRefusedError("nothing usable")
            return FakeGenerator.convert(self, png, meta, item)

    fake = Once()
    with Job.open(tmp_path / "job", make_request(count=3, budget=3)) as job:
        job.run(generate=fake.generate, convert=fake.convert)
        report = job.report()
    assert report["requested"] == 3 and report["accepted"] == 3
    assert report["refused"] == 1 and report["candidates"] == 4
    assert job.is_complete()


def test_a_reopened_job_keeps_its_replacements(tmp_path):
    # Replacements live only in the ledger; reopening once dropped them, so a
    # finished job read as incomplete and its refused slot was never refilled.
    class Once(FakeGenerator):
        def convert(self, png, meta, item):
            if item.subject == "a fern" and not item.replaces:
                raise ConversionRefusedError("nothing usable")
            return FakeGenerator.convert(self, png, meta, item)

    root, request = tmp_path / "job", make_request(count=3, budget=3)
    run(root, request, Once())
    again = Once()
    with Job.open(root, request) as job:
        job.run(generate=again.generate, convert=again.convert)
        assert job.is_complete() and job.report()["candidates"] == 4
    assert again.calls == []


@pytest.mark.parametrize(("outcome", "options"), [
    ("refused", {"refuse": {"a fern"}}),
    ("duplicate", {"repeat": {"a heron": "same", "a fern": "same"}}),
    ("failed", {"fail": {"a fern"}}),
])
def test_resume_after_terminal_result_still_runs_its_replacement(tmp_path, monkeypatch, outcome, options):
    request = make_request(count=2, budget=1)
    first = FakeGenerator(**options)
    with Job.open(tmp_path, request) as job:
        save = job._save_ledger

        def save_then_interrupt():
            save()
            if job.entries["a-fern-001"].state == outcome:
                raise KeyboardInterrupt

        monkeypatch.setattr(job, "_save_ledger", save_then_interrupt)
        with pytest.raises(KeyboardInterrupt):
            job.run(generate=first.generate, convert=first.convert, max_attempts=1)

    resumed = FakeGenerator()
    status = run(tmp_path, request, resumed)
    assert status["complete"] and status["accepted"] == 2
    assert status["candidates"] == 3 and status["counts"][outcome] == 1
    assert len(resumed.calls) == 1 and resumed.calls[0].subject == "a fern"
    assert resumed.calls[0].seed != first.calls[-1].seed


def test_a_failed_slot_its_replacement_filled_is_not_retried_on_reopen(tmp_path):
    # Reopening retries a failed item, but not one whose slot a replacement
    # already filled: that asked the generator again and published a second
    # artwork for the slot.
    root, request = tmp_path / "job", make_request(count=3, budget=3)
    fern = next(item["seed"] for item in request["items"] if item["subject"] == "a fern")

    class FirstSeedTimesOut(FakeGenerator):
        def generate(self, request):
            if request.seed == fern:
                raise TimeoutError("generator did not answer")
            return FakeGenerator.generate(self, request)

    first = FirstSeedTimesOut()
    with Job.open(root, request) as job:
        job.run(generate=first.generate, convert=first.convert, max_attempts=2)
        assert job.is_complete() and job.report()["failed"] == 1
    again = FakeGenerator()
    with Job.open(root, request) as job:
        job.run(generate=again.generate, convert=again.convert)
        assert job.report()["accepted"] == 3
        assert [job.items[key].ordinal for key in job.accepted_keys()] == [0, 1, 2]
    assert again.calls == []


def test_a_failed_slot_whose_replacement_was_refused_is_retried_on_reopen(tmp_path):
    root, request = tmp_path / "job", make_request(count=3, budget=1)
    fern = next(item["seed"] for item in request["items"] if item["subject"] == "a fern")

    class TimeoutThenRefuse(FakeGenerator):
        def generate(self, request):
            if request.seed == fern:
                raise TimeoutError("generator did not answer")
            return FakeGenerator.generate(self, request)

        def convert(self, png, meta, item):
            if item.replaces:
                raise ConversionRefusedError("nothing usable")
            return FakeGenerator.convert(self, png, meta, item)

    first = TimeoutThenRefuse()
    with Job.open(root, request) as job:
        job.run(generate=first.generate, convert=first.convert, max_attempts=2)
        assert not job.is_complete()
    again = FakeGenerator()
    with Job.open(root, request) as job:
        job.run(generate=again.generate, convert=again.convert)
        assert job.is_complete()
    assert [call.seed for call in again.calls] == [fern]


def test_cancellation_stops_asking_and_leaves_a_resumable_ledger(tmp_path):
    root = tmp_path / "job"
    request = make_request()
    fake = FakeGenerator()
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 2

    with Job.open(root, request) as job:
        status = job.run(generate=fake.generate, convert=fake.convert, stop=stop)
    assert status["cancelled"] is True and status["accepted"] == 2
    assert not (root / "manifest.json").exists()
    assert run(root, request, FakeGenerator())["accepted"] == 6


def test_a_second_worker_gets_a_clear_busy_result(tmp_path):
    request = make_request()
    with Job.open(tmp_path / "job", request), pytest.raises(JobBusyError, match="another worker"):
        Job.open(tmp_path / "job", request).acquire()


def test_a_different_job_cannot_resume_in_an_occupied_directory(tmp_path):
    root = tmp_path / "job"
    run(root, make_request(count=2), FakeGenerator())
    with pytest.raises(Exception, match="resume the original"):
        Job.open(root, make_request(count=4))


def test_two_workers_cannot_freeze_different_jobs_in_the_same_directory(tmp_path, monkeypatch):
    import batch

    first, second = make_request(count=1), make_request(count=2)
    write_json = batch._atomic_write_json

    def write_while_another_worker_opens(path, document):
        if path.name == "request.json" and document == first:
            with pytest.raises(JobBusyError):
                Job.open(tmp_path, second)
        write_json(path, document)

    monkeypatch.setattr(batch, "_atomic_write_json", write_while_another_worker_opens)
    assert run(tmp_path, first, FakeGenerator())["complete"]
    assert load_job(tmp_path) == first


def test_a_failing_generator_records_failures_without_converting(tmp_path):
    """When generate raises on every item, each attempt fails without calling convert."""
    converted = []

    def fail(_request):
        raise RuntimeError("generator unavailable")

    with Job.open(tmp_path / "job", make_request(count=2)) as job:
        status = job.run(generate=fail, convert=lambda *args: converted.append(args) or {}, max_attempts=1)
    assert status["accepted"] == 0 and status["counts"]["failed"] == 2
    assert status["attempts"] == 2 and converted == []


def test_the_frozen_request_is_readable_for_resume(tmp_path):
    root = tmp_path / "job"
    request = make_request(count=2)
    run(root, request, FakeGenerator())
    assert load_job(root)["job_id"] == request["job_id"]


def test_resume_refuses_an_edited_subject_before_the_first_generation(tmp_path):
    request = make_request(count=1, subjects=["a heron"])
    Job.open(tmp_path, request)
    path = tmp_path / ".job/request.json"
    changed = json.loads(path.read_text())
    changed["items"][0]["subject"] = "a fern"
    path.write_text(json.dumps(changed))

    fake = FakeGenerator()
    with pytest.raises(BatchError, match="job ID"):
        run(tmp_path, request, fake)
    assert not fake.calls


def test_a_ledger_from_another_job_is_refused_without_leaving_the_job_locked(tmp_path):
    root = tmp_path / "job"
    request = make_request(count=2)
    run(root, request, FakeGenerator())
    ledger = json.loads((root / ".job/ledger.json").read_text())
    ledger["job_id"] = "0" * 64
    (root / ".job/ledger.json").write_text(json.dumps(ledger))
    refused = Job.open(root, request)
    with pytest.raises(BatchError, match="different job"):
        refused.acquire()
    ledger["job_id"] = request["job_id"]
    (root / ".job/ledger.json").write_text(json.dumps(ledger))
    with Job.open(root, request) as retry:
        assert retry.is_complete()


def test_artifacts_never_escape_the_job_directory(tmp_path):
    def escape(png, meta, item):
        return {"artifacts": {"../escaped.svg": "<svg/>"}, "record": {}}

    with Job.open(tmp_path / "job", make_request(count=1, subjects=["a heron"])) as job:
        job.run(generate=FakeGenerator().generate, convert=escape, max_attempts=1)
    assert not (tmp_path / "escaped.svg").exists()
    assert os.listdir(tmp_path / "job") == [".job"]


def test_empty_artifact_name_is_refused_before_touching_parent_directory(tmp_path):
    root = tmp_path / "job"
    with Job.open(root, make_request(count=1, subjects=["a heron"])) as job:
        entry = next(iter(job.entries.values()))
        with pytest.raises(BatchError, match="plain basename"):
            job._publish(entry, {"artifacts": {"": "<svg/>"}, "record": {}})
    assert sorted(path.name for path in tmp_path.iterdir()) == ["job"]


def test_a_changed_conversion_retraces_without_asking_the_generator_again(tmp_path):
    """The generation cache is keyed by the request; the conversion is not.

    Rerunning a job at a different artwork size used to keep the old artwork:
    every item was already `accepted`, so nothing reconverted. The raster is
    still valid — only the tracing has to happen again, and it costs no GPU.
    """
    root = tmp_path / "job"
    request = make_request(count=3, subjects=["a heron"])
    first = FakeGenerator()
    with Job.open(root, request) as job:
        job.run(generate=first.generate, convert=first.convert, conversion_key="size=50")
    assert len(first.calls) == 3
    before = {path.name: path.read_bytes() for path in root.glob("*.svg")}

    class Wider(FakeGenerator):
        def convert(self, png, meta, item):
            result = FakeGenerator.convert(self, png, meta, item)
            result["artifacts"] = {name: (f"<svg size='20' data='{item.key}'/>" if name.endswith(".svg") else data)
                                   for name, data in result["artifacts"].items()}
            return result

    second = Wider()
    with Job.open(root, request) as job:
        status = job.run(generate=second.generate, convert=second.convert, conversion_key="size=20")
    assert status["accepted"] == 3
    assert second.calls == []  # not one request reached the generator
    after = {path.name: path.read_bytes() for path in root.glob("*.svg")}
    assert set(after) == set(before)
    assert all(after[name] != data for name, data in before.items())

    # And running again under the same key changes nothing at all.
    third = Wider()
    with Job.open(root, request) as job:
        job.run(generate=third.generate, convert=third.convert, conversion_key="size=20")
    assert third.calls == []
    assert {p.name: p.read_bytes() for p in root.glob("*.svg")} == after


def test_interrupted_reconvert_ledger_save_keeps_published_files_and_rasters(tmp_path, monkeypatch):
    root = tmp_path / "job"
    request = make_request(count=2, subjects=["a heron"])
    first = FakeGenerator()
    with Job.open(root, request) as job:
        job.run(generate=first.generate, convert=first.convert, conversion_key="size=50")
    before = {path.name: path.read_bytes() for path in root.glob("*.svg")}

    with Job.open(root, request) as job:
        def fail_save():
            raise OSError("ledger disk full")

        monkeypatch.setattr(job, "_save_ledger", fail_save)
        with pytest.raises(OSError, match="disk full"):
            job.run(generate=first.generate, convert=first.convert, conversion_key="size=20")
        assert job.counts()["accepted"] == 2
    assert {path.name: path.read_bytes() for path in root.glob("*.svg")} == before

    resumed = FakeGenerator()
    with Job.open(root, request) as job:
        status = job.run(generate=resumed.generate, convert=resumed.convert, conversion_key="size=20")
    assert status["complete"]
    assert resumed.calls == []


@pytest.mark.parametrize("bad_seconds", ["fast", True, -1.0, float("nan"), float("inf")])
def test_invalid_generator_seconds_is_refused_without_caching_corrupt_raster(tmp_path, bad_seconds):
    root = tmp_path / "job"
    request = make_request(count=1, subjects=["a heron"])
    calls = 0

    def generate(req):
        nonlocal calls
        calls += 1
        return b"\x89PNG\r\n\x1a\nok", {"seed": req.seed, "prompt": req.prompt, "seconds": bad_seconds}

    with Job.open(root, request) as job:
        status = job.run(generate=generate, convert=FakeGenerator().convert, max_attempts=2)
        entry = next(iter(job.entries.values()))
        assert entry.png_sha256 is None and entry.seconds is None
    assert status["counts"]["failed"] == 1 and calls == 2
    assert list((root / ".job/raw").iterdir()) == []


def test_no_conversion_key_keeps_the_previous_behaviour(tmp_path):
    root = tmp_path / "job"
    request = make_request(count=2, subjects=["a heron"])
    run(root, request, FakeGenerator())
    fake = FakeGenerator()
    assert run(root, request, fake)["accepted"] == 2
    assert fake.calls == []


def _post_server(respond):
    import contextlib
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - the http.server hook name
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            status, payload = respond(body)
            encoded = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *args):
            pass

    @contextlib.contextmanager
    def serve():
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()

    return serve()


@pytest.mark.parametrize(("status", "payload", "match", "expected_wait"), [
    (503, {"error": "daily limit reached", "retry_after_s": 7}, "HTTP 503: daily limit reached", [7.0]),
    (503, {"error": "daily limit reached", "retry_after_s": True}, "HTTP 503: daily limit reached", []),
    (502, "upstream gateway failure", "HTTP 502", []),
])
def test_http_generator_says_why_a_refusal_happened_and_waits_out_its_retry(
        monkeypatch, status, payload, match, expected_wait):
    import batch
    from contracts import GenerationRequest

    waited = []
    monkeypatch.setattr(batch.time, "sleep", waited.append)
    with _post_server(lambda _body: (status, payload)) as url:
        generate = batch._http_generator(url, 5.0)
        with pytest.raises(batch.BatchError, match=match):
            generate(GenerationRequest(subject="a heron", seed=1))
    assert waited == expected_wait


def test_http_generator_asks_the_endpoint_for_the_jobs_own_settings():
    # A job freezes its settings (size, steps, guidance, model) into every item's request digest; an endpoint
    # asked for the subject and seed alone drew at its own defaults, and the ledger recorded the job's.
    import base64

    import batch
    from contracts import GenerationRequest

    seen = []

    def echo(body):
        seen.append(body)
        return 200, {"png_base64": base64.b64encode(b"\x89PNG").decode(), "seed": 1}

    with _post_server(echo) as url:
        batch._http_generator(url, 5.0)(GenerationRequest(subject="a heron", seed=1, settings=SETTINGS))
    asked = seen[0]
    assert {k: asked.get(k) for k in ("provider", "model", "model_revision", "width", "height", "steps", "guidance")} == {
        "provider": "inkgen", "model": SETTINGS.model, "model_revision": SETTINGS.model_revision,
        "width": SETTINGS.width, "height": SETTINGS.height, "steps": SETTINGS.steps, "guidance": SETTINGS.guidance}


def test_http_error_closes_response_before_waiting_retry_after(monkeypatch):
    import io

    import batch

    events: list[str] = []

    class FakeHTTPError:
        code = 429
        reason = "Too Many Requests"

        def __init__(self) -> None:
            self._body = io.BytesIO(b'{"error": "slow down", "retry_after_s": 5}')

        def read(self, n: int = -1) -> bytes:
            return self._body.read(n)

        def close(self) -> None:
            events.append("close")

    monkeypatch.setattr(batch.time, "sleep", lambda seconds: events.append(f"sleep:{seconds}"))
    error = batch._http_error(FakeHTTPError())
    assert "HTTP 429: slow down" in str(error)
    assert events == ["close", "sleep:5.0"]


@pytest.mark.parametrize(("body", "expected_wait"), [
    (b'{"error": "busy", "retry_after_s": Infinity}', []),
    (('{"error": "busy", "retry_after_s": ' + "9" * 400 + "}").encode(), [600.0]),
], ids=["infinity", "huge-int"])
def test_http_error_handles_non_finite_and_overflowing_retry_after(monkeypatch, body, expected_wait):
    import io

    import batch

    waited: list[float] = []

    class FakeHTTPError:
        code = 503
        reason = "Service Unavailable"

        def __init__(self) -> None:
            self._body = io.BytesIO(body)

        def read(self, n: int = -1) -> bytes:
            return self._body.read(n)

        def close(self) -> None:
            self._body.close()

    monkeypatch.setattr(batch.time, "sleep", waited.append)
    error = batch._http_error(FakeHTTPError())
    assert "HTTP 503: busy" in str(error)
    assert waited == expected_wait


def test_status_reads_the_ledger_without_changing_it(tmp_path, capsys):
    import batch

    root = tmp_path / "job"
    request = make_request(count=2)
    with Job.open(root, request) as job:
        for entry in job.entries.values():
            entry.state = "failed"
        job._save_ledger()
    before = (root / ".job/ledger.json").read_bytes()
    assert batch.main(["status", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["failed"] == len(request["items"])
    assert (root / ".job/ledger.json").read_bytes() == before


def test_http_generator_preserves_reported_png_digest_for_verification(tmp_path):
    import base64

    import batch

    reply = {"png_base64": base64.b64encode(b"\x89PNG").decode(), "png_sha256": "0" * 64, "seed": 1}
    with _post_server(lambda _body: (200, reply)) as url:
        generate = batch._http_generator(url, 5.0)
        with Job.open(tmp_path / "job", make_request(count=1, subjects=["a heron"])) as job:
            status = job.run(generate=generate, convert=FakeGenerator().convert, max_attempts=1)
            errors = [entry.error for entry in job.entries.values()]
    assert status["counts"]["failed"] == 1
    assert any("digest" in (error or "") for error in errors)


def test_plan_items_normalizes_whitespace_only_style_to_none():
    from contracts import normalize_request

    item = plan_items(["a heron"], 1, seed=1, style="   ")[0]
    assert item.style is None
    assert item.request(SETTINGS).digest == normalize_request(
        {"subject": "a heron", "seed": item.seed, "style": "   "}, defaults=SETTINGS
    ).digest


def test_legacy_blank_style_batch_resumes_with_same_command_and_refuses_different_jobs(tmp_path):
    from dataclasses import replace

    root = tmp_path / "job"
    subjects = ["a heron", "a fern"]
    # Simulate a job frozen on main before whitespace-only --style normalized to None.
    legacy_items = [replace(item, style="") for item in plan_items(subjects, 2, seed=17, style="   ")]
    legacy_request = freeze_request(legacy_items, settings=SETTINGS, seed=17, backend="endpoint")
    with pytest.raises(KeyboardInterrupt):
        run(root, legacy_request, FakeGenerator(crash_after=1))

    # Reopening with the same command now normalizes style="   " to None and computes a new job_id.
    resumed_request = freeze_request(plan_items(subjects, 2, seed=17, style="   "),
                                     settings=SETTINGS, seed=17, backend="endpoint")
    assert resumed_request["job_id"] != legacy_request["job_id"]

    resumed = FakeGenerator()
    status = run(root, resumed_request, resumed)
    assert status["accepted"] == 2 and status["complete"] is True
    assert status["job_id"] == legacy_request["job_id"]
    assert len(resumed.calls) == 1
    assert load_job(root) == legacy_request
    assert json.loads((root / ".job/ledger.json").read_text())["job_id"] == legacy_request["job_id"]

    # Genuinely different jobs are still refused.
    for different in (
        freeze_request(plan_items(subjects, 2, seed=17, style="woodcut"),
                       settings=SETTINGS, seed=17, backend="endpoint"),
        freeze_request(plan_items(subjects, 3, seed=17, style="   "),
                       settings=SETTINGS, seed=17, backend="endpoint"),
        freeze_request(plan_items(subjects, 2, seed=17, style="   "),
                       settings=SETTINGS.pinned("b" * 40), seed=17, backend="endpoint"),
    ):
        with pytest.raises(BatchError, match="resume the original"):
            Job.open(root, different)


def test_replanning_a_legacy_blank_style_job_prints_its_frozen_id(tmp_path, capsys):
    from dataclasses import replace

    import batch

    items = [replace(item, style="") for item in plan_items(["a heron"], 1, seed=0)]
    frozen = freeze_request(items, settings=GenerationSettings.from_env(), seed=0, backend="local")
    Job.open(tmp_path, frozen)

    assert batch.main(["plan", str(tmp_path), "--subject", "a heron", "--count", "1", "--style", " "]) == 0
    assert json.loads(capsys.readouterr().out)["job_id"] == load_job(tmp_path)["job_id"]


@pytest.mark.parametrize("mode", ["missing", "corrupt", "non-object", "mismatched"])
def test_a_missing_or_corrupt_raster_metadata_is_regenerated(tmp_path, mode):
    root = tmp_path / "job"
    request = make_request(count=1, subjects=["a heron"])

    def fail_conversion(png, meta, item):
        raise OSError("tracer unavailable")

    with Job.open(root, request) as job:
        status = job.run(generate=FakeGenerator().generate, convert=fail_conversion, max_attempts=1)
    assert status["counts"]["failed"] == 1

    meta_path = next((root / ".job/raw").glob("*.json"))
    if mode == "missing":
        meta_path.unlink()
    elif mode == "corrupt":
        meta_path.write_text("{not json")
    elif mode == "non-object":
        meta_path.write_text("[]")
    else:
        meta_path.write_text(json.dumps({"png_sha256": "0" * 64}))

    resumed = FakeGenerator()
    assert run(root, request, resumed)["complete"]
    assert len(resumed.calls) == 1


def test_open_refuses_a_completed_library_without_creating_job_dir(tmp_path):
    root = tmp_path / "library"
    root.mkdir()
    (root / "manifest.json").write_text("{}\n")
    with pytest.raises(BatchError, match="completed artwork library"):
        Job.open(root, make_request(count=1))
    assert not (root / ".job").exists()


def test_missing_private_sidecar_preserves_published_work(tmp_path):
    root = tmp_path / "job"
    request = make_request(count=1)
    worker = FakeGenerator()
    assert run(root, request, worker)["complete"]
    next((root / ".job/raw").glob("*.json")).unlink()
    published = next(root.glob("*.png"))

    with Job.open(root, request) as job:
        assert job.status()["complete"] and published.is_file()
        job.run(generate=worker.generate, convert=worker.convert)
    assert len(worker.calls) == 1


@pytest.mark.parametrize("max_attempts", [0, -1])
def test_non_positive_max_attempts_is_refused_without_burning_budget(tmp_path, max_attempts):
    import batch
    from contracts import RequestError

    root = tmp_path / "job"
    request = make_request(count=2, budget=2)
    worker = FakeGenerator()
    with Job.open(root, request) as job:
        with pytest.raises(RequestError, match="max_attempts"):
            job.run(generate=worker.generate, convert=worker.convert, max_attempts=max_attempts)
        assert job.report()["failed"] == 0 and job.report()["candidates"] == 2
    assert worker.calls == []

    cli_root = tmp_path / "cli-job"
    with pytest.raises(RequestError, match="max_attempts"):
        batch.main(["run", str(cli_root), "--subject", "a heron", "--count", "1",
                    "--max-attempts", str(max_attempts)])
    assert not cli_root.exists()


@pytest.mark.parametrize("api", ["", "   ", "localhost:7860", "https:///generator", "http://localhost:invalid"])
def test_invalid_endpoint_is_refused_before_spending_batch_attempts(tmp_path, monkeypatch, api):
    import batch
    from contracts import RequestError

    monkeypatch.setattr(batch, "_local_generator", lambda: pytest.fail("invalid --api must not start local engine"))
    root = tmp_path / "job"
    with pytest.raises(RequestError, match="--api"):
        batch.main(["run", str(root), "--subject", "a heron", "--count", "1",
                    "--replacement-budget", "1", "--api", api])
    assert not root.exists()


@pytest.mark.parametrize("failure", ["bad-record", "ledger-write"])
def test_publish_rolls_back_written_artifacts_and_entry_state_on_failure(tmp_path, monkeypatch, failure):
    root = tmp_path / "job"
    request = make_request(count=1, subjects=["a heron"])
    worker = FakeGenerator()

    def bad_record(png, meta, item):
        return {"artifacts": {f"{item.ordinal:04d}-{item.key}.png": png},
                "record": {"score": float("nan")}}

    with Job.open(root, request) as job:
        entry = next(iter(job.entries.values()))
        if failure == "bad-record":
            status = job.run(generate=worker.generate, convert=bad_record, max_attempts=1)
            assert status["counts"]["failed"] == 1
        else:
            real_save = job._save_ledger

            def fail_accept_save():
                if entry.state == "accepted":
                    raise OSError("ledger disk full")
                real_save()

            monkeypatch.setattr(job, "_save_ledger", fail_accept_save)
            status = job.run(generate=worker.generate, convert=worker.convert, max_attempts=1)
            assert status["counts"]["failed"] == 1
        assert entry.artifacts == {}
        assert entry.conversion_sha256 is None
    assert [path.name for path in root.iterdir() if path.is_file()] == []


@pytest.mark.parametrize("timeout_s", ["0", "-5", "nan", "inf"])
def test_non_positive_or_non_finite_timeout_is_refused_before_creating_job(tmp_path, timeout_s):
    import batch
    from contracts import RequestError

    with pytest.raises(RequestError, match="timeout"):
        batch._http_generator("http://127.0.0.1:8600", float(timeout_s))

    root = tmp_path / "job"
    with pytest.raises(RequestError, match="timeout"):
        batch.main(["run", str(root), "--subject", "a heron", "--count", "1",
                    "--api", "http://127.0.0.1:8600", "--timeout-s", timeout_s])
    assert not root.exists()

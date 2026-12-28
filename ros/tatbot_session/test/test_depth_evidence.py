"""Raw diagnostics never initiate another capture."""
import gc
import json
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_session import depth_evidence, views
from tatbot_session import inspect as ins


class _TrackedArray(np.ndarray):
    """Weakref-able ndarray subclass for verifying bounded reference retention."""


def _make_job(raw):
    return {"depth": raw, "bgr": np.zeros((3, 4, 3), np.uint8), "meta": {"depth_units_m": .001}}


def test_event_window(tmp_path):
    with ThreadPoolExecutor(1) as pool:
        ex = SimpleNamespace(run_dir=tmp_path, _writes=pool, stack={"hardware": "real"})
        recorder = depth_evidence.attach(ex)
        for i in range(18):
            raw = np.full((3, 4), i, np.uint16)
            job = _make_job(raw)
            for source in ("moving", "supplemental"):
                recorder.observe(job, np.zeros(2), (0., 1.), [{"depth_ms": i}], "wrist_1", "op", source)
        assert not recorder.out.exists()
        depth_evidence.trigger(ex, "op", "limit", gap_m=.001)
        recorder.observe({**job, "depth": raw+1}, np.zeros(2), (1., 2.), [], "wrist_1", "op", "moving")
    assert len(list(recorder.out.glob("*.npz"))) == 17
    assert json.loads((recorder.out / "events.jsonl").read_text())["sequence"] == 18
    with np.load(recorder.out / "000003.npz") as saved:
        assert (saved["depth_raw"] == 2).all()
        assert json.loads(str(saved["context"]))["timestamps"][0]["depth_ms"] == 2


def test_dedup_before_and_after_trigger(tmp_path):
    with ThreadPoolExecutor(1) as pool:
        ex = SimpleNamespace(run_dir=tmp_path, _writes=pool, stack={"hardware": "real"})
        recorder = depth_evidence.attach(ex)

        # Before trigger: same depth object across separate job dicts (moving + supplemental) deduplicates.
        raw_pre = np.full((3, 4), 1, np.uint16)
        recorder.observe(_make_job(raw_pre), np.zeros(2), (0., 1.), [{"depth_ms": 1}], "wrist_1", "op", "moving")
        recorder.observe(_make_job(raw_pre), np.zeros(2), (0., 1.), [{"depth_ms": 1}], "wrist_1", "op", "supplemental")
        assert recorder.sequence == 1

        # Different camera role is recorded separately.
        recorder.observe(_make_job(raw_pre), np.zeros(2), (0., 1.), [{"depth_ms": 1}], "wrist_2", "op", "moving")
        assert recorder.sequence == 2

        # Across trigger: moving before trigger, supplemental after trigger on same exposure deduplicates.
        raw_edge = np.full((3, 4), 2, np.uint16)
        recorder.observe(_make_job(raw_edge), np.zeros(2), (0., 1.), [{"received_at_ns": 100}], "wrist_1", "op", "moving")
        assert recorder.sequence == 3
        depth_evidence.trigger(ex, "op", "limit")
        recorder.observe(_make_job(raw_edge), np.zeros(2), (0., 1.), [{"received_at_ns": 100}], "wrist_1", "op", "supplemental")
        assert recorder.sequence == 3

        # After trigger: deduplicate even after the writer finishes persisting the first observation.
        raw_post = np.full((3, 4), 3, np.uint16)
        recorder.observe(_make_job(raw_post), np.zeros(2), (1., 2.), [], "wrist_1", "op", "moving")
        pool.submit(lambda: None).result()
        recorder.observe(_make_job(raw_post), np.zeros(2), (1., 2.), [], "wrist_1", "op", "supplemental")
        assert recorder.sequence == 4

    assert len(list(recorder.out.glob("*.npz"))) == 4


def test_sequential_frames_without_received_at_ns_survive_gc_and_id_reuse(tmp_path):
    with ThreadPoolExecutor(1) as pool:
        ex = SimpleNamespace(run_dir=tmp_path, _writes=pool, stack={"hardware": "real"})
        recorder = depth_evidence.attach(ex)
        for i in range(64):
            raw = np.full((3, 4), i, np.uint16)
            job = _make_job(raw)
            stamps = [] if i % 2 == 0 else None
            recorder.observe(job, np.zeros(2), (0., 1.), stamps, "wrist_1", "op", "moving")
            recorder.observe(_make_job(raw), np.zeros(2), (0., 1.), stamps, "wrist_1", "op", "supplemental")
            del raw, job
            if i == 16:
                gc.collect()
        assert recorder.sequence == 64

        # Also verify post-trigger frames never drop when writer releases arrays and GC reuses ids.
        depth_evidence.trigger(ex, "op", "limit")
        for i in range(40):
            raw = np.full((3, 4), 100 + i, np.uint16)
            recorder.observe(_make_job(raw), np.zeros(2), (1., 2.), [], "wrist_1", "op", "moving")
            del raw
            if i in (16, 24):
                pool.submit(lambda: None).result()
                gc.collect()
        assert recorder.sequence == 104


def test_seen_and_recent_memory_stays_bounded(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(depth_evidence.time, "monotonic", lambda: clock[0])
    refs = []
    with ThreadPoolExecutor(1) as pool:
        ex = SimpleNamespace(run_dir=tmp_path, _writes=pool, stack={"hardware": "real"})
        recorder = depth_evidence.attach(ex)
        for i in range(64):
            raw = np.full((3, 4), i, np.uint16).view(_TrackedArray)
            refs.append(weakref.ref(raw))
            recorder.observe(_make_job(raw), np.zeros(2), (0., 1.), [], "wrist_1", "op", "moving")
            del raw
        gc.collect()
        assert len(recorder.recent) == 16
        assert len(recorder.seen) == 16
        assert sum(ref() is not None for ref in refs) == 16
        assert all(ref() is None for ref in refs[:48])

        # Advancing past the 2s window evicts stale entries from both recent and seen.
        clock[0] += 3.0
        fresh = np.full((3, 4), 99, np.uint16).view(_TrackedArray)
        fresh_ref = weakref.ref(fresh)
        recorder.observe(_make_job(fresh), np.zeros(2), (3., 4.), [], "wrist_1", "op", "moving")
        del fresh
        gc.collect()
        assert len(recorder.recent) == 1
        assert len(recorder.seen) == 1
        assert all(ref() is None for ref in refs)
        assert fresh_ref() is not None

        # Post-trigger observations remain bounded to at most 16 retained depth arrays once written.
        depth_evidence.trigger(ex, "op", "limit")
        post_refs = []
        for i in range(32):
            raw = np.full((3, 4), 200 + i, np.uint16).view(_TrackedArray)
            post_refs.append(weakref.ref(raw))
            recorder.observe(_make_job(raw), np.zeros(2), (3., 4.), [], "wrist_1", "op", "moving")
            del raw
    gc.collect()
    assert len(recorder.seen) == 16
    assert sum(ref() is not None for ref in post_refs) == 16
    assert all(ref() is None for ref in post_refs[:16])


def test_support():
    frame = SimpleNamespace(c=np.zeros(3), n=np.array([0., 0., 1.]), core_m=.008, rms=.0001)
    angle = np.linspace(0, 2*np.pi, 360, endpoint=False)
    r = .012 + .002*np.cos(5*angle)
    frame.patch = np.column_stack((r*np.cos(angle), r*np.sin(angle), r*r))
    full = depth_evidence.support(frame)
    assert full["sectors_ge10"] == 12 and full["max_sector_shift_mm"] < 1e-8
    frame.patch = frame.patch[:90]
    assert depth_evidence.support(frame)["largest_gap_deg"] > 270
    frame.patch = None
    assert depth_evidence.support(frame)["max_sector_shift_mm"] is None


@pytest.mark.parametrize("profile,mode", [("precision", (1280, 720, 5)), ("live", (848, 480, 10))])
def test_fixed_device_modes(monkeypatch, profile, mode):
    monkeypatch.setattr(ins, "WristCamera", lambda serial, **kw: kw)
    for serial in ("camera1", "camera2"):
        opts = ins.open_wrist_camera(serial, stack={}, profile=profile, depth=True)
        assert opts == {"width": mode[0], "height": mode[1], "fps": mode[2], "depth": True, "strict_rate": True}
    with pytest.raises(ValueError, match="unknown wrist profile"):
        ins.open_wrist_camera(stack={}, profile="unknown")


def test_switch_closes_precision_before_tracking(monkeypatch):
    called = []
    setup = object.__new__(ins.WristCamera)
    setup.close = lambda: called.append("closed")
    setup.preview = SimpleNamespace(thread=SimpleNamespace(join=lambda timeout: called.append("joined")))
    ex = SimpleNamespace(take_camera=lambda: setup, wrist_camera=lambda serial, profile: called.append(profile))
    ins.tracking_camera(ex)
    assert called == ["closed", "joined", "live"]
    ex.take_camera = lambda: None
    ins.tracking_camera(ex)
    assert called[-2:] == ["live", "live"]


def test_live_switch_failure_reopens_previous_device_mode(capsys):
    setup = object.__new__(ins.WristCamera)
    setup.close = lambda: None
    setup.preview = None

    def open_mode(serial, profile):
        if profile == "live":
            raise RuntimeError("unsupported rate")
        return profile

    ex = SimpleNamespace(take_camera=lambda: setup, wrist_camera=open_mode)
    assert ins.tracking_camera(ex) == "precision"
    assert "unsupported rate" in capsys.readouterr().err


def test_overhead_keeps_pairs(tmp_path):
    def capture(t):
        return {"stamp_ns": t, "image": np.full((2, 3, 3), t), "depth_m": np.full((2, 3), t/100),
                "metadata": {}, "depth_metadata": {}}

    views.overhead(SimpleNamespace(capture=capture), 2, out_dir=tmp_path, write=lambda *_: None,
                   now_ns=lambda: 10, depth=True)
    with np.load(tmp_path / "overhead-0001.npz") as data:
        assert (data["bgr"] == 11).all() and (data["depth_m"] == .11).all()

"""The arm's queue (internal/loop/rig_queue.py): what a request may ask, how the panel's ballots order it, and
when the runner hovers."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest
from ros_program_fixtures import program

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("loop_rig_queue", REPO / "internal/loop/rig_queue.py")
rig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rig)

NOW = dt.datetime(2026, 11, 25, 3, 0, tzinfo=dt.UTC)
READY = {"effective": "hardware=real estop=udp pattern=stencil-aaaa", "arm": "xarm", "revision": "0123456789abcdef",
         "stack": {"safety": {"xarm": {"estop_ok": True, "latched": False, "controller_error": False}}}}

LANDED = READY | {"stack": {"safety": {"xarm": READY["stack"]["safety"]["xarm"] | {"landed": True}}}}


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(tmp_path / "logs"))
    (tmp_path / "rig/queue").mkdir(parents=True)
    (tmp_path / "program.json").write_text("{}")
    (tmp_path / "rig-open").write_text("2026-11-25T12:30Z\nscripts/tatbot ros up --hardware real "
                                       "--pattern stencil-aaaa --probe\n")
    (tmp_path / "rig/setup.md").write_text("has: 3rl mini ring lit palette\nprint mini: stencil-aaaa\n"
                                           "print ring: stencil-bbbb at 396,91\n\nThe 3RL, two prints on two mounts.\n")
    return tmp_path


def request(state, name, header="", why="DEPTH1 chooses its reader on it.", needs="3rl", program="program.json"):
    path = state / "rig/queue" / f"{name}.md"
    first = f"program: {state / program}\n" if program else ""
    path.write_text(f"{first}minutes: 3\nneeds: {needs}\n{header}\n{why}\n")
    return path


def panel_answers(state, *answers):
    rows = []
    for member, text in zip(rig.panel.MEMBERS, answers, strict=True):
        path = state / f"{member.partition(':')[0]}.md"
        path.write_text(text or "")
        rows.append({"member": member, "answer": str(path)} | ({} if text else {"error": "exit 1"}))
    return rows


def ballots(state, *answers):
    return [rig.ballot(row, ["a", "b", "c"]) for row in panel_answers(state, *answers)]


def test_a_request_runs_its_program_in_the_air_and_nothing_else(state):
    setup = rig.read_setup(state)
    asked = rig.read_request(request(state, "a", "standoff_mm: 8\nends: fly\nat: -15,42\nrepeat: 2\n"))
    assert rig.command(asked, setup)[1:] == ["ros", "draw", str(state / "program.json"), "--rehearse",
                                            "--standoff-mm=8", "--ends=fly", "--at=-15,42"]
    assert rig.command(rig.read_request(request(state, "b")), setup)[4:] == ["--rehearse"]
    dips = rig.read_request(request(state, "c", "dry_dips: M4\n", needs="3rl palette"))
    assert rig.command(dips, setup)[4:] == ["--rehearse", "--dry-dips=M4"]


def test_a_views_request_photographs_points_of_its_print_and_nothing_else(state):
    asked = rig.read_request(request(state, "v", "kind: views\npoints: 0,0;12,-8\nhover_mm: 20\n",
                                     needs="3rl ring lit", program=False))
    assert rig.command(asked, rig.read_setup(state), "T")[1:] == [
        "ros", "views", "--label=v-T", "--overhead-pages=stencil-bbbb", "--points=0,0;12,-8", "--depth",
        "--seconds=20", "--hover-mm=20"]
    request(state, "nowhere", "kind: views\npoints: 0,0\n", program=False)
    assert "print" in rig.can_run(*rig.read_queue(state)[:1], rig.read_setup(state))[1]["nowhere"]


@pytest.mark.parametrize("header", ["real_dips: yes\n", "standoff_mm: 4\n", "ends: fly --real-dips\n",
                                    "at: 0,0 --dry-dips L1\n", "repeat: 40\n", "minutes: 45\n",
                                    "dry_dips: M4\n", "dry_dips: M4 --real-dips\n", "kind: calib\n",
                                    "kind: views\npoints: 0,0\n", "points: 0,0\n",
                                    "kind: views\npoints: 0,0\nhover_mm: 3\n"])
def test_a_header_that_asks_for_more_than_a_short_hover_is_no_request(state, header):
    request(state, "a", header)
    requests, refused = rig.read_queue(state)
    assert not requests and "a" in refused


def test_a_request_must_say_what_its_run_would_show(state):
    request(state, "a", why="")
    assert "what would the run show" in rig.read_queue(state)[1]["a"]


@pytest.mark.parametrize("needs", ["", "3rl; rm -rf", "the 3RL, fitted"])
def test_a_request_must_name_what_it_needs_of_the_rig(state, needs):
    request(state, "a", needs=needs)
    assert "needs" in rig.read_queue(state)[1]["a"]


def test_a_request_the_setup_cannot_run_waits_and_is_neither_ranked_nor_run(state, capsys):
    request(state, "a")
    request(state, "forearm", needs="3rl forearm lit")
    request(state, "both", needs="3rl mini ring")
    ranking(state, "forearm", "both", "a")   # ranked under a setup that held the forearm stencil
    assert "forearm" not in rig.rank_prompt(state, rig.can_run(rig.read_queue(state)[0], rig.read_setup(state))[0])
    report = rig.status_report(state, NOW)
    assert report["setup"] == ["3rl", "mini", "ring", "lit", "palette"]
    assert [r["id"] for r in report["ranked"]] == ["a"] and report["queued_min"] == 3
    assert report["waiting"] == {"forearm": "the rig's setup has no forearm",
                                 "both": "one run is over one print, not mini and ring"}
    drawn, run = runner(state, [0, 0])
    assert run() == 0 and drawn == ["a"] and not (state / "rig-stopped").exists()
    assert (state / "rig/queue/forearm.md").exists()


def test_a_rig_with_no_setup_runs_nothing_and_stops_nothing(state, capsys):
    request(state, "a")
    ranking(state, "a")
    (state / "rig/setup.md").unlink()
    drawn, run = runner(state, [0])
    assert run() == 0 and not drawn and not (state / "rig-stopped").exists()
    assert rig.status_report(state, NOW)["waiting"] == {"a": "the rig's setup has no 3rl"}


@pytest.mark.parametrize(("payload", "reason"), [
    ('{"points":[-0.0]}', "negative_zero at $.points[0]"),
    ('{"x":1,"x":2}', "duplicate_key"),
    ("[1]", "expected a JSON object"),
    ('{"format":"tatbot-program","version":1}', "unsupported tatbot-program version"),
])
def test_a_local_reader_refusal_alone_needs_neither_panel_nor_arm(state, capsys, payload, reason):
    request(state, "bad")
    ranking(state, "bad")
    (state / "program.json").write_text(payload)
    status = rig.status_report(state, NOW)
    assert not status["ranked"] and status["queued_min"] == 0
    refused = status["refused"]
    assert reason in refused["bad"]
    assert rig.rank(state, 1) == 2 and json.loads(capsys.readouterr().out)["refused"] == refused
    assert rig.run_queue(state, status=None, act=None, switch=None, now=lambda: NOW) == 0
    assert json.loads(capsys.readouterr().out)["refused"] == refused
    assert not (state / "rig-stopped").exists() and not (state / "rig.md").exists()
    (state / "program.json").write_text(json.dumps(program()))
    assert [r["id"] for r in rig.status_report(state, NOW)["ranked"]] == ["bad"]


def test_a_stale_ranking_skips_a_refused_file_and_rank_only_asks_about_readable_ones(state, monkeypatch, capsys):
    (state / "good.json").write_text(json.dumps(program()))
    request(state, "good", program="good.json")
    request(state, "bad", needs="3rl ring")
    ranking(state, "bad", "good")
    (state / "program.json").write_text('{"x":-0.0}')

    def ask(prompt, repo, out, cap_min):
        assert "### good\n" in prompt and "### bad\n" not in prompt
        return panel_answers(out, *["RANK: good\nDROP: none\n"] * 3)

    monkeypatch.setattr(rig.panel, "ask_all", ask)
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(state / "logs"))
    assert rig.rank(state, 1) == 0
    result = rig.read_ranking(state)
    assert result["order"] == ["good"] and "negative_zero" in result["refused"]["bad"]
    capsys.readouterr()
    ranking(state, "bad", "good")   # even a stale ranking must skip bad before checking the arm or switching prints
    switched = []
    drawn, run = runner(state, [0], switched=switched)
    assert run() == 0 and drawn == ["good"] and not switched
    assert json.loads(capsys.readouterr().out)["refused"] == result["refused"]
    assert (state / "rig/queue/bad.md").exists() and not (state / "rig-stopped").exists()


@pytest.mark.parametrize("output", ["", "20261125T030000Z-agent-0a1b"])
def test_exit_two_after_a_successful_pre_read_stops_even_without_a_run_id(state, capsys, output):
    (state / "program.json").write_text(json.dumps(program()))
    request(state, "a")
    ranking(state, "a")
    assert rig.run_queue(state, status=lambda: READY, act=lambda *_: (2, output), now=lambda: NOW) == 1
    assert "request a exited 2" in (state / "rig-stopped").read_text()


def test_a_program_changed_between_repeats_is_refused_before_the_second_arm_check(state, capsys):
    path = state / "program.json"
    path.write_text(json.dumps(program()))
    request(state, "repeats", "repeat: 2\n")
    ranking(state, "repeats")
    reports = iter([READY])

    def act(argv, minutes):
        path.write_text('{"x":-0.0}')
        return 0, ""

    assert rig.run_queue(state, status=lambda: next(reports), act=act, now=lambda: NOW) == 0
    result = json.loads(capsys.readouterr().out)
    assert len(result["ran"]) == 1 and "negative_zero" in result["refused"]["repeats"]
    assert (state / "rig/queue/repeats.md").exists() and not (state / "rig-stopped").exists()


def test_the_order_is_the_sum_of_the_members_places(state):
    requests = {i: {"minutes": 3} for i in "abc"}
    rows = ballots(state, "b first.\nRANK: b a c\nDROP: none\n", "**RANK:** b, c, a\n", "RANK: a > b > c\n")
    assert rig.tally(rows, requests) == {"order": ["b", "a", "c"], "points": {"a": 6, "b": 8, "c": 4}, "dropped": []}


def test_two_drops_take_a_request_out_and_one_does_not(state):
    requests = {i: {"minutes": 3} for i in "abc"}
    rows = ballots(state, "RANK: a b\nDROP: c\n", "RANK: a\nDROP: c b\n", "RANK: a b c\n")
    assert rig.tally(rows, requests)["dropped"] == ["c"]
    assert rig.tally(rows, requests)["order"] == ["a", "b"]


def test_one_member_never_ranks_alone_and_made_up_ids_do_not_count(state):
    requests = {i: {"minutes": 3} for i in "abc"}
    assert rig.tally(ballots(state, "RANK: a b c\n", "I would start with a.", None), requests) is None
    assert ballots(state, "RANK: z a\nDROP: none of them\n", None, None)[0]["rank"] == ["a"]


def test_verdict_and_status_explain_file_setup_and_panel_exclusions(state, monkeypatch, capsys):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(state / "logs"))
    request(state, "unreadable", program="missing.json")
    request(state, "later", needs="3rl forearm")
    request(state, "duplicate")
    request(state, "kept")

    def ask(prompt, repo, out, cap_min):
        return panel_answers(out,
            "WHY duplicate: The previous run answered the question.\nRANK: kept\nDROP: duplicate",
            "RANK: kept\nDROP: duplicate",
            "WHY kept: stray text about a request I ranked.\nRANK: kept duplicate\nDROP: none",
        )

    monkeypatch.setattr(rig.panel, "ask_all", ask)
    assert rig.rank(state, 1) == 0
    capsys.readouterr()
    # Status and verdict still explain the drop after another ranking replaces it.
    ranking(state, "kept")
    (state / "rig/done/20261124T010000Z-older.md").write_text("old case\n\ndropped by the panel (old ranking)\n")
    status = rig.status_report(state, NOW)
    assert rig.verdict(state, 1, ask=None, show=None) == 2
    report = json.loads(capsys.readouterr().out)
    for key in ("refused", "waiting", "past_drops"):
        assert report[key] == status[key]
    assert "missing.json" in report["refused"]["unreadable"] and "forearm" in report["waiting"]["later"]
    drops = {row["id"]: row["reason"] for row in report["past_drops"]}
    assert drops["older"] == "dropped by the panel (old ranking)"
    assert "The previous run answered" in drops["duplicate"] and "voted to drop" in drops["duplicate"]
    assert "stray text" not in drops["duplicate"] and "kept" not in drops


def ranking(state, *order):
    (state / "rig/ranking.json").write_text(json.dumps({"order": list(order), "digest": rig.digest(state, order)}))


def runner(state, codes, report=READY, switched=None):
    """A runner whose arm is `report`, whose runs exit with `codes`, and whose stack restarts are recorded."""
    drawn, stack = [], dict(report)

    def act(argv, minutes):
        order, _ = rig.runnable(state)
        drawn.append(order[0]["id"])   # a request stays in the queue until its last run ends
        return codes[len(drawn) - 1], "=== tatbot-run ros-cli 20261125T030000Z-agent-0a1b ==="

    def switch(slot, pattern):
        (switched if switched is not None else []).append(pattern)
        stack["effective"] = f"hardware=real estop=udp pattern={pattern}"
    return drawn, lambda count=None: rig.run_queue(state, count, status=lambda: stack, act=act, switch=switch,
                                                   now=lambda: NOW)


def test_the_runner_hovers_ranked_requests_in_order_with_their_repeats(state, capsys):
    request(state, "a")
    request(state, "b", "repeat: 2\n")
    request(state, "late")   # added after the ranking: the panel has not placed it
    ranking(state, "b", "a")
    drawn, run = runner(state, [0, 0, 0])
    assert run() == 0 and drawn == ["b", "b", "a"]
    assert sorted(p.stem for p in (state / "rig/queue").glob("*.md")) == ["late"]
    assert sorted(p.stem for p in (state / "rig/ran").glob("*.md")) == ["a", "b"]   # each waits for its verdict
    lines = (state / "rig.md").read_text().splitlines()
    assert len(lines) == 3 and "20261125T030000Z-agent-0a1b" in lines[0] and "| 0 |" in lines[0]
    assert "queue b (3 min declared)" in lines[0]
    assert json.loads(capsys.readouterr().out)["left"] == "nothing ranked is left to run"


def test_the_runner_stops_for_a_hold_a_count_and_a_second_runner(state, capsys):
    for name in "abc":
        request(state, name)
    ranking(state, "a", "b", "c")
    drawn, run = runner(state, [0, 0, 0])
    assert run(1) == 0 and drawn == ["a"]
    (state / "rig/hold").write_text("the coordinator's deploy check\n")
    assert run() == 0 and drawn == ["a"] and rig.status_report(state, NOW)["held"]
    (state / "rig/hold").unlink()
    with rig.one_runner(state) as mine:
        assert mine and run() == rig.EXIT_BUSY and drawn == ["a"]
    assert run() == 0 and drawn == ["a", "b", "c"]


def test_a_request_over_another_print_restarts_the_stack_on_it_first(state, capsys):
    request(state, "near", needs="3rl mini")
    request(state, "far", needs="3rl ring")
    request(state, "v", "kind: views\npoints: 0,0\n", needs="3rl ring lit", program=False)
    ranking(state, "near", "far", "v")
    switched = []
    drawn, run = runner(state, [0, 0, 0], switched=switched)
    assert run() == 0 and drawn == ["near", "far", "v"] and switched == ["stencil-bbbb"]
    assert "| - | stack restarted on stencil-bbbb | 0 |" in (state / "rig.md").read_text()
    assert [p.stem.rpartition("-")[2] for p in (state / "rig/done").glob("*.md")] == ["v"]   # data, no verdict


def test_a_hover_names_its_sheet_to_a_stack_that_has_no_page(state, monkeypatch, capsys):
    request(state, "far", "repeat: 2\n", needs="3rl ring")
    ranking(state, "far")
    reports = [READY | {"effective": "hardware=real pattern=stencil-bbbb", "page": {"summary": {"last": last}}}
               for last in ({"source": "lost", "sheets": [{"markers": 2, "page": False}]},
                            {"source": "lost", "sheets": [{"markers": 2, "page": True}]})]
    sent = []
    assert rig.run_queue(state, status=lambda: reports[len(sent)], now=lambda: NOW,
                         act=lambda argv, minutes: sent.append(argv[4:]) or (0, "")) == 0
    assert sent == [["--rehearse", "--sheet-at=396,91"], ["--rehearse"]]


def test_a_print_this_runner_hovered_is_not_chosen_again_until_a_restart(state, capsys):
    """The overhead may lose a small print for minutes; its page stands, and choosing again waits on a reading."""
    request(state, "near", "repeat: 2\n", needs="3rl mini")
    request(state, "far", needs="3rl ring")
    request(state, "back", needs="3rl mini")
    ranking(state, "near", "far", "back")
    setup = state / "rig/setup.md"
    setup.write_text(setup.read_text().replace("print mini: stencil-aaaa", "print mini: stencil-aaaa at 430,-10"))
    lost = {"summary": {"last": {"source": "lost", "sheets": []}}}
    stack = {**READY, "page": lost}
    sent = []

    def switch(slot, pattern):
        stack["effective"] = f"hardware=real estop=udp pattern={pattern}"
    assert rig.run_queue(state, status=lambda: stack, now=lambda: NOW, switch=switch,
                         act=lambda argv, minutes: sent.append("".join(argv[5:])) or (0, "")) == 0
    chosen = [word.startswith("--sheet-at") for word in sent]
    assert chosen == [True, False, True, True]


def test_a_stack_that_does_not_come_up_on_the_print_stops_the_slot(state, monkeypatch, capsys):
    request(state, "far", needs="3rl ring")
    ranking(state, "far")
    drawn = []
    monkeypatch.setattr(rig.subprocess, "run", lambda argv, **kw: drawn.append(argv) or type(
        "Done", (), {"returncode": 1, "stdout": "", "stderr": "no such pattern"})())
    assert rig.run_queue(state, status=lambda: READY, act=None, now=lambda: NOW) == 1
    assert drawn[0][1:] == ["ros", "up", "--hardware", "real", "--pattern", "stencil-bbbb", "--probe"]
    assert "no such pattern" in (state / "rig-stopped").read_text()


def test_the_panel_says_what_a_finished_request_decided(state, monkeypatch, capsys):
    request(state, "a", why="Over 1.0 mm of lag at the corners opens a blend-radius trial.")
    request(state, "b")
    request(state, "c")
    ranking(state, "a", "b", "c")
    runner(state, [0, 0, 0])[1]()
    request(state, "badfile", program="absent.json")
    capsys.readouterr()

    def ask(prompt, repo, out, cap_min):
        assert "Over 1.0 mm of lag" in prompt and "20261125T030000Z-agent-0a1b: the tip 0.3 mm off" in prompt
        assert "badfile" not in prompt
        answers = ("VERDICT a: B: 0.3 mm of lag, under 1.0.\nVERDICT b: A: over.\nVERDICT c: A: over.\n",
                   "VERDICT a: B. 0.3 mm.\n**VERDICT b:** B: under.\n", "VERDICT a: A: I read 1.2.\nVERDICT b: C: no data.\n")
        return panel_answers(out, *answers)
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(state / "logs"))
    assert rig.verdict(state, 1, ask=ask, show=lambda run: " the tip 0.3 mm off") == 0
    assert "absent.json" in json.loads(capsys.readouterr().out)["refused"]["badfile"]
    done = {p.stem.rpartition("Z-")[2]: p.read_text() for p in (state / "rig/done").glob("*.md")}
    assert "verdict: keep (B B A;" in done["a"] and "I read 1.2" in done["a"]
    assert "verdict: split (A B C;" in done["b"]
    assert [p.stem for p in (state / "rig/ran").glob("*.md")] == ["c"]   # one answer decides nothing
    lines = (state / "rig/verdicts.md").read_text().splitlines()
    assert "| a | keep (B B A) | 0.3 mm of lag, under 1.0. |" in lines[0] and len(lines) == 2
    assert "| a | keep" in rig.rank_prompt(state, {})
    assert rig.status_report(state, NOW)["awaiting_verdict"] == ["c"]


def test_a_run_that_does_not_end_clean_stops_the_slot_until_it_is_opened_again(state, capsys):
    request(state, "a")
    request(state, "b")
    ranking(state, "a", "b")
    drawn, run = runner(state, [1, 0])
    assert run() == 1 and drawn == ["a"]
    assert (state / "rig/queue/a.md").exists()
    assert run() == rig.EXIT_GATE and drawn == ["a"]
    later = (state / "rig-stopped").stat().st_mtime + 60
    os.utime(state / "rig-open", (later, later))
    assert rig.read_slot(state, NOW)["open"]


def stopped_slot(state, capsys, report, codes=(1, 1, 1)):
    """A slot whose first request exited 1, opened before the stop, and its resume against an arm that is `report`."""
    request(state, "a")
    request(state, "b")
    ranking(state, "a", "b")
    drawn, run = runner(state, codes, report)
    before = NOW.timestamp() - 3600
    os.utime(state / "rig-open", (before, before))
    assert run() == 1 and drawn == ["a"]
    capsys.readouterr()
    return drawn, run, lambda: rig.resume(state, status=lambda: report, now=lambda: NOW)


def test_a_stop_that_left_a_healthy_arm_is_resumed_with_its_request_set_aside(state, capsys):
    """2026-11-25: the arm stood 17 h behind a stop whose cause was fixed on main within the hour."""
    drawn, run, resume = stopped_slot(state, capsys, LANDED, codes=(1, 0))
    assert resume() == 0
    said = json.loads(capsys.readouterr().out)
    assert said["resumed"] and said["aside"] == "a" and said["resumes_left"] == 1
    assert (state / "rig/aside/a.md").exists() and not (state / "rig-stopped").exists()
    assert "slot resumed after" in (state / "rig.md").read_text()
    assert run() == 0 and drawn == ["a", "b"]


@pytest.mark.parametrize("report", [
    READY,   # ready, and not read as landed
    LANDED | {"stack": {"safety": {"xarm": {"estop_ok": True, "latched": True, "controller_error": False, "landed": True}}}},
    LANDED | {"stack": {"safety": {"xarm": {"estop_ok": True, "latched": False, "controller_error": True, "landed": True}}}},
    LANDED | {"stack": {"safety": {"xarm": {"estop_ok": False, "latched": False, "controller_error": False, "landed": True}}}},
])
def test_an_arm_that_is_latched_faulted_or_not_landed_is_never_resumed(state, capsys, report):
    request(state, "a")
    ranking(state, "a")
    (state / "rig-stopped").write_text("2026-11-25 02:50Z request a exited 1 (no run id printed)\n")
    assert rig.resume(state, status=lambda: report, now=lambda: NOW) == rig.EXIT_GATE
    assert (state / "rig-stopped").exists() and (state / "rig/queue/a.md").exists()
    assert not json.loads(capsys.readouterr().out)["resumed"]


def test_one_opening_is_resumed_twice_and_no_more(state, capsys):
    drawn, run, resume = stopped_slot(state, capsys, LANDED)
    request(state, "c")
    ranking(state, "a", "b", "c")
    assert resume() == 0 and run() == 1 and drawn == ["a", "b"]
    assert resume() == 0 and run() == 1 and drawn == ["a", "b", "c"]
    capsys.readouterr()
    assert resume() == rig.EXIT_GATE and "resumed 2 times" in json.loads(capsys.readouterr().out)["why"]
    assert (state / "rig-stopped").exists() and (state / "rig/queue/c.md").exists()


def test_a_slot_that_is_open_or_closed_has_nothing_to_resume(state, capsys):
    assert rig.resume(state, status=lambda: LANDED, now=lambda: NOW) == rig.EXIT_GATE
    (state / "rig-stopped").write_text("2026-11-25 02:50Z request a exited 1\n")
    late = NOW + dt.timedelta(hours=12)
    assert rig.resume(state, status=lambda: LANDED, now=lambda: late) == rig.EXIT_GATE
    assert (state / "rig-stopped").exists()


@pytest.mark.parametrize("report", [
    READY | {"effective": "hardware=mock"},
    READY | {"stack": {"safety": {"xarm": {"estop_ok": False, "latched": False, "controller_error": False}}}},
    READY | {"stack": {"safety": {"xarm": {"estop_ok": True, "latched": True, "controller_error": False}}}},
    READY | {"stack": {"safety": {"xarm": {"estop_ok": True, "latched": False, "controller_error": True}}}},
    READY | {"stack": {"error": "no answer"}},
])
def test_an_arm_that_is_not_ready_is_not_moved_and_stops_the_slot(state, report, capsys):
    request(state, "a")
    ranking(state, "a")
    drawn, run = runner(state, [0], report)
    assert run() == 1 and not drawn and (state / "rig-stopped").exists()


NO_SHEET = "--sheet-at 430,-10: the overhead read no sheet of the print within page.copies same_m of it in 120 s; x"
NO_PAGE = ("18:29:55 [-] run_start r 5 ops\n18:29:55 [xarm] page pen down: hover\n18:30:05 [xarm] page no page pose "
           "yet: waiting\n18:30:55 [xarm] error no page pose for xarm\n18:30:55 [-] run_end xarm: error: no page pose "
           "for xarm\n")


def failing(state, results, report=LANDED, console=""):
    left, sent = iter(results), []

    def act(argv, minutes):
        sent.append(Path(argv[3]).stem)
        return next(left)
    return sent, lambda: rig.run_queue(state, status=lambda: report, act=act, now=lambda: NOW, show=lambda _: console)


def test_a_hover_that_never_moved_is_run_once_more_and_then_set_aside(state, capsys):
    request(state, "a", "repeat: 2\n")
    request(state, "b")
    ranking(state, "a", "b")
    sent, run = failing(state, [(0, ""), (2, NO_SHEET), (2, NO_SHEET), (0, "")])
    assert run() == 0 and len(sent) == 4 and not (state / "rig-stopped").exists()
    assert "set aside after 1 clean run(s)" in (state / "rig/aside/a.md").read_text()
    assert (state / "rig/ran/b.md").exists() and rig.status_report(state, NOW)["aside"] == ["a"]


def test_a_retry_that_ends_clean_finishes_the_request(state, capsys):
    request(state, "a")
    ranking(state, "a")
    _, run = failing(state, [(1, "20261125T030000Z-rig-0a1b"), (0, "")], console="(last 40) ---\n" + NO_PAGE)
    assert run() == 0 and (state / "rig/ran/a.md").exists()


def test_three_requests_set_aside_in_a_row_stop_the_slot(state, capsys):
    for name in "abcd":
        request(state, name)
    ranking(state, *"abcd")
    sent, run = failing(state, [(2, NO_SHEET)] * 8)
    assert run() == 1 and len(sent) == 6 and "3 requests in a row" in (state / "rig-stopped").read_text()


@pytest.mark.parametrize(("report", "output", "console"), [
    (READY, NO_SHEET, ""),   # not read landed
    (LANDED | {"effective": "hardware=mock"}, NO_SHEET, ""),
    (LANDED, "20261125T030000Z-rig-0a1b", NO_PAGE.replace("[xarm] error", "[xarm] op_sent s0001\n18:30 [xarm] error")),
    (LANDED, "20261125T030000Z-rig-0a1b", NO_PAGE.partition("\n")[2]),   # the console's start is cut off
    (LANDED, "20261125T030000Z-rig-0a1b", ""),
    (LANDED, "some other refusal", ""),
])
def test_a_failure_not_shown_to_be_still_is_never_excused(report, output, console):
    assert rig.unmoved(output, report, lambda _: console) is None


def test_nothing_runs_without_an_open_slot_or_past_its_close(state, capsys):
    request(state, "a")
    ranking(state, "a")
    drawn, run = runner(state, [0])
    (state / "rig-open").write_text("2026-11-25T03:02Z\n")   # two minutes left, a three-minute run
    assert run() == 0 and not drawn
    (state / "rig-open").write_text("2026-11-25T02:00Z\n")
    assert run() == rig.EXIT_GATE
    (state / "rig-open").unlink()
    assert run() == rig.EXIT_GATE and not drawn


def test_status_says_what_waits_what_is_unranked_and_how_much_the_arm_was_used(state):
    request(state, "a", "repeat: 2\n")
    ranking(state, "a")
    request(state, "b")
    request(state, "bad", "standoff_mm: 4\n")
    opened = NOW - dt.timedelta(hours=1)
    os.utime(state / "rig-open", (opened.timestamp(), opened.timestamp()))
    (state / "rig.md").write_text("# header\n2026-11-25 02:10Z | abc | run | queue z (4 min declared): --rehearse | 0 "
                                  "| 2.0 min | -\n2026-11-25 02:20Z | abc | run | a check | 0 | 10.0 min | -\n"
                                  "2026-11-24 02:10Z | abc | run | last night | 0 | 30.0 min | -\n")
    report = rig.status_report(state, NOW)
    assert report["slot_open"] and [r["id"] for r in report["ranked"]] == ["a"]
    assert report["declared_min"] == 6 and report["pace"] == 0.5 and report["queued_min"] == 3   # runs take half
    assert report["unranked"] == ["b"] and "bad" in report["refused"] and report["ranking_stale"]
    assert report["arm_min"] == 12 and report["arm_use_percent"] == 20 and report["left_min"] == 570


def test_hold_between_repeats_stops_cleanly_and_persists_progress(state, capsys):
    request(state, "r", "repeat: 3\n")
    ranking(state, "r")
    calls = []

    def act(argv, minutes):
        calls.append(len(calls) + 1)
        if len(calls) == 1:
            (state / "rig/hold").write_text("deploy check\n")
        return 0, f"20261125T03000{len(calls)}Z-rig-0a1b"

    assert rig.run_queue(state, status=lambda: READY, act=act, now=lambda: NOW) == 0
    assert len(calls) == 1 and (state / "rig/queue/r.md").exists() and not (state / "rig-stopped").exists()
    (state / "rig/hold").unlink()
    assert rig.run_queue(state, status=lambda: READY, act=act, now=lambda: NOW) == 0
    assert len(calls) == 3 and (state / "rig/ran/r.md").exists()
    assert not (state / "rig/progress/r.json").exists()


def test_ros_disk_floor_stops_runner_cleanly(state, capsys):
    request(state, "a")
    ranking(state, "a")
    assert rig.run_queue(state, status=lambda: READY, act=None, now=lambda: NOW, disk_free_gb=lambda: 85.0) == 0
    out = json.loads(capsys.readouterr().out)
    assert "85.0 GB free" in out["left"] and not (state / "rig-stopped").exists()


def test_print_stickiness_avoids_restart_within_point_margin(state, capsys):
    request(state, "a", needs="3rl mini")
    request(state, "b", needs="3rl ring")
    request(state, "c", needs="3rl mini")
    (state / "rig/ranking.json").write_text(json.dumps({
        "order": ["a", "b", "c"], "points": {"a": 9, "b": 7, "c": 6},
        "digest": rig.digest(state, ["a", "b", "c"]),
    }))
    order_run, switched = [], []
    stack = dict(READY)

    def act(argv, minutes):
        order_run.append(rig._pick_next(state, rig.runnable(state)[0], rig.read_setup(state),
                                        "stencil-aaaa" if stack["effective"].endswith("stencil-aaaa") else "stencil-bbbb")["id"])
        return 0, "20261125T030000Z-rig-0a1b"

    def switch(slot, pattern):
        switched.append(pattern)
        stack["effective"] = f"hardware=real estop=udp pattern={pattern}"

    assert rig.run_queue(state, status=lambda: stack, act=act, switch=switch, now=lambda: NOW) == 0
    assert order_run == ["a", "c", "b"] and switched == ["stencil-bbbb"]


def test_unmoved_handles_long_console_over_3500_chars():
    long_wait = ("18:29:55 [-] run_start r 5 ops\n"
                 + "18:30:05 [xarm] page no page pose yet: waiting\n" * 120
                 + "18:30:55 [xarm] error no page pose for xarm\n"
                 + "18:30:55 [-] run_end xarm: error: no page pose for xarm\n")
    assert len(long_wait) > 3500
    assert rig.unmoved("20261125T030000Z-rig-0a1b", LANDED, show=lambda _: long_wait) == "no page pose before the first motion"


def test_past_drops_is_capped_and_rank_needed_debounces_small_edits(state):
    done = state / "rig/done"
    done.mkdir(parents=True, exist_ok=True)
    for i in range(15):
        (done / f"20261125T00{i:02d}00Z-drop{i}.md").write_text(f"case\n\ndropped by the panel (r{i})\n")
    assert len(rig.past_drops(state)) == rig.PAST_DROPS_LIMIT

    for i in range(5):
        request(state, f"r{i}", "repeat: 5\n")
    ranking(state, "r0", "r1", "r2", "r3", "r4")
    # 5 requests * 5 repeats * 3 min = 75 min queued (> 60 min): recent ranking debounces even large batches for 90 min.
    recent_ts = (NOW - dt.timedelta(minutes=20)).timestamp()
    os.utime(state / "rig/ranking.json", (recent_ts, recent_ts))
    for i in range(1, 7):
        request(state, f"extra{i}")
    rep = rig.status_report(state, NOW)
    assert rep["ranking_stale"] is True and rep["rank_needed"] is False
    # Once the 90-min debounce window passes, >= RANK_MIN_UNRANKED (6) unranked triggers rank_needed; fewer than 6 waits.
    old_ts = (NOW - dt.timedelta(minutes=120)).timestamp()
    os.utime(state / "rig/ranking.json", (old_ts, old_ts))
    assert rig.status_report(state, NOW)["rank_needed"] is True
    (state / "rig/queue/extra6.md").unlink()
    assert rig.status_report(state, NOW)["rank_needed"] is False


def test_verdict_needed_batches_waiting_requests_and_triggers_on_count_age_or_slot_close(state):
    ran = state / "rig/ran"
    ran.mkdir(parents=True, exist_ok=True)
    recent = (NOW - dt.timedelta(minutes=30)).timestamp()
    for i in range(4):
        p = ran / f"req{i}.md"
        p.write_text("ran\n")
        os.utime(p, (recent, recent))
    # Under 5 fresh requests during an open slot: wait to batch.
    assert rig.status_report(state, NOW)["verdict_needed"] is False
    # 5th request trips VERDICT_MIN_WAITING.
    p5 = ran / "req4.md"
    p5.write_text("ran\n")
    os.utime(p5, (recent, recent))
    assert rig.status_report(state, NOW)["verdict_needed"] is True
    p5.unlink()
    # Oldest waiting >= 3 hours trips VERDICT_MAX_WAIT_MIN.
    old = (NOW - dt.timedelta(minutes=200)).timestamp()
    os.utime(ran / "req0.md", (old, old))
    assert rig.status_report(state, NOW)["verdict_needed"] is True
    os.utime(ran / "req0.md", (recent, recent))
    # Closing the slot flushes any remaining verdicts immediately.
    (state / "rig-open").unlink()
    assert rig.status_report(state, NOW)["verdict_needed"] is True


def test_rank_and_verdict_use_rig_council_profile(state, monkeypatch):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(state / "logs"))
    request(state, "a")
    seen = []

    def ask(prompt, repo, out, cap, *, council="default"):
        seen.append(council)
        return panel_answers(out, *["RANK: a\nVERDICT a: B: Under threshold."] * 3)

    monkeypatch.setattr(rig.panel, "ask_all", ask)
    assert rig.rank(state, 1) == 0
    rig.finish(state, "a", "ran", to="ran")
    assert rig.verdict(state, 1, ask=ask) == 0
    assert seen == ["rig", "rig"]


def test_views_request_records_ros_views_label_instead_of_no_run_id(state, monkeypatch):
    request(state, "vcap", "kind: views\npoints: 0,0\n", needs="3rl ring lit", program=False)
    ranking(state, "vcap")
    monkeypatch.setattr(rig, "utc_stamp", lambda: "20261127T230501Z")
    stack = dict(READY, effective="hardware=real estop=udp pattern=stencil-bbbb")
    assert rig.run_queue(state, status=lambda: stack, act=lambda argv, m: (0, "views captured"),
                         switch=lambda *_: None, now=lambda: NOW) == 0
    rig_md = (state / "rig.md").read_text()
    assert "ros-views/vcap-20261127T230501Z" in rig_md
    assert "no run id printed" not in rig_md


def test_progress_resets_when_rig_setup_changes(state):
    request(state, "r1", "repeat: 3\n", needs="3rl ring lit")
    ranking(state, "r1")
    stack = dict(READY, effective="hardware=real estop=udp pattern=stencil-bbbb")
    calls = []

    def act(argv, minutes):
        calls.append(argv)
        if len(calls) == 1:
            (state / "rig/hold").write_text("tool swap\n")
        return 0, f"20261127T03000{len(calls)}Z-rig-0a1b"

    assert rig.run_queue(state, status=lambda: stack, act=act, switch=lambda *_: None, now=lambda: NOW) == 0
    assert len(rig._load_progress(state, "r1")) == 1
    # Changing the fitted tool or print coordinates in rig/setup.md invalidates the old partial progress.
    (state / "rig/setup.md").write_text(
        "has: 3rl-new mini ring lit palette\nprint mini: stencil-aaaa\nprint ring: stencil-bbbb at 315,-18\n\nNew tool.\n"
    )
    assert rig._load_progress(state, "r1") == []


def test_open_and_close_slot_manage_rig_open_and_hold(state, capsys):
    (state / "rig-stopped").write_text("2026-11-25 18:19Z old stop\n")
    (state / "rig/hold").write_text("old hold\n")
    assert rig.open_slot(state, 3.0, note="owned xArm 7", status=lambda: LANDED, now=lambda: NOW) == 0
    opened = json.loads(capsys.readouterr().out)
    assert opened["opened"] is True and opened["closes"] == "2026-11-25T06:00Z"
    assert not (state / "rig-stopped").exists() and not (state / "rig/hold").exists()
    assert rig.read_slot(state, NOW)["open"] is True

    assert rig.close_slot(state, reason="calibrating new tool", wait_s=1.0, now=lambda: NOW) == 0
    closed = json.loads(capsys.readouterr().out)
    assert closed["closed"] is True and closed["drained"] is True and closed["archived"]
    assert not (state / "rig-open").exists() and (state / "rig/hold").exists()
    assert (state / closed["archived"]).exists()


def test_ranking_not_stale_after_drop_or_finished_request(state, monkeypatch):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(state / "logs"))
    monkeypatch.setattr(rig.panel, "ask_all", lambda prompt, repo, out, cap:
                        panel_answers(out, *["RANK: a b\nDROP: c"] * 3))
    for name in "abc":
        request(state, name)
    assert rig.rank(state, 1) == 0
    ranking = rig.read_ranking(state)
    assert ranking["digest"] == rig.digest(state, ["a", "b"])
    assert ranking["request_digests"] == {i: rig.digest(state, [i]) for i in "ab"}
    assert not rig.status_report(state, NOW)["ranking_stale"]
    rig.finish(state, "a", "ran", to="ran")
    assert not rig.status_report(state, NOW)["ranking_stale"]
    path = state / "rig/queue/b.md"
    original = path.read_text()
    path.write_text(original + "more evidence\n")
    assert rig.status_report(state, NOW)["ranking_stale"]
    path.write_text(original)
    request(state, "d")
    assert rig.status_report(state, NOW)["ranking_stale"]


def test_status_compact_summarizes_past_drops_and_omits_commands(state):
    request(state, "a")
    request(state, "b")
    rig.finish(state, "b", "dropped by the panel (run)\n- member: duplicate", stamp="20261125T010000Z-")
    ranking(state, "a")
    full = rig.status_report(state, NOW)
    compact = rig.status_report(state, NOW, compact=True)
    assert "- member: duplicate" in full["past_drops"][0]["reason"] and full["ranked"][0]["command"]
    assert compact["past_drops"] == [{"id": "b", "reason": "dropped by the panel (run)"}]
    assert compact["ranked"] == [{"id": "a", "minutes": 3}]


@pytest.mark.parametrize("decides", [True, False])
def test_rank_and_verdict_append_telemetry(state, monkeypatch, decides):
    monkeypatch.setenv("TATBOT_LOG_ROOT", str(state / "logs"))
    request(state, "a")
    def ask(prompt, repo, out, cap):
        answer = "RANK: a\nVERDICT a: B: Under the threshold." if decides else None
        return panel_answers(out, answer, answer, answer)
    monkeypatch.setattr(rig.panel, "ask_all", ask)
    assert rig.rank(state, 1) == int(not decides)
    rig.finish(state, "a", "ran", to="ran")
    assert rig.verdict(state, 1, ask=ask) == int(not decides)
    events = [json.loads(line) for line in (state / "telemetry.jsonl").read_text().splitlines()]
    assert [e["kind"] for e in events] == ["rig-rank", "rig-verdict"]
    for e in events:
        assert e["ok"] is decides and e["duration_s"] >= 0 and e["utc"]
        assert (state / "logs" / f"coordinator-{e['kind']}" / e["run_id"] / "result.json").is_file()


# --- gated rig recovery flow


def _short_program(path: Path, strokes: int = 2) -> Path:
    doc = program()
    base = doc["ops"][1]
    doc["ops"] = [doc["ops"][0], *[dict(base, id=f"s{i:04d}") for i in range(strokes)]]
    path.write_text(json.dumps(doc))
    return path


def _recover_cmd_stub(*, snap_ok: bool = True, page_payload: dict | None = None,
                      setup_code: int = 0, draw_code: int = 0, draw_out: str = "20261206T030000Z-rig-0a1b\n"):
    calls: list[list[str]] = []
    page_json = page_payload if page_payload is not None else {
        "pattern_id": "stencil-aaaa", "measured": 10, "lost": 0,
        "base_xyz_mm": [401.2, 88.7, -180.0],
        "sheets": [{"markers": 12, "page": True, "base_xy_mm": [401.2, 88.7]}],
    }

    def cmd_run(argv, timeout_s):
        calls.append(argv)
        sub = tuple(argv[1:3])
        if sub == ("vision", "snapshot"):
            if not snap_ok:
                return 5, json.dumps({"ok": False, "camera": "overhead", "error": "timeout"}), ""
            return 0, json.dumps({"ok": True, "camera": "overhead", "sensor": "overhead_depth_color",
                                  "width": 640, "height": 480, "bytes": 1234, "stamp_ns": 1}), ""
        if sub == ("ros", "page"):
            return 0, json.dumps(page_json), ""
        if sub == ("ros", "setup"):
            return setup_code, "setup ok\n" if setup_code == 0 else "", "" if setup_code == 0 else "station failed\n"
        if sub == ("ros", "draw"):
            return draw_code, draw_out, ""
        raise AssertionError(f"unexpected command: {argv}")

    return calls, cmd_run


def test_recover_plan_emits_four_stages_without_executing_or_mutating(state, capsys):
    prog = _short_program(state / "short.json", strokes=2)
    (state / "rig-open").write_text(
        "2026-11-25T12:30Z\nscripts/tatbot ros up --hardware real --estop udp --page stencil "
        "--pattern stencil-aaaa --probe --rerun\n"
    )
    (state / "rig/hold").write_text("shift hold\n")
    (state / "rig-stopped").write_text("2026-11-25 02:50Z stopped\n")
    called = []
    code = rig.recover(state, plan=True, full=True, program=str(prog), standoff_mm=7.5, no_resume=True,
                       status=lambda: called.append("status") or LANDED,
                       cmd_run=lambda argv, t: called.append(argv) or (0, "", ""))
    assert code == 0 and not called
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["plan"] is True and out["mode"] == "full" and out["no_resume"] is True
    assert [s["stage"] for s in out["stages"]] == [
        "stage1_preflight", "stage2_recalibrate", "stage3_rehearse", "stage4_resume"
    ]
    assert out["stages"][1]["commands"] == [[
        rig.TATBOT, "ros", "setup", "--hardware", "real", "--estop", "udp", "--pattern", "stencil-aaaa", "--rerun",
    ]]
    assert out["stages"][2]["commands"] == [
        [rig.TATBOT, "ros", "status", "--json"],
        [rig.TATBOT, "ros", "page", "--seconds", "5", "--json"],
        [rig.TATBOT, "ros", "draw", str(prog), "--rehearse", "--standoff-mm=7.5"],
        [rig.TATBOT, "ros", "status", "--json"],
    ]
    assert (state / "rig/hold").exists() and (state / "rig-stopped").exists()
    # Without rig-open, --plan notes that Stage 2 flags resolve from live arm_status() at runtime.
    (state / "rig-open").unlink()
    assert rig.recover(state, plan=True, program=str(prog), standoff_mm=8.0) == 0
    offline_plan = json.loads(capsys.readouterr().out)
    assert any("arm_status()" in note for note in offline_plan["notes"])
    assert offline_plan["stages"][1]["commands"][0][:5] == [rig.TATBOT, "ros", "setup", "--hardware", "real"]
    assert offline_plan["stages"][2]["commands"][1] == [
        rig.TATBOT, "ros", "draw", str(prog), "--rehearse", "--standoff-mm=8",
    ]
    # Enforces 6.0..50.0 mm safety bounds even in --plan mode.
    assert rig.recover(state, plan=True, program=str(prog), standoff_mm=4.5) == rig.EXIT_GATE
    assert "standoff_mm" in json.loads(capsys.readouterr().out)["why"]
    assert rig.recover(state, plan=True, program=str(prog), standoff_mm=55.0) == rig.EXIT_GATE
    assert "standoff_mm" in json.loads(capsys.readouterr().out)["why"]


@pytest.mark.parametrize("report", [
    LANDED | {"effective": "hardware=mock"},
    READY,  # landed missing / False
    LANDED | {"stack": {"safety": {"xarm": {"estop_ok": False, "latched": False, "controller_error": False, "landed": True}}}},
    LANDED | {"stack": {"safety": {"xarm": {"estop_ok": True, "latched": True, "controller_error": False, "landed": True}}}},
    LANDED | {"stack": {"safety": {"xarm": {"estop_ok": True, "latched": False, "controller_error": True, "landed": True}}}},
])
def test_recover_stage1_refuses_unhealthy_or_unlanded_arm(state, capsys, report):
    prog = _short_program(state / "short.json")
    (state / "rig/hold").write_text("hold\n")
    (state / "rig-stopped").write_text("stopped\n")
    calls, cmd_run = _recover_cmd_stub()
    code = rig.recover(state, program=str(prog), status=lambda: report, cmd_run=cmd_run, now=lambda: NOW)
    assert code == rig.EXIT_GATE and not calls
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and out["failed_stage"] == "stage1_preflight"
    assert (state / "rig/hold").exists() and (state / "rig-stopped").exists()


@pytest.mark.parametrize("content", [
    None,
    "schema: wrong/1\nframe: xarm/base_link\nobstacles: []\n",
    "schema: tatbot.sim-scene-obstacles/1\nframe: xarm/base_link\nobstacles: []\n",
    ("schema: tatbot.sim-scene-obstacles/1\nframe: xarm/base_link\nobstacles:\n"
     "  - id: bad\n    kind: box\n    center_m: [0, 0, 0]\n    rpy_rad: [0, 0, 0]\n    size_m: [-1, 1, 1]\n"),
])
def test_recover_stage1_refuses_invalid_keepouts_spec(state, capsys, content):
    prog = _short_program(state / "short.json")
    bad_spec = state / "bad-keepouts.yaml"
    if content is not None:
        bad_spec.write_text(content)
    calls, cmd_run = _recover_cmd_stub()
    code = rig.recover(state, program=str(prog), keepouts_path=bad_spec,
                       status=lambda: LANDED, cmd_run=cmd_run, now=lambda: NOW)
    assert code == rig.EXIT_GATE and not calls
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and out["failed_stage"] == "stage1_preflight"


def test_recover_stage1_refuses_program_over_four_strokes_before_motion(state, capsys):
    long_prog = _short_program(state / "long.json", strokes=5)
    calls, cmd_run = _recover_cmd_stub()
    code = rig.recover(state, program=str(long_prog), status=lambda: LANDED, cmd_run=cmd_run, now=lambda: NOW)
    assert code == rig.EXIT_GATE
    assert all(c[1:3] != ["ros", "setup"] and c[1:3] != ["ros", "draw"] for c in calls)
    assert "1 to 4" in json.loads(capsys.readouterr().out)["why"]


def test_recover_setup_refresh_deferred_until_stage3_passes_and_never_mutates_has(state, capsys):
    prog = _short_program(state / "short.json")
    (state / "rig-open").write_text(
        "2026-11-25T12:30Z\nscripts/tatbot ros up --hardware real --estop udp --pattern stencil-bbbb --probe\n"
    )
    ring_landed = LANDED | {"effective": "hardware=real estop=udp pattern=stencil-bbbb"}
    ring_page = {
        "pattern_id": "stencil-bbbb", "measured": 10, "lost": 0,
        "base_xyz_mm": [401.2, 88.7, -180.0],
        "sheets": [{"markers": 12, "page": True, "base_xy_mm": [401.2, 88.7]}],
    }
    initial_setup = (
        "has: lutin-3rl-bugpin mini-36h11 lit palette\n"
        "print mini-36h11: stencil-aaaa at 430,-10\n"
        "print silicone-ring: stencil-bbbb at 396,91\n\n"
        "Keep every operator note.\n"
    )
    (state / "rig/setup.md").write_text(initial_setup)

    # Stage 1 refusal (no program) leaves rig/setup.md completely untouched.
    _, cmd_s1 = _recover_cmd_stub(page_payload=ring_page)
    assert rig.recover(state, status=lambda: ring_landed, cmd_run=cmd_s1, now=lambda: NOW) == rig.EXIT_GATE
    s1_fail = json.loads(capsys.readouterr().out)
    assert s1_fail["stages"]["stage1_preflight"]["proposed_setup_refresh"]["will_update"] is True
    assert (state / "rig/setup.md").read_text() == initial_setup

    # Stage 2 failure leaves rig/setup.md completely untouched.
    _, cmd_s2 = _recover_cmd_stub(page_payload=ring_page, setup_code=2)
    assert rig.recover(state, program=str(prog), status=lambda: ring_landed, cmd_run=cmd_s2, now=lambda: NOW) == 2
    capsys.readouterr()
    assert (state / "rig/setup.md").read_text() == initial_setup

    # Stage 3 failure leaves rig/setup.md completely untouched.
    _, cmd_s3 = _recover_cmd_stub(page_payload=ring_page, draw_code=1)
    assert rig.recover(state, program=str(prog), status=lambda: ring_landed, cmd_run=cmd_s3, now=lambda: NOW) == 1
    capsys.readouterr()
    assert (state / "rig/setup.md").read_text() == initial_setup

    # Once Stages 1-3 pass, only the `at X,Y` coordinate updates; `has:` is NEVER mutated.
    _, cmd_ok = _recover_cmd_stub(page_payload=ring_page)
    code = rig.recover(state, program=str(prog), no_resume=True, status=lambda: ring_landed,
                       cmd_run=cmd_ok, now=lambda: NOW)
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    s1 = out["stages"]["stage1_preflight"]
    assert s1["setup"]["active_stencil"] == "silicone-ring"
    assert s1["setup"]["unseen_print_word"] == "silicone-ring"
    assert s1["proposed_setup_refresh"]["will_update"] is True
    assert out["setup_updated"] is True and out["stages"]["stage4_resume"]["setup_updated"] is True
    refreshed = (state / "rig/setup.md").read_text()
    assert refreshed.splitlines()[0] == "has: lutin-3rl-bugpin mini-36h11 lit palette"
    assert "silicone-ring" not in rig.read_setup(state)["has"]
    assert "print silicone-ring: stencil-bbbb at 401,89" in refreshed
    assert "Keep every operator note." in refreshed


def test_recover_stage2_pins_explicit_real_hardware_flags_and_refuses_non_real_or_missing_pattern(state, capsys):
    prog = _short_program(state / "short.json")
    (state / "rig-open").write_text(
        "2026-11-25T12:30Z\nscripts/tatbot ros up --hardware real --estop udp --relay-addr 192.0.2.5 "
        "--page stencil --pattern stencil-e40b --probe --rerun\n"
    )
    e40b_landed = LANDED | {"effective": "hardware=real estop=udp pattern=stencil-e40b"}
    e40b_page = {"pattern_id": "stencil-e40b", "measured": 10, "lost": 0,
                 "base_xyz_mm": [401.2, 88.7, -180.0], "sheets": [{"page": True, "base_xy_mm": [401.2, 88.7]}]}
    calls_station, cmd_station = _recover_cmd_stub(page_payload=e40b_page, setup_code=0)
    assert rig.recover(state, program=str(prog), no_resume=True, status=lambda: e40b_landed,
                       cmd_run=cmd_station, now=lambda: NOW) == 0
    assert [
        rig.TATBOT, "ros", "setup", "--hardware", "real", "--estop", "udp", "--relay-addr", "192.0.2.5",
        "--pattern", "stencil-e40b", "--rerun", "--from", "station",
    ] in calls_station
    capsys.readouterr()

    # --full omits --from station while preserving explicit real-hardware flags.
    calls_full, cmd_full = _recover_cmd_stub(page_payload=e40b_page, setup_code=2)
    (state / "rig/hold").write_text("hold\n")
    code = rig.recover(state, full=True, program=str(prog), status=lambda: e40b_landed,
                       cmd_run=cmd_full, now=lambda: NOW)
    assert code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and out["failed_stage"] == "stage2_recalibrate" and out["exit_code"] == 2
    assert [
        rig.TATBOT, "ros", "setup", "--hardware", "real", "--estop", "udp", "--relay-addr", "192.0.2.5",
        "--pattern", "stencil-e40b", "--rerun",
    ] in calls_full
    assert not any(c[1:3] == ["ros", "draw"] for c in calls_full)
    assert (state / "rig/hold").exists()

    # Without rig-open, Stage 2 falls back to live arm_status()["effective"] + page_data["pattern_id"].
    (state / "rig-open").unlink()
    no_pat_report = LANDED | {"effective": "hardware=real estop=udp page=stencil"}
    ring_landed = LANDED | {"effective": "hardware=real estop=udp pattern=stencil-bbbb"}
    ring_page = {"pattern_id": "stencil-bbbb", "measured": 10, "lost": 0,
                 "base_xyz_mm": [401.2, 88.7, -180.0], "sheets": [{"page": True, "base_xy_mm": [401.2, 88.7]}]}
    calls_fb, cmd_fb = _recover_cmd_stub(page_payload=ring_page, setup_code=0)
    fb_reports = iter([no_pat_report, ring_landed, ring_landed])
    assert rig.recover(state, program=str(prog), no_resume=True, status=lambda: next(fb_reports),
                       cmd_run=cmd_fb, now=lambda: NOW) == 0
    assert [
        rig.TATBOT, "ros", "setup", "--hardware", "real", "--estop", "udp",
        "--pattern", "stencil-bbbb", "--from", "station",
    ] in calls_fb
    capsys.readouterr()

    # Fail closed in Stage 1 (exit 3) when rig-open requests non-real hardware.
    (state / "rig-open").write_text("2026-11-25T12:30Z\nscripts/tatbot ros up --hardware mock --pattern stencil-e40b\n")
    calls_bad_hw, cmd_bad_hw = _recover_cmd_stub(page_payload=e40b_page)
    assert rig.recover(state, program=str(prog), status=lambda: e40b_landed, cmd_run=cmd_bad_hw, now=lambda: NOW) == rig.EXIT_GATE
    assert not any(c[1:3] == ["ros", "setup"] for c in calls_bad_hw)
    assert "--hardware real" in json.loads(capsys.readouterr().out)["why"]

    # Fail closed in Stage 1 (exit 3) when no --pattern can be resolved anywhere.
    (state / "rig-open").unlink()
    no_pat_page = {"pattern_id": "", "measured": 5, "lost": 0, "sheets": [{"page": True, "base_xy_mm": [400, 90]}]}
    calls_no_pat, cmd_no_pat = _recover_cmd_stub(page_payload=no_pat_page)
    assert rig.recover(state, program=str(prog), status=lambda: no_pat_report,
                       cmd_run=cmd_no_pat, now=lambda: NOW) == rig.EXIT_GATE
    assert not any(c[1:3] == ["ros", "setup"] for c in calls_no_pat)
    assert "--pattern" in json.loads(capsys.readouterr().out)["why"]


def test_recover_stage3_excludes_waiting_requests_and_preserves_rehearsal_flags(state, capsys):
    # Setup holds silicone-ring only; queue holds a waiting mini-36h11 request -> MUST NOT be selected.
    (state / "rig/setup.md").write_text(
        "has: lutin-3rl-bugpin silicone-ring lit palette\n"
        "print mini-36h11: stencil-aaaa at 430,-10\n"
        "print silicone-ring: stencil-bbbb at 396,91\n\n"
        "Only silicone-ring is mounted.\n"
    )
    (state / "rig-open").write_text(
        "2026-11-25T12:30Z\nscripts/tatbot ros up --hardware real --estop udp --pattern stencil-bbbb --rerun\n"
    )
    ring_landed = LANDED | {"effective": "hardware=real estop=udp pattern=stencil-bbbb"}
    ring_page = {"pattern_id": "stencil-bbbb", "measured": 10, "lost": 0,
                 "base_xyz_mm": [401.2, 88.7, -180.0], "sheets": [{"page": True, "base_xy_mm": [401.2, 88.7]}]}
    _short_program(state / "mini.json", strokes=2)
    request(state, "mini_wait", needs="lutin-3rl-bugpin mini-36h11 lit", program="mini.json")
    calls_wait, cmd_wait = _recover_cmd_stub(page_payload=ring_page)
    assert rig.recover(state, status=lambda: ring_landed, cmd_run=cmd_wait, now=lambda: NOW) == rig.EXIT_GATE
    assert not any(c[1:3] == ["ros", "setup"] for c in calls_wait)
    assert "pass --program" in json.loads(capsys.readouterr().out)["why"]

    # Add a runnable silicone-ring request with ends, dry_dips, and standoff_mm=6 -> selected and flags preserved.
    # Stage 3 uses the freshly detected at (401,89) rather than the pre-recovery setup.md at (396,91).
    ring_prog = _short_program(state / "ring.json", strokes=2)
    request(state, "ring_ok", header="standoff_mm: 6\nends: fly\ndry_dips: M4\n",
            needs="lutin-3rl-bugpin silicone-ring lit palette", program="ring.json")
    ranking(state, "ring_ok")
    calls_run, cmd_run = _recover_cmd_stub(page_payload=ring_page)
    assert rig.recover(state, standoff_mm=9.5, no_resume=True, status=lambda: ring_landed,
                       cmd_run=cmd_run, now=lambda: NOW) == 0
    draw_cmds = [c for c in calls_run if c[1:3] == ["ros", "draw"]]
    assert len(draw_cmds) == 1
    assert draw_cmds[0] == [
        rig.TATBOT, "ros", "draw", str(ring_prog), "--rehearse",
        "--standoff-mm=9.5", "--ends=fly", "--dry-dips=M4", "--sheet-at=401,89",
    ]
    capsys.readouterr()

    # `_build_rehearse_cmd` also preserves `at` and replaces existing `--standoff-mm` cleanly without duplicating it.
    # (After the passing recovery above, rig/setup.md's `at` hint updated to 401,89.)
    req_with_at = {"id": "art", "kind": "hover", "program": str(ring_prog), "standoff_mm": 6.0,
                   "ends": "fly", "at": "-15,42", "dry_dips": "M4", "needs": ["silicone-ring"]}
    assert rig._build_rehearse_cmd({"program": str(ring_prog), "standoff_mm": 9.5}, request=req_with_at,
                                   setup=rig.read_setup(state), pattern_id="stencil-bbbb", choose=True) == [
        rig.TATBOT, "ros", "draw", str(ring_prog), "--rehearse",
        "--standoff-mm=9.5", "--ends=fly", "--at=-15,42", "--dry-dips=M4", "--sheet-at=401,89",
    ]

    # Explicit --program gets --sheet-at when post-setup status is unplaced, and omits it when placed.
    calls_exp, cmd_exp = _recover_cmd_stub(page_payload=ring_page)
    assert rig.recover(state, program=str(ring_prog), standoff_mm=8.0, no_resume=True,
                       status=lambda: ring_landed, cmd_run=cmd_exp, now=lambda: NOW) == 0
    exp_draw = [c for c in calls_exp if c[1:3] == ["ros", "draw"]][0]
    assert exp_draw == [
        rig.TATBOT, "ros", "draw", str(ring_prog), "--rehearse", "--standoff-mm=8", "--sheet-at=401,89",
    ]
    capsys.readouterr()

    placed_report = ring_landed | {"page": {"summary": {"last": {"source": "measured", "sheets": []}}}}
    calls_placed, cmd_placed = _recover_cmd_stub(page_payload=ring_page)
    assert rig.recover(state, program=str(ring_prog), standoff_mm=8.0, no_resume=True,
                       status=lambda: placed_report, cmd_run=cmd_placed, now=lambda: NOW) == 0
    placed_draw = [c for c in calls_placed if c[1:3] == ["ros", "draw"]][0]
    assert placed_draw == [rig.TATBOT, "ros", "draw", str(ring_prog), "--rehearse", "--standoff-mm=8"]
    capsys.readouterr()


def test_recover_timeout_decodes_bytes_and_warns_remote_still_running(state, monkeypatch, capsys):
    prog = _short_program(state / "short.json")
    # Direct _run_subprocess test with bytes stdout/stderr on TimeoutExpired (no TypeError).
    monkeypatch.setattr(
        rig.subprocess, "run",
        lambda *a, **k: (_ for _ in ()).throw(
            subprocess.TimeoutExpired(cmd=a[0], timeout=1, output=b"partial \xff out", stderr=b"err bytes")
        ),
    )
    code, out_s, err_s = rig._run_subprocess(["echo", "x"], 1)
    assert code == rig.EXIT_BUSY and isinstance(out_s, str) and isinstance(err_s, str)
    assert "partial" in out_s and "err bytes" in err_s and "timed out after 1s" in err_s

    # Stage 2 timeout surfaces structured JSON with timed_out=True and remote-still-running warning.
    def timeout_stage2(argv, timeout_s):
        if tuple(argv[1:3]) == ("ros", "setup"):
            return rig._run_subprocess(argv, 1800)
        return _recover_cmd_stub()[1](argv, timeout_s)

    code = rig.recover(state, program=str(prog), status=lambda: LANDED, cmd_run=timeout_stage2, now=lambda: NOW)
    assert code == rig.EXIT_BUSY
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False and payload["failed_stage"] == "stage2_recalibrate"
    assert payload["timed_out"] is True and "may still be running on the ros node" in payload["warning"]
    assert payload["stages"]["stage2_recalibrate"]["timed_out"] is True

    # Stage 3 timeout surfaces structured JSON with timed_out=True and remote-still-running warning.
    def timeout_stage3(argv, timeout_s):
        if tuple(argv[1:3]) == ("ros", "draw"):
            return rig._run_subprocess(argv, 600)
        return _recover_cmd_stub()[1](argv, timeout_s)

    code = rig.recover(state, program=str(prog), status=lambda: LANDED, cmd_run=timeout_stage3, now=lambda: NOW)
    assert code == rig.EXIT_BUSY
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False and payload["failed_stage"] == "stage3_rehearse"
    assert payload["timed_out"] is True and "may still be running on the ros node" in payload["warning"]
    assert payload["stages"]["stage3_rehearse"]["timed_out"] is True


def test_recover_stage3_allows_kind_replan_refused_message(state, capsys):
    prog = _short_program(state / "short.json")
    replan_out = (
        "20261206T030000Z-rig-0a1b\n"
        "move: linear path refused; a joint move instead\n"
        "run_end ok\n"
    )
    _, cmd_run = _recover_cmd_stub(draw_code=0, draw_out=replan_out)
    assert rig.recover(state, program=str(prog), no_resume=True, status=lambda: LANDED,
                       cmd_run=cmd_run, now=lambda: NOW) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["stages"]["stage3_rehearse"]["refusal_lines"] == []


@pytest.mark.parametrize(("draw_code", "draw_out", "post_report", "expected_code"), [
    (1, "20261206T030000Z-rig-0a1b\ndraw error\n", LANDED, 1),
    (0, "20261206T030000Z-rig-0a1b\nmove: under the 10 mm obstacle clearance; not sent\n", LANDED, rig.EXIT_GATE),
    (0, "20261206T030000Z-rig-0a1b\nmove: under the 8.5 mm obstacle clearance; not sent\n", LANDED, rig.EXIT_GATE),
    (0, "20261206T030000Z-rig-0a1b\ngoal refused by collision guard\n", LANDED, rig.EXIT_GATE),
    (0, "20261206T030000Z-rig-0a1b\n20:40:28 [xarm] error  no page pose for xarm (page.source stencil)\n", LANDED, rig.EXIT_GATE),
    (0, "20261206T030000Z-rig-0a1b\n20:40:28 [xarm] error  no page pose known\n", LANDED, rig.EXIT_GATE),
    (0, "20261206T030000Z-rig-0a1b\n", LANDED | {"page": {"summary": {"last": {"source": "lost", "sheets": []}}}}, rig.EXIT_GATE),
    (0, "20261206T030000Z-rig-0a1b\n", READY, rig.EXIT_GATE),  # post-run not landed
    (0, "20261206T030000Z-rig-0a1b\n",
     LANDED | {"stack": {"safety": {"xarm": {"estop_ok": True, "latched": True, "controller_error": False, "landed": True}}}},
     rig.EXIT_GATE),
])
def test_recover_stage3_stops_on_rehearsal_refusal_tracking_loss_or_unhealthy_post_arm(
    state, capsys, draw_code, draw_out, post_report, expected_code
):
    prog = _short_program(state / "short.json")
    (state / "rig/hold").write_text("hold\n")
    (state / "rig-stopped").write_text("stopped\n")
    reports = iter([LANDED, LANDED, post_report])
    _, cmd_run = _recover_cmd_stub(draw_code=draw_code, draw_out=draw_out)
    code = rig.recover(state, program=str(prog), status=lambda: next(reports), cmd_run=cmd_run, now=lambda: NOW)
    assert code == expected_code
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and out["failed_stage"] == "stage3_rehearse"
    assert (state / "rig/hold").exists() and (state / "rig-stopped").exists()


def test_recover_stage4_sets_aside_stopping_request_logs_resumes_and_never_fabricates_rig_open(state, capsys):
    _short_program(state / "short.json")
    request(state, "shortreq", program="short.json")
    request(state, "badreq", program="short.json")
    ranking(state, "shortreq", "badreq")
    (state / "rig-open").unlink()
    (state / "rig/hold").write_text("physical bump\n")
    (state / "rig-stopped").write_text("2026-11-25 02:50Z request badreq exited 1 (20261125T024900Z-rig-beef)\n")
    # Even if rig/resumes already has MAX_RESUMES entries, operator-triggered recover is allowed.
    (state / "rig/resumes").write_text(
        "2026-11-25T01:00:00+00:00 earlier stop 1\n"
        "2026-11-25T02:00:00+00:00 earlier stop 2\n"
    )
    _, cmd_run = _recover_cmd_stub()
    code = rig.recover(state, status=lambda: LANDED, cmd_run=cmd_run, now=lambda: NOW)
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    s4 = out["stages"]["stage4_resume"]
    assert out["ok"] is True and s4["resumed"] is True
    assert s4["cleared"] == ["rig/hold", "rig-stopped"]
    assert s4["aside"] == "badreq" and s4["resumes_logged"] is True
    assert s4["max_resumes_enforced"] is False
    assert s4["slot_open"] is False and s4["rig_open_exists"] is False
    assert not (state / "rig/hold").exists() and not (state / "rig-stopped").exists()
    assert not (state / "rig-open").exists()
    assert not (state / "rig/queue/badreq.md").exists() and (state / "rig/aside/badreq.md").exists()
    resumes_lines = (state / "rig/resumes").read_text().splitlines()
    assert len(resumes_lines) == 3 and resumes_lines[-1].startswith("2026-11-25T03:00:00+00:00 ")
    assert "request badreq exited 1" in resumes_lines[-1]
    assert "rig recover (station)" in (state / "rig.md").read_text() and "aside badreq" in (state / "rig.md").read_text()


def test_recover_stage4_reports_open_slot_when_rig_open_is_valid(state, capsys):
    prog = _short_program(state / "short.json")
    (state / "rig/hold").write_text("hold\n")
    (state / "rig-stopped").write_text("2026-11-25 02:50Z stopped\n")
    _, cmd_run = _recover_cmd_stub()
    assert rig.recover(state, program=str(prog), status=lambda: LANDED, cmd_run=cmd_run, now=lambda: NOW) == 0
    s4 = json.loads(capsys.readouterr().out)["stages"]["stage4_resume"]
    assert s4["resumed"] is True and s4["slot_open"] is True and s4["rig_open_exists"] is True


def test_recover_stage1_fails_on_snapshot_error_unseen_stencil_or_missing_program(state, capsys):
    prog = _short_program(state / "short.json")
    _, bad_snap = _recover_cmd_stub(snap_ok=False)
    assert rig.recover(state, program=str(prog), status=lambda: LANDED, cmd_run=bad_snap, now=lambda: NOW) == 5
    assert json.loads(capsys.readouterr().out)["failed_stage"] == "stage1_preflight"

    unseen_page = {"pattern_id": "stencil-aaaa", "measured": 0, "lost": 5, "sheets": []}
    _, unseen_cmd = _recover_cmd_stub(page_payload=unseen_page)
    assert rig.recover(state, program=str(prog), status=lambda: LANDED, cmd_run=unseen_cmd, now=lambda: NOW) == rig.EXIT_GATE
    assert "no stencil" in json.loads(capsys.readouterr().out)["why"]
    # With --full, overhead re-registration is part of Stage 2 so unseen stencil before Stage 2 is allowed.
    _, full_cmd = _recover_cmd_stub(page_payload=unseen_page)
    assert rig.recover(state, full=True, program=str(prog), no_resume=True,
                       status=lambda: LANDED, cmd_run=full_cmd, now=lambda: NOW) == 0
    capsys.readouterr()

    # No explicit --program and no valid short queued program stops before Stage 2.
    calls, ok_cmd = _recover_cmd_stub()
    assert rig.recover(state, status=lambda: LANDED, cmd_run=ok_cmd, now=lambda: NOW) == rig.EXIT_GATE
    assert not any(c[1:3] == ["ros", "setup"] for c in calls)
    assert "pass --program" in json.loads(capsys.readouterr().out)["why"]


def test_recover_cli_dry_run_alias(state, monkeypatch, capsys):
    monkeypatch.setattr(rig, "STATE", state)
    assert rig.main(["recover", "--dry-run", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["plan"] is True and out["program_resolved"] is False


def test_recover_no_resume_preserves_hold_and_stopped(state, capsys):
    prog = _short_program(state / "short.json")
    (state / "rig/hold").write_text("operator hold\n")
    (state / "rig-stopped").write_text("2026-11-25 02:50Z stopped\n")
    _, cmd_run = _recover_cmd_stub()
    code = rig.recover(state, program=str(prog), no_resume=True, status=lambda: LANDED,
                       cmd_run=cmd_run, now=lambda: NOW)
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    s4 = out["stages"]["stage4_resume"]
    assert s4["resumed"] is False and s4["no_resume"] is True and s4["cleared"] == []
    assert (state / "rig/hold").exists() and (state / "rig-stopped").exists()


def test_recover_refuses_when_another_runner_holds_lock(state, capsys):
    prog = _short_program(state / "short.json")
    with rig.one_runner(state) as mine:
        assert mine
        code = rig.recover(state, program=str(prog), status=lambda: LANDED, now=lambda: NOW)
    assert code == rig.EXIT_BUSY
    assert "another runner" in json.loads(capsys.readouterr().out)["why"]


# --- RIG-RECOVER-HARDEN1 (a90e N1-N7 & N9)


def test_recover_n1_excludes_stopping_request_from_stage3_candidates(state, capsys):
    # Both requests share the same short program; badreq is ranked first AND named in rig-stopped.
    _short_program(state / "shared.json", strokes=2)
    request(state, "badreq", header="standoff_mm: 6\n", needs="3rl mini", program="shared.json")
    request(state, "goodreq", header="standoff_mm: 8\n", needs="3rl mini", program="shared.json")
    ranking(state, "badreq", "goodreq")
    (state / "rig-stopped").write_text("2026-11-25 02:50Z request badreq exited 1 (20261125T024900Z-rig-beef)\n")
    page_a = {"pattern_id": "stencil-aaaa", "measured": 10, "lost": 0,
              "base_xyz_mm": [430.0, -10.0, -180.0], "sheets": [{"page": True, "base_xy_mm": [430.0, -10.0]}]}
    _, cmd_run = _recover_cmd_stub(page_payload=page_a)
    code = rig.recover(state, no_resume=True, status=lambda: LANDED, cmd_run=cmd_run, now=lambda: NOW)
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["stages"]["stage1_preflight"]["program"]["request_id"] == "goodreq"

    # When the stopping request is the only runnable candidate (no baseline.json), Stage 1 refuses.
    (state / "rig/queue/goodreq.md").unlink()
    calls_only, cmd_only = _recover_cmd_stub(page_payload=page_a)
    code_only = rig.recover(state, no_resume=True, status=lambda: LANDED, cmd_run=cmd_only, now=lambda: NOW)
    assert code_only == rig.EXIT_GATE
    assert not any(c[1:3] == ["ros", "setup"] for c in calls_only)
    assert "pass --program" in json.loads(capsys.readouterr().out)["why"]


def test_recover_n2_preserves_higher_request_standoff(state, capsys):
    # Direct override check: never lowers below existing standoff, never lowers below MIN_STANDOFF_MM.
    base_eq = [rig.TATBOT, "ros", "draw", "p.json", "--rehearse", "--standoff-mm=10", "--ends=stop"]
    assert rig._apply_standoff_override(base_eq, 8.0) == [
        rig.TATBOT, "ros", "draw", "p.json", "--rehearse", "--standoff-mm=10", "--ends=stop",
    ]
    base_sp = [rig.TATBOT, "ros", "draw", "p.json", "--rehearse", "--standoff-mm", "12", "--ends=stop"]
    assert rig._apply_standoff_override(base_sp, 8.0) == [
        rig.TATBOT, "ros", "draw", "p.json", "--rehearse", "--standoff-mm=12", "--ends=stop",
    ]
    assert rig._apply_standoff_override(base_eq, 12.5) == [
        rig.TATBOT, "ros", "draw", "p.json", "--rehearse", "--standoff-mm=12.5", "--ends=stop",
    ]

    # End-to-end: request with standoff_mm: 10 rehearses at 10 mm even when recover default is 8 mm.
    prog = _short_program(state / "high.json", strokes=2)
    request(state, "highreq", header="standoff_mm: 10\n", needs="3rl mini", program="high.json")
    ranking(state, "highreq")
    page_a = {"pattern_id": "stencil-aaaa", "measured": 10, "lost": 0,
              "base_xyz_mm": [430.0, -10.0, -180.0], "sheets": [{"page": True, "base_xy_mm": [430.0, -10.0]}]}
    calls, cmd_run = _recover_cmd_stub(page_payload=page_a)
    code = rig.recover(state, standoff_mm=8.0, no_resume=True, status=lambda: LANDED, cmd_run=cmd_run, now=lambda: NOW)
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["stages"]["stage1_preflight"]["program"]["standoff_mm"] == 10.0
    assert out["stages"]["stage3_rehearse"]["standoff_mm"] == 10.0
    draw_cmd = [c for c in calls if c[1:3] == ["ros", "draw"]][0]
    assert draw_cmd == [rig.TATBOT, "ros", "draw", str(prog), "--rehearse", "--standoff-mm=10"]


def test_recover_n3_refuses_pattern_mismatch_between_rig_open_live_and_page(state, capsys):
    prog = _short_program(state / "short.json")
    page_a = {"pattern_id": "stencil-aaaa", "measured": 5, "lost": 0, "sheets": [{"page": True, "base_xy_mm": [430, -10]}]}
    page_b = {"pattern_id": "stencil-bbbb", "measured": 5, "lost": 0, "sheets": [{"page": True, "base_xy_mm": [396, 91]}]}
    live_b = LANDED | {"effective": "hardware=real estop=udp pattern=stencil-bbbb"}
    live_no_pat = LANDED | {"effective": "hardware=real estop=udp page=stencil"}

    # rig-open has stencil-aaaa while live stack + page switched mid-slot to stencil-bbbb -> refuse exit 3.
    calls1, cmd1 = _recover_cmd_stub(page_payload=page_b)
    assert rig.recover(state, program=str(prog), status=lambda: live_b, cmd_run=cmd1, now=lambda: NOW) == rig.EXIT_GATE
    assert not any(c[1:3] == ["ros", "setup"] for c in calls1)
    assert "disagrees" in json.loads(capsys.readouterr().out)["why"]

    # rig-open has stencil-aaaa, live effective omits pattern, page scan reports stencil-bbbb -> refuse exit 3.
    calls2, cmd2 = _recover_cmd_stub(page_payload=page_b)
    assert rig.recover(state, program=str(prog), status=lambda: live_no_pat, cmd_run=cmd2, now=lambda: NOW) == rig.EXIT_GATE
    assert not any(c[1:3] == ["ros", "setup"] for c in calls2)
    assert "disagrees" in json.loads(capsys.readouterr().out)["why"]

    # rig-open and live agree on stencil-aaaa, but page scan reports stencil-bbbb -> refuse exit 3.
    calls3, cmd3 = _recover_cmd_stub(page_payload=page_b)
    assert rig.recover(state, program=str(prog), status=lambda: LANDED, cmd_run=cmd3, now=lambda: NOW) == rig.EXIT_GATE
    assert not any(c[1:3] == ["ros", "setup"] for c in calls3)
    assert "disagrees" in json.loads(capsys.readouterr().out)["why"]

    # rig-open absent, live reports stencil-aaaa while page reports stencil-bbbb -> refuse exit 3.
    (state / "rig-open").unlink()
    calls4, cmd4 = _recover_cmd_stub(page_payload=page_b)
    assert rig.recover(state, program=str(prog), status=lambda: LANDED, cmd_run=cmd4, now=lambda: NOW) == rig.EXIT_GATE
    assert not any(c[1:3] == ["ros", "setup"] for c in calls4)
    assert "disagrees" in json.loads(capsys.readouterr().out)["why"]

    # Matching pattern passes cleanly.
    _, cmd_ok = _recover_cmd_stub(page_payload=page_a)
    assert rig.recover(state, program=str(prog), no_resume=True, status=lambda: LANDED, cmd_run=cmd_ok, now=lambda: NOW) == 0
    capsys.readouterr()


def test_recover_n4_filters_stage3_candidates_to_active_setup_pattern(state, capsys):
    # Setup holds BOTH mini (stencil-aaaa) and ring (stencil-bbbb); active stack is mini (stencil-aaaa).
    _short_program(state / "ring.json", strokes=2)
    _short_program(state / "mini.json", strokes=2)
    request(state, "ring_req", needs="3rl ring", program="ring.json")
    request(state, "mini_req", needs="3rl mini", program="mini.json")
    ranking(state, "ring_req", "mini_req")
    page_a = {"pattern_id": "stencil-aaaa", "measured": 10, "lost": 0,
              "base_xyz_mm": [430.0, -10.0, -180.0], "sheets": [{"page": True, "base_xy_mm": [430.0, -10.0]}]}
    _, cmd_run = _recover_cmd_stub(page_payload=page_a)
    assert rig.recover(state, no_resume=True, status=lambda: LANDED, cmd_run=cmd_run, now=lambda: NOW) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["stages"]["stage1_preflight"]["program"]["request_id"] == "mini_req"

    # If only the other print's request remains, Stage 1 fails closed.
    (state / "rig/queue/mini_req.md").unlink()
    calls_none, cmd_none = _recover_cmd_stub(page_payload=page_a)
    assert rig.recover(state, no_resume=True, status=lambda: LANDED, cmd_run=cmd_none, now=lambda: NOW) == rig.EXIT_GATE
    assert not any(c[1:3] == ["ros", "setup"] for c in calls_none)
    capsys.readouterr()

    # A print-agnostic request (print_of == None) remains eligible.
    request(state, "any_req", needs="3rl", program="mini.json")
    ranking(state, "ring_req", "any_req")
    _, cmd_any = _recover_cmd_stub(page_payload=page_a)
    assert rig.recover(state, no_resume=True, status=lambda: LANDED, cmd_run=cmd_any, now=lambda: NOW) == 0
    assert json.loads(capsys.readouterr().out)["stages"]["stage1_preflight"]["program"]["request_id"] == "any_req"


def test_recover_n5_uses_fresh_at_in_stage3_and_rereads_page_after_full(state, capsys):
    # Sheet shifted 80 mm (> 50 mm same_m) from 396,91 to 476,91.
    (state / "rig-open").write_text(
        "2026-11-25T12:30Z\nscripts/tatbot ros up --hardware real --estop udp --pattern stencil-bbbb --rerun\n"
    )
    ring_landed = LANDED | {"effective": "hardware=real estop=udp pattern=stencil-bbbb"}
    ring_prog = _short_program(state / "ring.json", strokes=2)
    request(state, "ring_req", needs="3rl ring", program="ring.json")
    ranking(state, "ring_req")
    shifted_page = {"pattern_id": "stencil-bbbb", "measured": 8, "lost": 0,
                    "base_xyz_mm": [476.3, 91.2, -180.0], "sheets": [{"page": True, "base_xy_mm": [476.3, 91.2]}]}

    # Station mode: Stage 3 gets freshly detected --sheet-at=476,91, while setup.md stays 396,91 if draw fails.
    calls_fail, cmd_fail = _recover_cmd_stub(page_payload=shifted_page, draw_code=1)
    assert rig.recover(state, no_resume=True, status=lambda: ring_landed, cmd_run=cmd_fail, now=lambda: NOW) == 1
    draw_fail = [c for c in calls_fail if c[1:3] == ["ros", "draw"]][0]
    assert "--sheet-at=476,91" in draw_fail
    assert "at 396,91" in (state / "rig/setup.md").read_text()
    capsys.readouterr()

    # --full mode: Stage 1 sees stale/unseen pre-registration page; after Stage 2 re-registration,
    # recovery re-reads `ros page` and uses the post-Stage-2 coordinate (485,97) for Stage 3 and deferred write.
    page_reads = iter([
        {"pattern_id": "stencil-bbbb", "measured": 0, "lost": 5, "sheets": []},
        {"pattern_id": "stencil-bbbb", "measured": 10, "lost": 0,
         "base_xyz_mm": [485.4, 96.6, -180.0], "sheets": [{"page": True, "base_xy_mm": [485.4, 96.6]}]},
    ])
    full_calls: list[list[str]] = []

    def full_cmd_run(argv, timeout_s):
        full_calls.append(argv)
        sub = tuple(argv[1:3])
        if sub == ("vision", "snapshot"):
            return 0, json.dumps({"ok": True, "camera": "overhead", "sensor": "overhead_depth_color",
                                  "width": 640, "height": 480, "bytes": 1234, "stamp_ns": 1}), ""
        if sub == ("ros", "page"):
            return 0, json.dumps(next(page_reads)), ""
        if sub == ("ros", "setup"):
            return 0, "setup ok\n", ""
        if sub == ("ros", "draw"):
            assert "at 396,91" in (state / "rig/setup.md").read_text()  # deferred until after Stage 3 passes
            return 0, "20261206T030000Z-rig-0a1b\n", ""
        raise AssertionError(f"unexpected command: {argv}")

    code = rig.recover(state, full=True, program=str(ring_prog), no_resume=True,
                       status=lambda: ring_landed, cmd_run=full_cmd_run, now=lambda: NOW)
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert [tuple(c[1:3]) for c in full_calls] == [
        ("vision", "snapshot"), ("ros", "page"), ("ros", "setup"), ("ros", "page"), ("ros", "draw"),
    ]
    assert "--sheet-at=485,97" in full_calls[4]
    assert out["setup_updated"] is True
    assert "print ring: stencil-bbbb at 485,97" in (state / "rig/setup.md").read_text()


def test_recover_n5_full_post_setup_page_failure_fails_closed_before_draw(state, capsys):
    (state / "rig-open").write_text(
        "2026-11-25T12:30Z\nscripts/tatbot ros up --hardware real --estop udp --pattern stencil-bbbb --rerun\n"
    )
    ring_landed = LANDED | {"effective": "hardware=real estop=udp pattern=stencil-bbbb"}
    ring_prog = _short_program(state / "ring.json", strokes=2)
    fail_page_calls: list[list[str]] = []
    page_results = iter([
        (0, json.dumps({"pattern_id": "stencil-bbbb", "measured": 0, "lost": 5, "sheets": []}), ""),
        (5, "", "page watch failed\n"),
    ])

    def full_page_fail(argv, timeout_s):
        fail_page_calls.append(argv)
        sub = tuple(argv[1:3])
        if sub == ("vision", "snapshot"):
            return 0, json.dumps({"ok": True, "camera": "overhead", "sensor": "overhead_depth_color",
                                  "width": 640, "height": 480, "bytes": 1234, "stamp_ns": 1}), ""
        if sub == ("ros", "page"):
            return next(page_results)
        if sub == ("ros", "setup"):
            return 0, "setup ok\n", ""
        raise AssertionError(f"unexpected command: {argv}")

    code_pf = rig.recover(state, full=True, program=str(ring_prog), no_resume=True,
                          status=lambda: ring_landed, cmd_run=full_page_fail, now=lambda: NOW)
    assert code_pf == 5
    assert not any(c[1:3] == ["ros", "draw"] for c in fail_page_calls)
    assert "post-setup page scan failed" in json.loads(capsys.readouterr().out)["why"]


def test_recover_n6_double_space_no_page_pose_and_unmoved_formats():
    # Real client._print_event emits two spaces when op_id is empty.
    assert rig.RECOVER_TRACKING_FAULT.search("20:40:28 [xarm] error  no page pose for xarm (page.source stencil)")
    assert rig.RECOVER_TRACKING_FAULT.search("20:40:28 [xarm] error  no page pose known")
    assert rig.RECOVER_TRACKING_FAULT.search("--sheet-at 430,-10: the overhead read no sheet of the print")
    assert not rig.RECOVER_TRACKING_FAULT.search("20:40:28 [xarm] page  no page pose yet: waiting")

    # UNMOVED_LINE matches both single-space ros-draw consoles and double-space ros-cli consoles,
    # while still rejecting any line carrying an op_id between kind and text.
    double_space_console = (
        "18:29:55 [-] run_start  20261125T030000Z-rig-0a1b 5 ops\n"
        "18:29:55 [xarm] page  pen down: hover\n"
        "18:29:55 [xarm] page  resource true_black: true_black in lutin-3rl\n"
        "18:30:05 [xarm] page  no page pose yet: waiting\n"
        "18:30:55 [xarm] error  no page pose for xarm (page.source stencil)\n"
        "18:30:55 [-] run_end  xarm: error: no page pose for xarm (page.source stencil)\n"
    )
    assert rig.unmoved("20261125T030000Z-rig-0a1b", LANDED, show=lambda _: double_space_console) == (
        "no page pose before the first motion"
    )
    with_op = double_space_console.replace("[xarm] error  no page pose", "[xarm] page s0001 pen down: hover\n18:30:55 [xarm] error  no page pose")
    assert rig.unmoved("20261125T030000Z-rig-0a1b", LANDED, show=lambda _: with_op) is None


def test_recover_n7_gates_stage3_on_post_setup_readiness_tracks_and_status_timeout(state, monkeypatch, capsys):
    prog = _short_program(state / "short.json")
    page_a = {"pattern_id": "stencil-aaaa", "measured": 10, "lost": 0,
              "base_xyz_mm": [430.0, -10.0, -180.0], "sheets": [{"page": True, "base_xy_mm": [430.0, -10.0]}]}

    # Post-Stage-2 arm not landed -> Stage 3 fails closed before dispatching draw.
    calls_unlanded, cmd_unlanded = _recover_cmd_stub(page_payload=page_a)
    reports_unlanded = iter([LANDED, READY])
    code = rig.recover(state, program=str(prog), status=lambda: next(reports_unlanded),
                       cmd_run=cmd_unlanded, now=lambda: NOW)
    assert code == rig.EXIT_GATE
    assert not any(c[1:3] == ["ros", "draw"] for c in calls_unlanded)
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and out["failed_stage"] == "stage3_rehearse" and "not landed" in out["why"]

    # Post-Stage-2 stack tracks wrong print -> Stage 3 fails closed before dispatching draw.
    wrong_print = LANDED | {"effective": "hardware=real estop=udp pattern=stencil-bbbb"}
    calls_wrong, cmd_wrong = _recover_cmd_stub(page_payload=page_a)
    reports_wrong = iter([LANDED, wrong_print])
    code = rig.recover(state, program=str(prog), status=lambda: next(reports_wrong),
                       cmd_run=cmd_wrong, now=lambda: NOW)
    assert code == rig.EXIT_GATE
    assert not any(c[1:3] == ["ros", "draw"] for c in calls_wrong)
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and out["failed_stage"] == "stage3_rehearse" and "tracks" in out["why"]

    # arm_status() catches subprocess.TimeoutExpired cleanly and surfaces timed_out=True.
    monkeypatch.setattr(
        rig.subprocess, "run",
        lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd=a[0], timeout=120)),
    )
    timed = rig.arm_status()
    assert timed.get("timed_out") is True and rig.not_ready(timed) is not None

    # Hung arm_status() in Stage 1 returns structured JSON with timed_out=True and EXIT_BUSY.
    code_s1 = rig.recover(state, program=str(prog), status=rig.arm_status,
                          cmd_run=_recover_cmd_stub(page_payload=page_a)[1], now=lambda: NOW)
    assert code_s1 == rig.EXIT_BUSY
    out_s1 = json.loads(capsys.readouterr().out)
    assert out_s1["ok"] is False and out_s1["failed_stage"] == "stage1_preflight" and out_s1["timed_out"] is True

    # Hung arm_status() post-Stage-2 returns structured JSON with timed_out=True and never dispatches draw.
    calls_t2, cmd_t2 = _recover_cmd_stub(page_payload=page_a)
    reports_t2 = iter([LANDED, rig.arm_status()])
    code_s2 = rig.recover(state, program=str(prog), status=lambda: next(reports_t2), cmd_run=cmd_t2, now=lambda: NOW)
    assert code_s2 == rig.EXIT_BUSY
    assert not any(c[1:3] == ["ros", "draw"] for c in calls_t2)
    out_s2 = json.loads(capsys.readouterr().out)
    assert out_s2["ok"] is False and out_s2["failed_stage"] == "stage3_rehearse" and out_s2["timed_out"] is True

    # Hung arm_status() post-Stage-3 draw returns structured JSON with timed_out=True and EXIT_BUSY.
    _, cmd_t3 = _recover_cmd_stub(page_payload=page_a)
    reports_t3 = iter([LANDED, LANDED, rig.arm_status()])
    code_s3 = rig.recover(state, program=str(prog), status=lambda: next(reports_t3), cmd_run=cmd_t3, now=lambda: NOW)
    assert code_s3 == rig.EXIT_BUSY
    out_s3 = json.loads(capsys.readouterr().out)
    assert out_s3["ok"] is False and out_s3["failed_stage"] == "stage3_rehearse" and out_s3["timed_out"] is True


def test_recover_n9_targeted_deferred_setup_write_preserves_concurrent_edits(state, capsys):
    (state / "rig-open").write_text(
        "2026-11-25T12:30Z\nscripts/tatbot ros up --hardware real --estop udp --pattern stencil-bbbb --rerun\n"
    )
    ring_landed = LANDED | {"effective": "hardware=real estop=udp pattern=stencil-bbbb"}
    prog = _short_program(state / "ring.json", strokes=2)
    setup_path = state / "rig/setup.md"
    setup_path.write_text(
        "has: 3rl mini ring lit palette\n"
        "print mini: stencil-aaaa\n"
        "print ring: stencil-bbbb at 396,91\n\n"
        "Initial note.\n"
    )

    def cmd_with_concurrent_edit(argv, timeout_s):
        sub = tuple(argv[1:3])
        if sub == ("vision", "snapshot"):
            return 0, json.dumps({"ok": True, "camera": "overhead", "sensor": "overhead_depth_color",
                                  "width": 640, "height": 480, "bytes": 1234, "stamp_ns": 1}), ""
        if sub == ("ros", "page"):
            return 0, json.dumps({"pattern_id": "stencil-bbbb", "measured": 10, "lost": 0,
                                  "base_xyz_mm": [412.2, 84.8, -180.0],
                                  "sheets": [{"page": True, "base_xy_mm": [412.2, 84.8]}]}), ""
        if sub == ("ros", "setup"):
            # Simulate an owner editing setup.md while Stage 2 runs.
            setup_path.write_text(
                "has: 3rl mini ring lit palette clean-skin\n"
                "print mini: stencil-aaaa\n"
                "print ring: stencil-bbbb at 396,91\n"
                "print arm: stencil-cccc at 200,50\n\n"
                "Concurrent owner note during recovery.\n"
            )
            return 0, "setup ok\n", ""
        if sub == ("ros", "draw"):
            return 0, "20261206T030000Z-rig-0a1b\n", ""
        raise AssertionError(f"unexpected command: {argv}")

    code = rig.recover(state, program=str(prog), no_resume=True, status=lambda: ring_landed,
                       cmd_run=cmd_with_concurrent_edit, now=lambda: NOW)
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["setup_updated"] is True
    final_text = setup_path.read_text()
    assert "has: 3rl mini ring lit palette clean-skin\n" in final_text
    assert "print ring: stencil-bbbb at 412,85\n" in final_text
    assert "print arm: stencil-cccc at 200,50\n" in final_text
    assert "Concurrent owner note during recovery.\n" in final_text

    # If the owner concurrently changed the print's pattern id, the targeted patch refuses to clobber it.
    setup_path.write_text("has: 3rl ring\nprint ring: stencil-bbbb at 396,91\n\nNote.\n")

    def cmd_pattern_swapped(argv, timeout_s):
        if tuple(argv[1:3]) == ("ros", "setup"):
            setup_path.write_text("has: 3rl ring\nprint ring: stencil-zzzz at 100,200\n\nSwapped.\n")
            return 0, "setup ok\n", ""
        return cmd_with_concurrent_edit(argv, timeout_s)

    assert rig.recover(state, program=str(prog), no_resume=True, status=lambda: ring_landed,
                       cmd_run=cmd_pattern_swapped, now=lambda: NOW) == 0
    assert json.loads(capsys.readouterr().out)["setup_updated"] is False
    assert "print ring: stencil-zzzz at 100,200\n" in setup_path.read_text()


# --- RIG-RECOVER-ARTIFACT1: structured run logs & snapshots under <log-root>/rig-recover/


def test_recover_plan_creates_no_runlog_directory(state, capsys):
    log_root = state / "logs"
    prog = _short_program(state / "short.json", strokes=2)
    assert rig.recover(state, plan=True, program=str(prog), standoff_mm=8.0) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["plan"] is True
    assert "run_id" not in out and "log_dir" not in out
    assert not log_root.exists()


def test_recover_runlog_archives_artifacts_snapshot_file_and_indexes(state, capsys):
    import base64

    import tatbot_runlog as rl

    prog = _short_program(state / "short.json", strokes=2)
    (state / "rig/hold").write_text("bump\n")
    local_snap = state / "overhead-frame.jpg"
    jpeg_bytes = b"\xff\xd8\xff\xe0FAKEJPEGDATA\xff\xd9"
    local_snap.write_bytes(jpeg_bytes)

    def cmd_with_local_snap(argv, timeout_s):
        sub = tuple(argv[1:3])
        if sub == ("vision", "snapshot"):
            return 0, json.dumps({
                "ok": True, "camera": "overhead", "sensor": "overhead_depth_color",
                "width": 640, "height": 480, "bytes": len(jpeg_bytes), "stamp_ns": 42,
                "path": str(local_snap),
            }), ""
        return _recover_cmd_stub()[1](argv, timeout_s)

    code = rig.recover(state, program=str(prog), status=lambda: LANDED,
                       cmd_run=cmd_with_local_snap, now=lambda: NOW)
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    run_id = out["run_id"]
    assert rig.RUN_ID.fullmatch(run_id)
    run_dir = Path(out["log_dir"])
    assert run_dir == state / "logs" / "rig-recover" / run_id
    assert run_dir.is_dir()

    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["workflow"] == "rig-recover"
    assert meta["run_id"] == run_id
    assert meta["status"] == "ok" and meta["exit_code"] == 0
    assert meta["counters"]["console_bytes"] > 0
    artifact_names = {a["name"] for a in meta["artifacts"]}
    assert {"recover.json", "stage1-overhead.jpg"} <= artifact_names

    archived_json = json.loads((run_dir / "recover.json").read_text())
    assert archived_json == out
    assert (run_dir / "stage1-overhead.jpg").read_bytes() == jpeg_bytes
    assert out["stages"]["stage1_preflight"]["snapshot"]["artifact"] == "stage1-overhead.jpg"

    events = [json.loads(line) for line in (run_dir / "run.jsonl").read_text().splitlines()]
    kinds = [ev["kind"] for ev in events]
    assert "run.start" in kinds and "run.end" in kinds
    assert "recover.start" in kinds and "recover.end" in kinds
    assert "stage.start" in kinds and "stage.end" in kinds and "stage.command" in kinds

    console_text = (run_dir / "console.log").read_text()
    assert "stage1_preflight" in console_text and "stage2_recalibrate" in console_text
    assert "stage3_rehearse" in console_text and "setup ok" in console_text

    rig_md = (state / "rig.md").read_text()
    assert run_id in rig_md and "20261206T030000Z-rig-0a1b" in rig_md

    indexed = rl.index_runs(workflow="rig-recover")
    assert any(row["run_id"] == run_id and row["status"] == "ok" and row["exit_code"] == 0 for row in indexed)

    # Also verifies real vision snapshot --json data_base64 archiving & console redaction,
    # plus graceful handling when a snapshot path is missing/remote.
    big_jpeg = b"\xff\xd8\xff" + (b"A" * 200) + b"\xff\xd9"
    b64 = base64.b64encode(big_jpeg).decode("ascii")

    def cmd_with_base64(argv, timeout_s):
        if tuple(argv[1:3]) == ("vision", "snapshot"):
            return 0, json.dumps({
                "ok": True, "camera": "overhead", "sensor": "overhead_depth_color",
                "width": 640, "height": 480, "bytes": len(big_jpeg), "stamp_ns": 99,
                "mime_type": "image/jpeg", "data_base64": b64,
            }), ""
        return _recover_cmd_stub()[1](argv, timeout_s)

    assert rig.recover(state, full=True, program=str(prog), no_resume=True, status=lambda: LANDED,
                       cmd_run=cmd_with_base64, now=lambda: NOW) == 0
    out_b64 = json.loads(capsys.readouterr().out)
    b64_dir = Path(out_b64["log_dir"])
    assert (b64_dir / "stage1-overhead.jpg").read_bytes() == big_jpeg
    assert b64 not in (b64_dir / "console.log").read_text()

    def cmd_with_missing_path(argv, timeout_s):
        if tuple(argv[1:3]) == ("vision", "snapshot"):
            return 0, json.dumps({
                "ok": True, "camera": "overhead", "sensor": "overhead_depth_color",
                "width": 640, "height": 480, "bytes": 123, "stamp_ns": 100,
                "path": "/nonexistent/remote/overhead.jpg",
            }), ""
        return _recover_cmd_stub()[1](argv, timeout_s)

    assert rig.recover(state, program=str(prog), no_resume=True, status=lambda: LANDED,
                       cmd_run=cmd_with_missing_path, now=lambda: NOW) == 0
    out_missing = json.loads(capsys.readouterr().out)
    assert "artifact" not in out_missing["stages"]["stage1_preflight"]["snapshot"]


def _stage2_fail_cmd(local_snap: Path):
    def cmd(argv, timeout_s):
        if tuple(argv[1:3]) == ("vision", "snapshot"):
            return 0, json.dumps({
                "ok": True, "camera": "overhead", "sensor": "overhead_depth_color",
                "width": 640, "height": 480, "bytes": 10, "stamp_ns": 7, "path": str(local_snap),
            }), ""
        return _recover_cmd_stub(setup_code=2)[1](argv, timeout_s)

    return cmd


def _stage2_timeout_cmd(monkeypatch):
    monkeypatch.setattr(
        rig.subprocess, "run",
        lambda *a, **k: (_ for _ in ()).throw(
            subprocess.TimeoutExpired(cmd=a[0], timeout=1800, output=b"partial", stderr=b"hung")
        ),
    )

    def cmd(argv, timeout_s):
        if tuple(argv[1:3]) == ("ros", "setup"):
            return rig._run_subprocess(argv, 1800)
        return _recover_cmd_stub()[1](argv, timeout_s)

    return cmd


def _recover_failure_fixture(monkeypatch, case, local_snap):
    default_cmd = _recover_cmd_stub()[1]
    bad_estop = LANDED | {"stack": {"safety": {"xarm": {
        "estop_ok": False, "latched": False, "controller_error": False, "landed": True,
    }}}}
    table = {
        "bad_standoff": lambda: (LANDED, 4.0, default_cmd, rig.EXIT_GATE, "fail"),
        "lock_busy": lambda: (LANDED, 8.0, default_cmd, rig.EXIT_BUSY, "fail"),
        "bad_estop": lambda: (bad_estop, 8.0, default_cmd, rig.EXIT_GATE, "fail"),
        "non_real_stack": lambda: (LANDED | {"effective": "hardware=mock"}, 8.0, default_cmd, rig.EXIT_GATE, "fail"),
        "stage2_fail": lambda: (LANDED, 8.0, _stage2_fail_cmd(local_snap), 2, "fail"),
        "stage3_fail": lambda: (LANDED, 8.0, _recover_cmd_stub(draw_code=1)[1], 1, "fail"),
        "stage2_timeout": lambda: (LANDED, 8.0, _stage2_timeout_cmd(monkeypatch), rig.EXIT_BUSY, "timeout"),
    }
    return table[case]()


@pytest.mark.parametrize("case", [
    "bad_standoff",
    "lock_busy",
    "bad_estop",
    "non_real_stack",
    "stage2_fail",
    "stage3_fail",
    "stage2_timeout",
])
def test_recover_runlog_finalizes_early_refusals_failures_and_timeouts(state, monkeypatch, capsys, case):
    import contextlib

    import tatbot_runlog as rl

    prog = _short_program(state / "short.json", strokes=2)
    local_snap = state / "stage2-fail-snap.jpg"
    local_snap.write_bytes(b"\xff\xd8\xffSNAP\xff\xd9")
    report, standoff, cmd_run, expected_code, expected_status = _recover_failure_fixture(
        monkeypatch, case, local_snap
    )

    with (rig.one_runner(state) if case == "lock_busy" else contextlib.nullcontext()):
        code = rig.recover(state, program=str(prog), standoff_mm=standoff,
                           status=lambda: report, cmd_run=cmd_run, now=lambda: NOW)
    assert code == expected_code
    out = json.loads(capsys.readouterr().out)
    run_id = out["run_id"]
    assert rig.RUN_ID.fullmatch(run_id)
    run_dir = Path(out["log_dir"])
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["exit_code"] == expected_code
    assert meta["status"] == expected_status
    assert json.loads((run_dir / "recover.json").read_text()) == out
    assert (run_dir / "console.log").is_file() and (run_dir / "run.jsonl").is_file()
    if case == "stage2_fail":
        assert (run_dir / "stage1-overhead.jpg").read_bytes() == local_snap.read_bytes()
    indexed = rl.index_runs(workflow="rig-recover")
    assert any(row["run_id"] == run_id and row["exit_code"] == expected_code for row in indexed)


def test_recover_runlog_failure_degrades_safely_without_corrupting_stdout(state, monkeypatch, capsys):
    import tatbot_runlog as rl

    prog = _short_program(state / "short.json", strokes=2)
    (state / "rig/hold").write_text("hold\n")

    # Case 1: tatbot_runlog.init raises -> recover still succeeds with valid JSON stdout and run_id=None.
    monkeypatch.setattr(rl, "init", lambda *a, **k: (_ for _ in ()).throw(PermissionError("read-only logs")))
    _, cmd_run = _recover_cmd_stub()
    code = rig.recover(state, program=str(prog), status=lambda: LANDED, cmd_run=cmd_run, now=lambda: NOW)
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["run_id"] is None and out["log_dir"] is None
    assert "rig recover (station)" in (state / "rig.md").read_text()

    # Case 2: init succeeds, but subsequent artifact/event/finalize writes fail -> still clean JSON stdout.
    class _BrokenRun:
        run_id = "20261206T030000Z-desk-dead"
        dir = state / "unwritable-file"

        def path(self, name):
            return self.dir / name

        def event(self, *a, **k):
            raise OSError("disk full")

        def artifact(self, *a, **k):
            raise OSError("disk full")

        def update(self, *a, **k):
            raise OSError("disk full")

        def finalize(self, *a, **k):
            raise OSError("disk full")

    (state / "unwritable-file").write_text("not a dir")
    monkeypatch.setattr(rl, "init", lambda *a, **k: _BrokenRun())
    code2 = rig.recover(state, program=str(prog), no_resume=True, status=lambda: LANDED,
                        cmd_run=cmd_run, now=lambda: NOW)
    assert code2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["ok"] is True and out2["run_id"] == "20261206T030000Z-desk-dead"



def test_recover_stage2_names_the_setup_step_that_stopped_it_and_how_to_resume(state, monkeypatch, capsys):
    """A Stage 2 setup that stopped at its height step printed the still-unmeasured ball height after the failure,
    which read as the failure's cause; the report names the step and the resume command setup printed."""
    prog = _short_program(state / "short.json")
    resume = "tatbot ros setup --hardware real --estop udp --pattern stencil-aaaa --from height --detach"
    tail = ("09:38:50 stopped: no still for empty.jpg: error: [Errno 32] Broken pipe\n"
            "# measured: ball height: NOT measured, the station touch's own\n")
    failed = f"tatbot ros setup: measure the ball's height failed (exit 1); once fixed, resume from this step: {resume}\n"
    calls, base = _recover_cmd_stub()

    def stage2(argv, timeout_s):
        if tuple(argv[1:3]) == ("ros", "setup"):
            calls.append(argv)
            return 1, tail, failed
        return base(argv, timeout_s)

    code = rig.recover(state, program=str(prog), status=lambda: LANDED, cmd_run=stage2, now=lambda: NOW)
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    stage = payload["stages"]["stage2_recalibrate"]
    assert payload["failed_stage"] == "stage2_recalibrate"
    assert stage["failed_step"] == "height" and stage["resume"] == resume
    assert "measure the ball's height" in stage["why"] and resume in stage["why"]
    assert stage["command"][-2:] == ["--from", "station"]   # Stage 2 itself still starts at the station touch
    assert not any(tuple(argv[1:3]) == ("ros", "draw") for argv in calls)   # and no rehearsal follows a failure


@pytest.mark.parametrize(("code", "error", "step"), [
    # setup_height's own refusal: no palette camera within reach and no session camera to stand in
    (5, "the palette camera's node cam cannot be reached from here, and the stack names no session camera whose "
        "gauge stands in", "height"),
    # Runner.step's ssh that could not reach a remote ros-node step
    (5, "gauge: ssh could not reach the node (exit 255)", "gauge"),
    # sweep_run's exit-3 refusal of a height candidate
    (3, "calib height refused (the line above says why)", "height"),
    # Runner.step's child that closed stdin early
    (1, "stencil: child closed stdin before the input could be written", "page"),
])
def test_recover_stage2_names_a_setup_step_that_stopped_in_its_own_words(state, capsys, code, error, step):
    """run_setup_steps wraps any VerbError, not only a step's "<label> failed (exit N)": a descriptive refusal still
    names the step to resume from, and its words are the why."""
    prog = _short_program(state / "short.json")
    resume = f"tatbot ros setup --hardware real --estop udp --pattern stencil-aaaa --from {step} --detach"
    failed = f"tatbot ros setup: {error}; once fixed, resume from this step: {resume}\n"
    calls, base = _recover_cmd_stub()

    def stage2(argv, timeout_s):
        if tuple(argv[1:3]) == ("ros", "setup"):
            calls.append(argv)
            return code, "# setup: measure the ball's height\n", failed
        return base(argv, timeout_s)

    assert rig.recover(state, program=str(prog), status=lambda: LANDED, cmd_run=stage2, now=lambda: NOW) == code
    stage = json.loads(capsys.readouterr().out)["stages"]["stage2_recalibrate"]
    assert stage["failed_step"] == step and stage["resume"] == resume
    assert stage["why"] == f"re-calibration stopped at step {step!r}: {error} (exit {code}); resume: {resume}"


@pytest.mark.parametrize(("code", "text"), [
    (1, "the gauge's holds left no reading"),
    (5, "gauge: ssh could not reach the node (exit 255)"),
])
def test_setup_step_failed_parses_real_run_setup_steps_verberror(code, text):
    """Cross-module contract: lines formatted by public tatbot_ros.run_setup_steps parse cleanly through
    rig_queue.SETUP_STEP_FAILED with the step key, label, and resume command intact."""
    import argparse
    import shlex

    from tatbot_cli import tatbot_ros

    ns = argparse.Namespace(arm="xarm", hardware="real", estop="udp", relay_addr=None, pattern="stencil-aaaa",
                            arms=None, rerun=True, start="gauge")
    error = tatbot_ros.VerbError(code, text)

    def fail():
        raise error

    with pytest.raises(tatbot_ros.VerbError) as stopped:
        tatbot_ros.run_setup_steps(ns, [("gauge", "measure the wrist gauge", fail)], lambda _label, body: body())
    assert stopped.value.code == code and stopped.value.__cause__ is error
    resume = f"tatbot ros setup {shlex.join(tatbot_ros.resume_flags(ns))} --from gauge --detach"
    found = rig.SETUP_STEP_FAILED.search(f"tatbot ros setup: {stopped.value}\n")
    assert found and (found["label"], found["step"], found["resume"]) == (text, "gauge", resume)


def test_recover_stage2_keeps_a_failed_steps_label_without_its_exit_suffix(state, capsys):
    prog = _short_program(state / "short.json")
    resume = "tatbot ros setup --from gauge --detach"
    failed = f"tatbot ros setup: gauge file failed (exit 2); once fixed, resume from this step: {resume}\n"
    _, base = _recover_cmd_stub()

    def stage2(argv, timeout_s):
        return (2, "", failed) if tuple(argv[1:3]) == ("ros", "setup") else base(argv, timeout_s)

    assert rig.recover(state, program=str(prog), status=lambda: LANDED, cmd_run=stage2, now=lambda: NOW) == 2
    stage = json.loads(capsys.readouterr().out)["stages"]["stage2_recalibrate"]
    assert stage["why"] == f"re-calibration stopped at step 'gauge': gauge file (exit 2); resume: {resume}"


def test_recover_stage2_without_a_setup_step_line_keeps_its_exit_code_why(state, capsys):
    prog = _short_program(state / "short.json")
    _, cmd_run = _recover_cmd_stub(setup_code=2)
    assert rig.recover(state, program=str(prog), status=lambda: LANDED, cmd_run=cmd_run, now=lambda: NOW) == 2
    stage = json.loads(capsys.readouterr().out)["stages"]["stage2_recalibrate"]
    assert stage["why"] == "re-calibration exited 2" and "failed_step" not in stage

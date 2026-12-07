"""The stroke ledger: resume, aborted arc, crash-left `sent`, decisions."""
import json

import pytest
from tatbot_session import ledger

OPS = [{"id": f"s{i:04d}", "op": "stroke"} for i in range(4)]


def test_page_and_dip_rows_never_stand_for_an_ops_progress(tmp_path):
    book = ledger.Ledger(tmp_path / "ledger.jsonl")
    book.append("sent", "xarm", op="s0000", arc_m=0)
    book.append("page", "xarm", page={}, workspace={})
    book.append("dip_phase", "xarm", op="s0000", phase="dwell", status="ok")
    book.append("dip_scale", "xarm", op="s0000", resource="liner", scale=0.9, key="+")
    assert ledger.uncertain(OPS, book.rows(), "xarm") == ["s0000"] and ledger.next_index(OPS, book.rows(), "xarm") == 0


def test_resume_skips_done_and_resumes_aborted_at_its_arc(tmp_path):
    book = ledger.Ledger(tmp_path / "ledger.jsonl")
    assert ledger.next_index(OPS, book.rows(), "xarm") == 0
    assert ledger.uncertain(OPS, book.rows(), "xarm") == []
    book.append("sent", "xarm", op="s0000", index=0, arc_m=0.0)
    book.append("done", "xarm", op="s0000", index=0, arc_m=0.04)
    book.append("sent", "xarm", op="s0001", index=1, arc_m=0.0)
    book.append("aborted", "xarm", op="s0001", index=1, arc_m=0.0133, reason="latched: estop")
    rows = book.rows()
    assert ledger.next_index(OPS, rows, "xarm") == 1
    assert ledger.resume_arc(rows, "xarm", "s0001") == 0.0133
    assert ledger.resume_arc(rows, "xarm", "s0002") == 0.0
    assert ledger.uncertain(OPS, rows, "xarm") == []
    # the resumed attempt is sent from its arc, then done
    book.append("sent", "xarm", op="s0001", index=1, arc_m=0.0133)
    book.append("done", "xarm", op="s0001", index=1, arc_m=0.05)
    assert ledger.next_index(OPS, book.rows(), "xarm") == 2
    assert ledger.resume_arc(book.rows(), "xarm", "s0001") == 0.0


def test_unmarked_lifted_abort_restarts_only_its_stroke_in_a_mixed_ledger(tmp_path):
    path = tmp_path / "ledger.jsonl"
    rows = [{"event": "done", "arm": "xarm", "op": "s0000", "arc_m": .03},
            {"event": "aborted", "arm": "xarm", "op": "s0001", "arc_m": .025}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    book = ledger.Ledger(path)
    assert ledger.next_index(OPS, book.rows(), "xarm") == 1
    assert ledger.resume_arc(book.rows(), "xarm", "s0001") == 0.
    row = book.append("aborted", "xarm", op="s0001", arc_m=.009)
    assert row["arc_frame"] == "design_page"
    assert ledger.resume_arc(book.rows(), "xarm", "s0001") == .009


@pytest.mark.parametrize("bad_arc", [float("nan"), float("inf"), -float("inf"), -.001])
def test_invalid_marked_abort_restarts_its_stroke(tmp_path, bad_arc):
    book = ledger.Ledger(tmp_path / "ledger.jsonl")
    book.append("aborted", "xarm", op="s0000", arc_m=.012)
    book.append("aborted", "xarm", op="s0000", arc_m=bad_arc)
    assert ledger.resume_arc(book.rows(), "xarm", "s0000") == 0.


def test_crash_left_sent_is_uncertain_until_redraw_or_skip(tmp_path):
    book = ledger.Ledger(tmp_path / "ledger.jsonl")
    book.append("sent", "xarm", op="s0000", index=0, arc_m=0.0)
    book.append("done", "xarm", op="s0000", index=0, arc_m=0.04)
    book.append("sent", "xarm", op="s0001", index=1, arc_m=0.002)
    rows = book.rows()
    assert ledger.uncertain(OPS, rows, "xarm") == ["s0001"]
    assert ledger.next_index(OPS, rows, "xarm") == 1
    assert ledger.op_status(rows, "xarm", "s0001") == "sent"
    # REDRAW: an aborted row at arc 0 clears the uncertainty and restarts the op from its start
    book.append("decision", "xarm", op="s0001", index=1, decision="redraw")
    book.append("aborted", "xarm", op="s0001", index=1, arc_m=0.0, reason="redraw")
    rows = book.rows()
    assert ledger.uncertain(OPS, rows, "xarm") == []
    assert ledger.resume_arc(rows, "xarm", "s0001") == 0.0
    # SKIP moves past the op
    book.append("sent", "xarm", op="s0001", index=1, arc_m=0.0)
    book.append("decision", "xarm", op="s0001", index=1, decision="skip")
    book.append("skipped", "xarm", op="s0001", index=1)
    rows = book.rows()
    assert ledger.next_index(OPS, rows, "xarm") == 2
    assert ledger.counts(rows) == {"done": 1, "skipped": 1}


def test_from_op_and_arms_are_independent(tmp_path):
    book = ledger.Ledger(tmp_path / "ledger.jsonl")
    book.append("done", "left", op="s0000", index=0, arc_m=0.04)
    rows = book.rows()
    assert ledger.next_index(OPS, rows, "xarm") == 0
    assert ledger.next_index(OPS, rows, "left") == 1
    assert ledger.next_index(OPS, rows, "xarm", start=2) == 2
    for op in OPS:
        book.append("done", "xarm", op=op["id"], arc_m=0.0)
    assert ledger.next_index(OPS, book.rows(), "xarm") is None


def test_lines_are_json_and_a_torn_tail_is_dropped(tmp_path):
    path = tmp_path / "ledger.jsonl"
    book = ledger.Ledger(path)
    row = book.append("aborted", "xarm", op="s0002", index=2, arc_m=0.0123456789, reason="cancelled")
    assert row["arc_m"] == 0.0123456789 and row["reason"] == "cancelled"
    with path.open("a") as stream:
        stream.write('{"t": 1, "event": "do')
    rows = ledger.read(path)
    assert len(rows) == 1 and json.loads(path.read_text().splitlines()[0])["event"] == "aborted"


def test_a_row_after_a_torn_line_keeps_its_own_line(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.Ledger(path).append("sent", "xarm", op="s0000", index=0, arc_m=0.0)
    with path.open("a") as stream:
        stream.write('{"t": 1, "event": "done", "arm": "ri')  # the crash
    resumed = ledger.Ledger(path)
    resumed.append("decision", "xarm", op="s0000", index=0, decision="redraw")
    resumed.append("sent", "xarm", op="s0000", index=0, arc_m=0.0)
    assert [r["event"] for r in ledger.read(path)] == ["sent", "decision", "sent"]

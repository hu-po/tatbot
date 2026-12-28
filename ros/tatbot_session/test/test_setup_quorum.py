"""Unit tests for curved-page set-up gauge-hold quorum and 2D spatial coverage gating."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_session import state
from tatbot_session.executor import ArmExecutor
from tatbot_session.executor_page import _PageMixin


def _stroke(op_id: str, x: float, y: float, dx: float = 0.005, dy: float = 0.0) -> dict:
    return {"op": "stroke", "id": op_id, "closed": False, "points_m": [[x, y], [x + dx, y + dy]]}


def _make_executor(monkeypatch, *, warmup_holds: int = 4, allow_extrapolation: bool = False):
    """Build a bare curved-page executor with stubbed gauge holds and placement tracking."""
    ex = state.bare(ArmExecutor)
    ex.arm = "xarm"
    ex.stack = {
        "hardware": "real",
        "page": {
            "source": "constellation",
            "size_m": [0.100, 0.100],
            "clear_m": [0.100, 0.100],
            "surface": {"mode": "fitted", "warmup_holds": warmup_holds},
            "height": {"gauge": "use"},
            "allow_surface_extrapolation": allow_extrapolation,
        },
    }
    ex._sensing = SimpleNamespace(wrist="real", ready=lambda arm: True)
    ex.camera = np.eye(4)
    ex.correction = np.eye(4)
    ex.page_record = {"gauge": [], "touches": []}
    ex.clock = SimpleNamespace(utc=lambda: 100.0, now=lambda: 100.0)
    events: list[tuple[str, str, str]] = []
    ex.node = SimpleNamespace(event=lambda kind, arm="", op_id="", text="": events.append((kind, op_id, text)))
    ledger_rows: list[tuple] = []
    ledger = SimpleNamespace(append=lambda *a, **k: ledger_rows.append((a, k)))

    placed: list[int] = []
    seeded: list[float] = []
    ex.tracker = SimpleNamespace(seed=lambda since, alone=(): seeded.append(since), drop_skin=lambda: None)
    monkeypatch.setattr(ex, "stop_preplan", lambda: None)
    monkeypatch.setattr(ex, "machine_off", lambda: None)
    monkeypatch.setattr(ex, "_joins", lambda op, from_arc: False)
    monkeypatch.setattr(ex, "_place_by_holds", lambda program, led, contacts: placed.append(len(contacts)))
    monkeypatch.setattr(ex, "workspace", lambda: {})
    return ex, ledger, events, placed, seeded


def _script_holds(ex, monkeypatch, outcomes: list[bool], *, gauge_why: str = ""):
    """Stub `_hold_once` with a sequence of succeed/fail booleans (one per planned hold)."""
    held: list[tuple[int, tuple[float, float]]] = []
    remaining = list(outcomes)

    def hold_once(touch, xy, ledger):
        pt = np.asarray(xy, float)[:2]
        held.append((touch, (round(float(pt[0]), 4), round(float(pt[1]), 4))))
        ok = remaining.pop(0)
        if not ok:
            ex._gauge_why = gauge_why
            ex.page_record.setdefault("gauge_unread", []).append({"touch": touch, "xy": pt.tolist()})
            return []
        ex._patches[touch] = np.zeros((10, 3))
        ex.page_record["gauge"].append({"touch": touch, "xy": pt.tolist(), "point": [float(pt[0]), float(pt[1]), 0.0]})
        ex.page_record["touches"].append({
            "xy": pt.tolist(),
            "contact": [float(pt[0]), float(pt[1]), 0.0],
            "method": "wrist gauge",
        })
        return [np.array([float(pt[0]), float(pt[1]), 0.0])]

    monkeypatch.setattr(ex, "_hold_once", hold_once)
    return held, remaining


def _dome_4_hold_program() -> tuple[dict, dict]:
    """2D curved dome design (~80 x 70 mm) matching a 4-hold set-up (start + far + two flanks)."""
    ops = [
        _stroke("s0003", -0.0037, -0.0033),
        _stroke("s0004", 0.0202, 0.0364),
        _stroke("s0005", -0.0242, 0.0289),
        _stroke("s0006", 0.0240, -0.0351),
    ]
    return {"ops": ops}, ops[0]


def test_setup_hold_quorum_thresholds():
    """Documented quorum progression across 1..6 planned holds."""
    assert _PageMixin._setup_hold_quorum(1) == 1
    assert _PageMixin._setup_hold_quorum(2) == 2
    assert _PageMixin._setup_hold_quorum(3) == 2
    assert _PageMixin._setup_hold_quorum(4) == 3
    assert _PageMixin._setup_hold_quorum(5) == 3
    assert _PageMixin._setup_hold_quorum(6) == 4


def test_four_hold_setup_with_only_one_valid_hold_is_refused(monkeypatch):
    """Reproduce the 1-of-4 under-gauged scalp set-up: 3 warmup holds fail, start hold succeeds.

    The executor must refuse instead of placing on 1 hold and drawing strokes on an extrapolated fit.
    """
    ex, ledger, events, placed, seeded = _make_executor(monkeypatch, warmup_holds=4, allow_extrapolation=True)
    program, op = _dome_4_hold_program()
    held, remaining = _script_holds(
        ex, monkeypatch, [False, False, False, True], gauge_why="skin saturated / no depth",
    )

    with pytest.raises(RuntimeError, match=r"under-gauged set-up refused.*1 of 4 planned holds.*need at least 3"):
        ex._stroke_hold(program, op, 0.0, ledger)

    assert len(held) == 4 and not remaining
    assert not placed, "must never call _place_by_holds on an under-gauged set-up"
    assert not seeded
    assert ex.placed is None
    assert ex.page_record["touches"] == []
    assert ex._patches == {}
    refused = ex.page_record["refused_surface"]
    assert refused["planned_holds"] == 4
    assert refused["valid_holds"] == 1
    assert refused["quorum"] == 3
    assert "skin saturated / no depth" in refused["reason"]
    assert any("under-gauged set-up refused" in text and "1 of 4" in text for _, _, text in events)


def test_four_hold_setup_with_two_of_four_valid_holds_is_refused(monkeypatch):
    """2 of 4 planned holds on a 2D curved design is collinear and below quorum (3/4)."""
    ex, ledger, events, placed, _ = _make_executor(monkeypatch, warmup_holds=4)
    program, op = _dome_4_hold_program()
    held, remaining = _script_holds(ex, monkeypatch, [True, False, False, True])

    with pytest.raises(RuntimeError, match=r"under-gauged set-up refused.*2 of 4 planned holds.*need at least 3"):
        ex._stroke_hold(program, op, 0.0, ledger)

    assert len(held) == 4 and not remaining
    assert not placed
    assert ex.page_record["touches"] == []
    assert ex.page_record["refused_surface"]["valid_holds"] == 2
    assert any("2 of 4" in text for _, _, text in events)


@pytest.mark.parametrize(
    "outcomes, expected_valid",
    [
        ([True, True, True, True], 4),
        ([False, True, True, True], 3),
        ([True, False, True, True], 3),
        ([True, True, False, True], 3),
    ],
    ids=["4-of-4", "3-of-4-miss-0", "3-of-4-miss-1", "3-of-4-miss-2"],
)
def test_four_hold_setup_accepts_three_or_four_valid_holds(monkeypatch, outcomes, expected_valid):
    """3/4 (non-collinear 2D triangle) and 4/4 planned holds satisfy quorum and place the page."""
    ex, ledger, _, placed, seeded = _make_executor(monkeypatch, warmup_holds=4)
    program, op = _dome_4_hold_program()
    held, remaining = _script_holds(ex, monkeypatch, outcomes)

    ex._stroke_hold(program, op, 0.0, ledger)

    assert len(held) == 4 and not remaining
    assert placed == [expected_valid]
    assert len(seeded) == 1
    assert len(ex.page_record["touches"]) == expected_valid
    assert "refused_surface" not in ex.page_record


def test_four_hold_setup_extrapolation_with_three_warmup_holds_accepts(monkeypatch):
    """With allow_surface_extrapolation=True, 3 valid warmup holds + unread start still satisfies 3/4 quorum."""
    ex, ledger, events, placed, _ = _make_executor(monkeypatch, warmup_holds=4, allow_extrapolation=True)
    program, op = _dome_4_hold_program()
    held, remaining = _script_holds(ex, monkeypatch, [True, True, True, False])

    ex._stroke_hold(program, op, 0.0, ledger)

    assert len(held) == 4 and not remaining
    assert placed == [3]
    assert any("start hold read no skin; placing on 3 measured holds" in text for _, _, text in events)


def test_two_hold_setup_refuses_one_of_two_and_accepts_two_of_two(monkeypatch):
    """A 2-hold planned set-up ([far, start]) must not collapse to a single-hold fit when far fails."""
    ops = [_stroke("s0000", 0.0, 0.0), _stroke("s0001", 0.030, 0.0)]
    program = {"ops": ops}

    ex, ledger, _, placed, _ = _make_executor(monkeypatch, warmup_holds=2)
    _script_holds(ex, monkeypatch, [False, True])
    with pytest.raises(RuntimeError, match=r"1 of 2 planned holds.*need at least 2"):
        ex._stroke_hold(program, ops[0], 0.0, ledger)
    assert not placed

    ex2, ledger2, _, placed2, _ = _make_executor(monkeypatch, warmup_holds=2)
    _script_holds(ex2, monkeypatch, [True, True])
    ex2._stroke_hold(program, ops[0], 0.0, ledger2)
    assert placed2 == [2]


def test_three_hold_setup_refuses_one_of_three_and_accepts_two_of_three(monkeypatch):
    """A 3-hold planned set-up refuses 1/3 single-hold collapse and accepts 2/3."""
    program, op = _dome_4_hold_program()

    ex, ledger, _, placed, _ = _make_executor(monkeypatch, warmup_holds=3)
    _script_holds(ex, monkeypatch, [False, False, True])
    with pytest.raises(RuntimeError, match=r"1 of 3 planned holds.*need at least 2"):
        ex._stroke_hold(program, op, 0.0, ledger)
    assert not placed

    ex2, ledger2, _, placed2, _ = _make_executor(monkeypatch, warmup_holds=3)
    _script_holds(ex2, monkeypatch, [True, False, True])
    ex2._stroke_hold(program, op, 0.0, ledger2)
    assert placed2 == [2]


def test_five_hold_setup_refuses_two_of_five_and_accepts_three_non_collinear_or_five(monkeypatch):
    """On a 5-hold 2D layout, 2/5 is refused while 3/5 non-collinear and 5/5 are accepted."""
    ops = [
        _stroke("s0000", -0.030, 0.0, dx=0.004, dy=0.0),
        _stroke("s0001", 0.000, 0.0, dx=0.002, dy=0.0),
        _stroke("s0002", 0.030, 0.0, dx=0.004, dy=0.0),
        _stroke("s0003", 0.000, 0.025, dx=0.002, dy=0.0),
        _stroke("s0004", 0.000, -0.025, dx=0.002, dy=0.0),
    ]
    program = {"ops": ops}

    # 2/5 -> refused
    ex_bad, ledger_bad, _, placed_bad, _ = _make_executor(monkeypatch, warmup_holds=5)
    _script_holds(ex_bad, monkeypatch, [True, False, False, False, True])
    with pytest.raises(RuntimeError, match=r"2 of 5 planned holds.*need at least 3"):
        ex_bad._stroke_hold(program, ops[0], 0.0, ledger_bad)
    assert not placed_bad

    # 3/5 non-collinear (far + +flank + start) -> accepted
    ex_tri, ledger_tri, _, placed_tri, _ = _make_executor(monkeypatch, warmup_holds=5)
    _script_holds(ex_tri, monkeypatch, [True, True, False, False, True])
    ex_tri._stroke_hold(program, ops[0], 0.0, ledger_tri)
    assert placed_tri == [3]

    # 5/5 -> accepted
    ex_full, ledger_full, _, placed_full, _ = _make_executor(monkeypatch, warmup_holds=5)
    _script_holds(ex_full, monkeypatch, [True, True, True, True, True])
    ex_full._stroke_hold(program, ops[0], 0.0, ledger_full)
    assert placed_full == [5]


def test_five_hold_setup_refuses_collinear_three_of_five_collapse(monkeypatch):
    """On a 5-hold 2D layout, surviving holds that lose lateral 2D spread (both flanks failed) are refused."""
    ops = [
        _stroke("s0000", -0.030, 0.0, dx=0.004, dy=0.0),
        _stroke("s0001", 0.000, 0.0, dx=0.002, dy=0.0),    # centroid on spine
        _stroke("s0002", 0.030, 0.0, dx=0.004, dy=0.0),    # far on spine
        _stroke("s0003", 0.000, 0.025, dx=0.002, dy=0.0),  # +flank
        _stroke("s0004", 0.000, -0.025, dx=0.002, dy=0.0), # -flank
    ]
    program = {"ops": ops}
    ex, ledger, _, placed, _ = _make_executor(monkeypatch, warmup_holds=5)
    # _initial_holds order: [far (+0.034, 0), +flank (0, +0.025), -flank (0, -0.025), centroid (0, 0)], then start (-0.030, 0)
    # Both flanks fail; surviving 3 holds lie on y = 0 (0 mm lateral spread vs ~50 mm planned).
    _script_holds(ex, monkeypatch, [True, False, False, True, True])

    with pytest.raises(RuntimeError, match=r"under-gauged set-up refused.*collapsed to .* lateral spread"):
        ex._stroke_hold(program, ops[0], 0.0, ledger)

    assert not placed
    assert ex.page_record["touches"] == []


def test_one_planned_hold_control_is_accepted(monkeypatch):
    """A small design (span <= FAR_HOLD_M = 8 mm) plans only 1 hold and passes cleanly on 1/1."""
    ex, ledger, _, placed, seeded = _make_executor(monkeypatch, warmup_holds=5)
    op = _stroke("s0000", 0.0, 0.0, dx=0.005, dy=0.003)   # 5.83 mm span <= 8 mm
    held, remaining = _script_holds(ex, monkeypatch, [True])

    ex._stroke_hold({"ops": [op]}, op, 0.0, ledger)

    assert len(held) == 1 and not remaining
    assert placed == [1] and len(seeded) == 1
    assert len(ex.page_record["touches"]) == 1


def test_later_stroke_hold_on_already_placed_page_is_not_blocked_by_initial_quorum(monkeypatch):
    """Once an initial set-up has placed the page, a single additional hold at a distant stroke start passes."""
    ex, ledger, _, placed, _ = _make_executor(monkeypatch, warmup_holds=4)
    ex.page_record["touches"] = [
        {"xy": [0.0, 0.0], "contact": [0.0, 0.0, 0.0], "method": "wrist gauge"},
        {"xy": [0.03, 0.0], "contact": [0.03, 0.0, 0.0], "method": "wrist gauge"},
        {"xy": [0.0, 0.03], "contact": [0.0, 0.03, 0.0], "method": "wrist gauge"},
    ]
    op = _stroke("s0010", -0.035, 0.0)
    held, remaining = _script_holds(ex, monkeypatch, [True])

    ex._stroke_hold({"ops": [op]}, op, 0.0, ledger)

    assert len(held) == 1 and not remaining
    assert placed == [4]
    assert len(ex.page_record["touches"]) == 4

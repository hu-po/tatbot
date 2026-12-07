"""A draw keeps the arm off the palette's parts from its first move, not only in its dips: the station read before
the page setup (cap.prime_station) gives the collision guard the e-stop, tag, camera, probe and caps where the fix
placed them (collision.Guard.set_station). The rig as test_transit has it (its registration and the station fix of
2026-12-05); the move is the straight one from rest toward where the e-stop froze the arm, which turns no sweep joint
far enough for a tuck and took the wrist's D405 into the e-stop's envelope."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pinocchio")
pytest.importorskip("coal")
from tatbot_description import repo_root  # noqa: E402
from tatbot_motion import Kinematics, load_motion  # noqa: E402
from tatbot_motion.collision import Guard  # noqa: E402
from tatbot_session import cap, ready, transit  # noqa: E402
from test_transit import FROZE, MOVING, PALETTE, RATE, REST, WORLD_FROM_BASE  # noqa: E402

DRAW = {"ops": [{"op": "stroke", "id": "s0"}], "resources": [{"id": "black"}]}   # no dip: prime reads only for the guard
FIX = SimpleNamespace(base_from_palette=PALETTE, rinse=None)


@pytest.fixture(scope="module")
def kin():
    return Kinematics.from_repo(repo_root())


@pytest.fixture(scope="module")
def toward_the_estop(kin):
    """The straight pen-up move from rest to the joints the e-stop froze (the D405 then inside the tag's envelope
    too, so no way ends there): joint 1 turns 1.15 rad, so no tuck."""
    return ready.pen_up_joint_move(kin, load_motion(), REST, FROZE, RATE)


def _executor(tmp_path, *, reader=None, hardware="sim", registered=False):
    """The parts of ArmExecutor prime_station uses, on the rig's guard with no workspace keep-outs loaded."""
    guard = Guard.from_registrations(None, {"xarm": WORLD_FROM_BASE}, load_motion(), {"xarm": REST})
    events = []
    ex = SimpleNamespace(arm="xarm", repo=repo_root(), run_dir=tmp_path, node=SimpleNamespace(guard=guard),
                         stack={"hardware": hardware, "registration": {"xarm": "registration.json"} if registered else {}},
                         station_reader=reader, events=events, event=lambda kind, text="", op_id="": events.append(text))
    return ex, guard


def _read(ex, directory):
    return FIX, None, None


def test_the_move_toward_the_estop_is_no_tuck_and_the_keepouts_alone_pass_it(kin, toward_the_estop):
    """Below FAR_RAD and REST_SWING_RAD: transit sends it straight, and a guard with neither keep-outs nor station
    parts sends it, the D405 23 mm inside the e-stop's envelope."""
    assert float(np.max(np.abs(FROZE - REST)[transit.sweep_joints(kin)])) < transit.REST_SWING_RAD < transit.FAR_RAD
    assert transit.needs_tuck(kin, REST, FROZE) is None
    bare = Guard.from_registrations(None, {"xarm": WORLD_FROM_BASE}, load_motion(), {"xarm": REST})
    assert bare._keepouts == [] and bare.refusal("xarm", toward_the_estop.q) is None


def test_a_draw_that_does_not_dip_keeps_the_arm_off_the_estop_from_its_first_move(tmp_path, toward_the_estop):
    ex, guard = _executor(tmp_path, reader=_read)
    cap.prime_station(ex, DRAW)
    names = [part[0] for part in guard._station]
    assert {"palette_estop", "palette_tag", "palette_camera", "palette_camera_mount", "probe_body"} <= set(names)
    assert sum(name.startswith("inkcap_") for name in names) == 17 and len(names) == len(set(names))
    with guard._lock:
        gap = guard.scene.parts_clearances("xarm", toward_the_estop.q, guard._station, skip=MOVING,
                                           max_step_rad=0.005)["palette_estop"]
    assert gap.raw_m == pytest.approx(-0.0234, abs=0.002) and gap.body_a == "xarm/realsense1_link_1"
    why = guard.refusal("xarm", toward_the_estop.q)
    assert why is not None and "realsense1_link_1" in why and "from palette_" in why
    assert any("kept off its e-stop, tag, camera, probe and caps" in text for text in ex.events)


@pytest.mark.parametrize("hardware, registered", [("sim", False), ("sim", True), ("mock", True)],
                         ids=["dry-sim", "sim-overhead-registered", "mock-registered"])
def test_a_draw_with_no_station_to_read_reads_nothing_and_moves_as_before(tmp_path, toward_the_estop, hardware,
                                                                         registered):
    """The simulator without a palette (no station reader) and a mock stack: no read, no line, no part."""
    ex, guard = _executor(tmp_path, hardware=hardware, registered=registered)
    cap.prime_station(ex, DRAW)
    assert guard._station == [] and ex.events == [] and guard.refusal("xarm", toward_the_estop.q) is None


def test_a_station_that_cannot_be_read_is_a_line_and_leaves_the_guard_without_station_parts(tmp_path):
    from tatbot_bridge.station import UnmeasuredError

    def unseen(ex, directory):
        raise UnmeasuredError("the D555 measured the palette tag in 0 of 24 shots (the tag unseen)")

    moved = []
    ex, guard = _executor(tmp_path, reader=unseen)
    ex.clear_view = moved.append   # a draw that does not dip moves nothing to read the station
    cap.prime_station(ex, DRAW)
    assert guard._station == [] and moved == []
    assert any("the palette was not measured before page setup (the D555 measured the palette tag in 0 of 24"
               in text and "keeps the arm off no station part" in text for text in ex.events)


def test_every_fresh_read_replaces_the_station_parts_and_a_stale_fix_is_never_installed(tmp_path):
    """Two reads, the second with the palette moved 5 cm: one set of parts, the newer fix's. A read that fails
    keeps the parts the last fresh read placed (the cached fix is the same one), never stacks them."""
    from tatbot_bridge.station import UnmeasuredError

    ex, guard = _executor(tmp_path, reader=_read)
    cap.prime_station(ex, DRAW)
    first = [(part[0], np.round(part[2], 6).tolist()) for part in guard._station]
    moved = PALETTE.copy()
    moved[0, 3] += 0.05
    ex.station_reader = lambda ex, directory: (SimpleNamespace(base_from_palette=moved, rinse=None), None, None)
    cap.read_station(ex, tmp_path / "again", allow_cached=False)
    assert len(guard._station) == len(first)
    estop = next(part for part in guard._station if part[0] == "palette_estop")[2]
    was = next(at for name, at in first if name == "palette_estop")
    assert np.linalg.norm(np.asarray(estop) - was) == pytest.approx(0.05, abs=1e-6)

    def unseen(ex, directory):
        raise UnmeasuredError("the D555 measured the palette tag in 0 of 24 shots (the tag unseen)")

    ex.station_reader = unseen
    before = list(guard._station)
    cap.read_station(ex, tmp_path / "cached", allow_cached=True)   # the cached fix, already the guard's
    assert guard._station == before
    cap.guard_station(ex, [])   # the next goal starts with none (ArmExecutor.draw)
    assert guard._station == []


@pytest.mark.parametrize("loads", ["declared", "unreadable"])
def test_the_real_rigs_read_before_page_setup_needs_no_touch_and_no_declarations(tmp_path, monkeypatch,
                                                                                 toward_the_estop, loads):
    """hardware: real with the overhead's registration and no simulator's reader: the fix alone places the parts, so a
    station never touched (a pen-only rig) or a palette_load.yaml that cannot be read still keeps the arm off them,
    every cap counted present at full height in the second case. The touch is each dip's own read (station_inputs)."""
    import ink_spec
    from tatbot_motion import station

    monkeypatch.setattr("tatbot_bridge.station.observe", lambda *args, **kwargs: FIX)
    monkeypatch.setattr(station, "touch_path", lambda arm: tmp_path / "never-touched.json")
    if loads == "unreadable":
        def unreadable(*args, **kwargs):
            raise ValueError("config/palette_load.yaml: not a mapping")

        monkeypatch.setattr(ink_spec, "load_palette_load", unreadable)
    ex, guard = _executor(tmp_path, hardware="real", registered=True)
    with pytest.raises(RuntimeError, match="has not been touched"):
        station.load_touch("xarm")
    cap.prime_station(ex, DRAW)
    names = [part[0] for part in guard._station]
    assert "palette_estop" in names and sum(name.startswith("inkcap_") for name in names) == 17
    assert ex._station_fix is FIX   # a later dip's cached fallback takes the bare fix, as station_inputs caches it
    why = guard.refusal("xarm", toward_the_estop.q)
    assert why is not None and "from palette_" in why


def test_a_real_rig_read_with_no_run_directory_is_a_line_not_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr("tatbot_bridge.station.observe", lambda *args, **kwargs: pytest.fail("no directory to keep"))
    ex, guard = _executor(tmp_path, hardware="real", registered=True)
    ex.run_dir = None
    cap.prime_station(ex, DRAW)
    assert guard._station == []
    assert any("no run directory" in text and "keeps the arm off no station part" in text for text in ex.events)


def test_a_failed_read_after_a_restarts_withdrawal_says_the_guard_keeps_that_withdrawals_parts(tmp_path):
    from tatbot_bridge.station import UnmeasuredError

    def unseen(ex, directory):
        raise UnmeasuredError("the D555 measured the palette tag in 0 of 24 shots (the tag unseen)")

    ex, guard = _executor(tmp_path, reader=_read)
    cap.prime_station(ex, DRAW)   # stands in for withdraw_after_restart's Cycle, which installs its parts first
    held = list(guard._station)
    ex.station_reader, ex.events[:] = unseen, []
    cap.prime_station(ex, DRAW)
    assert guard._station == held
    assert any(f"keeps the arm off the {len(held)} station parts this goal's withdrawal placed" in text
               for text in ex.events)
    assert not any("no station part" in text for text in ex.events)


def test_the_rinse_holder_a_fix_places_is_kept_off_too(tmp_path):
    holder = PALETTE.copy()
    holder[:3, 3] += [0.0, 0.20, 0.0]
    ex, guard = _executor(tmp_path)
    cap.guard_station(ex, cap.fix_parts(ex, SimpleNamespace(base_from_palette=PALETTE, rinse=holder)))
    names = [part[0] for part in guard._station]
    assert {"rinse_cup", "rinse_tag", "palette_estop"} <= set(names) and len(names) == len(set(names))
    assert "rinse_cup" not in [part[0] for part in cap.fix_parts(ex, FIX)]


def test_the_station_obstacles_and_keepouts_are_each_their_own_slot(tmp_path):
    ex, guard = _executor(tmp_path)
    parts = cap.fix_parts(ex, FIX)
    obstacle, keepout = parts[0], ("desk", *parts[1][1:])
    guard.set_station(parts)
    guard.set_obstacles([obstacle])
    guard.set_keepouts([keepout])
    assert guard._station == parts and guard._obstacles == [obstacle] and len(guard._keepouts) == 1
    guard.set_station([])
    assert guard._obstacles == [obstacle] and len(guard._keepouts) == 1
    guard.set_station(parts)
    guard.set_obstacles([])
    guard.set_keepouts([])
    assert guard._station == parts


def _goal_executor(guard):
    """The parts of ArmExecutor begin_goal and end_goal use."""
    import threading

    return SimpleNamespace(_lock=threading.Lock(), busy=threading.Lock(), node=SimpleNamespace(guard=guard),
                           land_requested=False, goal_active=False, _settle=lambda: None, _close_camera=lambda: None,
                           event=lambda *args: None)


def test_every_draw_or_touch_goal_starts_with_no_station_part_and_keeps_its_own_to_its_end(tmp_path):
    """SessionNode shares one guard between its Draw and Touch goals: a Touch goal (tatbot ros calib run
    --station-only after the palette moved) never keeps the palette pose an earlier Draw read; a goal's own parts stay
    through its end (a LAND carried out there, end_goal) and on the idle arm until the next goal begins."""
    from tatbot_session.executor import ArmExecutor

    ex, guard = _executor(tmp_path, reader=_read)
    goal = _goal_executor(guard)
    assert ArmExecutor.begin_goal(goal)
    cap.prime_station(ex, DRAW)   # the Draw goal's read
    parts = list(guard._station)
    assert parts
    ArmExecutor.end_goal(goal)
    assert guard._station == parts
    assert ArmExecutor.begin_goal(goal)   # the next goal, a Touch
    assert guard._station == []
    ArmExecutor.end_goal(goal)

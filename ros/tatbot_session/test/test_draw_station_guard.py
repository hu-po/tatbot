"""A draw keeps the arm off the palette's parts from its first move, not only in its dips: the station read before
the page setup (cap.prime_station) gives the collision guard the e-stop, tag, camera, probe and caps where the fix
placed them (collision.Guard.set_station). The rig as test_transit has it (its registration and the station fix of
2026-12-05); the move is the straight one from rest toward where the e-stop froze the arm, which turns no sweep joint
far enough for a tuck and took the dual-D405 bracket's camera into the e-stop's envelope. The hub's parts stand nearer
the tool and pass that palette 50 mm off, so here the fix stands 40 mm higher (test_transit.RAISED) and the move keeps
the pen at rest's turn, which brings the session's D405, on the hub's +Y, over the palette."""
from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pinocchio")
pytest.importorskip("coal")
from tatbot_description import repo_root
from tatbot_motion import Kinematics, load_motion, station
from tatbot_motion.collision import Guard
from tatbot_session import cap, ready, transit
from test_transit import FROZE, MOVING, PALETTE, RAISED, RATE, REST, WORLD_FROM_BASE

pytestmark = pytest.mark.usefixtures("use_capped_palette")

DRAW = {"ops": [{"op": "stroke", "id": "s0"}], "resources": [{"id": "black"}]}   # no dip: prime reads only for the guard
FIX = station.from_poses("xarm", [RAISED], "2026-12-05T02:19:33Z", repo_root() / "urdf/merged_palette_v9.urdf", "overhead_tag")
HELD = np.r_[FROZE[:6], REST[6]]   # the joints the e-stop froze, the pen (joint 7) still at rest's turn


@pytest.fixture(scope="module")
def kin():
    return Kinematics.from_repo(repo_root())


@pytest.fixture(scope="module")
def toward_the_estop(kin):
    """The straight pen-up move from rest to HELD (the session's D405 there 11 mm inside the raised palette's tag
    envelope and 3 mm off the e-stop's, so no way ends there): joint 1 turns 1.15 rad, so no tuck."""
    return ready.pen_up_joint_move(kin, load_motion(), REST, HELD, RATE)


def _executor(tmp_path, *, reader=None, hardware="sim", registered=False):
    """The parts of ArmExecutor prime_station uses, on the rig's guard with no workspace keep-outs loaded."""
    registration = tmp_path / "registration.json"
    registration.write_text(json.dumps({"world_from_arm_base": WORLD_FROM_BASE.tolist()}))
    stack = {"arms": ["xarm"], "hardware": hardware, "keepouts": None,
             "registration": {"xarm": str(registration)} if registered else {}}
    events = []
    if registered:
        guard, startup = Guard.from_stack(None, stack, load_motion())
        if hardware == "real":
            events.append(startup)
    else:
        guard = Guard.from_registrations(None, {"xarm": WORLD_FROM_BASE}, load_motion(), {"xarm": REST})
    ex = SimpleNamespace(arm="xarm", repo=repo_root(), run_dir=tmp_path, node=SimpleNamespace(guard=guard), stack=stack,
                         station_reader=reader, events=events, event=lambda kind, text="", op_id="": events.append(text))
    return ex, guard


def _read(ex, directory):
    return FIX, None, None


def test_the_move_toward_the_estop_is_no_tuck_and_the_keepouts_alone_pass_it(kin, toward_the_estop):
    """Below FAR_RAD and REST_SWING_RAD: transit sends it straight, and a guard with neither keep-outs nor station
    parts sends it, the D405 11 mm inside the tag's envelope."""
    assert float(np.max(np.abs(HELD - REST)[transit.sweep_joints(kin)])) < transit.REST_SWING_RAD < transit.FAR_RAD
    assert transit.needs_tuck(kin, REST, HELD) is None
    bare = Guard.from_registrations(None, {"xarm": WORLD_FROM_BASE}, load_motion(), {"xarm": REST})
    assert bare._keepouts == [] and bare.refusal("xarm", toward_the_estop.q) is None


def test_a_draw_that_does_not_dip_keeps_the_arm_off_the_estop_from_its_first_move(tmp_path, toward_the_estop):
    ex, guard = _executor(tmp_path, reader=_read)
    cap.prime_station(ex, DRAW)
    names = [part[0] for part in guard._station]
    assert {"palette_estop", "palette_tag", "palette_camera", "palette_camera_mount", "probe_body"} <= set(names)
    assert sum(name.startswith("inkcap_") for name in names) == 17 and len(names) == len(set(names))
    with guard._lock:
        gaps = guard.scene.parts_clearances("xarm", toward_the_estop.q, guard._station, skip=MOVING,
                                            max_step_rad=0.005)
    assert gaps["palette_tag"].raw_m == pytest.approx(-0.0112, abs=0.002)
    assert gaps["palette_estop"].raw_m == pytest.approx(0.0029, abs=0.002)
    assert gaps["palette_tag"].body_a == gaps["palette_estop"].body_a == "xarm/realsense1_link_1"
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
    moved = FIX.base_from_palette.copy()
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
    cap.guard_station(ex)   # a simulated goal starts with none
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


def test_zero_dip_prime_caches_the_two_shot_fix_and_rereads_declarations_on_fallback(tmp_path, monkeypatch):
    import ink_spec
    from tatbot_bridge.station import UnmeasuredError

    shots_read = []

    def observe(repo, arm, shots, run_dir, registration_path):
        shots_read.append(shots)
        if len(shots_read) > 1:
            raise UnmeasuredError("tag unseen")
        return FIX

    monkeypatch.setattr("tatbot_bridge.station.observe", observe)
    ex, _ = _executor(tmp_path, hardware="real", registered=True)
    cap.prime_station(ex, DRAW)
    assert shots_read == [2]
    assert ex._station_fix is FIX

    loads = {}
    monkeypatch.setattr(ink_spec, "load_palette_load", lambda repo: loads)
    fix, touch, declarations = cap.read_station(ex, tmp_path / "again", read=cap._overhead_fix_quick)
    assert shots_read == [2, 2]
    assert fix is FIX and touch is None and declarations is loads


def test_a_real_rig_read_with_no_run_directory_is_a_line_not_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr("tatbot_bridge.station.observe", lambda *args, **kwargs: pytest.fail("no directory to keep"))
    ex, guard = _executor(tmp_path, hardware="real", registered=True)
    ex.run_dir = None
    cap.prime_station(ex, DRAW)
    assert guard._station == []
    assert any("no run directory" in text and "stand-in unavailable" in text for text in ex.events)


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
    assert any(f"keeps the arm off the {len(held)} station parts measured this goal" in text
               for text in ex.events)
    assert not any("no station part" in text for text in ex.events)


def test_the_rinse_holder_a_fix_places_is_kept_off_too(tmp_path):
    holder = PALETTE.copy()
    holder[:3, 3] += [0.0, 0.20, 0.0]
    ex, guard = _executor(tmp_path)
    cap.guard_station(ex, cap.fix_parts(ex, SimpleNamespace(base_from_palette=PALETTE.tolist(), rinse=holder.tolist())))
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


def _goal_executor(ex):
    """The parts of ArmExecutor begin_goal and end_goal use."""
    import threading

    return SimpleNamespace(_lock=threading.Lock(), busy=threading.Lock(), node=ex.node, arm=ex.arm,
                           stack=ex.stack, repo=ex.repo, land_requested=False, goal_active=False,
                           _settle=lambda: None, _close_camera=lambda: None, event=ex.event)


def test_a_simulated_goal_starts_with_no_station_part_and_keeps_its_own_to_its_end(tmp_path):
    """SessionNode shares one guard between its Draw and Touch goals: a Touch goal (tatbot ros calib run
    --station-only after the palette moved) never keeps the palette pose an earlier Draw read; a goal's own parts stay
    through its end (a LAND carried out there, end_goal) and on the idle arm until the next goal begins."""
    from tatbot_session.executor import ArmExecutor

    ex, guard = _executor(tmp_path, reader=_read)
    goal = _goal_executor(ex)
    assert ArmExecutor.begin_goal(goal)
    cap.prime_station(ex, DRAW)   # the Draw goal's read
    parts = list(guard._station)
    assert parts
    ArmExecutor.end_goal(goal)
    assert guard._station == parts
    goal._station_fix, goal._station_primed_at = FIX, 50.0   # what the Draw goal's prime left on the executor
    assert ArmExecutor.begin_goal(goal)   # the next goal, a Touch
    assert guard._station == []
    assert goal._station_fix is None and goal._station_primed_at is None   # nor its fix, nor its one-shot reuse
    ArmExecutor.end_goal(goal)


def _primed(tmp_path, monkeypatch, *, at=98.0):
    """An executor prime_station left a fix on at `at` (its clock), with a station_inputs that counts its reads."""
    ex, _ = _executor(tmp_path, reader=None)
    ex.clock = SimpleNamespace(now=lambda: 100.0)
    fix = SimpleNamespace(base_from_palette=PALETTE, rinse=None)
    ex._station_fix, ex._station_primed_at = fix, at
    calls = []
    monkeypatch.setattr(cap, "station_inputs", lambda *a, **k: (calls.append(1), (fix, None, None))[1])
    monkeypatch.setattr(cap, "_cached_station", lambda e, r: (fix, "touch", {"slot": "ok"}))
    return ex, fix, calls


def test_read_station_reuses_fresh_prime_fix_within_cache_window(tmp_path, monkeypatch):
    """A dip immediately after prime_station reuses the fresh overhead fix without a redundant capture, and says so;
    the read after it reads afresh, even inside the window: a dip's own read never arms the reuse."""
    ex, fix, calls = _primed(tmp_path, monkeypatch)
    got = cap.read_station(ex, tmp_path / "d0", op_id="d0", allow_cached=True)
    assert got == (fix, "touch", {"slot": "ok"})
    assert calls == []
    assert any("before page setup 2.0 s ago, without a new overhead read" in text for text in ex.events)
    cap.read_station(ex, tmp_path / "d1", allow_cached=True)
    cap.read_station(ex, tmp_path / "d2", allow_cached=True)
    assert len(calls) == 2


@pytest.mark.parametrize("at", [100.0 - cap.STATION_CACHE_FRESH_S - 1e-6, 100.5, None])
def test_read_station_reads_afresh_outside_the_window_or_without_a_prime(tmp_path, monkeypatch, at):
    """A prime older than STATION_CACHE_FRESH_S (or stamped after now, or none) is let go and the dip reads."""
    ex, _, calls = _primed(tmp_path, monkeypatch, at=at)
    cap.read_station(ex, tmp_path / "d0", allow_cached=True)
    assert len(calls) == 1 and ex._station_primed_at is None


def test_read_station_takes_a_prime_on_the_window_edge(tmp_path, monkeypatch):
    ex, _, calls = _primed(tmp_path, monkeypatch, at=100.0 - cap.STATION_CACHE_FRESH_S)
    cap.read_station(ex, tmp_path / "d0", allow_cached=True)
    assert calls == []


def test_a_read_refusing_the_cache_reads_and_lets_the_prime_go(tmp_path, monkeypatch):
    """A restart's withdrawal or a re-read from rest (allow_cached=False) reads the overhead, and the dip after it
    reads too: the primed fix is the first read's to take or let go."""
    ex, _, calls = _primed(tmp_path, monkeypatch)
    cap.read_station(ex, tmp_path / "w0", allow_cached=False)
    cap.read_station(ex, tmp_path / "d0", allow_cached=True)
    assert len(calls) == 2


def test_prime_station_arms_the_reuse_and_a_dips_read_does_not(tmp_path, monkeypatch):
    """prime_station's fix arms the next read's reuse; a dip's own read (station_inputs) caches its fix for a hidden
    tag but arms nothing."""
    ex, _ = _executor(tmp_path, reader=None, registered=True)
    ex.clock = SimpleNamespace(now=lambda: 50.0)
    monkeypatch.setattr(cap, "overhead_fix", _read)
    monkeypatch.setattr(cap, "station_inputs", _read)
    cap.prime_station(ex, {"ops": [{"op": "dip", "id": "d0"}], "resources": []})
    assert ex._station_primed_at == 50.0
    ex._station_primed_at = None
    cap.read_station(ex, tmp_path / "d0", allow_cached=True)
    assert ex._station_fix is FIX and ex._station_primed_at is None


class _Clock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def now(self) -> float:
        return self.t


def _slow_guard(ex, guard, clock, delay_s=1.0):
    """The guard takes `delay_s` (the clock's) to install each set of station parts."""
    install = guard.set_station

    def set_station(parts):
        clock.t += delay_s
        install(parts)

    guard.set_station = set_station


DIPS = {"ops": [{"op": "dip", "id": "d0"}], "resources": []}
MOVED = PALETTE.copy()
MOVED[0, 3] += 0.05


@pytest.mark.parametrize("dip_at, fresh_reads, pose", [(10.5, 1, "B"), (9.5, 0, "A")], ids=["expired", "fresh"])
def test_the_primes_age_counts_from_its_reader_not_from_the_guards_install(tmp_path, monkeypatch, dip_at,
                                                                         fresh_reads, pose):
    """The prime's reader returns pose A at 0 s and the guard takes 1 s to install its parts: the first dip at
    10.5 s is 10.5 s after the palette was seen and reads it afresh (pose B); at 9.5 s it takes the prime's A."""
    a, b = SimpleNamespace(base_from_palette=PALETTE, rinse=None), SimpleNamespace(base_from_palette=MOVED, rinse=None)
    ex, guard = _executor(tmp_path, reader=None, registered=True)
    ex.clock = clock = _Clock()
    _slow_guard(ex, guard, clock)
    calls = []
    monkeypatch.setattr(cap, "overhead_fix", lambda ex, directory: (a, None, None))
    monkeypatch.setattr(cap, "station_inputs", lambda ex, directory: (calls.append(clock.t), (b, None, None))[1])
    monkeypatch.setattr(cap, "_cached_station", lambda e, r: (e._station_fix, "touch", {}))
    cap.prime_station(ex, DIPS)
    assert clock.t == 1.0 and ex._station_primed_at == 0.0
    clock.t = dip_at
    got = cap.read_station(ex, tmp_path / "d0", op_id="d0", allow_cached=True)
    assert len(calls) == fresh_reads
    assert got[0] is {"A": a, "B": b}[pose]
    assert ex._station_primed_at is None


def test_a_prime_re_read_from_rest_is_stamped_when_its_reader_returns(tmp_path, monkeypatch):
    """The arm hid the tag, so the prime retracts to rest and reads again (_clear_and_reread_station): the reuse is
    armed at that read's return (5 s), not after the guard installed its parts (6 s)."""
    from tatbot_bridge.station import UnmeasuredError

    ex, guard = _executor(tmp_path, reader=None, registered=True)
    ex.clock = clock = _Clock()
    _slow_guard(ex, guard, clock)
    q = np.zeros(6)
    ex.io = SimpleNamespace(measured=lambda: q)

    def clear_view(ledger):
        q[0] += 0.5   # retracted to rest
        clock.t += 4.0

    ex.clear_view = clear_view
    reads = []

    def overhead(ex, directory):
        reads.append(clock.t)
        if len(reads) == 1:
            raise UnmeasuredError("the D555 measured the palette tag in 0 of 24 shots (the tag unseen)")
        clock.t += 1.0
        return FIX, None, None

    monkeypatch.setattr(cap, "overhead_fix", overhead)
    cap.prime_station(ex, DIPS, ledger=object())
    assert reads == [0.0, 4.0] and clock.t == 6.0
    assert ex._station_primed_at == 5.0 and ex._station_fix is FIX


def test_a_prime_whose_parts_cannot_be_installed_arms_no_reuse(tmp_path, monkeypatch):
    ex, guard = _executor(tmp_path, reader=None, registered=True)
    ex.clock = _Clock()

    def refuse(parts):
        raise RuntimeError("the guard could not place the station's parts")

    guard.set_station = refuse
    monkeypatch.setattr(cap, "overhead_fix", _read)
    cap.prime_station(ex, DIPS)
    assert getattr(ex, "_station_primed_at", None) is None
    assert any("the palette was not measured before page setup" in text for text in ex.events)


def test_saved_fix_guards_startup_goal_reset_and_retract_without_aiming(tmp_path, monkeypatch, toward_the_estop):
    from tatbot_bridge.station import UnmeasuredError
    from tatbot_session.executor import ArmExecutor

    station.save_guard_fix("xarm", FIX)
    ex, guard = _executor(tmp_path, hardware="real", registered=True)
    assert FIX.measured_utc in ex.events[0] and "station guard stand-in" in ex.events[0]
    assert "from palette_" in guard.refusal("xarm", toward_the_estop.q)
    goal = _goal_executor(ex)
    goal._station_fix, goal._station_primed_at = FIX, 0
    assert ArmExecutor.begin_goal(goal)
    assert goal._station_fix is goal._station_primed_at is None
    assert "from palette_" in guard.refusal("xarm", toward_the_estop.q)
    ArmExecutor.end_goal(goal)

    reads, retractions = [], []
    q = np.zeros(7)
    ex.io = SimpleNamespace(measured=lambda: q)

    def hidden(*args, **kwargs):
        reads.append(1)
        raise UnmeasuredError("palette tag unseen")

    def retract(ledger):
        retractions.append(guard.refusal("xarm", toward_the_estop.q))
        q[0] += 0.5

    monkeypatch.setattr("tatbot_bridge.station.observe", hidden)
    ex.clear_view = retract
    cap.prime_station(ex, DIPS, ledger=object())
    assert len(reads) == 2 and len(retractions) == 1 and "from palette_" in retractions[0]
    assert "not measured" in ex.events[-1] and "station guard stand-in" in ex.events[-1]
    with pytest.raises(UnmeasuredError, match="tag unseen"):
        cap.Cycle(ex, {"slot": "inkcap_L1"}, "d0", 0, None)
    with pytest.raises(UnmeasuredError, match="tag unseen"):
        cap.station_seen(ex, "depth")
    assert "from palette_" in guard.refusal("xarm", toward_the_estop.q)


@pytest.mark.parametrize("reader", ["prime", "dip"])
def test_fresh_read_moves_the_guard_and_replaces_its_disk_record(tmp_path, monkeypatch, reader):
    from tatbot_session.executor import ArmExecutor

    station.save_guard_fix("xarm", FIX)
    path = station.guard_fix_path("xarm")
    ex, guard = _executor(tmp_path, hardware="real", registered=True)
    old_estop = next(part[2] for part in guard._station if part[0] == "palette_estop")
    pose = FIX.base_from_palette.copy()
    pose[0, 3] += 0.05
    fresh = replace(FIX.posed(pose, FIX.ball + [0.05, 0, 0]), measured_utc="2026-12-08T20:15:00Z", rinse=pose)
    monkeypatch.setattr("tatbot_bridge.station.observe", lambda *args, **kwargs: fresh)
    with path.open() as old:
        if reader == "prime":
            cap.prime_station(ex, DRAW)
        else:
            monkeypatch.setattr(station, "load_touch", lambda arm: object())
            assert cap.read_station(ex, tmp_path / "dip", allow_cached=False)[0] is fresh
        assert json.load(old) == FIX.as_dict()  # an open reader still has the complete original inode
    assert station.load_guard_fix("xarm").as_dict() == fresh.as_dict()
    assert ex._station_fix is fresh and guard.station_stand_in == ""
    assert any("fresh overhead fix" in event for event in ex.events)
    parts = {p[0]: p[2] for p in guard._station}
    assert "rinse_cup" in parts and len(parts) == len(guard._station)
    assert np.linalg.norm(parts["palette_estop"] - old_estop) == pytest.approx(0.05)

    goal = _goal_executor(ex)
    assert ArmExecutor.begin_goal(goal)
    assert goal._station_fix is goal._station_primed_at is None
    assert fresh.measured_utc in guard.station_stand_in
    assert len(parts) == len(guard._station)
    ArmExecutor.end_goal(goal)
    _, restarted = _executor(tmp_path, hardware="real", registered=True)
    assert {p[0] for p in restarted._station} == parts.keys()
    assert all(np.allclose(p[2], parts[p[0]]) for p in restarted._station)


@pytest.mark.parametrize("record", [None, "{", "[]", {"arm": "other"}, {"base_from_palette": [[0]]},
                                    {"rinse": [[float("nan")]]}, {"source": "wrist_tag"}])
def test_missing_or_corrupt_guard_record_is_reported(tmp_path, record):
    path = station.guard_fix_path("xarm")
    if isinstance(record, dict):
        path.write_text(json.dumps(FIX.as_dict() | record))
    elif record is not None:
        path.write_text(record)
    ex, guard = _executor(tmp_path, hardware="real", registered=True)
    assert guard._station == [] and "stand-in unavailable" in ex.events[0]
    ex.run_dir = None
    cap.prime_station(ex, DRAW)
    assert "no run directory" in ex.events[-1] and "stand-in unavailable" in ex.events[-1]


def test_stand_in_uses_full_caps_when_declarations_are_unreadable(tmp_path, monkeypatch):
    import ink_spec

    def unreadable(repo):
        raise ValueError("unreadable palette load")

    station.save_guard_fix("xarm", FIX)
    monkeypatch.setattr(ink_spec, "load_palette_load", unreadable)
    ex, guard = _executor(tmp_path, hardware="real", registered=True)
    expected = {p[0]: p for p in cap.fix_parts(ex, FIX) if p[0].startswith("inkcap_")}
    assert len(expected) == 17
    assert {p[0]: p[4] for p in guard._station if p[0] in expected} == {k: p[4] for k, p in expected.items()}


@pytest.mark.parametrize("hardware", ["sim", "mock"])
def test_only_real_hardware_takes_station_geometry_from_disk(tmp_path, hardware):
    station.save_guard_fix("xarm", FIX)
    ex, guard = _executor(tmp_path, hardware=hardware, registered=True)
    cap.guard_station(ex)
    cap.prime_station(ex, DRAW)
    assert not guard._station and not ex.events


def test_failed_disk_replace_preserves_old_record_and_guards_new_pose_in_memory(tmp_path, monkeypatch):
    from pathlib import Path

    station.save_guard_fix("xarm", FIX)
    ex, guard = _executor(tmp_path, hardware="real", registered=True)
    pose = FIX.base_from_palette.copy()
    pose[1, 3] -= 0.04
    fresh = replace(FIX.posed(pose, FIX.ball + [0, -0.04, 0]), measured_utc="2026-12-08T20:15:00Z")
    monkeypatch.setattr("tatbot_bridge.station.observe", lambda *args, **kwargs: fresh)

    def disk_full(candidate, path):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", disk_full)
    cap.prime_station(ex, DRAW)
    assert any("retained in memory only" in event for event in ex.events)
    assert station.load_guard_fix("xarm").as_dict() == FIX.as_dict()
    cap.guard_station(ex)
    assert fresh.measured_utc in guard.station_stand_in
    expected = {p[0]: p[2] for p in cap.fix_parts(ex, fresh)}
    assert all(np.allclose(p[2], expected[p[0]]) for p in guard._station)


def test_dip_with_missing_touch_keeps_new_overhead_geometry_and_drops_old_aim(tmp_path, monkeypatch):
    station.save_guard_fix("xarm", FIX)
    ex, guard = _executor(tmp_path, hardware="real", registered=True)
    ex._station_fix, ex._station_primed_at = FIX, None
    pose = FIX.base_from_palette.copy()
    pose[1, 3] -= 0.04
    fresh = replace(FIX.posed(pose, FIX.ball + [0, -0.04, 0]), measured_utc="2026-12-08T20:15:00Z")
    monkeypatch.setattr("tatbot_bridge.station.observe", lambda *args, **kwargs: fresh)
    with pytest.raises(station.StaleStationError, match="has not been touched"):
        cap.Cycle(ex, {"slot": "inkcap_large_2"}, "d0", 0, None)
    assert ex._station_fix is ex._station_primed_at is None
    assert guard.station_stand_in == "" and station.load_guard_fix("xarm").as_dict() == fresh.as_dict()


@pytest.mark.parametrize(("tool", "seed"), [
    ("lutin-3rl-bugpin", [.08622053, .60511973, .07209604, .74564104, -.19600457, .14995879, -.18654032]),
    ("lutin-5rl-mast", [.07537519, .60458732, .07230490, .74503808, -.19844516, .14984710, -.19537732]),
    ("lutin-3rl-bugpin", [-.18889470, -.21698025, -.36613488, .55038066, -.11267804, .75389892, -1.01466521]),
], ids=["yellow-3rl", "yellow-5rl", "returned-from-yellow-cap"])
def test_rinse_approach_clears_the_stepped_rig(tmp_path, monkeypatch, tool, seed):
    """Measured joints at the three refused rinse goals, with the rehearsal TCP, station fix and touch. From the two
    yellow ones the direct approach took the dual-D405 bracket's camera 7 mm from the touchscreen's mount; the D405 on
    the hub's +Y camera module keeps 112 mm off it. From the third the R7 tag cube went 7 mm into the pole's head; the
    hub keeps 126 mm off it. Each direct approach is now clear, and each visit returns to where it started."""
    import ink_spec
    import tool_spec
    import yaml
    from tatbot_description.transforms import rpy_matrix
    from tatbot_motion import dip as cap_motion
    from tatbot_motion import to_knots
    from tatbot_motion.collision import FIXED_BODIES, RIG_KEEPOUTS

    repo = repo_root()
    workspace = yaml.safe_load((repo / "config/examples/workspace.yaml").read_text())
    workspace["xarm"]["tool_id"] = tool
    monkeypatch.setattr(tool_spec, "read_workspace", lambda repo: workspace)
    palette = rpy_matrix([.4238228, -.2029891, -.1937854], [0, 0, np.arctan2(-.1293294, -.9916017)])
    holder = rpy_matrix([.4901722, -.0969869, -.2067949], [0, 0, np.arctan2(-.9761777, .2169724)])
    fix = station.from_poses("xarm", [palette], FIX.measured_utc, repo / "urdf/merged_palette_v9.urdf", "overhead_tag",
                             {"rinse": {"gap_mm": 87.92, "rise_mm": 18.99}})
    fix = replace(fix, rinse=holder)
    rotation = np.diag([1., -1., -1.])
    touch = station.StationTouch("xarm", tool, np.array([.424, -.2028, -.1384]), rotation,
                                 np.array([0., 0., .070]), [0.] * 7, fix, "touch", fix.measured_utc)
    installed = {"inkcap_large_1", "inkcap_large_2", "inkcap_medium_1", "inkcap_medium_2", "inkcap_medium_3"}
    loads = {slot: ink_spec.SlotLoad(slot, None, cap_present=slot in installed) for slot in ink_spec.load_palette(repo)}
    loads["rinse_cup"] = ink_spec.SlotLoad("rinse_cup", "water", cap_present=True, level_lower_bound_m=.020)
    loads["inkcap_medium_1"] = ink_spec.SlotLoad("inkcap_medium_1", "dynamic_orange",
                                                 cap_present=True, level_lower_bound_m=.007)
    ex, guard = _executor(tmp_path, reader=lambda *_: (fix, touch, loads))
    guard.keep_out_of(repo, RIG_KEEPOUTS, ["xarm"])
    ex.io = SimpleNamespace(measured=lambda: np.array(seed), clearance=guard.refusal)
    ex.kin, ex.motion, ex.knot_rate = Kinematics.from_repo(repo), load_motion(), 100
    ex.used = lambda: rpy_matrix([.4, .1, -.127], [0, 0, -1.5708])
    ex.machine = None
    resource = {"slot": "rinse_cup", "ink_id": "water", "tool": {"id": tool}, "pen_mode": "hover",
                "dip_in_cap": True, "dip": {"above_ink_m": 0., "dwell_s": 30., "hover_m": .008,
                                            "mm_per_dip": 120., "speed_m_s": .01, "wall_margin_m": .0015}}
    cycle = cap.Cycle(ex, resource, "rinse", 0, None, onward=True)
    direct = cap_motion.plan_approach(cycle.dip, q_seed=seed, kin=ex.kin, motion=ex.motion,
                                      base_from_page=ex.used(), station_top_m=cycle.station_top, check=cycle.check)
    assert guard.refusal("xarm", to_knots(direct, ex.knot_rate).q) is None
    traj = cycle.plan("approach", seed)
    for phase in ("approach", "descend", "retract"):
        if phase != "approach":
            traj = cycle.plan(phase, traj.q[-1])
        assert guard.refusal("xarm", to_knots(traj, ex.knot_rate).q) is None
        gap = guard.scene.parts_clearance("xarm", traj.q, guard._keepouts, skip=FIXED_BODIES,
                                          max_step_rad=guard.step_rad)
        assert gap.raw_m >= .010, (phase, gap)
        pose = ex.kin.fk(traj.q[-1])
        cycle.at_end(phase, pose)
        np.testing.assert_allclose(pose[:3, :3], rotation, atol=1e-3)
    # A stations-only visit must also return to its high starting pose before the orange dip.
    back = cycle.plan("return", traj.q[-1])
    assert guard.refusal("xarm", to_knots(back, ex.knot_rate).q) is None
    assert cap_motion.return_miss(ex.kin.fk(back.q[-1]), cycle.return_tcp) is None
    seed = traj.q[-1]
    orange = {**resource, "slot": "inkcap_medium_1", "ink_id": "dynamic_orange",
              "dip": {**resource["dip"], "above_ink_m": .0015, "dwell_s": 4.}}
    next_cap = cap.Cycle(ex, orange, "orange", 1, None, return_tcp=cycle.return_tcp, from_cap=True)
    onward = next_cap.plan("approach", seed)
    assert guard.refusal("xarm", to_knots(onward, ex.knot_rate).q) is None
    next_cap.at_end("approach", ex.kin.fk(onward.q[-1]))
    np.testing.assert_array_equal(next_cap.return_tcp, cycle.return_tcp)


def test_blocked_cap_to_cap_approach_does_not_detour_to_the_page(monkeypatch):
    tried = []

    def blocked(dip, **kwargs):
        tried.append(kwargs.get("via_xy"))
        raise RuntimeError("blocked route")

    monkeypatch.setattr(cap.cap_motion, "plan_approach", blocked)
    ex = SimpleNamespace(used=lambda: np.eye(4), io=SimpleNamespace(), event=lambda *args: None)
    cycle = SimpleNamespace(ex=ex, dip=SimpleNamespace(cap=SimpleNamespace(slot="inkcap_medium_1")),
                            station_top=0., op_id="dip", from_cap=True)
    with pytest.raises(RuntimeError, match="blocked route"):
        cap.Cycle._approach(cycle, {})
    assert tried == [None]


@pytest.mark.parametrize("hidden_first", [False, True])
def test_conflicting_palette_stops_setup_even_on_reread(tmp_path, hidden_first):
    from tatbot_bridge.station import PaletteMismatchError, UnmeasuredError

    q = REST.copy()

    def read(ex, directory):
        if hidden_first and np.array_equal(q, REST):
            raise UnmeasuredError("tag unseen")
        raise PaletteMismatchError("wrong palette")

    ex, _ = _executor(tmp_path, reader=read)
    ex.io = SimpleNamespace(measured=lambda: q)
    ex.clear_view = lambda ledger: q.fill(0.)
    with pytest.raises(PaletteMismatchError, match="wrong palette"):
        cap.prime_station(ex, {"ops": [{"op": "dip", "id": "d0001"}]}, ledger=object())


def test_station_restore_error_refuses_goal_and_releases_arm(tmp_path, monkeypatch):
    from tatbot_session.executor import ArmExecutor

    ex, _ = _executor(tmp_path, reader=_read)
    goal = _goal_executor(ex)
    goal.end_goal = lambda: ArmExecutor.end_goal(goal)

    def missing_palette(executor):
        raise FileNotFoundError("missing palette model")

    with monkeypatch.context() as patch:
        patch.setattr(cap, "guard_station", missing_palette)
        with pytest.raises(RuntimeError, match="cannot restore station guard: missing palette model"):
            ArmExecutor.begin_goal(goal)
    assert not goal.goal_active and not goal.busy.locked()
    assert ArmExecutor.begin_goal(goal)
    goal.end_goal()


def test_standalone_fix_replaces_running_guard_at_next_goal(tmp_path, monkeypatch):
    from tatbot_calib import cli
    from tatbot_session.executor import ArmExecutor

    station.save_guard_fix("xarm", FIX)
    ex, guard = _executor(tmp_path, hardware="real", registered=True)
    old = next(part[2] for part in guard._station if part[0] == "palette_estop")
    pose = FIX.base_from_palette.copy()
    pose[0, 3] += 0.09
    fresh = replace(FIX.posed(pose, FIX.ball + [0.09, 0, 0]), measured_utc="2026-12-08T20:15:00Z")
    config = {"hardware": "mock"}
    monkeypatch.setattr(cli, "_stack", lambda repo: config)
    monkeypatch.setattr(cli, "observe", lambda *args, **kwargs: fresh)
    cli.measure(tmp_path, "xarm", 8, tmp_path)
    assert station.load_guard_fix("xarm").measured_utc == FIX.measured_utc
    monkeypatch.setenv("TATBOT_ROS_EFFECTIVE", "hardware=real page=fixed")
    cli.measure(tmp_path, "xarm", 8, tmp_path)
    station.save_guard_fix("xarm", FIX)  # a delayed older writer
    assert station.load_guard_fix("xarm").as_dict() == fresh.as_dict()
    goal = _goal_executor(ex)
    assert ArmExecutor.begin_goal(goal)
    assert goal._station_fix is None
    assert fresh.measured_utc in guard.station_stand_in
    new = next(part[2] for part in guard._station if part[0] == "palette_estop")
    assert np.linalg.norm(new - old) == pytest.approx(0.09)
    ArmExecutor.end_goal(goal)

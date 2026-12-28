"""A palette dip in the arm's executor (ros/README.md section 6).

The cap is placed by the station touch (tatbot_motion.station.touched_palette): the probe's ball where the
calibration's touches met it, the palette's yaw from a fresh overhead fix, which also says whether the palette has
moved since the touch. The rinse cup stands off the palette in its own holder, which the same fix places by its tag:
it is aimed at as that fix puts it against the palette, carried to the touched palette (tatbot_motion.rinse). Then approach (page to the cap's hover), descend, dwell, retract along the cap's axis and
return to the page standoff. tatbot_motion.dip checks each planned tick, and the session checks the measured
pose as it polls the goal. In hover, descend and dwell the tool end may go at most 1 mm below dwell height
and must stay within the bore's lateral slack below hover height. On drain rise, drain, retract and cap exit,
the cap check keeps only the 0.5 mm clearance above the inner floor. Station collision checks still apply.

The machine is off except during the dwell, and the drain after it when the resource's dip has one (drain_s: the
tool's end held drain_above_rim_m over the rim, the machine still running, before the retract). It runs there when
the dip has a machine switch and a recorded needle reach and the resource is not in hover mode. The tube's
dwell target is the lower of above_ink_m over the declared ink and 0.5 mm below the rim.

Each dip that ran its machine in an ink cap lowers that cap's declared level by what the cartridge takes (its
datasheet's dip.uptake_ul over the bore's area), so the next dip comes down to where the ink now stands (took).

A phase that ended off its place (the end checks of at_end, no tick's fault) withdraws and dips again once with no
key; a return judged at the page standoff once the arm settles is planned again once, then goes on from where it is
(back). A latch, a tick's fault or a second miss waits for continue or land, withdraws (along the cap's axis when the
tool may be in the cap, then back to the page) and is dipped again, or lands. A cancel holds where it is; while the
tool may be in a cap a marker (tatbot_session.lease) refuses landing, and the next draw on that arm withdraws first.
"""
from __future__ import annotations

import dataclasses
import re
import time

import numpy as np
from tatbot_description import registration_path
from tatbot_motion import dip as cap_motion
from tatbot_motion import rinse, station, to_knots
from tatbot_motion.collision import PALETTE_BODY_MARGIN_M

from tatbot_session import config, machine, rules
from tatbot_session.executor import Cancelled
from tatbot_session.lease import clear_in_cap, in_cap, mark_in_cap
from tatbot_session.ports import Event

IMMERSED = ("descend", "dwell", "retract")
RUNNING = ("dwell", "drain")                # the phases the machine runs in
HOLLOW = ("hover", "cap_exit", "drain_rise", "drain", *IMMERSED)   # stages where the tool may be over or in its cap

# Height repeatability of the station's eight-shot D555 fix (tatbot_motion.station, MOVED_M measurement).
RIM_HEIGHT_REPEAT_M = 0.0003
MENISCUS_WALL_MARGIN_M = 0.0025   # stay well inside the cap bore wall so rim stereo bleed is excluded
MENISCUS_RIM_MARGIN_M = 0.0020    # exclude top 2 mm rim-bleed band (black ink drops out; white rim bleeds inward)
MENISCUS_MIN_POINTS = 30          # minimum bore depth samples needed to trust an optical meniscus reading
MENISCUS_MAX_MAD_M = 0.0012       # reject noisy, specular or wall-mixed bore depth readings


def _cam_to_base(pc: np.ndarray, base_from_camera: np.ndarray, tcp=None, tip_cam=None, turn=None) -> np.ndarray:
    """Transform camera-frame 3D points into arm base, pinned at the calibrated tip when available."""
    rot, origin = base_from_camera[:3, :3], base_from_camera[:3, 3]
    if tip_cam is None or tcp is None:
        return pc @ rot.T + origin
    tip = np.asarray(tip_cam, float)
    if turn is not None:
        from tatbot_session import curved as surface
        pc = (pc - tip) @ surface.rotation(turn).T + tip
    shift = np.asarray(tcp, float)[:3, 3] - (rot @ tip + origin)
    return pc @ rot.T + origin + shift


def measure_meniscus(depth_raw, meta: dict | None, shape, cap: cap_motion.Cap, base_from_camera: np.ndarray, *,
                     tcp=None, tip_cam=None, turn=None) -> tuple[float | None, dict]:
    """Measure ink meniscus height (m over cap.inner_floor_m) from a wrist depth frame taken over the cap.

    Projects depth points into the cap's local frame, keeps those strictly inside the bore (shrunk by
    MENISCUS_WALL_MARGIN_M) and below the rim, and returns (median_level_m, info) when enough low-MAD points
    are present; otherwise (None, {"why": ...}) so the caller falls back to the declared level.
    """
    from tatbot_session import gauge

    if depth_raw is None or meta is None:
        return None, {"why": "no depth"}
    inner_r = cap.bore_radius_m - MENISCUS_WALL_MARGIN_M
    if inner_r <= 0.001:
        return None, {"why": "bore too narrow"}
    pc, _, _ = gauge._points(depth_raw, meta, shape)
    if not len(pc):
        return None, {"why": "empty depth"}
    pts_base = _cam_to_base(pc, np.asarray(base_from_camera, float), tcp=tcp, tip_cam=tip_cam, turn=turn)
    cap_from_base = np.linalg.inv(cap.base_from_cap)
    pts_cap = pts_base @ cap_from_base[:3, :3].T + cap_from_base[:3, 3]
    r, z = np.hypot(pts_cap[:, 0], pts_cap[:, 1]), pts_cap[:, 2]
    z_bore = z[(r < inner_r) & (z >= cap.inner_floor_m - 0.001) & (z <= cap.rim_m - MENISCUS_RIM_MARGIN_M)]
    if len(z_bore) < MENISCUS_MIN_POINTS:
        return None, {"why": f"only {len(z_bore)} pts in bore", "points": int(len(z_bore))}
    z_med = float(np.median(z_bore))
    mad = float(np.median(np.abs(z_bore - z_med)))
    level_m = z_med - cap.inner_floor_m
    info = {"points": int(len(z_bore)), "mad_m": mad, "level_m": level_m}
    if mad > MENISCUS_MAX_MAD_M:
        return None, {**info, "why": f"mad {mad * 1000:.2f} mm"}
    if not (0.0005 <= level_m <= cap.rim_m - cap.inner_floor_m - MENISCUS_RIM_MARGIN_M):
        return None, {**info, "why": f"level {level_m * 1000:.2f} mm outside bore"}
    return level_m, info


@dataclasses.dataclass(frozen=True)
class Needles:
    """Full extension inside the tube-end radius. Power off leaves the cam at an unknown angle."""
    axis_tcp: np.ndarray
    reach_m: float
    radius_m: float

    @classmethod
    def from_tool(cls, kin, q, spec, reach_m):
        pen = kin.frame(q, f"{kin.arm}/tattoo_pen")
        return cls(kin.fk(q)[:3, :3].T @ pen[:3, 2], reach_m, spec.profile[-1][1])

    def below(self, pose, up):
        """Furthest extent below the TCP along the rim normal, including the low edge of a tilted group."""
        cosine = (pose[..., :3, :3] @ self.axis_tcp) @ up
        across = np.sqrt(np.maximum(0.0, 1.0 - cosine**2))
        return self.reach_m * np.maximum(0.0, -cosine) + self.radius_m * across + RIM_HEIGHT_REPEAT_M


def dip(ex, resource: dict, op_id: str, index: int, ledger, *, onward: bool = False, return_tcp=None) -> bool:
    """True when the dip completes, including a dry dip to the hover or a dip that stays over the cap after
    a sheet move. False after withdrawal when the caller should retry. Raises Landed or Cancelled as requested.

    `onward` ends the dip at its cap's hover, out of the cap, for a dip that follows at once: a rinse before its
    ink's first dip, which went back over the skin only to leave it again for the palette (owner, 2026-11-16). The
    page standoff it left stays with the executor (cup_return), and the next dip, which leaves from over this cap,
    returns there."""
    ex.stop_preplan()
    ex.snag_guard(False)   # the needle left the work at the standoff; a cap is not the work
    ex.require_off("a dip")
    rinse_keepout = ex.rinse_keepout
    ex.rinse_keepout = None   # this dip takes the posts even if its station read or setup fails
    from_cap = ex.cup_return is not None
    target_return = ex.cup_return if from_cap else return_tcp
    cycle = Cycle(ex, resource, op_id, index, ledger, return_tcp=target_return, onward=onward,
                  rinse_keepout=rinse_keepout, from_cap=from_cap)
    ex.cup_return = None   # taken: a dip withdrawn to the page, or made again, leaves from the page
    done = cycle.run()
    if done and cycle.onward:
        ex.cup_return = cycle.return_tcp
        ex.rinse_keepout = cycle.rinse_keepout
    return done


def withdraw_after_restart(ex, program: dict, marker: dict, ledger) -> None:
    """A dip that ended with its tool possibly in a cap (a crash, a cancel, a reboot): straight out along the cap
    axis from the measured pose, then up and back to where it left the page."""
    ex.event(Event.KIND_PAGE, f"the tool may be in cap {marker['slot']} (run {marker['run']}): withdrawing first")
    ex.require_off("cap withdrawal")
    Cycle(ex, marker["resource"], marker["op"], 0, ledger,
          return_tcp=np.asarray(marker["return_tcp"]), allow_cached=False).withdraw()


def _dry_level(load, slot: str, cap) -> float:
    """A rehearsal's dry dip (a hover resource, ros_program.rehearsal dip_slot) flies to the cap's hover and back, never
    into it: a cap declared present (whatever it holds), its declared level or half its depth for the Dip's checks."""
    if load is None or load.cap_present is not True:
        raise RuntimeError(f"a dry dip flies to a cap that stands there: {slot} is "
                           + ("no cap" if load is not None and load.cap_present is False else "not declared"))
    return load.level_lower_bound_m or (cap.rim_m - cap.inner_floor_m) / 2


def _load(load, slot: str, ink_id: str):
    """The cap's declared ink level (m over its inner floor); RuntimeError unless it holds this ink."""
    if load is None or load.cap_present is not True or load.ink_id != ink_id or load.level_lower_bound_m is None:
        held = "nothing declared" if load is None else (f"{load.ink_id or 'no ink'}, level "
                                                         f"{load.level_lower_bound_m}")
        raise RuntimeError(f"cap {slot} must be declared with {ink_id} and its level (tatbot ros palette load "
                           f"{slot}={ink_id} --level-mm {slot}=MM); it holds {held}")
    return float(load.level_lower_bound_m)


def station_inputs(ex, directory):
    """The fresh overhead fix, station touch and slot declarations for one dip."""
    import ink_spec
    from tatbot_bridge.station import observe

    fix = observe(ex.repo, ex.arm, 8, directory, registration_path(ex.stack, ex.arm))
    try:
        return fix, station.load_touch(ex.arm), ink_spec.load_palette_load(ex.repo)
    except (RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError):
        # This sighting supersedes the older one even when the dip cannot use its inputs.
        ex._station_fix = ex._station_primed_at = None
        _guard_overhead_fix(ex, fix, None)
        raise


def overhead_fix(ex, directory, *, shots: int = 8):
    """The fresh overhead fix and the caps' declarations without the touch, for the read before page setup
    (prime_station): the fix alone places the parts the guard keeps every goal off (fix_parts), so an untouched
    station or a pen-only rig is still kept off. Each dip reads the touch itself (station_inputs) and refuses without
    it. Declarations that cannot be read count every cap present at full height (station.inkcap_rims, load=None)."""
    from tatbot_bridge.station import observe

    fix = observe(ex.repo, ex.arm, shots, directory, registration_path(ex.stack, ex.arm))
    return fix, None, _declared_loads(ex)


def _overhead_fix_quick(ex, directory):
    """Use two overhead shots to place the guard's parts for a goal without dips."""
    return overhead_fix(ex, directory, shots=2)


def _declared_loads(ex):
    return station.guard_loads(ex.repo)


def _is_tag_unseen(error: BaseException) -> bool:
    from tatbot_bridge.station import UnmeasuredError

    return isinstance(error, UnmeasuredError) and "tag unseen" in str(error).lower()


def _cached_station(ex, read):
    cached = getattr(ex, "_station_fix", None)
    if cached is None:
        return None
    if read is station_inputs:
        import ink_spec

        return cached, station.load_touch(ex.arm), ink_spec.load_palette_load(ex.repo)
    if read in (overhead_fix, _overhead_fix_quick):
        return cached, None, _declared_loads(ex)
    return cached


def _cache_station(ex, read, result) -> None:
    fix = result[0]
    if fix is not None:
        _guard_overhead_fix(ex, fix, result[2])
        ex._station_fix = fix if read in (station_inputs, overhead_fix, _overhead_fix_quick) else result


def _real_station(ex) -> bool:
    return ex.stack.get("hardware") == "real" and registration_path(ex.stack, ex.arm) is not None


def _station_guard(ex):
    """The station reader can also run without a node or collision scene."""
    return getattr(getattr(ex, "node", None), "guard", None)


def _guard_overhead_fix(ex, fix, loads) -> None:
    guard = _station_guard(ex)
    if guard is not None:
        guard.set_station(fix_parts(ex, fix, loads))
        if _real_station(ex):
            ex.event(Event.KIND_PAGE, guard.remember_station(ex.arm, fix))


def guard_station(ex, parts: list | None = None) -> None:
    """Install this goal's station geometry, or restore guard-only protection when a goal starts."""
    guard = _station_guard(ex)
    if guard is None:
        return
    if parts is None and _real_station(ex):
        ex.event(Event.KIND_PAGE, guard.restore_station(ex.repo, ex.arm))
    else:
        guard.set_station([] if parts is None else parts)


def _station_protection(ex) -> str:
    guard = _station_guard(ex)
    if guard is not None and _real_station(ex) and guard.station_stand_in:
        return guard.station_stand_in
    held = len(getattr(guard, "_station", ()))
    if held:
        return f"the collision guard keeps the arm off the {held} station parts measured this goal"
    return "the collision guard keeps the arm off no station part until a station read places them"


def fix_parts(ex, fix, loads=None) -> list:
    """The palette's parts where the overhead's fix places it (station.parts: the e-stop, tag, camera and its mount,
    probe, every cap present) and the rinse holder's by the same fix, in the guard's world, the table at the palette's
    base height as a dip places them; [] without a guard. A dip replaces them with its own, placed by the touch."""
    guard = _station_guard(ex)
    if guard is None:
        return []
    with guard._lock:
        base = guard.scene.base_pose(ex.arm)
    return station.fix_world_parts(ex.repo, fix, base, loads)


def _program_uses_station(program: dict) -> bool:
    return any(op.get("op") == "dip" for op in program.get("ops", ())) or any(
        r.get("dip") is not None for r in program.get("resources", ())
    )


STATION_CACHE_FRESH_S = 10.0   # a station read this soon after prime_station's takes its fix (_take_primed_fix)


def _now(ex) -> float:
    return ex.clock.now() if hasattr(ex, "clock") else time.monotonic()


def _take_primed_fix(ex, op_id: str, *, allow_cached: bool, read):
    """The palette fix prime_station read, with a dip's fresh touch and cap declarations (_cached_station), when
    this read comes within STATION_CACHE_FRESH_S of it: the dip right after page setup skips a second overhead
    capture of a palette nothing has moved. Else None.

    Once only: the first station read after the prime takes the fix or lets it go, whatever it asks, so every later
    dip reads the overhead afresh (its onward rinse's holder, a palette the arm shadowed or someone moved). A dip's
    own read never arms it, a simulator's reader never takes it, and neither does a read that refuses the cached
    fix (allow_cached=False: a restart's withdrawal, a re-read from rest)."""
    primed_at, ex._station_primed_at = getattr(ex, "_station_primed_at", None), None
    if (primed_at is None or not allow_cached or read is not station_inputs
            or getattr(ex, "station_reader", None) is not None):
        return None
    age = _now(ex) - float(primed_at)
    if not 0.0 <= age <= STATION_CACHE_FRESH_S:
        return None
    cached = _cached_station(ex, read)
    if cached is not None:
        ex.event(Event.KIND_PAGE, f"using the palette pose measured earlier in this run, before page setup "
                 f"{age:.1f} s ago, without a new overhead read", op_id)
    return cached


def _is_palette_moved(error: BaseException) -> bool:
    return "the palette moved" in str(error)


def read_station(ex, directory, *, op_id: str = "", allow_cached: bool = True, read=None, prime: bool = False):
    """Read the overhead palette fix and station inputs, caching the latest unobstructed fix for this run and
    giving the guard the station's parts where it places them (fix_parts).

    When the arm itself hides the palette tag during a run (`allow_cached=True`), reuse the palette fix measured
    earlier in this run with fresh touch and cap-level declarations; the first read within STATION_CACHE_FRESH_S
    of prime_station's takes its fix without reading (_take_primed_fix). `read` is the real rig's reader when there is
    no simulator's (station_inputs, a dip's, by default; overhead_fix before page setup).

    `prime` (prime_station's reads only) arms that reuse once the fix is cached and in the guard, stamped when the
    reader returned: the window counts the palette's age, not the time the guard took to place its parts.
    """
    read = getattr(ex, "station_reader", None) or read or station_inputs
    primed = _take_primed_fix(ex, op_id, allow_cached=allow_cached, read=read)
    if primed is not None:
        return primed
    try:
        result = read(ex, directory)
    except Exception as error:
        if not (allow_cached and _is_tag_unseen(error)):
            raise
        cached = _cached_station(ex, read)
        if cached is None:
            raise
        ex.event(Event.KIND_PAGE, "palette tag unseen while the arm is over the work; using the palette pose "
                 "measured earlier in this run", op_id)
        return cached
    read_at = _now(ex)
    _cache_station(ex, read, result)
    if prime and result[0] is not None:
        ex._station_primed_at = read_at   # the next station read may take it (_take_primed_fix)
    return result


def _clear_and_reread_station(ex, where, ledger, read):
    if ledger is None or not hasattr(ex, "clear_view"):
        return None
    before = np.asarray(ex.io.measured(), float).copy()
    ex.clear_view(ledger)
    if float(np.max(np.abs(np.asarray(ex.io.measured(), float) - before))) <= 1e-4:
        return None
    from tatbot_bridge.station import PaletteMismatchError

    try:
        return read_station(ex, where, allow_cached=False, read=read, prime=True)[0]
    except PaletteMismatchError:
        raise
    except (RuntimeError, OSError, KeyError, ValueError):
        return None


def _station_to_prime(ex, dips: bool) -> bool:
    """Whether a goal reads the station before its page setup: one that dips, where a station can be read (the
    simulator's reader, or the arm's registration for the overhead); one that does not, where a palette stands to
    keep the arm off (the simulator's station, or the real rig's overhead and registration)."""
    reader = getattr(ex, "station_reader", None) is not None
    registered = registration_path(ex.stack, ex.arm) is not None
    return reader or registered if dips else reader or (registered and ex.stack.get("hardware") == "real")


def prime_station(ex, program: dict, ledger=None) -> None:
    """Measure the unobstructed palette pose before page setup moves the arm over the work, and keep every goal off
    the station's parts where it stands (read_station, fix_parts): the e-stop, tag, camera, probe and caps.

    Keeps the fix in memory for this draw goal only so later dips can reuse it if the arm itself occludes the
    palette tag, and the first station read after it takes it without reading when it comes soon enough
    (_take_primed_fix). If the arm of a goal that dips is already out over the work (for example after a cancelled run) and
    hides the tag, retracts to rest once and re-reads; a goal that does not dip reads once and moves nothing for
    it. An unreadable station leaves the guard on its stand-in or this goal's withdrawal geometry. Only a fix
    from this run can aim a dip or depth hold. A stack with no station to read reads nothing.

    On the real rig this read needs no touch (overhead_fix), whether the goal dips or not: the touch aims a dip,
    not the parts, and every dip reads it afresh (station_inputs) and refuses without it, as before.
    """
    dips = _program_uses_station(program)
    if not _station_to_prime(ex, dips):
        return
    guard = _station_guard(ex)
    if guard is not None and _real_station(ex) and not guard._station:
        guard_station(ex)  # also protect a direct caller's retract before the second read
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    where = None if ex.run_dir is None else ex.run_dir / "station" / f"prime-{stamp}"
    if where is None and getattr(ex, "station_reader", None) is None:
        fix, why = None, "no run directory to keep the overhead's shots in"
    else:
        from tatbot_bridge.station import PaletteMismatchError

        reader = overhead_fix if dips else _overhead_fix_quick
        try:
            fix, why = read_station(ex, where, allow_cached=False, read=reader, prime=True)[0], "no fix"
        except PaletteMismatchError:
            raise
        except (RuntimeError, OSError, KeyError, ValueError) as error:
            fix = _clear_and_reread_station(ex, where, ledger, overhead_fix) if dips and _is_tag_unseen(error) else None
            why = str(error)
    if fix is not None:
        ex.event(Event.KIND_PAGE, "palette pose measured before page setup for this run; the arm is kept off its "
                 "e-stop, tag, camera, probe and caps")
        return
    ex.event(Event.KIND_PAGE, f"the palette was not measured before page setup ({why}); {_station_protection(ex)}")


def station_seen(ex, op_id: str) -> None:
    """The dips' own station read (the overhead's fix of the palette, the touch, the caps), made once before a needle
    cartridge's depth hold on a person: a palette the overhead cannot place stops the run while nothing has touched
    the skin. On 2026-11-23 a cable lay over a corner of the palette's tag: the depth hold ran its dry needle on a
    forearm for 28 s, and the first dip after it then found the tag in 0 of 24 shots and ended the run."""
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    where = None if ex.run_dir is None else ex.run_dir / "station" / f"{op_id}-before-depth-{stamp}"
    read_station(ex, where, op_id=op_id, allow_cached=True)


class Cycle:
    def __init__(self, ex, resource: dict, op_id: str, index: int, ledger, *, return_tcp=None, onward=False,
                 rinse_keepout=None, allow_cached: bool = True, from_cap: bool | None = None):
        self.ex, self.resource, self.op_id, self.index, self.ledger = ex, resource, op_id, index, ledger
        self.guard = ex.node.guard
        if self.guard is None:
            raise RuntimeError("a dip needs the collision scene (stack.yaml collision) to keep clear of the station")
        slot = resource["slot"]
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        read = getattr(ex, "station_reader", None) or station_inputs
        where = ex.run_dir / "station" / f"{op_id}-{stamp}"
        try:
            fix, touch, loads = read_station(ex, where, op_id=op_id, allow_cached=allow_cached)
        except RuntimeError as error:
            if not (_is_palette_moved(error) and ledger is not None and hasattr(ex, "clear_view")):
                raise
            before = np.asarray(ex.io.measured(), float).copy()
            ex.clear_view(ledger)
            if float(np.max(np.abs(np.asarray(ex.io.measured(), float) - before))) <= 1e-4:
                raise
            ex.event(Event.KIND_PAGE, f"dip {slot}: re-reading palette from rest after shadowed fix ({error})", op_id)
            fix, touch, loads = read_station(ex, where, op_id=op_id, allow_cached=False)
        self.declared = read is station_inputs   # the caps' levels are the owner's declarations (took lowers them)
        self.state_dir = getattr(ex, "cap_state_dir", None)
        q = ex.io.measured()
        tcp_m = (np.linalg.inv(ex.kin.frame(q, f"{ex.arm}/tool_mount")) @ ex.kin.fk(q))[:3, 3]
        urdf, palette = station.palette_files(ex.repo)
        base_from_palette = station.touched_palette(touch, fix, tool_id=resource["tool"]["id"], tcp_m=tcp_m,
                                                    joint_offsets=station.joint_offsets(ex.repo, ex.arm),
                                                    palette_urdf=urdf,
                                                    same_body=station.same_machine(ex.repo, touch.tool_id,
                                                                                   resource["tool"]["id"]))
        with self.guard._lock:
            base = self.guard.scene.base_pose(ex.arm)
        zones = station.parts(base_from_palette, station.inkcap_rims(urdf, palette, load=loads,
                                                                     base_from_palette=base_from_palette), urdf)
        on_holder = cap_motion.station_of(palette, slot) == "rinse"
        base_from_rinse = rinse.carried(fix, base_from_palette) if on_holder or fix.rinse is not None else None
        table_z = float(base_from_palette[2, 3])
        holder_zones, holder_table_z = rinse.parts(ex.repo, base_from_rinse), table_z
        self.rinse_keepout = (holder_zones, table_z) if slot == rinse.SLOT else None
        if rinse_keepout and base_from_rinse is None and resource["ink_id"] != "water":
            why = (fix.detail.get("rinse") or {}).get("why") or ""
            if re.fullmatch(r"placed in 0 of [1-9][0-9]* shots \(the rinse holder's tag unseen\)", why):
                holder_zones, holder_table_z = rinse_keepout
                ex.event(Event.KIND_PAGE, "rinse holder tag unseen; keeping the cup and tag posts from the rinse", op_id)
        self.station_top = max(float(centre[2]) + (0.0 if post else radius)
                               for _, centre, radius, post in zones + holder_zones)
        zones += [("overhead_post", np.array([*post.xy, post.top_m]), post.radius_m, True)
                  for post in station.overhead_posts(np.linalg.inv(base)[:3, 3], ex.repo, ex.stack)]
        self.parts = station.station_world_parts(zones, base, table_z)
        self.parts += station.station_world_parts(holder_zones, base, holder_table_z)
        guard_station(ex, self.parts)   # the guard keeps every goal off the parts this dip checks its own against
        spec = config.tool_datasheet(ex.repo, resource["tool"]["id"], ex.arm)
        cap = cap_motion.read_cap(ex.repo, slot, base_from_rinse if on_holder else base_from_palette)
        reach = spec.raw.get("needle_reach_mm")
        stroke = spec.raw.get("stroke_mm")
        self.uptake_ul = 0.0 if on_holder else float((spec.raw.get("dip") or {}).get("uptake_ul", 0.0))
        self.dry = (hover := resource.get("pen_mode") == "hover") and not resource.get("dip_in_cap")   # a rehearsal's
        level = (_dry_level(loads.get(slot), slot, cap) if self.dry else _load(loads.get(slot), slot, resource["ink_id"]))
        self.level_m = level

        # When needle_reach_mm was optically measured on the fitted cartridge, derive tube clearance above the ink
        # directly from measured reach so the needles immerse a consistent 1.5 mm regardless of cartridge hang,
        # unless the resource explicitly overrode above_ink_m (e.g. a lab depth-in-cap sweep).
        dip_cfg = dict(resource["dip"])
        datasheet_above = (spec.raw.get("dip") or {}).get("above_ink_m")
        if (not on_holder and spec.raw.get("_measured_needle_reach_mm") is not None
                and dip_cfg.get("above_ink_m") == datasheet_above):
            derived = round(max(0.0, float(reach) / 1000.0 - 0.0015), 5)
            if derived != dip_cfg.get("above_ink_m"):
                ex.event(Event.KIND_PAGE, f"dip {slot}: above_ink_m overridden from datasheet "
                         f"{float(dip_cfg.get('above_ink_m') or 0.0) * 1000:.2f} mm to {derived * 1000:.2f} mm "
                         f"from measured needle_reach_mm={float(reach):.2f} mm", op_id)
            dip_cfg["above_ink_m"] = derived

        # the touches' heading only: there the tip's error across the tool's axis cancels, and at another it moves
        # the tool off the cap's axis by twice that error times the sine of half the turn (2026-10-08: the 3RL's tip
        # read ~10 mm off across its axis, ~8 mm off at a 45 deg turn against ~5 mm of a large cap's bore to spare)
        self._cap_tool = cap_motion.Tool.from_profile(spec.profile)
        self._dip_cfg = dip_cfg
        self._touch_rotation = touch.rotation
        self._on_holder = on_holder
        self.dip = cap_motion.Dip(cap, self._cap_tool, dip_cfg, level,
                                  touch.rotation, reach_m=None if reach is None else float(reach) / 1000.0)
        self.needle_reach_m = (self.dip.reach_m if self.dip.reach_m is not None
                               else (float(stroke) / 1000.0 if stroke is not None else 0.0))
        self.needles = Needles.from_tool(ex.kin, q, spec, self.needle_reach_m) if self.needle_reach_m else None
        self.rims = [(name, centre, radius) for name, centre, radius, _ in zones + holder_zones
                     if name in palette["slots"]]
        self.heading_deg = float(np.degrees(np.arctan2(touch.rotation[1][0], touch.rotation[0][0])))
        self.machine = not hover and self.dip.reach_m is not None and ex.machine is not None
        self.return_tcp, self.onward = return_tcp, onward and not self.dry   # a dry dip never left the hover's way
        self.from_cap = (return_tcp is not None) if from_cap is None else bool(from_cap)
        self.marker = {"run": ex.run_dir.name, "op": op_id, "slot": slot, "resource": resource}
        ex.event(Event.KIND_PAGE, f"dip {slot} at heading {self.heading_deg:+.0f} deg, the touch's: the ball "
                 f"{np.round((touch.ball - fix.ball) * 1000, 1).tolist()} mm "
                 f"from the overhead fix (touch {touch.run})" + (self._holder(fix) if on_holder else "")
                 + f"; the tool's end {self.dip.settings['above_ink_m'] * 1000:.1f} "
                 f"mm over the ink, {self.dip.slack_m * 1000:.2f} mm of the bore to spare, machine "
                 + (("on for the dwell" + (f" and a {self.dip.drain_s:g} s drain "
                                           f"{self.dip.settings['drain_above_rim_m'] * 1000:.1f} mm over the rim"
                                           if self.dip.drain_s else "")) if self.machine else "off (a dry dip: to the hover and back, not into the cap)"
                    if self.dry else "off (a rehearsal: into the cap)" if hover else "off (no needle reach recorded)"), op_id)

    @staticmethod
    def _holder(fix) -> str:
        """What the fix showed of the rinse holder, for the dip's event."""
        seen = fix.detail["rinse"]
        return f"; the holder's tag {seen['gap_mm']:.0f} mm from the palette's root and {seen['rise_mm']:+.1f} mm over it"

    # --- geometry --------------------------------------------------------------------------------
    def check(self, stage: str, rows) -> None:
        """The arm's bodies but its tool keep the station margin from every part; the tool clears every part but the
        active cap's solid proxy while it is over or in that cap (its bore is cap_motion.check_tick's)."""
        with self.guard._lock:
            gap = self.guard.scene.parts_clearance(self.ex.arm, rows, self.parts,
                                                   skip=("tool", "tattoo_needle"), max_step_rad=self.guard.step_rad)
            others = [part for part in self.parts if stage not in HOLLOW or part[0] != self.dip.cap.slot]
            tool = self.guard.scene.parts_clearance(self.ex.arm, rows, others, skip=(), max_step_rad=self.guard.step_rad)
        if gap.distance_m < PALETTE_BODY_MARGIN_M or tool.distance_m <= 0:
            refused = gap if gap.distance_m < PALETTE_BODY_MARGIN_M else tool
            raise RuntimeError(f"dip: {refused.body_a} cannot clear station part {refused.body_b}")
        self.check_rims(stage, rows)

    def check_rims(self, stage, rows):
        """Keep the needles above each rim post on departure. Leave the active bore open for axial withdrawal."""
        rims = [(name, centre, radius) for name, centre, radius in self.rims
                if name != self.dip.cap.slot or stage not in HOLLOW or stage == "cap_exit"]
        if self.needles is None or not rims or len(rows) == 0:
            return
        poses = np.array([self.ex.kin.fk(q) for q in rows])
        tip = poses[:, :3, 3]
        bottom = tip[:, 2] - self.needles.below(poses, [0., 0., 1.])
        # Project the extended group's axis. A disc around its midpoint encloses both ends and their radii.
        extension = (poses[:, :2, :3] @ self.needles.axis_tcp) * self.needles.reach_m
        xy = tip[:, :2] + extension / 2
        width = self.needles.radius_m + np.linalg.norm(extension, axis=1) / 2
        for name, centre, radius in rims:
            low = bottom <= centre[2]
            if low.any() and np.any(np.linalg.norm(xy[low] - centre[:2], axis=1) <= radius + width[low]):
                raise RuntimeError(f"dip {stage}: the needles have not cleared the rim of {name}")

    def rim_clearance(self, pose):
        # Preserve the axial reach floor even when tilt turns the needles away from the cap.
        return max(self.needle_reach_m, self.needles.below(pose, self.dip.cap.axis)) if self.needles else 0.0

    def plan(self, phase: str, q):
        args = {"q_seed": q, "kin": self.ex.kin, "motion": self.ex.motion, "check": self.check}
        clearance = getattr(self.ex.io, "clearance", None)
        if phase in ("approach", "return") and clearance is not None and self.dip.cap.slot == rinse.SLOT:
            # Choose rinse transit routes using the same knots and guard as dispatch.
            args["refusal"] = lambda traj: clearance(self.ex.arm, to_knots(traj, self.ex.knot_rate).q)
        if phase == "approach":
            try:
                traj = self._approach(args)
            except (RuntimeError, ValueError) as error:   # PlanError is a RuntimeError
                raise RuntimeError(f"the touch's heading {self.heading_deg:+.0f} deg does not reach cap "
                                   f"{self.dip.cap.slot} ({error}); a dip goes only at the heading the station was "
                                   "touched at: touch it at one that reaches the cap") from error
            if not self.from_cap and self.return_tcp is None:
                self.return_tcp = np.asarray(traj.info["return_tcp"])
            self.from_cap = False   # a dip withdrawn to the page and made again leaves from the page
            if "rinse_offset_m" in traj.info:
                self.ex.event(Event.KIND_PAGE, f"rinse entry {traj.info['rinse_offset_m'] * 1000:.1f} mm "
                              "toward the arm from the cup centre after the centred approach was refused", self.op_id)
            return traj
        if phase == "return":
            return cap_motion.plan_return(self.dip, return_tcp=self.return_tcp, station_top_m=self.station_top, **args)
        return cap_motion.plan_axial(self.dip, phase, **args)

    def _approach(self, args):
        """The approach from where the pen stands, else from over the page's centre: from a stroke's end at a corner
        of the silicone tile (-42 +59 mm) joint 3 met its guarded limit on the way to cap L1 (2026-10-25)."""
        page = dict(base_from_page=self.ex.used(), station_top_m=self.station_top, **args)
        try:
            return cap_motion.plan_approach(self.dip, **page)
        except (RuntimeError, ValueError) as error:
            if self.from_cap:
                raise   # a station-to-station trip must not detour over a page that may have moved
            self.ex.event(Event.KIND_PAGE, f"dip {self.dip.cap.slot} from where the pen stands: {error}; it goes from "
                          "over the page's centre", self.op_id)
            return cap_motion.plan_approach(self.dip, via_xy=(0.0, 0.0), **page)

    def at_end(self, phase: str, pose) -> None:
        """Where the measured tool must be when a phase's goal ends (the return's is ended's)."""
        height, off = self.dip.local(pose)
        if phase == "retract" and not height > self.dip.cap.rim_m + self.rim_clearance(pose):
            raise RuntimeError(f"{phase}: the measured tool and its needles have not cleared the cap rim")
        if phase in ("approach", "retract") and not (height >= self.dip.hover_height_m - cap_motion.HOVER_LAG_M
                                                    and off <= self.dip.slack_m):
            raise RuntimeError(f"{phase}: the tool's end ended {height * 1000:.1f} mm up, {off * 1000:.2f} mm off the "
                               "cap's axis, not at its hover")
        elif phase in ("descend", "dwell") and not (-cap_motion.OVERSHOOT_M <= height - self.dip.dwell_height_m
                                                    <= cap_motion.DWELL_HIGH_M):
            raise RuntimeError(f"{phase}: the tool's end is {(height - self.dip.dwell_height_m) * 1000:+.2f} mm from "
                               "its dwell height")
        elif phase == "drain" and (abs(height - self.dip.drain_height_m) > cap_motion.DWELL_HIGH_M
                                   or off > self.dip.slack_m):
            raise RuntimeError(f"drain: the tool's end ended {(height - self.dip.drain_height_m) * 1000:+.2f} mm from "
                               f"its drain height, {off * 1000:.2f} mm off the cap's axis")

    def ended(self, phase: str) -> tuple[str, str] | None:
        """(status, text) for a goal that ended ok off its place, else None: a return judged at the page standoff
        (cap_motion.return_miss) once the arm settles there, its stop from ~118 mm/s ringing ~0.5 s, so the first
        reading within the limits passes, else the last of RETURN_SETTLE_S (missed); another phase by at_end (off)."""
        if phase != "return":
            try:
                self.at_end(phase, self.ex.kin.fk(self.ex.io.measured()))
            except (RuntimeError, ValueError) as exc:
                return "off", str(exc)
            return None
        until = self.ex.clock.now() + cap_motion.RETURN_SETTLE_S
        while (miss := cap_motion.return_miss(self.ex.kin.fk(self.ex.io.measured()), self.return_tcp)) is not None \
                and self.ex.clock.now() < until:
            self.ex.clock.sleep(0.05)
        return None if miss is None else ("missed", miss)

    # --- motion ----------------------------------------------------------------------------------
    def phase_power(self, phase: str) -> str | None:
        """Set power for this phase. Return a safety stop to the dip's interruption handler."""
        if phase in RUNNING and self.machine:
            status, text = self.ex.machine_start(self.op_id, self.index, self.ledger, again=True, land=False)
            if status == "land":
                self.withdraw()
                self.ex.land()
            return text if status == "latched" else None
        block = machine.blocked(self.ex.io)
        if block is None:
            self.ex.require_off("a dip")
        else:
            self.ex.machine_off()
        return block

    def send(self, traj, tick, stop):
        """Recheck after planning. A LAND being carried out must allow its withdrawal goals to run."""
        block = machine.blocked(self.ex.io)
        if block is not None:
            return "latched", 0, block
        if stop():
            return "cancelled", 0, "stop requested"
        return self.ex.io.execute(traj, on_tick=tick, should_stop=stop)

    def phase(self, phase: str, *, stopping=None) -> tuple[str, str]:
        """One phase's goal, checked at each execution poll. Returns (status, text): ok | latched | cancelled | failed (a
        tick's fault) | off (it ended off its place, at_end) | missed (a return off the page standoff, settled)."""
        if (text := self.phase_power(phase)) is not None:
            self.ledger.append("dip_phase", self.ex.arm, op=self.op_id, index=self.index, phase=phase, status="latched",
                               text=text, slot=self.dip.cap.slot, q=self.ex.io.measured().tolist())
            return "latched", text
        try:
            traj = self.ex.knots(self.plan(phase, self.ex.io.measured()))
        except BaseException as error:   # nothing moved; the arm holds where the last phase left it
            if phase in RUNNING and self.machine:
                self.ex.machine_off()
            if isinstance(error, (RuntimeError, ValueError)):
                self.ledger.append("dip_phase", self.ex.arm, op=self.op_id, index=self.index, phase=phase,
                                   status="unplanned", text=str(error), slot=self.dip.cap.slot,
                                   q=self.ex.io.measured().tolist())
                raise RuntimeError(f"dip {phase}: {error}") from error
            raise
        if phase == "descend":   # marked once it is planned: an unplanned descent left the tool at the hover (2026-10-24)
            mark_in_cap(self.ex.arm, {**self.marker, "return_tcp": self.return_tcp.tolist()}, self.state_dir)
        stages = list(traj.info.get("stages_s", {}).items())
        fault = []

        def tick(i: int) -> None:
            if fault:
                return
            stage = next((name for name, end in stages if traj.t[i] <= end), stages[-1][0] if stages else phase)
            q = self.ex.io.measured()
            try:
                self.check(stage, [q])
                cap_motion.check_tick(self.dip, stage, self.ex.kin.fk(q), self.station_top)
            except (RuntimeError, ValueError) as exc:
                fault.append(str(exc))   # stop the goal; never raise out of the controller's callback

        self.ex.feedback(op_id=self.op_id, index=self.index, phase=int(traj.phase[0]))
        stop = stopping or self.ex.stopping
        try:
            status, _, text = self.send(traj, tick, lambda: stop() or bool(fault))
        except BaseException:
            self.ex.machine_off()
            raise
        status, text = self.outcome(phase, status, text, fault)
        q = self.ex.io.measured()
        self.ledger.append("dip_phase", self.ex.arm, op=self.op_id, index=self.index, phase=phase, status=status,
                           text=text, slot=self.dip.cap.slot, q=q.tolist())
        return status, text

    def outcome(self, phase: str, status: str, text: str, fault: list) -> tuple[str, str]:
        """An executed goal's (status, text): a tick's fault first, else where it ended (ended). The machine stops
        here, but for a dwell that ended well and has a drain to run into."""
        if fault:
            status, text = "failed", fault[0]
        elif status == "ok":
            status, text = self.ended(phase) or (status, text)
        if phase in RUNNING and not (phase == "dwell" and self.dip.drain_s and status == "ok"):
            self.ex.machine_off()
        return status, text

    def run(self) -> bool:
        for again in (False, True):
            phase, status, text = self.cycle()
            if status == "ok":
                self.took()
                return True
            if status != "off" or again:
                return self.interrupted(phase, status, text)
            # ended off its place, no tick's fault nor a latch: out and in again once, no key (2026-10-20)
            self.ex.event(Event.KIND_ERROR, f"dip {phase}: {text}: withdrawn to dip again", self.op_id)
            self.withdraw()
        return False

    # The level was declared once and never moved: a 7RL took a medium cap's ink down dip by dip until its dips,
    # still aimed at the declared level, held over the ink and came up nearly dry (owner, 2026-11-21).
    def took(self) -> None:
        """After a dip that ran its machine in the ink: the cap's declared level lowered by the cartridge's uptake
        over the bore's area, down to the lowest level this cartridge can dip at (lower, its needles would reach the
        cap's floor), where it says the cap wants filling. Only the owner's declarations (station_inputs: the ROS
        owner's palette_load.yaml): a simulator's dips read their caps from its own station (ex.station_reader), and
        lowering the checkout's file under them wrote it full of undeclared caps and moved every scenario's digest."""
        if not self.machine or not self.uptake_ul or not self.declared:
            return
        import ink_spec

        slot, least = self.dip.cap.slot, self.dip.least_level_m
        level = max(least, self.level_m - self.uptake_ul * 1e-9 / (np.pi * self.dip.cap.bore_radius_m ** 2))
        load = ink_spec.load_palette_load(self.ex.repo)
        load[slot] = dataclasses.replace(load[slot], level_lower_bound_m=round(level, 6))
        ink_spec.write_palette_load(load, self.ex.repo)
        self.ex.event(Event.KIND_DIP, f"{slot} took {self.uptake_ul:g} ul: its ink now stands {level * 1000:.2f} mm "
                      "over the cap's floor" + (f", the lowest {self.resource['tool']['id']} dips at: fill the cap"
                                                if level <= least else ""), self.op_id)

    def cycle(self) -> tuple[str, str, str]:
        """Run the dip phases and return the last phase, its status and detail. An onward dip ends at retract."""
        for phase in ("approach",) if self.dry else self.phases():
            status, text = self.phase(phase)
            if phase == "retract" and status == "ok":
                clear_in_cap(self.ex.arm, self.state_dir)
            if status != "ok":
                return phase, status, text
            if phase in ("approach", "descend"):
                self.look("hover" if phase == "approach" else "dwell")
        if self.onward:
            return "retract", "ok", ""   # at the cap's hover, out of it: the next dip leaves from here
        return ("return", *self.back())

    def phases(self) -> tuple[str, ...]:
        """A dip into the cap: the drain between the dwell and the retract when the resource's dip has one."""
        return ("approach", "descend", "dwell", *(("drain",) if self.dip.drain_s else ()), "retract")

    def back(self, *, stopping=None) -> tuple[str, str]:
        """The return to the page standoff; one that ended off it once the arm settled is planned again from where the
        arm stands, once, and still off the dip goes on from there: dwelt and out of the cap, the next stroke plans
        from the measured joints and comes to its own standoff first. Two misses read before the arm settled (1.09
        and 1.66 mm) ended a tattoo with the arm holding (2026-10-20).

        A sheet the overhead read move while the arm was at the palette (ArmExecutor.moved_off_work) is not gone back
        to: the standoff stood over where it lay. The tool stays clear over the cap, and the next stroke's own check
        (refresh_page) sets the page up afresh from there (owner, 2026-11-19: no pose from before a move). In the
        simulator a mount moved during a rinse brought the tool back to its old standoff, 15.8 mm from the moved
        skin, before that check stopped it."""
        moved = self.ex.moved_off_work()
        if moved:
            self.ex.event(Event.KIND_PAGE, f"dip: {moved} while the arm was at the palette: it stays clear over "
                          f"{self.dip.cap.slot}, not back to the page standoff from before the move", self.op_id)
            return "ok", moved
        for again in (False, True):
            status, text = self.phase("return", stopping=stopping)
            if status != "missed":
                return status, text
            self.ex.event(Event.KIND_ERROR, f"dip return: {text}: " + (
                "it goes on from where it is" if again else "planned again from where the arm stands"), self.op_id)
        return "ok", text

    def _grab_look(self, where: str, count: int):
        """Capture (color_bgr, pooled_depth_raw_or_None, meta_or_None, q) from the open tracker camera or wrist frames."""
        from tatbot_session import gauge

        q = self.ex.io.measured()
        tracker = getattr(self.ex, "tracker", None)
        if tracker is not None and getattr(tracker, "cam", None) is not None:
            colors, _ = tracker.cam.grab_both(count, fresh=True)
            raw = getattr(tracker.cam, "raw_depth", None) or []
            depth = None if not raw else (raw[0] if len(raw) == 1 else gauge.pool(raw))
            return colors[-1], depth, getattr(tracker.cam, "depth_metadata", None), q
        shots = self.ex._wrist_frames(f"{self.op_id}-{where}", q, count)
        if shots is None:
            return None
        colors, depths, meta = shots[0], shots[1], shots[2]
        depth = None if not depths else (depths[0] if len(depths) == 1 else gauge.pool(depths))
        return colors[-1], depth, meta, q

    def _measure_meniscus(self, depth, meta: dict, shape, q: np.ndarray) -> None:
        """At the cap hover, read the liquid meniscus height from wrist depth and update self.dip when valid."""
        from tatbot_session import curved as surface
        from tatbot_session import inspect as ins

        slot = self.dip.cap.slot
        declared_mm = self.level_m * 1000.0
        base_from_camera = self.ex.kin.frame(q, ins.camera_frame(self.ex.arm))
        tcp = self.ex.kin.fk(q)
        tracker = getattr(self.ex, "tracker", None)
        cal = getattr(tracker, "cal", None) or getattr(getattr(self.ex, "sensing", None), "cal", None) or {}
        tip_cam = cal.get("tip_cam_m")
        turn = surface.load_turn(self.ex.arm)
        level_m, info = measure_meniscus(depth, meta, shape, self.dip.cap, base_from_camera,
                                         tcp=tcp, tip_cam=tip_cam, turn=turn)
        if level_m is None:
            self.ex.event(Event.KIND_PAGE, f"dip {slot} meniscus: unread ({info['why']}); "
                          f"using declared {declared_mm:.2f} mm", self.op_id)
            return
        if level_m < self.dip.least_level_m:
            self.ex.event(Event.KIND_PAGE, f"dip {slot} meniscus: measured {level_m * 1000:.2f} mm < min "
                          f"{self.dip.least_level_m * 1000:.2f} mm ({info['points']} pts, mad {info['mad_m'] * 1000:.2f} mm); "
                          f"keeping declared {declared_mm:.2f} mm", self.op_id)
            return
        try:
            new_dip = cap_motion.Dip(self.dip.cap, self._cap_tool, self._dip_cfg, level_m,
                                     self._touch_rotation, reach_m=self.dip.reach_m)
        except (RuntimeError, ValueError) as exc:
            self.ex.event(Event.KIND_PAGE, f"dip {slot} meniscus: measured {level_m * 1000:.2f} mm rejected ({exc}); "
                          f"keeping declared {declared_mm:.2f} mm", self.op_id)
            return
        if not self.dry:
            self.dip = new_dip
            self.level_m = level_m
        suffix = " [dry]" if self.dry else f"; dwell now {(new_dip.dwell_height_m - new_dip.cap.inner_floor_m) * 1000:.2f} mm over floor"
        self.ex.event(Event.KIND_DIP, f"dip {slot} meniscus: measured {level_m * 1000:.2f} mm "
                      f"(declared {declared_mm:.2f} mm, {info['points']} pts, mad {info['mad_m'] * 1000:.2f} mm){suffix}",
                      self.op_id)

    def look(self, where: str) -> None:
        """A wrist D405 frame after approach or descent, saved as station/<op>-<where>.png: the
        cap's opening and the nozzle in one view, the evidence of where the dip went. At hover over an ink cap,
        also measures the liquid meniscus height from pooled depth to refine the dwell depth."""
        import cv2

        out = self.ex.run_dir / "station"
        count = 3 if where == "hover" and not self._on_holder else 1
        try:
            grabbed = self._grab_look(where, count)
            if grabbed is None:
                return
            frame, depth, meta, q = grabbed
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / f"{self.op_id}-{where}.png"), frame)
            if where == "hover" and not self._on_holder and depth is not None and meta is not None:
                self._measure_meniscus(depth, meta, frame.shape, q)
        except Exception as error:   # evidence only
            self.ex.event(Event.KIND_ERROR, f"dip {where}: no wrist frame ({error})", self.op_id)

    def interrupted(self, phase: str, status: str, text: str) -> bool:
        self.ex.event(Event.KIND_ERROR, f"dip {phase}: {status}: {text}", self.op_id)
        if status == "cancelled" and self.ex.cancelled():
            raise Cancelled()   # the arm holds; its next draw checks the in-cap marker
        decision = self.ex.wait_decision("latched", self.op_id, self.index, self.ledger)
        # The first page-to-cap approach records its return target when planned, before sending a goal.
        # A chained dip already has that target and still needs the way back from the previous cap.
        if phase != "approach" or self.return_tcp is not None:
            self.withdraw()
        if decision == rules.LAND:
            self.ex.land()
        return False

    def withdraw(self) -> None:
        """After an interrupted phase: out along the cap's axis when the tool may be in the cap, then the return,
        which rises at the measured attitude first when the tool is not over the cap."""
        self.ex.require_off("cap withdrawal")
        if self.ex.cancelled():
            raise Cancelled()
        if self.ex.io.flag("controller_error"):
            raise RuntimeError("cap withdrawal: the controller reports an error; it holds where it is")
        if self.ex.io.latched:
            ok, text = self.ex.io.unlatch()
            if not ok:
                raise RuntimeError(f"cap withdrawal needs the arm unlatched: {text}; it holds where it is")
        self.exit_cap()
        status, text = self.back(stopping=self.ex.cancelled)
        if self.ex.cancelled():
            raise Cancelled()
        if status != "ok":
            raise RuntimeError(f"return from the palette: {status}: {text}; the arm holds")
        if self.ex.land_requested:   # a LAND received before or during the withdrawal
            self.ex.land()

    def exit_cap(self) -> None:
        """Recover to a verified hover before releasing the marker or returning across the palette."""
        pose = self.ex.kin.fk(self.ex.io.measured())
        height, off = self.dip.local(pose)
        below_rim = off < self.dip.cap.bore_radius_m and not height > self.dip.cap.rim_m + self.rim_clearance(pose)
        if self.dip.in_cap(pose) or below_rim:
            status, text = self.phase("retract", stopping=self.ex.cancelled)
            if self.ex.cancelled():
                raise Cancelled()
            if status != "ok":
                raise RuntimeError(f"cap withdrawal: {status}: {text}; the tool may still be in "
                                   f"{self.dip.cap.slot}, and the arm holds")
            clear_in_cap(self.ex.arm, self.state_dir)
        elif in_cap(self.ex.arm, self.state_dir) is not None:
            # The descent was marked but never left the hover, or a stopped retract already reached it.
            self.at_end("retract", pose)
            clear_in_cap(self.ex.arm, self.state_dir)

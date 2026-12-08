"""One arm's executor: page setup and touches, the stroke loop, tool changes and palette dips, pauses, latches
and decisions, landing.

From the requested start, the executor skips ops whose last progress row is done or skipped. tatbot_motion plans
each stroke from measured joints or pre-plans it during the previous stroke and checks for drift at dispatch.
The executor sends the stroke as a FollowJointTrajectory goal and starts the machine before sending a riding stroke.
A powered dip runs it during dwell and any drain. A decision wait, the end of the loop or a latch turns it off.
A tool change that needs a different cartridge lands the arm for the operator; resuming the run is the
acknowledgement. The operator's pen trim (the numpad) is added to every stroke goal as it is sent, and replaces the
running one ahead of now when it changes; a needle cartridge's goes no deeper than the skin read along the stroke
lets it (_cap_for). A dipping cartridge's charge (charge.py) adds, moves or skips dips around the program's, and the
numpad's + dips at once. ros/README.md 4.3, 4.4, 6, 8.
"""
from __future__ import annotations

import copy
import dataclasses
import functools
import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, wait

import numpy as np
from tatbot_contracts.dip import rinse_drain
from tatbot_contracts.ros_program import cartridge
from tatbot_description import names

from tatbot_session import (
    charge,
    config,
    curved,  # noqa: F401
    gauge,
    geometry,
    hold_record,  # noqa: F401
    machine,
    ready,
    rules,
    timing,
    track,
    transit,
)
from tatbot_session import ledger as ledger_mod
from tatbot_session.executor_common import (
    PROBE_QUIET_S,
    PROBE_SETTLE_S,
    PROBE_SETTLE_TRIES,
    Ask,
    Cancelled,
    Landed,
    P,
    PlanSlowdowns,
    SheetMoved,  # noqa: F401
    _FlyingStroke,  # noqa: F401
    _HoldPlacement,  # noqa: F401
    _median_move,  # noqa: F401
    _past,
    _placed_page,
    _print_from_page,
    _rinses,
    _tracked_path,
    motion_result,
)
from tatbot_session.executor_ops import _OpsMixin
from tatbot_session.executor_page import _PageMixin
from tatbot_session.executor_track import _TrackMixin
from tatbot_session.lease import in_cap, in_cap_refusal
from tatbot_session.ports import WALL, Event, SurfaceSource


def _elevated_rest_try(ex, rest: np.ndarray, rest_pose: np.ndarray, base_z: float, q_seed: np.ndarray,
                       clearance, *, five_dof: bool):
    """Try CLEAR_REST_LIFT_M elevations with 6-DOF or 5-DOF free-yaw IK, rejecting far-branch sweeps, dips, or
    collision-guard refusals."""
    rest_z = float(rest_pose[2, 3])
    for lift_m in ex.CLEAR_REST_LIFT_M:
        target = np.array(rest_pose, float)
        target[2, 3] = base_z + lift_m
        try:
            q_hi = (ready.solve_ik_5dof_seeded(ex.kin, target, rest, posture_target=ready.default_seed(ex.kin))
                    if five_dof else ready.solve_ik_seeded(ex.kin, target, rest))
        except (ValueError, AttributeError):
            continue
        if transit.needs_tuck(ex.kin, q_seed, q_hi) is not None:
            # from another IK branch the straight sweep crosses the station (the D405 52 mm into the overhead
            # light from a raised far-branch hold) and the tuck dips: the base swing holds the height instead
            continue
        traj = ready.pen_up_joint_move(ex.kin, ex.motion, q_seed, q_hi, ex.knot_rate, P.PHASE_TRAVEL)
        if np.min(traj.tip[:, 2] - traj.tip[0, 2]) < -1e-6:
            continue
        if clearance is not None and clearance(ex.arm, traj.q) is not None:
            continue
        return traj, float(target[2, 3]) - rest_z
    return None, 0.0


class ArmExecutor(_PageMixin, _TrackMixin, _OpsMixin):
    def __init__(self, node, io, kin, motion: dict, stack: dict, repo, *, clock=None, sensing=None, planner=None,
                 surface_source: SurfaceSource | None = None, wrist=None):
        """node, io: ports.NodePort and ArmPort; clock: ports.Clock (the wall clock by default); sensing: ports.Sensing
        (by default stack.yaml sensing.wrist's at each use, gauge.sensing); surface_source: optional observation-only
        immutable surface snapshots for planning; planner: where the next stroke is pre-planned (an
        executor with submit(), one worker thread by default); wrist: ports.WristPort, a wrist camera for stencil
        tracking that is not the rig's (None: the rig's, with sensing.wrist real)."""
        self.station_reader, self.cap_state_dir = None, None
        self.surface_source, self.wrist_port = surface_source, wrist
        self.node, self.io, self.kin, self.motion, self.stack, self.repo = node, io, kin, motion, stack, repo
        gauge.wrist(stack)   # a sensing.wrist this hardware cannot take refuses here, as the node starts, not mid-draw
        curved.config(stack)   # refuse unsupported page.surface.mode at startup, not mid-draw
        self.clock = clock or WALL
        self.ride_base = float(motion["pen"]["ride"]["fraction"])   # motion.yaml's, which draw() reloads
        self.arm = io.arm
        self.busy = threading.Lock()
        self._lock = threading.Lock()  # guards waiting/_wait_id/goal_active/land_requested and every Ask hand-off
        self.decisions: queue.Queue = queue.Queue()
        self.waiting: str | None = None
        self._wait_id = 0
        self.goal_active = False
        self.land_requested = False
        self.cancelled = lambda: False
        self.feedback = lambda **_: None
        self.run_dir = None   # set by the node per goal: where locate views are saved
        self.tracker = None   # stencil tracking (track.py) while a draw's ops run
        self._chain_snap = None   # the print correction a pen-down chain is planned with (track.Tracker.snapshot)
        self._stop_why = None   # why the stroke drawing now stops: the sheet moved under it (_moved_under)
        self._repeats: dict[str, int] = {}   # op id -> its stops in a row that drew nothing on (_stuck)
        self._jump_seen = -np.inf   # when (self.clock) a held reading last stopped a stroke: an older one stops none
        # when (self.clock) the page last followed the wrist's readings ahead of the overhead's (_follow_filter): the
        # overhead's watch and its follow judge the readings since. The older ones read the sheet where it lay before,
        # which is now a stroke's stop off the page: on the rig (2026-11-12) a 19 mm push the wrist had followed to
        # 0.5 mm was "held 122 s" by them, and the page was re-tracked for 26 s more.
        self._wrist_led = -np.inf
        self._stood = []        # the last hovers' filter sheets standing past page.track.fold_m off the page (_standing)
        self._retracked = None  # a resume's carried page until a hover confirms it (_carry_retained, _retrack_unread)
        self._away_s = None     # how long the sheet was out of the cameras' view before the last settled wait
        self._correction = None   # (mean, largest, print_from_page) correction of the op last dispatched, m
        self._goal_touch = False   # the draw goal's touch flag, for a page set up again mid-draw
        self._again = False   # the next setup_page sets the page up again mid-draw (_reacquire): _kept_page
        self._placing = {}   # the set-up's page and sources the holds place the page on (_place_by_holds)
        self._afresh = False   # a set-up stopped by a move starts again with no page kept (_set_up)
        self._approach_high = False   # the first hold on a page set up afresh goes up and over to it (_hold_travel)
        self._watching, self._watched, self._watch_pts = False, False, None   # the set-up's move watch (_setup_watch)
        self._wrist_read, self._wrist_role = None, None   # the newest wrist read (_wrist_sheet), for wait.jsonl
        self._still_from = -np.inf   # the first of the readings a move's wait read the sheet still on (_wait_still)
        self.tool_id = ""
        self.machine = None   # the tattoo machine's switch (tatbot_session.machine), set by the node; None: none
        self._machine_lock = threading.Lock()
        self._machine_on_event = None   # first on request and op, until its confirmation has been recorded
        self.pen = None       # the draw's tatbot_motion.PenDown; None: motion.yaml's press
        self._snag = None     # the snag guard level this executor last wrote (snag_guard); None: not yet written
        self.camera: np.ndarray | None = None
        self.overhead: np.ndarray | None = None   # the overhead's own pose of the page at setup, before any locate
        self.overhead_at = 0.0                    # when (self.clock) setup took it
        self.marks = None     # where the overhead read the print's markers at setup (_mark_reference); None: its pose
        self.marked_at = 0.0  # when (self.clock) it read them so: the sheet watch's start (_sheet_watch)
        self._moved = (None, None, {})   # _timed_moves' cache: its reference, the page's normal, reading id -> move
        self._printed = None  # the print's markers' printed corners, id -> (4, 2) page metres (_layout)
        self.inked_at = 0.0                       # when (self.clock) the last stroke's goal ended
        self.placed = None   # {"page", "marks"}: the last page the gauge holds placed, and its markers then (_place)
        self._resumed = None  # the goal's retained page row (_retained_page): a blind resume starts there (_last_page)
        self.slid = np.eye(4)   # the sheet's slide the page has followed since setup, in the arm base (_follow_sheet)
        self._setup_slid = np.eye(4)   # slid at the start of the active page/tracker setup (_followed origin)
        self.surface_field = None   # a curved page's height field over the page in use (page.surface.mode fitted)
        self._surface_chart = None  # its chart, unfolded once per field
        self._patches: dict[int, np.ndarray] = {}   # each gauge hold's surface points in the base (curved.hold_patch)
        self._hold_low = 0.0      # how far under touch.start_above_m over that page a curved page's holds stand
        self._tuck_said = None    # the last transit by the tuck, or untucked, the console was told of (_transit)
        self._provisional = None  # a curved page's skin from its first hold: the others stand along its normals
        self._start = None        # (that skin, its patch's hull over the page) when firm: the others start over it
        self._hop_from = None     # (touch, the commanded tip in the base) of the gauge hold the pen was last held at
        self._retract_cleared_q: np.ndarray | None = None   # last altitude-preserving cleared pose (_clear_retracted_view)
        self._marks_seen: list = []   # the overhead's marker readings as a first setup began (_marks_over)
        self._over_skin: list = []    # the setup's over-centre locate views' depth, tip and tcp (_skin_seen, _skin_over)
        self._heading_deg = None  # optional axial TCP heading in this program's page
        self._located_heading = None  # the heading those views went at, searched for the ready move (_ready_for)
        self.anchor_offset = None     # the skin under the last setup's first curved hold less those markers' height
        self._skins: list = []      # the page in use's curved hover readings: (clock, page xy, skin over the field, op)
        self._ride = ("", 0.0)      # (op id, m): how much higher than its plan that stroke rides (_ride_over)
        self._ridden = None         # (chain op ids, print points, m over the ride): its skin's profile along it
        self._preplan_ridden = None  # the profile the pre-plan was planned on
        self._set_up_for = ""       # the stroke whose skin along its path set the page up again (_skin_watch)
        self._held_for = ""         # the stroke whose own hold just stood over its start: its hover reads there
        self._skin_level = (-np.inf, 0.0)   # the wrist's newest reading of the skin's tilt off the field: (clock, rad)
        self._lone_holds: set = set()       # holds whose print reading stood alone (_read_moved): no vote, no seed
        self._unread_said = ""              # the stroke whose unread frames were said to draw on (_unread_in_place)
        self._gauge_why = ""                # what the last unread hold's frames showed (gauge.WristGauge.why)
        self._body_said = -np.inf           # when (self.clock) a wait last said what the body observer sees (_note_body)
        self._body_since: float | None = None   # when (self.clock) it first said the arm still and back in this wait
        self._fresh = False         # the page was set up and its first hover has not read the skin yet (its path's
                                    # profile is not judged there: _skin_watch)
        self._skin_only = False     # hover stops read the skin alone: the wrist reads the print nowhere (_hover_stop)
        self._unread = 0            # hovers in a row that read no print (_unread_hover)
        self._skin_since = -np.inf   # oldest overhead evidence eligible after a page change or unread hover
        self._hover_at = 0.0        # when (self.clock) the newest hover stop began to measure (_unseen_since)
        self._carry_unread = False  # a hovering pen's page was re-tracked and no hover has read its skin since
        self._carry_located = False  # the re-tracked page was located again by the wrist's views (_locate_carried)
        self._track_since = 0.0     # the clock utc the tracker took its gauge holds from (_track_lift starts it again)
        self.correction = np.eye(4)
        self._carried_yaw = None    # the heading (turn in its page) of the last page whose holds' offset is carried
        # The last touched correction, carried into the next setup as its starting page so
        # subsequent touch legs do not spend time descending across a systematic fixed-camera offset.
        self.prior_correction = np.eye(4)
        self.carried: dict | None = None   # where the last accepted page touches found the paper (_carry_paper)
        self._stopped_page = None
        self._aborted_pages = []
        self._setup_index = -1
        self._hold_overhead = None   # most recent offset already measured by this hold's overhead watch
        self._hold_fit = None   # original page basis and holds for offline overlap replay
        self.page_record: dict = {}
        self.resource: dict | None = None   # the program resource installed now (tool, ink, supply)
        self.charged: set[str] = set()      # dipping resources dipped during this goal; a resume dips again
        self.rinsed: str | None = None      # the resource a rinse just took the cartridge to, until its first dip
        self.cup_return = None              # the page standoff a rinse left, while the arm waits over the cup for that dip
        self.rinse_keepout = None           # base-frame posts and table height from an onward rinse over the cup
        self._station_fix = None            # run-scoped overhead palette fix, reused only when the arm hides the tag
        self.drawn: dict[str, list[list]] = {}     # op id -> each goal's measured pen-down samples (page m)
        self.drawn_t: dict[str, list[list]] = {}   # op id -> when each of those was taken (s from the goal's first)
        self.drawn_arc: dict[str, list[list]] = {}  # op id -> the arc the goal commanded then (m along the stroke)
        self.trims: dict[str, float] = {}   # cartridge (tool id) -> the operator's pen trim (m), in the run's ledger
        self.trim_end = 0.0                 # the trim the last stroke goal left the arm at
        self._trim_cap = None               # the deepest trim the stroke in hand takes (_cap_for); None: any
        self._fold = 0.0                    # the ride the stroke goal's pre-plan was sent by (_ride_fold)
        self._rise = 0.0                    # how far its surface source's skin rose from its plan's (_risen)
        self._planned_on: dict = {}         # op id -> the surface source's surface its plan was made on
        self.ledger = None                  # the running draw's, where trims are written
        self.depth_held: set[str] = set()   # the cartridges whose depth the operator took at a depth hold, in the ledger
        self.depth_holding = False          # a depth hold waits for the keys (depth_hold): + takes the depth
        self._depth_taken = False           # ...and + was pressed
        self._depth_trips: dict[int, int] = {}   # sample number -> consecutive snag-guard trips in the current depth hold
        self._hold_from = 0.0               # ...from this trim, where Fn+X puts it back (on_key)
        self.depth_layers: dict[str, tuple] = {}   # cartridge -> its depth samples' (print xy (K, 2), lift (K,)) the
        #                                            strokes ride over its trim (depth_hold, curved.Sampled), in the ledger
        self.dip_scales: dict[str, float] = {}   # resource id -> the operator's dip scale (charge.py), in the ledger
        self.inked_m = 0.0                  # the line drawn since the last dip in this goal
        self.dip_asked = False              # the numpad's + asked for a dip that has not begun
        self.dipping = False                # a dip runs (dip)
        self.op_now = ""                    # the op the draw's loop runs
        self._arc_now = 0.0                 # the planned arc the running stroke goal has reached
        self._planner = planner or ThreadPoolExecutor(max_workers=1)
        self._preplan = None
        self._land_hold = None   # (joints, snag, told a person) of a landing refused: no lift off the skin (_lift_clear)
        self._cam = None      # the wrist D405 a goal's setup reads by (setup_camera)
        self._writes, self._later = ThreadPoolExecutor(max_workers=1), []   # a setup's frames written, prints read
        self._reads = ThreadPoolExecutor(max_workers=self.READ_WORKERS)     # (_settle), each camera's print apart
        self.knot_rate = float(stack["session"]["knot_rate_hz"])
        self.plan_slowdowns = PlanSlowdowns()   # what the planner's slow-downs did to the plans knotted here
        self.ready_postures: list[str] = []     # go_ready joint-branch summaries for this goal's console tail
        self._sensing, self._stack_sensing = sensing, None
        self._constellation_ref = None
        self._constellation_head_ref = None
        self._constellation_profile = None
        self._constellation_overhead_bias = None
        self._constellation_tracker = None
        self._constellation_warp = None
        self._preplan_warp = None
        self._peel_reacquire_why = ""

    # --- plumbing ------------------------------------------------------------------------------
    def event(self, kind: str, text: str = "", op_id: str = "") -> None:
        if kind == Event.KIND_OP_SENT:
            self.io.op_id = op_id   # tags the goals it sends on /tatbot/goals, for the bag
        elif kind in (Event.KIND_OP_DONE, Event.KIND_OP_ABORTED):
            self.io.op_id = ""
        self.node.event(kind, arm=self.arm, op_id=op_id, text=text)

    @property
    def sensing(self):
        """The wrist's sensing of the page (ports.Sensing): the one given, else the stack's as it reads now."""
        if self._sensing is not None:
            return self._sensing
        if self._stack_sensing is None or self._stack_sensing.wrist != gauge.wrist(self.stack, self.arm):
            self._stack_sensing = gauge.sensing(self.stack, self)
        return self._stack_sensing

    def stopping(self) -> bool:
        return self.land_requested or self.cancelled()

    def used(self, correction=None) -> np.ndarray:
        if self.camera is None:
            raise RuntimeError("no page pose known")
        trim = self.stack["page"].get("trim", {}).get(self.arm, [0.0, 0.0])
        return geometry.page_used(self.camera, self.correction if correction is None else correction, trim)

    def tcp(self, q=None) -> np.ndarray:
        return self.kin.fk(self.io.measured() if q is None else q)

    def _curved(self) -> bool:
        """Any wrist-sensed page is fitted as a surface from the gauge holds (curved.py); only sensing.wrist none
        (mock/fake/no-wrist) skips wrist gauge surface fitting."""
        curved.config(self.stack)
        return self.sensing.wrist != "none"

    def _set_constellation_warp(self, warp) -> None:
        self._constellation_warp = warp

    def _constellation_oop_frame(self, warp, used: np.ndarray) -> np.ndarray:
        """Out-of-plane rigid SE(3) frame (Z, pitch, roll) from `warp.se3` with in-plane SE(2) owned by PageFilter."""
        if warp is None or not warp.locked:
            return used
        slid = np.asarray(getattr(self, "slid", np.eye(4, dtype=float)), float)
        t_ref_page = np.linalg.inv(slid) @ used
        t_print_base = warp.se3 @ t_ref_page
        delta = np.linalg.inv(used) @ t_print_base
        yaw = float(np.arctan2(delta[1, 0], delta[0, 0]))
        c, s = np.cos(yaw), np.sin(yaw)
        m_xy = np.eye(4, dtype=float)
        m_xy[0, 0], m_xy[0, 1], m_xy[1, 0], m_xy[1, 1] = c, -s, s, c
        m_xy[:2, 3] = delta[:2, 3]
        base_oop = t_print_base @ np.linalg.inv(m_xy)
        return used if np.allclose(base_oop, used, atol=1e-5) else base_oop

    def setup_surface(self):
        """The setup-time curved page surface over used(), without live constellation warp absorption."""
        from tatbot_motion.surface import PageSurface, unfold

        if getattr(self, "surface_source", None) is not None:
            return self.surface_source.snapshot()
        if self.camera is None or self.surface_field is None:
            return None
        if self._surface_chart is None:
            self._surface_chart = unfold(self.surface_field)
        return PageSurface(self.used(), self.surface_field, self._surface_chart)

    def surface(self):
        """The curved page in use (PageSurface or WarpedSurface over used()), or None: the flat page."""
        from tatbot_motion.surface import PageSurface, unfold

        if getattr(self, "surface_source", None) is not None:
            return self.surface_source.snapshot()
        if self.camera is None:
            return None
        used = self.used()
        warp = getattr(self, "_constellation_warp", None)
        has_warp = warp is not None and warp.locked
        base_oop = self._constellation_oop_frame(warp, used) if has_warp else used
        has_oop = has_warp and not np.allclose(base_oop, used, atol=1e-5)
        if self.surface_field is None and not (has_warp and (warp._alpha is not None or has_oop)):
            return None
        if self.surface_field is not None and self._surface_chart is None:
            self._surface_chart = unfold(self.surface_field)
        base_surface = PageSurface(base_oop, self.surface_field, self._surface_chart)
        return curved.WarpedSurface(base_surface, warp, page_base=used) if has_warp else base_surface

    def _on_surface(self, op: dict | None = None) -> dict:
        """The planners' surface keywords on a curved page (page.surface.pen_lean_deg: the pen square to the page as the
        gauge holds measured it, leaning toward the skin's normal only past that, curved.pen_lean); nothing on a flat
        one, whose calls stay as they were.
        A stroke riding its skin along its path (_ride_over) is planned on it (curved.Ridden)."""
        source = getattr(self, "surface_source", None)
        surface = self.surface() if source is None else source.snapshot(op)
        if source is not None and op is not None and op.get("id"):
            self._planned_on[op["id"]] = surface   # before the pen's turn and ride: what the source saw (_risen)
        ridden = self._ridden_for(op)
        if surface is not None and (layer := self._depth_layer()) is not None:
            surface = curved.Sampled(surface, *layer)
        if surface is not None and ridden is not None:
            surface = curved.Ridden(surface, ridden[1], ridden[2])
        return {} if surface is None else {"surface": surface, "lean": curved.pen_lean(self.stack)}

    def _stroke_heading(self) -> dict:
        if self._heading_deg is None:
            return {}
        return {"heading_rad": self.page_record["ready"]["yaw_rad"]}

    def _depth_layer(self):
        """The depth samples' layer the cartridge on the arm rides (depth_hold), None without one or a lift in it."""
        layer = self.depth_layers.get(cartridge(self.resource)) if self.resource is not None else None
        return layer if layer is not None and np.any(layer[1] > 0.0) else None

    def _ridden_for(self, op: dict | None):
        """(its chain's op ids, print points, offsets) when `op` rides its skin's profile (_ride_over), else None."""
        return self._ridden if op is not None and self._ridden is not None and op.get("id") in self._ridden[0] else None

    def knots(self, traj):
        from tatbot_motion import to_knots

        self.plan_slowdowns.add(traj)
        return to_knots(traj, self.knot_rate)

    # --- decisions -----------------------------------------------------------------------------
    def refusal(self) -> str | None:
        """Why the arm refuses a Draw or Touch goal, or None. A landed arm idles until woken by `client wake`,
        including the default wake step of `tatbot ros draw`."""
        return rules.landed_refusal(self.arm) if self.io.flag("landed") else None

    def begin_goal(self) -> bool:
        """Take the arm for a Draw or Touch goal; False when it is busy."""
        with self._lock:
            if not self.busy.acquire(blocking=False):
                return False
            # a draw's own (_last_page); a landing held before it is held again once its goal moved the arm
            self.goal_active, self.land_requested, self._resumed, self._land_hold = True, False, None, None
            self._setup_index = -1
            self._tuck_said = None   # each goal's transits by the tuck are told again (_transit)
            self.plan_slowdowns = PlanSlowdowns()   # this goal's plans only
            self.ready_postures = []                # this goal's go_ready summaries only
        from tatbot_session import cap

        cap.guard_station(self, [])   # a Draw or Touch goal never keeps an earlier goal's palette pose (cap.read_station)
        return True

    def end_goal(self) -> None:
        """Release the arm; a LAND accepted while the goal ran but not yet carried out lands now."""
        try:   # the setup's background work waited for and its camera closed, whatever the goal did
            for done in (self._settle, self._close_camera):
                try:
                    done()
                except Exception as error:   # a frame not written, a print not read, a camera that would not stop
                    self.event(Event.KIND_ERROR, f"setup: {error}")
            if self.land_requested and (landed := self._land_now())[0]:
                self.node.event(Event.KIND_LANDED, arm=self.arm, text=landed[1])
        finally:
            with self._lock:
                self.goal_active = self.land_requested = False
                self.busy.release()

    def decide(self, decision: int, timeout: float = 15.0, asked: bool = False, clear: bool = False) -> tuple[bool, str]:
        """Called from the Decide service thread (`asked`, a person's) and the Land action's. Hands the decision to the
        waiting executor, or acts directly on an idle arm (CONTINUE unlatches, LAND lands; `clear`, a Land goal's
        clear_of_skin: no lift off the skin first, _land_now)."""
        with self._lock:
            ask = Ask(decision, self._wait_id) if self.waiting is not None else None
            if ask is not None:
                self.decisions.put(ask)
            elif decision == rules.LAND and self.goal_active:
                self.land_requested = True
                return True, "landing after the current goal stops"
        if ask is not None:
            try:
                return ask.reply.get(timeout=timeout)
            except queue.Empty:
                with self._lock:
                    if not ask.taken:
                        ask.abandoned = True
                        return False, "the executor did not answer"
                return ask.reply.get()  # taken: the executor answers once it has acted
        why = rules.check(None, decision)
        if why:
            return False, why
        if not self.busy.acquire(blocking=False):
            return False, "the arm is busy with another decision"
        try:
            if decision == rules.CONTINUE:
                if not self.io.latched:
                    return False, "nothing waits for continue"
                why = self.continue_refusal(self.io.measured())
                return (False, why) if why else self.io.unlatch()
            return self._land_now(asked, clear)
        finally:
            self.busy.release()

    def continue_refusal(self, q_latched) -> str | None:
        joint, tip = geometry.pose_moved(q_latched, self.io.measured(), self.kin)
        tool_changed = bool(self.tool_id) and config.fitted_tool(self.repo, self.arm) != self.tool_id
        return rules.continue_refusal(estop_ok=self.io.estop_ok, controller_error=self.io.flag("controller_error"),
                                      joint_moved_rad=joint, tip_moved_m=tip, tool_changed=tool_changed)

    def wait_decision(self, kind: str, op_id: str = "", index: int = 0, ledger=None) -> int | None:
        """Return an accepted decision, or None when a safety stop supersedes a switch pause. LAND can also come
        from a Land request or the resume timeout. Raises Cancelled when the goal is cancelled. Only a Decide made during this
        wait answers it; one left in the queue when the wait ends is refused, never kept for the next."""
        self.machine_off()
        with self._lock:
            self._wait_id += 1
            wait_id, self.waiting = self._wait_id, kind
            self._drain("nothing waits for that decision now")
        self.feedback(phase=P.PHASE_LATCHED if kind == "latched" else P.PHASE_PAUSED, op_id=op_id, index=index)
        watch = {"q": self.io.measured() if kind == "latched" or self.io.latched else None,
                 "released": self.clock.now() if self.io.estop_ok else None}
        try:
            while True:
                if self.cancelled():
                    raise Cancelled()
                if kind == "pause" and machine.blocked(self.io) is not None:
                    return None  # the dip or stroke takes its own latched wait
                if self.land_requested or self._resume_expired(watch, op_id):
                    return rules.LAND
                if kind == "latched" and self.io.flag("controller_error"):
                    self.event(Event.KIND_DECISION, "the controller reports an error: no decision can move the arm "
                               "until the stack restarts; ending the run", op_id)
                    return rules.LAND
                try:
                    ask = self.decisions.get(timeout=0.1)
                except queue.Empty:
                    continue
                with self._lock:
                    if ask.abandoned or ask.wait_id != wait_id:
                        ask.reply.put((False, "nothing waits for that decision now"))
                        continue
                    ask.taken = True
                why = "the executor failed while acting on it"
                try:
                    why = self._refusal(kind, ask.decision, watch["q"])
                finally:
                    ask.reply.put((why is None, why or ""))
                name = rules.NAMES.get(ask.decision, str(ask.decision))
                self.event(Event.KIND_DECISION, f"{name} refused: {why}" if why else name, op_id)
                if why is None:
                    if ledger is not None:
                        ledger.append("decision", self.arm, op=op_id or None, index=index if op_id else None,
                                      decision=name)
                    return ask.decision
        finally:
            with self._lock:
                self.waiting = None
                self._drain("nothing waits for that decision now")

    def _drain(self, why: str) -> None:
        """Refuse every queued Ask (called with _lock held)."""
        while True:
            try:
                ask = self.decisions.get_nowait()
            except queue.Empty:
                return
            ask.reply.put((False, why))

    def _resume_expired(self, watch: dict, op_id: str) -> bool:
        """Track the latch and its release; True once a released latch waited past resume_timeout_s, or at once when
        it is an e-stop's and session.estop_release is land (_estop_released)."""
        if watch["q"] is None and self.io.latched:
            watch["q"] = self.io.measured()
        if watch["q"] is None:
            return False
        if not self.io.estop_ok:
            watch["released"] = None
        elif watch["released"] is None:
            watch["released"] = self.clock.now()
        timeout_s = float(self.stack["session"]["resume_timeout_s"])
        if self._estop_released():
            self.event(Event.KIND_DECISION, "e-stop released: landing (session.estop_release)", op_id)
            return True
        if rules.resume_expired(watch["released"], self.clock.now(), timeout_s):
            self.event(Event.KIND_DECISION, f"no decision {timeout_s:.0f} s after release: landing", op_id)
            return True
        return False

    def _estop_released(self) -> bool:
        """An e-stop's latch (pressed, or its heartbeat silent) with the e-stop reading released again, and
        session.estop_release land: held while pressed, the arm lands once it is released (2026-10-24)."""
        return ((self.stack.get("session") or {}).get("estop_release", "decide") == "land" and self.io.latched
                and self.io.estop_ok and self.io.latch_reason in (names.LATCH_ESTOP, names.LATCH_ESTOP_STALE))

    def _refusal(self, kind: str, decision: int, q_latched) -> str | None:
        """Why a decision is refused now, or None; an accepted CONTINUE on a latched arm has unlatched."""
        if kind == "pause" and decision == rules.CONTINUE:
            # A latch arriving during the queue read belongs to the interrupted phase's recovery.
            return machine.blocked(self.io)
        why = rules.check(kind, decision)
        if why is None and decision == rules.CONTINUE and (q_latched is not None or self.io.latched):
            why = self.continue_refusal(q_latched if q_latched is not None else self.io.measured())
            if why is None:
                ok, text = self.io.unlatch()
                why = None if ok else text
        return why

    def snag_guard(self, on: bool) -> None:
        """The driver's snag guard (ros/README.md 8) armed while a riding needle may be in the work: from a riding
        draw's first stroke goal through every lift and travel after it, until a dip, a page setup, a landing or the
        goal's end disarms it. Never for a pen that does not ride."""
        level = names.GUARD_SNAG if on and self.pen is not None and self.pen.machine else names.GUARD_NONE
        if level == self._snag:
            return
        self.io.write(guard_mode=level)
        self._snag = level
        if level:
            self.io.wait(lambda: self.io.latched or self.io.safety.get("guard_mode") == level, 1.0)

    def machine_off(self) -> None:
        """Ask for the tattoo machine off (the module docstring says when). The Pi powers it off by itself on the
        e-stop and when the session goes silent."""
        with self._machine_lock:
            self._machine_off_locked()

    def _record_machine_on(self) -> None:
        if self._machine_on_event is not None:
            reply, op_id = self._machine_on_event
            if reply.done() and reply.result():
                self.event(Event.KIND_MACHINE, "machine on", op_id)
            self._machine_on_event = None

    def _machine_off_locked(self) -> None:
        if self.machine is not None and self.machine.on:
            self.machine.set(False)
            self._record_machine_on()   # a confirmed pulse, even if the start thread has yet to wake
            self.event(Event.KIND_MACHINE, "machine off")

    def _confirm_machine_on(self, op_id: str) -> tuple[str, str]:
        """One start attempt. A latched result belongs to the stroke or dip that was interrupted."""
        with self._machine_lock:
            block = machine.blocked(self.io)
            if block is not None:
                self._machine_off_locked()
                return "latched", block
            was_on = self.machine.on
            reply = self.machine.request(True)
            if not was_on:
                self._machine_on_event = (reply, op_id)

        wait([reply], timeout=self._confirm_s())   # a stop can supersede the request while its reply is outstanding
        with self._machine_lock:
            block = machine.blocked(self.io)
            if not self.machine.on:
                return "latched", block or "machine start interrupted by a stop"
            if block is not None:
                self._machine_off_locked()
                return "latched", block
            if reply.done() and reply.result():
                self._record_machine_on()
                return "ok", ""
            why = self.machine.why_off()
            self._machine_off_locked()
        self.event(Event.KIND_PAUSE, f"the tattoo machine did not start: {why}; continue asks again, land lands", op_id)
        return "pause", why

    def machine_start(self, op_id: str, index: int, ledger, *, again: bool, land: bool = True) -> tuple[str, str]:
        """Only a switch failure on a healthy arm can retry here. The caller owns a latch."""
        while True:
            status, text = self._confirm_machine_on(op_id)
            if status != "pause":
                return status, text
            decision = self.wait_decision("pause", op_id, index, ledger)
            if decision is None:
                return "latched", machine.blocked(self.io) or "machine pause interrupted by a stop"
            if decision == rules.LAND:
                if not land:
                    return "land", text
                self.land()
            if not again:
                return status, text

    def machine_running(self, op_id: str, index: int, ledger, again: bool = True) -> bool:
        """A stroke or depth sample must remeasure after a safety stop or a switch pause."""
        status, _ = self.machine_start(op_id, index, ledger, again=again)
        if status == "latched" and self.wait_decision("latched", op_id, index, ledger) == rules.LAND:
            self.land()
        return status == "ok"

    def _confirm_s(self) -> float:
        return float((self.stack.get("machine") or {}).get("confirm_s", 1.0))

    def require_off(self, activity):
        """The machine off, as its switch reports it, before motion that must not run it (a dip)."""
        self.machine_off()
        powered = bool(self.resource and self.resource['tool'].get('stroke_mm')) or (self.pen.machine if self.pen else False)
        machine.require_off(self.machine, powered, self._confirm_s(), activity)

    def prepare_pen(self, program: dict) -> None:
        """Before any motion: the program must be for the fitted tool, and a riding pen needs the tool's stroke
        and a switch that answers. Sets self.pen and says how the pen meets the page."""
        import tatbot_motion

        fitted, prepared = config.fitted_tool(self.repo, self.arm), (program.get("tool") or {}).get("id")
        if prepared and prepared != fitted:
            raise RuntimeError(f"the program was prepared for {prepared}, but {fitted} is fitted on the {self.arm} "
                               f"arm: compile it for the fitted tool (--ee-tool {fitted}), or fit {prepared} "
                               f"(`tatbot ros cartridge fit {prepared}`)")
        mode = self.motion["pen"]["mode"]
        riding = mode == tatbot_motion.RIDE
        hovering = mode == tatbot_motion.HOVER
        need_spec = riding or (hovering and self.machine is not None)
        spec = config.tool_datasheet(self.repo, fitted, self.arm) if need_spec else None
        hover_machine = (
            hovering and self.machine is not None and spec is not None
            and getattr(spec, "stroke_m", None) is not None
            and not bool((getattr(spec, "raw", None) or {}).get("needleless"))
            and not bool((self.resource or {}).get("needleless"))
        )
        self.pen = tatbot_motion.pen_down(self.motion, spec if riding else None,
                                          run_machine=True if hover_machine else None)
        self._pen_height()
        if riding and self.machine is None:
            raise RuntimeError(f"motion.yaml pen.mode ride runs the tattoo machine, and stack.yaml machine switches "
                               f"none on the {self.arm} arm")
        if (riding or hover_machine) and not self.machine.wait(False, self._confirm_s()):
            raise RuntimeError(f"the tattoo machine's switch does not answer: {self.machine.why_off()}")
        self.event(Event.KIND_PAGE, f"pen down: {self.pen.describe()}")

    def land(self, why: str = "") -> None:
        self.feedback(phase=P.PHASE_LANDING)
        self.event(Event.KIND_DECISION, "landing")
        ok, text = self._land_now()
        if ok:
            self.event(Event.KIND_LANDED, text)
        raise Landed(why if ok and why else text)

    def _land_now(self, asked: bool = False, clear: bool = False) -> tuple[bool, str]:
        """Lift clear of the page first when the pen may be on it (the driver's staged move would drag it
        sideways), then the driver's landing; `asked`: a person's decide (_hold_unlifted); `clear`: the caller
        checked the landing's joint line clear (a calibration at the palette, which this executor knows nothing of:
        tatbot_calib.program.home), so no lift. Why not goes on /tatbot/events whichever way the land came: a Land
        action's or a decide's on an idle arm too."""
        why = in_cap_refusal(self.arm, self.cap_state_dir)
        if not why and self.io.flag("controller_error"):
            why = ("the controller reports an error, so the driver moves nothing: `tatbot ros up` restarts the stack, "
                   "whose configure clears it, then withdraws the pen and lands")
        why = why or (None if clear else self._lift_clear(asked))
        with self._lock:
            self.land_requested = False
        if not why:
            self.snag_guard(False)
            ok, why = self.io.land(self.stack["safety"]["landing"]["budget_s"])
            if ok:
                return ok, why
        self.event(Event.KIND_ERROR, why)
        return False, why

    def _height(self, q=None, page=None) -> float | None:
        """Tip height over the page in use (m), or None before a page is known."""
        return None if self.camera is None else self._over(self.tcp(q)[:3, 3], page)

    def _over(self, point, page=None) -> float:
        """How far a base point stands over the page in use (m), over its surface when curved; over `page`'s plane."""
        surface = self.surface() if page is None else None
        if surface is not None:
            return float(surface.height_over(np.asarray(point, float))[0])
        page = self.used() if page is None else page
        return float(page[:3, 2] @ (np.asarray(point, float) - page[:3, 3]))

    def _tool_allows_free_yaw(self) -> bool:
        """True only when no program heading is prescribed and the fitted tool is rotationally symmetric (round)."""
        if self._heading_deg is not None:
            return False
        tool_id = self.tool_id
        if not tool_id:
            try:
                tool_id = config.fitted_tool(self.repo, self.arm)
            except (OSError, KeyError, ValueError):
                return False
        return config.is_round_tool(self.repo, tool_id)

    def _plan_lift_with_yaw_fallback(self, *, q_seed, direction, distance_m: float, free_yaw: bool,
                                     free_yaw_after_m: float = 0.0, **extra):
        """Plan a lift with 5-DOF free tool-axis yaw when requested, falling back to 6-DOF if 5-DOF fails
        to plan (PlanError / JointLimitError) or collision clearance refuses the unwound wrist orientation."""
        from tatbot_motion import plan_lift
        from tatbot_motion.clik import PlanError

        if free_yaw:
            yaw_kw = {"free_yaw": True, **({"free_yaw_after_m": free_yaw_after_m} if free_yaw_after_m > 0.0 else {})}
            try:
                traj = self.knots(plan_lift(q_seed=q_seed, direction=direction, distance_m=distance_m, kin=self.kin,
                                            motion=self.motion, **yaw_kw, **extra))
            except PlanError:
                traj = None
            else:
                clearance = getattr(self.io, "clearance", None)
                if clearance is None or clearance(self.arm, traj.q) is None:
                    return traj
        return self.knots(plan_lift(q_seed=q_seed, direction=direction, distance_m=distance_m, kin=self.kin,
                                    motion=self.motion, free_yaw=False, **extra))

    def lift_plan(self, distance, direction=None):
        """A 6-DOF lift that keeps the pen's yaw: snag-guarded, touch, reading and per-op lifts and probe back-off
        all come through here, and none frees yaw (only _retract's upper leg does)."""
        from tatbot_motion import plan_lift

        if direction is None:
            direction = self._up(self.tcp()[:3, 3])
        return self.knots(plan_lift(q_seed=self.io.seed(), direction=direction, distance_m=distance, kin=self.kin,
                                    motion=self.motion))

    def _up(self, point) -> np.ndarray:
        """The page's normal at a base point, which a lift rises along: the curved page's there, else the page in use's."""
        surface = self.surface()
        return self.used()[:3, 2] if surface is None else surface.height_over(np.asarray(point, float))[1]

    # the landing's staged move turns the wrist: from 10 mm over the skin the needles nearly scraped across it
    # (operator, 2026-10-13), so the tip first rises this far along the skin's normal
    LAND_CLEAR_M = 0.040
    LAND_HOLD_M = 0.020   # a tip no lift took this far over the skin holds (_hold_unlifted): twice that near-scrape
    AT_REST_RAD = 0.2   # within this of the sleep pose on every arm joint the arm is at rest: no pen to withdraw

    def _rest(self) -> np.ndarray:
        """The arm's landed sleep pose (its model's `rest`)."""
        return np.array(self.kin.arm_model.rest, float)

    def _at_rest(self) -> bool:
        """Every revolute joint within AT_REST_RAD of the sleep pose: no pen in the work."""
        r = self.kin.revolute
        return bool(np.all(np.abs(self.io.measured()[r] - self._rest()[r]) < self.AT_REST_RAD))

    def _lift_clear(self, asked: bool = False) -> str | None:
        """Before landing, _clearing_lift checks the tip height against the larger of the standoff and LAND_CLEAR_M,
        with 1 mm tolerance. A latched arm unlatches before lifting when the e-stop is released. With no page known
        (a stack restarted after a controller drop: on
        2026-10-06 the controller closed its connection 49 s into a stroke and the 3RL's needles stayed in the
        half-skin) an arm away from rest withdraws the pen approach.withdraw_m along its own axis: the idled
        controller let the tip sag 9-13 mm into the skin before the restart (2026-10-08), so the standoff alone
        left it there; not a tip the cameras' page puts clear of the skin (_skin_height): on 2026-10-21 one 0.51 m over
        it and 0.25 m beside the print held, its withdraw needing joint_1 past its stop. A needle the snag guard stopped
        (its landing held since too: _land_hold) withdraws a standoff along the pen from wherever it stands, under the
        guard: on 2026-10-08 the work held it after the lift had reached the standoff; then, still guarded, it rises
        LAND_CLEAR_M along the skin's normal like any landing's (from the standoff the sweep nearly scraped the skin,
        2026-10-13). In steps when it must be (_lift_steps); then why the arm must not land (its landing would sweep
        the work along): the snag guard held the lift, the tip is left near the skin, the driver keeps its latch (it
        lands from the latched pose: a needle the work dragged off it, 2026-10-21 review), or anything here failed. A
        person's land (`asked`) lands from a hold they were told."""
        held, self._land_hold = self._land_hold, None
        r = self.kin.revolute
        told = held is not None and held[2] and float(np.max(np.abs(self.io.measured()[r] - held[0][r]))) < 0.01
        snag = (self.io.latched and self.io.latch_reason == names.LATCH_GUARD_SNAG) or (held is not None and held[1])
        said = []

        def hold(within: bool, failed: str) -> str | None:
            if not (within and asked and told):
                return self._hold_unlifted(within, failed, snag, asked or told)
            if not said:
                self.event(Event.KIND_DECISION, "landing from the hold as a person decided: no lift planned off the skin")
                said.append(True)
            return None
        try:
            if not self.io.estop_ok:
                return None
            lift = self._clearing_lift(snag)
            if lift is None:
                return None
            if self.io.latched and not (unlatched := self.io.unlatch())[0]:
                return hold(self._left_near(lift[1], True), unlatched[1])
            if snag:
                self.snag_guard(True)
            why = self._lift_steps(*lift, hold)
            if why is None and snag and self.camera is not None and self.io.estop_ok and (
                    lift := self._clearing_lift(False)) is not None:
                why = self._lift_steps(*lift, hold)
            return why
        except Exception as exc:  # noqa: BLE001 - where the tip is unknown: it holds as one near the skin
            self.event(Event.KIND_ERROR, f"lift before landing: {exc}")
            return hold(True, str(exc))

    LIFT_STEP_M, LIFT_STEPS = 0.005, 10   # _lift_steps' steps along the pen, at most this many

    def _lift_steps(self, distance, direction, where, hold) -> str | None:
        """_lift_clear's lifts: the first of _lift_plans, then LIFT_STEP_M steps along the pen, each planned from the
        measured joints (after one that failed too), until the tip clears (by its height, else all of `distance` along
        the pen). `hold` (_lift_clear's) decides."""
        from tatbot_motion.clik import PlanError

        lifted, failed = 0.0, ""
        for attempt in range(1 + self.LIFT_STEPS):
            # still to lift: along the pen by what it lifted, along the normal by the tip's height measured again
            need = distance - lifted if direction is not None else (self._clearing_lift(False) or [0.0])[0]
            if need <= 0.001:
                break
            step = min(need, self.LIFT_STEP_M)
            try:
                traj, length, how = (self._lift_plans(need, direction, where) if attempt == 0 else
                                     (self.lift_plan(step, -self.tcp()[:3, 2]), step, "along the pen"))
            except PlanError as exc:
                failed = str(exc)
                self.event(Event.KIND_ERROR, f"lift before landing: {exc}")
                if attempt:
                    break
                continue
            self.feedback(phase=P.PHASE_LIFT)
            status, _, text = self.io.execute(traj)
            if status == "latched" and self.io.latch_reason == names.LATCH_GUARD_SNAG:
                return ("not landing: the snag guard held the lift before landing, the needle held in the work. The arm "
                        "holds there: free the needle, then `tatbot ros decide land`")
            if status != "ok":
                failed = text
                self.event(Event.KIND_ERROR, f"lift before landing: {text}")
                if not self.io.estop_ok:   # leave the lift loop; the driver refuses landing while the e-stop is pressed
                    return None
                if self.io.latched and not self.io.unlatch()[0]:
                    break
                continue
            lifted += length
            self.event(Event.KIND_DECISION, f"lifted {length * 1000:.1f} mm {how} before landing")
        return hold(self._left_near(direction, lifted < distance - 0.001), failed)

    def _left_near(self, direction, short: bool) -> bool:
        """Whether a tip a lift before landing left holds (_hold_unlifted): under LAND_HOLD_M over the skin under it
        (_skin_height); one lifted along the pen (with no page in use, or a snag's needle) only `short` of the lift."""
        height = self._skin_height() if direction is None or self.camera is None else None
        return (direction is None or short) and (height is None or height < self.LAND_HOLD_M - 0.001)

    def _skin_height(self) -> float | None:
        """The tip's height over the skin a landing could sweep across (m): over the page in use (_height), else over
        the cameras' page measured within page.max_lost_s (a restarted stack knows none until a goal sets one up); inf
        past the print and LAND_CLEAR_M round it, where the page's plane runs on over no skin; None with no page."""
        tip, newest = self.tcp()[:3, 3], None if self.camera is not None else self.node.camera_page(self.arm)
        if self.camera is None and (newest is None or newest[0] is None or geometry.stale_page(
                newest[1], float(self.stack["page"].get("max_lost_s", 5.0)))):
            return None
        page = self.used() if self.camera is not None else np.asarray(newest[0], float)
        local = np.linalg.inv(page) @ [*tip, 1.0]
        if np.any(np.abs(local[:2]) > np.asarray(self.stack["page"]["size_m"], float) / 2 + self.LAND_CLEAR_M):
            return np.inf
        return self._height() if self.camera is not None else float(local[2])

    def _hold_unlifted(self, within: bool, failed: str, snag: bool, told: bool) -> str | None:
        """A tip _lift_steps left under LAND_HOLD_M over the skin (with no page or after a snag, short of its withdraw)
        holds there, the machine off, and why is returned: on 2026-10-21 the landing's wrist turn swept the needles from
        the skin after two lifts failed. Every land holds again but a person's at a hold `told` them (_lift_clear): an
        automatic land's hold (the draw wrapper's) is first said to a person whose land then holds."""
        if not within:
            return None
        self._land_hold = (self.io.measured(), snag, told)
        self.machine_off()
        return (f"not landing: no lift off the skin plans from here ({failed or 'none planned'}), and the landing's "
                "wrist turn would sweep the needles across it. The arm holds there, the machine off: " +
                ("once the person is clear of the needles, `tatbot ros decide land` again lands from here"
                 if told else "a person's `tatbot ros decide land` first says this to them; once they are "
                 "clear of the needles, their next lands from here"))

    def _clearing_lift(self, snag: bool):
        """The lift before landing (_lift_clear) as (distance, direction or None for the page normal, how), or None
        when the pen is clear of the skin (_skin_height) or, with no page known, at rest."""
        standoff = float(self.motion["approach"]["standoff_m"])
        height, clear = self._skin_height(), max(standoff, self.LAND_CLEAR_M)
        if self.camera is None:   # at rest, or clear of the cameras' page: nothing to withdraw
            if self._at_rest() or (
                    height is not None and height >= clear - 0.001):
                return None
            return float(self.motion["approach"]["withdraw_m"]), -self.tcp()[:3, 2], "along the pen"
        if snag:   # the needle out the way it went in, from wherever it stands
            return standoff, -self.tcp()[:3, 2], "along the pen"
        return None if height >= clear - 0.001 else (clear - max(height, 0.0), None, "along the skin's normal")

    # --- moves ---------------------------------------------------------------------------------
    def move(self, make, phase: int, what: str, ledger=None, *, should_stop=None) -> None:
        """Run a non-stroke motion (travel, lift); after a latch or failure wait for a decision and re-plan it from the
        measured joints on CONTINUE; after a snag-guard trip the needle comes out at once (_withdraw), and the first
        goes on by itself."""
        trips = 0
        while True:
            traj = make()
            self.feedback(phase=phase)
            status, _, text = self.io.execute(traj, should_stop=should_stop or self.stopping)
            if status == "ok":
                return
            if status == "cancelled" and not self.land_requested:
                raise Cancelled()
            if status != "cancelled":
                self.event(Event.KIND_LATCHED if status == "latched" else Event.KIND_ERROR, f"{what}: {text}")
            trips += (snag := status == "latched" and self.io.latch_reason == names.LATCH_GUARD_SNAG)
            if not (snag and self._withdraw("", trips > 1) and trips < 2) and self.wait_decision(
                    "latched", ledger=ledger) == rules.LAND:
                self.land()

    def _no_lower(self, way, straight, floor=None) -> bool:
        """A tucked way keeps the pen at least as high over the page in use as the straight move does, or over
        `floor` (the caller's own: half the standoff, which the ready and clear moves keep, by default), and never
        under the page however low the straight move goes: the next fold is tried instead. With no page known,
        any."""
        if self.camera is None:
            return True
        floor = 0.5 * float(self.motion["approach"]["standoff_m"]) if floor is None else float(floor)
        return self.lowest_over_page(way) >= min(floor, max(0.0, self.lowest_over_page(straight)))

    def _transit(self, q_from, q_to, floor=None):
        """A pen-up travel between two postures (transit.tucked_move): straight when near, else by the tuck, which
        the collision guard judges first and which keeps the pen as high over the page (_no_lower, to the caller's
        `floor`). A console line says when the tuck is taken, or when it was wanted and none passed: once for a
        move planned again from and to the same postures, again after a straight move or in a new goal."""
        way = transit.tucked_move(self.kin, self.motion, q_from, q_to, self.knot_rate, P.PHASE_TRAVEL,
                                  clearance=getattr(self.io, "clearance", None), arm=self.arm,
                                  accept=functools.partial(self._no_lower, floor=floor))
        info = getattr(way, "info", {}) or {}
        if "tuck_share" not in info and "untucked" not in info:
            self._tuck_said = None
            return way
        said = tuple(np.round(np.asarray(q, float), 2).tobytes() for q in (q_from, q_to)) + ("tuck_share" in info,)
        if said != self._tuck_said:
            self._tuck_said = said
            if "tuck_share" in info:
                self.event(Event.KIND_REPLAN, f"travel by the tuck ({info['tuck_share']:.1f} of the rest's fold), "
                           f"{info['why']}: {way.t[-1]:.1f} s, the straight joint move {info['straight_s']:.1f} s")
            else:
                self.event(Event.KIND_REPLAN, f"no tuck passes ({info['untucked']}): the straight joint move, "
                           "which the collision guard judges")
        return way

    def _lift_plans(self, distance, direction=None, where="along the skin's normal"):
        """(plan, length, how) of the first lift that plans: `distance` along `direction` (None: the page's normal)
        and along the pen, then half as far each way. PlanError when none does."""
        from tatbot_motion.clik import PlanError

        ways = [(direction, where)] + ([(-self.tcp()[:3, 2], "along the pen")] if direction is None else [])
        tries = [(length, way) for length in (distance, distance / 2) for way in ways]
        for i, (length, (way, how)) in enumerate(tries):
            try:
                return self.lift_plan(length, way), length, how
            except PlanError:
                if i == len(tries) - 1:
                    raise

    def lift(self, what: str, ledger=None) -> None:
        """Straight up along the page normal to the standoff (after a touch, before leaving the page); one the arm
        cannot follow there goes along the pen, then half as far (_lift_plans)."""
        distance = float(self.motion["touch"]["lift_m"])
        self.move(lambda: self._lift_plans(distance)[0], P.PHASE_LIFT, what, ledger)
        self._hop_from, self._held_for = None, ""   # off any hold's stand (_hold_travel, _measure_over)

    def lift_off(self, what: str, ledger=None) -> None:
        """A tip within the standoff of the page in use lifts along its normal (lift) before it travels."""
        height = self._height()
        if height is not None and height < float(self.motion["approach"]["standoff_m"]) - 0.001:
            self.lift(what, ledger)

    BRANCH_RAD = 0.1         # a ready pose this far from the page's recorded one, on any joint, is another branch

    def _page_ready(self, record: dict | None = None) -> dict | None:
        """The page's ready pose ({"q", "heading"}): recorded by this run's first ready move, else carried with
        the paper from the last run on the same page (_carried_paper) unless its heading turns past 45 deg from the
        dips' (_dip_heading: a run before strokes went at it); of `record`, else the page record."""
        record = self.page_record if record is None else record
        own, carried = record.get("ready"), (record.get("carried") or {}).get("ready")
        if self._heading_deg is not None or self._curved():   # each new setup solves its own heading
            return own
        if own or not carried or (dips := self._dip_heading()) is None:
            return own or carried
        turn = ready.heading_yaw(self.used(), np.asarray(carried["heading"], float)) - ready.heading_yaw(self.used(), dips)
        return carried if abs(np.angle(np.exp(1j * turn))) <= np.pi / 4 else None

    def _heading_lean(self) -> float:
        """How far ready.pen_heading leans the pen as it searches this page's heading: ready.LEAN_RAD on a curved page."""
        return ready.LEAN_RAD if self._curved() else 0.0

    def _dip_heading(self) -> np.ndarray | None:
        """The rotation every dip of the fitted tool goes at (cap.py: the station touch's), when one speaks for it."""
        from tatbot_motion import station

        try:
            touch = (station.load_touch(self.arm, self.cap_state_dir / "touch.json") if self.cap_state_dir
                     else station.load_touch(self.arm))
            fitted = config.fitted_tool(self.repo, self.arm)
        except (station.StaleStationError, OSError, ValueError, KeyError):
            return None
        same = touch.tool_id == fitted or station.same_machine(self.repo, touch.tool_id, fitted)
        return np.asarray(touch.rotation, float) if same else None

    def _ready_seed(self) -> np.ndarray:
        """Where every ready choice solves from: the page's recorded ready joints, else the arm model's upright
        posture target (ready.default_seed: falling back to rest when no posture is stated), never the joints the arm
        happens to hold. The arm's tip height error depends on its IK branch (~5 mm per radian of joint 6), and on
        2026-10-03 the same page reached from a locate view and from rest took branches with joint 6 at -0.10, +0.29
        and +0.75 rad: the paper read 3.0, 4.7 and 7.0-7.9 mm; seeding from a side-tucked rest pose also sat on an
        elbow bifurcation over a curved mount and flipped the ready move onto a dropped-elbow branch."""
        recorded = (self._page_ready() or {}).get("q")
        return ready.default_seed(self.kin) if recorded is None else np.asarray(recorded, float).copy()

    def _ready_for(self, page: np.ndarray, pattern_id) -> tuple[np.ndarray, np.ndarray]:
        """The heading and IK seed the ready move will take on `page` before its record exists (pen_heading,
        _ready_seed): the carried paper's ready pose on the same print, else pen_heading's search from
        ready.default_seed (posture.target when stated, else rest), kept for the ready move (_located_heading). The
        locate's over-centre views go at them, so the ready move only descends."""
        recorded = self._page_ready({"carried": self._carried_paper(page, {"pattern_id": pattern_id}, height=False)})
        seed = ready.default_seed(self.kin) if recorded is None else np.asarray(recorded["q"], float).copy()
        if recorded is not None:
            return np.asarray(recorded["heading"], float), seed
        self._located_heading = self._search_heading(page, seed)
        return (self.tcp() if self._located_heading is None else self._located_heading), seed

    def _search_heading(self, page, seed, *, located_heading=None):
        base_from_world = self.node.base_from_world(self.arm)
        overhead_base = None if base_from_world is None else base_from_world[:3, 3]
        if self._heading_deg is None:
            options = {"prefer": self._dip_heading(), "overhead_base": overhead_base}
        else:
            options = {"heading_deg": self._heading_deg, "prefer": located_heading, "low_roll": self._low_roll,
                       "joint_margin_rad": self.motion["clik"]["joint_limit_margin_rad"],
                       "overhead_base": overhead_base}
        return ready.pen_heading(self.kin, page, self.stack["page"]["clear_m"],
                                 float(self.motion["approach"]["standoff_m"]), seed,
                                 lean_rad=self._heading_lean(), **options)

    def _low_roll(self, yaw, roll):
        self.event(Event.KIND_PAGE, f"prescribed heading {np.degrees(yaw):+.1f} deg leaves "
                   f"{np.degrees(roll):.1f} deg of last-joint roll headroom "
                   f"(below {np.degrees(ready.ROLL_MARGIN_RAD):.0f} deg)")

    def pen_heading(self) -> np.ndarray:
        """A tcp pose whose x axis is the pen heading (its turn about its own axis) that keeps every joint
        farthest from its limits over the clear centre. The tool is round, so the heading is free,
        and every later plan keeps the ready pose's heading: the one the arm arrived with put joint_3
        0.04 rad from its limit over a page near the base line (2026-09-26) where
        another left 0.6 rad. The page's recorded heading when it has one (_page_ready: this run's, else the one
        carried from the last run on this page); else the search from _ready_seed, the first of the headings
        tied (ready.HEADING_TIE_RAD) with the best. The margins of several headings differ by less than a page height's
        few millimetres move them (45 and 60 deg trade places over 8 mm), and a bare best flipped between
        headings 23-49 deg apart from one resume to the next: only a new page searches, nearest the dips' heading
        first (ready.PREFER_MARGIN_RAD), so no dip turns the wrist round the pen and back. A setup's locate searches it
        first (_ready_for), and the ready move takes that one."""
        recorded = self._page_ready() or {}
        if self._heading_deg is not None:
            if "yaw_rad" in recorded:
                return ready._heading(self.used(), recorded["yaw_rad"])
            return self._search_heading(self.used(), self._ready_seed(), located_heading=self._located_heading)
        if recorded.get("heading") is not None:
            return np.asarray(recorded["heading"], float)
        if self._located_heading is not None:
            return np.asarray(self._located_heading, float)
        heading = self._search_heading(self.used(), self._ready_seed())
        return self.tcp() if heading is None else heading

    READY_HIGH_M = ready.READY_HIGH_M   # the tool over the page centre this high, when the direct ready move would dip
    REST_RAD = 0.05        # a pose this close to rest (the landing sleep pose) leaves the page to the cameras

    def page_touched(self, ledger=None) -> None:
        """A touch of the page ends: on a curved page, whose holds are its strokes' own, it measured no skin and its set-up
        left the tool at the ready pose over the print, hidden from the overhead, and the next draw began with the page
        lost for 125 s (ros-touch, 2026-11-22): the arm goes back to rest, clearing the view. A flat page's touch holds
        where it ended, as before."""
        if not self._curved():
            return
        self.event(Event.KIND_PAGE, "a curved page's holds are its strokes' own: the touch placed it by the overhead "
                   "alone and the arm goes back to rest, clearing the overhead's view of the print")
        self.clear_view(ledger)

    def clear_view(self, ledger=None, *, after_retract: bool = False) -> None:
        """Back to rest, holding, so the fixed cameras can measure a lost page again. A cancelled draw holds
        where it stopped, over the print, and the anchoring camera could not see it (2026-09-28); landing would
        restart the controller. A pen within the standoff lifts first; a path that would take it within half the
        standoff of the page is not taken, and the page wait then decides as before."""
        rest = self._rest()
        r = self.kin.revolute
        if float(np.max(np.abs(self.io.measured()[r] - rest[r]))) <= self.REST_RAD:
            return
        if not after_retract:
            self.lift_off("lift before clearing the cameras' view", ledger)
        # the lift ran under the snag guard, so a needle the work held has stopped it; the swing to rest is a travel
        # off the work. On the earlier arm the joints rested ~1 deg off REST against their stops, the tip 4.4 mm off
        # its command: the guard latched there and the run ended (silicone practice, 2026-10-21)
        self.snag_guard(False)

        def make():
            return self._transit(self.io.seed(), rest)

        what = "rest, clearing the cameras' view of the page"
        if after_retract:
            return self._clear_retracted_view(make, rest, what, ledger)

        def high():
            q = self.io.seed()
            target = geometry.tool_down_pose(self.used(), [0.0, 0.0], self.READY_HIGH_M, self.tcp())
            use_5dof = self._tool_allows_free_yaw() and hasattr(self.kin, "jacobian")
            q_hi = (ready.solve_ik_5dof_seeded(self.kin, target, q) if use_5dof
                    else ready.solve_ik_seeded(self.kin, target, q))
            return self._transit(q, q_hi)

        floor = 0.5 * float(self.motion["approach"]["standoff_m"])
        if self.camera is not None and self.lowest_over_page(make()) < floor:
            # from a hold over a skin pinned on a raised holder the joint move to rest swept the pen back over it
            # 4 mm up (2026-10-08) and the arm, refusing, hid the page from the overhead until the run gave up:
            # over the page centre at READY_HIGH_M first, as the ready move goes, then to rest from there
            try:
                up = self.lowest_over_page(high())
            except Exception:   # a leg up that cannot be planned is not taken
                up = -np.inf
            if up < floor:
                self.event(Event.KIND_PAGE, "the move to rest would pass the pen within {:.0f} mm of the page; "
                           "not moving".format(floor * 1e3))
                return
            self.move(high, P.PHASE_TRAVEL, "over the page, high, clearing the cameras' view", ledger)
            if self.lowest_over_page(make()) < floor:
                self.event(Event.KIND_PAGE, "the move to rest from over the page would pass the pen within {:.0f} mm "
                           "of it; holding high".format(floor * 1e3))
                return
        self.move(make, P.PHASE_TRAVEL, what, ledger)

    CLEAR_REST_XY_M = 0.020
    CLEAR_REST_LIFT_M = (0.0, 0.005, 0.015, 0.030, 0.060)
    CLEAR_SWING_MIN_R_M = 0.05   # minimum horizontal radius (m) for a well-defined base-swing azimuth

    def _at_elevated_rest(self, rest: np.ndarray, revolute) -> bool:
        """True when already parked over rest's xy and orientation at or above rest's z (within REST_RAD)."""
        measured = self.io.measured()
        rest_pose = np.array(self.kin.fk(rest), float)
        here = np.array(self.kin.fk(measured), float)
        if float(here[2, 3]) <= float(rest_pose[2, 3]):
            return False
        if float(np.hypot(here[0, 3] - rest_pose[0, 3], here[1, 3] - rest_pose[1, 3])) > self.CLEAR_REST_XY_M:
            return False
        target = np.array(rest_pose, float)
        target[2, 3] = float(here[2, 3])
        try:
            q_here = ready.solve_ik_seeded(self.kin, target, rest)
        except (ValueError, AttributeError):
            return False
        return float(np.max(np.abs(measured[revolute] - q_here[revolute]))) <= self.REST_RAD

    def _at_cleared_retract(self, rest: np.ndarray, revolute) -> bool:
        """True when already parked at an altitude-preserving cleared pose (elevated rest or base swing)."""
        cleared = getattr(self, "_retract_cleared_q", None)
        if cleared is not None:
            measured = self.io.measured()
            if float(np.max(np.abs(measured[revolute] - cleared[revolute]))) <= self.REST_RAD:
                return True
        return self._at_elevated_rest(rest, revolute)

    def _elevated_rest_move(self, rest: np.ndarray, min_z: float):
        """Joint-space sweep to rest raised along +z so the retracted tip stays at or above `min_z`, or (None, 0.0);
        never across IK branches (transit.needs_tuck): that sweep is the base swing's to make (_base_swing_move).
        Falls back to 5-DOF free-yaw elevated rest when the 6-DOF rest yaw fails or is blocked by clearance."""
        rest_pose = np.array(self.kin.fk(rest), float)
        base_z = max(float(rest_pose[2, 3]), min_z)
        q_seed = self.io.seed()
        clearance = getattr(self.io, "clearance", None)
        traj, above = _elevated_rest_try(self, rest, rest_pose, base_z, q_seed, clearance, five_dof=False)
        allow_5dof = ArmExecutor._tool_allows_free_yaw(self) if hasattr(self, "repo") else False
        if traj is not None or not allow_5dof or not hasattr(self.kin, "jacobian"):
            return traj, above
        return _elevated_rest_try(self, rest, rest_pose, base_z, q_seed, clearance, five_dof=True)

    def _base_swing_move(self, rest: np.ndarray):
        """Pure base-joint yaw swing toward rest's azimuth at constant tip height, or (None, 0.0)."""
        base_joints = list(self.kin.arm_model.of_roles("base"))
        if len(base_joints) != 1:
            return None, 0.0
        base = base_joints[0]
        q_seed = np.asarray(self.io.seed(), float)
        rest_tip = np.asarray(self.kin.fk(rest), float)[:3, 3]
        here_tip = np.asarray(self.kin.fk(q_seed), float)[:3, 3]
        r_rest = float(np.hypot(rest_tip[0], rest_tip[1]))
        r_here = float(np.hypot(here_tip[0], here_tip[1]))
        if r_rest < self.CLEAR_SWING_MIN_R_M or r_here < self.CLEAR_SWING_MIN_R_M:
            return None, 0.0
        az_rest = float(np.arctan2(rest_tip[1], rest_tip[0]))
        az_here = float(np.arctan2(here_tip[1], here_tip[0]))
        delta = float(np.angle(np.exp(1j * (az_rest - az_here))))
        if abs(delta) <= self.REST_RAD:
            return None, 0.0
        lo = float(np.asarray(self.kin.lower)[base]) + ready.MARGIN_RAD
        hi = float(np.asarray(self.kin.upper)[base]) - ready.MARGIN_RAD
        clearance = getattr(self.io, "clearance", None)
        for sign in (1.0, -1.0):
            q_swing = q_seed.copy()
            q_swing[base] = float(np.clip(q_seed[base] + sign * delta, lo, hi))
            if abs(q_swing[base] - q_seed[base]) <= self.REST_RAD:
                continue
            end_tip = np.asarray(self.kin.fk(q_swing), float)[:3, 3]
            if abs(float(np.hypot(end_tip[0], end_tip[1])) - r_here) > 5e-3:
                continue   # not a pure rotation about base z
            az_end = float(np.arctan2(end_tip[1], end_tip[0]))
            if abs(float(np.angle(np.exp(1j * (az_rest - az_end))))) >= abs(delta) - self.REST_RAD:
                continue
            traj = ready.pen_up_joint_move(self.kin, self.motion, q_seed, q_swing, self.knot_rate, P.PHASE_TRAVEL)
            if np.min(traj.tip[:, 2] - traj.tip[0, 2]) < -1e-6:
                continue
            if clearance is not None and clearance(self.arm, traj.q) is not None:
                continue
            return traj, float(q_swing[base] - q_seed[base])
        return None, 0.0

    def _clear_retracted_view(self, make, rest: np.ndarray, what: str, ledger) -> None:
        """Sweep to rest (or an altitude-preserving retreat at rest's azimuth) without dipping below the retracted tip."""
        from tatbot_motion import PlanError

        if self._at_cleared_retract(rest, self.kin.revolute):
            return

        cleared: list[np.ndarray | None] = []

        def from_retract():
            traj = make()
            if np.min(traj.tip[:, 2] - traj.tip[0, 2]) >= -1e-6:
                cleared[:] = [None]
                return traj
            elevated, above_m = self._elevated_rest_move(rest, float(traj.tip[0, 2]))
            if elevated is not None:
                cleared[:] = [np.asarray(elevated.q[-1], float)]
                self.event(Event.KIND_PAGE, f"clearing the cameras' view {above_m * 1e3:.0f} mm above rest "
                           "so the retracted tip does not dip")
                return elevated
            swung, swing_rad = self._base_swing_move(rest)
            if swung is not None:
                cleared[:] = [np.asarray(swung.q[-1], float)]
                self.event(Event.KIND_PAGE, f"clearing the cameras' view by swinging the base "
                           f"{np.degrees(swing_rad):+.0f} deg at retracted height so the retracted tip does not dip")
                return swung
            raise PlanError("the move to clear the cameras' view would dip below the retracted tip")

        try:
            self.move(from_retract, P.PHASE_TRAVEL, what, ledger)
        except PlanError as blocked:
            self.event(Event.KIND_PAGE, f"{blocked}; holding high for the cameras")
        else:
            if cleared:
                self._retract_cleared_q = cleared[0]

    def lowest_over_page(self, traj, page=None) -> float:
        """The planned tip's lowest height over the page in use along its normal (m); +inf with no tip."""
        tip = np.asarray(getattr(traj, "tip", ()), float).reshape(-1, 3)
        tip = tip[np.isfinite(tip).all(axis=1)]
        if not len(tip):
            return float("inf")
        surface = self.surface() if page is None else None
        if surface is not None:
            return float(min(surface.height_over(p)[0] for p in tip[::max(1, len(tip) // 200)]))
        page = self.used() if page is None else page
        return float(np.min((tip - page[:3, 3]) @ page[:3, 2]))

    def go_ready(self, ledger=None) -> None:
        """Move in joint space to put the tool over the page centre at the standoff.
        A tip already below the standoff lifts first.

        On a page set up afresh (_approach_high: after a move, and every curved page) it stops at
        READY_HIGH_M instead of descending to the standoff on the overhead's unverified height, while
        recording the standoff's IK branch solved from the reached READY_HIGH_M posture as the page's
        ready reference so later ready moves stay on the same continuous branch.

        A joint-space move keeps its ends clear of the page, not its path: from a locate view (the pen
        15 mm up, the camera tilted 50 deg) to the ready pose it swept the tip 5-12 mm through a page
        placed near the arm base (bench 2026-09-27). A planned tip that comes within half the standoff
        of the page goes up first (a straight lift, then the tool over the page centre at READY_HIGH_M)
        and down from there; a path that still dips is refused before the arm moves."""
        standoff = float(self.motion["approach"]["standoff_m"])
        high = self._approach_high
        target_h = self.READY_HIGH_M if high else standoff
        floor = 0.5 * standoff
        self.lift_off("lift before the ready move", ledger)
        heading = self.pen_heading()
        seed = self._ready_seed()

        def joint_to(height_m):
            target = geometry.tool_down_pose(self.used(), [0.0, 0.0], height_m, heading)

            def make():
                traj = self._transit(self.io.seed(), ready.solve_ik_seeded(self.kin, target, seed))
                low = self.lowest_over_page(traj)
                if low < floor:
                    raise RuntimeError("the ready move would take the pen {:+.1f} mm over the page (under {:.0f} mm); "
                                       "not moving".format(low * 1e3, floor * 1e3))
                return traj
            return make

        try:
            joint_to(target_h)()
        except RuntimeError as dip:
            if high:
                raise
            self.event(Event.KIND_REPLAN, f"{dip}: over the page centre at {self.READY_HIGH_M * 1e3:.0f} mm first")
            self.lift("lift before the ready move", ledger)
            self.move(joint_to(self.READY_HIGH_M), P.PHASE_TRAVEL, "ready, high", ledger)
        self.move(joint_to(target_h), P.PHASE_TRAVEL, "ready, high" if high else "ready", ledger)
        reached = self.io.measured()
        summary = self._ready_branch_summary(reached, target_h)
        self.ready_postures.append(summary)
        self.event(Event.KIND_PAGE, summary)
        q_ref = None
        if high:
            standoff_pose = geometry.tool_down_pose(self.used(), [0.0, 0.0], standoff, heading)
            try:
                q_ref = ready.solve_ik_seeded(self.kin, standoff_pose, reached)
            except ValueError:
                q_ref = ready.solve_ik_seeded(self.kin, standoff_pose, seed)
        self._record_ready(heading, q_ref)

    def _elbow_z_mm(self, q: np.ndarray) -> float | None:
        """Base-frame height (mm) of the arm's elbow joint frame at `q`, or None when kinematics provide no frames."""
        elbows = self.kin.arm_model.of_roles("elbow")
        if not elbows or not hasattr(self.kin, "frame"):
            return None
        try:
            z_mm = float(self.kin.frame(q, self.kin.joint_names[elbows[-1]])[2, 3]) * 1e3
        except Exception:
            return None
        return z_mm if np.isfinite(z_mm) else None

    def _ready_branch_summary(self, q, height_m: float) -> str:
        """One-line console summary of go_ready's reached joint branch and elbow z (mm)."""
        q = np.asarray(q, float)
        indices = list(self.kin.arm_model.of_roles("base", "shoulder", "elbow"))
        if self.kin.arm_model.wrist:
            indices.append(self.kin.arm_model.wrist[-1])
        joints = " ".join(f"j{i + 1}={q[i]:+.2f}" for i in indices)
        elbow_z_mm = self._elbow_z_mm(q)
        elbow = "" if elbow_z_mm is None else f", elbow z {elbow_z_mm:.1f} mm"
        return f"go_ready ({height_m * 1e3:.0f} mm): {joints} rad{elbow}"

    def _record_ready(self, heading, q=None) -> None:
        """The page's ready pose (joints and pen heading), which a resume and every later ready move of this page
        take again; a ready pose BRANCH_RAD off a recorded one is named: it measures and draws on another branch."""
        q = np.asarray(self.io.measured() if q is None else q, float)
        recorded = self._page_ready()
        self.page_record.setdefault("ready", {"q": q.tolist(), "heading": np.asarray(heading, float).tolist()})
        if self._heading_deg is not None:
            self.page_record["ready"].setdefault("yaw_rad", ready.heading_yaw(self.used(), heading))
        if recorded is None:
            return
        off = float(np.max(np.abs(q[self.kin.revolute] - np.asarray(recorded["q"], float)[self.kin.revolute])))
        if off > self.BRANCH_RAD:
            self.event(Event.KIND_PAGE, f"the ready pose is {off:.2f} rad from this page's recorded one: another IK "
                       "branch, whose tip heights differ by millimetres")

    # --- draw ----------------------------------------------------------------------------------
    PREPLAN_DRAIN_S = 300.0  # a curved page's stroke plans take seconds (each point lifted along its own normal): a
                             # numpad dip between strokes ended a run after 1 s (2026-10-08), and a 90 mm stroke's plan on
                             # the forearm outlasted 30 s before two dips (2026-10-21); callers hold pen-up

    def stop_preplan(self):
        if self._preplan is not None:
            self._preplan[1].cancel()
        # A barrier drains earlier untracked work on this executor's single-worker planner.
        try:
            self._planner.submit(lambda: None).result(timeout=self.PREPLAN_DRAIN_S)
        except TimeoutError as exc:
            raise RuntimeError('speculative stroke planning is still running; wait for it to end') from exc
        self._preplan = None

    def prepare_resource(self, resource: dict) -> None:
        """Pen mode, contact heading and machine for one program resource; its tool must be the fitted one."""
        fitted = config.fitted_tool(self.repo, self.arm)
        if resource['tool']['id'] != fitted:
            raise RuntimeError(f"{resource['id']} needs the {resource['tool']['id']} tool, but {fitted} is fitted on "
                               f"the {self.arm}: fit it (`tatbot ros cartridge fit {resource['tool']['id']}`), "
                               "measure its tip, then resume the run")
        self.resource = resource
        self.motion = copy.deepcopy(self.motion)
        self.motion['pen']['mode'], self.tool_id = resource['pen_mode'], fitted
        # a resource may ride at its own fraction of the stroke (a height ladder); else motion.yaml's
        self.motion['pen']['ride']['fraction'] = float(resource.get('ride_fraction', self.ride_base))
        if resource['pen_mode'] == 'hover':   # a rehearsal (ros_program.rehearsal): its own height, the needles clear
            self.motion['pen']['hover'] = {**self.motion['pen'].get('hover', {}),
                                           **({'height_m': float(resource['hover_height_m'])}
                                              if 'hover_height_m' in resource else {})}
            needleless = bool(resource.get('needleless') or resource['tool'].get('needleless'))
            self._hover_clear(fitted, float(self.motion['pen']['hover']['height_m']), needleless=needleless)
        self.prepare_pen({})
        fade = resource['tool'].get('fade_lift_mm')   # the program's, its fading strokes validated against it
        self.pen = dataclasses.replace(self.pen, fade_m=None if fade is None else float(fade) / 1000.0)

    HOVER_CLEAR_M = 0.001   # a hover keeps the tube's end this far over the needles' farthest reach

    def _hover_clear(self, tool_id: str, height_m: float, *, needleless: bool = False) -> None:
        """Refuse a hover lower than a needle cartridge's needles can reach past its tube's end (needle_reach_mm, the
        tube's end the path's reference) plus HOVER_CLEAR_M: with the machine off they rest anywhere in their stroke.
        Needleless passive probes (ultrasound, IPL, laser) bypass the needle-reach check down to 0.5 mm."""
        if needleless:
            if height_m < 0.0005:
                raise RuntimeError(f"needleless hover {height_m * 1e3:.2f} mm is below the 0.5 mm minimum standoff")
            return
        raw = getattr(config.tool_datasheet(self.repo, tool_id), "raw", None) or {}
        reach = raw.get("needle_reach_mm")
        if reach is not None and height_m < float(reach) / 1000.0 + self.HOVER_CLEAR_M:
            raise RuntimeError(f"a hover {height_m * 1e3:.1f} mm over the page would leave {tool_id}'s needles (they reach "
                               f"{float(reach):.1f} mm past its tube) within {self.HOVER_CLEAR_M * 1e3:.0f} mm of the skin: "
                               "rehearse higher (--standoff-mm)")

    def _goal_page(self, program: dict, rows, touch: bool, ledger) -> None:
        """The goal's page: a page.static_run's; else the run's retained page when the overhead reads its sheet unmoved
        (restore_page); else one set up afresh (_new_page), the wrist's search seeded on a fresh run by an earlier run's
        page (_seed_page). A curved page, a resume's too, is set up from fresh
        tracking alone (setup_page): no retained page, no seed (the owner, 2026-11-19: "use fresh recent tracking that
        isn't a long sequence of holds"; a retained page within 6 mm, 5 deg and 3 mm of rise was a second path)."""
        if self._heading_deg is not None:
            self._resumed = None
            self._new_page(program, touch, ledger)
            return
        fresh = self._curved()
        page = self._resumed = None if fresh else self._retained_page(rows)
        if page is None and self._static():
            page = self._resumed = self._static_page()
        elif page is None and not rows and not fresh:
            self._resumed = self._seed_page()
        if page is not None and self.restore_page(page, ledger):
            regauged = self._fresh = self._regauge(program, ledger)   # its first hover's reading on fresh holds or not
            if self.pen is not None:
                self.page_record["pen"] = dataclasses.asdict(self.pen)
            if regauged:
                ledger.append("page", self.arm, page=self.page_record, workspace=self.workspace())
        else:
            self._new_page(program, touch, ledger)

    def draw(self, program: dict, ledger, *, from_op: str = "", touch: bool) -> str:
        """Draw every op not yet done. Returns 'complete'; raises Landed or Cancelled."""
        self._heading_deg = program.get("page", {}).get("heading_deg")
        goal_start = self.clock.utc()
        self._goal_touch = touch
        self._stopped_page = None
        self._aborted_pages.clear()
        ops, rows = program["ops"], ledger.rows()
        self._setup_index = max((i for r in rows if r.get("arm") == self.arm
                                 and isinstance(i := (r.get("page") or {}).get("setup_index"), int)), default=-1)
        start = next((i for i, op in enumerate(ops) if op["id"] == from_op), 0) if from_op else 0
        self.drawn, self.drawn_t, self.drawn_arc = {}, {}, {}
        self.charged, self.rinsed, self.cup_return, self.rinse_keepout = set(), None, None, None
        self._station_fix = None
        tools = {r["id"]: cartridge(r) for r in program["resources"]}
        self.trims = {row.get("cartridge") or tools.get(row["resource"], row["resource"]): float(row["trim_m"])
                      for row in rows if row.get("event") == "pen_trim" and row.get("arm") == self.arm}
        kept = sorted(self.trims.items())   # a resume's, before a --trim-mm a new run starts at
        self.depth_held = {row["cartridge"] for row in rows if row.get("event") == "depth_hold"
                           and row.get("arm") == self.arm and row.get("state") == "taken"}
        self.depth_layers = {row["cartridge"]: (np.asarray(row["layer"]["at_m"], float).reshape(-1, 2),
                                                np.asarray(row["layer"]["lift_m"], float))
                             for row in rows if row.get("arm") == self.arm and row.get("layer")}   # the last of each
        self._start_trims(program, ledger)
        self.trim_end, self._fold, self._rise, self._trim_cap = 0.0, 0.0, 0.0, None
        self.dip_scales, self.inked_m, self.dip_asked, self.op_now = charge.scales(rows, self.arm), 0.0, False, ""
        self._repeats = {}
        self.ride_base = float(self.motion["pen"]["ride"]["fraction"])   # this goal's fresh motion.yaml
        self._snag = None
        self.snag_guard(False)
        res = self._installed(program, rows, start)
        self.prepare_resource(res)
        self.event(Event.KIND_PAGE, f"resource {res['id']}: {res['ink_id']} in "
                   f"{res['tool']['id']}")
        marker = in_cap(self.arm, self.cap_state_dir)
        from tatbot_session import cap

        cap.guard_station(self, [])   # as begin_goal, for a caller that draws without it (sim2, the tests)
        if marker is not None:
            cap.withdraw_after_restart(self, program, marker, ledger)
        cap.prime_station(self, program, ledger)
        self._goal_page(program, rows, touch, ledger)
        if kept:
            self.event(Event.KIND_PEN_TRIM, "trims kept from the run: " + ", ".join(
                f"{res} {trim * 1e3:+.2f} mm" for res, trim in kept))
            self._ease_trims(ledger, "the run resumed")
        if self.dip_scales:
            self.event(Event.KIND_DIP, "dip scales kept from the run: " + ", ".join(
                f"{res} x{scale:.1f}" for res, scale in sorted(self.dip_scales.items())))
        self.ledger = ledger
        self._chain_snap = self._correction = None
        self._start_tracking(program, ledger, goal_start)
        try:
            self._run_ops(program, start, ledger)
        finally:
            self.ledger = None
            if self.dip_asked:
                self.dip_asked = False
                self.event(Event.KIND_DIP, "the numpad's dip was not made before the goal ended; a resumed goal dips "
                           "before its first stroke")
            self.machine_off()
            self.snag_guard(False)
            self._stop_tracking()
        return "complete"

    def _track_lift(self, program: dict, op: dict, ledger) -> None:
        """Stencil tracking's measurement at a stroke's lifted end (none when the next op continues pen-down)."""
        if self.tracker is None or not self.lift_at_end(program, op, ledger.rows(), drawn_m=0.0):   # inked_m has it
            return
        self.require_off("lifted wrist reading")

        def read():
            sent = self.io.active
            if (getattr(sent, "info", {}).get("ends", {}).get("end") == "fly"
                    and self.tracker.lift_reading):
                lift_xy = _FlyingStroke(self, op).wrist_xy(sent.q[-1])
                self.tracker.after_lift(op, lift_xy=lift_xy)
            else:
                self.tracker.after_lift(op)

        self._read_and_stop(program, ledger, op, read)

    def _read_and_stop(self, program: dict, ledger, op: dict, read, ahead: str | None = None) -> None:
        """`read` (the tracker logging what its workers have read: after_lift, log_ready) made, then a skin stop among
        what it logged acted on (_take_skin_stop, `ahead` the stroke about to go down) while the page it was read on is
        still the executor's: that page set up afresh (_reacquire). A failure of `read` is said, never raised: a stop
        known by then is acted on at once, and with none the frames taken before the failure are logged first, each
        waited for (Tracker.finish), and only with no stop among them does it end tracking (started again for an
        inking curved page, whose hovers are its depth reading). A fit that failed ahead of a finished one 31 mm from
        the holds ended tracking with that one unlogged: the closed tracker logged it, and nothing set the page up.
        With a third fit still with its worker between the two, the pen on the skin at a join waited for that one,
        the 31 mm already known (Tracker._far_behind)."""
        failure = why = None
        try:
            read()
        except Exception as error:   # a later failed capture can follow completed moving frames
            failure = error
            why = self._take_skin_stop(ahead=ahead)   # one known already is acted on before any fit is waited for
            if why is None:
                try:
                    self.tracker.finish()
                except Exception as more:   # another reading lost: those that could be logged are
                    self.event(Event.KIND_ERROR, f"track: {more}", op["id"])
        if why := why or self._take_skin_stop(ahead=ahead):
            if failure is not None:
                self.event(Event.KIND_ERROR, f"track: {failure}", op["id"])
            return self._reacquire(program, ledger, why, op["id"])
        if failure is not None:
            self.event(Event.KIND_ERROR, f"track: {failure}; not tracking")
            self._stop_tracking()
            if self._rides_measured():   # its hovers are an inking curved page's depth reading: the camera opened again
                try:
                    self.tracker = track.Tracker.start(self, since=self._track_since, centre=self._drawing(program)[-1])
                except Exception as again:  # noqa: BLE001 - without it each stroke rides by the readings it has
                    self.event(Event.KIND_ERROR, f"track: not started again: {again}")
                if self.tracker is not None:
                    self.event(Event.KIND_PAGE, "track: started again")

    def _correction_row(self) -> dict:
        """The dispatched op's print correction for its `sent` row (none without stencil tracking's correct)."""
        if self._correction is None:
            return {}
        return {"correction_m": [round(float(v), 6) for v in self._correction[0]],
                "correction_max_m": round(self._correction[1], 6),
                "print_from_page": np.round(self._correction[2], 6).tolist()}

    def _stop_tracking(self) -> None:
        tracker, self.tracker = self.tracker, None
        if tracker is not None:
            try:
                tracker.close()
            except Exception as error:   # tracking is a log: it never decides how a draw ends
                self.event(Event.KIND_ERROR, f"track: {error}")

    def _installed(self, program: dict, rows, start: int) -> dict:
        """The resource on the arm now: the last tool change done (or sent, then resumed: the operator made
        it) before the next op; the program's first resource when none was."""
        ops = program["ops"]
        resources = {r["id"]: r for r in program["resources"]}
        nxt = ledger_mod.next_index(ops, rows, self.arm, start)
        limit = len(ops) if nxt is None else nxt + 1
        last = ledger_mod.last_events(rows, self.arm)
        made = ("done", "sent")   # a sent change was the operator's to make, which the resume says they did
        changed = [op for op in ops[:limit] if op["op"] == "tool_change" and last.get(op["id"], {}).get("event")
                   in (made[:1] if _rinses(resources[op["resource_id"]]) else made)]
        return resources[(changed[-1] if changed else ops[0])["resource_id"]]

    def workspace(self) -> dict:
        """The arm's workspace section (fitted tool, calibrated tip, joint offsets) as the ledger has it."""
        return json.loads(json.dumps(config.workspace_arm(self.repo, self.arm), default=str))

    SEED_MAX_AGE_S = 24 * 3600.0   # a seed only aims the search (and its wide aims); 3 h missed a print set up 3.7 h before

    def _seed_page(self) -> dict | None:
        """A fresh run's place to start the wrist's search when the overhead reads no print: the newest earlier run's
        placed page on this node, its print the stack's and its ledger under SEED_MAX_AGE_S old, whatever tool and
        calibration placed it. Only a seed (_last_page, _blind_prior): the page is set up afresh, its field and
        correction measured again; nothing of it is restored. A small print the overhead cannot read (a 2x2 forearm
        piece, 2026-10-21) otherwise leaves a fresh run nothing to aim the wrist at after a restart, and so did a print
        the last cartridge inked: after the chicano TATBOT's black the overhead read 1 of its 17 markers, and the red,
        another cartridge, refused the black's page as a seed (2026-11-10)."""
        if self.run_dir is None:
            return None
        import time

        pattern = self.stack["page"].get("pattern_id")
        for path in sorted(self.run_dir.parent.glob("*/ledger.jsonl"), key=lambda q: q.stat().st_mtime, reverse=True):
            if path.parent == self.run_dir or time.time() - path.stat().st_mtime > self.SEED_MAX_AGE_S:
                continue
            try:
                rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            except (OSError, ValueError):
                continue
            seed = _placed_page(rows, self.arm)
            if seed is not None and seed.get("pattern_id") == pattern and "correction" in seed:
                self.event(Event.KIND_PAGE, f"no page yet: the wrist starts its search where {path.parent.name} last "
                                            "placed this print; the page is set up afresh")
                return seed
        return None

    def _static(self) -> str:
        """stack.yaml page.static_run: the sheet is fixed on its mount, and every fresh run draws on the page
        that run measured, its pose, markers and surface, with no overhead confirming it and no watch moving it."""
        return str(self.stack["page"].get("static_run") or "")

    def _static_page(self) -> dict:
        """The page the static run measured for this arm (_placed_page); refused when that run placed none of the
        stack's print. Its height is gauged again at its own points (_regauge), as a resume's."""
        run = self._static()
        if self.run_dir is None:
            raise RuntimeError(f"page.static_run {run}: a run with no directory has no other run's ledger to read")
        try:
            rows = [json.loads(line) for line in (self.run_dir.parent / run / "ledger.jsonl").read_text().splitlines()
                    if line.strip()]
        except OSError as error:
            raise RuntimeError(f"page.static_run {run}: no ledger ({error})") from error
        page = _placed_page(rows, self.arm)
        if page is None or page.get("pattern_id") != self.stack["page"].get("pattern_id"):
            raise RuntimeError(f"page.static_run {run} placed no page of {self.stack['page'].get('pattern_id')} "
                               f"for {self.arm}")
        self.event(Event.KIND_PAGE, f"a static sheet: the page {run} measured, kept as it was")
        return page

    def _retained_page(self, rows) -> dict | None:
        """The run's last measured page, when the fitted tool and its calibration are unchanged since: a resume
        (after a cartridge swap, a landing) keeps it rather than touching the paper again. The last one the gauge
        holds placed on the print beats a later one they could not: on 2026-10-06 a resume's holds read nothing on a
        half-skin's inked print and the overhead and wrist locate alone put the page 7.7 mm from where the first
        half was drawn, on a sheet the overhead saw unmoved."""
        rows = [row for row in rows if row.get("arm") == self.arm and row.get("event") == "page"]
        if not rows or rows[-1].get("workspace") != self.workspace():
            return None
        return _placed_page([row for row in rows if row.get("workspace") == self.workspace()], self.arm)

    # A retained page is kept while the overhead sees its sheet this near (RETAIN_M, RETAIN_RAD: 3 mm, 2.5 deg until every
    # stop was doubled, 2026-10-20), and risen or sunk RETAIN_RISE_M at most: its old field stays under the
    # strokes, a rise is depth, and a hover whose gauge reads no skin has no other bound.
    RETAIN_M, RETAIN_RAD, RETAIN_RISE_M = 0.006, 0.087, 0.003

    def restore_page(self, page: dict, ledger=None) -> bool:
        """Use a retained page when the overhead still reads its sheet where it was set up (its markers, _mark_moves,
        their slide and rise along the page's normal together; a flat page kept before them: its own pose then, not the
        page located from it) within RETAIN_M and RETAIN_RAD, with the slide it followed from them; False (and the
        caller sets the page up afresh) when it cannot see the sheet or the sheet moved, or a curved page has no markers
        kept. An arm that stopped over the print hides it: the view is cleared and the overhead asked again first."""
        lost = float(self.stack["page"].get("max_lost_s", 5.0))
        setup = np.asarray(page.get("overhead") or (page.get("locate") or {}).get("overhead") or page["camera_at_setup"],
                           float)
        marks = {int(i): np.asarray(c, float) for i, c in (page.get("overhead_marks") or {}).items()}
        carry = None   # (the sheet's move a resume carries the page by, its summary): _retained_move
        if (page.get("holds") or {}).get("used") and page.get("used") is not None:
            self.placed = self._place(np.asarray(page["used"], float), marks)
        if self.stack["page"]["source"] != "fixed" and not self._static():
            if self._curved() and not marks:   # its pose's tilt and height are a plane's over a curved skin
                self.event(Event.KIND_PAGE, "retained page: a curved page kept without the overhead's markers; setting "
                           "the page up again")
                return False
            current = self.node.wait_camera_page(self.arm, timeout=self.PAGE_FIRST_WAIT_S, max_lost_s=lost)
            if current is None or geometry.stale_page(current[1], lost):
                self.clear_view(ledger)   # not page.wait_s when the wrist can place it (setup_page, _last_page)
                wait_s = float(self.stack["page"].get("wait_s", self.PAGE_FIRST_WAIT_S))
                current = self.node.wait_camera_page(self.arm, timeout=self.PAGE_FIRST_WAIT_S if self._last_page(False)
                                                     else wait_s, max_lost_s=lost, should_stop=self.stopping)
            if current is None or geometry.stale_page(current[1], lost):
                self.event(Event.KIND_PAGE, "retained page: no fresh camera pose; setting the page up again")
                return False
            refused, carry = self._retained_move(marks)
            if refused:
                self.event(Event.KIND_PAGE, f"retained page: {refused}; setting the page up again")
                return False
            if not marks and geometry.page_moved(setup, current[0], self.RETAIN_M, self.RETAIN_RAD):   # a flat page
                # kept before its markers were: the overhead's pose at rest, as before
                shift = float(np.linalg.norm(current[0][:3, 3] - setup[:3, 3])) * 1e3
                turn = float(np.degrees(geometry.rotation_angle(setup, current[0])))
                self.event(Event.KIND_PAGE, f"retained page: the overhead sees the sheet {shift:.1f} mm, {turn:.1f} deg "
                           "from where it was set up; setting the page up again")
                return False
        slid = np.asarray(page.get("slid") or np.eye(4), float) if marks else np.eye(4)   # else the watch follows it again
        self.overhead, self.overhead_at, self.slid = np.linalg.inv(slid) @ setup, self.clock.now(), slid
        self._setup_slid = slid.copy()
        self.marked_at = self.overhead_at
        self.page_record = copy.deepcopy(page)
        restored_index = self.page_record.setdefault("setup_index", self._setup_index + 1)
        self._setup_index = max(self._setup_index, restored_index)
        self._hold_fit = None
        self._pen_height()
        if marks:
            self.marks = marks
        else:   # a page kept before its markers were: the overhead's newest readings stand for the sheet it saw unmoved
            self._mark_reference(self.overhead_at)
        self.camera, self.correction = np.asarray(page["camera_at_setup"]), np.asarray(page["correction"])
        self._patches = {}
        if self._curved() and (page.get("surface") or {}).get("field"):
            from tatbot_motion.surface import HeightField

            self.surface_field, self._surface_chart = HeightField.from_dict(page["surface"]["field"]), None
        self._page_fresh()
        self._carry_retained(carry, ledger)
        self.prior_correction = self.correction.copy()
        self.event(Event.KIND_PAGE, "retained the run's measured page: no new touches")
        self.go_ready(ledger)
        return True

    def _retained_move(self, marks: dict) -> tuple[str | None, tuple | None]:
        """(why a resume's retained page is set up again, else None; the move it is carried by, else None) from where
        the overhead reads the sheet's markers: unread, or moved past RETAIN_M (slide and rise together), RETAIN_RAD
        (in-plane turn or out-of-plane tilt) or RETAIN_RISE_M along the page's normal and not carried (_resume_carry).
        A page kept without markers: neither."""
        if not marks:
            return None, None
        moves = self._mark_moves(marks, 0.0)
        moved = _median_move(moves)
        tilt = geometry.tilt_rad(geometry.median_slope(moves)) if len(moves) >= 2 else 0.0
        if moved is not None and not _past(moved, self.RETAIN_M, self.RETAIN_RAD) and abs(
                moved[3]) <= self.RETAIN_RISE_M and tilt <= self.RETAIN_RAD:
            return None, None
        if moved is not None and (carry := self._resume_carry(marks, moved)) is not None:
            return None, (carry, moved)
        tilted = f", tilted {np.degrees(tilt):.1f} deg" if tilt > self.RETAIN_RAD else ""
        return "the overhead does not read its markers where it was set up" + (
            "" if moved is None else f" ({moved[0] * 1e3:.1f} mm, {np.degrees(abs(moved[1])):.1f} deg, "
            f"{moved[3] * 1e3:+.1f} mm along the page's normal{tilted} from them)"), None

    def _resume_carry(self, marks: dict, moved) -> tuple | None:
        """Return the in-plane move, rise, first reading time and list of moves for a qualifying resume carry.
        The flat page's marker check requested a carry. The combined slide and rise and the turn must fit
        _retrack_limits (50 mm and 0.35 rad, about 20°, for ordinary inking in the shipped configuration).
        Marker bend must be within page.track.retrack_bend_m (10 mm, falling back to the watch's bend limit).
        _carry_retained applies the move to the retained flat page. Its first hover must confirm the carry. Return None
        outside the limits, with fewer than three readings, or without correcting hover stops for confirmation. A forearm put back 30 mm and 22 mm lower was set up afresh at a
        resume, minutes of holding still (2026-11-18), where a mid-draw move of the same print then re-tracked in ~20 s."""
        track = self.stack["page"].get("track") or {}
        limit, most = self._retrack_limits()
        if not limit or track.get("mode") != "correct" or not track.get("hover_stop") or moved[2] < 3:
            return None
        timed = self._timed_moves(0.0, marks)[-self.WATCH_POSES:]
        median = geometry.median_move([m for _, m in timed])
        if median is None or not timed:
            return None
        move, rise, bend = median
        if float(np.hypot(moved[0], moved[3])) > limit or abs(moved[1]) > most or bend > self._retrack_bend():
            return None
        return move, rise, timed[0][0], [m for _, m in timed]

    def _carry_retained(self, carry, ledger) -> None:
        """The retained page and its field carried by the sheet's move (_retained_move: none, nothing), from the page
        set up (its follows out), the watch reading from where the sheet stands now, and the next hover's reading to
        confirm it (_retrack_unread) before a stroke goes down."""
        if carry is None:
            self._retracked, self._carry_unread, self._carry_located = None, False, False
            return
        (move, rise, since, moves), moved = carry
        frame = np.linalg.inv(self.slid) @ self.camera @ self.correction
        carried = frame @ curved.in_plane(move) @ self._carry_lift(moves, rise)
        self.overhead = carried @ np.linalg.inv(frame) @ self.overhead
        self.correction, self.slid = np.linalg.inv(self.camera) @ carried, np.eye(4)
        self.overhead_at = self.clock.now()
        self._mark_reference(since)
        self._retracked, self._carry_unread, self._carry_located = "resume", self.motion["pen"]["mode"] == "hover", False
        self.page_record.update(used=self.used().tolist(), correction=self.correction.tolist(),
                                overhead=self.page_overhead().tolist(), slid=self.slid.tolist())
        self.page_record.setdefault("retracked", []).append({"t": self.clock.utc(), "move": move.tolist(),
                                                             "rise_m": rise, "why": "resume"})
        if ledger is not None:
            ledger.append("page", self.arm, page=self.page_record, workspace=self.workspace())
        self.event(Event.KIND_PAGE, f"retained page: carried by its markers' move ({moved[0] * 1e3:.1f} mm, "
                   f"{np.degrees(abs(moved[1])):.1f} deg, {rise * 1e3:+.1f} mm along its normal), its skin's shape "
                   "with it; the first hover's reading confirms it")

    def _regauge(self, program: dict, ledger) -> bool:
        """A resumed run keeps its page's place on the print and, with the wrist gauge in use, measures the paper's
        height again at the same points (no contact, ~70 s): the arm's tip height drifted ~2 mm over an hour on
        2026-10-03, more than that day's pen's ~0.8 mm band of solid lines, and a cartridge swap takes minutes. The
        retained height stays when the gauge's points make no plane. True when the height was measured again. A curved
        page makes no holds here: its strokes' own measure it (_stroke_hold)."""
        if not self._gauge_ready() or self._curved():
            return False
        record, old = self.page_record, self.used()
        retained = {key: record.get(key) for key in ("touches", "gauge", "height")}
        record["touches"], record["gauge"] = [], []
        self._patches, self._hold_low, self._provisional, self._start, self._marks_seen = {}, 0.0, None, None, []
        self._over_skin = []   # the locate's depth is the skin as it lay then
        prior = self.camera @ self.prior_correction   # the retained page: its place on the print, the holds' seed
        contacts = self.page_touches(self._touch_layout(program), ledger, known=True)
        cfg = self.stack["page"].get("height") or {}
        plane = self._gauge_plane(contacts, self.camera[:3, 2], cfg) if len(contacts) >= 3 else None
        if plane is None:
            record.update(retained)
            self.event(Event.KIND_PAGE, "resumed page: the wrist gauge made no plane; the retained height kept")
            return False
        # the place stays the retained page's: on 2026-10-16 a resume's holds read the faint print 5.9 mm off the place
        # the first set-up's holds had already moved the page to, moved it again, and the drawing landed 10 mm left
        placement = self._hold_page(geometry.touched_page(self.camera, *plane), prior, keep_prior=True, shift=False)
        touched = placement.install(self)
        self.correction = self.prior_correction = np.linalg.inv(self.camera) @ touched
        record.update(plane=[*plane[0].tolist(), plane[1]], touched=touched.tolist(), used=self.used().tolist(),
                      correction=self.correction.tolist(), retained_height=retained["height"])
        moved = float((self.used()[:3, 3] - old[:3, 3]) @ old[:3, 2])
        self.event(Event.KIND_PAGE, f"resumed page: the wrist gauge puts the paper {moved * 1e3:+.2f} mm from the "
                   "retained height at the page's centre")
        self._settle()
        return True

    def tool_change(self, program: dict, index: int, ledger) -> None:
        """Done at once when the resource is already on the arm (or the run starts with it, or it is the same tool and
        ink: another ride height). A resource activated by a rinse rinses the cartridge in its cap of water and goes
        on, the run's first too when the program says rinse_first (`tatbot ros draw --rinse-first`). Otherwise the arm lands for the operator to fit it; a resumed run whose next op is this sent change takes
        it as made (a sent rinse rinses again)."""
        if self.resource is None:
            raise RuntimeError("no resource installed on the arm")
        op = program["ops"][index]
        resource = next(r for r in program["resources"] if r["id"] == op["resource_id"])
        same = (resource["tool"]["id"], resource["ink_id"]) == (self.resource["tool"]["id"], self.resource["ink_id"])
        rinse = _rinses(resource)
        first = bool(op.get("initial") and program.get("rinse_first") and rinse)
        if not first and (op.get("initial") or same
                          or (not rinse and ledger_mod.op_status(ledger.rows(), self.arm, op["id"]) == "sent")):
            if resource["id"] != self.resource["id"]:
                self.machine_off()
                self.prepare_resource(resource)
            ledger.append("done", self.arm, op=op["id"], index=index, resource=resource["id"])
            self.event(Event.KIND_OP_DONE, f"resource {resource['id']}: {resource['ink_id']}", op["id"])
            return
        self.stop_preplan()
        self.machine_off()
        ledger.append("sent", self.arm, op=op["id"], index=index, resource=resource["id"])
        if rinse:
            self.rinse(resource, op["id"], index, ledger, onward=self._dips_next(program, index))
            self.prepare_resource(resource)
            self.rinsed = resource["id"]
            ledger.append("done", self.arm, op=op["id"], index=index, resource=resource["id"])
            self.event(Event.KIND_OP_DONE, f"resource {resource['id']}: {resource['ink_id']}, rinsed", op["id"])
            return
        run_name = self.run_dir.name if self.run_dir else ""
        wipe = "wipe the print, then " if op.get("wipe") else ""   # tatbot_ink.order: a lighter ink over a darker
        text = (f"{wipe}fit {resource['ink_id']} ({resource['tool']['id']}, resource {resource['id']}) on the {self.arm} arm, "
                f"then resume: tatbot ros draw <program> --resume {run_name}")
        self.event(Event.KIND_PAUSE, text, op["id"])
        self.land(text)

    def _dips_next(self, program: dict, index: int) -> bool:
        """The tool change at `index` is followed at once by its resource's dip, with nothing to do at the page
        between them: the rinse then ends over its cup and that dip leaves from there. A substrate with a depth hold
        goes back to the page, where the hold is taken before the needles are inked."""
        ops, hold = program["ops"], self.motion["pen"]["trim"].get("hold")
        nxt = ops[index + 1] if index + 1 < len(ops) else {}
        return (nxt.get("op") == "dip" and nxt.get("resource_id") == ops[index]["resource_id"]
                and nxt.get("reason") != "replenish"
                and not (hold and program.get("substrate") in hold["substrates"]))

    def rinse(self, resource: dict, op_id: str, index: int, ledger, *, onward: bool = False) -> None:
        """The cartridge's last ink rinsed out before `resource` takes its own: one dip into the activation's cap of
        water with its rinse dwell, the machine running, then its drain over the cup (every rinse has one); an
        interrupted one withdraws and rinses again. With `onward` it ends over the cup and the ink's first dip goes
        on from there, never back over the skin. That dip holds the activation's first_dip_dwell_s, when it has one
        (`dip`)."""
        from tatbot_session import cap

        act = resource["activation"]
        water = {**resource, "slot": act["slot"], "ink_id": act["ink_id"],   # the rinse's own drain, never the ink dip's
                 "dip": {**resource["dip"], "dwell_s": act["dwell_s"], "above_ink_m": act["above_ink_m"],
                         **rinse_drain(act)}}
        first = f"; its first dip holds {act['first_dip_dwell_s']:g} s" if act.get("first_dip_dwell_s") else ""
        last = "the cartridge" if resource["id"] == self.resource["id"] else f"{self.resource['ink_id']} out"
        self.event(Event.KIND_PAGE, f"rinsing {last} in {act['slot']} ({act['ink_id']}, "
                   f"{act['dwell_s']:g} s) before {resource['ink_id']}{first}", op_id)
        self.dipping = True
        try:
            while not cap.dip(self, water, op_id, index, ledger, onward=onward):
                pass
        finally:
            self.dipping = False

    def dip(self, op_id: str, index: int, ledger) -> None:
        """A palette dip for the resource on the arm; an interrupted one withdraws and dips again (continue) or
        lands. It charges the cartridge afresh and answers a numpad dip asked before it began. The first dip after a
        rinse holds the rinse's first_dip_dwell_s, so the rinsed cartridge takes up its new colour."""
        from tatbot_session import cap

        if self.resource is None:
            raise RuntimeError("no resource installed on the arm")
        resource = self.resource
        first = (resource.get("activation") or {}).get("first_dip_dwell_s") if self.rinsed == resource["id"] else None
        if first:
            resource = {**resource, "dip": {**resource["dip"], "dwell_s": first}}
        self.dipping = True
        try:
            while not cap.dip(self, resource, op_id, index, ledger):
                pass
            self.rinsed = None
            with self._lock:
                asked, self.dip_asked = self.dip_asked, False
        finally:
            self.dipping = False
        self.charged.add(self.resource["id"])
        self.inked_m = 0.0
        if asked:
            self.event(Event.KIND_DIP, "the numpad's dip made", op_id)

    def _budget(self) -> float | None:
        """The line a dip draws now, while the operator's dip scale governs the cartridge on the arm: once + or - was
        pressed for it in the run. None before (its dips are the program's), and for a cartridge that takes none."""
        res = self.resource
        return None if res is None or res["id"] not in self.dip_scales else charge.budget_m(res, self.dip_scale())

    def _dip_first(self, ops: list[dict], index: int, from_arc: float = 0.0) -> str | None:
        """Why the stroke at `index` dips before it goes on from from_arc, or None (charge.py)."""
        res = self.resource
        if res.get("dip") is None:
            return None
        if res["id"] not in self.charged:
            return "no dip yet in this goal: dipping before the stroke"
        if self.dip_asked:
            return "the numpad's dip"
        budget, need = self._budget(), charge.need_m(ops, index, from_arc)
        if budget is None or not charge.dip_first(self.inked_m, need, budget):
            return None
        return (f"{self.inked_m * 1e3:.0f} of the {budget * 1e3:.0f} mm a dip draws are drawn and the next "
                f"{need * 1e3:.0f} mm do not fit: dipping first")

    def _dip_before(self, op: dict, index: int, ledger, why: str) -> None:
        """A dip the program does not hold, before a stroke: the pen off the page first, as a stroke's own end
        lifts it before a dip op."""
        self.event(Event.KIND_OP_SENT, why, op["id"])
        self.machine_off()
        self.lift_off(f"{op['id']} lift before the dip", ledger)
        self.dip(op["id"], index, ledger)

    def dip_op(self, ops: list[dict], index: int, ledger) -> None:
        """A program's dip op: dipped, or skipped when the charge covers it (_covered)."""
        op = ops[index]
        skip = self._covered(ops, index)
        if skip:
            ledger.append("skipped", self.arm, op=op["id"], index=index, reason=skip)
            self.event(Event.KIND_DIP, f"skipped: {skip}", op["id"])
            return
        ledger.append("sent", self.arm, op=op["id"], index=index)
        self.dip(op["id"], index, ledger)
        ledger.append("done", self.arm, op=op["id"], index=index)

    def _covered(self, ops: list[dict], index: int) -> str | None:
        """Why the compiled dip at `index` is skipped, or None: a replenishing one, in a goal that has dipped, whose
        line the charge left still covers (a numpad dip since, or a longer scale)."""
        res, nxt, budget = self.resource, index + 1, self._budget()
        if ops[index].get("reason") != "replenish" or budget is None or res["id"] not in self.charged or self.dip_asked:
            return None
        need = charge.need_m(ops, nxt) if nxt < len(ops) and ops[nxt]["op"] == "stroke" else 0.0
        if not charge.covered(self.inked_m, need, budget):
            return None
        return (f"{self.inked_m * 1e3:.0f} of the {budget * 1e3:.0f} mm a dip draws are drawn and the next "
                f"{need * 1e3:.0f} mm fit")

    def _run_ops(self, program: dict, start: int, ledger) -> None:
        ops = program["ops"]
        rows = ledger.rows()
        index = ledger_mod.next_index(ops, rows, self.arm, start)
        while index is not None:
            if self.resource is None:
                raise RuntimeError("no resource installed on the arm")
            res = self.resource
            op = ops[index]
            self.op_now = op["id"]
            self.feedback(phase=P.PHASE_PLAN, op_id=op["id"], index=index)
            if op["op"] == "tool_change":
                self.tool_change(program, index, ledger)
            elif op["resource_id"] != res["id"]:
                raise RuntimeError(f"op {op['id']} draws with {op['resource_id']}, but {res['id']} is on the "
                                   "arm: its tool change was skipped (--from-op)")
            elif op["op"] == "dip":
                self._depth_first(program, index + 1, ledger)   # before the dip inks the needles
                self.dip_op(ops, index, ledger)
            elif ledger_mod.op_status(rows, self.arm, op["id"]) == "sent":
                self.event(Event.KIND_UNCERTAIN, "left `sent` by a crash: decide redraw or skip", op["id"])
                decision = self.wait_decision("uncertain", op["id"], index, ledger)
                if decision == rules.LAND:
                    self.land()
                if decision == rules.SKIP:
                    ledger.append("skipped", self.arm, op=op["id"], index=index)
                else:
                    ledger.append("aborted", self.arm, op=op["id"], index=index, arc_m=0.0, reason="redraw")
            else:
                self._depth_first(program, index, ledger)
                why = self._dip_first(ops, index, ledger_mod.resume_arc(rows, self.arm, op["id"]))
                if why:
                    self._dip_before(op, index, ledger, why)
                self.stroke(program, index, ledger)
            rows = ledger.rows()
            index = ledger_mod.next_index(ops, rows, self.arm, start)

    def lift_at_end(self, program: dict, op: dict, rows, drawn_m: float | None = None) -> bool:
        """Stay down only for the immediate, unstarted continuation; never across a pause or skip, nor a dip the
        charge makes before it once op has drawn drawn_m more (all of it by default; _dips_before)."""
        ops = program["ops"]
        index = next(i for i, item in enumerate(ops) if item["id"] == op["id"])
        if index + 1 == len(ops):
            return True
        following = ops[index + 1]
        return not (following["op"] == "stroke" and following.get("continues")
                    and ledger_mod.op_status(rows, self.arm, following["id"]) is None) or self._dips_before(
            ops, index + 1, charge.contact_m(op) if drawn_m is None else drawn_m)

    # Whether the charge dips before the stroke at `nxt` once drawn_m more is drawn (charge.dip_first, _dip_first's).
    # A chain the operator's dip scale left longer than a dip's line dipped between its sections from the first's end
    # pen-down: on 2026-10-20's tattoo its pre-plan held the dip 30 s and ended the run, and the next one's 20 mm lift off
    # the skin could not be planned and ended it with the needle resting in the skin. Such a stroke lifts at its end as
    # any stroke does, and the next is not pre-planned (the dip moves the arm away from where it would start).
    def _dips_before(self, ops: list[dict], nxt: int, drawn_m: float) -> bool:
        res, budget = self.resource, self._budget()
        if res is None or res.get("dip") is None or budget is None or nxt >= len(ops) or ops[nxt].get("op") != "stroke":
            return False
        return charge.dip_first(self.inked_m + drawn_m, charge.need_m(ops, nxt), budget)

    def plan(self, program: dict, op: dict, from_arc: float, pen_down: bool, seed: np.ndarray,
             *, lift_at_end: bool = True, snap=None, pen=None):
        from tatbot_motion import plan_op

        op, design = _tracked_path(op, snap)
        flying = self._flying(program)
        motion = flying.pop("motion", self.motion)
        return timing.plan(self, op, snap, lambda: self.knots(plan_op(op, base_from_page=self.used(), q_seed=seed, kin=self.kin,
                                  motion=motion,
                                  speed_m_s=float(program.get("draw_speed_m_s", 0.0035)), from_arc_m=from_arc,
                                  pen_down_at_start=pen_down, lift_at_end=lift_at_end,
                                  pen=self._ride_pen() if pen is None else pen, **design, **self._on_surface(op), **self._stroke_heading(), **flying)))

    def _flying(self, program: dict | None = None) -> dict:
        """plan_op's keywords for stroke ends drawn moving: the motion with draw.ends: fly, the print's clear area
        their runs stay inside, and the arm's clearance (the collision guard a goal is refused by when sent), so a
        flying plan it would refuse is planned with stopping ends instead. The run's ends are its program's
        draw_ends (`tatbot ros draw --ends`), else motion.yaml draw.ends. Nothing with stopping ends: today's call."""
        draw = self.motion.get("draw") or {}
        ends = (program or {}).get("draw_ends") or draw.get("ends", "stop")
        if ends != "fly":
            return {"motion": {**self.motion, "draw": {**draw, "ends": ends}}} if draw.get("ends", "stop") != ends else {}
        from tatbot_motion import PlanError

        clearance = getattr(self.io, "clearance", None)

        def check(rows):
            why = clearance(self.arm, rows) if clearance is not None else None
            if why:
                raise PlanError(why)

        return {"motion": {**self.motion, "draw": {**draw, "ends": ends}}, "clear_m": self.stack["page"]["clear_m"],
                "check": check}

    @staticmethod
    def _ends_text(traj) -> str:
        """What a planned stroke's ends do, for its op_sent line; nothing with stopping ends (draw.ends: stop)."""
        ends = traj.info.get("ends")
        if not ends:
            return ""
        return f"; ends {ends['start']}/{ends['end']}" + "".join(f" ({why})" for why in ends["why"])

    def preplan(self, program: dict, index: int, seed: np.ndarray, rows) -> None:
        """Plan the next stroke while the current one runs, seeded at the current plan's end."""
        ops = program["ops"]
        nxt = ledger_mod.next_index(ops, rows, self.arm, index + 1)
        drawn = max(0.0, charge.contact_m(ops[index]) - self._arc_now)   # the running stroke's line still to draw
        if (nxt is None or ops[nxt]["op"] != "stroke" or ledger_mod.op_status(rows, self.arm, ops[nxt]["id"])
                or self._dips_before(ops, nxt, drawn)):
            self._preplan = None
            return
        op = ops[nxt]
        lift = self.lift_at_end(program, op, rows, drawn_m=drawn + charge.contact_m(op))
        snap = self._snap(op)
        hover = self._hover_on() and not op.get("continues")
        pen = self._ride_pen()   # at the running plan's own ride, where its end is: dispatch_plan folds in the next's
        if pen is not None and self._fold:
            pen = dataclasses.replace(pen, height_m=pen.height_m - self._fold)
        self._preplan_ridden = self._ridden_for(op)   # a continuation riding its chain's skin is pre-planned on it
        self._preplan_warp = getattr(self, "_constellation_warp", None)
        self._preplan = (op["id"], self._planner.submit(self._preplanned, program, op, seed, lift, snap, hover, pen), lift,
                         snap, pen)

    def _preplanned(self, program: dict, op: dict, seed: np.ndarray, lift: bool, snap, hover: bool, pen=None):
        """The pre-plan's work: (stencil tracking's hover travel or None, the stroke from its end or from seed)."""
        travel = self.plan_hover(op, seed, snap) if hover else None
        start = seed if travel is None else np.asarray(travel.q[-1])
        return travel, self.plan(program, op, 0.0, bool(op.get("continues")), start, lift_at_end=lift, snap=snap, pen=pen)

    def _snap(self, op: dict):
        """The correction field an op is planned with: its chain's for a pen-down continuation, else the newest;
        None unless stencil tracking corrects."""
        if self.tracker is None or not self.tracker.correcting:
            return None
        return self._chain_snap if op.get("continues") and self._chain_snap is not None else self.tracker.snapshot()

    def _same_field(self, op: dict, planned, fresh) -> bool:
        """Whether a pre-plan's field still holds: its correction of this op within track.replan_m of the newest."""
        if planned is fresh:
            return True
        if planned is None or fresh is None:
            return False
        moved = float(np.max(np.linalg.norm(planned.corrected(op)[1] - fresh.corrected(op)[1], axis=1)))
        if moved <= float((self.stack["page"].get("track") or {}).get("replan_m", 0.001)):
            return True
        self.event(Event.KIND_REPLAN, f"the print's correction moved {moved * 1e3:.2f} mm since the pre-plan", op["id"])
        return False

    def _use_snap(self, op: dict, snap) -> None:
        self._chain_snap = snap
        if snap is None:
            self._correction = None
            return
        corr = snap.corrected(op)[1]
        mean, largest = corr.mean(axis=0), float(np.linalg.norm(corr, axis=1).max())
        self._correction = (mean, largest, _print_from_page(snap, np.asarray(op["points_m"], float).mean(axis=0)))
        self.event(Event.KIND_PAGE, f"track: {op['id']} corrected {mean[0] * 1e3:+.2f} {mean[1] * 1e3:+.2f} mm "
                   f"(largest {largest * 1e3:.2f} mm, {len(snap.samples)} samples)", op["id"])

    def dispatch_plan(self, program: dict, op: dict, from_arc: float, rows=()):
        """(plan, sent): the plan to send now and it with the pen trim. The pre-plan if it matches and, trimmed from
        the trim the last goal ended at (and sent by its ride's change: _ride_fold), has not drifted from the measured
        pose (motion.yaml dispatch_drift), else a fresh plan from the measured joints, trimmed from 0. plan_op joins
        the path pen-down when the tip already sits on it (a `continues` segment, a resumed stroke) and lifts and
        re-approaches otherwise."""
        from tatbot_motion import dispatch_drift

        pen_down = bool(op.get("continues")) or from_arc > 0
        lift = self.lift_at_end(program, op, rows, drawn_m=charge.contact_m(op) - from_arc)
        snap = self._snap(op)
        pre, self._preplan, self._fold, self._rise = self._preplan, None, 0.0, 0.0
        self._planned_on = {k: v for k, v in self._planned_on.items() if k == op["id"]}
        if (pre is not None and pre[0] == op["id"] and pre[2] == lift and from_arc <= 0
                and (fold := self._ride_fold(pre[4])) is not None and self._same_field(op, pre[3], snap)
                and self._preplan_ridden is self._ridden_for(op)   # its skin's profile, read at its hover
                and (rise := self._same_surface(op, fold)) is not None):
            try:
                traj = pre[1].result()[1]
            except Exception as exc:  # noqa: BLE001 - a failed pre-plan is planned again below
                self.event(Event.KIND_REPLAN, f"pre-plan failed: {exc}", op["id"])
                traj = None
            if traj is not None:
                self._fold, self._rise = fold, rise
                sent = self.trimmed(traj, self.trim_end)
                drift = dispatch_drift(sent, self.io.measured(), self.kin, self.motion)
                if drift["ok"] and self._folded(traj, sent, op["id"]):
                    self._use_snap(op, pre[3])
                    return traj, sent
                if not drift["ok"]:
                    self.event(Event.KIND_REPLAN, "drift at dispatch: {:.1f} mrad, {:.2f} mm".format(
                        drift["joint_rad"] * 1000, drift["tip_m"] * 1000), op["id"])
        self._fold = self._rise = 0.0
        traj = self.plan(program, op, from_arc, pen_down, self.io.seed(), lift_at_end=lift, snap=snap)
        self._use_snap(op, snap)
        self._rise = self._bounded_rise(self._risen(op))   # a continuation planned on its chain's surface, since risen
        return traj, self.trimmed(traj, 0.0)

    # A surface source (ports.SurfaceSource) hands each plan the skin as its cameras then read it, and a pre-plan is
    # made while the stroke before it draws: in the simulator's tracked runs a stroke started 6 to 9 s after its
    # surface, and missed a moving skin by its move in that time though the estimate was right to 0.05 mm when taken.
    # At dispatch the newest surface is read again over the stroke's points. Its mean rise along the planned normals
    # is sent with the pre-plan by the trim, as the ride's fold is (not held to _folded's approach: a continuation
    # joins pen-down already following its chain's skin, and the goal follows it in the skin anyway), and a
    # skin that changed shape past page.surface.source_replan_m is planned again. That alone left most of the miss:
    # a stroke's goal is its travel, its descent and then its line, 5 to 8 s of approach before a second of drawing.
    # So through the goal, up to its last drawn knot, the rise at the stroke's start and then under the pen is read
    # every FOLLOW_EVERY_S and eased in by the trim's retarget. page.surface.source_follow: goal does both,
    # dispatch the first alone, off neither (a plan keeps the surface it was made on).
    def _risen(self, op: dict, uv=None) -> np.ndarray | None:
        """How far (+: up its planned normals) the surface source's newest skin stands from the one `op` was planned
        on, at print points uv (the op's own by default); None without a source or a plan of the op on it."""
        source = getattr(self, "surface_source", None)
        planned = self._planned_on.get(op.get("id")) if source is not None else None
        if planned is None or curved.config(self.stack)["source_follow"] == "off":
            return None
        uv = np.asarray(op["points_m"], float)[:, :2] if uv is None else np.atleast_2d(uv)
        was, normal = planned.lift(uv)
        return np.einsum("ij,ij->i", source.snapshot().lift(uv)[0] - was, normal)

    def _bounded_rise(self, risen) -> float:
        """The mean of `risen` as the trim can send it with the cartridge's trim and the ride's fold: within the
        trim's limit."""
        if risen is None:
            return 0.0
        limit, used = float(self.motion["pen"]["trim"]["limit_m"]), self.trim_in_use() + self._fold
        return float(np.clip(used + float(np.mean(risen)), -limit, limit)) - used

    def _constellation_surface_points(self, warp, uv: np.ndarray, used: np.ndarray) -> np.ndarray:
        base = self._constellation_oop_frame(warp, used) if (warp is not None and warp.locked) else used
        pts_rigid = (base @ np.c_[uv, np.zeros(len(uv)), np.ones(len(uv))].T)[:3].T
        if warp is None or not warp.locked or warp._alpha is None:
            return pts_rigid
        nrms = np.broadcast_to(base[:3, 2], pts_rigid.shape).copy()
        pts_live, _ = warp.apply_nonrigid_over_rigid(pts_rigid, nrms)
        return pts_live

    def _warp_changed_m(self, pre_warp, cur_warp, op: dict) -> float:
        if pre_warp is cur_warp:
            return 0.0
        if pre_warp is not None and cur_warp is None:
            return float("inf")
        if pre_warp is None and cur_warp is not None and not cur_warp.locked:
            return 0.0
        uv = np.asarray(op["points_m"], float)[:, :2]
        used = self.used()
        p_pre = self._constellation_surface_points(pre_warp, uv, used)
        p_cur = self._constellation_surface_points(cur_warp, uv, used)
        return float(np.max(np.linalg.norm(p_cur - p_pre, axis=1)))

    def _same_surface(self, op: dict, fold: float) -> float | None:
        """The rise a pre-plan is sent by (0.0 without a surface source), or None when its surface changed shape
        past page.surface.source_replan_m since, or the rise with `fold` passes the trim's limit: planned again."""
        replan_m = float(curved.config(self.stack)["source_replan_m"])
        warp_moved = self._warp_changed_m(getattr(self, "_preplan_warp", None),
                                          getattr(self, "_constellation_warp", None), op)
        if warp_moved > replan_m:
            self.event(Event.KIND_REPLAN, "the constellation warp changed since the pre-plan", op["id"])
            return None
        risen = self._risen(op)
        if risen is None:
            return 0.0
        mean, limit = float(risen.mean()), float(self.motion["pen"]["trim"]["limit_m"])
        bent = float(np.abs(risen - mean).max())
        if bent > replan_m or abs(self.trim_in_use() + fold + mean) > limit:
            self.event(Event.KIND_REPLAN, f"the skin rose {mean * 1e3:+.2f} mm and changed shape by {bent * 1e3:.2f} mm "
                       "since the pre-plan", op["id"])
            return None
        if abs(mean) >= self.FOLLOW_STEP_M:
            self.event(Event.KIND_PAGE, f"its pre-plan sent {mean * 1e3:+.2f} mm by its skin's rise since", op["id"])
        return mean

    def _follow_surface(self, op: dict, arc_m: float) -> None:
        """The running stroke goal's rise (the trim's retarget eases it in) from the surface source's skin now at the
        stroke's point arc_m along it; a change under FOLLOW_STEP_M is left."""
        if curved.config(self.stack)["source_follow"] != "goal":
            return
        rise = self._bounded_rise(self._risen(op, track.point_at(op, arc_m)))
        if abs(rise - self._rise) >= self.FOLLOW_STEP_M:
            self._rise = rise

    FOLLOW_STEP_M = 0.00005   # the estimate's own scatter stroke to stroke on a still skin (0.05 mm)
    FOLLOW_EVERY_S = 0.2      # the wrist cameras' frame period in the tracked runs; a trim change eases in 0.2 s at least

    # A stroke's ride is set at its own hover, after its pre-plan was made at the ride before (preplan), and planning
    # it again at dispatch held the needles over the skin with the machine on 2-6 s (median 3.5) at 8 drift re-plans
    # on 2026-10-20; rides differed on 67 of that tattoo's 112 stroke pairs. The pre-plan is sent by the difference
    # instead, eased in along each knot's depth axis (the skin's normal, along which the ride lifts) as the trim is:
    # within the trim's limit, and eased in before the plan's tip comes FOLD_CLEAR_M more than any lift over its first
    # pen-down point (a riding tube rides past its needles' reach, and a gauge reads skin ~1 mm low), else planned again.
    FOLD_CLEAR_M = 0.003

    def _ride_fold(self, planned) -> float | None:
        """How much higher (+) than `planned` (a pre-plan's pen) the stroke's own ride sends it; None when the pens
        differ otherwise, or with the trim it would pass the trim's limit."""
        ride = self._ride_pen()
        if planned == ride:
            return 0.0
        if planned is None or ride is None or dataclasses.replace(planned, height_m=ride.height_m) != ride:
            return None
        fold = ride.height_m - planned.height_m
        return fold if abs(self.trim_in_use() + fold) <= float(self.motion["pen"]["trim"]["limit_m"]) + 1e-9 else None

    def _folded(self, traj, sent, op_id: str) -> bool:
        """Whether the ride's fold (_ride_fold) in `sent` has eased in before the needles may reach the skin; said."""
        if not self._fold:
            return True
        down = np.flatnonzero(np.asarray(traj.phase) == P.PHASE_DRAW)
        k = int(down[0]) if len(down) else len(traj.t) - 1
        over = (np.asarray(traj.tip[: k + 1]) - traj.tip[k]) @ np.asarray(traj.axis[k])
        near = float(traj.t[int(np.argmax(over <= max(self._fold, 0.0) + self.FOLD_CLEAR_M))])
        ok = (settled := sent.info["trim"].settled_s()) <= near
        self.event(Event.KIND_PAGE if ok else Event.KIND_REPLAN, f"its pre-plan sent {self._fold * 1e3:+.2f} mm by the "
                   f"ride, eased in by {settled:.1f} s of the {near:.1f} s before its needles near the skin"
                   + ("" if ok else ": planned again"), op_id)
        return ok

    # --- touch (the Touch action) --------------------------------------------------------------
    def touch_single(self, start: np.ndarray, direction: np.ndarray, max_travel_m: float, speed_m_s: float,
                     guard: int = names.GUARD_TIP_LAG, prior_distance_m: float = 0.0) -> dict:
        """One guarded touch from `start` along `direction` (plan_touch travels there first). Returns tripped,
        the contact tcp 4x4 (FK of the trip joints, else of the joints at the end), q, and the phase, travel
        and speed. A probe touch (GUARD_PROBE) needs the expected contact, prior_distance_m along direction:
        its travel past it is capped (tatbot_motion.probe_travel_m), so reaching the cap untriggered is a
        missing trigger, not a fault. After a trigger, or at the cap, it backs out the way it came, and the probe
        must then read released."""
        from tatbot_motion import plan_touch, probe_travel_m

        probe = guard == names.GUARD_PROBE
        travel = max_travel_m or float(self.motion["touch"]["max_travel_m"])
        if probe:
            if not prior_distance_m > 0.0:
                raise ValueError("a probe touch needs prior_distance_m: the expected contact along the direction")
            travel = min(travel, probe_travel_m(direction, prior_distance_m, self.motion))
            speed_m_s = speed_m_s or float(self.motion["probe"]["slow_m_s"])
        via = self.station_via(start) if probe else []
        traj = self.knots(plan_touch(q_seed=self.io.seed(), start_base_from_tcp=start, direction=direction,
                                     max_travel_m=travel, kin=self.kin, motion=self.motion,
                                     prior_distance_m=prior_distance_m or None, speed_m_s=speed_m_s or None,
                                     via=via, keep_contact_feed=probe))
        status, text, q_trip = self.guarded(traj, guard)
        motion_result(status, text, 'touch', ('ok', 'tripped'))
        q = self.io.measured() if q_trip is None else q_trip
        out = {"tripped": status == "tripped", "contact": self.kin.fk(q), "q": q, "travel_m": travel,
               "speed_m_s": speed_m_s, "phase": int(traj.phase[self.touch_stop])}
        if probe:   # tripped or at its cap, the tool never rests against the stylus: a contact too shallow to trip
            # there read triggered seconds after the pass ended, and every later goal was refused (2026-09-28)
            out["back_off"] = self.back_off(traj, self.touch_stop, direction)
        return out

    def move_single(self, target: np.ndarray, guard: int = names.GUARD_NONE, view: bool = False) -> dict:
        """Travel to `target` and hold there (Touch MODE_MOVE: a view of the station, a calibration hold).
        Under GUARD_PROBE it takes a probe touch's way (station_via) and the guard is armed throughout: a trip
        is an error. Unguarded, a travel the Cartesian planner refuses (starting too near a joint limit, or past
        one on the way) is a joint-space move instead (joint_travel). `view` (Touch MODE_VIEW): one joint-space
        move (ready.view_move), whose way the caller has checked clear of the station; refused, as station_via's
        joint move is, when it dips more than STATION_DIP_M under its lower end."""
        from tatbot_motion import plan_travel
        from tatbot_motion.clik import PlanError

        probe = guard == names.GUARD_PROBE
        if view:
            q = self.io.seed()
            traj = ready.view_move(self.kin, self.motion, q, target, self.knot_rate, P.PHASE_TRAVEL)
            low = ready.station_dip(self.kin, traj, q, traj.q[-1])
            if low is not None:
                raise RuntimeError(f"the joint move to the view would take the tip down to z {low:.3f} m; not moving")
        else:
            via = self.station_via(target) if probe else []
            try:
                traj = self.knots(plan_travel(q_seed=self.io.seed(), base_from_tcp=target, kin=self.kin,
                                              motion=self.motion, via=via))
            except PlanError as refused:
                if probe:
                    raise
                traj = self.joint_travel(target, refused)
        if probe:
            status, text, _ = self.guarded(traj, guard)
        else:
            status, _, text = self.io.execute(traj, should_stop=self.stopping)
        motion_result(status, text, 'move')
        q = self.io.measured()
        return {"tripped": False, "contact": self.kin.fk(q), "q": q, "travel_m": 0.0, "speed_m_s": 0.0,
                "phase": int(P.PHASE_TRAVEL)}

    def joint_travel(self, target: np.ndarray, refused: Exception):
        """A joint-space move to `target` for a travel the Cartesian planner refused, kept clear of the page like
        the ready move: its planned tip may not come within half the approach standoff of the page plane (the
        page in use, else the newest one the cameras or the configuration give); with no page known it is
        refused, as is any dip, before the arm moves."""
        q = self.io.seed()
        traj = self._transit(q, ready.solve_ik_seeded(self.kin, target, q))
        if self.camera is None:
            newest = self.node.camera_page(self.arm)
            if newest is None or newest[0] is None:
                raise RuntimeError(f"move: {refused}; no page is known to keep a joint move clear of; not moving")
            page = np.asarray(newest[0], float)
        else:
            page = self.used()
        low = self.lowest_over_page(traj, page)
        floor = 0.5 * float(self.motion["approach"]["standoff_m"])
        if low < floor:
            raise RuntimeError(f"move: {refused}; a joint move instead would take the pen {low * 1e3:+.1f} mm over "
                               f"the page (under {floor * 1e3:.0f} mm); not moving")
        self.event(Event.KIND_REPLAN, f"move: {refused}; a joint move instead")
        return traj

    def station_via(self, start: np.ndarray) -> list:
        """A probe touch's way to its start: up to the clearance plane (motion.yaml probe.clearance_m over the
        start, or where the tip already is when higher), across it, and down, never a straight line past the
        ball. From within the CLIK margin of any revolute limit, a joint-space move over
        the start comes first, under the probe guard; its path may not dip 10 mm under its lower end. The way is
        ready.station_way's, which the station calibration plans with too."""
        q = self.io.seed()
        q_over, via = ready.station_way(self.kin, self.motion, q, start)
        if q_over is None:
            return via
        traj = ready.pen_up_joint_move(self.kin, self.motion, q, q_over, self.knot_rate, P.PHASE_TRAVEL)
        low = ready.station_dip(self.kin, traj, q, q_over)
        if low is not None:
            raise RuntimeError(f"the joint move over the start would take the tip down to z {low:.3f} m; not moving")
        status, text, _ = self.guarded(traj, names.GUARD_PROBE)
        motion_result(status, text, 'the joint move over the start')
        return []   # straight over the start: plan_touch's own travel goes down onto it

    def back_off(self, traj, index: int, direction: np.ndarray) -> dict:
        """After a probe trigger: back out motion.yaml probe.back_off_m the way the tip came (toward where
        the plan had it that far before the stop: -direction on the slow leg), unguarded, then wait up to
        PROBE_SETTLE_S for the probe to read released and to stay so PROBE_QUIET_S, PROBE_SETTLE_TRIES times at most."""
        distance = float(self.motion["probe"]["back_off_m"])
        tip = np.asarray(traj.tip)[:index + 1]
        behind = np.flatnonzero(np.linalg.norm(tip - tip[-1], axis=1) >= distance)
        back = tip[behind[-1]] - tip[-1] if len(behind) else -np.asarray(direction, float)
        back = back / np.linalg.norm(back)
        status, _, text = self.io.execute(self.lift_plan(distance, back), should_stop=self.stopping)
        motion_result(status, text, 'probe back-off')
        for _ in range(PROBE_SETTLE_TRIES):
            if not self.io.wait(lambda: not self.io.flag("probe_triggered"), PROBE_SETTLE_S):
                break
            if not self.io.wait(lambda: self.io.flag("probe_triggered"), PROBE_QUIET_S):
                return {"direction": back.tolist(), "distance_m": distance}
        raise RuntimeError(f"the probe still reads triggered {distance * 1000:.1f} mm back from the touch "
                           "(a stuck stylus, or a broken wire)")

"""What an ArmExecutor remembers, and for how long.

Every attribute the executor and its mixins assign is declared here once, in the scope that says when it starts
again. A scope is a table of name -> starting value (a callable makes a fresh one each time); `reset(ex, scope)`
puts every name in it back to its start. The executor's constructor resets them all, and each scope's owner
resets its own at the one place its lifetime begins:

  NODE    never again: kept from goal to goal for as long as the node runs
  GOAL    begin_goal: a Draw or Touch goal takes the arm
  DRAW    _draw_body: a draw's ops begin (a resume reads the run's ledger over these)
  SETUP   setup_page: a set-up begins, on any page (what the one before located or carried is not this one's)
  HOLDS   a page is set up: what the gauge holds build on it
  SKIN    _drop_skin: the page under the pen changed, and what was read of the old one's skin says nothing of it
  FRESH   _page_fresh: a set-up, measured on fresh holds (SKIN's too)

A value that outlived its scope was a stale-state bug each time it was found by hand on the rig: a stroke's hover
inherited by the next pass, a goal's palette fix read by the one after. Giving new state a scope here is what
keeps it from being one; `test_state.py` refuses an attribute assigned in the executor that no scope declares.
The wiring the constructor takes or builds (its ports, locks and pools: WIRING) has no start to go back to.
"""
from __future__ import annotations

import collections
import math
import threading

import numpy as np

from tatbot_session.executor_common import PlanSlowdowns
from tatbot_session.ready import READY_HIGH_M

Scope = dict   # attribute name -> its starting value, or a callable that makes one


def reset(ex, *scopes: Scope) -> None:
    """Put every attribute of `scopes` on `ex` back to its start."""
    for scope in scopes:
        for name, start in scope.items():
            setattr(ex, name, start() if callable(start) else start)


def bare(cls):
    """An executor (or one of its mixins) with its state at its start and none of its wiring: a unit test's, which
    hands it the ports the code under test reads."""
    ex = cls.__new__(cls)
    reset(ex, *SCOPES.values())
    return ex


def _eye() -> np.ndarray:
    return np.eye(4)


# The constructor's own: its arguments, and the locks, queues and pools it builds once.
WIRING = frozenset({
    "node", "io", "kin", "motion", "stack", "repo", "clock", "arm", "station_reader", "cap_state_dir",
    "surface_source", "wrist_port", "busy", "_lock", "decisions", "cancelled", "feedback", "_machine_lock",
    "_planner", "_writes", "_reads", "knot_rate", "_sensing",
    # class constants a pace preset stands in for while its draw runs (_with_pace), and puts back
    "HOLD_STEP_M", "SKIN_TILT_RAD", "MOVED_RAD", "HOLD_HEIGHT_M", "MOVED_SPREAD_M", "WATCH_RISE_M", "UNREAD_STOP",
})

NODE: Scope = {
    "echo_profiles": lambda: collections.deque(maxlen=4096),   # the ultrasound pictures' echo by depth (aim.py): 5 min
    "pictured_at": -math.inf,  # when the ultrasound probe's newest picture was taken (_blind)
    "pictures_back_at": -math.inf,  # when they last came again after a stop too long to scan through
    "ride_base": 0.0,          # motion.yaml's pen.ride.fraction, which the constructor and each draw read again
    "_stack_sensing": None,    # the stack's sensing as last read (sensing)
    "waiting": None,           # the Ask a goal waits on; with _wait_id, goal_active and land_requested under _lock
    "_wait_id": 0,
    "goal_active": False,
    "land_requested": False,
    "run_dir": None,           # set by the node per goal: where locate views are saved
    "machine": None,           # the tattoo machine's switch (tatbot_session.machine), set by the node; None: none
    "pipeline_trace": None,    # the run's pipeline timing trace (timing.py), set by the node while a draw runs
    "_machine_on_event": None,   # first on request and op, until its confirmation has been recorded
    "tool_id": "",
    "resource": None,          # the program resource installed now (tool, ink, supply)
    "pen": None,               # the draw's tatbot_motion.PenDown; None: motion.yaml's press
    "ledger": None,            # the running draw's, where trims are written
    "tracker": None,           # stencil tracking (track.py) while a draw's ops run
    "_track_pool": None,       # warm wrist-read FramePool reused across goals (executor_page.track_pool)
    "_depth_pool": None,       # warm depth-only FramePool reused across goals (executor_page.depth_pool)
    "_plan_pool": None,        # warm stroke-planning ProcessPoolExecutor reused across goals (executor_page.plan_pool)
    "_track_since": 0.0,       # the clock utc the tracker took its gauge holds from (_track_lift starts it again)
    "_cam": None,              # the wrist D405 a goal's setup reads by (setup_camera)
    "_cam_lock": threading.Lock,
    "_cam_prewarm": None,      # joined before the setup camera changes hands or the goal closes it
    "_later": list,            # a setup's frames written and prints read in the background (_settle)
    "dipping": False,          # a dip runs (dip)
    "depth_holding": False,    # a depth hold waits for the keys (depth_hold): + takes the depth
    "_depth_keyed_m": None,    # trim at the first take key, including zero
    "_preparing_depth_series": False,  # depth_hold handles a move during a multi-point sample's approach
    "_depth_trips": dict,      # sample number -> consecutive snag-guard trips in the current depth hold
    "_hold_from": 0.0,         # ...from this trim, where Fn+X puts it back (on_key)
    "touch_stop": 0,           # the last knot a guarded descent reached (guarded)

    # --- the stroke in hand ---
    "_down_from": math.inf,    # since when the scan needs every picture: its probe goes down, or is (_blind)
    "_blind_why": "",          # why a scan in contact stops now: no ultrasound pictures come (_scan_stop, _touch_blind)
    "_stop_why": None,         # why the stroke drawing now stops: the sheet moved under it (_moved_under)
    "_jump_seen": -np.inf,     # when (self.clock) a held reading last stopped a stroke: an older one stops none
    "_arc_from": 0.0,          # the arc the running stroke goal started from (already in inked_m)
    "_arc_now": 0.0,           # the planned arc the running stroke goal has reached
    "inked_at": 0.0,           # when (self.clock) the last stroke's goal ended
    "_gauge_why": "",          # what the last unread hold's frames showed (gauge.WristGauge.why)

    # --- waits and watches ---
    # when (self.clock) the page last followed the wrist's readings ahead of the overhead's (_follow_filter): the
    # overhead's watch and its follow judge the readings since. The older ones read the sheet where it lay before,
    # which is now a stroke's stop off the page: on the rig (2026-11-12) a 19 mm push the wrist had followed to
    # 0.5 mm was "held 122 s" by them, and the page was re-tracked for 26 s more.
    "_wrist_led": -np.inf,
    "_stood": list,            # the last hovers' filter sheets standing past page.track.fold_m off the page (_standing)
    "_away_s": None,           # how long the sheet was out of the cameras' view before the last settled wait
    "waiting_sheet": False,    # a wait for the sheet to come into view or lie still is on: the lights blink (light.py)
    "_watching": False,        # the set-up's move watch (_setup_watch)
    "_watched": False,
    "_watch_pts": None,
    "_wrist_read": None,       # the newest wrist read (_wrist_sheet), for wait.jsonl
    "_wrist_role": None,
    "_wrist_rots": list,       # the wrist's newest readings of the page's turn, (clock, rotation) (_wrist_still)
    "_still_from": -np.inf,    # the first of the readings a move's wait read the sheet still on (_wait_still)
    "_body_said": -np.inf,     # when (self.clock) a wait last said what the body observer sees (_note_body)
    "_body_since": None,       # when (self.clock) it first said the arm still and back in this wait
    "_hold_overhead": None,    # most recent offset already measured by this hold's overhead watch
    "_moved": lambda: (None, None, {}),   # _timed_moves' cache: its reference, the page's normal, reading id -> move

    # --- the page in use. Kept on purpose: the next set-up starts from it (_kept_page, prior_correction), a resume
    # restores onto it (restore_page), and the clock stamps among them only ever move on ---
    "camera": None,
    "correction": _eye,
    # The last touched correction, carried into the next setup as its starting page so
    # subsequent touch legs do not spend time descending across a systematic fixed-camera offset.
    "prior_correction": _eye,
    "page_record": dict,
    "overhead": None,          # the overhead's own pose of the page at setup, before any locate
    "overhead_at": 0.0,        # when (self.clock) setup took it
    "marks": None,             # where the overhead read the print's markers at setup (_mark_reference); None: its pose
    "marked_at": 0.0,          # when (self.clock) it read them so: the sheet watch's start (_sheet_watch)
    "_printed": None,          # the print's markers' printed corners, id -> (4, 2) page metres (_layout)
    "placed": None,            # {"page", "marks"}: the last page the gauge holds placed, and its markers then (_place)
    "slid": _eye,              # the sheet's slide the page has followed since setup, in the arm base (_follow_sheet)
    "_overhead_held": _eye,    # how the overhead's own alignment stood from slid when the page was set (_slid_overhead)
    "_setup_slid": _eye,       # slid at the start of the active page/tracker setup (_followed origin)
    "_placing": dict,          # the set-up's page and sources the holds place the page on (_place_by_holds)
    "_stance": None,           # a probe's part being dispatched: "may" stand over the page afresh, then "taken"
    "_approach_high": False,   # the first hold on a page set up afresh goes up and over to it (_hold_travel)
    "carried": None,           # where the last accepted page touches found the paper (_carry_paper)
    "anchor_offset": None,     # the skin under the last setup's first curved hold less those markers' height
    "_marks_seen": list,       # the overhead's marker readings as a first setup began (_marks_over)
    "_retract_cleared_q": None,   # last altitude-preserving cleared pose (_clear_retracted_view)

    # --- a constellation page ---
    "_constellation_ref": None,
    "_constellation_head_ref": None,
    "_constellation_profile": None,
    "_constellation_overhead_bias": None,
    "_constellation_tracker": None,
    "_constellation_warp": None,
    "_constellation_layout": None,
    "_constellation_seed_sheet": None,
    "_constellation_setup_rms_px": None,
    "_constellation_setup_seen": None,   # the overhead's stickers the set-up in hand laid its page on (_ready_guard)
    "_constellation_watch_corners": None,   # raw overhead corners at setup for incremental move-watch on shifted setups
    "_overhead_strays_said": tuple,   # overhead marker IDs already logged as dropped strays
    "_peel_reacquire_why": "",
}

GOAL: Scope = {
    "_resumed": None,          # the goal's retained page row (_retained_page): a blind resume starts there (_last_page)
    "_land_hold": None,        # (joints, snag, told a person) of a landing refused: no lift off the skin (_lift_clear)
    "_hop_from": None,         # (touch, the commanded tip in the base) of the gauge hold the pen was last held at
    "_setup_index": -1,
    "_tuck_said": None,        # the last transit by the tuck, or untucked, the console was told of (_transit)
    "plan_slowdowns": PlanSlowdowns,   # what the planner's slow-downs did to the plans knotted in this goal
    "ready_postures": list,    # go_ready joint-branch summaries for this goal's console tail
    "wrist_decodes": list,     # each logged wrist reading's sticker decode (track.decode_summary)
    "wrist_depth_reads": list,   # each depth-only skin read's latency and gap (track.depth_summary)
    "wrist_gauge_skin": list,    # each gauge hold's patch skin saturation and no-depth share (gauge.skin_summary_lines)
    "wrist_exposure": list,      # each wrist capture's applied AE ROI/limits and observed gain/exposure (inspect.exposure_summary)
    "_station_fix": None,      # run-scoped overhead palette fix, reused only when the arm hides the tag
    "_station_primed_at": None,   # when prime_station read it; the next station read may take it (cap)
    # a Touch goal sets a page up too (node._touch), and never as the draw before it left off
    "pad_m": 0.0,              # the gel pad the program says lies on the skin: every page is its top (_on_pad)
    "_draw_goal": False,       # this goal is a draw's: `resource` is its own, not an earlier one's (_pressed_probe)
    "_again": False,           # the next setup_page sets the page up again mid-draw (_reacquire): _kept_page
    "_afresh": False,          # a set-up stopped by a move starts again with no page kept (_set_up)
    "_constellation_anchor": None,  # goal-scoped initial (ref, frame) kept across unconfigured-reference re-setups
    "_limb_prior": None,       # (measured prior, page_from_limb) the goal's set-up placed, a re-setup's to place again
    "_limb_site_prior": None,  # (that _limb_prior, its skin as the curved fit's SitePrior) (_measured_site_prior)
}

DRAW: Scope = {
    "_heading_deg": None,      # optional axial TCP heading in this program's page
    "_heading_tolerance_deg": 0.0,   # how far the arm may turn from it when it cannot reach the page at it
    "_on_person": False,       # the program works on a person (ros_program.works_on_person): the body observer is read
    "_worked_m": None,         # the area a scan's heading must reach, its page's clear area at most (ready.worked_m)
    "_probe_setups": dict,     # op id -> how often its hovers set a probe's page up again (_probe_set_up)
    "_probe_hovering": False,  # a tracked probe's hover is reading the skin: no touch of a touched page before it has (_stroke_hold)
    "_pad_up": False,          # over a gel pad, the lens did not read bare as this touch began: its picture says nothing
    "_goal_touch": False,      # the draw goal's touch flag, for a page set up again mid-draw
    "_stopped_page": None,
    "_aborted_pages": list,
    "drawn": dict,             # op id -> each goal's measured pen-down samples (page m)
    "drawn_t": dict,           # op id -> when each of those was taken (s from the goal's first)
    "drawn_arc": dict,         # op id -> the arc the goal commanded then (m along the stroke)
    "charged": set,            # dipping resources dipped during this goal; a resume dips again
    "rinsed": None,            # the resource a rinse just took the cartridge to, until its first dip
    "cup_return": None,        # the page standoff a rinse left, while the arm waits over the cup for that dip
    "rinse_keepout": None,     # base-frame posts and table height from an onward rinse over the cup
    "trims": dict,             # cartridge (tool id) -> the operator's pen trim (m), in the run's ledger
    "trim_end": 0.0,           # the trim the last stroke goal left the arm at
    "_fold": 0.0,              # the ride the stroke goal's pre-plan was sent by (_ride_fold)
    "_rise": 0.0,              # how far its surface source's skin rose from its plan's (_risen)
    "depth_held": set,         # the cartridges whose depth the operator took at a depth hold, in the ledger
    # cartridge -> its depth samples' (print xy (K, 2), lift (K,)) the strokes ride over its trim (depth_hold,
    # curved.Sampled), in the ledger
    "depth_layers": dict,
    "depth_clearances": dict,  # cartridge -> median wrist gauge tip clearance (m) recorded at depth-hold take
    "dip_scales": dict,        # resource id -> the operator's dip scale (charge.py), in the ledger
    "inked_m": 0.0,            # the line drawn since the last dip in this goal
    "dip_asked": False,        # the numpad's + asked for a dip that has not begun
    "op_now": "",              # the op the draw's loop runs
    "_draw_start": 0,          # first ops index of this draw goal (_draw_body)
    "_repeats": dict,          # op id -> its stops in a row that drew nothing on (_stuck)
    "_snag": None,             # the snag guard level this executor last wrote (snag_guard); None: not yet written
    "_chain_snap": None,       # the print correction a pen-down chain is planned with (track.Tracker.snapshot)
    "_correction": None,       # (mean, largest, print_from_page) correction of the op last dispatched, m
    "_unread_said": "",        # the stroke whose unread frames were said to draw on (_unread_in_place)
    "_set_up_for": "",         # the stroke whose skin along its path set the page up again (_skin_watch)
    "_preplan": None,          # the next stroke's plan, being made on _planner
    "_preplan_ridden": None,   # the profile the pre-plan was planned on
    "_preplan_warp": None,
    "_preplan_splice": None,   # knot index at fly_end_t when _preplan was seeded for fly-to-fly chaining
    "_chained_next": None,     # (op_id, traj, sent, snap) already spliced onto JTC for the next stroke
    "_planned_on": dict,       # op id -> the surface source's surface its plan was made on
}

SETUP: Scope = {
    "READY_HIGH_M": READY_HIGH_M,   # lower where something overhead stands in the way over this page (_ready_high)
    "_retracked": None,        # a resume's carried page until a hover confirms it (_carry_retained, _retrack_unread)
    "_carry_located": False,   # the re-tracked page was located again by the wrist's views (_locate_carried)
    "_carried_yaw": None,      # the heading (turn in its page) of the last page whose holds' offset is carried
    "_over_skin": list,        # the setup's over-centre locate views' depth, tip and tcp (_skin_seen, _skin_over)
    "_located_heading": None,  # the heading those views went at, searched for the ready move (_ready_for)
}

HOLDS: Scope = {
    "_face_skin": list,        # where this page's holds met skin with a probe's face (base, m): the next starts by it
    "_hold_fit": None,         # original page basis and holds for offline overlap replay
    "surface_field": None,     # a curved page's height field over the page in use (page.surface.mode fitted)
    "_surface_chart": None,    # its chart, unfolded once per field
    "_patches": dict,          # each gauge hold's surface points in the base (curved.hold_patch)
    "_hold_low": 0.0,          # fallback skin offset below the prior page (gauge height minus stand after a firm hold)
    "_hold_seed": None,        # first-hold-only (xy, z_page_m) constellation sticker seed; never carried to later holds
    "_provisional": None,      # a curved page's skin from its first hold: the others stand along its normals
    "_start": None,            # (that skin, its patch's hull over the page) when firm: the others start over it
}

SKIN: Scope = {
    "_skins": list,            # the page in use's curved hover readings: (clock, page xy, skin over the field, op)
    "_ride": ("", 0.0),        # (op id, m): how much higher than its plan that stroke rides (_ride_over)
    "_ridden": None,           # (chain op ids, print points, m over the ride): its skin's profile along it
    "_trim_cap": None,         # the deepest trim the stroke in hand takes (_cap_for); None: any
    # the page was set up and its first hover has not read the skin yet (its path's profile is not judged there:
    # _skin_watch)
    "_fresh": False,
    "_carry_unread": False,    # a hovering pen's page was re-tracked and no hover has read its skin since
    "_held_for": "",           # the stroke whose own hold just stood over its start: its hover reads there
    "_skin_level": (-np.inf, 0.0),   # the wrist's newest reading of the skin's tilt off the field: (clock, rad)
    "_hover_at": -np.inf,      # when (self.clock) the newest hover stop began to measure (_unseen_since)
    "_hover_op": "",           # the stroke that hover stood over (_approach_slide)
    "_constellation_retired_at": -np.inf,  # session time when the overhead history was retired
    "_skin_since": -np.inf,    # oldest overhead evidence eligible after a page change or unread hover
    "_gap_stop_streak": (None, 0),  # (op id, consecutive moving-gap breach count) for _gap_reason debounce
    "_stop_skin_rise_m": None,      # positive rising-skin wrist gap (m) from the accepted winning stop (_accept_stop)
    "_pending_gap_rise": None,      # (why, rise_m) from the latest eligible wrist depth stop, awaiting acceptance
    "_tilt_stop_seen": (None, None, 0),  # (op id, last stamp, consecutive moving-tilt breach count) for _tilt_confirmed
    "_gap_reads": list,        # (clock, m) of the drawing strokes' last moving skin readings over the field (_follow_gap)
    "_gap_seen": list,         # the raw gaps (m) last kept among them: a reader's copy of an exposure is told by its value
    "_gap_lift": 0.0,          # how much higher than its plan the pen goes by them (page.surface.rigid.skin_follow_m)
    "_gap_lift_at": None,      # (clock of the reading, page xy) where that lift was last read (_carry_gap_lift)
}

FRESH: Scope = {
    # a probe's contact since the last touch of the skin (executor_ops)
    "_probe_peak_lines": dict,    # an op's tilts -> the most lines a spot's pictures heard deep on
    "_force_probe_hold": False,   # the next op touches the skin again first
    "_probe_touch_warp": None,    # the stickers' move since the set-up (base 4 x 4) at the hover after the last touch
    "_sticker_warp": None,     # (frame time on clock, WarpField): the newest accepted solve on two or more stickers, by any camera
    "_skin_only": False,       # hover stops read the skin alone: the wrist reads the print nowhere (_hover_stop)
    "_unread": 0,              # hovers in a row that read no print (_unread_hover)
    "_lone_holds": set,        # holds whose print reading stood alone (_read_moved): no vote, no seed
    "_unread_run": list,       # (stroke, when) of the frames in a row that read no print under the pen (_unread_frames)
}

SCOPES: dict[str, Scope] = {"NODE": NODE, "GOAL": GOAL, "DRAW": DRAW, "SETUP": SETUP, "HOLDS": HOLDS, "SKIN": SKIN,
                            "FRESH": FRESH}

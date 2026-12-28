"""Stencil tracking hover stops, sheet following, skin watch, and reacquisition mixin for ArmExecutor."""
from __future__ import annotations

import dataclasses
import json

import numpy as np

from tatbot_session import (
    body,
    curved,
    depth_evidence,
    gauge,
    geometry,
    hold_record,
    state,
    timing,
    track,
    watch,
)
from tatbot_session.executor_common import (
    Cancelled,
    P,
    SheetMoved,
    _dense,
    _median_pose,
    _tracked_path,
    _yaw,
)
from tatbot_session.ports import Event


class _TrackMixin:
    # --- stencil tracking's hover stop (ros/README.md 4.4) -------------------------------------------
    def _hover_on(self) -> bool:
        """Whether starts are hovered over and read. Over a probe's at any pace: its hover times its touches (_probe_retouch)."""
        return (self.tracker is not None and (self.tracker.correcting or self._skin_only)
                and (bool((self.stack["page"].get("track") or {}).get("hover_stop")) or self._ungaugeable()))

    def _reads_strokes(self) -> bool:
        """Whether a drawing stroke is watched for a sheet moving under it (_moved_under)."""
        return self.tracker is not None and self.tracker.correcting and self._chain_snap is not None

    def plan_hover(self, op: dict, seed: np.ndarray, snap, from_arc: float = 0.0, look: float = 0.0):
        from tatbot_motion import plan_hover

        op, design = _tracked_path(op, snap)
        extra_yaw = {"free_yaw_fallback": True} if self._tool_allows_free_yaw() else {}
        return timing.plan(self, op, snap, lambda: self.knots(plan_hover(op, base_from_page=self.used(), q_seed=seed, kin=self.kin, motion=self.motion,
                                     from_arc_m=from_arc, pen=self.pen, look_m=look, **design, **self._on_surface(), **self._stroke_heading(), **extra_yaw)))

    def _hover_stop(self, program: dict, op: dict, from_arc: float, ledger, index: int = 0) -> None:
        """Stop over a stroke's start before it descends and measure the pen tip on the print there, so the stroke
        is planned with the field at its own start rather than one stroke behind. A jump is measured again from a
        second view track.second_view_m toward the page centre: one view cannot tell a lattice misfit from a moved
        sheet. A hover that finds no print while the overhead sees the sheet moved past the wrist fit's reach sets the
        page up again first, unless the overhead freshly sees the sheet within that reach or a frame whose gauge read
        no surface finds the print there by its own depth (_print_stays): no stroke goes down blind. A print the
        wrist camera has read nowhere in this goal is one its fit cannot read (the seed-102 W transfer on silicone,
        2026-10-05), not a sheet that left: hover stops end (an inking pen's read the skin alone, _skin_alone), the
        strokes go on the measured page, and the overhead watches the sheet between strokes (_watch_sheet). A hover whose reading the field did not take lets the
        overhead's slide move the page (_follow_unread). Not for a stroke that joins its path where the tip stands
        (_joins): every descent is measured, a continuation's after a latch, a trip, a pause or a dip too. On a curved
        page the watch's readings move the whole surface with the stencil (_rigid_follow), and the skin every curved
        hover sees is read against it (_skin_watch, page.track's correction on or off: replayed over 790 hover frames
        of nine still skins it never read 2 mm off the field; a forearm that sank 4-5 mm read so at its first hover,
        2026-10-18). Over a fiducial-tile print a hover that sees no whole marker looks again from the second view
        before the sheet is taken to have left: with the arm over the sheet the overhead reads it lost, and one view of
        the curved holder (2026-10-18) took no marker in, the next 5 mm on read three."""
        from tatbot_motion import timelaw

        if not self._hover_on() or self._joins(op, from_arc):
            return
        self._chain_snap = None   # a chain left goes down again planned with the newest field, this hover's reading in it
        start = timelaw.trim_polyline(geometry.stroke_points(op), from_arc)[0]
        looked = self.tracker.field.jump() > 0.0   # a held reading (it stopped the stroke, _jumped)
        if looked and self._look_again(program, op, start, from_arc, ledger):
            return self._rehover(program, op, index, start, from_arc, ledger)
        if self._peel_reacquire_why:
            return
        verdict = self._measure_over(op, f"{op['id']}-hover", start, None if looked else self._pre_travel(op), from_arc,
                                     ledger, first=not looked)   # looked: the look from the second view was its first
        verdict, done = self._after_hover_measure(program, op, index, start, from_arc, ledger, verdict)
        if done:
            return
        if verdict in ("added", "moved") and self._follow_filter(program, ledger, op["id"]):
            return self._rehover(program, op, index, start, from_arc, ledger)
        if self._set_up_over(program, op, verdict, index, ledger):
            return self._rehover(program, op, index, start, from_arc, ledger)
        if verdict not in ("added", "moved"):
            self._follow_unread(program, op, ledger)

    def _after_hover_measure(self, program: dict, op: dict, index: int, start, from_arc: float,
                             ledger, verdict: str | None) -> tuple[str | None, bool]:
        """Handle peel hard-stop, skin-only fallback, unread hover, and second look after primary hover measure."""
        if self._peel_reacquire_why:
            return None, True
        keep_constellation = (self._is_constellation_active(program)
                              and getattr(self.tracker, "constellation", None) is not None)
        wrist_fused = (getattr(self.tracker, "tracker_modes", None) or {}).get("wrist_tags", "fused") == "fused"
        if self._skin_only or (verdict is None and wrist_fused and not self.tracker.field.samples and not keep_constellation):
            self._skin_alone(program, op, index, start, from_arc, ledger)
            return None, True
        if verdict is None and not wrist_fused and not keep_constellation:
            return None, False
        if verdict is None:
            verdict, on = self._unread_hover(program, op, start, from_arc, ledger)
            if not on or self._peel_reacquire_why:
                return None, True
        else:
            self._unread = 0
        if verdict == "held" and (why := self._overhead_corroborates_held(program)):
            self._reacquire_move(program, ledger, why, op["id"])
            self._rehover(program, op, index, start, from_arc, ledger)
            return None, True
        verdict = self._second_look(op, start, verdict, from_arc, ledger)
        if self._peel_reacquire_why:
            return None, True
        return verdict, False

    def _set_up_over(self, program: dict, op: dict, verdict: str | None, index: int, ledger) -> bool:
        """True when the hover's reading (`verdict`) set the page up again and the hover is to measure again on it: a
        curved page's reading still held after its second view (_held_off), a re-tracked page no reading confirmed
        (_retrack_unread), or a curved skin off its field (_skin_watch)."""
        return (self._held_off(program, op, verdict, ledger) or self._retrack_unread(program, op, verdict, ledger)
                or (self._curved() and self._skin_watch(program, op, index, ledger)))

    # A curved page's hover whose reading and its second view's are both still held (each far from the field, no two
    # agreeing as one move) sends no stroke: the sheet may be moving under it, and the owner's rule is that a move
    # stops the arm, which retracts and waits for it (_reacquire). On the fake skin (2026-11-19) a stroke stopped for a
    # far reading, and one stopped for reading no print under the pen, each lifted to such a hover and was sent again
    # on the page the sheet was leaving, to stop at arc 0 a second time before the arm retracted. A held reading past
    # page.track.stop_m whose second view read no print stops it too: the stroke went down on it and its first tick
    # stopped it on that reading (_jumped), the sheet moved 33 mm (fake skin, ros-draw run d90e, 2026-11-19).
    def _held_off(self, program: dict, op: dict, verdict: str | None, ledger) -> bool:
        """True, the page set up afresh (_reacquire), when a curved page's hover leaves a far reading unconfirmed: its
        second view's `verdict` still held (and not muted for markers < move_markers), or a reading past
        page.track.stop_m held (no view took a reading since); False otherwise."""
        stop = float((self.stack["page"].get("track") or {}).get("stop_m", 0.0))
        field = self.tracker.field
        jump = field.jump(self._jump_seen)
        muted = bool(getattr(field, "last_muted", False))
        if not self._curved() or not ((verdict == "held" and not muted) or (stop and jump > stop)):
            return False
        why = ("the hover's readings put the print far from the page and no two agree" if verdict == "held" else
               f"the hover read the print {jump * 1e3:.1f} mm from the page, past page.track.stop_m {stop * 1e3:.0f} "
               "mm, and its second view read none to confirm it")
        self._reacquire(program, ledger, f"{why}: the sheet may be moving under it", op["id"])
        return True

    def _constellation_watch_move(self, pose, points, page=None):
        """Lateral distance, yaw, signed normal displacement and tilt relative to the followed page, at the drawing."""
        page = self.used() if page is None else page
        step = np.linalg.inv(page) @ pose @ np.linalg.inv(self._slid_overhead()) @ page
        xy = np.atleast_2d(np.asarray(points, float))[:, :2]
        at = np.column_stack((xy, np.zeros(len(xy))))
        diff = at @ step[:3, :3].T + step[:3, 3] - at
        far = float(np.max(np.linalg.norm(diff[:, :2], axis=1)))
        rise = float(diff[np.argmax(np.abs(diff[:, 2])), 2])
        return far, _yaw(step), rise, np.radians(geometry.tilt_deg(step))

    def _overhead_corroborates_held(self, program: dict) -> str:
        """Reason to retract immediately when a held wrist hover past stop_m is independently corroborated by a fresh
        overhead in-plane reading past stop_m or MOVED_RAD; empty string otherwise."""
        stop = self._track_stop_m()
        if not stop or self.tracker is None:
            return ""
        jump = self.tracker.field.jump(self._jump_seen)
        if jump <= stop:
            return ""
        since = max(self.overhead_at, self._wrist_led,
                    self._still_from, self.clock.now() - self.WATCH_RECENT_S)
        points = self._drawing(program)
        if self._is_constellation_active(program):
            poses = self._constellation_overhead_poses(since)
            if not poses:
                return ""
            shift, turn, _, _ = self._constellation_watch_move(poses[-1][1], points)
            turn = abs(turn)
            source = "fresh constellation overhead"
        elif self.marks:
            timed = self._fresh_skin_moves(since)
            if not timed:
                return ""
            followed = self._followed()
            move = timed[-1][1][2]
            shift = float(geometry.apart(move, followed, points))
            turn = abs(_yaw(np.linalg.inv(followed) @ move))
            source = "fresh overhead"
        else:
            return ""
        if shift <= stop and turn <= self.MOVED_RAD:
            return ""
        return (f"the hover read the print {jump * 1e3:.1f} mm off and {source} corroborates a "
                f"{shift * 1e3:.1f} mm, {np.degrees(turn):.1f} deg sheet move")

    def _second_look_m(self) -> float:
        """Safe elevated height above hover standoff for a curved page's second view (_second_look): use page.track.look_m
        (capped by LOOK_MAX_HEIGHT_M) and never descend below current tip clearance above the fitted surface."""
        if not self._curved():
            return 0.0
        look = self._look_m() or 0.0
        standoff = float((self.motion.get("approach") or {}).get("standoff_m", 0.010))
        pen_h = max(0.0, float(self.pen.height_m)) if self.pen is not None else 0.0
        max_look = max(0.0, self.LOOK_MAX_HEIGHT_M - (standoff + pen_h))
        if self.camera is not None and self.kin is not None:
            over = self._over(self.tcp(self.io.seed())[:3, 3])
            if np.isfinite(over):
                look = max(look, min(max(0.0, over - (standoff + pen_h)), max_look))
        return look

    def _second_look(self, op: dict, start, verdict: str | None, from_arc: float, ledger,
                     first: bool = False) -> str | None:
        """A hover's held reading measured again from the second view (_second_view): its verdict there; any other
        verdict as it is. Muted readings (markers < move_markers, so field.jump == 0) skip the second view. On a curved
        page, travel at safe elevated height (_second_look_m) so an unconfirmed possibly-moved skin is never approached
        at nominal standoff. `first`: the hover's first view (_look_again)."""
        if verdict != "held":
            return verdict
        field = getattr(self.tracker, "field", None)
        if not first and bool(getattr(field, "last_muted", False)):
            return verdict
        view, at = self._second_view(op, start)
        return self._measure_over(view, f"{op['id']}-hover2", at, None, from_arc, ledger,
                                  at_start=False, first=first, look=self._second_look_m())

    def _look_again(self, program: dict, op: dict, start, from_arc: float, ledger) -> bool:
        """A hover with a held reading to confirm looks from the second view first (over the stroke's start it would
        read the same place again); True when the reading there was taken and the page followed the sheet
        (_follow_filter). It is this hover's first view: the print it finds is the hover's (Tracker.hover_begins)."""
        verdict = self._second_look(op, start, "held", from_arc, ledger, first=True)
        return verdict in ("added", "moved") and self._follow_filter(program, ledger, op["id"])

    def _retrack_unread(self, program: dict, op: dict, verdict: str | None, ledger) -> bool:
        """A resume's carried page (_carry_retained) stands once the filter takes a hover's wrist reading on it
        (`verdict` added or moved); one it does not take sets the page up afresh, and True: the hover measures again
        on it."""
        if self._retracked is None:
            return False
        if verdict in ("added", "moved"):
            self._retracked = None
            self.event(Event.KIND_PAGE, "track: the wrist reads the print on the re-tracked page: it stands", op["id"])
            return False
        self._reacquire(program, ledger, "no wrist reading of the print confirmed the re-tracked page", op["id"])
        return True

    # A print the wrist camera has read nowhere in this goal (_hover_stop): an inking pen's hovers go on for the skin
    # alone, its only depth reading (_ride_over), no print read nor set-up for it; other hover stops end.
    def _skin_alone(self, program: dict, op: dict, index: int, start, from_arc: float, ledger) -> None:
        if not self._skin_only:
            self.tracker.correcting, self._skin_only = False, self._rides_measured()
            self.event(Event.KIND_PAGE, "track: the wrist camera has read the print nowhere in this goal: "
                       + ("the hovers read the skin alone" if self._skin_only else "no more hover stops")
                       + ", the strokes go on the measured page while the overhead sees the sheet stay", op["id"])
        if self._skin_only and self._skin_watch(program, op, index, ledger):
            self._rehover(program, op, index, start, from_arc, ledger)

    # Whether the stroke goes on pen-down where the tip stands (tatbot_motion.joins, plan_op's own test, on the page,
    # surface, correction and pen it is planned with): a continuation straight on from its chain, or a resume at its arc;
    # never a tip lifted after a latch, a trip or a pause, back from a dip, or one the page moved away from.
    def _joins(self, op: dict, from_arc: float) -> bool:
        from tatbot_motion import joins

        if not (op.get("continues") or from_arc > 0) or self.camera is None or self._probe_left(op):
            return False
        snap = self._snap(op)
        op, design = _tracked_path(op, snap)
        return joins(op, self.tcp(self.io.seed())[:3, 3], base_from_page=self.used(), motion=self.motion,
                     from_arc_m=from_arc, pen=self._ride_pen(), **design, **self._on_surface(op))

    def _unread_hover(self, program: dict, op: dict, start, from_arc: float, ledger,
                      again: bool = True) -> tuple[str | None, bool]:
        """A hover that read no print: the second view first (a view between the print's markers, 2026-10-18); then,
        unless a reading whose gauge read no surface finds the print in place (_print_stays), the page is set up again
        if the sheet may have left, and the hover measured anew. With the markers kept but none read since the pen left
        (the arm hides them) the arm clears the overhead's view first, and comes back to measure if the sheet stays.
        A hover measured anew that reads no print either is judged once more the same way (`again`): a skin pushed
        away under a set-up's check holds (2026-11-14) left that set-up's page without its print, the hover measured
        on it read none, and the stroke was drawn there. (the verdict, whether hover stops are still on)."""
        if ((self.stack["page"].get("track") or {}).get("skip_second_view_on_skin")
                and self._constellation_hover_skin_stays(program, op)):
            self._unread = 0
            return None, True
        view, at = self._second_view(op, start)
        verdict = self._measure_over(view, f"{op['id']}-hover2", at, None, from_arc, ledger, at_start=False)
        if verdict is not None or self._print_stays(op) or self._constellation_hover_skin_stays(program, op):
            self._unread = 0
            return verdict, True
        self._unread += 1
        if self.marks == {} and self._unread < self.UNREAD_SETUP:   # a page the wrist placed, the overhead blind to it
            self.event(Event.KIND_PAGE, f"track: no print under the hover ({self._unread} in a row), and the overhead "
                       "reads none: the stroke goes on the page in use, its skin read; the page is set up again after "
                       f"{self.UNREAD_SETUP} in a row", op["id"])
            return None, True
        cleared = self.marks is not None and self._corrects() and len(self._fresh_skin_moves(self._unseen_since())) < 3
        if cleared:   # the arm hides the markers: clear the overhead's view, wait up to MARKS_S for three fresh readings
            self.machine_off()
            self.clear_view(ledger)
            at = self.clock.now()
            while len(self._fresh_skin_moves(at)) < 3 and self.clock.now() < at + self.MARKS_S and not self.stopping():
                self.clock.sleep(1.0)
        if self._sheet_may_have_left(program, ledger):
            self._reacquire_move(program, ledger, "no print under the hover, and the overhead cannot place the sheet "
                                                  "where the page is", op["id"])
            # with stroke holds the stroke's start is held on the page set up afresh before anything goes down there
            # (_rehover's way): from here a sheet pulled out of view and put back 25 mm off drew its next stroke
            # with no hold on the moved skin, on a hover alone (sim2 test_mini_shove away, 2026-11-19)
            self._stroke_hold(program, op, from_arc, ledger)
            if not self._hover_on():
                return None, False
        elif not cleared:
            return None, True
        else:
            self.go_ready(ledger)
        verdict = self._measure_over(op, f"{op['id']}-rehover", start, None, from_arc, ledger)
        if verdict is None and again and not self.stopping():
            return self._unread_hover(program, op, start, from_arc, ledger, again=False)
        return verdict, True

    MARKS_S = 10   # the arm cleared the overhead's view: its fresh readings of the print's markers waited for this long
    # On a page the wrist placed whose print the overhead does not read (marks {}: an inked forearm, 2026-10-20) nothing
    # can show the sheet stayed or left, and each unread hover cleared the view, waited MARKS_S for readings that could not
    # come and set the page up again (~4 min): this many in a row do so, the ones before go on with their skin read.
    UNREAD_SETUP = 3

    def _print_stays(self, op: dict) -> bool:
        """Whether a view of this hover (those Tracker.at_hover took since its first, a look from the second view
        before the one over the start among them: Tracker.hover_begins; never a frame taken while a stroke drew, a
        lift's, nor an earlier hover's) whose gauge read no surface (no pen or no surface by the
        tip) still finds the print by its frame's own depth within track.stays_m of where the goal's gauge holds
        found it, at its markers (Tracker.print_moved; a turn shows there as a move): the gauge missed, the sheet did
        not leave. Hovering 6 mm over a forearm print (2026-10-19) the gauge read no surface in 43 of 61 unread
        readings, and ten hovers set the page up again for a sheet that never moved; replayed, 40 of the 43 read the
        print within 2.9 mm of the holds."""
        reach = float(self.stack["page"]["track"].get("stays_m", 0.010))
        near = [m for m in self.tracker.print_moved(op["id"]) if m <= reach]
        if near:
            self.event(Event.KIND_PAGE, f"track: the gauge read no surface at the hover, but the print reads "
                       f"{near[-1] * 1e3:.1f} mm from where the gauge holds read it: within the wrist fit's reach, "
                       "the page stays", op["id"])
        return bool(near)

    def _constellation_hover_skin_stays(self, program: dict, op: dict) -> bool:
        """On a constellation page hovering over bare skin (<2 stickers in wrist view), confirm the limb has not left
        when the wrist gauge still reads skin within the curved surface stop bounds and overhead has not reported a
        move past reach."""
        if not self._is_constellation_active(program):
            return False
        if getattr(self, "_ungaugeable", None) is not None and self._ungaugeable():
            return False
        skin, surface = getattr(self.tracker, "skin", None), self.surface()
        if skin is None or surface is None:
            return False
        poses = self._constellation_overhead_poses(self._unseen_since())
        if poses:
            base = self.overhead if self.overhead is not None else self.camera
            if self._past_reach(self.page_overhead(), self._median_se3([p for _, p in poses[-3:]]) @ base):
                return False
        gap = curved.skin_gap(surface, np.asarray(skin, float))
        rigid = curved.config(self.stack)["rigid"]
        if gap is None or not (-float(rigid["skin_stop_under_m"]) <= gap <= float(rigid["skin_stop_m"])):
            return False
        self.event(Event.KIND_PAGE,
                   f"track: constellation hover over bare skin (<2 stickers in wrist view), but wrist gauge reads "
                   f"skin {gap * 1e3:+.2f} mm off the field: continuing on current page", op["id"])
        return True

    def _second_view(self, op: dict, start) -> tuple[dict, np.ndarray]:
        """(op moved track.second_view_m toward the page centre, its start there): a hover's second view."""
        norm = float(np.linalg.norm(start))
        away = -start / norm if norm > 1e-6 else np.array([1.0, 0.0])
        shift = away * float(self.stack["page"]["track"].get("second_view_m", 0.005))
        return {**op, "points_m": (np.asarray(op["points_m"], float) + shift).tolist()}, start + shift

    def _follow_unread(self, program: dict, op: dict, ledger) -> None:
        """A hover whose reading the filter did not take (refused by its margin or the overhead's gate, no print
        found, or a jump no second view confirmed): the overhead's slide moves the page as it does without hover stops
        (_follow_overhead), and the stroke ends read before it are cleared (track.Tracker.restart); the filter carries
        the page's follows in its model. On 2026-10-08 an untaped half-skin slid ~14 mm and 6 deg
        under five 1011RL strokes. The overhead measured it throughout, the wrist read the inked print 4-9 mm off it,
        the gate and the jump rule refused or held every reading, and with the field still at its 2 mm the strokes
        went down 4.5-9.8 mm off the design. A turn alone follows only past track.reach_rad: on still sheets the
        overhead's yaw flickers in 1-2 deg steps, and replayed over 32 flat tracked runs the eight follows it caused
        moved the page 0.2-1.4 mm for nothing and dropped the field."""
        if self.marks is not None or self._is_constellation_active(program):
            return                   # takes their moves itself (track.Tracker._feed)
        # a curved page's overhead turns only past its own watch's limit (curved.WATCH): its raised match's yaw scatters
        reach = None if self._curved() else float(self.stack["page"]["track"].get("reach_rad", 0.05))
        if self._follow_overhead(program, op, ledger, "; the wrist's reading at the hover was not taken",
                                 turn_rad=reach) == "followed":
            self.tracker.restart()

    def _rehover(self, program: dict, op: dict, index: int, start, from_arc: float, ledger) -> None:
        """Hold and look on the page in use. A skin stop replaces that page and its holds."""
        for _ in range(self.SETUP_MOVES):
            self._stroke_hold(program, op, from_arc, ledger)
            if not self._hover_on():
                if self._curved():
                    raise RuntimeError(f"{op['id']}'s rehover cannot read the skin: stroke withheld")
                return
            self._measure_over(op, f"{op['id']}-rehover", start, None, from_arc, ledger)
            if not self._curved() or not self._skin_watch(program, op, index, ledger, require_gap=True):
                return
        raise RuntimeError(f"{op['id']}'s rehover required fresh setup {self.SETUP_MOVES} times: stroke withheld")

    def _skin_tilted(self, skin, read=None) -> str:
        """Why `skin` tilts past SKIN_TILT_RAD off the setup surface (curved.skin_tilt), or ""."""
        surface = self.setup_surface() or self.surface()
        tilt = None if skin is None or surface is None else curved.skin_tilt(surface, skin)
        if read is not None and self.surface_source is None:
            read["skin_tilt_rad"] = hold_record._finite(tilt)
        if tilt is not None:
            self._skin_level = (self.clock.now(), float(tilt))
        if tilt is None or tilt <= self.SKIN_TILT_RAD:
            return ""
        return (f"the skin reads tilted {np.degrees(tilt):.1f} deg off the field, past "
                f"{np.degrees(self.SKIN_TILT_RAD):.0f} deg: the skin tilted since it was measured")

    @staticmethod
    def _gap_stop(gap: float, cfg: dict, trim: float = 0.) -> bool:
        """Keys against the skin's displacement take out their share. Keys in its direction add none."""
        if gap > 0.:
            return gap - max(0., trim) > float(cfg["skin_stop_m"])
        return -gap + min(0., trim) > float(cfg["skin_stop_under_m"])

    def _skin_watch(self, program: dict, op: dict, index: int, ledger, *, require_gap: bool = False) -> bool:
        """The skin the hover's frame saw about the tip (track.Tracker.skin) against the surface in use: how far the
        needle would ride off its plan if the stroke went down now, the arm's own error at this pose included, net of
        what the pen already rides higher by (the operator's trim, + up): a forearm
        read 2.29 and 2.13 mm over with the trim at +0.7 and +1.0 mm, and each stopped a tattoo (2026-10-20). Each
        fitted reading is kept for the stroke's ride (_ride_over), which lifts it by the skin over the field, never deeper.
        Past page.surface.rigid.skin_m a warning; past skin_stop_m deeper (the skin over the field) or skin_stop_under_m
        shallower the skin rose or sank since its hold was read, and the page is set up afresh at once (_reacquire),
        whichever hover reads it, the first after a set-up too; judged on the skin's part alike at every trim, keys
        pressed its way never added (the operator's depth, which a set-up keeps), keys pressed against it taken out."""
        if getattr(self, "_ungaugeable", None) is not None and self._ungaugeable():
            return False
        skin, surface = getattr(self.tracker, "skin", None), self.surface()
        fitted, whole = curved.stopped_gaps(surface, skin)
        carried, self._carry_unread = self._carry_unread, False
        if fitted is None:
            self._skin_since = self._unseen_since()   # keep the lower bound on overhead observations
            self._hover_at = -np.inf   # an unsupported look cannot vouch for skipping the next hover
        if fitted is None and whole is None:
            if require_gap and not self._print_stays(op):
                self._reacquire(program, ledger, f"{op['id']}'s rehover reads no skin gap", op["id"])
                return True
            return False
        if fitted is not None:
            at = (np.linalg.inv(self.used()) @ np.c_[skin, np.ones(len(skin))].T)[:2].mean(axis=1)
            self._skins.append((self.clock.now(), at, fitted, op["id"]))
        cfg = curved.config(self.stack)["rigid"]
        trim = self._capped(self._cap_for([] if fitted is None else [fitted]))
        whole_stops = whole is not None and self._gap_stop(whole, cfg, trim)
        gap = whole if whole_stops or fitted is None else fitted
        part, net, lift = gap, gap - trim, trim
        if why := self._skin_tilted(skin):
            self._afresh = True
            self._reacquire(program, ledger, f"track: at {op['id']}'s hover, {why}", op["id"])
            return True
        judged = max(0.0, min(net, part)) if part > 0 else min(0.0, max(net, part))   # keys never add to the skin's
        source = " (whole ring)" if whole_stops or fitted is None else ""
        text = (f"track: the skin about the tip at {op['id']}'s hover reads {abs(gap) * 1e3:.2f} mm "
                f"{'over' if gap > 0 else 'under'} the field{source}" + (f", {net * 1e3:+.2f} mm net of the pen's "
                                                                 f"{lift * 1e3:+.1f} mm lift" if lift else ""))
        stop = float(cfg[key := "skin_stop_m" if net > 0 else "skin_stop_under_m"])
        # a fresh page's first hover rides the profile along its path, not judged: set up again, the page's own field
        # would read it the same (the rehover after such a set-up)
        fresh, self._fresh = self._fresh, False
        path = None if fresh or not self._rides_measured() else self._chain(program, index)[1]
        along = None if path is None else self._profile(op["id"], path, 0.0)
        if along is not None and (worst := float(np.nanmax(np.abs(along[0])))) > float(cfg["profile_setup_m"]):
            self._set_up_for = op["id"]
            self._afresh = True
            self._reacquire(program, ledger, f"the skin along {op['id']}'s path reads up to {worst * 1e3:.2f} mm "
                            f"off the field, past page.surface.rigid.profile_setup_m "
                            f"{float(cfg['profile_setup_m']) * 1e3:.1f}: the skin moved since the holds", op["id"])
            return True
        # One rule at every hover (the owner, 2026-11-19: no "weird arbitrary threshold with two different behavior
        # paths"): past its stop the skin is not the one its hold read. A first hover's floor on fresh holds let a
        # mount raised after its hold go on 4.93 and 3.44 mm over the field, the pen hovering ~1 mm over the skin
        # (fake skin, 2026-11-19); a second-hover rule met the next rise at a hover standing level with the skin.
        if not self._gap_stop(gap, cfg, trim):
            if carried and fitted is not None and self.CARRY_RISE_MIN_M < abs(fitted) <= self.CARRY_RISE_M:
                self._raise_carried(fitted, ledger, op["id"])
                return True   # the next hold and look belong to the page just moved
            ride = fitted is not None and part > 0 and self._rides_measured()
            says = [f"the stroke rides {part * 1e3:.2f} mm higher by the skin's part" if ride else
                    f"the needles would ride that much {'deeper' if net > 0 else 'shallower'}; the depth keys trim it",
                    f"{abs(net - judged) * 1e3:.1f} mm of it is the depth keys'" if abs(net - judged) > 1e-6 else "",
                    f"past {key} only with the depth keys' share, which a set-up keeps" if abs(net) > stop else ""]
            warn = "" if abs(net) <= float(cfg["skin_m"]) else (
                f" (past page.surface.rigid.skin_m {float(cfg['skin_m']) * 1e3:.1f}: {'; '.join(filter(None, says))})")
            self.event(Event.KIND_PAGE, text + warn, op["id"])
            return False
        self._afresh = True
        depth_evidence.trigger(self, op["id"], key, gap_m=gap, limit_m=stop, lift_m=lift)
        self._reacquire(program, ledger, f"{text}, past page.surface.rigid.{key} {stop * 1e3:.1f}: the skin "
                        "rose or sank since the holds", op["id"])
        return True

    # A hovering pen's carried page (_carry_retained) stands where the overhead's markers put the sheet, to a few mm
    # along its normal: the overhead reads height poorly, and a rise reads partly as a slide across its rays. A skin
    # carried 45.9 mm (2026-11-14) read 2.78 and 2.82 mm over its field at the two hovers after, and the second set the
    # page up afresh, 2 min 11 s. The first hover's skin reading on a carried page is the carry's error there: the page
    # may move along its normal by an in-band fitted reading. Either depth stop takes precedence over a carry.
    CARRY_RISE_MIN_M, CARRY_RISE_M = 0.0005, 0.010

    def _raise_carried(self, rise: float, ledger, op_id: str) -> None:
        self.stop_preplan()
        self._chain_snap = self._correction = None
        self._drop_skin()
        self.correction = self.correction @ geometry.translation([0.0, 0.0, rise])
        self.page_record.update(used=self.used().tolist(), correction=self.correction.tolist())
        ledger.append("page", self.arm, page=self.page_record, workspace=self.workspace())
        self.event(Event.KIND_PAGE, f"track: the skin about the tip at {op_id}'s hover reads {abs(rise) * 1e3:.2f} mm "
                   f"{'over' if rise > 0 else 'under'} the re-tracked page's field: the carry's error along its normal; "
                   "the page moves by it, its skin with it", op_id)

    def _drop_skin(self) -> None:
        """Forget the previous page's depth, ride, trim allowance and evidence for skipping a hover."""
        if self.tracker is not None:
            self.tracker.drop_skin()
        state.reset(self, state.SKIN)
        self._trim_cap = self._cap_for([])
        self._skin_since = self._retire_markers()

    def _page_fresh(self) -> None:
        """A set-up measures on fresh holds. A rigid follow alone grants no first-hold exemption."""
        self._drop_skin()
        state.reset(self, state.FRESH)
        self._fresh = True

    def _rides_measured(self) -> bool:
        """An inking pen on a curved page whose hover stops read the skin (page.track correct with hover_stop, the real
        wrist): its strokes ride by the skin the hovers read (_ride_over). Tools the wrist gauge cannot pin
        (_ungaugeable, e.g. ultrasound probes) place their holds by guarded touch and never run hover stops, so they
        must not take the missing-hover skin_stop_m lift."""
        return (self._curved() and self.pen is not None and self.motion["pen"]["mode"] != "hover" and self._corrects()
                and bool((self.stack["page"].get("track") or {}).get("hover_stop")) and not self._ungaugeable())

    def _ride_pen(self):
        """The pen the strokes are planned with: the page's, higher by the ride's lift (_ride_over)."""
        if self.pen is None or not self._ride[1]:
            return self.pen
        return dataclasses.replace(self.pen, height_m=self.pen.height_m + self._ride[1])

    # A hover reads the skin 8-20 mm about the stroke's start (track._skin) and a stroke runs up to ~115 mm across a
    # forearm whose hover readings run from 1.7 mm under the field on its flanks to 1.9 over on its crown (2026-10-20);
    # page.surface.rigid's stop is 2.5 mm net, and under it nothing fed the reading into the plan: each stroke went in by
    # what its hover read over, 1.0-2.3 mm past its plan on 17 of the tattoo's 34. A stroke (with the continuations it
    # joins pen-down) now rides higher by the most the skin read over the field: its own hover's readings, and past
    # RIDE_AROUND_M from its start (beyond its ring) those of the page's hovers in RIDE_KEEP_S within RIDE_NEAR_M of its
    # path. Never lower than planned, the operator's trim on top, never
    # lowered within a stroke. A hover that read no skin takes those within RIDE_AROUND_M of its path; none: skin_stop_m.
    # Its trim cap (_cap_for) counts its own hover's readings and those past its ring, never its neighbours' alone.
    RIDE_NEAR_M, RIDE_AROUND_M, RIDE_KEEP_S = 0.010, 0.020, 300.0

    def _ride_over(self, program: dict, index: int, from_arc: float) -> None:
        op = program["ops"][index]
        if not self._rides_measured():
            self._ride, self._trim_cap = ("", 0.0), self._cap_for([])
            return self._say_held(op["id"], None)
        if self._joins(op, from_arc):   # on pen-down where the tip stands: its chain's lift and trim cap stay
            return
        ops, path = self._chain(program, index, from_arc)
        beyond = path[np.linalg.norm(path - path[0], axis=1) > self.RIDE_AROUND_M]   # past its own hover's ring
        now = self.clock.now()

        def by(xy, pts, reach):
            return len(pts) > 0 and float(np.min(np.linalg.norm(pts - xy, axis=1))) <= reach
        kept = [(xy, gap, oid) for t, xy, gap, oid in self._skins if oid == op["id"] or now - t <= self.RIDE_KEEP_S]
        own = [gap for _, gap, oid in kept if oid == op["id"]]
        rigid = curved.config(self.stack)["rigid"]
        stop = float(rigid["skin_stop_m"])
        if own:
            read = own + [gap for xy, gap, oid in kept if oid != op["id"] and by(xy, beyond, self.RIDE_NEAR_M)]
        else:
            read = (self._marker_ride_fallback(op["id"], rigid)
                    or [gap for xy, gap, _ in kept if by(xy, path, self.RIDE_AROUND_M)])
        lift, cap = max(0.0, max(read)) if read else stop, self._cap_for(read if own else [])
        if again := self._ride[0] == op["id"]:   # measured again: never lower, nor deeper
            lift = max(lift, self._ride[1])
            cap = cap if cap is None or self._trim_cap is None else max(cap, self._trim_cap)
        before = self._ridden[2] if again and self._ridden is not None and len(self._ridden[2]) == len(path) else 0.0
        along, fallback = self._profile(op["id"], path, lift), lift
        ride = None if along is None else np.maximum(along[1], self._ride[1] + before if again else -np.inf)
        if ride is not None:   # the stroke rides its skin along its path: its least as the pen's, the rest per point
            lift = float(ride.min())
        self._ridden = None if ride is None or np.ptp(ride) < 1e-5 else ({o["id"] for o in ops}, path, ride - lift)
        self._ride, self._trim_cap = (op["id"], lift), cap
        self._say_held(op["id"], max(read) if own else None)
        if ride is not None:
            part, setup, self._set_up_for = along[0], self._set_up_for == op["id"], ""
            self.event(Event.KIND_PAGE, f"track: {op['id']} rides its skin: read along "
                       f"{np.isfinite(part).mean() * 100:.0f}% of its path, {np.nanmin(part) * 1e3:+.2f}.."
                       f"{np.nanmax(part) * 1e3:+.2f} mm off the field; it rides {lift * 1e3:+.2f}..{ride.max() * 1e3:+.2f}"
                       f" mm off its plan, unread {fallback * 1e3:+.2f}; set up again for it: {'yes' if setup else 'no'}",
                       op["id"])
        elif not read:
            self.event(Event.KIND_PAGE, f"track: no hover read the skin at {op['id']} nor within "
                       f"{self.RIDE_AROUND_M * 1e3:.0f} mm of its path: it rides page.surface.rigid.skin_stop_m "
                       f"{stop * 1e3:.1f} mm higher", op["id"])
        elif lift > 0.0:
            whose = ("its hover" + (f" and {len(read) - len(own)} more along its path" if len(read) > len(own) else "")
                     if own else f"no skin read at its hover; {len(read)} hovers within {self.RIDE_AROUND_M * 1e3:.0f} mm")
            self.event(Event.KIND_PAGE, f"track: {op['id']} rides {lift * 1e3:.2f} mm higher: {whose} read the skin up to "
                       f"{max(read) * 1e3:.2f} mm over the field", op["id"])

    def _marker_ride_fallback(self, op_id: str, rigid: dict) -> list[float]:
        """When a curved hover dropped gauge depth, reuse >= 3 agreeing lifted markers' height gap if within stops."""
        hp = getattr(self.tracker, "hover_print_gap", None)
        if hp is not None and hp[0] == op_id and -float(rigid["skin_stop_under_m"]) <= hp[1] <= float(rigid["skin_stop_m"]):
            return [hp[1]]
        return []

    def _chain(self, program: dict, index: int, from_arc: float = 0.0) -> tuple[list, np.ndarray]:
        """(the stroke and the continuations it joins pen-down, their print points from from_arc as they are planned:
        moved by the print's correction, _dense)."""
        from tatbot_motion.plan import trim_page_path

        ops = [program["ops"][index]]
        for nxt in program["ops"][index + 1:]:
            if nxt.get("op") != "stroke" or not nxt.get("continues"):
                break
            ops.append(nxt)
        snap = self._snap(ops[0])
        chain = [geometry.stroke_points(o if snap is None else snap.corrected(o)[0]) for o in ops]
        chain[0] = trim_page_path(chain[0], from_arc, design=ops[0] if snap is not None else None)
        return ops, _dense(chain)

    def _profile(self, op_id: str, path: np.ndarray, fallback: float):
        """(the skin's part over the field along `path`, NaN unread; the ride at each point) from the skin its hover's
        views read 8-40 mm about the tip (track.Tracker.wide; curved.skin_along, ride_profile); where they read none
        (the pen hides 8 mm about its tip, most of a 10 mm stroke), the page's frames of earlier strokes within
        profile_keep_s, newest first (a page set up again clears them); None with none read."""
        frames, surface = getattr(self.tracker, "wide", []), self.surface()
        own = [w for _, o, w in frames if o == op_id]
        if not own or surface is None or not len(path):
            return None
        from scipy.spatial import cKDTree

        rigid, now = curved.config(self.stack)["rigid"], self.clock.now()
        near, own = float(rigid["profile_near_m"]), np.concatenate([np.reshape(w, (-1, 3)) for w in own])
        path_xy = surface.chart.to_plane(path)
        own_at, own_over = curved._over(surface, own)
        read = curved._skin_at_over(own_at, own_over, path_xy, near)
        sample_idx = np.linspace(0, len(own_at) - 1, min(300, len(own_at))).astype(int) if len(own_at) else []
        own_sub = (own_at[sample_idx], own_over[sample_idx])
        for _t, _, w in sorted((f for f in frames if f[1] != op_id and now - f[0] <= float(rigid["profile_keep_s"])),
                              key=lambda f: -f[0]):   # a lent frame only where it agrees with the own views' skin
            if not (unread := ~np.isfinite(read)).any():
                break
            w_at, w_over = curved._over(surface, w)
            if not len(w_at):
                continue
            un_xy = path_xy[unread]
            if (w_at[:, 0].max() + near < un_xy[:, 0].min() or w_at[:, 0].min() - near > un_xy[:, 0].max()
                    or w_at[:, 1].max() + near < un_xy[:, 1].min() or w_at[:, 1].min() - near > un_xy[:, 1].max()):
                continue
            w_tree = cKDTree(w_at)
            off = curved.lent_off(surface, own, w, near, own_over=own_sub, lent_over=(w_at, w_over), lent_tree=w_tree)
            if off is not None and abs(off) <= float(rigid["profile_agree_m"]):
                read[unread] = curved._skin_at_over(w_at, w_over, un_xy, near, tree=w_tree)
        if not np.isfinite(read).any():
            return None
        return curved.ride_profile(read, np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))], fallback,
                                   rigid)

    OFF_SETUP = (0.006, 3)   # this many stroke ends this far off the plan one way set the page up again: the left
    # forearm's ends read 2.1 mm at most, half of it the wrist's read error there (2026-10-20); 3 mm until every stop
    # was doubled
    OFF_CLEAR_M = 0.002   # a stroke may land this far onto the stencil's border before the page is set up for it

    def _off_plan(self, program: dict, op: dict, index: int, ledger) -> None:
        """Before a stroke, when stencil tracking corrects and the last track.off_plan_count strokes all ended past
        track.off_plan_m from the plan one way (Tracker.off_plan): the page follows the overhead's markers at once
        (_follow_marks); when OFF_SETUP's did, the page is set up again. No pause, nor with the pen at the page."""
        if self.tracker is None or not self.tracker.correcting or op.get("continues"):
            return
        found = self.tracker.off_plan()
        # That waited for every fit and logged it. A skin stop among them is of the page in use, and the follow below
        # retires what that page read (Tracker.drop_skin): a 0.5 mm follow dropped a reading 31 mm from the holds,
        # and a stroke's 25 deg tilt, and the arm travelled on. A frame still with the camera is the follow's own
        # to wait for (_stopped_before_follow).
        if why := self._take_skin_stop(ahead=op["id"]):
            return self._reacquire(program, ledger, why, op["id"])
        if found is None or (self._height() or 0.0) < float(self.motion["approach"]["final_m"]):
            return
        far = self.tracker.off_plan(*self.OFF_SETUP)
        mean, ends = far or found
        read = ", ".join(f"{op_id} {np.linalg.norm(off) * 1e3:.1f}" for op_id, off in ends)
        read = f"the last strokes ended off the plan ({read} mm; {mean[0] * 1e3:+.1f} {mean[1] * 1e3:+.1f} mm on average)"
        if far is not None:
            return self._reacquire(program, ledger, f"{read}, each past {self.OFF_SETUP[0] * 1e3:.0f} mm", op["id"])
        if not (self.marks is not None and self._follow_marks(program, ledger, op["id"], 0.0, f" ({read})")):
            self.event(Event.KIND_PAGE, f"track: {read}: the field follows them", op["id"])

    def _off_clear(self, program: dict, op: dict, index: int, ledger) -> None:
        """Before a stroke that the strokes' consistent offset from the plan (Tracker.off_plan) would carry past the
        print's clear area by more than OFF_CLEAR_M the page is set up again, rather than draw on the stencil's border;
        never a pause (2026-10-20: no keys for decisions). Tracking that only logs measures where strokes land."""
        clear = (program.get("page") or {}).get("clear_m")
        if self.tracker is None or op.get("continues") or not clear:
            return
        found = self.tracker.off_plan()
        if found is None:
            return
        mean = found[0]
        points = np.asarray(op["points_m"], float)[:, :2] + mean
        past = float(max(np.abs(points[:, 0]).max() - clear[0] / 2, np.abs(points[:, 1]).max() - clear[1] / 2))
        if past <= self.OFF_CLEAR_M:
            return
        self._reacquire(program, ledger, f"clear area: the strokes land {mean[0] * 1e3:+.1f} {mean[1] * 1e3:+.1f} mm off "
                        f"the plan, which would carry this stroke {past * 1e3:.1f} mm onto the stencil's border", op["id"])

    def _measure_over(self, op: dict, name: str, plan_xy, travel, from_arc: float, ledger,
                      *, at_start: bool = True, first: bool | None = None, look: float = 0.0) -> str | None:
        """Travel to the hover over op's start (the pre-planned travel first), then the tracker's verdict there; right
        after op's own hold (_stroke_hold), read where the hold left the arm over that start, with no travel: a lift
        then a travel back down to the same place was the owner's "high-low-high-low" (2026-11-19). `first`: the view
        is its hover's first, wherever it looks from (the one over the start, `at_start`, unless said)."""
        first = at_start if first is None else first
        held, self._held_for = at_start and self._held_for == op["id"], ""
        if not held:
            snap = self.tracker.snapshot() if self.tracker.correcting else None
            planned = [travel] if travel is not None else []

            def make_travel():
                if first:   # move calls this again after a failed travel and Continue
                    self._hovered(op)
                return planned.pop() if planned else self.plan_hover(op, self.io.seed(), snap, from_arc, look)

            self.move(make_travel, P.PHASE_TRAVEL, f"{op['id']} hover", ledger)
            self.trim_end = 0.0   # a travel carries no pen trim
        elif first:   # already at the hold: the measurement starts here
            self._hovered(op)
        if first:   # a hover's first view: what an earlier hover found under this stroke's id vouches for none
            self.tracker.hover_begins()
        return self.tracker.at_hover(name, op["id"], plan_xy)

    def _past_reach(self, setup: np.ndarray, current: np.ndarray | None) -> bool:
        """With stencil tracking correcting, whether the overhead sees the sheet moved past what the wrist fit reaches
        from the page set up at `setup` (track.reach_m, reach_rad), or has no fresh pose (None) to say it has not."""
        if not self._corrects():
            return False
        cfg = self.stack["page"]["track"]
        return current is None or geometry.page_moved(setup, current, float(cfg.get("reach_m", 0.010)),
                                                      float(cfg.get("reach_rad", 0.05)))

    def _corrects(self) -> bool:
        """Stencil tracking corrects strokes for a moved sheet (page.track.mode correct) with a wrist camera to read
        it by (the rig's, or a wrist port's)."""
        return (self.stack["page"].get("track") or {}).get("mode") == "correct" and self.tracks()

    def tracks(self) -> bool:
        """Whether a wrist camera can read the print through a draw: the rig's (sensing.wrist real) or a wrist port's."""
        return self.sensing.wrist == "real" or self.wrist_port is not None

    def _constellation_may_have_left(self) -> bool:
        """True when stencil tracking corrects and the overhead cannot vouch for the constellation at its newest
        exposure since `_unseen_since()`: empty history, reported lost (or a newer unread exposure), an unalignable
        or under-marker newest exposure, or a newest pose past reach."""
        if not self._corrects():
            return False
        rows = self._fresh_constellation_obs(self._unseen_since())
        if not rows or not self._overhead_latest_read(rows[-1][0]):
            return True
        newest = [pose for t, pose in self._constellation_exposure_poses(rows, min_markers=2) if t == rows[-1][0]]
        if not newest or any(pose is None for pose in newest):
            return True
        base = self.overhead if self.overhead is not None else self.camera
        return any(self._past_reach(self.page_overhead(), pose @ base) for pose in newest)

    def _sheet_may_have_left(self, program: dict | None = None, ledger=None) -> bool:
        """After a hover found no print: the overhead's pose, measured within page.max_lost_s (the arm over the page
        hides it), moved past the wrist fit's reach; else most of its poses measured since the pen last left the
        page (a sheet moves under the pen or a hand, and the overhead sees it at every dip) past it; or no such pose.
        The 5 s rule alone set a half-skin up again three times in 25 ops (2026-10-06): its print reads poorly at
        the page's foot, and every hover there found the last overhead pose half a minute old, from the dip. With
        the print's markers kept at setup: no reading of them since the pen left the page, or the watch reads the
        sheet moved once a move not yet held is waited out (_waited); the pose's tilt read 53 of 53 still forearm
        poses past reach (2026-10-19)."""
        if self._is_constellation_active(program):
            return self._constellation_may_have_left()
        if self.marks is not None:
            return self._corrects() and (not self._fresh_skin_moves(self._unseen_since())
                                         or self._seen_off(self._drawing(program)) is not None
                                         or self._waited(program, ledger)[0] is not None)
        newest = self.node.camera_page(self.arm)
        lost = float(self.stack["page"].get("max_lost_s", 5.0))
        setup = self.page_overhead()
        if newest is not None and geometry.stale_page(newest[1], lost) is None:
            return self._past_reach(setup, newest[0])
        since = getattr(self.node, "measured_pages", lambda *a: [])(self.arm, max(self.inked_at, self.overhead_at))
        if since:
            return 2 * sum(self._past_reach(setup, pose) for pose in since) > len(since)
        return self._past_reach(setup, None)

    def _unseen_since(self) -> float:
        """From when the overhead's readings of the print's markers say where the sheet is under a hover that read no
        print: since that hover began to measure, the pen last left the page and the page was set up. A reading from
        before the hover vouches for nothing it saw: a sheet pushed 57 mm as the pen left its stroke (2026-11-14) was
        read 5 mm on its way, the hover and its second view found no marker, and the next stroke was drawn where the
        print had been."""
        return max(self.inked_at, self.overhead_at, self._hover_at, self._skin_since)

    def _seen_off_constellation(self, points) -> str | None:
        poses = self._constellation_overhead_poses(self._unseen_since())
        if len(poses) < 3:
            return None
        t_now = self._median_se3([p for _, p in poses])
        shift, rise, turn = self._constellation_delta(t_now, points)
        if shift > self._watch()["off_m"]:
            return f"constellation overhead reads the sheet {shift * 1e3:.1f} mm off the page"
        if rise > self.WATCH_RISE_M:
            return f"constellation overhead reads the sheet {rise * 1e3:+.1f} mm along its normal"
        if turn > self.MOVED_RAD and not self._wrist_level(poses[-2][0]):
            return f"constellation overhead reads the sheet tilted {np.degrees(turn):.1f} deg"
        return None

    def _seen_off(self, points) -> str | None:
        """Where the overhead's readings of the print's markers since the newest hover began (three at least) put the
        sheet, when their median stands past the watch's off_m from where the page follows it at `points`, risen past
        WATCH_RISE_M, or tilted past MOVED_RAD; None otherwise. The watch's own verdict waits for a move to hold gate_s
        and hold_s: a skin pushed 138 mm seconds before a hover (2026-11-14) left its medians on the old place, the
        hover found no marker, and a 46 s stroke was drawn there with the sheet in the overhead's plain view."""
        if self._is_constellation_active():
            return self._seen_off_constellation(points)
        return watch.seen_off(
            self._timed_moves(self._unseen_since()),
            self._followed(),
            points,
            off_m=self._watch()["off_m"],
            rise_m=self.WATCH_RISE_M,
            moved_rad=self.MOVED_RAD,
            wrist_level=self._wrist_level,
        )

    def _hovered(self, op: dict) -> None:
        """The hover over op's start begins to measure: the overhead's readings from here on speak for it
        (_unseen_since) and for op's approach (_approach_slide)."""
        self._hover_at, self._hover_op = self.clock.now(), op.get("id") or ""

    def _approach_slide(self, op: dict, *, from_hover: bool = True):
        """Watch new overhead exposures for a slide beyond the approaching stroke's stop bound: from dispatch, or, for
        the stroke whose own hover read it, from when that hover began to measure (_unseen_since). An exposure taken
        after the hover's wrist frame and before dispatch is otherwise read by nothing: a sheet carried back as the
        hover over it passed (sim2 mini-away, half-v4) read 28 mm off in the exposure before dispatch, unread, and the
        pen came down until the next one, a second later, read it 191 mm off. Only a hover of this pass over op's start
        counts (_over_start and _drop_skin forget the last); `from_hover` False watches from dispatch whatever hovered."""
        since = self._marker_cursor()
        if from_hover and self._hover_op and self._hover_op == op.get("id"):
            since = min(since, self._unseen_since())
        points = np.asarray(op["points_m"], float)

        def check(*, advance: bool = True):
            nonlocal since
            for stamp, off in self._approach_offsets(since, points):
                if advance:
                    since = stamp
                if off > self._stop_m():
                    return f"the overhead read the print {off * 1e3:.1f} mm off the approaching stroke"
            return ""

        return check

    def _approach_offsets(self, since: float, points):
        """One lateral offset per eligible exposure, in timestamp order."""
        if self._is_constellation_active():
            for stamp, pose in self._constellation_overhead_poses(max(since, self.overhead_at, self._wrist_led)):
                yield stamp, self._constellation_watch_move(pose, points)[0]
        elif self._watched:
            for stamp, move in self._timed_moves(since):
                yield stamp, geometry.apart(move[2], self._followed(), points)

    def _marker_cursor(self) -> float:
        """The ROS overhead has a separate exposure clock. Single-clock ports date markers directly."""
        if self._is_constellation_active():
            return getattr(self.node, "constellation_cursor", self.clock.now)()
        return getattr(self.node, "marker_cursor", self.clock.now)()

    def _retire_markers(self) -> float:
        """Close the old marker window on the session clock and the ROS exposure clock."""
        since = self._marker_cursor()
        if self._is_constellation_active():
            if retire := getattr(self.node, "retire_constellation", None):
                retire()
                self._constellation_retired_at = self.clock.now()
            return since
        if retire := getattr(self.node, "retire_page", None):
            retire()
        return since

    def _fresh_skin_moves(self, since: float) -> list:
        """Markers eligible to vouch for unread skin. Both dates must place them on the current page."""
        return watch.fresh_skin_moves(
            self._timed_moves(max(self._skin_since, since)),
            self.clock.now(),
            getattr(self.node, "first_marker_after_retirement", None),
        )

    def _constellation_overhead_vouches(self, points, since: float | None = None) -> bool:
        """Whether the overhead's newest exposure since `since` has the sheet where the page follows it at `points`.

        Decided on one read of the history: every exposure at the newest stamp must lay on the reference and sit
        within page.track.stop_m, WATCH_RISE_M and MOVED_RAD. The node's own latest reading must be that exposure:
        a loss reported since (the overhead's `lost`, which keeps no history row) or a newer reading refuses."""
        rows = self._fresh_constellation_obs(self.inked_at if since is None else since)
        if not rows or not self._overhead_latest_read(rows[-1][0]):
            return False
        newest = [pose for t, pose in self._constellation_exposure_poses(rows, min_markers=2) if t == rows[-1][0]]
        if any(pose is None for pose in newest):
            return False
        for pose in newest:
            shift, rise, turn = self._constellation_delta(pose, points)
            if not (shift <= self._stop_m() and rise <= self.WATCH_RISE_M and turn <= self.MOVED_RAD):
                return False
        return True

    def _overhead_latest_read(self, newest_t: float) -> bool:
        """True unless the node reports its overhead lost, or a reading newer than `newest_t`, right now. A port
        that reports no latest reading defers to its history alone."""
        latest = getattr(getattr(self, "node", None), "constellation_overhead", None)
        if not callable(latest):
            return True
        obs = latest(self.arm)
        if obs is None:
            return False
        at = getattr(obs, "captured_at", None)
        return at is None or float(at) <= newest_t

    # A stroke that skips its look travels at the standoff over skin nothing has read since the last stroke: a fixture
    # rolled 8 deg in that gap rose under the travel, and the pen stood 9.74 mm from it, not the 10 mm it keeps until
    # the skin is read again (sim2 test_tilt_move, 2026-11-22; with the look, 15 mm higher, it kept them). The
    # overhead reads the print about once a second: its newest reading since the stroke ended vouches for the gap.
    def _overhead_vouches(self, points, since: float | None = None) -> bool:
        """Whether the overhead read the print's markers since `since` (the last stroke's end by default) and its
        newest reading has the sheet where the page follows it at `points`: within page.track.stop_m, WATCH_RISE_M
        and MOVED_RAD. False with no such reading (the arm in its way, a print it no longer reads): it vouches for
        nothing then."""
        if self._is_constellation_active():
            return self._constellation_overhead_vouches(points, since)
        timed = self._fresh_skin_moves(self.inked_at if since is None else since) if self.marks else []
        return watch.overhead_vouches(
            timed,
            self._followed(),
            points,
            stop_m=self._stop_m(),
            rise_m=self.WATCH_RISE_M,
            moved_rad=self.MOVED_RAD,
        )

    # The overhead reads a tilt from its markers' ranges with the arm over the sheet: on a koi's still print it read
    # 5.8 and 5.6 deg as two strokes began, each stopped and the page set up afresh (1.5 min each), while the wrist,
    # 60 mm over the same skin, read it 0.2-0.5 deg off the field through those strokes and 3.6 deg at most in 2006
    # readings (ros-draw run 0f57, 2026-11-21). A sheet that does tilt under the pen is the wrist's to read: its next
    # frame, page.track.stroke_s on, stops the stroke (_moved_turn), and its look and hover a stroke not yet down.
    # The wrist's reading must be no older than the overhead's that read the tilt: one from before them says nothing
    # of a sheet rolled since. A fixture rolled 8 deg between two strokes (sim2 test_tilt_move) was overruled by the
    # last stroke's level reading until the next frame, and the pen came 9.74 mm from the skin, not the 10 mm it keeps.
    LEVEL_S = 10.0

    def _wrist_level(self, since: float) -> bool:
        """Whether the wrist read the skin at or after `since` (the overhead's tilt-veto threshold) and within
        LEVEL_S, and found it under half MOVED_RAD off the field: the overhead's tilt, read from farther and past
        the arm, then says nothing (_seen_off)."""
        ok, rewound = watch.wrist_level(
            self._skin_level,
            self.clock.now(),
            since,
            level_s=self.LEVEL_S,
            moved_rad=self.MOVED_RAD,
        )
        if rewound:
            self._skin_level = (-np.inf, 0.0)
        return ok

    def page_overhead(self) -> np.ndarray | None:
        """What the overhead's later poses are compared with: its own pose of the sheet the page in use stands for, its
        pose at setup (not the page the wrist located from it: 7.5 mm apart on a half-skin, 2026-10-06, the
        overhead's bias, not a move) carried by the slides the page has followed since."""
        base = self.overhead if self.overhead is not None else self.camera
        return None if base is None else self._slid_overhead() @ base

    # Historically a fast re-lock laid the page on the tracker's pose, fused of a wrist view and the overhead; the
    # overhead's later alignments were then held against that pose, not against the overhead's own as the re-lock began.
    # Two recorded re-locks stood 2.6 mm and 6.4 deg (all but 1.1 deg of it tilt, which two close stickers do not show
    # the overhead) and 8.5 mm and 3.7 deg from it: past the 5 mm and 5 deg a needle's draw stops at, on a sheet that
    # had not moved, and the first was read "6.4 deg from the page" by the next watch (2026-12-10). The difference is
    # the two readers', not a move, and it rides with the sheet: it is kept in the sheet's frame (_overhead_held) and
    # laid over whatever the page follows after.
    def _slid_overhead(self) -> np.ndarray:
        """slid as the overhead reads it: what its later alignments of the reference are compared with."""
        return self.slid @ self._overhead_held

    WATCH_POSES = 5   # the overhead's newest measured poses _watch_sheet judges by; most of them must agree

    def _watch_sheet(self, program: dict, op: dict, from_arc: float, ledger) -> None:
        """Before a stroke descends, its pen lifted, the page follows the sheet: by the print's markers when kept
        (_follow_marks), otherwise by overhead pose when hover stops are off (_follow_overhead). With at least
        three of the five newest poses, a majority beyond either follow_max limit triggers another set-up.
        For a flat page, stack.yaml sets the limits to 20 mm and 0.2 rad (10 mm and 0.1 rad if omitted).
        A curved page uses page.surface's limits, 24 mm and 0.42 rad. Below a majority, the median slide is
        followed once the unfollowed shift or turn reaches follow_m or follow_rad (flat 1.5 mm or 0.015 rad,
        curved 12 mm or 0.21 rad). On 2026-10-06 needle drag slid a half-skin 15 mm and 6 deg over 20 strokes;
        replayed, following closed the drift between jumps (0.2-0.9 mm against 1.2-2.2)."""
        if op.get("continues") or from_arc > 0 or not self._corrects() or self._is_constellation_active(program):
            return
        if self.marks is not None:
            self._follow_marks(program, ledger, op["id"])
        elif not self._hover_on():
            self._follow_overhead(program, op, ledger)

    def _follow_marks(self, program: dict, ledger, op_id: str, least: float | None = None, why: str = "") -> bool:
        """The page follows the markers' drift (sheet_slide) once its unfollowed part moves the drawing past
        page.track.watch follow_m (`least`) or turns past follow_rad (_follow_sheet; below, the filter carries it).
        An inking pen's curved page past _rolled's limit, or with page.track.stop_m enabled any unfollowed move past
        stop_m or MOVED_RAD, retracts and sets up afresh instead of following in place. True when the page moved."""
        slide, cfg = self.sheet_slide(), self._watch()
        if slide is None:
            return False
        step = slide @ np.linalg.inv(self.slid)
        moved, turn = self._moved_at_drawing(program, step), _yaw(step)
        if moved <= (cfg["follow_m"] if least is None else least) and abs(turn) < cfg["follow_rad"]:
            return False
        # A roll sets the page up whatever its frames read: it retracts at once, none of them waited for first.
        if (rolled := self._rolled(program, slide, op_id)) and self.motion["pen"]["mode"] != "hover":
            return self._reacquire(program, ledger, rolled, op_id) or True
        stop = self._track_stop_m()
        if stop and (moved > stop or abs(turn) > self.MOVED_RAD):
            self._reacquire_move(program, ledger, f"the overhead's markers put the sheet {moved * 1e3:.1f} mm, "
                                 f"{np.degrees(turn):+.1f} deg from the page" + why, op_id)
            return True
        if self._stopped_before_follow(program, ledger, op_id):
            return True
        self._follow_sheet(slide, ledger, op_id, why + (f" (inking, {rolled}: set up)" if rolled else ""))
        return True

    def _moved_at_drawing(self, program: dict, step: np.ndarray) -> float:
        """How far `step` (a move of the page in use, in the arm base) moves the drawing's farthest corner (m)."""
        used, points = self.used(), self._drawing(program)
        at = used @ np.c_[points, np.zeros(len(points)), np.ones(len(points))].T
        return float(np.max(np.linalg.norm((step @ at - at)[:3], axis=0)))

    def _stopped_before_follow(self, program: dict, ledger, op_id: str) -> bool:
        """Before the page follows the sheet (_follow_sheet, asked by each of its callers): every frame taken on the
        page in use read and logged, each waited for (Tracker.finish, the wait the follow's own retirement makes,
        Tracker.drop_skin), and a skin stop among them (_take_skin_stop) acted on while that page is still the
        executor's: set up afresh (_reacquire) and True, the page not moved by the slide and nothing travelled over
        it. A frame still being grabbed as a stopped stroke's next approach began was first logged by the follow's
        wait, its skin tilted 25 deg or its print 31 mm from the holds, and retired on the next line: the arm
        travelled to its look over a page moved 0.5 mm. A fit that fails in the wait ends the goal with its error,
        the page as it was, as it did from the follow's."""
        getattr(self.tracker, "finish", lambda: None)()
        why = self._take_skin_stop(ahead=op_id)
        if why or self._heading_deg is not None:
            self._reacquire(program, ledger, why or "the sheet moved from the prescribed heading's setup", op_id)
            return True
        return False

    # Why a curved page should not follow `slide` from its holds: a print turned round the arm (its skin's shape staying;
    # the overhead reads it alike) would stand the skin past page.track.watch roll_m over the strokes from op_id on, the
    # needle that much deeper. None on a flat page, or within it.
    def _rolled(self, program: dict, slide: np.ndarray, op_id: str = "") -> str | None:
        surface, uv = self.surface(), self._stroke_uv(program, op_id)
        if surface is None or not len(uv):
            return None
        frame = np.linalg.inv(self.slid) @ self.used()   # the page the holds measured
        plan, _ = surface.moved(slide @ frame).lift(uv)
        if hasattr(surface, "height"):
            local = (np.linalg.inv(frame) @ np.c_[plan, np.ones(len(plan))].T)[:3]
            over = float(np.max(surface.height(local[:2].T) - local[2]))
        else:
            over = float(np.max(-surface.heights_over(plan)))
        moved = (np.linalg.inv(frame) @ slide @ frame)[:2, 3]
        return None if over <= self._watch()["roll_m"] else (
            f"the overhead sees the sheet {moved[0] * 1e3:+.1f} {moved[1] * 1e3:+.1f} mm from its holds: a print turned round "
            f"the arm reads alike and would stand the skin {over * 1e3:.1f} mm over the followed strokes, so the holds measure which")

    # Up to 400 stroke points (page metres) of the program's ops from op_id on (all without it).
    @staticmethod
    def _stroke_uv(program: dict, op_id: str = "") -> np.ndarray:
        ops = program["ops"][next((k for k, o in enumerate(program["ops"]) if o.get("id") == op_id), 0):]
        uv = np.array([p[:2] for o in ops if o.get("op") == "stroke" for p in o["points_m"]], float).reshape(-1, 2)
        return uv[np.linspace(0, len(uv) - 1, min(len(uv), 400)).astype(int)]

    def _follow_overhead(self, program: dict, op: dict, ledger, why: str = "", turn_rad: float | None = None) -> str | None:
        """The page follows the overhead's measured slide by its poses (_watch_sheet, a page whose print's markers are
        not kept): 'set up' when most of its newest poses put the sheet past track.follow_max_m or follow_max_rad,
        or, with page.track.stop_m enabled, when the unfollowed part moves the drawing past stop_m or turns past
        MOVED_RAD (retract, wait, set up afresh, as _follow_marks does); 'followed' when the unfollowed part passed
        follow_m or its turn passed turn_rad (track.follow_rad by default), else None (fewer than three poses since
        setup, or the sheet where the page is)."""
        frame, moves = self._slides() if self.camera is not None else (None, [])
        if len(moves) < 3:
            return None
        page, cfg = self.page_overhead(), self.stack["page"]["track"]
        if self._curved():   # the overhead's match on a raised surface is coarser: curved.WATCH
            cfg = {**cfg, **{k: v for k, v in curved.config(self.stack).items() if k.startswith("follow")}}
        now = [frame @ m @ np.linalg.inv(frame) @ np.linalg.inv(self.slid) @ page for m in moves]   # each reading's page
        past = [p for p in now if geometry.page_moved(page, p, float(cfg.get("follow_max_m", 0.010)),
                                                      float(cfg.get("follow_max_rad", 0.1)))]
        if 2 * len(past) > len(moves):
            far = past[-1]
            shift = float(np.linalg.norm(far[:3, 3] - page[:3, 3])) * 1000
            turn = float(np.degrees(geometry.rotation_angle(page, far)))
            self._reacquire_move(program, ledger, f"the overhead sees the sheet {shift:.1f} mm, {turn:.1f} deg from "
                                 f"where the page was set up ({len(past)} of its newest {len(moves)} readings past)",
                                 op["id"])
            return "set up"
        slide = self.sheet_slide()
        step, used = slide @ np.linalg.inv(self.slid), self.used()
        moved = float(np.linalg.norm((step @ used)[:2, 3] - used[:2, 3]))
        turn_rad = float(cfg.get("follow_rad", 0.015)) if turn_rad is None else turn_rad
        if moved < float(cfg.get("follow_m", 0.0015)) and abs(_yaw(step)) < turn_rad:
            return None
        stop, far = self._track_stop_m(), self._moved_at_drawing(program, step)
        if stop and (far > stop or abs(_yaw(step)) > self.MOVED_RAD):
            self._reacquire_move(program, ledger, f"the overhead's poses put the sheet {far * 1e3:.1f} mm, "
                                 f"{np.degrees(_yaw(step)):+.1f} deg from the page" + why, op["id"])
            return "set up"
        if self._stopped_before_follow(program, ledger, op["id"]):
            return "set up"
        self._follow_sheet(slide, ledger, op["id"], why)
        return "followed"

    def _follow_sheet(self, slide: np.ndarray, ledger, op_id: str, why: str = "", seen: str = "the overhead sees") -> None:
        """Move the page in use by the part of the sheet's measured slide it has not followed (no touches, no holds:
        the overhead measures a slide to ~1-2 mm though its own pose is several mm off the print; `seen` says who
        measured it), recorded as a page row so a resume takes the page where it went. It retires what the page read
        (_drop_skin): its callers ask for a skin stop among that first (_stopped_before_follow)."""
        step, old = slide @ np.linalg.inv(self.slid), self.used()
        self._drop_skin()
        self.correction = np.linalg.inv(self.camera) @ step @ self.camera @ self.correction
        self.slid = slide
        self.stop_preplan()
        self._chain_snap = self._correction = None
        new = self.used()
        d = np.linalg.inv(old) @ new
        self.page_record.update(used=new.tolist(), correction=self.correction.tolist(),
                                overhead=self.page_overhead().tolist(), slid=self.slid.tolist())
        self.page_record.setdefault("followed", []).append({"t": self.clock.utc(), "slide": slide.tolist()})
        if self.placed is not None:
            self.placed = self._place(new)
        ledger.append("page", self.arm, page=self.page_record, workspace=self.workspace())
        self.event(Event.KIND_PAGE, f"track: {seen} the sheet move {d[0, 3] * 1e3:+.1f} {d[1, 3] * 1e3:+.1f} mm, "
                   f"{np.degrees(_yaw(d)):+.1f} deg: the page follows it{why}", op_id)

    # A shift past page.track.stop_m or a turn past MOVED_RAD at a hover triggers fresh set-up on both curved and
    # flat pages. Within both limits, the filter corrects the stroke points until the filter's sheet has stood past
    # page.track.fold_m off the page at FOLD_HOVERS hovers in a row, agreeing within FOLD_AGREE_M: then the page
    # follows it too. A 22 deg turn followed on a 4-marker reading left the filter's sheet 4-6 mm off the page, under
    # stop_m, for 24 strokes and 4.5 min (2026-11-18): each stroke landed within ~1 mm on its correction, but the page
    # and the skin's field riding on it stood 5 mm off the skin under the pen, until a carry reset it.
    FOLD_HOVERS, FOLD_AGREE_M = 3, 0.001

    def _follow_filter(self, program: dict, ledger, op_id: str) -> bool:
        """Handle the unfollowed part of PageFilter.sheet() at an accepted hover. With stop_m enabled, a shift
        past stop_m or a turn past MOVED_RAD retracts and sets up afresh on both curved and flat pages.
        Otherwise _standing can trigger a follow after FOLD_HOVERS consistent offsets past fold_m. Return True
        when the hover needs to measure the page again."""
        track = self.stack["page"].get("track") or {}
        stop = self._track_stop_m()
        setup_slid = np.asarray(self._setup_slid, float)
        slid_rel = self.slid @ np.linalg.inv(setup_slid)
        frame = np.linalg.inv(slid_rel) @ self.used()   # the page set up, its follows out
        sheet = curved.in_plane(self.tracker.field.sheet())
        seed_sheet = self._constellation_seed_sheet
        if self._is_constellation_active() and seed_sheet is not None:
            sheet = sheet @ np.linalg.inv(seed_sheet)
        slide_rel = frame @ sheet @ np.linalg.inv(frame)
        step, points = slide_rel @ np.linalg.inv(slid_rel), self._drawing(program)
        slide = slide_rel @ setup_slid
        at = self.used() @ np.c_[points, np.zeros(len(points)), np.ones(len(points))].T
        off = (step @ at - at)[:3]
        moved, turn = float(np.max(np.linalg.norm(off, axis=0))), abs(_yaw(step))
        seen = "the wrist's readings agree"
        if not stop or (moved <= stop and turn <= self.MOVED_RAD):
            if not self._standing(op_id, off, moved, float(track.get("fold_m", 0.0))):
                return False
            seen = (f"the filter's sheet has stood {moved * 1e3:.1f} mm off the page at {self.FOLD_HOVERS} hovers in a "
                    "row, under page.track.stop_m: the wrist's readings agree")
        else:   # past stop_m or MOVED_RAD: stop, retract, wait, set up afresh (_reacquire)
            hover_markers = getattr(self.tracker, "last_hover_markers", None)
            if self._is_constellation_active() and hover_markers is not None and hover_markers < 2:
                self.event(Event.KIND_PAGE,
                           f"track: {hover_markers}-marker constellation hover put the sheet {moved * 1e3:.1f} mm, "
                           f"{np.degrees(_yaw(step)):+.1f} deg from the page; keeping current page "
                           "(need >=2 markers to retract)", op_id)
                return False
            self._reacquire_move(program, ledger, f"the wrist's readings put the sheet {moved * 1e3:.1f} mm, "
                                 f"{np.degrees(_yaw(step)):+.1f} deg from the page", op_id)
            return True
        if self._stopped_before_follow(program, ledger, op_id):
            return True
        self._follow_sheet(slide, ledger, op_id, ", its skin with it", seen=seen)
        self.tracker.followed()
        self._wrist_led = self.clock.now()
        return True

    def _standing(self, op_id: str, off: np.ndarray, moved: float, fold: float) -> bool:
        """The filter's sheet has stood past `fold` (page.track.fold_m) off the page in use at the last FOLD_HOVERS
        hovers, this one (`op_id`'s, its newest reading counting) the last, each within FOLD_AGREE_M of it at the
        drawing (`off`, 3 x N in the arm base); never with fold 0. A hover under it, or a page moved since, starts the
        count again."""
        used = self.used()
        if not fold or moved <= fold:
            self._stood = []
            return False
        self._stood = [*[(o, u, a) for o, u, a in self._stood if o != op_id and np.allclose(u, used)],
                       (op_id, used, off)][-self.FOLD_HOVERS:]
        if len(self._stood) < self.FOLD_HOVERS or any(
                np.max(np.linalg.norm(a - off, axis=0)) > self.FOLD_AGREE_M for _, _, a in self._stood):
            return False
        self._stood = []
        return True

    def _recent_poses(self) -> list:
        """The overhead's newest measured poses of the page (WATCH_POSES of them) since the page was set up."""
        return getattr(self.node, "measured_pages", lambda *a: [])(self.arm, self.overhead_at)[-self.WATCH_POSES:]

    def _slides(self) -> tuple[np.ndarray | None, list]:
        """(a page frame, the sheet's move since setup by each of the overhead's newest readings in it: the sheet now =
        frame @ move @ frame^-1 @ the sheet then). With the print's markers kept, each reading's markers' move
        (_mark_moves) in-plane on the page they were kept on (the page in use less the slides it followed), no pose
        read: the overhead's tilt and height are a plane's over a curved skin. Else its poses against its own at setup."""
        if self.marks is not None:   # their page.track.watch follow_s median (a gap holds the newest)
            return np.linalg.inv(self.slid) @ self.used(), [curved.in_plane(m[2]) for m in geometry.window(
                self._timed_moves(max(self.overhead_at, self._wrist_led)), self._watch()["follow_s"])]
        base = self.overhead if self.overhead is not None else self.camera
        return base, [] if base is None else [np.linalg.inv(base) @ pose for pose in self._recent_poses()]

    def sheet_slide(self) -> np.ndarray | None:
        """The sheet's slide since setup in the arm base as the overhead measures it (a 4 x 4: the sheet now = it @ the
        sheet then), in-plane: of each reading's move (_slides) the page centre's displacement and the turn in its own
        page frame, their medians, so a turn read in whole degrees is paired with the slide at the centre, never about
        the base's origin 0.3 m away; None with no reading since setup."""
        if self._is_constellation_active():
            return None
        frame, moves = self._slides()
        return _median_pose(frame, [frame @ m for m in moves]) @ np.linalg.inv(frame) if moves else None

    def _start_tracking(self, program: dict, ledger, since: float) -> None:
        """Stencil/constellation tracking from set-up holds made after `since`: an ungaugeable tool without an
        active constellation disables wrist tracking; with an active constellation, wrist cameras still track peripheral
        flanking stickers without probing the skin under the tool."""
        self._track_since = since
        constellation_on = (hasattr(self, "_is_constellation_active")
                            and self._is_constellation_active(program)
                            and self._constellation_ref is not None)
        if self._ungaugeable() and not constellation_on:
            self.tracker = None
            self.event(Event.KIND_PAGE, "track: the fitted tool hides the skin by its tip from the wrist cameras; not "
                       "tracking: the strokes go on the touched page, the overhead watching it between them")
            return
        self.tracker = track.Tracker.start(self, since=since, centre=self._drawing(program)[-1])

    # A curved page set up again mid-draw, for a move read at a stroke's hold (SheetMoved), by a
    # hover past page.track.stop_m (_follow_filter), by the overhead's watch or for any other reason, is set up as a
    # set-up's move sets it up (_set_up; the owner, 2026-11-19: "the robot arm should stop, then retract up, and wait
    # for it to come back"): the arm lifts off, clears the overhead's view and waits until the sheet is still, and the
    # page is set up afresh where it lies, nothing of the page before it kept or carried (no re-track, no kept page,
    # no blind prior: setup_page), the stroke then holding on it (_rehover). The owner: "You can't just assume that
    # previous positions are safe to travel to once the skin has moved ... I moved the skin up by 5cm and then that
    # would have resulted in collision." Run 3ff2 (2026-11-19) held again where the old page had the stroke's start, at
    # its old height, three times: the skin had come up ~5 mm, read 4.66-4.86 mm under the tip.
    def _reacquire_move(self, program: dict, ledger, why: str, op_id: str = "") -> None:
        """Retract, wait and acquire a fresh constellation after confirmed motion. With page.track.stop_m enabled,
        a flat marks page also requires a fresh setup."""
        if self._is_constellation_active(program) or self._track_stop_m():
            self._afresh = True
        self._reacquire(program, ledger, why, op_id)

    def _confirm_off(self, why: str) -> None:
        """The pen is out (the retract or lift above went first, unwaited); the switch's fresh reply to the off asked
        for at the stop must come, up to machine.confirm_s, before any set-up brings the pen back over the skin. A
        switch that does not confirm it ends the run there, the pen clear (machine.require_off). Skipped for
        non-tattooing tools (no stroke_mm, pen.machine False, and the switch was never turned on)."""
        if self.machine is None:
            return
        was_on = bool(self.machine.on)
        self.machine_off()
        if not (was_on or self._machine_powered()):
            return
        if not (self.machine.wait(False, self._confirm_s()) and self.machine.is_off()):
            raise RuntimeError(f"track: {why}: the machine's switch did not confirm it off within "
                               f"{self._confirm_s():.1f} s after the stop, so the page is not set up again over the "
                               f"skin: {self.machine.why_off()}; the pen is clear, check the switch and draw again")

    def _is_constellation_active(self, program: dict | None = None) -> bool:
        if bool(getattr(getattr(self, "node", None), "page_pose_live", False)):
            return False
        page = (getattr(self, "stack", None) or {}).get("page") or {}
        if page.get("source") == "fixed":
            return False
        prog_kind = ((program or {}).get("page") or {}).get("kind")
        rec_source = (self.page_record or {}).get("source")
        return (page.get("source") == "constellation"
                or prog_kind == "constellation"
                or rec_source == "constellation")

    def _reacquire(self, program: dict, ledger, why: str, op_id: str = "") -> None:
        """Set the page up again mid-draw (the wrist camera is the page setup's while it runs) and start tracking
        again from its gauge holds (_start_tracking). Constellation pages always retract and set up afresh."""
        depth_evidence.trigger(self, op_id, why)
        if self._preparing_depth_series:
            raise SheetMoved(why)  # abandon this approach; its caller journals the move before retracting
        if self._is_constellation_active(program):
            self._afresh = True
        afresh = bool(self._afresh)
        stroke = self._curved() or self._heading_deg is not None or afresh
        self._retracked, self._carry_unread, self._carry_located = None, False, False
        self.event(Event.KIND_PAGE, f"track: {why}; " + ("the arm retracts and waits for the sheet to be still, then "
                   "sets the page up afresh where it lies" if stroke else "setting the page up again"), op_id)
        since = self.clock.utc()
        self.machine_off()
        self.stop_preplan()
        if stroke:   # set up afresh (setup_page)
            self._retract_for_setup(program, ledger)
        else:
            self.lift_off("lift before setting the page up again", ledger)
        self._confirm_off(why)
        self._stop_tracking()
        self._again = True
        self._new_page(program, self._goal_touch, ledger)
        if ledger is not None and hasattr(self, "_preflight_probe_fans"):
            rows = ledger.rows() if hasattr(ledger, "rows") else []
            self._preflight_probe_fans(program, rows, self._draw_start, ledger)
        self._ease_trims(ledger, "the page was set up again")
        self._chain_snap = self._correction = None
        self._start_tracking(program, ledger, since)

    # A resume's carry (_resume_carry, page.track.retrack_m) and its confirmation. A move mid-draw is never carried:
    # it retracts, waits and sets up afresh (_reacquire_move; the light mid-draw re-track that carried a flat page by
    # the overhead's settled marker move was retired with page.track.stop_m, which the rig always sets). A sheet is
    # still once RETRACK_POSES of the overhead's readings stand within RETRACK_STILL_M and RETRACK_STILL_RAD of their
    # median (_still_moves). A carry turns RETRACK_RAD at most: replayed, a mount slid 30 mm and turned 15 deg
    # (2026-10-24) carried 1.4 mm from the holds' page, a forearm turned 19.6 deg 0.8 mm; none turned further.
    RETRACK_POSES, RETRACK_STILL_M, RETRACK_STILL_RAD = 5, 0.002, 0.035
    RETRACK_RAD = 0.35
    # The filter's sheet after a carry the wrist's views located (_locate_carried) starts within RETRACK_SHEET_M and
    # RETRACK_SHEET_RAD: a tilted mini stencil carried 67.5 mm onto the one sheet the overhead read, +7.8 mm along its
    # normal, stood 12.6 and 15.2 mm off at the hover: past the gate of a 3 mm sheet both were held (2026-11-18).
    RETRACK_SHEET_M, RETRACK_SHEET_RAD = 0.003, 0.05

    TILT_MIN_RAD, TILT_MAX_RAD = float(np.radians(1.5)), float(np.radians(35.0))

    def _carry_lift(self, moves, rise: float) -> np.ndarray:
        """A resume carry's part out of the page's plane (_carry_retained): the plane the markers' rises read
        (geometry.median_tilt) tilted between TILT_MIN_RAD and TILT_MAX_RAD, its rise at the page's origin and the
        least turn onto it; else the median rise alone. Under TILT_MIN_RAD a tilt is the readings' own scatter; past
        TILT_MAX_RAD, a misread. A pad tilted ~17 deg carried by its median rise alone read its skin 4.9 mm off the
        field six strokes on (2026-11-18)."""
        plane = geometry.median_tilt(moves)   # rise at the page's origin, slopes: geometry.marks_moved's
        tilt = None if plane is None else float(np.arctan(np.hypot(plane[1], plane[2])))
        if tilt is not None and self.TILT_MIN_RAD <= tilt <= self.TILT_MAX_RAD:
            return geometry.translation([0.0, 0.0, plane[0]]) @ geometry.tilt_matrix(plane[1], plane[2])
        return geometry.translation([0.0, 0.0, rise])

    def _retrack_bend(self) -> float:
        """How far a resume carry's markers may bend off their rigid move (m): page.track.retrack_bend_m,
        else the watch's bend_m. A rigid fake skin's markers read 6.1 mm bent, past bend_m's 6, and a carry the hover
        would have confirmed went to a 2:44 set-up (2026-11-18)."""
        return float((self.stack["page"].get("track") or {}).get("retrack_bend_m", self._watch()["bend_m"]))

    def _retrack_limits(self) -> tuple[float, float]:
        """(m at the drawing, rad of turn) a resume carries the page by: page.track.retrack_m and RETRACK_RAD, and
        for a hovering pen page.track.retrack_hover_m and retrack_hover_rad where set. Each set-up afresh of a skin
        pushed past 50 mm or 20 deg under a rehearsal took about two minutes (2026-11-14, four in one run)."""
        cfg = self.stack["page"].get("track") or {}
        limit, most = float(cfg.get("retrack_m", 0.0)), self.RETRACK_RAD
        if limit and self.motion["pen"]["mode"] == "hover":
            limit, most = float(cfg.get("retrack_hover_m", limit)), float(cfg.get("retrack_hover_rad", most))
        return limit, most

    def _settled_moves(self, program: dict, *, since: float) -> tuple[list, float] | None:
        """A move's wait before the page is set up afresh (_wait_still, the arm already clear of the view): the
        overhead's newest RETRACK_POSES marker moves after `since` within the last gate_s once each stands within
        RETRACK_STILL_M of their median at the drawing and RETRACK_STILL_RAD of its turn, and the first one's time,
        else the wrist's (_fresh_still); waited for up to WAIT_S, None if they never agree. Replayed, the first five
        after a set-up's call read a limb still moving 46 mm off that settled 19 mm off (2026-10-24).
        The arm stays clear when the sheet is still, never going back over the page before the move (the set-up afresh
        measures where it lies), and the wrist cameras count as the overhead does (the owner: a move "recognizable by
        either the overhead or wrist cameras"): each look reads the print from where the arm waits (_wrist_still), the
        sheet is there while any camera read it within retreat_s, and still once WRIST_STILL_READS of those reads
        agree. On a forearm the overhead read the print in 7 of 15 samples with the arm clear, and called it away at
        once after a stop (ros-draw run 9332, 2026-11-19).
        A sheet no camera reads for page.track.away retreat_s is away (a person's limb taken out to stretch,
        2026-11-18): the arm waits clear of the view, however long, with no holds, until it is back and still;
        back but moving, it waits up to away moving_s more, and _away_s says how long it was gone
        (_redip_after_away). Before, 15 s of it set the page up afresh, minutes. With retreat_s set, a sheet
        read in view but moving waits moving_s too, not WAIT_S: an owner still moving a sheet 32.6 mm and 21 deg
        read "nowhere still" at 15 s and was set up afresh, 1:17 of pen up (2026-11-18). Away is counted from
        the last reading of the markers, not from the wait's start: a sheet last read at 16:12:54 was called
        away at 16:13:19, the wait having begun at about 16:13:00 (run 0d44, 2026-11-18). While it is away every
        camera watches for it to come back (_call_back)."""
        pts, gate, away = self._drawing(program), self._watch()["gate_s"], self._away()
        began, said, called = self.clock.now(), self.clock.now(), -np.inf
        wait = max(self.WAIT_S, float(away["moving_s"])) if away["retreat_s"] else self.WAIT_S
        until, gone, self._away_s, reads = began + wait, None, None, []
        while not self.stopping():
            self._note_body(began)
            still = self._fresh_still(program, self._still_moves(pts, max(since, self.clock.now() - gate)), reads, gate)
            if still is not None:
                self._note_body(began, "the stack reads the sheet still")
                self._away_s = None if gone is None else self.clock.now() - gone
                return still
            now = self.clock.now()
            if gone is None and (gone := self._left_at(began, reads[-1][0] if reads else None)) is not None:
                said = now
                self.waiting_sheet = True
                self.event(Event.KIND_PAGE, "no camera reads the sheet: the arm waits clear of it, however long it "
                           "takes, until the sheet is back and still")
            if gone is not None:   # back but not yet still: up to moving_s from its first reading back
                until, said, called = self._while_away(program, gone, said, called, reads)
                now = self.clock.now()
            if now >= until:
                break
            self.clock.sleep(1.0)
        self._note_body(began, "the stack's wait ended without it")
        return None

    BODY_LOG_S = 10.0   # how often a wait's log says what the body observer sees of the arm

    def _note_body(self, began: float, outcome: str = "") -> None:
        """What the body observer says of the arm by the page (body.describe), beside a wait's own verdict, in the run's
        events every BODY_LOG_S and at its end. Log only: nothing reads it, and no failure of it stops a wait."""
        try:
            watch = getattr(self.node, "body", None)
            now = self.clock.now()
            if watch is None or not self._on_person or (not outcome and now - self._body_said < self.BODY_LOG_S):
                return
            self._body_said = now
            base = self.node.base_from_world(self.arm)
            if base is None or self.camera is None:
                return
            near = np.linalg.inv(base) @ np.r_[self.used()[:3, 3], 1.0]
            line = body.describe(watch, now, began, near[:3])
            self.event(Event.KIND_PAGE, f"body (log only, moves nothing): {line}" + (f"; {outcome}" if outcome else ""))
        except Exception as error:
            self._body_said = np.inf
            self.event(Event.KIND_PAGE, f"body: not logged ({error})")

    def _left_at(self, began: float, wrist_at: float | None = None) -> float | None:
        """When the sheet left the cameras' view (page.track.away retreat_s set): the overhead's last reading of the
        print's markers since setup or a wrist camera's (`wrist_at`), the later, else the wait's start (`began`), once
        that is retreat_s old; None while it is read."""
        retreat = float(self._away()["retreat_s"])
        if not retreat:
            return None
        if self._is_constellation_active():
            active_ids = self._constellation_active_ids()
            min_req = min(2, len(active_ids)) if active_ids else 2
            ov_at = None
            if hasattr(self.node, "constellation_last_seen_at"):
                try:
                    ov_at = self.node.constellation_last_seen_at(
                        self.overhead_at, active_ids=active_ids or None, min_markers=min_req,
                    )
                except TypeError:
                    fresh_times = [
                        t for t, obs in self._fresh_constellation_obs(self.overhead_at)
                        if sum(1 for m in obs.corners_base if not active_ids or m in active_ids) >= min_req
                    ]
                    ov_at = fresh_times[-1] if fresh_times else None
        else:
            seen = self._timed_moves(self.overhead_at)
            ov_at = seen[-1][0] if seen else None
        last = [t for t in (ov_at, wrist_at) if t is not None]
        left = max(last) if last else began
        return left if self.clock.now() - left >= retreat else None

    REHOME_S = 5.0

    def _while_away(self, program: dict, gone: float, said: float, called: float,
                    reads=()) -> tuple[float, float, float]:
        """One look of the away wait (_settled_moves) at a sheet gone since `gone`: every REHOME_S, while no camera
        reads it back (the overhead's markers, the wrist's `reads`: (t, xy)), every camera watches for it
        (_call_back); every say_s it is said. (until: moving_s after its first reading back, else never; said;
        called)."""
        away, now = self._away(), self.clock.now()
        if self._is_constellation_active(program):
            active_ids = self._constellation_active_ids()
            min_req = min(2, len(active_ids)) if active_ids else 2
            ov_times = [
                t for t, obs in self._fresh_constellation_obs(gone)
                if sum(1 for m in obs.corners_base if not active_ids or m in active_ids) >= min_req
            ]
        else:
            ov_times = [t for t, _ in self._timed_moves(gone)]
        back = sorted(ov_times + [t for t, _ in reads if t >= gone])
        if not back and now - called >= self.REHOME_S and not self.stopping():
            called = now
            self._call_back(program)
            now = self.clock.now()
        if now - said >= away["say_s"]:
            said = now
            self.event(Event.KIND_PAGE, f"waiting for the sheet: away {now - gone:.0f} s" + (
                ", back and moving" if back else ""))
        return (float("inf") if not back else back[0] + away["moving_s"]), said, called

    def _call_back(self, program: dict) -> bool:
        """Legacy multi-sheet stencil rehoming is retired under constellation tracking."""
        del program
        return False

    AWAY_FRAMES = 2   # each wrist camera's frames for a reading while the sheet is away (_wrist_sheet)

    def _constellation_wrist_cameras(self, cam):
        from tatbot_session import inspect as ins

        page = self.stack["page"]
        cal = getattr(self.tracker, "cal", None)
        path = gauge.calibration_path(self.arm)
        if cal is None and path.exists():
            cal = json.loads(path.read_text())
        cameras = [(ins.session_role() or "the session camera", cam, ins.camera_frame(self.arm), cal)]
        roles = (page.get("locate") or {}).get("cameras") or (page.get("track") or {}).get("cameras") or []
        if roles and cal is not None:
            for view in track.views(self, roles, cal):
                if (other := track.view_camera(cam, view)) is not None:
                    cameras.append((view["role"], other, view["frame"], view.get("cal")))
        return cameras

    @staticmethod
    def _camera_intrinsics_and_meta(camera) -> tuple[dict | None, object | None]:
        from tatbot_session.constellation import CameraIntrinsics

        meta = getattr(camera, "depth_metadata", None)
        ci = (meta or {}).get("color_intrinsics") or {}
        if "k" not in ci and hasattr(camera, "k"):
            k = np.asarray(camera.k, float)
            dist = np.asarray(getattr(camera, "dist", np.zeros(5)), float)
            meta = {**(meta or {}), "color_intrinsics": {"k": k.tolist(), "coeffs": dist.tolist()}}
            return meta, CameraIntrinsics(k, dist)
        if "k" not in ci:
            return None, None
        return meta, CameraIntrinsics(np.asarray(ci["k"], float), np.asarray(ci.get("coeffs") or np.zeros(5), float))

    @staticmethod
    def _lift_and_seed_wrist_constellation(bgr, depth_frame, meta, shown, t_bc, intr, ref, marker_sizes):
        from tatbot_session.constellation import _pnp_square_seed, kabsch_se3

        lifted = track.lift_constellation_corners(bgr, depth_frame, meta, shown, t_bc)
        for mid, uv in shown.items():
            if mid not in lifted:
                size_m = float(marker_sizes.get(str(mid), marker_sizes.get(mid, 0.012)))
                if (seed_c := _pnp_square_seed(uv, t_bc, intr, size_m)) is not None:
                    lifted[mid] = seed_c
        shared = sorted(m for m in ref.corners_base if m in lifted)
        if not shared:
            return None
        src = np.vstack([ref.corners_base[m] for m in shared])
        dst = np.vstack([lifted[m] for m in shared])
        return kabsch_se3(src, dst)

    def _solve_wrist_constellation_frame(self, role, camera, frame, cam_cal, q, ref, profile, marker_sizes):
        from tatbot_session.constellation import ConstellationTracker, WristObservation

        try:
            frames, _ = camera.grab_both(self.AWAY_FRAMES, fresh=True)
        except RuntimeError:
            return None
        bgr = frames[-1]
        shown = track._detect_constellation_markers(bgr, set(ref.marker_ids()))
        if not shown:
            return None
        meta, intr = self._camera_intrinsics_and_meta(camera)
        if intr is None:
            return None
        t_bc = track._constellation_camera_pose({
            "base_from_camera": self.kin.frame(q, frame),
            "tcp": self.kin.fk(q),
            "cal": cam_cal,
        })
        raw_d = getattr(camera, "raw_depth", [])
        seed = self._lift_and_seed_wrist_constellation(
            bgr, raw_d[0] if raw_d else None, meta, shown, t_bc, intr, ref, marker_sizes,
        )
        scratch = ConstellationTracker(ref, profile=profile)
        if seed is not None:
            scratch.set_seed_pose(*seed)
        obs = WristObservation(role, t_bc, intr, shown)
        warp = scratch.update(wrist=[obs])
        if warp.locked and warp.peel_flags and len(ref.marker_ids()) - len(warp.peel_flags) >= 2 and len(warp.peel_flags) == 1:
            scratch.exclude_markers(warp.peel_flags.keys())
            warp = scratch.update(wrist=[obs])
        if not warp.locked or warp.peel_flags:
            return None
        base_frame = self._on_pad(self.overhead) if self.overhead is not None else self.used()
        centre_3d = (warp.se3 @ base_frame)[:3, 3]
        off = float(np.linalg.norm(centre_3d - self.used()[:3, 3]))
        self._wrist_read = {"turn_rad": _yaw(warp.rot), "rms_px": warp.reproj_rms_px,
                            "markers": len(shown), "rot": warp.rot}
        return role, centre_3d, off

    def _wrist_sheet_constellation(self, program: dict) -> tuple[str, np.ndarray, float] | None:
        self._wrist_read = None
        cam = getattr(self.tracker, "cam", None) if self.tracker is not None else self._cam
        ref = self._active_constellation_ref()
        if cam is None or ref is None or not self.tracks():
            return None
        q = self.io.measured()
        c_rec = (self.page_record or {}).get("constellation") or {}
        profile = self._constellation_profile or c_rec.get("profile") or "scalp_rigid"
        marker_sizes = c_rec.get("marker_sizes_m") or {}
        for role, camera, frame, cam_cal in self._constellation_wrist_cameras(cam):
            if self.stopping():
                return None
            solved = self._solve_wrist_constellation_frame(
                role, camera, frame, cam_cal, q, ref, profile, marker_sizes,
            )
            if solved is not None:
                return solved
        return None

    def _wrist_sheet(self, program: dict) -> tuple[str, np.ndarray, float] | None:
        """(camera role, the constellation centre in the arm's base, distance from used) from where the arm waits."""
        if self._is_constellation_active(program):
            return self._wrist_sheet_constellation(program)
        return None

    WRIST_STILL_READS = 3   # a move's wait: the wrist's reads from where the arm waits that agree on a still sheet

    @staticmethod
    def _rot_to_se3(rot: np.ndarray) -> np.ndarray:
        mat = np.eye(4, dtype=float)
        mat[:3, :3] = rot
        return mat

    def _wrist_rot_still(self, since_t: float) -> bool:
        rots = [r for t, r in self._wrist_rots if t >= since_t - 1e-9][-self.WRIST_STILL_READS:]
        if len(rots) < self.WRIST_STILL_READS:
            return True
        med = self._median_se3([self._rot_to_se3(r) for r in rots])
        return all(geometry.rotation_angle(self._rot_to_se3(r), med) <= self.RETRACK_STILL_RAD for r in rots)

    def _wrist_still(self, program: dict, reads: list, gate: float) -> tuple[list, float] | None:
        """One read of the print by the wrist cameras from where the arm waits (_wrist_sheet), kept in `reads` (t, its
        centre in the base); ([], the first's time) once the newest WRIST_STILL_READS within `gate` s stand within
        RETRACK_STILL_M of their median, else None."""
        self._wrist_read = None
        found = self._wrist_sheet(program)
        if found is not None:
            now = self.clock.now()
            reads.append((now, np.asarray(found[1], float)))
            self._wrist_role = found[0]
            if (rot := (self._wrist_read or {}).get("rot")) is not None:
                rots = list(self._wrist_rots)
                rots.append((now, np.asarray(rot, float)))
                self._wrist_rots = rots[-self.WRIST_STILL_READS:]
        detail = self._wrist_read or {}
        turn = detail.get("turn_rad")
        rms_key = "rms_px" if "rms_px" in detail else "rms_m"
        self._wait_log({"camera": None if found is None else found[0],
                        "centre_m": None if found is None else [float(v) for v in found[1]],
                        "turn_rad": None if turn is None or not np.isfinite(turn) else turn,
                        rms_key: detail.get(rms_key), "markers": detail.get("markers")})
        recent = [r for r in reads if r[0] >= self.clock.now() - gate][-self.WRIST_STILL_READS:]
        if len(recent) < self.WRIST_STILL_READS:
            return None
        xy = np.array([p for _, p in recent])
        if np.all(np.linalg.norm(xy - np.median(xy, axis=0), axis=1) <= self.RETRACK_STILL_M) and self._wrist_rot_still(recent[0][0]):
            return [], recent[0][0]
        return None

    def _fresh_still(self, program: dict, still, reads: list, gate: float):
        """A move's wait (_settled_moves): the overhead's still reading, else the wrist's (_wrist_still);
        the camera that read it still logged (_wait_log) and said."""
        by = "overhead"
        if still is None:
            still, by = self._wrist_still(program, reads, gate), self._wrist_role or "the wrist"
        why = "" if still is not None else self._body_ends_wait()
        if why:
            still, by = ([], self.clock.now()), "body"
        if still is not None:
            self._wait_log({"ended_by": by, "since_s": float(still[1])})
            self.event(Event.KIND_PAGE, f"{'the overhead' if by == 'overhead' else by} read the sheet still: "
                       "the wait ends" if by != "body" else f"body: {why}: the wait ends")
        return still

    # Without this the wait ends only when a camera reads the sheet still, which a two-marker forearm print may take
    # minutes to say (2026-11-24: 130 s "back and moving" while the wrist stood within 5 mm). It ends only the wait: the
    # page is set up afresh as always, from fresh tracking (the owner, 2026-11-19), and its stops are as they were.
    BODY_STILL_S = 3.0

    def _body_ends_wait(self) -> str:
        """Why the body observer ends a wait for a still sheet (Watch.back for BODY_STILL_S), with page.body.mode
        shorten; "" otherwise. A watch that raises ends nothing. The needle is withdrawn and the machine off in any wait."""
        if (self.stack["page"].get("body") or {}).get("mode") != "shorten" or not self._on_person:
            return ""
        try:
            base, watch = self.node.base_from_world(self.arm), getattr(self.node, "body", None)
            if watch is None or base is None or self.camera is None:
                return ""
            now = self.clock.now()
            why = watch.back(now, self._still_from, (np.linalg.inv(base) @ np.r_[self.used()[:3, 3], 1.0])[:3])
        except Exception:
            why = None
        if not why:
            self._body_since = None
            return ""
        self._body_since = now if self._body_since is None else self._body_since
        return why if now - self._body_since >= self.BODY_STILL_S else ""

    # Each wrist read a move's wait takes (_wrist_still), unread ones too, and which camera ended the wait, as rows of
    # <run>/wait.jsonl: no run had logged them, so RETRACK_STILL_M (2 mm) against the wrist's own scatter at rest could
    # not be measured (night D, 2026-11-19; the overhead's two-marker forearm reads spread 1.6-2.4 mm).
    def _wait_log(self, row: dict) -> None:
        from pathlib import Path

        if self.run_dir is None:
            return
        with open(Path(self.run_dir) / "wait.jsonl", "a") as f:
            f.write(json.dumps({"t": float(self.clock.now()), **row}) + "\n")

    @staticmethod
    def _interframe_constellation_poses(
        recent: list,
        active_ids: set[int] | None,
        *,
        min_markers: int = 2,
    ) -> list[np.ndarray] | None:
        """Each of `recent` laid on its newest exposure's own stickers, or None. A line of stickers is read for its
        direction in 3D, never projected into the page's plane: a sheet rocking about a line square to two stickers'
        baseline changes only their relative height, and that is the move to see."""
        from tatbot_session.constellation import ConstellationReference, align_reference_to_overhead

        anchor = {
            m: np.asarray(c, float).reshape(4, 3)
            for m, c in recent[-1][1].corners_base.items()
            if active_ids is None or m in active_ids
        }
        if len(anchor) < min_markers:
            return None
        anchor_ref = ConstellationReference(corners_base=anchor)
        poses: list[np.ndarray] = []
        for _, obs in recent:
            shared = {m: obs.corners_base[m] for m in anchor if m in obs.corners_base}
            if len(shared) < min_markers:
                return None
            aligned = align_reference_to_overhead(anchor_ref, shared, min_markers=min_markers)
            if aligned is None:
                return None
            t_mat = np.eye(4, dtype=float)
            t_mat[:3, :3], t_mat[:3, 3] = aligned
            poses.append(t_mat)
        return poses

    def _align_still_obs_to_ref(self, ref, obs, plane_normal: np.ndarray | None) -> np.ndarray | None:
        from tatbot_session.constellation import align_reference_to_overhead

        if hasattr(self, "_constellation_watch_refs") and hasattr(self, "_align_constellation_exposure"):
            return self._align_constellation_exposure(
                self._constellation_watch_refs(ref, min_markers=1), obs, plane_normal, min_markers=1,
            )
        aligned = align_reference_to_overhead(ref, obs.corners_base, plane_normal=plane_normal, min_markers=1)
        if aligned is None:
            return None
        t_mat = np.eye(4, dtype=float)
        t_mat[:3, :3], t_mat[:3, 3] = aligned
        return t_mat

    def _still_constellation_poses(
        self,
        recent: list,
        ref,
        *,
        allow_extra_markers: bool = False,
    ) -> tuple[list[np.ndarray], bool] | None:
        """Poses of `recent` for the still wait: laid on each other's stickers, else on `ref`. Neither path projects
        into the page's plane, so a line of stickers keeps the relative height that shows a rocking sheet."""
        active_ids = None if ref is None else set(ref.corners_base)
        inter = self._interframe_constellation_poses(recent, active_ids, min_markers=2)
        if inter is not None:
            return inter, False
        if ref is not None:
            poses = [self._align_still_obs_to_ref(ref, obs, None) for _, obs in recent]
            if all(p is not None for p in poses):
                return [p for p in poses if p is not None], True
        if allow_extra_markers and active_ids:
            inter1 = self._interframe_constellation_poses(recent, active_ids, min_markers=1)
            if inter1 is not None:
                return inter1, False
        return None

    def _still_constellation_anchor_frame(self, ref, last_obs) -> np.ndarray:
        """Drawing frame at `last_obs` in arm base coordinates so inter-frame stillness is judged at the drawing."""
        from tatbot_session.constellation import (
            ConstellationReference,
            align_reference_to_overhead,
            fit_constellation_frame,
        )

        page_ref = self.overhead if self.overhead is not None else self.camera
        if ref is not None and page_ref is not None:
            plane_normal = self.used()[:3, 2] if self.camera is not None else None
            t_last = self._align_still_obs_to_ref(ref, last_obs, plane_normal)
            if t_last is None:
                aligned = align_reference_to_overhead(
                    ConstellationReference(ref.corners_base), last_obs.corners_base,
                    plane_normal=plane_normal, min_markers=1,
                )
                if aligned is not None:
                    t_last = np.eye(4, dtype=float)
                    t_last[:3, :3], t_last[:3, 3] = aligned
            if t_last is not None:
                return t_last @ np.asarray(page_ref, float)
        if self.camera is not None and hasattr(self, "used"):
            return np.asarray(self.used(), float)
        return fit_constellation_frame(last_obs.corners_base)

    def _still_constellation_moves(self, pts, since: float) -> tuple[list, float] | None:
        ref = self._active_constellation_ref()
        active_ids = None if ref is None else set(ref.corners_base)
        fresh = self._fresh_constellation_obs(since)
        valid = [
            (t, obs) for t, obs in fresh
            if sum(1 for m in obs.corners_base if active_ids is None or m in active_ids) >= 2
        ][-self.RETRACK_POSES:]
        relaxed = False
        if len(valid) < self.RETRACK_POSES and active_ids:
            valid = [
                (t, obs) for t, obs in fresh
                if len(obs.corners_base) >= 2 and any(m in active_ids for m in obs.corners_base)
            ][-self.RETRACK_POSES:]
            relaxed = True
        if len(valid) < self.RETRACK_POSES:
            return None
        solved = self._still_constellation_poses(valid, ref, allow_extra_markers=relaxed)
        if solved is None:
            return None
        poses, aligned_to_ref = solved
        if aligned_to_ref:
            base = self.overhead if self.overhead is not None else self.camera
            anchor_frame = np.eye(4, dtype=float) if base is None else np.asarray(base, float)
        else:
            anchor_frame = self._still_constellation_anchor_frame(ref, valid[-1][1])
        pts_xy = np.atleast_2d(np.asarray(pts, float))[:, :2]
        pts_h = anchor_frame @ np.c_[pts_xy, np.zeros(len(pts_xy)), np.ones(len(pts_xy))].T
        med = self._median_se3(poses)
        if all(
            float(np.max(np.linalg.norm((p @ pts_h - med @ pts_h)[:3], axis=0))) <= self.RETRACK_STILL_M
            and geometry.rotation_angle(p, med) <= self.RETRACK_STILL_RAD
            for p in poses
        ):
            return poses, valid[0][0]
        return None

    def _still_moves(self, pts, since: float) -> tuple[list, float] | None:
        """The overhead's newest RETRACK_POSES marker moves captured after `since`, and the first one's time, when each
        stands within RETRACK_STILL_M of their median at `pts` and RETRACK_STILL_RAD of its turn and tilt; else None."""
        if self._is_constellation_active():
            return self._still_constellation_moves(pts, since)
        timed = self._fresh_skin_moves(since)[-self.RETRACK_POSES:]
        moves = [m for _, m in timed]
        if len(moves) < self.RETRACK_POSES:
            return None
        med, rise, _ = geometry.median_move(moves)
        slope, slope_tol = geometry.median_slope(moves), float(np.tan(self.RETRACK_STILL_RAD))
        if all(np.hypot(geometry.apart(m[2], med, pts), m[3] - rise) <= self.RETRACK_STILL_M
               and abs(m[1] - _yaw(med)) <= self.RETRACK_STILL_RAD
               and float(np.hypot(*(np.subtract(geometry.move_slope(m), slope)))) <= slope_tol
               for m in moves):
            return moves, timed[0][0]
        return None

    # off unless page.track.away sets retreat_s (the rig's stack.yaml does)
    AWAY = {"retreat_s": 0.0, "moving_s": 60.0, "carry_m": 0.150, "say_s": 30.0}

    def _away(self) -> dict:
        """The sheet out of the overhead's view (_settled_moves): AWAY, page.track.away over it."""
        return {**self.AWAY, **((self.stack["page"].get("track") or {}).get("away") or {})}

    def _new_page(self, program: dict, touch: bool, ledger) -> None:
        self._set_up(program, touch, ledger)
        if self.pen is not None:
            self.page_record["pen"] = dataclasses.asdict(self.pen)
        ledger.append("page", self.arm, page=self.page_record, workspace=self.workspace(), preceding=self._aborted_pages)
        self._aborted_pages.clear()

    # A sheet that moves while the page is set up stops the set-up at once (the owner, 2026-11-19): the arm lifts off,
    # clears the overhead's view and waits, however long, until the sheet is back and still, and the page is set up
    # afresh where it lies, nothing of the stopped set-up kept. Every locate view and every hold's reading is watched
    # (_setup_watch); before, a set-up went on holding a moved mount, carried its holds 53.6 mm and -115.9 deg, and
    # held its checks over the carried page (ros-draw run cf0a, 2026-11-19). A sheet that moves at SETUP_MOVES set-ups
    # in a row is not drawn on.
    SETUP_MOVES = 5
    STILL_WAIT_S = 5.0   # with no overhead watch on the print's markers, how long a stopped set-up waits

    def _set_up(self, program: dict, touch: bool, ledger) -> None:
        """setup_page under the set-up's watch, again from the start after each move it stops at (above)."""
        for _ in range(self.SETUP_MOVES):
            self._watching = True
            previous = self.page_record
            try:
                self.setup_page(program, touch, ledger)
                return
            except SheetMoved as moved:
                if self.page_record is not previous and any(self.page_record.get(key) for key in
                                                            ("gauge", "gauge_unread", "refused_surface")):
                    hold_record.aborted(self, moved)
                self.event(Event.KIND_PAGE, f"the sheet moved during the set-up: {moved}: the arm retracts and waits "
                           "for it to be still")
                self._retract_for_setup(program, ledger)
                self._again, self._afresh = True, True
                self.event(Event.KIND_PAGE, "the sheet is still: the page is set up afresh where it lies, nothing of "
                           "the stopped set-up kept")
            finally:
                self._watching = False
        raise RuntimeError(f"the sheet moved during each of {self.SETUP_MOVES} set-ups: not drawn; keep it still under "
                           "the arm, then draw again")

    def _retract_for_setup(self, program: dict, ledger) -> None:
        """Withdraw from the stopped pose before sweeping to rest, then wait for a new page."""
        try:
            self._drop_reads()
            self._retract(ledger)
        finally:
            hold_record.after_retract(self)
        self.clear_view(ledger, after_retract=True)
        self._wait_still(program, ledger)
        if "refused_surface" in self.page_record or self._heading_deg is not None or (self._afresh and not self._curved()):
            self._afresh = True
            self.prior_correction = np.eye(4)

    @staticmethod
    def _finite_rise(value: float | None) -> float | None:
        if value is None:
            return None
        val = float(value)
        return val if np.isfinite(val) and val > 0.0 else None

    def _wrist_rise_at(self, tip, wrist_rise: float | None) -> float | None:
        """Finite positive stopping wrist rise when `tip` is supported by the fitted `setup_surface()`."""
        rise = self._finite_rise(wrist_rise)
        if rise is None or getattr(self, "surface_source", None) is not None:
            return None
        surface = self.setup_surface()
        return rise if surface is not None and surface.contains(tip) else None

    def _retract_profile(self, tip, moves, wrist_rise: float | None) -> tuple[float, bool]:
        """Return `(clearance_m, gentle)` for a retract lift from `tip`.

        Clearance is credited strictly from finite overhead marker rises (0.0 when `moves` is empty or
        non-finite). A tube under risen skin with the relay confirming `machine.is_off()` skips the gentle
        start using the higher of finite overhead rise and a finite positive stopping wrist rise (when the
        tip is supported inside the fitted `setup_surface()`), both measured against `_over_setup`.
        """
        rises = [float(m[3]) for m in moves]
        overhead_top = max(rises) if rises and np.all(np.isfinite(rises)) else None
        wrist_top = self._wrist_rise_at(tip, wrist_rise)
        tops = [v for v in (overhead_top, wrist_top) if v is not None]
        if not tops:
            return 0.0, True
        off = self.machine is not None and self.machine.is_off()
        clearance = 0.0
        if overhead_top is not None:
            reach = 0.0 if self.pen is None or off else (self.pen.reach_m or self.pen.stroke_m or 0.0)
            clearance = max(0.0, self._over(tip) - max(0.0, overhead_top) - reach)
        top = max(tops)
        setup = self._over_setup(tip)
        if off and setup is not None and np.isfinite(setup) and setup < top:
            self.event(Event.KIND_PAGE, f"the tube is {(top - setup) * 1000:.1f} mm under the risen skin and "
                       "the relay confirms the machine off: the retract skips its gentle start")
            return clearance, False
        return clearance, True

    def _retract(self, ledger) -> None:
        """Lift straight to clearance in one motion. A short lift followed by a sweep can cross a rising sheet.
        An arm that stands clear already (_stands_clear: a set-up stopped before it left for the page) has nothing
        to lift off."""
        wrist_rise, self._stop_skin_rise_m, self._pending_gap_rise = self._stop_skin_rise_m, None, None
        if self.camera is None or self._stands_clear():
            return

        def make():
            nonlocal wrist_rise
            rise, wrist_rise = wrist_rise, None
            seed = self.io.seed()
            tip = self.tcp(seed)[:3, 3]
            moves = self._mark_moves(since=self.clock.now() - self.WATCH_RECENT_S)
            clearance, gentle = self._retract_profile(tip, moves, rise)
            free_yaw = self._tool_allows_free_yaw()
            lift_first_m = float(self.motion["approach"]["lift_first_m"]) if free_yaw else 0.0
            return self._retract_lift(seed, self._up(tip), free_yaw, lift_first_m, gentle, clearance)

        self.move(make, P.PHASE_LIFT, "retract before setting the page up afresh", ledger)
        self._hop_from = None
        self._retract_cleared_q = None

    def _retract_lift(self, seed, direction, free_yaw: bool, lift_first_m: float, gentle: bool, clearance_m):
        """Plan retract lift, stepping down distance/speed — and falling back to fixed-yaw lift — if the full
        READY_HIGH_M free-yaw lift clips an obstacle (e.g. wrist camera swinging near rinse_cup) or lags CLIK."""
        guard = getattr(self.io, "clearance", None)
        fast = float(self.motion["tip_speed"]["pen_up_max_m_s"])
        slow = min(fast, 0.060)
        candidates = [(self.READY_HIGH_M, fast, free_yaw), (self.READY_HIGH_M, slow, free_yaw),
                      (0.035, slow, free_yaw), (0.020, slow, free_yaw), (0.010, slow, free_yaw)]
        if free_yaw:
            candidates.extend([(self.READY_HIGH_M, slow, False), (0.035, slow, False),
                               (0.020, slow, False), (0.010, slow, False)])
        fallback = None
        last_err = None
        for dist, speed, use_free_yaw in candidates:
            if dist > self.READY_HIGH_M:
                continue
            try:
                cand = self._plan_lift_with_yaw_fallback(
                    q_seed=seed, direction=direction, distance_m=dist,
                    free_yaw=use_free_yaw, free_yaw_after_m=min(lift_first_m, dist) if use_free_yaw else 0.0,
                    gentle=gentle, clearance_m=clearance_m, speed_m_s=speed,
                )
            except Exception as err:
                last_err = err
                continue
            if fallback is None:
                fallback = cand
            if guard is None or guard(self.arm, cand.q) is None:
                if dist < self.READY_HIGH_M or (free_yaw and not use_free_yaw):
                    mode = "fixed-yaw " if free_yaw and not use_free_yaw else ""
                    self.event(Event.KIND_PAGE, f"adjusted retract lift to {mode}{dist * 1e3:.0f} mm to clear obstacle/limits")
                return cand
        if fallback is not None:
            return fallback
        raise last_err

    def _drop_reads(self) -> None:
        """The stopped set-up's print reads and frame writes not begun cancelled, the rest left to finish unread; the
        tracker's frames not yet logged dropped with them (Tracker.drop_unread), never logged after the wait."""
        later, self._later = self._later, []
        for _, futures in later:
            for future in futures:
                future.cancel()
        if self.tracker is not None:
            try:
                self.tracker.drop_unread()
            except Exception as error:
                self.event(Event.KIND_ERROR, f"track: unread frames not dropped: {error}")

    def _wait_still(self, program: dict, ledger) -> None:
        """Until the overhead or a wrist camera reads the sheet still (_settled_moves: back and still, however long it
        is away), the arm clear of its view; STILL_WAIT_S without its watch on the print's markers. Cancelled when the
        goal is."""
        self._still_from = self._retire_markers()
        self._body_since = None
        try:
            if not self.marks and not self._is_constellation_active(program):
                self.clock.sleep(self.STILL_WAIT_S)
                return
            while not self.stopping():
                if (still := self._settled_moves(program, since=self._still_from)) is not None:
                    self._still_from = max(self._still_from, float(still[1]))
                    return
            raise Cancelled()
        finally:
            self.waiting_sheet = False

    # During a watched set-up, each of the newest two or three marker readings within WATCH_RECENT_S must exceed
    # a limit: stop_m displacement at the drawing, MOVED_RAD turn or tilt, or WATCH_RISE_M normal displacement.
    # The wrist checks a hold's gauge spread against MOVED_SPREAD_M (on that day's still sheets 0.57 mm at most, while moving 1.39-3.62);
    # a hold's skin MOVED_SKIN_M from where the wrist's readings before put it (_gauge_try: a step's aim; a moved
    # mount's 5.3-12 mm), never from where the overhead's or the locate's page has it, which a first
    # hold stands over: the overhead reads a forearm's skin 4.7-9.3 mm high, and a first hold 10 mm over its page read
    # the skin 17.67 mm under the tip and set the page up afresh, a move that never was (ros-draw run 9332,
    # 2026-11-19); and a hold's print read past stop_m or MOVED_RAD from where the holds before read it (their
    # median), not from the page, which the holds are there to correct (2026-11-18/19).
    MOVED_SPREAD_M, MOVED_SKIN_M, MOVED_RAD = 0.001, 0.005, np.radians(5.0)
    # The skin a wrist frame reads against the fitted field tilts this far before it is a move (_skin_tilted, a
    # stroke's moving frames): MOVED_RAD's 5 deg until 2026-11-23, when round a 33 mm bottle a 34 mm rings-and-spokes
    # hover read 5.0-5.9 deg on its 12 mm ring and 8.2-14.3 deg at a spoke's start 17 mm out after every fresh set-up,
    # on a sheet that never moved: a two-hold field's own error on skin that steep. The print's turn, the overhead's
    # tilt and the rise keep MOVED_RAD and WATCH_RISE_M.
    SKIN_TILT_RAD = np.radians(20.0)
    # Single-step consecutive moving-frame skin-tilt jump within one stroke attempt: catches rigid tilts well below
    # SKIN_TILT_RAD (5.6-6.0 deg per 0.5 s step on an 8 deg roll) while staying above curved and non-rigid skin
    # (<= 2.7 deg across still, breathing, slow swell and narrow bottle).
    SKIN_TILT_STEP_RAD = np.radians(4.0)
    # First holds on simulated still mounts read up to 1.70 deg within 5 mm of the fitted patches.
    # The same footprint read 3.03–4.08 deg after a 3–4 deg roll about a page axis.
    HOLD_OVERLAP_M = 0.005
    HOLD_OVERLAP_TILT_RAD = np.radians(2.5)
    WATCH_RECENT_S = 5.0

    def _setup_watch(self, read: dict | None = None, expect: float | None = None, *, page=None) -> None:
        """Raise SheetMoved, saying what read it, when the sheet moved during the set-up being made (_set_up): by the
        overhead now, or by `read` (a hold's reading, its tip `expect` over the skin by the wrist's readings before)."""
        if not self._watching:
            return
        self._hold_overhead = None
        why = self._overhead_moved(page=page)
        if why:
            self._afresh = True
            raise SheetMoved(why)
        why = "" if read is None else self._read_moved(read, expect)
        if why:
            self._afresh = True
            raise SheetMoved(why)

    # A constellation set-up reads the overhead once and then plans, for seconds: its wrist views took 16-29 s to
    # plan, its ready move 8. A forearm taken out 16 s after a wait had read it still was gone 13 s when the arm went
    # in for its views: they found one sticker on the withdrawn limb, 123 mm from where the overhead had read it and
    # tilted 64 deg, the page was laid on it 61 deg over, and the arm held nine times in the air there; the next
    # run's did the same, 109 mm off (2026-12-10). So the overhead is read again when the arm is about to go
    # (_stickers_left: before the views, and before the ready move of a page it placed), and the views' stickers are
    # held against the overhead's (_scan_apart). Either stops the set-up as a move does (_set_up): the arm waits,
    # clear, for the sheet to be back and still.
    def _stickers_left(self, seen: dict, page_ids=None) -> str:
        """Why the arm is not sent to a sheet a set-up just read, or "" while the overhead still reads it there:
        `seen` holds the stickers it was read by, their corners as the overhead had them; `page_ids` the page's
        stickers (those, by default). Away: none of the overhead's exposures of the last page.track.away retreat_s
        shows two of the page's stickers, the arm clear of its view (_stands_clear; an arm over the page hides them,
        and says nothing). After retirement the arm waits clear for a fresh pair or the remaining retreat time.
        Moved: its newest two that show one of `seen` each put it past the stop bound (_stop_m)
        from there; a sticker is held against its own reading only, since which of them an exposure shows changes
        from one to the next. "" on a port that keeps no exposures."""
        if not seen or not hasattr(getattr(self, "node", None), "measured_constellations"):
            return ""
        ids = {int(m) for m in (seen if page_ids is None else page_ids)}
        retreat = float(self._away()["retreat_s"])
        # Keep the deadline representable on the session clock (the batch clock ticks in whole nanoseconds).
        deadline = round(self._constellation_retired_at + retreat, 9)
        centres = {int(m): np.asarray(c, float).reshape(4, 3).mean(axis=0) for m, c in seen.items()}
        while True:
            now = self.clock.now()
            rows = self._fresh_constellation_obs(now - max(retreat, self.WATCH_RECENT_S))
            read_at, far = self._setup_sticker_readings(rows, ids, centres)
            blind = retreat > 0 and now - read_at >= retreat and self._stands_clear()
            if blind and now >= deadline:
                return f"the overhead has read no two of the sheet's stickers {sorted(ids)} for {retreat:.0f} s"
            if far and min(far[-2:]) > self._stop_m():
                return (f"the overhead reads the sheet {float(np.median(far[-2:])) * 1e3:.1f} mm from where the set-up "
                        "read it")
            if not blind:
                return ""
            self.clock.sleep(min(0.1, deadline - now))
            if self.stopping():
                raise Cancelled()

    def _setup_sticker_readings(self, rows, ids, centres):
        """Time of the newest exposure showing a pair, and the largest known sticker shift in each exposure.

        A sticker counts when either overhead reader read it (_either_reader)."""
        read_at, far = -np.inf, []
        for t, obs in rows:
            corners = self._either_reader(obs)
            if sum(1 for m in corners if int(m) in ids) >= 2:
                read_at = t
            off = [float(np.linalg.norm(np.asarray(corners[m], float).reshape(4, 3).mean(axis=0) - c))
                   for m, c in centres.items() if m in corners]
            if off:
                far.append(max(off))
        return read_at, far

    def _stands_clear(self) -> bool:
        """Whether the arm stands where it leaves the overhead its view of the page: at rest, or where a retract
        parked it."""
        return self._at_rest() or self._at_cleared_retract(self._rest(), self.kin.revolute)

    # On still skin the wrist's views and the overhead put a sticker 3-16 mm apart (the overhead's bias, which the
    # reference keeps for it: 70 set-ups, 2026-12-09/10); the three set-ups past that, 40, 109 and 123 mm, each read
    # a sheet that moved between the two. The bound is the one a reference is laid on the overhead's stickers within
    # (constellation.align_reference_to_overhead).
    SCAN_APART_M = 0.030

    def _scan_apart(self, ref) -> str:
        """Why a set-up's wrist views and the overhead did not read one still sheet, or "": a sticker the views put
        past SCAN_APART_M from where the overhead read it as the set-up began (`ref`'s overhead bias)."""
        apart = {int(m): float(np.linalg.norm(np.asarray(bias, float).reshape(4, 3).mean(axis=0)))
                 for m, bias in ref.overhead_bias.items()}
        far = {m: d for m, d in apart.items() if d > self.SCAN_APART_M}
        if not far:
            return ""
        return (f"the wrist's views put sticker{'s' if len(far) > 1 else ''} {sorted(far)} "
                f"{max(far.values()) * 1e3:.0f} mm from where the overhead read "
                f"{'them' if len(far) > 1 else 'it'} as the set-up began")

    def _ready_guard(self, seen: dict, ref):
        """go_ready's `before` for a page a set-up just laid on the overhead's stickers `seen`: SheetMoved when the
        overhead no longer reads the sheet there (_stickers_left; any of `ref`'s stickers count as the page's),
        asked once the move is planned."""
        page_ids = sorted(ref.corners_base) if ref.corners_base else None

        def before():
            if why := self._stickers_left(seen, page_ids):
                raise SheetMoved(why)

        return before

    # A set-up afresh after a move's wait takes its reference from the readings the wait read the sheet still on, never
    # from the follow_s before them: in the simulator (test_mini_shove, 2026-11-19) a sheet moved 25 mm between the
    # strokes was set up afresh 5 s after it stopped, and the reference, the median of 20 s of readings, most of them
    # from before the move, read the still sheet 30 mm off "where the page has it": two set-ups stopped as moved, the
    # arm down to its first hold and back to the wait each time, 13 s before the third went on.
    def _watch_from(self, program: dict | None) -> None:
        """The set-up's watch starts: the overhead's reading of the print's markers as it begins (_mark_reference) when
        it has one fresh, and the drawing a move is measured at."""
        since = max(self.clock.now() - float(self._watch()["follow_s"]), self._still_from)
        self._watch_pts, self._watched = self._drawing(program), bool(self._marks(since))
        if self._watched:
            self._mark_reference(since)

    def _track_stop_m(self) -> float:
        return float((self.stack["page"].get("track") or {}).get("stop_m", 0.0))

    def _stop_m(self) -> float:
        return self._track_stop_m() or 0.005

    def _setup_overhead_moves(self, since: float, page):
        """The latest three exposures as (time, lateral distance, yaw, rise, tilt) at the drawing."""
        if self._is_constellation_active():
            poses = self._constellation_overhead_poses(max(since, self.overhead_at, self._wrist_led))
            points = self._watch_pts if self._watch_pts is not None else np.zeros((1, 2))
            return [(t, *self._constellation_watch_move(pose, points, page)) for t, pose in poses[-3:]]
        if not self._watched or not self.marks:
            return []
        recent = self._timed_moves(since, page=page)[-3:]
        if len(recent) < 2:
            return []
        followed = self._followed(page)
        inverse = np.linalg.inv(followed)
        return [(t, geometry.apart(m[2], followed, self._watch_pts), _yaw(inverse @ m[2]),
                 m[3], geometry.tilt_rad(geometry.move_slope(m))) for t, m in recent]

    def _hold_watch_exposures(self, recent):
        """At an existing gauge stand, two large slides or two tilts can confirm a move."""
        if not self._watching or not self.page_record.get("touches"):
            return recent
        pair = recent[-2:]
        large_slide = 4 * self._stop_m()
        if pair[0][0] < pair[1][0] and all(far > large_slide for _, far, _, _, _ in pair):
            self._afresh = True  # travel can stop before the hold's final setup watch
            return pair
        if all(tilt > self.MOVED_RAD for _, _, _, _, tilt in pair):
            return pair
        return recent

    def _overhead_moved(self, since: float = -np.inf, *, page=None) -> str:
        """What the overhead's newest readings say of a sheet moved from where the page in use has it (as the set-up
        began, or a stroke's hold: with the moves it followed since, _followed), or "". A stroke's high look can
        limit the decision to readings since it began."""
        since = max(since, self._still_from, self.clock.now() - self.WATCH_RECENT_S)
        recent = self._setup_overhead_moves(since, page)
        if len(recent) < 2:
            return ""
        stamps, far, turns, rises, tilts = zip(*self._hold_watch_exposures(recent), strict=True)
        self._hold_overhead = (stamps[-1], far[-1])
        if not all(
                f > self._stop_m() or abs(t) > self.MOVED_RAD or abs(r) > self.WATCH_RISE_M or tl > self.MOVED_RAD
                for f, t, r, tl in zip(far, turns, rises, tilts, strict=True)):
            return ""
        far_m, turn_r = float(np.median(far)), float(np.median(turns))
        rise_m, tilt_r = float(np.median(rises)), float(np.median(tilts))
        extra = ""
        if abs(rise_m) > self.WATCH_RISE_M:
            extra += f", {rise_m * 1e3:+.1f} mm along its normal"
        if tilt_r > self.MOVED_RAD:
            extra += f", tilted {np.degrees(tilt_r):.1f} deg"
        return (f"the overhead read the sheet {far_m * 1e3:.1f} mm, {np.degrees(turn_r):+.1f} deg{extra} "
                "from where the page has it")

    def _overlap_patch(self, base: np.ndarray, touch: int, hold: dict, turn) -> np.ndarray | None:
        """One hold's finite base points turned about its tip by `turn` in `base`, or None when missing."""
        patch, tcp = self._patches.get(touch), hold.get("tcp")
        if patch is None or tcp is None:
            return None
        pts = np.asarray(patch, float).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]
        tip = np.asarray(tcp, float)[:3, 3]
        if not len(pts) or not np.isfinite(tip).all():
            return None
        return curved.untilt(base, pts, tip, turn)

    def _hold_overlap_tilt(self, read: dict) -> float | None:
        """Tilt over skin already measured by the holds of the current fit, before adding this touch."""
        from scipy.spatial import cKDTree

        report = (self.page_record.get("surface") or {}).get("report") or {}
        count, touch = report.get("holds", 0), read.get("touch")
        if (count < 2 or touch != count or self.surface_source is not None
                or read.get("frames", self.GAUGE_MIN_FRAMES) < self.GAUGE_MIN_FRAMES):
            return None
        surface = self.surface()
        if surface is None:
            return None
        # The field used the last reading of each hold, including its final height step.
        holds = {r["touch"]: r for r in self.page_record.get("gauge", []) if "touch" in r}
        if set(holds) != set(range(count + 1)) or len({holds[i].get("by") for i in range(count + 1)}) != 1:
            return None
        turn = self.skin_tilt()
        earlier_base = np.asarray(self.page_record["surface"].get("base_from_page", surface.base))
        earlier = [self._overlap_patch(earlier_base, i, holds[i], turn) for i in range(count)]
        newest = self._overlap_patch(surface.base, count, holds[count], turn)
        if newest is None or any(p is None for p in earlier):
            return None
        inside, xy = curved._fitted_skin(surface, newest)
        if len(xy) < 50:
            return None
        earlier_xy = curved._local(earlier_base, np.concatenate(earlier))[:, :2]
        distance = cKDTree(earlier_xy).query(xy)[0]
        return curved.skin_tilt(surface, inside[distance <= self.HOLD_OVERLAP_M])

    def _read_moved(self, read: dict, expect: float | None) -> str:
        """What a hold's reading says of a sheet moving (above), or ""."""
        observed = read.get("motion_gauge", read)
        apart, i = curved.disagree(observed), read.get("touch")
        if observed.get("frames", 2) > 1 and apart > self.MOVED_SPREAD_M:
            return f"touch {i}'s gauge frames {apart * 1e3:.2f} mm apart"
        if expect is not None and abs(observed["height_m"] - expect) > self.MOVED_SKIN_M:
            return (f"touch {i} read the skin {abs(observed['height_m'] - expect) * 1e3:.1f} mm from where the wrist's "
                    "readings before put it")
        if ((surface := self.surface()) is not None
                and not (self._curved() and isinstance(surface, curved.WarpedSurface)
                         and self.surface_field is None)
                and (patch := self._patches.get(i)) is not None and len(patch)):
            tip = np.asarray(read["tcp"], float)[:3, 3] if "tcp" in read else None
            skin = curved.untilt(self.used(), patch, tip, self.skin_tilt())
            if why := self._skin_tilted(skin, read):
                return f"touch {i}: {why}"
            if why := self._skin_gap_moved(curved.skin_gap(surface, skin), f"at touch {i}"):
                return f"touch {i}: {why}"
        self._settle()   # its print read, made now
        if (p := read.get("print") or {}).get("accepted") and self._print_pose(p) is None:
            read["print"] = None   # no reading of the print: a hold that read none, its skin kept (_hold_page)
            self.event(Event.KIND_ERROR, f"touch {i}: its accepted print reading holds no pose (tip_m "
                       f"{p.get('tip_m')!r}, turn_rad {p.get('turn_rad')!r}): taken as a hold that read no print")
            return ""
        place = self._read_place(read)
        before = [p for p in (self._read_place(r) for r in self.page_record.get("gauge", []) if r is not read)
                  if p is not None]
        if place is None or not before:
            return ""
        centre = np.r_[self._watch_pts[-1], 0.0, 1.0] if self._watch_pts is not None else \
            np.r_[0.0, 0.0, 0.0, 1.0]
        offs = [np.linalg.inv(p) @ place for p in before]
        far = float(np.median([np.linalg.norm((d @ centre - centre)[:2]) for d in offs]))
        turn = float(np.median([_yaw(d) for d in offs]))
        step = np.median([(d @ centre - centre)[:2] for d in offs], axis=0)
        if far <= self._stop_m() and abs(turn) <= self.MOVED_RAD:
            # Height and lean are on the gauge read. Disagreements already have a hold_apart entry.
            stamp, off = self._hold_overhead or (None, None)
            read["print_delta"] = {"step_m": step.tolist(), "turn_rad": turn,
                                   "overhead_t": stamp, "overhead_off_m": off}
            return ""
        self._note_hold_apart(read, [r for r in self.page_record.get("gauge", [])
                                     if r is not read and self._read_place(r) is not None], step, turn)
        why = f"touch {i} read the print {far * 1e3:.1f} mm, {np.degrees(turn):+.1f} deg from where the holds before read it"
        if not far <= self.LONE_MAX_M or not self._print_stands():   # a distance that is no number is no misread's
            return why
        read["print"] = None
        self._lone_holds.add(f"gauge-{i}")
        self.event(Event.KIND_PAGE, f"{why}, alone: the strokes' own readings have the print where the page is, so "
                   "its print is left out (its skin kept) and the stroke's hover reads the print there before it goes down")
        return ""

    def _note_hold_apart(self, read: dict, before: list, step, turn: float) -> None:
        """A hold whose print read far from the `before` holds', in the run's events (page_record is replaced at each
        set-up, so page.json keeps only the last one's) and page_record['hold_apart']: where it stood, its height over
        the skin and the tool's lean, the holds it disagrees with likewise, the median step on the page and the
        overhead's newest move of the sheet. On a still bottle five holds running read 8-10 mm off with no turn, the
        overhead within 1 mm of one place (2026-11-24): these say whether that follows the skin's lean or the height."""
        moves = self._timed_moves(self.clock.now() - self.OVERHEAD_VOUCH_RECENT_S) if self.marks else []
        off = (float(geometry.apart(moves[-1][1][2], self._followed(), self._watch_pts))
               if moves and self._watch_pts is not None else None)

        def stands(r: dict) -> str:
            at = ", ".join(f"{v * 1e3:+.1f}" for v in (r.get("xy") or []))
            lean = r.get("tool_tilt_deg")
            return (f"touch {r.get('touch')} at ({at}) mm, {float(r.get('height_m') or 0.0) * 1e3:.1f} mm over its skin"
                    + ("" if lean is None else f", lean {float(lean):.1f} deg"))
        entry = {"touch": read.get("touch"), "t": read.get("t"), "step_m": [float(v) for v in step], "turn_rad": float(turn),
                 "height_m": read.get("height_m"), "tool_tilt_deg": read.get("tool_tilt_deg"), "xy": read.get("xy"),
                 "normal_spread_deg": read.get("normal_spread_deg"), "overhead_off_m": off}
        self.page_record.setdefault("hold_apart", []).append(entry)
        self.event(Event.KIND_PAGE, f"hold apart: {stands(read)}: the print ({step[0] * 1e3:+.1f}, {step[1] * 1e3:+.1f}) "
                   f"mm, {np.degrees(turn):+.1f} deg off " + "; ".join(stands(r) for r in before)
                   + ("" if off is None else f"; the overhead has the sheet {off * 1e3:.1f} mm off the page"))

    # One hold's reading of the print is one reading. On a koi's still print, its markers inked over, a stroke's hold
    # read the print 5.6 mm from the holds before, and the page was set up afresh (1 min 40 s) with the strokes'
    # readings, a few seconds old, all on the print (ros-draw run 0f57, 2026-11-21). With the tracker correcting and
    # nothing held, such a hold's print is left out and its stroke's hover, the second reading, decides: on a sheet
    # that did move it reads the print far off too, and the page is set up afresh from there (_held_off). During a
    # set-up, before any stroke's reading, a far hold stops it as before.
    # The strokes' readings are from before the hold: of a sheet that moved since they say nothing. A curved half-skin
    # moved 30 mm and 12 deg between two strokes (sim2, 2026-11-27) had the next stroke's hold read the print 31.5 mm
    # off, left out as one alone on readings 2-3 s old; the hold's skin was kept, so the page was fitted to holds from
    # both sides of the move and the pen came to 6.5 mm over the skin where it keeps 10. Past LONE_MAX_M a hold is no
    # misread: the farthest a still sheet's hold has been observed to read is 8-10 mm (a bottle, five holds running,
    # 2026-11-24; no bound: a still sheet's hold that reads farther costs a set-up). LONE_MAX_M bounds the drawing's
    # centre alone, as far and stop_m do: a hold that reads the print turned past MOVED_RAD about that centre, its
    # centre in place, is still left to its hover, and 12 deg there moves a point 50 mm out 10.45 mm.
    STANDS_S = 60.0
    LONE_MAX_M = 0.010

    def _print_stands(self) -> bool:
        """Whether the strokes' readings have the print on the page now: the tracker correcting, a reading taken
        within STANDS_S, and none held past its gate."""
        field = getattr(self.tracker, "field", None)
        if field is None or not self.tracker.correcting or not field.samples or field.jump() > 0.0:
            return False
        return self.clock.now() - field.samples[-1][0] <= self.STANDS_S

    def _read_place(self, read: dict) -> np.ndarray | None:
        """Where a hold's sure reading of the print puts the print's page in the base (its tip on the print and its
        markers' turn, on the page it was made on), or None."""
        p = read.get("print") or {}
        if not (p.get("accepted") and p.get("markers", 0) >= self.SURE_MARKERS) or "prior" not in read \
                or read.get("unused") or (pose := self._print_pose(p)) is None:
            return None
        prior, (tip, turn) = np.asarray(read["prior"], float), pose
        xy = (np.linalg.inv(prior) @ [*read["point"], 1.0])[:2]
        move = np.eye(3)
        move[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
        move[:2, 2] = tip - move[:2, :2] @ xy
        return prior @ np.linalg.inv(curved.in_plane(move))

    @staticmethod
    def _print_pose(p: dict) -> tuple[np.ndarray, float] | None:
        """A print reading's pose, (its tip on the print, its turn), or None when it holds none: tip_m or turn_rad
        missing, not the readers' point (x, y, height over the print: inspect.hold_tip, track.lifted_hold) and an
        angle, or not finite. NaN compares false with every limit, so a reading that carried one was neither near nor
        far (_read_moved), and tips of two lengths have no mean (_one_vote)."""
        try:
            tip, turn = np.asarray(p["tip_m"], float), float(p["turn_rad"])
        except (KeyError, TypeError, ValueError):
            return None
        if tip.shape != (3,) or not (np.isfinite(tip).all() and np.isfinite(turn)):
            return None
        return tip[:2], turn

    def _pre_travel(self, op: dict):
        """This op's pre-planned hover travel, when it starts where the arm is (dispatch_drift), from there: planned from
        the stroke's untrimmed end, it began up to the trim off the arm (2 mm when the trim's limit was, 2026-10-20; a
        gap past dispatch_drift's 2 mm is planned again), which the controller swept within 10 ms (blend_start)."""
        from tatbot_motion import blend_start, dispatch_drift

        pre = self._preplan
        if pre is None or pre[0] != op["id"]:
            return None
        try:
            travel = pre[1].result()[0]
        except Exception:
            return None
        if travel is None or not dispatch_drift(travel, self.io.measured(), self.kin, self.motion, pen_down=False)["ok"]:
            return None
        return blend_start(travel, self.io.seed(), self.kin)


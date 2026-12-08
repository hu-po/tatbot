"""Operator pen trim, ink dips/charge, depth holds, and stroke tick/read mixin for ArmExecutor."""
from __future__ import annotations

import functools

import numpy as np
from tatbot_contracts.ros_program import cartridge
from tatbot_description import names

from tatbot_session import (
    charge,
    curved,
    geometry,
    rules,
    track,
)
from tatbot_session import ledger as ledger_mod
from tatbot_session.executor_common import (
    Cancelled,
    P,
    _FlyingStroke,
    _layer_row,
    _yaw,
)
from tatbot_session.ports import Event


class _OpsMixin:
    # --- the operator's pen trim (motion.yaml pen.trim, ros/README.md 4.4) -------------------------
    def trim_target(self) -> float:
        return self.trims.get(cartridge(self.resource), 0.0) if self.resource else 0.0

    def _start_trims(self, program: dict, ledger) -> None:
        """`tatbot ros draw --trim-mm`: each of the program's cartridges starts at its start_trim_m, a pen_trim row like
        a key press's; one the run's ledger already holds a trim for keeps it, so a resume never moves the operator's."""
        start = program.get("start_trim_m")
        if start is None:
            return
        limit = float(self.motion["pen"]["trim"]["limit_m"])
        if abs(start) > limit + 1e-9:
            raise RuntimeError(f"--trim-mm {start * 1e3:+.2f} is past the trim's limit of ±{limit * 1e3:.1f} mm")
        for cart in sorted({cartridge(resource) for resource in program["resources"]} - set(self.trims)):
            self.trims[cart] = float(start)
            ledger.append("pen_trim", self.arm, cartridge=cart, trim_m=round(float(start), 7), start=True)
            self.event(Event.KIND_PEN_TRIM, f"{cart} starts at {start * 1e3:+.2f} mm: the run's --trim-mm")

    # With the +-4 mm trim, depth keyed for one sunk stretch of a forearm carried, one trim per cartridge, onto strokes,
    # set-ups' fresh fields and resumes it was never pressed for, up to the 3RL's whole reach: its tube 1.0 mm over the
    # gauged skin, its needles 3.0 mm past it, where skin_stop_m (2.5 mm past the plan) is the operator's deepest rung
    # (review, 2026-10-21). A needle cartridge's stroke takes the trim no deeper than skin_stop_m past its plan over the
    # highest skin read along it, less the rise it rides by: its own hover's readings and, past its ring, those near its
    # path (_ride_over). A deep trim reaches only as far as those hovers read the skin sunk, and a stroke that holds the
    # keys back says so. A stroke whose own hover read no skin takes skin_stop_m: the hovers about its path lift it, but
    # a sink one of them read never takes it deeper (review, 2026-10-21: keys pressed to -4.0 over skin read 4 mm sunk
    # reached, at their whole depth and unsaid, a stroke 10 mm on whose own hover read no skin). A set-up
    # or a resume eases a trim kept deeper than skin_stop_m back to it (_ease_trims). The keys never go deeper than they
    # set. Replayed over that forearm's presses at +-4 mm (2026-10-20): 41 presses on a stroke whose hover read the skin
    # 0.15 mm under the field held at -2.65 instead of -4.0, the resume's -4.0 eased to -2.5, the two strokes read
    # 3.7-4.1 mm under took -4.0, and nine earlier strokes held 0.06-0.24 mm. The eased trim is a pen_trim row
    # (eased_from_m) a resume starts from; the cap is the sent row's trim_cap_m, which the trim bar shows. The cap is its
    # own key, page.surface.rigid.trim_stop_m (2.5 mm in stack.yaml since 2026-11-20, a 5RL wanting 1-2 mm past the
    # ride; 0 from 2026-11-17, when motion.yaml pen.ride took its 3.3 mm; 3.3 from 2026-11-11, after a depth hold on
    # silicone stopped the keys at 2.5), apart from the skin_stop_m the skin watch sets the page up again at.
    def _cap_for(self, read: list) -> float | None:
        """The deepest trim a stroke over skin read `read` (m over the field) takes; None but for a needle cartridge."""
        if self.pen is None or not self.pen.machine or self.pen.reach_m is None:
            return None
        rigid = curved.config(self.stack)["rigid"]
        stop = float(rigid.get("trim_stop_m", rigid["skin_stop_m"]))   # a stack that names none: its one stop
        return -(stop + (max(0.0, -max(read)) if read else 0.0))   # a skin read under the field: that much deeper

    def _capped(self, cap: float | None) -> float:
        return self.trim_target() if cap is None else max(self.trim_target(), cap)

    def trim_in_use(self) -> float:
        """The cartridge's trim as the stroke in hand takes it: no deeper than its cap (_ride_over)."""
        return self._capped(self._trim_cap)

    def _say_held(self, op_id: str, high: float | None) -> None:
        """Say a stroke takes the trim shallower than the keys set it; high: the most skin read along it over its plan."""
        if (used := self.trim_in_use()) > (keys := self.trim_target()) + 1e-9:
            over = "no skin read at its own hover" if high is None else f"the skin read along it {high * 1e3:+.2f} mm over it at most"
            self.event(Event.KIND_PEN_TRIM, f"{cartridge(self.resource)} {keys * 1e3:+.2f} mm held at {used * 1e3:+.2f} mm on "
                       f"{op_id}: the needles go no deeper than page.surface.rigid.trim_stop_m past its plan, {over}", op_id)

    def _ease_trims(self, ledger, why: str) -> None:
        """A fresh field's (a set-up's or a resume's): each trim kept deeper than _cap_for([]) back to it, and said. A
        cartridge's depth samples ease with it: each sample's depth no deeper than the cap, so a sample taken over it
        keeps its own (its lift over the trim less what the trim rose by), and the layer goes in the row."""
        most = self._cap_for([])
        for cart, trim in sorted(self.trims.items()):
            if most is not None and trim < most - 1e-9:
                self.trims[cart] = most
                layer = self.depth_layers.get(cart)
                if layer is not None:
                    self.depth_layers[cart] = layer = (layer[0], np.maximum(0.0, layer[1] - (most - trim)))
                ledger.append("pen_trim", self.arm, cartridge=cart, trim_m=round(most, 7), eased_from_m=round(trim, 7),
                              **({"layer": _layer_row(*layer)} if layer is not None else {}))
                self.event(Event.KIND_PEN_TRIM, f"{cart} {trim * 1e3:+.2f} mm eased back to {most * 1e3:+.2f} mm: {why}, "
                           "and a deeper trim reaches only where the hovers read the skin sunk")

    def trimmed(self, traj, start_m: float):
        """traj with the pen trim (and its pre-plan's ride fold: _ride_fold), easing from start_m (where the arm is) to
        the cartridge's, and there before a descent enters its slow stretch (tatbot_motion.slow_from_s)."""
        from tatbot_motion import Trim, compose, slow_from_s

        trim, target = Trim(start_m), self.trim_in_use() + self._fold + self._rise
        if abs(target - start_m) < 1e-9:
            return compose(traj, trim)
        by = slow_from_s(traj, self.motion["approach"]["final_m"])
        return compose(traj, trim.to(0.0, target, self.motion["pen"]["trim"], by))

    def _retarget(self, plan):
        """ArmIO.execute's retarget: the goal again, easing to a changed trim from pen.trim.lead_s ahead; None while
        a change still eases in, or when it would not settle before the goal ends (the next goal starts at it)."""
        from tatbot_motion import compose

        cfg = self.motion["pen"]["trim"]

        def retarget(elapsed: float, active):
            trim, target = active.info["trim"], self.trim_in_use() + self._fold + self._rise
            if abs(trim.end_m - target) < 1e-9 or elapsed < trim.settled_s():
                return None
            new = trim.to(elapsed + float(cfg["lead_s"]), target, cfg)
            return compose(plan, new) if new.settled_s() < plan.t[-1] else None

        return retarget

    def on_key(self, key: str) -> None:
        """A numpad key: up/down move the cartridge's trim a step within its limit, each change a ledger
        row a resume starts from. The trim is the cartridge's (its tool's), so it carries through a rinse to the
        next colour (2026-11-02); dip (+) and fewer_dips (-) step its dip scale (dip_key); enter answers a waiting
        pause or latch CONTINUE."""
        if key in ("dip", "fewer_dips"):
            return self.dip_key(key)
        if key == "enter" and not self.io.flag("landed"):   # landed: a swap's, which `client draw` answers
            ok, why = (False, "nothing waits for continue") if self.goal_active and self.waiting is None \
                else self.decide(rules.CONTINUE)
            if not ok:
                self.event(Event.KIND_DECISION, f"enter: {why}")
        if key not in ("up", "down", "reset"):
            return
        if self.ledger is None or self.resource is None:
            return self.event(Event.KIND_PEN_TRIM, f"{key}: no draw is running, so no cartridge to trim")
        step, limit = (float(self.motion["pen"]["trim"][name]) for name in ("step_m", "limit_m"))
        res, cart = self.resource["id"], cartridge(self.resource)
        old, most, of = self.trim_target(), int(limit / step + 1e-6), f" of ±{limit * 1e3:.1f}"
        # Fn+X resets the requested trim to zero, or to the nearest key step to the starting trim in a depth hold.
        # _cap_for separately limits the trim applied to a needle stroke using the skin readings along its path.
        back = key == "reset" and self.depth_holding
        steps = (round(self._hold_from / step) if back else 0) if key == "reset" else round(old / step) + (1 if key == "up" else -1)
        new = max(-most, min(most, steps)) * step
        if abs(new - old) < 1e-12:
            return self.event(Event.KIND_PEN_TRIM, f"{cart} stays {new * 1e3:+.2f} mm" + (f": its limit{of}" if steps else ""))
        self.trims[cart] = new
        self.ledger.append("pen_trim", self.arm, resource=res, cartridge=cart, trim_m=round(new, 7))
        used = self.trim_in_use()
        held = f", held at {used * 1e3:+.2f} mm by the skin read along the stroke" if used > new + 1e-9 else ""
        over = f": the path {(self.pen.height_m + used) * 1e3:.2f} mm over the page" if self.pen else ""
        on = f" ({res} on it)" if res != cart else ""
        self.event(Event.KIND_PEN_TRIM, f"{cart} {new * 1e3:+.2f} mm{of}{on}{held}{over}"
                   + (": back where the depth hold started" if back else ""))

    # --- the operator's dips (charge.py, ros/README.md 6) ---------------------------------------------
    def dip_scale(self) -> float:
        return self.dip_scales.get(self.resource["id"], 1.0) if self.resource else 1.0

    def dip_key(self, key: str) -> None:
        """+ (dip): a dip at the next safe point (a running stroke stops where it is, and goes on from there after
        the dip) and every later dip a step sooner; - (fewer_dips): every later dip a step later. Each a dip_scale
        ledger row a resume starts the resource at. Nothing changes without a running draw, for a resource that
        takes no dips, or on + while a dip runs or is asked."""
        if key == "dip" and self.depth_holding:
            self._depth_taken = True   # depth_hold says what it took
            return
        res, ledger, sign = self.resource, self.ledger, "+" if key == "dip" else "-"
        with self._lock:
            why = None
            if ledger is None or res is None:
                why = "no draw is running, so no cartridge to dip"
            elif res.get("dip") is None:
                why = f"{res['id']} ({res['tool']['id']}) takes no dips"
            elif key == "dip" and (self.dipping or self.dip_asked):
                why = "a dip is running" if self.dipping else "a dip is asked already"
            elif key == "dip":
                self.dip_asked = True
        if why:
            return self.event(Event.KIND_DIP, f"{sign}: {why}; nothing changed")
        old = self.dip_scale()
        new = self.dip_scales[res["id"]] = charge.stepped(old, key)
        ledger.append("dip_scale", self.arm, op=self.op_now or None, resource=res["id"], scale=new, key=sign)
        self.event(Event.KIND_DIP, f"{sign}: {res['id']} dips every {charge.budget_m(res, new) * 1e3:.0f} mm "
                   f"(x{new:.1f}{', its limit' if new == old else ''})" + ("; dipping now" if key == "dip" else ""),
                   self.op_now)

    def _stopped(self, status: str, text: str) -> tuple[str, bool]:
        """Why a stroke goal ended short, and whether it stopped for a dip (_stroke_stop), the machine then off at once."""
        if status == "cancelled" and self._stop_why is not None:
            self.machine_off()
            return f"the sheet moved: {self._stop_why}", False
        if status == "cancelled" and not self.stopping():
            self.machine_off()
            return ("numpad dip" if self.dip_asked else "charge spent"), True
        return {"latched": f"latched: {text}", "cancelled": "cancelled"}.get(status, f"failed: {text}"), False

    def _stroke_stop(self, from_arc: float) -> bool:
        """A stroke goal's should_stop: a land or cancel, a dip due (the numpad asked for one, or the charge has drawn
        its line), or the sheet moved under it (_moved_under)."""
        budget = self._budget()
        return (self.stopping() or self.dip_asked or self._stop_why is not None
                or (budget is not None and charge.spent(self.inked_m, self._arc_now - from_arc, budget)))

    # A stroke draws with the correction its plan took; the readings since (its own while it draws, the overhead's
    # marker moves) go into the filter at once but reach only the strokes after it. On a silicone skin pushed ~30 mm
    # round a bottle mid-stroke (2026-10-24) the overhead and four wrist readings agreed on the move within 5 s, and the
    # stroke drew on the old place 8 s more until the e-stop. Past page.track.stop_m the stroke stops, lifts, and goes
    # on from its arc after the checks between strokes (the sheet followed, or the page set up again). On a curved page
    # _leave_stopped reacquires the page before another approach.
    # Before reacquisition, one reading 40 mm off stopped a stroke, and the arm went back down to look over its old hover, 25 mm over where the skin had been,
    # before the empty look sent it away (fake skin lifted away, ros-draw run d132, 2026-11-19). The owner: "You can't
    # just assume that previous positions are safe to travel to once the skin has moved". A misread costs a set-up:
    # every one-reading stop the rig logged over 2026-11-18/19 was a move a second reading or the look confirmed.
    # The phases of a stroke's goal in which the wrist reads the print and a moved sheet stops it: the descent from the
    # hover and the settle as well as the line. A fixture shoved while the pen came down was first read half a second
    # into the line, 2.7 mm of it drawn on the old place (sim2, 2026-11-12).
    READ_PHASES = (P.PHASE_DESCEND, P.PHASE_SETTLE, P.PHASE_DRAW)

    def _stroke_tilt(self, op_id: str) -> tuple[float, float] | None:
        """The stroke's first hard wrist tilt, otherwise its latest tilt, with its capture time."""
        return (getattr(self.tracker, "drawing_tilt", None) or {}).get(op_id)

    def _stroke_tilt_step(self, op_id: str) -> tuple[float, float, float, float] | None:
        """The stroke's first single-step moving-frame wrist tilt jump past SKIN_TILT_STEP_RAD, if any."""
        return (getattr(self.tracker, "drawing_tilt_step", None) or {}).get(op_id)

    def _take_skin_stop(self, active: str | None = None, ahead: str | None = None) -> str | None:
        """Check moving gaps, any hard tilt from a stroke that finished on this page, and the stencil watch's far
        reading while a stroke drew. `active`: the stroke drawing now, whose tilt its own ticks judge (_moved_turn).
        `ahead`: the stroke about to go down (_over_start), no try of which draws now: a hard tilt read on an earlier
        try of it is a stop like any finished stroke's, and one within the stop is kept for its ticks."""
        return (self._take_gap_stop() or self._finished_tilt_stop(active, ahead)
                or self._take_far_stop() or self._take_oop_tilt_stop())

    def _take_oop_tilt_stop(self) -> str | None:
        """Consume a locked constellation solve whose out-of-plane tilt exceeded MOVED_RAD."""
        oop = getattr(self.tracker, "constellation_oop_tilt", None)
        if oop is None:
            return None
        self.tracker.constellation_oop_tilt = None
        if not (self.tracker.correcting and self._track_stop_m()):
            return None
        self._afresh = True
        _, tilt, op_id = oop
        return (f"constellation tracking reads the sheet on {op_id} tilted {np.degrees(tilt):.1f} deg "
                f"out of plane (past {np.degrees(self.MOVED_RAD):.0f} deg)")

    def _take_far_stop(self) -> str | None:
        """Consume the stencil watch's reading that put the print past page.track.stop_m from where the holds read it
        while a stroke drew (track.Tracker.drawn_far: the first, kept whatever was read after it), a late one from a
        stroke that finished too. It stops once, named by the stroke it was read on; the tracker of the page it
        was read on keeps it, so a fresh page's tracker starts with none whatever the clock reads."""
        far = getattr(self.tracker, "drawn_far", None)
        if far is None:
            return None
        self.tracker.drawn_far = None
        _, off, op_id = far
        return (f"a reading while {op_id} drew puts the print {off * 1e3:.1f} mm from where the holds read it, past "
                f"page.track.stop_m {self._stop_m() * 1e3:.0f} mm")

    def _take_gap_stop(self) -> str | None:
        """Consume moving wrist gaps, including late frames from the previous stroke in a chain."""
        pending = getattr(self.tracker, "drawing_gap", None)
        if not pending:
            return None
        cfg = curved.config(self.stack)["rigid"]
        ride = getattr(self, "_ride", ("", 0.0))
        while pending:
            op_id, gaps = pending.popitem()
            lift = max(0.0, float(ride[1])) if ride and ride[0] == op_id else 0.0
            for gap in gaps:
                if gap is None:
                    continue
                excess = max(0.0, gap - lift) if gap > 0 else -gap
                key = "skin_stop_m" if gap > 0 else "skin_stop_under_m"
                stop = float(cfg[key])
                if excess > stop:
                    note = f" ({excess * 1e3:+.1f} mm net of +{lift * 1e3:.1f} mm ride)" if lift > 0 and gap > 0 else ""
                    return (f"the skin under {op_id} reads {abs(gap) * 1e3:.1f} mm "
                            f"{'over' if gap > 0 else 'under'} the field{note} (past page.surface.rigid.{key} "
                            f"{stop * 1e3:.1f} mm)")
        return None

    def _finished_tilt_stop(self, active: str | None, ahead: str | None = None) -> str | None:
        tilts = getattr(self.tracker, "drawing_tilt", None)
        steps = getattr(self.tracker, "drawing_tilt_step", None)
        if not tilts and not steps:
            return None
        watching = (self.tracker.correcting
                    and float((self.stack["page"].get("track") or {}).get("stop_m", 0.)))
        for op_id in tuple(tilts or ()):
            hard = watching and tilts[op_id][1] > self.SKIN_TILT_RAD
            if op_id == active or (op_id == ahead and not hard):
                continue
            _, tilt = tilts.pop(op_id)
            if hard:
                return self._tilt_reason(op_id, tilt)
        for op_id in tuple(steps or ()):
            if op_id == active:
                continue
            _, step, prev, cur = steps.pop(op_id)
            if watching:
                return self._tilt_step_reason(op_id, step, prev, cur)
        return None

    def _tilt_reason(self, op_id: str, tilt: float) -> str:
        return (f"the skin under {op_id} reads tilted {np.degrees(tilt):.1f} deg off the field "
                f"(past {np.degrees(self.SKIN_TILT_RAD):.0f} deg)")

    def _tilt_step_reason(self, op_id: str, step: float, prev: float, cur: float) -> str:
        return (f"the skin under {op_id} tilted {np.degrees(step):.1f} deg in one step "
                f"({np.degrees(prev):.1f} to {np.degrees(cur):.1f} deg, past "
                f"{np.degrees(self.SKIN_TILT_STEP_RAD):.1f} deg)")

    def _sync_skin_level(self, op_id: str) -> tuple[float, float] | None:
        """Sync the newest moving-frame wrist tilt into _skin_level and return it."""
        now = self.clock.now()
        if self._skin_level[0] > now:
            self._skin_level = (-np.inf, 0.0)
        reading = self._stroke_tilt(op_id)
        if reading is not None:
            at, tilt = reading
            if tilt <= self.MOVED_RAD / 2:
                # Transfer the level vote once. A revoked or future vote cannot be installed again on a retry.
                self.tracker.drawing_tilt.pop(op_id)
            if self._skin_level[0] <= at <= now:
                self._skin_level = reading
            elif self._skin_level[1] <= self.MOVED_RAD / 2 and not (tilt <= self.MOVED_RAD / 2):
                # A delayed nonlevel fit cannot leave a level veto in force against an overhead stop.
                self._skin_level = (-np.inf, 0.0)
        return reading

    def _moved_turn(self, snap, op_id: str) -> str | None:
        """Whether the filter's sheet turned past MOVED_RAD or moving frames read a skin tilt past SKIN_TILT_RAD
        or a single-step tilt jump past SKIN_TILT_STEP_RAD."""
        if hasattr(snap, "sheet") and hasattr(self._chain_snap, "sheet"):
            turn = abs(float(np.angle(np.exp(1j * (_yaw(snap.sheet()) - _yaw(self._chain_snap.sheet()))))))
            if turn > self.MOVED_RAD:
                return (f"the print turned {np.degrees(turn):.1f} deg from where {op_id} draws "
                        f"(past {np.degrees(self.MOVED_RAD):.0f} deg)")
        reading = self._sync_skin_level(op_id)
        if reading is not None and reading[1] > self.SKIN_TILT_RAD:
            return self._tilt_reason(op_id, reading[1])
        step = self._stroke_tilt_step(op_id)
        if step is not None:
            self.tracker.drawing_tilt_step.pop(op_id, None)
            return self._tilt_step_reason(op_id, step[1], step[2], step[3])
        return None

    def _moved_under(self, op: dict, arc_m: float) -> str | None:
        """Why the stroke drawing now must stop: the filter's correction at the pen past page.track.stop_m from the one
        the stroke is drawn with (_chain_snap), the filter's sheet turned or the skin tilted past SKIN_TILT_RAD, or a
        reading that puts the print that far from where the filter has it, held until a second agrees (PageFilter.add):
        the pen does not ink on while it waits for one, and the hover it lifts to looks again (a curved page is set up
        afresh: stroke). A held reading stops one stroke: one no hover confirmed (_jump_seen) stops nothing more. A
        curved page's stencil watch (page.surface.track_correct off) draws with no correction to compare: its stroke
        stops for the rest, the skin, the overhead and the unread frames, and at every tick for a reading far from
        the holds' (_take_far_stop). None otherwise."""
        stop = float((self.stack["page"].get("track") or {}).get("stop_m", 0.0))
        if not stop or not self._reads_strokes():
            return None
        at = {"points_m": [track.point_at(op, arc_m).tolist()]}
        # a fit that failed since this tick asked the workers (Tracker.while_drawing) is said, and ends nothing here
        snap = getattr(self.tracker, "snapshot_drawing", self.tracker.snapshot)() if self.tracker.correcting else None
        if peel_why := self._take_peel_stop():
            self._afresh = True
            return peel_why
        if why := self._take_skin_stop(op["id"]):   # one that asking logged, after the tick's own (_read_under)
            return why
        if (turned := self._moved_turn(snap, op["id"])) is not None:
            return turned
        if (self.marks or self._is_constellation_active()) and (seen := self._seen_off(np.asarray(op["points_m"], float))) is not None:
            return f"{seen} while {op['id']} draws"   # the overhead sees a sheet that left the pen
        moved = 0.0 if snap is None else float(
            np.linalg.norm(snap.corrected(at)[1][0] - self._chain_snap.corrected(at)[1][0]))
        if moved > stop:
            predict = getattr(self._chain_snap, "predict", None)
            sd = "" if predict is None else f", its sigma there {float(predict(at['points_m'])[1][0]) * 1e3:.1f} mm"
            return (f"the print's correction at the pen moved {moved * 1e3:.1f} mm from the one {op['id']} draws with "
                    f"(page.track.stop_m {stop * 1e3:.0f} mm{sd})")
        reads = (getattr(self.tracker, "drawing", None) or {}).get(op["id"], [])[-self.UNREAD_STOP:]
        if self.UNREAD_STOP and len(reads) == self.UNREAD_STOP and not any(self._print_under(op, r) for r in reads):
            if self._unread_in_place(op, reads[0].captured_at):
                return self._jumped(op)
            return (f"the last {self.UNREAD_STOP} readings while {op['id']} draws read no print under the pen: the "
                    "sheet may have left it")
        return self._jumped(op)

    # Frames that read no print mean a sheet that left, or a print the wrist can no longer read. A second pass over an
    # inked mini print (2026-11-22, ros-draw run 2b30, the sheet never touched) read 1-2 of its markers at each stop
    # and none while it drew: its first stroke stopped eight times within 1 mm, each time the page set up afresh, a
    # minute, on holds that agreed to 0.2-0.4 mm, the overhead reading the sheet still throughout. While the overhead
    # reads the sheet where the page has it, unread frames stop nothing: the stroke draws on the page as measured, and
    # a sheet that does leave is the overhead's to read (_seen_off, or no reading at all, which vouches for nothing).
    UNREAD_RECENT_S = 3.0

    # A frame the filter refused may still have read the print. As the pen came down on a stroke of an inked mini
    # print the wrist lost one of the two markers it could still read, and the one left was too few for the filter:
    # the stroke stopped five times on a sheet nobody touched, 50 s of set-up each, the overhead blind to the print
    # under the arm and so vouching for nothing (ros-draw run 3a71, 2026-11-22). Each of those frames put the tip
    # under 1 mm from the stroke. A sheet that left reads no marker, or one far from the line.
    def _print_under(self, op: dict, read) -> bool:
        """A moving frame counts as print present if the vision fit was accepted (even if held by PageFilter),
        if it placed the tip within page.track.stop_m of the stroke's XY polyline, or if a gauge-less frame's
        depth-lifted print read still puts the print within page.track.stop_m of the goal's gauge holds."""
        if read.accepted:
            return True
        line = geometry.stroke_points(op)
        if read.found and track.off_line(line, np.asarray(read.tip_xy, float)) <= self._stop_m():
            return True
        moved = getattr(read, "print_moved_m", None)
        return moved is not None and moved <= self._stop_m()

    def _unread_in_place(self, op: dict, first_unread: float) -> bool:
        """Whether a stroke whose frames read no print draws on: the overhead read the print's markers within
        UNREAD_RECENT_S, after the first of those frames, and has the sheet where the page follows it."""
        since = max(first_unread, self.clock.now() - self.UNREAD_RECENT_S)
        if not self._overhead_vouches(np.asarray(op["points_m"], float), since):
            return False
        if self._unread_said != op["id"]:
            self._unread_said = op["id"]
            self.event(Event.KIND_PAGE, f"track: {self.UNREAD_STOP} readings while {op['id']} draws read no print under "
                       "the pen, and the overhead reads the sheet where the page has it: it draws on the page as "
                       "measured", op["id"])
        return True

    # A stroke whose newest UNREAD_STOP readings while it draws (page.track.stroke_s apart) all failed to read the print
    # stops unless the overhead vouches for the sheet there (_unread_in_place). A fixture pulled out of the overhead's
    # view mid-stroke went on to the stroke's end, 9 s of a running machine where the skin had been, and nothing would
    # have stopped it had the skin come back under it (sim2 test_mini_shove away, 2026-11-19); on the rig a sheet slid
    # 40 mm drew two strokes off the print on 0 of 24 and 0 of 39 readings taken (ros-draw run c265, 2026-11-19).
    UNREAD_STOP = 3

    def _jumped(self, op: dict) -> str | None:
        """_moved_under's held reading alone, asked at every tick of a drawing stroke: the readings in (the tracker's
        tick drained them), no snapshot taken."""
        stop = float((self.stack["page"].get("track") or {}).get("stop_m", 0.0))
        if not stop or self._chain_snap is None or self.tracker is None or not self.tracker.correcting:
            return None
        jump = self.tracker.field.jump(self._jump_seen)   # one reading's: a moved sheet, or a misread
        if jump <= stop:
            return None
        self._jump_seen = self.clock.now()
        return (f"a reading puts the print {jump * 1e3:.1f} mm from where {op['id']} draws, past page.track.stop_m "
                f"{stop * 1e3:.0f} mm, and no second has agreed yet")

    def _over_start(self, program: dict, op: dict, index: int, from_arc: float, ledger, judge: bool) -> bool:
        """Before a stroke's goal: the page as it lies now and the skin read at the stroke's hover. False when `judge`
        and the sheet moved meanwhile, or when a post-hover skin stop required fresh setup."""
        # What the wrist's workers have finished is logged before anything is asked of the arm, none of it waited for:
        # a stroke a dip or a latch ended had no lift to log it (_track_lift), and its finished reading 31 mm from the
        # holds was first logged at the next hover, after the travel there over the page it had left; one finished
        # behind a stroke that joins on waited for that stroke's first tick. What finishes later the page's checks
        # below wait for (not for a stroke the program joins on, `continues`), then the hover, and each tick of the
        # stroke (_read_under).
        self._read_and_stop(program, ledger, op, getattr(self.tracker, "log_ready", lambda: None), op["id"])
        if peel_why := self._take_peel_stop():
            self._afresh = True
            self._reacquire_move(program, ledger, peel_why, op["id"])
            return False
        self.refresh_page(program, ledger, op["id"])   # a big move: set up again before the arm goes over it
        self._off_plan(program, op, index, ledger)
        self._off_clear(program, op, index, ledger)
        # those two wait for every fit and log it (Tracker.off_plan): a stop among them, before the travel below
        if why := self._take_skin_stop(ahead=op["id"]):
            self._reacquire(program, ledger, why, op["id"])
        self._watch_sheet(program, op, from_arc, ledger)
        lately = self._measured_lately(program, op, index, from_arc)
        if not lately:
            self._look_over(program, op, from_arc, ledger)
        self._stroke_hold(program, op, from_arc, ledger)
        began = self.clock.now()
        if not lately:
            self._hover_stop(program, op, from_arc, ledger, index)
        if peel_why := self._take_peel_stop():
            self._afresh = True
            self._reacquire_move(program, ledger, peel_why, op["id"])
            return False
        if why := self._take_skin_stop(ahead=op["id"]):   # the hover also drains outstanding moving frames
            self._reacquire(program, ledger, why, op["id"])
            return False
        return not (judge and self._moved_meanwhile(program, began, op["id"]))

    # The look and the hover stop took ~6 s of every ~14 s stroke on a still silicone print (a 162-stroke koi,
    # 2026-11-21), and the owner asked for them every few strokes, by how long the strokes take, not at each one.
    # What still reads the print at every stroke: the wrist's readings while it draws (which stop it past
    # page.track.stop_m), its lifted end's (_track_lift), and the overhead's watch between strokes (_watch_sheet).
    OVERHEAD_VOUCH_WAIT_S = 1.05     # wait up to one 1 Hz overhead period after stroke end for a fresh vouch
    OVERHEAD_VOUCH_RECENT_S = 2.0    # only wait when the overhead read the print this recently (not blind)

    def _overhead_vouch_ready(self, since: float) -> bool:
        if self._is_constellation_active():
            return bool(self._constellation_overhead_poses(since))
        return bool(self._timed_moves(since))

    def _wait_overhead_vouch(self, points) -> bool:
        """Whether the overhead vouches for the gap since the last stroke ended (_overhead_vouches), waiting up to
        OVERHEAD_VOUCH_WAIT_S after inked_at for the next 1 Hz reading when the overhead read the print recently."""
        if self._overhead_vouches(points):
            return True
        if ((not self.marks and not self._is_constellation_active())
                or self._overhead_vouch_ready(self.inked_at)
                or not self._overhead_vouch_ready(self.clock.now() - self.OVERHEAD_VOUCH_RECENT_S)):
            return False
        height = self._height()
        if height is None or height < float(self.motion["approach"]["standoff_m"]) - 0.001:
            return False
        if self.machine is not None and not self.machine.is_off():
            return False
        until = self.inked_at + self.OVERHEAD_VOUCH_WAIT_S
        while not self._overhead_vouch_ready(self.inked_at) and not self.stopping():
            remaining = until - self.clock.now()
            if remaining <= 0:
                break
            self.clock.sleep(min(0.05, remaining))
            if remaining <= 0.05:   # slept to the deadline: a clock may read a float residual as no time at all
                break
        return not self.stopping() and self._overhead_vouches(points)

    def _measured_lately(self, program: dict, op: dict, index: int, from_arc: float) -> bool:
        """Whether a stroke goes down on the last hover stop's measurement, with no look or hover stop of its own:
        that stop began within page.track.hover_every_s, the stroke starts whole and follows a stroke (a dip took the
        arm off the page), no reading is held to confirm, it gets no hold of its own (a hold's place is a fresh one,
        and its hover is what confirms a hold that read the print far off: _read_moved), the overhead has read the
        sheet in place since the last stroke ended (_wait_overhead_vouch), and a pen that rides the skin its hovers
        read (_ride_over) has a reading kept by its path. Never with hover_every_s 0, nor without hover stops."""
        every = float((self.stack["page"].get("track") or {}).get("hover_every_s", 0.0))
        age = self.clock.now() - self._hover_at
        if (not every or age > every or from_arc > 0 or index == 0 or program["ops"][index - 1]["op"] != "stroke"
                or not self._hover_on() or self.tracker.field.jump() > 0.0 or self._hold_due(op, from_arc)):
            return False
        if self._rides_measured():
            path = self._chain(program, index, from_arc)[1]
            read = [xy for _, xy, _, _ in self._skins if np.min(np.linalg.norm(path - xy, axis=1)) <= self.RIDE_AROUND_M]
            if not read:
                return False
        if not self._wait_overhead_vouch(np.asarray(op["points_m"], float)):
            return False
        age = self.clock.now() - self._hover_at
        if age > every:
            return False
        self.event(Event.KIND_PAGE, f"track: {op['id']} goes down on the hover stop of {age:.0f} s ago "
                   f"(page.track.hover_every_s {every:g})", op["id"])
        return True

    # One stop over each stroke's start, coming down (the owner, 2026-11-19: never travel to a height the skin may have
    # left, and no "high-low-high-low" before a stroke): the arm comes in page.track.look_m over the hover and reads
    # the skin there alone (track.Tracker.skin_here: no print read, nothing into the filter), then steps down to its
    # hold, if one is due, and its hover at the standoff, where the print is read as ever. Standing the hover itself
    # look_m higher read the tip 3-4 mm off the strokes' own readings (15 mm x tan of the pen's 15 deg lean) and
    # stopped strokes for moves that were not (fake skin, 2026-11-19); a hold then a hover climbed back up between.
    LOOK_CONFIRM_S = 0.2   # pause before a second look read when the skin already sits past skin_m under skin_stop_m
    # Cap the high look's total tip height above the skin (pen.height_m + approach.standoff_m + look) so the curved
    # gauge's [CORE_M, CORE_M + RING_M] = [8, 20] mm ring never clips gauge.SUPPORT_M (40 mm): at 39.0 mm (14 mm
    # rehearsal + 10 mm standoff + 15 mm look) the sphere cap shrinks to sqrt(40^2 - 39^2) = 8.9 mm and drops out on
    # convex flanks (< CORE_M = 8 mm). 28 mm leaves riding strokes unchanged (1.7 + 10 + 15 = 26.7 mm), keeps 100% of
    # the [8, 20] mm ring inside SUPPORT_M even on R=40 mm flanks or 5 mm sunk skin, and stays below the >29 mm D405
    # height-shortening regime while still testing coarse skin_stop_m / skin_stop_under_m stops.
    LOOK_MAX_HEIGHT_M = 0.028

    def _look_m(self) -> float | None:
        """Effective look height above hover standoff for `_look_over`, or None when page.track.look_m is disabled."""
        configured = float((self.stack["page"].get("track") or {}).get("look_m", 0.0))
        if configured <= 0.0:
            return None
        standoff = float((self.motion.get("approach") or {}).get("standoff_m", 0.010))
        pen_h = max(0.0, float(self.pen.height_m)) if self.pen is not None else 0.0
        return max(0.0, min(configured, self.LOOK_MAX_HEIGHT_M - (standoff + pen_h)))

    def _look_skin(self, cfg: dict) -> tuple[float | None, str]:
        """Return the deciding gap and any tilt or support refusal. Either gap in the positive warning band
        needs a second exposure under power off. A stop on the first exposure stands immediately."""
        for attempt in range(2):
            skin = self.tracker.skin_here()
            surface = self.setup_surface() or self.surface()
            fitted, whole = curved.stopped_gaps(surface, skin)
            if fitted is None and whole is None:
                return None, ""
            if why := self._skin_tilted(skin):
                return fitted if fitted is not None else whole, why
            if whole is not None and self._gap_stop(whole, cfg):
                return whole, ""
            if fitted is None:
                return whole, "under 50 skin points inside the fitted extent: no supported gap at the high look"
            if self._gap_stop(fitted, cfg):
                return fitted, ""
            warn = float(cfg.get("skin_m", 0.0))
            highest = fitted if whole is None else max(fitted, whole)
            if attempt or not (0.0 < warn < highest):
                return fitted, ""
            self.require_off("high look confirmation")
            self.clock.sleep(self.LOOK_CONFIRM_S)

    def _look_no_skin(self, program: dict, op: dict, look: float, cfg: dict, ledger) -> None:
        """Handle a high look whose curved gauge ring read no skin: if agreeing constellation markers in that same
        frame still confirm the page within the height and lateral stop bounds, continue to hover rather than wiping
        the filter on a dark-ink depth dropout; otherwise reacquire."""
        seen = self.tracker.constellation_here(self.surface()) if hasattr(self.tracker, "constellation_here") else None
        if seen is not None:
            stop_z = float(cfg["skin_stop_m" if seen["gap_m"] > 0 else "skin_stop_under_m"])
            stop_xy = float((self.stack["page"].get("track") or {}).get("stop_m", 0.005))
            side = "over" if seen["gap_m"] > 0 else "under"
            if abs(seen["gap_m"]) <= stop_z and seen["off_m"] <= stop_xy:
                self.event(Event.KIND_PAGE,
                           f"track: {op['id']}'s look, {look * 1e3:.0f} mm over its hover, reads no skin under the tip, "
                           f"but {seen['markers']} markers confirm the page ({abs(seen['gap_m']) * 1e3:.2f} mm {side} "
                           f"the field, {seen['off_m'] * 1e3:.2f} mm off)", op["id"])
                return
            self._reacquire(program, ledger,
                            f"{op['id']}'s look, {look * 1e3:.0f} mm over its hover, reads no skin under the tip and "
                            f"{seen['markers']} markers sit {abs(seen['gap_m']) * 1e3:.2f} mm {side} the field, "
                            f"{seen['off_m'] * 1e3:.2f} mm off", op["id"])
            return
        # no skin and no confirming constellation markers where the field has it: the sheet left
        self._reacquire(program, ledger, f"{op['id']}'s look, {look * 1e3:.0f} mm over its hover, reads no skin "
                        "where the page has it: the sheet may have left", op["id"])

    def _look_over(self, program: dict, op: dict, from_arc: float, ledger) -> None:
        """Before a curved page's stroke: the look over its start (up to look_m over the standoff, capped so total tip
        height above skin stays within LOOK_MAX_HEIGHT_M when hover is lower) and the skin read there against the field;
        past skin_stop_m over it or skin_stop_under_m under it, or no skin read there at all, the skin moved since it
        was measured, and the page is set up afresh (_reacquire) before anything goes lower.
        Nothing without look_m, a field, or the tracker's camera, nor for a stroke that joins its chain pen-down."""
        look = self._look_m()
        cam = getattr(self.tracker, "cam", None)
        if look is None or not self._curved() or self.surface() is None or cam is None or self._joins(op, from_arc):
            return
        snap = self.tracker.snapshot() if self.tracker.correcting else None
        began = self.clock.now()
        slide = self._approach_slide(op)
        self.move(lambda: self.plan_hover(op, self.io.seed(), snap, from_arc, look), P.PHASE_TRAVEL,
                  f"{op['id']} look", ledger)
        self.trim_end = 0.0   # a travel carries no pen trim
        # Keep the dispatch cursor for the post-wrist check, including earlier readings now in view.
        if overhead_move := self._overhead_moved(since=began) or slide(advance=False):
            self._reacquire(program, ledger, overhead_move, op["id"])
            return
        cfg = curved.config(self.stack)["rigid"]
        gap, why = self._look_skin(cfg)
        # Read the overhead's fresh marker moves again after the high look (including any confirmation pause).
        if overhead_move := self._overhead_moved(since=began) or slide():
            self._reacquire(program, ledger, overhead_move, op["id"])
            return
        if gap is None:
            self._look_no_skin(program, op, look, cfg, ledger)
            return
        if why:
            self._reacquire(program, ledger, f"{op['id']}'s look, {look * 1e3:.0f} mm over its hover: {why}", op["id"])
            return
        stop = float(cfg[key := "skin_stop_m" if gap > 0 else "skin_stop_under_m"])
        text = (f"track: the skin at {op['id']}'s look, {look * 1e3:.0f} mm over its hover, reads {abs(gap) * 1e3:.2f} "
                f"mm {'over' if gap > 0 else 'under'} the field")
        if abs(gap) <= stop:
            self.event(Event.KIND_PAGE, text, op["id"])
            return
        self._reacquire(program, ledger, f"{text}, past page.surface.rigid.{key} {stop * 1e3:.1f}: the skin rose or "
                        "sank since it was measured", op["id"])

    # --- the depth hold (ros/README.md 4.4) -------------------------------------------------------------
    # On a person the depth is the operator's to see, not the gauge's to guess: the heart of 2026-11-07 was finished
    # 2.7 mm from where the skin was felt, after a first stroke 2 mm too deep. So before a needle cartridge's first dip
    # the pen goes to a stroke as that stroke would (page checks, hover, ride and the trim's cap alike, so the depth
    # taken is one the strokes reach), the machine running and no ink on the needles, and holds there while the keys
    # trim it; + takes it. With pen.trim.hold.samples past 1 it holds at that many places on the cartridge's own lines
    # (curved.depth_points: the drawing's centre, its outer limits, then between them), the first from hold.start_m and
    # each after it lead_m over the depths held before it: a forearm takes the needle differently over its crest and its
    # flank, and the arm's error turns with its pose, which no hover reads (2026-11-17). The cartridge's trim is then the
    # deepest sample's, and the strokes ride the others' lift over it between them (curved.Sampled); the keys still move
    # the trim. Its rows (holding, sampled, then taken or left) are what a resume keeps and the viewer's trim cell shows.
    def _depth_due(self, program: dict, index: int, ledger) -> bool:
        ops, cfg = program["ops"], self.motion["pen"]["trim"].get("hold")
        if not cfg or program.get("substrate") not in cfg["substrates"] or index >= len(ops):
            return False
        op, res = ops[index], self.resource
        return (op["op"] == "stroke" and op["resource_id"] == res["id"] and not op.get("continues")
                and self._cap_for([]) is not None and cartridge(res) not in self.depth_held
                and ledger_mod.resume_arc(ledger.rows(), self.arm, op["id"]) <= 0)

    def _depth_first(self, program: dict, index: int, ledger) -> None:
        """The depth hold at the stroke at `index`, until its depth is taken, when one is due there. The station is
        read first, as the dip after the hold will read it (cap.station_seen): unread, the run ends with no needle on
        the skin."""
        if not self._depth_due(program, index, ledger):
            return
        from tatbot_session import cap

        try:
            cap.station_seen(self, program["ops"][index]["id"])
        except RuntimeError as error:
            raise RuntimeError(f"{error}: read before the depth hold, so no needle has touched the skin; give the "
                               "overhead a clear view of the palette's tag, then draw again") from error
        previous, retries = None, 0
        self._depth_trips = {}
        try:
            while True:
                self._check_depth_stop()
                if not self._depth_due(program, index, ledger):
                    return
                if retries >= self.SETUP_MOVES:
                    self.clear_view(ledger)
                    self._check_depth_stop()
                    raise RuntimeError(f"depth hold at {program['ops'][index]['id']} stopped {retries} times at sample "
                                       f"{previous} without taking a sample: not drawn; check the skin and tracking")
                moved = self.depth_hold(program, index, ledger)
                if moved != previous:
                    retries = 0
                if moved is not None:
                    retries += 1
                previous = moved
        finally:
            self._depth_trips.clear()

    def _check_depth_stop(self) -> None:
        if self.land_requested:
            self.land()
        if self.cancelled():
            raise Cancelled()

    def _depth_places(self, program: dict, index: int) -> list:
        """The depth hold's samples for the stroke at `index`'s cartridge, [(op index, arc, print xy)]: that stroke's
        start alone with hold.samples 1, else curved.depth_points (that start when they find none)."""
        op, count = program["ops"][index], int(self.motion["pen"]["trim"]["hold"].get("samples", 1))
        first = [(index, 0.0, np.asarray(op["points_m"], float).reshape(-1, 2)[0])]
        return first if count <= 1 else curved.depth_points(program, op["resource_id"], count) or first

    def depth_hold(self, program: dict, index: int, ledger) -> int | None:
        """Take the remaining samples at this cartridge's stroke. Return the sample number if a post-hover
        move forced a fresh setup. Completion or an operator interruption ends the series of automatic retries."""
        cart, places = cartridge(self.resource), self._depth_places(program, index)
        self.depth_layers.pop(cart, None)   # its samples are held without the last layer
        saved = {(row["op"], row["along_m"], tuple(row["xy_m"])): row for row in ledger.rows()
                 if row.get("event") == "depth_hold"
                 and row.get("arm") == self.arm and row.get("cartridge") == cart and row.get("state") == "sampled"
                 and row.get("samples") == len(places)}
        taken = {}
        for k, (at, arc, xy) in enumerate(places, 1):
            address = program["ops"][at]["id"], round(float(arc), 6), tuple(round(float(v), 6) for v in xy)
            if address in saved:
                taken[k] = saved[address]
        for k, (at, arc, xy) in enumerate(places, 1):
            if k in taken:
                continue
            op = program["ops"][at]
            self.op_now = op["id"]
            self._sample_from(self.motion["pen"]["trim"]["hold"], taken, ledger, k)
            if not self._over_start(program, op, at, arc, ledger, judge=False):
                return k
            row = self._depth_sample(program, at, arc, xy, (k, len(places)), ledger)
            if row is None:
                return None
            taken[k] = row
        if len(places) > 1:
            self._depth_take(program["ops"][index], [taken[k] for k in range(1, len(places) + 1)], ledger)

    def _sample_from(self, cfg: dict, taken: dict, ledger, k: int) -> None:
        """Where a sample's keys start: the first at the cartridge's trim, or hold.start_m when it has none; a later
        one hold.lead_m over the depths the samples before it held (their median), in the keys' steps and limit."""
        res = self.resource
        cart = cartridge(res)
        if not taken:
            if cart not in self.trims:
                self.trims[cart] = float(cfg["start_m"])
                ledger.append("pen_trim", self.arm, resource=res["id"], cartridge=cart, trim_m=round(self.trims[cart], 7),
                              start=True)
            return
        step, limit = (float(self.motion["pen"]["trim"][name]) for name in ("step_m", "limit_m"))
        held, lead, most = float(np.median([row["held_m"] for row in taken.values()])), float(cfg["lead_m"]), round(limit / step)
        start = max(-most, min(most, int(np.ceil((held + lead) / step - 1e-6)))) * step
        if cart in self.trims and abs(start - self.trims[cart]) < 1e-12:
            return
        self.trims[cart] = start
        ledger.append("pen_trim", self.arm, resource=res["id"], cartridge=cart, trim_m=round(start, 7), sample=k)
        self.event(Event.KIND_PEN_TRIM, f"{cart} starts depth sample {k} at {start * 1e3:+.2f} mm: {lead * 1e3:.2f} mm over "
                   f"the {len(taken)} taken (held {held * 1e3:+.2f} mm, their median)")

    def _depth_sample(self, program: dict, index: int, arc: float, xy, of: tuple[int, int],
                      ledger) -> dict | None:
        """One sample of the depth hold, `arc` along the stroke at `index` (of: its number and how many): the pen there
        as the stroke would go down, the machine running, held while the keys trim it until + takes it. Its row
        (`sampled`, or `taken` for a hold of one); None when it was left."""
        from tatbot_motion import dwell

        op, res, cfg, (k, n) = program["ops"][index], self.resource, self.motion["pen"]["trim"]["hold"], of
        cart = cartridge(res)
        self._ride_over(program, index, arc)
        self.snag_guard(True)
        if not self.machine_running(op["id"], index, ledger, again=False):
            self.lift_off(f"{op['id']} lift to measure the skin again", ledger)
            return None
        snap = self._snap(op)
        self._preplan, self._fold, self._rise = None, 0.0, 0.0
        traj = self.plan({**program, "draw_ends": "stop"}, op, arc, False, self.io.seed(), snap=snap)
        self._use_snap(op, snap)
        down = int(np.flatnonzero(np.asarray(traj.phase) == P.PHASE_DRAW)[0])
        keys = "Fn+S presses it, Fn+W lifts it, Fn+E takes the depth"
        if n == 1:
            self.event(Event.KIND_PEN_TRIM, f"depth hold at the start of {op['id']}: the needle runs with no ink, {cart} at "
                       f"{self.trim_target() * 1e3:+.2f} mm; {keys} and dips", op["id"])
        else:
            self.event(Event.KIND_PEN_TRIM, f"depth sample {k} of {n}, {arc * 1e3:.1f} mm along {op['id']} at "
                       f"({xy[0] * 1e3:+.1f} {xy[1] * 1e3:+.1f}) mm on the print: the needle runs with no ink, {cart} at "
                       f"{self.trim_target() * 1e3:+.2f} mm; {keys} there", op["id"])
        place = {} if n == 1 else {"sample": k, "samples": n, "along_m": round(float(arc), 6),
                                   "xy_m": [round(float(v), 6) for v in xy]}
        ledger.append("depth_hold", self.arm, op=op["id"], resource=res["id"], cartridge=cart, state="holding", **place,
                      **({"trim_cap_m": round(self._trim_cap, 6)} if self._trim_cap is not None else {}))
        self.feedback(phase=P.PHASE_SETTLE, op_id=op["id"], index=index)
        start, at, self._depth_taken, self.depth_holding = 0, 0.0, False, True
        self._hold_from, began = self.trim_target(), self.clock.now()
        try:
            while True:
                plan = dwell(traj, start, down, float(cfg["window_s"]), 1.0 / self.knot_rate)
                status, reached, _ = self.io.execute(self.trimmed(plan, at), retarget=self._retarget(plan),
                                                     should_stop=lambda: self.stopping() or self._depth_taken)
                sent = self.io.active   # a key press replaced it
                at = self.trim_end = float(sent.info["trim"].value(sent.t[reached]))
                if status != "ok" or self._depth_taken:
                    break
                start = down   # nobody took it: another window, from where it holds
        finally:
            self.depth_holding = False
            self.machine_off()
        dry = round(float(self.clock.now() - began), 1)   # the machine ran there this long, the descent with it
        ok = self._depth_taken and status in ("ok", "cancelled") and not self.stopping()
        state = ("taken" if n == 1 else "sampled") if ok else "left"
        row = ledger.append("depth_hold", self.arm, op=op["id"], resource=res["id"], cartridge=cart, state=state,
                            trim_m=round(self.trim_target(), 7), held_m=round(at, 7), dry_s=dry, **place,
                            **({"ride_m": round(self._ride[1], 6), "trim_cap_m": round(self._trim_cap, 6)}
                               if n > 1 and self._trim_cap is not None else {}))
        if ok and n == 1:
            self._depth_trips.pop(k, None)
            self.depth_held.add(cart)
            self.event(Event.KIND_PEN_TRIM, f"depth taken: {cart} draws at {at * 1e3:+.2f} mm; dipping", op["id"])
        elif ok:
            self._depth_trips.pop(k, None)
            keyed = self.trim_target()
            self.event(Event.KIND_PEN_TRIM, f"depth sample {k} of {n} taken at {keyed * 1e3:+.2f} mm"
                       + (f", held at {at * 1e3:+.2f} mm by the skin read along the stroke" if at > keyed + 1e-9 else "")
                       + f"; the machine ran {dry:.0f} s there", op["id"])
        elif status == "cancelled" and not self.land_requested:
            raise Cancelled()
        else:
            self._depth_trips[k] = self._latched(program, op, index, ledger, status, self._depth_trips.get(k, 0))
        self.lift_off(f"{op['id']} lift after the depth hold" if n == 1 else
                      f"{op['id']} lift after depth sample {k} of {n}", ledger)
        return row if ok else None

    def _depth_advisory(self, base: float) -> str:
        """Advise when the taken depth leaves < 0.75 mm nominal needle penetration (stationary samples feel deeper)."""
        pen = self.pen
        if not pen or not pen.reach_m:
            return ""
        nominal = float(pen.reach_m) - (float(pen.height_m) + base)
        if nominal < 0.00075:
            return f" (warning: nominal needle depth {nominal * 1e3:+.2f} mm may draw faintly once moving)"
        return f" (nominal needle depth {nominal * 1e3:+.2f} mm)"

    def _depth_take(self, op: dict, rows: list, ledger) -> None:
        """The depth from a hold's samples (`rows`, in turn): the cartridge's trim the deepest one's keys, and each
        sample's lift over it a layer the strokes ride between them (curved.Sampled), which the taken row keeps. A
        flat page plans on no surface for a layer to lift: it draws at their median, in the keys' steps."""
        trim_cfg = self.motion["pen"]["trim"]
        res, step, limit = self.resource, float(trim_cfg["step_m"]), float(trim_cfg["limit_m"])
        draw_offset = float((trim_cfg.get("hold") or {}).get("draw_offset_m", 0.0))
        cart, keys, curved_page = cartridge(res), np.array([row["trim_m"] for row in rows], float), self._curved()
        at = np.array([row["xy_m"] for row in rows], float)
        raw_base = float(keys.min()) if curved_page else round(float(np.median(keys)) / step) * step
        base = max(-limit, min(limit, raw_base + draw_offset))
        if abs(base - self.trim_target()) > 1e-12:
            self.trims[cart] = base
            ledger.append("pen_trim", self.arm, resource=res["id"], cartridge=cart, trim_m=round(base, 7))
        self.depth_held = self.depth_held | {cart}
        if curved_page:
            self.depth_layers[cart] = (at, keys - raw_base)
        held = [row["held_m"] for row in rows]
        ledger.append("depth_hold", self.arm, op=op["id"], resource=res["id"], cartridge=cart, state="taken",
                      trim_m=round(base, 7), held_m=rows[int(np.argmin(np.abs(keys - raw_base)))]["held_m"],
                      samples=len(rows), **({"layer": _layer_row(at, keys - raw_base)} if curved_page else {}))
        ride = (f"where the deepest was taken and up to {(keys - raw_base).max() * 1e3:.2f} mm over it toward the others"
                if curved_page else "at their median: a flat page has no surface for the samples to lift")
        self.event(Event.KIND_PEN_TRIM, f"depth taken at {len(rows)} samples (keyed {keys.min() * 1e3:+.2f}.."
                   f"{keys.max() * 1e3:+.2f} mm, held {min(held) * 1e3:+.2f}..{max(held) * 1e3:+.2f}): {cart} draws at "
                   f"{base * 1e3:+.2f} mm {ride}{self._depth_advisory(base)}; dipping", op["id"])

    def stroke(self, program: dict, index: int, ledger) -> None:
        op = program["ops"][index]
        length = geometry.stroke_length(op["points_m"], closed=bool(op.get("closed")))
        from_arc, trips, judged = ledger_mod.resume_arc(ledger.rows(), self.arm, op["id"]), 0, False
        while True:
            if not self._over_start(program, op, index, from_arc, ledger, judge=not judged):
                judged = True   # once a stroke: refresh_page judges it, the hover measures again
                continue
            if self._dip_first(program["ops"], index, from_arc):
                return   # _run_ops dips, and the stroke goes on from from_arc
            self._ride_over(program, index, from_arc)
            self.snag_guard(True)   # a riding pen's only
            if self.pen and self.pen.machine and not self.machine_running(op["id"], index, ledger, again=False):
                # going on after a pause or a latch (below): the needle off the skin along its normal first, and the
                # skin measured again before it goes back in (a person may have moved while the arm waited)
                self.lift_off(f"{op['id']} lift to measure the skin again", ledger)
                continue
            traj, sent = self.dispatch_plan(program, op, from_arc, ledger.rows())
            ledger.append("sent", self.arm, op=op["id"], index=index, arc_m=from_arc, **self._correction_row(),
                          **({"ride_m": round(self._ride[1], 6)} if self._ride[1] else {}),
                          **({"trim_cap_m": round(self._trim_cap, 6)} if self._trim_cap is not None else {}),
                          **({"fold_m": round(self._fold, 6)} if self._fold else {}),
                          **({"rise_m": round(self._rise, 6)} if self._rise else {}))
            self.event(Event.KIND_OP_SENT, f"{len(traj.t)} knots, {traj.t[-1]:.1f} s from arc {from_arc * 1000:.1f} mm"
                       + self._ends_text(traj), op["id"])
            self._arc_now, self._stop_why = from_arc, None
            status, reached, text = self.io.execute(sent, should_stop=functools.partial(self._stroke_stop, from_arc),
                                                    on_tick=self._ticker(program, index, op, traj, ledger),
                                                    retarget=self._retarget(traj))
            self.inked_at = self.clock.now()
            sent = self.io.active   # a trim change mid-goal replaced it
            self.trim_end = float(sent.info["trim"].value(sent.t[reached]))
            if status == "ok":
                self.inked_m += length - from_arc
                ledger.append("done", self.arm, op=op["id"], index=index, arc_m=length, **self._drawn_row(op["id"], traj))
                self.event(Event.KIND_OP_DONE, "", op["id"])
                self._track_lift(program, op, ledger)
                return
            self._preplan = None
            reason, for_dip = self._stopped(status, text)
            arc, finished = self._ended_short(op, index, traj, reached, from_arc, reason, ledger)
            if for_dip:
                return   # _run_ops lifts and dips, and the stroke goes on from its arc
            if status == "cancelled" and not self.land_requested and self._stop_why is None:
                raise Cancelled()
            if self._stop_why is None:   # a moved sheet waits for no decision: the checks between strokes take it
                trips = self._latched(program, op, index, ledger, status, trips)
            self._stuck(op, from_arc, arc, finished, ledger)
            self._leave_stopped(program, op, arc, finished, ledger)
            if finished:
                return
            from_arc = arc

    # A stroke that stops for a moved sheet goes on from its arc once the page is set up again; nothing ended that. Round
    # a 33 mm bottle (ros-draw 68f5, 2026-11-23) s0003 stopped at arc 43.4 mm on the skin tilted 5.1 deg off the field,
    # and after each fresh set-up stopped there again within 4 s (6.2, 5.7 deg): three set-ups over the skin until the
    # run was cancelled by hand. A stroke that stops again without drawing STOP_PROGRESS_M past where it went on,
    # STOP_REPEATS times in a row, is the same reading every time, not a move: the run ends, the arm back at rest.
    STOP_PROGRESS_M, STOP_REPEATS = 0.002, 2

    def _stuck(self, op: dict, from_arc: float, arc: float, finished: bool, ledger) -> None:
        """Count a stroke's stops for a moved sheet (_moved_under) that drew under STOP_PROGRESS_M past where it went
        on; at STOP_REPEATS in a row the arm goes back to rest (clear_view lifts off first) and the run ends
        (RuntimeError). A stop that drew farther, or a stroke finished, starts the count again."""
        if self._stop_why is None or finished:
            self._repeats.pop(op["id"], None)
            return
        if op["id"] not in self._repeats or arc - from_arc >= self.STOP_PROGRESS_M:
            self._repeats[op["id"]] = 0   # its first stop, or one after it drew on: no repeat yet
            return
        self._repeats[op["id"]] += 1
        if self._repeats[op["id"]] < self.STOP_REPEATS:
            return
        self.event(Event.KIND_PAGE, f"{op['id']} stopped {self.STOP_REPEATS + 1} times at arc {arc * 1e3:.1f} mm, "
                   f"{self.STOP_REPEATS} of them within {self.STOP_PROGRESS_M * 1e3:.0f} mm of where it went on: the arm "
                   "goes back to rest", op["id"])
        self.clear_view(ledger)
        raise RuntimeError(f"{op['id']} stopped {self.STOP_REPEATS + 1} times at arc {arc * 1e3:.1f} mm, each time "
                           f"within {self.STOP_PROGRESS_M * 1e3:.0f} mm of where it went on ({self._stop_why}): the "
                           "same reading after every fresh set-up is the skin or its field there, not a moved sheet. "
                           "The run ends with the arm at rest; look at the skin and the field at that arc before "
                           "drawing again")

    def _leave_stopped(self, program: dict, op: dict, arc: float, finished: bool, ledger) -> None:
        """Reacquire a curved or constellation page after a move/peel stop. Other interrupted goals lift along the local normal."""
        if self._stop_why is not None and (self._curved() or getattr(self, "_afresh", False)
                                           or self._is_constellation_active(program)):
            return self._reacquire(program, ledger, f"{self._stop_why} at arc {arc * 1e3:.1f} mm", op["id"])
        self.lift_off(f"{op['id']} lift" + ("" if finished else " to measure the skin again"), ledger)

    # A stroke goal that latched or failed waits for a decision (land lands), but a snag-guard trip takes the needle out
    # at once (_withdraw) and goes on by itself, measured again; its second on the stroke sets the page up again first,
    # its third waits for a decision with the needle out. Returns the stroke's snag trips.
    def _latched(self, program: dict, op: dict, index: int, ledger, status: str, trips: int) -> int:
        trips += (snag := status == "latched" and self.io.latch_reason == names.LATCH_GUARD_SNAG)
        out = snag and self._withdraw(op["id"], trips > 2)
        if not (out and trips < 3) and self.wait_decision("latched", op["id"], index, ledger) == rules.LAND:
            self.land()
        if out and trips == 2:
            self._reacquire(program, ledger, f"the snag guard tripped twice on {op['id']}", op["id"])
        return trips

    # A snag-guard trip (reason 11) takes the needle out at once, a standoff along the pen from wherever it stopped and
    # under the guard (its level outlives the latch), the latch released as a continue releases it (refused alike), the
    # machine off: before, it stayed in the skin until someone decided (up to resume_timeout_s). False, the arm holding,
    # when the release is refused or the guard holds this lift too (the needle held in the work): a person frees it.
    def _withdraw(self, op_id: str, decide: bool) -> bool:
        from tatbot_motion.clik import PlanError

        self.machine_off()
        ok, text = (False, why) if (why := self.continue_refusal(self.io.measured())) else self.io.unlatch()
        if ok and not self._at_rest():   # at rest: no pen in the work
            try:
                status, _, text = self.io.execute(self.lift_plan(float(self.motion["approach"]["standoff_m"]),
                                                                 -self.tcp()[:3, 2]))   # out, a land or cancel asked or not
                ok = status == "ok"
            except PlanError as exc:   # a withdraw that cannot be planned holds the arm; it never ends the run
                ok, text = False, str(exc)
        self.event(Event.KIND_LATCHED, "snag guard: the needle stood off its commanded path, held in the work or carrying "
                   "it; the machine off, " + (("withdrawn along the pen" + ("; continue goes on, land lands" if decide else ""))
                                              if ok else f"not withdrawn: {text}; it holds there: free the needle, then "
                                              "continue or land"), op_id)
        return ok

    def _drawn_row(self, op_id: str, traj) -> dict:
        """The ledger's record of what the stroke goal that just ended drew: its measured pen-down samples (`line`,
        for drawn.svg across resumes), when each was taken and the arc commanded then (`line_t`, `line_arc`, for
        the run's drawn dose)."""
        return {"line": self.drawn[op_id][-1], "line_t": self.drawn_t[op_id][-1], "line_arc": self.drawn_arc[op_id][-1],
                **{key: traj.info[key] for key in ("point_arc_m", "line_start_s") if key in traj.info}}

    def _ended_short(self, op: dict, index: int, traj, reached: int, from_arc: float, reason: str,
                     ledger) -> tuple[float, bool]:
        """A stroke goal that ended short of `ok`: (the arc reached, finished). Finished when it stopped in the final
        lift: the stroke is drawn, `done`, since resuming would dot its end again; else `aborted` at the arc. The
        line it drew counts against the charge."""
        sent, samples = self.io.active, self._drawn_row(op["id"], traj)
        length = geometry.stroke_length(op["points_m"], closed=bool(op.get("closed")))
        drawn = np.flatnonzero(np.asarray(traj.phase) == P.PHASE_DRAW)
        visited = drawn[drawn <= reached]
        witness = reached
        if len(visited):
            distance = np.linalg.norm(sent.tip[visited] - self.tcp()[:3, 3], axis=1)
            witness = int(visited[np.argmin(distance)])
        arc = geometry.arc_at(sent, witness)
        finish_knot = sent.info.get("finish_knot")
        near_end = (witness >= finish_knot if finish_knot is not None
                    else arc >= length - float(self.motion["resume_reapproach_m"]))
        finished = bool((len(drawn) and reached > drawn[-1]) or near_end)
        self.inked_m += max(0.0, (length if finished else arc) - from_arc)
        if finished:
            ledger.append("done", self.arm, op=op["id"], index=index, arc_m=length, reason=reason, **samples)
            self.event(Event.KIND_OP_DONE, f"{reason} after the stroke was drawn", op["id"])
        else:
            ledger.append("aborted", self.arm, op=op["id"], index=index, arc_m=arc, reason=reason, **samples)
            self.event(Event.KIND_OP_ABORTED, f"{reason} at arc {arc * 1000:.1f} mm", op["id"])
        return arc, finished

    MOVED_EVERY_S = 0.5   # a stroke's correction checked against the filter's this often (its readings' stroke_s)

    def _ticker(self, program, index, op, traj, ledger):
        """on_tick for a stroke goal: the arc reached, feedback at 10 Hz, drawn samples at 20 Hz and one when the pen-down
        knots end (the stroke's last instant, for its drawn dose), the pre-plan once, the tracker's frames while it
        draws."""
        state = {"fb": 0.0, "drawn": 0.0, "pre": False, "line": [], "line_t": [], "line_arc": [], "t0": 0.0,
                 "ended": False, "moved": -np.inf, "rise": -np.inf, "marks_at": self._unseen_since()}
        if self.tracker is not None and hasattr(self.tracker, "start_stroke"):
            self.tracker.start_stroke(op["id"])
        self.drawn.setdefault(op["id"], []).append(state["line"])
        self.drawn_t.setdefault(op["id"], []).append(state["line_t"])
        self.drawn_arc.setdefault(op["id"], []).append(state["line_arc"])
        inv_page = np.linalg.inv(self.used())
        drawing = np.flatnonzero(np.asarray(traj.phase) == P.PHASE_DRAW)
        last_draw = int(drawing[-1]) if len(drawing) else -1
        slide = self._approach_slide(op)
        ends = traj.info.get("ends", {})
        flight = _FlyingStroke(self, op) if "fly" in (ends.get("start"), ends.get("end")) else None

        sample = (functools.partial(self._stopping_sample, traj, state, last_draw, inv_page) if flight is None
                  else self._flying_samples(traj, state, last_draw, flight))

        def tick(i: int) -> None:
            now = self.clock.now()
            if np.isfinite(traj.arc_m[i]):
                self._arc_now = max(self._arc_now, float(traj.arc_m[i]))
            if not state["pre"]:
                state["pre"] = True
                self.preplan(program, index, np.asarray(traj.q[-1]), ledger.rows())
            if now - state["fb"] >= 0.1:
                state["fb"] = now
                arc = float(traj.arc_m[i]) if np.isfinite(traj.arc_m[i]) else 0.0
                self.feedback(phase=int(traj.phase[i]), op_id=op["id"], index=index, arc_m=arc)
            sample(i, now)
            if self._planned_on and i <= last_draw and traj.t[i] - state["rise"] >= self.FOLLOW_EVERY_S:
                state["rise"] = float(traj.t[i])
                self._follow_surface(op, self._arc_now)   # over its start through the approach, then under the pen
            if (self._stop_why is None and traj.phase[i] in (P.PHASE_TRAVEL, P.PHASE_DESCEND)
                    and (why := slide())):
                self._stop_why = why
                self.machine_off()
                self.event(Event.KIND_PAGE, f"track: {why}: stopping the approach", op["id"])
            if traj.phase[i] in self.READ_PHASES and self.tracker is not None:
                read = self.tracker.while_drawing
                if flight is not None:
                    plan_at = functools.partial(flight.frame_at, self.io.active, self.io.active_start_s)
                    read = functools.partial(read, plan_at=plan_at)
                self._read_under(op, traj, i, state, read=read)

        return tick

    @staticmethod
    def _append_drawn(traj, state, stamp, xy, arc):
        if not state["line"]:
            state["t0"] = traj.info["line_start_s"] = stamp
        state["drawn"] = stamp
        state["line"].append(xy.tolist())
        state["line_t"].append(round(stamp - state["t0"], 3))
        state["line_arc"].append(round(float(arc), 7))

    def _stopping_sample(self, traj, state, last_draw, inv_page, i, now):
        due = traj.phase[i] == P.PHASE_DRAW and now - state["drawn"] >= 0.05
        ending = 0 <= last_draw <= i and not state["ended"]   # a poll may pass the last knot
        if (due or ending) and self.io.q is not None:
            state["ended"] = state["ended"] or ending
            tip = self.kin.fk(self.io.q)[:3, 3]
            self._append_drawn(traj, state, now, (inv_page @ np.append(tip, 1.0))[:2], self._arc_now)

    def _flying_samples(self, traj, state, last_draw, flight):
        """Log measured draw-phase reports at 20 Hz and the last one seen before the glide.
        Pair the report with the command it answers, on the same time base as the arm's delay."""
        state["drawn"] = -np.inf
        pending = None

        def sample(i, now):
            nonlocal pending
            q = self.io.q
            stamp = getattr(self.io, "q_time", now)
            elapsed = stamp - self.io.active_start_s - flight.delay
            answered = int(np.searchsorted(traj.t, elapsed, side="right")) - 1
            if (0 <= answered <= last_draw and traj.phase[answered] == P.PHASE_DRAW
                    and q is not None and stamp > state["drawn"]):
                pending = (stamp, q.copy(), traj.arc_m[answered])
                if state["line"] and stamp - state["drawn"] < 0.05 and answered < last_draw:
                    return
            elif answered <= last_draw:
                return
            if pending is not None:
                at, joints, arc = pending
                self._append_drawn(traj, state, at, flight.drawn_xy(joints), arc)
                pending = None
        return sample

    def _new_marks(self, state: dict) -> bool:
        """True when a new overhead marker exposure has arrived since the last check in this stroke."""
        if self._is_constellation_active():
            fresh = self._constellation_overhead_poses(state.get("marks_at", self._unseen_since()))
            if not fresh:
                return False
            state["marks_at"] = max(t for t, _ in fresh)
            return True
        if not self.marks:
            return False
        fresh = getattr(self.node, "measured_marks", lambda *a: [])(state.get("marks_at", self._unseen_since()))
        if not fresh:
            return False
        state["marks_at"] = max(t for t, _ in fresh)
        return True

    def _seen_off_under(self, op: dict) -> str | None:
        """Evaluate overhead _seen_off immediately on a newly arrived exposure, syncing fresh wrist level first."""
        if (not self.marks and not self._is_constellation_active()) or not self._track_stop_m() or not self._reads_strokes():
            return None
        self._sync_skin_level(op["id"])
        seen = self._seen_off(np.asarray(op["points_m"], float))
        return None if seen is None else f"{seen} while {op['id']} draws"

    def _read_under(self, op: dict, traj, i: int, state: dict, *, read=None) -> None:
        """A stroke goal's tick as the pen comes down and as it draws: the wrist read (page.track.stroke_s) at the arc
        it has reached, and the sheet asked whether it moved under it: a held reading at every tick, the overhead watch
        whenever a new overhead exposure arrives, the filter's correction every MOVED_EVERY_S, and at once on a wrist
        move, skin tilt past SKIN_TILT_RAD, or single-step skin tilt jump past SKIN_TILT_STEP_RAD."""
        arc = float(traj.arc_m[i]) if np.isfinite(traj.arc_m[i]) else self._arc_now
        check_move = (read or self.tracker.while_drawing)(op, arc)
        if peel_why := self._take_peel_stop():
            self._stop_why = peel_why
            self._afresh = True
        elif why := self._take_skin_stop(op["id"]):
            self._stop_why = why
        elif self._stop_why is not None:
            return
        else:
            # A move can start after the overhead vouched for travel. Act on a conclusive wrist frame as it arrives.
            tilt = self._stroke_tilt(op["id"])
            tilt_step = self._stroke_tilt_step(op["id"])
            new_marks = self._new_marks(state)
            if (check_move or traj.t[i] - state["moved"] >= self.MOVED_EVERY_S
                    or (tilt is not None and tilt[1] > self.SKIN_TILT_RAD)
                    or tilt_step is not None):
                state["moved"] = float(traj.t[i])
                self._stop_why = self._moved_under(op, arc)
            else:
                self._stop_why = (self._seen_off_under(op) if new_marks else None) or self._jumped(op)
        if self._stop_why is not None:
            self.machine_off()
            self.event(Event.KIND_PAGE, f"track: {self._stop_why}: stopping it, lifted", op["id"])


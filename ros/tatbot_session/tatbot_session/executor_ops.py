"""Operator pen trim, ink dips/charge, depth holds, and stroke tick/read mixin for ArmExecutor."""
from __future__ import annotations

import dataclasses
import functools
import math

import numpy as np
from tatbot_contracts.ros_program import cartridge
from tatbot_description import names

from tatbot_session import (
    aim,
    charge,
    config,
    curved,
    depth_evidence,
    geometry,
    rules,
    track,
)
from tatbot_session import ledger as ledger_mod
from tatbot_session.executor_common import (
    Cancelled,
    P,
    SheetMoved,
    _FlyingStroke,
    _layer_row,
    _yaw,
)
from tatbot_session.ports import Event


def _sample_place(k: int, n: int, arc: float, xy) -> dict:
    """Where depth sample `k` of `n` stands, for its ledger rows; nothing for a hold of one."""
    return {} if n == 1 else {"sample": k, "samples": n, "along_m": round(float(arc), 6),
                              "xy_m": [round(float(v), 6) for v in xy]}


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
        trim_cfg = self.motion["pen"]["trim"]
        limit = float(trim_cfg["limit_m"])
        hold_up = float((trim_cfg.get("hold") or {}).get("up_limit_m") or 0.0)
        hi_limit = max(limit, hold_up) if program.get("depth_hold") else limit
        if start < -limit - 1e-9 or start > hi_limit + 1e-9:
            bounds = f"±{limit * 1e3:.1f}" if abs(hi_limit - limit) < 1e-9 else f"-{limit * 1e3:.1f}/+{hi_limit * 1e3:.1f}"
            raise RuntimeError(f"--trim-mm {start * 1e3:+.2f} is past the trim's limit of {bounds} mm")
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

    def _plan_trim(self, plan) -> float:
        target = self.trim_in_use() + self._fold + self._rise + self._gap_lift
        if plan.info.get("probe_fan"):   # planned pressed in: no trim takes it past the depth bound it was checked at
            target = max(target, -self._probe_room_m(plan))
        if "preview_base_trim_m" in plan.info:
            # The IK plan includes the initial clipped trim. Ease only the change from
            # that height, including on replacement and subsequent dwell windows.
            floor = plan.info.get("preview_floor_trim_m", target)
            return max(floor, target) - plan.info["preview_base_trim_m"]
        return target

    def trimmed(self, traj, start_m: float):
        """traj with the pen trim (and its pre-plan's ride fold: _ride_fold), easing from start_m (where the arm is) to
        the cartridge's, and there before a descent enters its slow stretch (tatbot_motion.slow_from_s)."""
        from tatbot_motion import Trim, compose, slow_from_s

        trim, target = Trim(start_m), self._plan_trim(traj)
        if abs(target - start_m) < 1e-9:
            return compose(traj, trim)
        by = slow_from_s(traj, self.motion["approach"]["final_m"])
        return compose(traj, trim.to(0.0, target, self.motion["pen"]["trim"], by))

    def _retarget(self, plan, stop=None):
        """ArmIO.execute's retarget: the goal again, easing to a changed trim from pen.trim.lead_s ahead; None while
        a change still eases in, when it would not settle before the goal ends (the next goal starts at it), or once
        the goal's own `stop` (its should_stop) holds: ArmIO offers the replacement after the tick's watch and before
        it reads the stop, and a goal stopping for a moved sheet must not first be sent again with a new trim."""
        from tatbot_motion import compose

        cfg = self.motion["pen"]["trim"]

        def retarget(elapsed: float, active):
            if stop is not None and stop():
                return None
            trim, target = active.info["trim"], self._plan_trim(plan)
            if abs(trim.end_m - target) < 1e-9 or elapsed < trim.settled_s():
                return None
            new = trim.to(elapsed + float(cfg["lead_s"]), target, cfg)
            return compose(plan, new) if new.settled_s() < plan.t[-1] else None

        return retarget

    def _trim_up_limit(self) -> float:
        trim_cfg = self.motion["pen"]["trim"]
        limit = float(trim_cfg["limit_m"])
        hold_up = float((trim_cfg.get("hold") or {}).get("up_limit_m") or 0.0)
        if hold_up > limit and (self.depth_holding or self.trim_target() > limit + 1e-9):
            return hold_up
        return limit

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
        hi_limit = self._trim_up_limit()
        res, cart = self.resource["id"], cartridge(self.resource)
        old, lo_most, hi_most = self.trim_target(), int(limit / step + 1e-6), int(hi_limit / step + 1e-6)
        of = (f" of ±{limit * 1e3:.1f}" if abs(hi_limit - limit) < 1e-9
              else f" of -{limit * 1e3:.1f}/+{hi_limit * 1e3:.1f}")
        # Fn+X resets the requested trim to zero, or to the nearest key step to the starting trim in a depth hold.
        # _cap_for separately limits the trim applied to a needle stroke using the skin readings along its path.
        back = key == "reset" and self.depth_holding
        steps = (round(self._hold_from / step) if back else 0) if key == "reset" else round(old / step) + (1 if key == "up" else -1)
        new = max(-lo_most, min(hi_most, steps)) * step
        if abs(new - old) < 1e-12:
            return self.event(Event.KIND_PEN_TRIM, f"{cart} stays {new * 1e3:+.2f} mm" + (f": its limit{of}" if steps else ""))
        self.trims[cart] = new
        self.ledger.append("pen_trim", self.arm, resource=res, cartridge=cart, trim_m=round(new, 7))
        used = self.trim_in_use()
        held = f", held at {used * 1e3:+.2f} mm by the skin read along the stroke" if used > new + 1e-9 else ""
        path = "wet path" if self.depth_holding and self._hold_mode() == "preview" else "path"
        over = f": the {path} {(self.pen.height_m + used) * 1e3:.2f} mm over the page" if self.pen else ""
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
            if self._depth_keyed_m is None:
                self._depth_keyed_m = self.trim_target()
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

    def _take_pending_gap_rise(self, why: str | None) -> float | None:
        pending, self._pending_gap_rise = self._pending_gap_rise, None
        return pending[1] if why and pending is not None and pending[0] == why else None

    def _accept_stop(self, why: str | None) -> None:
        """Accept `why` as this attempt's winning stop decision, binding wrist-rise credit only to it."""
        rise = self._take_pending_gap_rise(why)
        if why and self._stop_why is None:
            self._stop_why = why
            self._stop_skin_rise_m = rise

    def _owns_gap_rise(self, op_id: str, active: str | None, gap_attempt: int | None) -> bool:
        if not active or op_id != active:
            return False
        cur = getattr(self.tracker, "_attempt", None)
        return True if cur is None else gap_attempt == cur

    def _stopped(self, status: str, text: str, depth_stop: str | None = None) -> tuple[str, bool]:
        """Why a stroke goal ended short, and whether it stopped for a dip (_stroke_stop), the machine then off at once."""
        if status == "cancelled" and not self.stopping():
            self._accept_stop(depth_stop)
        else:
            self._stop_skin_rise_m = self._pending_gap_rise = None
        if status == "cancelled" and self._stop_why is not None:
            self.machine_off()
            return f"the sheet moved: {self._stop_why}", False
        if status == "cancelled" and not self.stopping():
            self.machine_off()
            if self._blind_why:
                return self._blind_why, False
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
        return (self._take_gap_stop(active=active) or self._finished_tilt_stop(active, ahead)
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

    def _finish_depth_stop(self, *, lifting=False, active: str | None = None) -> str | None:
        """Judge a ready supplemental fit on the outgoing ride, before a lift, join or interruption."""
        finish = getattr(self.tracker, "finish_depth", None)
        if finish is None:
            return None
        finish(lifting=lifting)
        why = self._take_gap_stop(active=active)
        if why:
            self.machine_off()
        return why

    @property
    def hold_tip_clearance_m(self) -> float | None:
        """Baseline wrist gauge tip clearance (m) recorded at depth-hold take for the current cartridge, or None."""
        if self.resource is None:
            return None
        return self.depth_clearances.get(cartridge(self.resource))

    def _take_hold_tip_clearance(
        self, trim_m: float | None, *, cartridge_id: str | None, attempt: int | None,
    ) -> float | None:
        take = getattr(self.tracker, "take_hold_clearance", None)
        if take is None:
            return None
        return take(trim_m, cartridge_id=cartridge_id, attempt=attempt)

    def _rows_hold_clearance(self, rows: list) -> float | None:
        vals = [float(r["hold_tip_clearance_m"]) for r in rows
                if r.get("hold_tip_clearance_m") is not None and np.isfinite(float(r["hold_tip_clearance_m"]))]
        return float(np.median(vals)) if vals else None

    def _draw_only_gaps(self, gaps) -> list:
        tracker = self.tracker
        has_attempt = hasattr(tracker, "_attempt")
        cur_attempt = getattr(tracker, "_attempt", None)
        out = []
        for g in gaps:
            if isinstance(g, track.GapSample):
                if g.phase == P.PHASE_DRAW and (not has_attempt or g.attempt == cur_attempt):
                    out.append(float(g))
            elif not has_attempt:
                out.append(float(g))
        return out

    def _take_gap_stop(self, *, active: str | None = None) -> str | None:
        """Consume moving wrist gaps, including late frames from the previous stroke in a chain."""
        self._pending_gap_rise = None
        pending = getattr(self.tracker, "drawing_gap", None)
        take_depth = getattr(self.tracker, "take_depth_gaps", None)
        depth_attempt = getattr(self.tracker, "_depth_attempt", None) if take_depth else None
        depth = take_depth() if take_depth else None
        if not (depth or pending):
            return None
        cfg = curved.config(self.stack)["rigid"]
        if depth and (why := self._judge_gap_batch(cfg, *depth, active=active, attempts=depth_attempt)):
            return why
        gap_attempts = getattr(self.tracker, "_gap_attempts", None)
        while pending:
            key, gaps = pending.popitem()
            attempts = gap_attempts.pop(key, None) if gap_attempts is not None else None
            if why := self._judge_gap_batch(cfg, key[0], gaps, key[1], active=active, attempts=attempts):
                return why
        return None

    def _judge_gap_batch(self, cfg, op_id, gaps, lift, *, active: str | None = None,
                         attempts=None) -> str | None:
        hit = self._gap_stop_hit(cfg, op_id, gaps, lift, attempts=attempts)
        if hit is None:
            if op_id == active and (draw_gaps := self._draw_only_gaps(gaps)):
                self._keep_gap_reads(draw_gaps, lift)
            return None
        why, gap, hit_attempt = hit
        if self._owns_gap_rise(op_id, active, hit_attempt) and (rise := self._finite_rise(gap)) is not None:
            self._pending_gap_rise = (why, rise)
        return why

    def _gap_reason(self, cfg, op_id, gaps, lift):
        hit = self._gap_stop_hit(cfg, op_id, gaps, lift)
        return None if hit is None else hit[0]

    @staticmethod
    def _gap_stop_breach(cfg, gap: float, lift: float) -> tuple[str, float, float, float] | None:
        """Check `gap` (and any qualified `supported_gap` on the same exposure) against signed limits,
        returning the worst breach `(cfg_key, hit_gap, excess, stop)` or None."""
        sup = getattr(gap, "supported_gap", None)
        best = None
        for val in ((float(gap),) if sup is None else (float(gap), float(sup))):
            excess = max(0.0, val - lift) if val > 0 else -val
            key = "skin_stop_m" if val > 0 else "skin_stop_under_m"
            stop = float(cfg[key])
            if excess > stop and (best is None or (excess - stop) > (best[2] - best[3])):
                best = (key, val, excess, stop)
        return best

    def _gap_stop_hit(self, cfg, op_id, gaps, lift, *, attempts=None):
        min_hits = max(1, int(cfg.get("skin_stop_frames", 1)))
        state = self._gap_stop_streak
        streak_op, streak = state[0], state[1]
        last_gap = state[2] if len(state) > 2 else None
        if streak_op != op_id:
            streak, last_gap = 0, None
        per_gap = attempts if isinstance(attempts, list) and len(attempts) == len(gaps) else None
        fixed_attempt = None if isinstance(attempts, list) else attempts
        for idx, gap in enumerate(gaps):
            if gap is None:
                continue
            breach = self._gap_stop_breach(cfg, gap, lift)
            if breach is not None:
                key, hit_gap, excess, stop = breach
                # Supplemental and full depth readers can report the same exposure to the micron (_keep_gap_reads).
                if min_hits > 1 and last_gap is not None and abs(hit_gap - last_gap) < 2e-6:
                    continue
                streak += 1
                last_gap = hit_gap
                if streak >= min_hits:
                    self._gap_stop_streak = (None, 0, None)
                    # Aligned stickers cannot vouch for skin that moved locally beneath the pen.
                    self._afresh = True
                    depth_evidence.trigger(self, op_id, key, gap_m=hit_gap, limit_m=stop, lift_m=lift)
                    note = (f" ({excess * 1e3:+.1f} mm net of +{lift * 1e3:.1f} mm ride)"
                            if lift > 0 and hit_gap > 0 else "")
                    why = (f"the skin under {op_id} reads {abs(hit_gap) * 1e3:.1f} mm "
                           f"{'over' if hit_gap > 0 else 'under'} the field{note} (past page.surface.rigid.{key} "
                           f"{stop * 1e3:.1f} mm)")
                    sample_attempt = getattr(gap, "attempt", None)
                    hit_attempt = (sample_attempt if sample_attempt is not None
                                   else (per_gap[idx] if per_gap is not None else fixed_attempt))
                    return why, float(hit_gap), hit_attempt
            else:
                streak, last_gap = 0, None
        self._gap_stop_streak = (op_id, streak, last_gap)
        return None

    # A pen's plan lies on the fitted field, and a person's skin does not stay on it: the first felt-marker layer on a
    # forearm (2026-12-13) read the skin a median 0.7 mm and up to 4.7 mm over the field while the pen was down, five
    # strokes in a row at 3.6 to 4.4 mm, and the owner called the lines "too deep, strokes just pushed skin around".
    # The readings that judge a stop (_gap_stop_hit) said so all along, and nothing between "fine" and "stop" used them.
    # Silicone forearm runs read 0.4 to 0.5 mm over, a silicone scalp within -0.4 to +0.5 mm (p10, p90).
    GAP_READS = 3            # the moving readings whose median is the skin's level under the pen
    GAP_SEEN = 8             # the readings a new one is held against as another reader's copy of an exposure
    GAP_LIFT_NEAR_M = 0.020  # a stroke starting this near where the lift was last read starts with it,
    GAP_LIFT_KEEP_S = 10.0   # when that reading is this young; any other starts on its plan

    def _keep_gap_reads(self, gaps, ride: float) -> None:
        """The running stroke's moving readings for _follow_gap, one an exposure. The supplemental depth read and the
        full read can take the same exposure and both report its gap, the same to the micron: of 913 supplemental
        readings over a scalp 474 were a full read's own, and one frame's +2.7 mm, told twice, lifted a hovering pen
        1.7 mm for a second (2026-12-13). A value already among the last GAP_SEEN is the other reader's copy."""
        now = self.clock.now()
        for gap in gaps:
            if gap is None or any(abs(gap - seen) < 2e-6 for seen in self._gap_seen):
                continue
            self._gap_seen = (self._gap_seen + [gap])[-self.GAP_SEEN:]
            self._gap_reads = (self._gap_reads + [(now, gap - ride)])[-self.GAP_READS:]

    def _follow_gap(self, op: dict) -> None:
        """page.surface.rigid.skin_follow_m: the pen lifted, through the trim's retarget, by what the wrist reads the
        skin under the running stroke over the field past that band. Never under its plan: skin that reads sunk is
        the depth layers' and the ride's to follow. The level is the median of the last GAP_READS exposures' readings
        (the lower of two, _keep_gap_reads), net of the ride's lift as the stop judges them, so one frame's glare lifts
        nothing."""
        band = float(curved.config(self.stack)["rigid"]["skin_follow_m"])
        reads = self._gap_reads
        if band <= 0.0 or len(reads) < 2 or (self._gap_lift_at is not None and reads[-1][0] <= self._gap_lift_at[0]):
            return
        level = float(np.median([gap for _, gap in reads])) if len(reads) > 2 else min(gap for _, gap in reads)
        cfg = self.motion["pen"]["trim"]
        room = float(cfg["limit_m"]) - (self.trim_in_use() + self._fold + self._rise)
        lift = float(np.clip(level - band, 0.0, max(0.0, room)))
        self._gap_lift_at = (reads[-1][0], track.point_at(op, self._arc_now))
        if abs(lift - self._gap_lift) < float(cfg["step_m"]) and (lift > 0.0 or not self._gap_lift):
            return
        self.event(Event.KIND_PAGE, f"track: the skin reads {level * 1e3:+.1f} mm over the field: its pen "
                   f"{lift * 1e3:+.2f} mm over its plan (was {self._gap_lift * 1e3:+.2f}; "
                   f"page.surface.rigid.skin_follow_m {band * 1e3:.1f} mm)", op["id"])
        self._gap_lift = lift

    def _carry_gap_lift(self, op: dict, from_arc: float) -> None:
        """What _follow_gap's lift a stroke starts with: the last one read when the stroke starts within
        GAP_LIFT_NEAR_M of where and GAP_LIFT_KEEP_S of when; else none, and its own readings as it comes down lift it."""
        at = self._gap_lift_at
        if at is not None and (self.clock.now() - at[0] > self.GAP_LIFT_KEEP_S
                               or np.linalg.norm(track.point_at(op, from_arc) - at[1]) > self.GAP_LIFT_NEAR_M):
            self._gap_lift, self._gap_reads, self._gap_seen, self._gap_lift_at = 0.0, [], [], None

    def _finished_tilt_stop(self, active: str | None, ahead: str | None = None) -> str | None:
        tilts = getattr(self.tracker, "drawing_tilt", None)
        steps = getattr(self.tracker, "drawing_tilt_step", None)
        if not tilts and not steps:
            return None
        watching = (self.tracker.correcting
                    and float((self.stack["page"].get("track") or {}).get("stop_m", 0.)))
        for op_id in tuple(tilts or ()):
            hard = watching and self._tilt_confirmed(op_id, tilts[op_id])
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

    def _tilt_confirmed(self, op_id: str, reading) -> bool:
        """Require `page.surface.rigid.skin_stop_frames` distinct over-threshold timestamps before aborting on
        moving skin tilt (default 1 for needle/strict; 2 for non-needle balanced/fast)."""
        if reading is None or reading[1] <= self.SKIN_TILT_RAD:
            if self._tilt_stop_seen[0] == op_id:
                self._tilt_stop_seen = (None, None, 0)
            return False
        cfg = curved.config(self.stack)["rigid"] if getattr(self, "stack", None) else {}
        min_hits = max(1, int(cfg.get("skin_stop_frames", 1)))
        if min_hits <= 1:
            return True
        prev_op, prev_t, hits = self._tilt_stop_seen
        if prev_op != op_id:
            prev_t, hits = None, 0
        if reading[0] != prev_t:
            hits += 1
            self._tilt_stop_seen = (op_id, reading[0], hits)
        if hits >= min_hits:
            self._tilt_stop_seen = (None, None, 0)
            return True
        return False

    def _moved_turn(self, snap, op_id: str) -> str | None:
        """Whether the filter's sheet turned past MOVED_RAD or moving frames read a skin tilt past SKIN_TILT_RAD
        or a single-step tilt jump past SKIN_TILT_STEP_RAD."""
        if hasattr(snap, "sheet") and hasattr(self._chain_snap, "sheet"):
            chain_yaw = _yaw(self._chain_snap.sheet())
            turn = abs(float(np.angle(np.exp(1j * (_yaw(snap.sheet()) - chain_yaw)))))
            # a turn a fast DESCEND/SETTLE reading saw, watched and not fused (PageFilter.watch): judged once
            field = getattr(self.tracker, "field", None)
            if (seen := getattr(field, "loose_turn", None)) is not None:
                field.loose_turn = None
                turn = max(turn, abs(float(np.angle(np.exp(1j * (seen[1] - chain_yaw))))))
            if turn > self.MOVED_RAD:
                return (f"the print turned {np.degrees(turn):.1f} deg from where {op_id} draws "
                        f"(past {np.degrees(self.MOVED_RAD):.0f} deg)")
        reading = self._sync_skin_level(op_id)
        if self._tilt_confirmed(op_id, reading):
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
        unread = self._unread_frames(op)
        if self.UNREAD_STOP and len(unread) >= self.UNREAD_STOP:
            first_op, first_at = unread[-self.UNREAD_STOP]
            if self._unread_in_place(op, first_at):
                return self._jumped(op)
            if self._is_constellation_active():
                self._afresh = True
            drawn = f"{op['id']} draws" if first_op == op["id"] else f"{first_op} to {op['id']} draw"
            return (f"the last {self.UNREAD_STOP} readings while {drawn} read no print under the pen: the "
                    "sheet may have left it")
        return self._jumped(op)

    # The unread frames are counted in a row across strokes. Counted within one stroke alone they never reached
    # UNREAD_STOP under short strokes: a forearm taken out from under the pen (ros-draw run 1c92, 2026-12-13, a hover
    # at the balanced pace, UNREAD_STOP 8) left ten strokes of 2 to 6 frames each, every one reading no print and no
    # skin, and the arm traced on for 46 s until a stroke long enough for eight frames of its own. A stroke's frames
    # carry to the next only while none of the next one's has read the print, and only this close to its first.
    UNREAD_CARRY_S = 10.0

    def _unread_frames(self, op: dict) -> list[tuple[str, float]]:
        """The frames in a row up to now that read no print under the pen (_print_under), each (its stroke's id,
        when it was taken): this stroke's since its last frame that read it, and, while none of this stroke's has,
        the ones the strokes before it ended on within UNREAD_CARRY_S. A fresh set-up starts the count again
        (state.FRESH)."""
        reads = (getattr(self.tracker, "drawing", None) or {}).get(op["id"], [])
        own: list[tuple[str, float]] = []
        for read in reversed(reads):
            if self._print_under(op, read):
                break
            own.append((op["id"], float(read.captured_at)))
        own.reverse()
        before = [] if len(own) < len(reads) else [frame for frame in self._unread_run if frame[0] != op["id"]]
        if before and (own[0][1] if own else self.clock.now()) - before[-1][1] > self.UNREAD_CARRY_S:
            before = []
        self._unread_run = (before + own)[-2 * max(int(self.UNREAD_STOP), 1):]
        return self._unread_run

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
        if it placed the tip within page.track.stop_m of the stroke's XY polyline, if a gauge-less frame's
        depth-lifted print read still puts the print within page.track.stop_m of the goal's gauge holds, or
        on a constellation page where the wrist gauge still reads skin within WATCH_RISE_M of the fitted field."""
        if read.accepted:
            return True
        line = geometry.stroke_points(op)
        if read.found and track.off_line(line, np.asarray(read.tip_xy, float)) <= self._stop_m():
            return True
        moved = getattr(read, "print_moved_m", None)
        if moved is not None and moved <= self._stop_m():
            return True
        if self._is_constellation_active():
            # bare skin vouches only when every qualified estimate of it lies near the field: the full ring's and
            # the in-extent median the surface was measured over (a ring reaching past it cannot clear the latter)
            gaps = [getattr(read, "skin_gap_m", None), getattr(read, "skin_gap_supported_m", None)]
            if gaps[0] is not None and all(abs(float(g)) <= self.WATCH_RISE_M for g in gaps if g is not None):
                return True
        return False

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
        self._hover_op = ""   # a hover from an earlier pass (a pause, a dip, a depth hold, a retry) speaks for no approach
        self._stop_skin_rise_m = self._pending_gap_rise = None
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
        watched, page = self._probe_watched(op, from_arc), self.page_record
        lately = not watched and self._measured_lately(program, op, index, from_arc)
        if not lately:
            self._look_over(program, op, from_arc, ledger)
        placed = watched and bool(page.get("touches"))   # its touch waits for the hover (_probe_retouch)
        if placed and not self._probe_in_reach(program, op, ledger, self._probe_warp(self._hover_at), travels=True):
            return False
        if self._probe_lost_stickers(op, from_arc):   # no camera will say whether the skin moved: every part touches it
            if not self._probe_in_reach(program, op, ledger, self._probe_warp(-math.inf), travels=True):
                return False
            self._ask_probe_touch(op, ledger, "no camera reads the stickers")
        if not placed:
            self._stroke_hold(program, op, from_arc, ledger)
        began = self.clock.now()
        if not self._hover_clears(program, op, index, from_arc, ledger, lately):
            return False
        if watched and not self._probe_retouch(program, op, index, from_arc, ledger, placed and self.page_record is page):
            return False
        return not (judge and self._moved_meanwhile(program, began, op["id"]))

    def _hover_clears(self, program: dict, op: dict, index: int, from_arc: float, ledger, lately: bool = False) -> bool:
        """The hover over op's start (none when read `lately`), and whether no stop it found set the page up again."""
        self._probe_hovering = self._probe_watched(op, from_arc)
        try:
            if not lately:
                self._hover_stop(program, op, from_arc, ledger, index)
        finally:
            self._probe_hovering = False
        if peel_why := self._take_peel_stop():
            self._afresh = True
            self._reacquire_move(program, ledger, peel_why, op["id"])
            return False
        if why := self._take_skin_stop(ahead=op["id"]):   # the hover also drains outstanding moving frames
            self._reacquire(program, ledger, why, op["id"])
            return False
        return True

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
    LOOK_CONFIRM_S = 0.2   # pause before a fresh look when the first is unreadable or in the warning band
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

    def _look_no_skin(self, program: dict, op: dict, look: float, cfg: dict, ledger, seen: dict | None) -> None:
        """Use agreeing markers within the stop bounds when the gauge ring reads no skin, or reacquire."""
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
        # Two unreadable looks leave the skin's height unknown.
        self._reacquire(program, ledger, f"{op['id']}'s look, {look * 1e3:.0f} mm over its hover, reads no skin "
                        "where the page has it: the sheet may have left", op["id"])

    def _look_over(self, program: dict, op: dict, from_arc: float, ledger) -> None:
        """Before a curved page's stroke: the look over its start (up to look_m over the standoff, capped so total tip
        height above skin stays within LOOK_MAX_HEIGHT_M when hover is lower) and the skin read there against the field;
        Reacquire on evidence of motion or when two looks cannot locate the skin. An unreadable look gets a fresh
        capture at the same height with the machine off.
        Nothing without look_m, a field, or the tracker's camera, nor for a stroke that joins its chain pen-down."""
        look = self._look_m()
        cam = getattr(self.tracker, "cam", None)
        if (look is None or not self._curved() or self.surface() is None or cam is None
                or self._joins(op, from_arc) or self._ungaugeable()):
            return
        snap = self.tracker.snapshot() if self.tracker.correcting else None
        began = self.clock.now()
        slide = self._approach_slide(op, from_hover=False)   # the look goes before this pass's hover
        self.move(lambda: self.plan_hover(op, self.io.seed(), snap, from_arc, look), P.PHASE_TRAVEL,
                  f"{op['id']} look", ledger)
        self.trim_end = 0.0   # a travel carries no pen trim
        cfg = curved.config(self.stack)["rigid"]
        for attempt in range(2):
            # Keep the dispatch cursor for the post-wrist check, including earlier readings now in view.
            if overhead_move := self._overhead_moved(since=began) or slide(advance=False):
                self._reacquire_move(program, ledger, overhead_move, op["id"])
                return
            gap, why = self._look_skin(cfg)
            if overhead_move := self._overhead_moved(since=began) or slide():
                self._reacquire_move(program, ledger, overhead_move, op["id"])
                return
            if gap is not None:
                break
            marks = getattr(self.tracker, "constellation_here", None)
            seen = marks(self.surface()) if marks is not None else None
            if seen is not None or attempt:
                self._look_no_skin(program, op, look, cfg, ledger, seen)
                return
            self.require_off("unread high look")
            self.event(Event.KIND_PAGE, f"track: {op['id']}'s look reads no skin or markers; retrying at the same height",
                       op["id"])
            self.clock.sleep(self.LOOK_CONFIRM_S)
        if why:
            self._reacquire(program, ledger, f"{op['id']}'s look, {look * 1e3:.0f} mm over its hover: {why}", op["id"])
            return
        stop = float(cfg[key := "skin_stop_m" if gap > 0 else "skin_stop_under_m"])
        text = (f"track: the skin at {op['id']}'s look, {look * 1e3:.0f} mm over its hover, reads {abs(gap) * 1e3:.2f} "
                f"mm {'over' if gap > 0 else 'under'} the field")
        if abs(gap) <= stop:
            self.event(Event.KIND_PAGE, text, op["id"])
            return
        self._afresh = True
        self._reacquire(program, ledger, f"{text}, past page.surface.rigid.{key} {stop * 1e3:.1f}: the skin rose or "
                        "sank since it was measured", op["id"])

    # --- the depth hold (ros/README.md 4.4) -------------------------------------------------------------
    # A felt marker's stored tip is one marker's, and each nib stands out of the holder by its own length: on
    # 2026-12-13 a brush nib 2.25 mm longer than the stored tip drew its first two spirals as blobs at the planned
    # 0.5 mm press, and a clean thin line once the keys had lifted it. A pen with no machine has nothing to run or
    # preview: it holds at its own stroke height (`touch`) and the keys bring its tip to the skin.
    def _hold_mode(self) -> str:
        if self.pen is not None and not self.pen.machine:
            return "touch"
        return self.motion["pen"]["trim"]["hold"].get("mode", "preview")

    def _holds(self, program: dict, cfg: dict) -> bool:
        """Whether the cartridge on the arm holds for its depth before it draws: any pen that meets the skin when the
        run asks (the program's depth_hold, `tatbot ros draw --depth-hold`), else a needle cartridge on the substrates
        pen.trim.hold names. A pen held over the page (a rehearsal) has no depth to take."""
        from tatbot_motion import HOVER

        if self.pen is None or self.pen.mode == HOVER or self._ultrasound(self.resource):   # a probe inks nothing
            return False
        if program.get("depth_hold"):
            return True
        return program.get("substrate") in cfg["substrates"] and self._cap_for([]) is not None

    def _depth_due(self, program: dict, index: int, ledger) -> bool:
        ops, cfg = program["ops"], self.motion["pen"]["trim"].get("hold")
        if not cfg or index >= len(ops) or not self._holds(program, cfg):
            return False
        op, res = ops[index], self.resource
        return (op["op"] == "stroke" and op["resource_id"] == res["id"] and not op.get("continues")
                and cartridge(res) not in self.depth_held
                and ledger_mod.resume_arc(ledger.rows(), self.arm, op["id"]) <= 0)

    def _depth_first(self, program: dict, index: int, ledger) -> None:
        """The depth hold at the stroke at `index`, until its depth is taken, when one is due there. The station is
        read first, as the dip after the hold will read it (cap.station_seen): unread, the run ends with no needle on
        the skin. A pen that takes no dips reads none."""
        if not self._depth_due(program, index, ledger):
            return
        from tatbot_session import cap

        try:
            if self._hold_mode() != "touch" or self.resource.get("dip") is not None:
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
            self._stop_skin_rise_m = self._pending_gap_rise = None
            self.land()
        if self.cancelled():
            self._stop_skin_rise_m = self._pending_gap_rise = None
            raise Cancelled()

    def _depth_places(self, program: dict, index: int) -> list:
        """The depth hold's samples for the stroke at `index`'s cartridge, [(op index, arc, print xy)]: that stroke's
        start alone with hold.samples 1 and for a pen's touch, else curved.depth_points (that start when they find
        none)."""
        op = program["ops"][index]
        count = 1 if self._hold_mode() == "touch" else int(self.motion["pen"]["trim"]["hold"].get("samples", 1))
        first = [(index, 0.0, np.asarray(op["points_m"], float).reshape(-1, 2)[0])]
        return first if count <= 1 else curved.depth_points(program, op["resource_id"], count) or first

    def depth_hold(self, program: dict, index: int, ledger) -> int | None:
        """Take the remaining samples at this cartridge's stroke. Return the sample number if a move after the hover
        or during the hold forced a fresh setup. Completion or an operator interruption ends the series of automatic
        retries."""
        cart, places = cartridge(self.resource), self._depth_places(program, index)
        self.depth_layers.pop(cart, None)   # its samples are held without the last layer
        self.depth_clearances.pop(cart, None)
        saved, restart = self._saved_samples(ledger, cart, len(places))
        if restart:
            self._restart_series(ledger)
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
            place = _sample_place(k, len(places), arc, xy)
            if not self._prepare_depth_sample(program, at, arc, place, ledger):
                return k
            row = self._depth_sample(program, at, arc, xy, (k, len(places)), ledger)
            if row is None:
                return None if self._stop_why is None else k
            taken[k] = row
        if len(places) > 1:
            self._depth_take(program["ops"][index], [taken[k] for k in range(1, len(places) + 1)], ledger)

    def _prepare_depth_sample(self, program, index, arc, place, ledger) -> bool:
        """A multi-point series owns any move detected on the way to its sample. Journal it before the retract."""
        op = program["ops"][index]
        reason = None
        self._preparing_depth_series = bool(place)
        try:
            if self._over_start(program, op, index, arc, ledger, judge=False):
                return True
        except SheetMoved as moved:
            if not place:
                raise
            reason = str(moved)
        finally:
            self._preparing_depth_series = False
        if place:
            self.machine_off()
            why = reason or f"the page was set up again at depth sample {place['sample']}'s hover"
            self._depth_left(op, place, why, ledger)
        if reason is not None:
            self._afresh = True
            self._reacquire_move(program, ledger, reason, op["id"])
        return False

    def _saved_samples(self, ledger, cart: str, n: int) -> tuple[dict, bool]:
        """The ledger's samples of `n` this cartridge holds to resume from, by (op, along_m, xy_m): those `sampled`
        since the newest row that says the sheet moved under a sample or at its hover, which stood on the old setup.
        And whether the series starts again from hold.start_m: a series' `moved` row that no restart's pen_trim row
        has answered yet (_restart_series), whether a stop, a cancel or a crash came between."""
        saved, restart = {}, False
        for row in ledger.rows():
            if row.get("arm") != self.arm or row.get("cartridge") != cart:
                continue
            if row.get("event") == "pen_trim":
                restart = restart and not row.get("moved")
            elif row.get("event") != "depth_hold":
                continue
            elif row.get("moved"):
                saved, restart = {}, row.get("samples") == n
            elif row.get("mode", "tactile") != self._hold_mode():
                saved.clear()  # a partial series may not label a preview as a tactile sample on resume
            elif row.get("state") == "sampled" and row.get("samples") == n:
                saved[(row["op"], row["along_m"], tuple(row["xy_m"]))] = row
        return saved, restart

    def _restart_series(self, ledger) -> None:
        """A series of several samples the sheet moved under starts again as a new one, from hold.start_m, not from a
        lead over depths held on the old setup. The row says so, and answers the move's (_saved_samples). A single
        sample keeps its keyed trim: it mixes no setups."""
        res, start = self.resource, float(self.motion["pen"]["trim"]["hold"]["start_m"])
        cart = cartridge(res)
        self.trims[cart] = start
        ledger.append("pen_trim", self.arm, resource=res["id"], cartridge=cart, trim_m=round(start, 7), start=True,
                      moved=True)
        self.event(Event.KIND_PEN_TRIM, f"{cart} starts its depth samples again at {start * 1e3:+.2f} mm: the sheet "
                   "moved under the series, so none held before counts")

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
                   f"the median wet trim of the {len(taken)} accepted samples ({held * 1e3:+.2f} mm)")

    def _depth_plan(self, program, op, arc, snap):
        pen = self._ride_pen()
        preview = {}
        if self._hold_mode() == "preview":
            cfg = self.motion["pen"]["trim"]["hold"]
            height = pen.height_m + cfg["preview_lift_m"]
            trim = self.trim_in_use()
            if pen.reach_m is not None:
                floor = pen.reach_m + cfg["preview_clearance_m"] - height
                preview["preview_floor_trim_m"] = floor
                trim = max(trim, floor)
            preview["preview_base_trim_m"] = trim
            pen = dataclasses.replace(pen, height_m=height + trim)
        traj = self.plan({**program, "draw_ends": "stop"}, op, arc, False, self.io.seed(), snap=snap, pen=pen)
        traj.info.update(preview)
        return traj

    def _depth_prompt(self, op, cart, of, arc, xy):
        k, n = of
        where = (f"depth hold at the start of {op['id']}" if n == 1 else
                 f"depth sample {k} of {n}, {arc * 1e3:.1f} mm along {op['id']} at "
                 f"({xy[0] * 1e3:+.1f} {xy[1] * 1e3:+.1f}) mm on the print")
        if self._hold_mode() == "preview":
            how = "preview, machine stays off"
            keys = "Fn+S deepens the wet trim, Fn+W raises it, Fn+E takes the wet trim"
        elif self._hold_mode() == "touch":
            how = "touch, the pen at its stroke height"
            keys = "Fn+S lowers it until the tip touches, Fn+W lifts it, Fn+E takes the depth"
        else:
            how = "tactile, the needle runs with no ink"
            keys = "Fn+S presses it, Fn+W lifts it, Fn+E takes the depth"
        self.event(Event.KIND_PEN_TRIM, f"{where}: {how}, {cart} at {self.trim_target() * 1e3:+.2f} mm; {keys}", op["id"])

    def _depth_sample(self, program: dict, index: int, arc: float, xy, of: tuple[int, int],
                      ledger) -> dict | None:
        """One sample of the depth hold, `arc` along the stroke at `index` (of: its number and how many): the pen there
        in the configured hold mode until + takes the wet trim. Its row
        (`sampled`, or `taken` for a hold of one); None when it was left."""
        op, res, cfg, (k, n) = program["ops"][index], self.resource, self.motion["pen"]["trim"]["hold"], of
        cart = cartridge(res)
        self._stop_why = None   # this hold's own: a moved sheet stops it (_hold_ticker), and depth_hold reads it
        self._stop_skin_rise_m = self._pending_gap_rise = None
        self._ride_over(program, index, arc)
        self.snag_guard(True)
        mode = self._hold_mode()
        if mode != "tactile":
            self.require_off(f"{op['id']} dry depth {mode}")
        elif not self.machine_running(op["id"], index, ledger, again=False):
            self.lift_off(f"{op['id']} lift to measure the skin again", ledger)
            return None
        snap = self._snap(op)
        self._preplan, self._fold, self._rise = None, 0.0, 0.0
        traj = self._depth_plan(program, op, arc, snap)
        self._use_snap(op, snap)
        down = int(np.flatnonzero(np.asarray(traj.phase) == P.PHASE_DRAW)[0])
        self._depth_prompt(op, cart, of, arc, xy)
        place = _sample_place(k, n, arc, xy)
        ledger.append("depth_hold", self.arm, op=op["id"], resource=res["id"], cartridge=cart, state="holding", mode=mode, **place,
                      **({"trim_cap_m": round(self._trim_cap, 6)} if self._trim_cap is not None else {}))
        self.feedback(phase=P.PHASE_SETTLE, op_id=op["id"], index=index)
        self._depth_keyed_m, self.depth_holding = None, True
        self._hold_from, began, self._arc_now = self.trim_target(), self.clock.now(), float(arc)
        status, hold_attempt = None, None
        try:
            status, at = self._hold_windows(program, op, traj, down, float(cfg["window_s"]))
            hold_attempt = getattr(self.tracker, "_attempt", None)
        finally:
            self.depth_holding = False
            self.machine_off()
            allow_rise = status in ("ok", "cancelled") and not self.stopping()
            if not allow_rise:
                self._stop_skin_rise_m = self._pending_gap_rise = None
            self._retire_hold(op, wait=False, allow_rise=allow_rise)
        dry = round(float(self.clock.now() - began), 1)   # elapsed dry descent and dwell
        lift = f"{op['id']} lift after the depth hold" if n == 1 else f"{op['id']} lift after depth sample {k} of {n}"
        keyed = self._depth_keyed_m
        wet_trim = self.trim_target() if keyed is None else keyed
        height = {}
        accepted_trim = at
        if mode == "preview":
            at = wet_trim if self._trim_cap is None else max(wet_trim, self._trim_cap)
            accepted_trim = max(at, float(traj.info.get("preview_floor_trim_m", at)))
            lifted = self._ride_pen().height_m + cfg["preview_lift_m"]
            height["preview_target_height_m"] = round(lifted + max(at, traj.info.get("preview_floor_trim_m", at)), 7)
        record = functools.partial(
            ledger.append, "depth_hold", self.arm, op=op["id"], resource=res["id"], cartridge=cart,
            mode=mode, trim_m=round(wet_trim, 7), held_m=round(at, 7), dry_s=dry, **height, **place,
            **({"ride_m": round(self._ride[1], 6), "trim_cap_m": round(self._trim_cap, 6)}
               if n > 1 and self._trim_cap is not None else {}))
        take = keyed is not None and status in ("ok", "cancelled") and not self.stopping()
        self._finish_depth_sample(op, index, k, ledger, status, lift, take, record)
        if self._stop_why is not None:
            self._check_depth_stop()
            self._afresh = True
            self._reacquire_move(program, ledger, f"{self._stop_why} during the depth hold at {op['id']}", op["id"])
        elif take:
            hold_clr = self._take_hold_tip_clearance(accepted_trim, cartridge_id=cart, attempt=hold_attempt)
            extra = {} if hold_clr is None else {"hold_tip_clearance_m": round(hold_clr, 6)}
            row = record(state="taken" if n == 1 else "sampled", **extra)
            self._depth_kept(op, of, keyed, at, dry, hold_clearance_m=hold_clr)
            return row
        elif status == "cancelled":
            raise Cancelled()
        return None

    def _finish_depth_sample(self, op, index, k, ledger, status, lift, take, record) -> None:
        """Journal a known move before any withdrawal. Otherwise finish the outgoing fits after the lift,
        including when a latch decision or a cancellation ends the attempt."""
        moved = self._stop_why
        if moved:
            record(state="left", moved=moved)
        second_snag = False
        interrupted = status not in ("ok", "cancelled")
        try:
            if interrupted:
                self._depth_trips[k], second_snag = self._answer_latch(
                    op, index, ledger, status, self._depth_trips.get(k, 0))
            self._check_depth_stop()
            if (take or interrupted) and not (moved or second_snag):
                self.lift_off(lift, ledger)
        finally:
            if not moved:
                self._retire_hold(op, wait=True, allow_rise=False)
                if second_snag and self._stop_why is None:
                    self._stop_why = f"the snag guard tripped twice on {op['id']}"
                if self._stop_why is not None:
                    record(state="left", moved=self._stop_why)
                elif not take:
                    record(state="left")

    def _depth_left(self, op: dict, place: dict, moved: str, ledger) -> None:
        """A `left` row that says the sheet moved at a sample (`place`) with no hold of its own to say it: the samples
        held before it stood on the old setup (_saved_samples)."""
        ledger.append("depth_hold", self.arm, op=op["id"], resource=self.resource["id"], cartridge=cartridge(self.resource),
                      state="left", mode=self._hold_mode(), moved=moved, **place)

    def _depth_kept(self, op: dict, of: tuple[int, int], keyed: float, at: float, dry: float, *,
                    hold_clearance_m: float | None = None) -> None:
        """A sample + took and no late frame moved (_retire_hold): it counts, and its trip count ends."""
        (k, n), cart = of, cartridge(self.resource)
        self._depth_trips.pop(k, None)
        if n == 1:
            self.depth_held.add(cart)
            if hold_clearance_m is not None:
                self.depth_clearances[cart] = float(hold_clearance_m)
            draws = (f"draws at {at * 1e3:+.2f} mm, where its tip touched" if self._hold_mode() == "touch" else
                     f"draws at wet trim {at * 1e3:+.2f} mm; dipping")
            self.event(Event.KIND_PEN_TRIM, f"{self._hold_mode()} taken: {cart} {draws}", op["id"])
            return
        power = "stayed off" if self._hold_mode() == "preview" else "ran"
        self.event(Event.KIND_PEN_TRIM, f"{self._hold_mode()} sample {k} of {n} selected wet trim {keyed * 1e3:+.2f} mm"
                   + (f", held at {at * 1e3:+.2f} mm by the skin read along the stroke" if at > keyed + 1e-9 else "")
                   + f"; the machine {power} for {dry:.0f} s", op["id"])

    def _goal_end_s(self, start_s: float | None, sent, reached: int, *, status: str = "",
                    stopped_s: float | None = None) -> float | None:
        """Effective end timestamp (on the session clock) for a goal ended early by take, cancel, stop, or chain: a
        chain's splice knot, where its successor starts; otherwise when the stop was asked (`stopped_s`, else now),
        never past the knot reached. The drivers' `reached` is the first knot at or after the elapsed time, so the knot
        alone can lie past the take and admit a later exposure into the hold's DRAW."""
        if start_s is None:
            return None
        knot = None
        if reached > 0 and sent is not None and hasattr(sent, "t") and len(sent.t):
            knot = float(start_s) + float(sent.t[min(int(reached), len(sent.t) - 1)])
        if status == "chained" and knot is not None:
            return knot
        seen = stopped_s
        if seen is None and (clock := getattr(self, "clock", None)) is not None and hasattr(clock, "now"):
            seen = float(clock.now())
        if seen is None or not np.isfinite(seen):
            return float(start_s) if knot is None else knot
        seen = max(float(seen), float(start_s))
        return seen if knot is None else min(seen, knot)

    def _seen_stop(self, should_stop):
        """`should_stop` and a list that receives the session-clock time it first asked for the stop."""
        seen: list[float] = []

        def stop() -> bool:
            asked = bool(should_stop())
            if asked and not seen:
                seen.append(float(self.clock.now()))
            return asked

        return stop, seen

    def _record_goal_done(self, sent, reached: int, *, ended: bool, status: str = "",
                          stopped_s: float | None = None) -> None:
        """Record the final trajectory and (if ended early) effective cutoff timestamp on the tracker."""
        if self.tracker is None or not hasattr(self.tracker, "_record_goal_sent"):
            return
        start_s = getattr(self.io, "active_start_s", None)
        end_s = self._goal_end_s(start_s, sent, reached, status=status, stopped_s=stopped_s) if ended else None
        self.tracker._record_goal_sent(start_s, sent, end_s=end_s)

    def _hold_windows(self, program: dict, op: dict, traj, down: int, window_s: float) -> tuple[str, float]:
        """The hold's goals, `traj` down to its knot `down` and then window_s at a time there, until + takes it, a stop
        or a move stops it (its watch: _hold_ticker) or a goal ends otherwise. Returns (the last goal's status, the trim
        it held at)."""
        from tatbot_motion import dwell

        slide = self._approach_slide(op)   # one for the whole hold: each overhead exposure once, across its windows

        def stop():
            return self.stopping() or self._depth_keyed_m is not None or self._stop_why is not None

        stop, stopped = self._seen_stop(stop)
        if self.tracker is not None and hasattr(self.tracker, "start_stroke"):
            self.tracker.start_stroke(op["id"])
        start, at = 0, 0.0
        while True:
            plan = dwell(traj, start, down, window_s, 1.0 / self.knot_rate)
            status, reached, _ = self.io.execute(
                self.trimmed(plan, at), retarget=self._retarget(plan, stop),
                on_tick=self._hold_ticker(program, op, plan, slide), should_stop=stop)
            sent = self.io.active   # a key press replaced it
            ended = status != "ok" or stop()
            self._record_goal_done(sent, reached, ended=ended, status=status,
                                   stopped_s=stopped[0] if stopped else None)
            at = float(sent.info["trim"].value(sent.t[reached]))
            if ended:
                self.trim_end = 0.0 if self._hold_mode() == "preview" else at   # a preview stood over its trim
                return status, at
            start = down   # nobody took it: another window, from where it holds

    def _retire_hold(self, op: dict, wait: bool, *, allow_rise: bool = False) -> None:
        """Poll ready evidence with power off. After lift or interruption, finish and retire this attempt."""
        if self.tracker is None or not hasattr(self.tracker, "end_hold"):
            return
        judge = functools.partial(self._late_hold_stop, op, allow_rise=allow_rise)
        try:
            why = self.tracker.end_hold(op["id"], wait=wait, judge=judge)
        except Exception as error:
            self._pending_gap_rise = None
            self.event(Event.KIND_ERROR, f"track: the depth hold at {op['id']} ended: {error}", op["id"])
            return
        if why and self._stop_why is None:
            if not allow_rise:
                self._pending_gap_rise = None
            self._accept_stop(why)
            self.event(Event.KIND_PAGE, f"track: {why}: read as the hold at {op['id']} ended, so it is held again",
                       op["id"])
        else:
            self._pending_gap_rise = None

    def _late_hold_stop(self, op: dict, *, allow_rise: bool = False) -> str | None:
        """What the hold's last frames, read after its last tick, say of a moved sheet: a peel, a gap or a hard tilt
        (_take_skin_stop), or the watch the hold's ticks keep under the pen (_moved_under)."""
        if peel_why := self._take_peel_stop():
            self._afresh = True
            return peel_why
        return (self._take_gap_stop(active=op["id"] if allow_rise else None) or self._take_skin_stop()
                or (self._moved_under(op, self._arc_now) if self._reads_strokes() else None))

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
        mode = self._hold_mode()
        draw_offset = float(trim_cfg["hold"].get("draw_offset_m", 0.0)) if mode == "tactile" else 0.0
        cart, keys, curved_page = cartridge(res), np.array([row["trim_m"] for row in rows], float), self._curved()
        at = np.array([row["xy_m"] for row in rows], float)
        raw_base = float(keys.min()) if curved_page else round(float(np.median(keys)) / step) * step
        up_limit = max(limit, float((trim_cfg.get("hold") or {}).get("up_limit_m") or limit))
        base = max(-limit, min(up_limit, raw_base + draw_offset))
        if abs(base - self.trim_target()) > 1e-12:
            self.trims[cart] = base
            ledger.append("pen_trim", self.arm, resource=res["id"], cartridge=cart, trim_m=round(base, 7))
        self.depth_held = self.depth_held | {cart}
        if curved_page:
            self.depth_layers[cart] = (at, keys - raw_base)
        hold_clr = self._rows_hold_clearance(rows)
        if hold_clr is not None:
            self.depth_clearances[cart] = hold_clr
        held = [row["held_m"] for row in rows]
        ledger.append("depth_hold", self.arm, op=op["id"], resource=res["id"], cartridge=cart, state="taken", mode=mode,
                      trim_m=round(base, 7), held_m=rows[int(np.argmin(np.abs(keys - raw_base)))]["held_m"],
                      samples=len(rows), **({"layer": _layer_row(at, keys - raw_base)} if curved_page else {}),
                      **({"hold_tip_clearance_m": round(hold_clr, 6)} if hold_clr is not None else {}))
        ride = (f"where the deepest was taken and up to {(keys - raw_base).max() * 1e3:.2f} mm over it toward the others"
                if curved_page else "at their median: a flat page has no surface for the samples to lift")
        selected = "wet trims selected in preview" if mode == "preview" else "tactile depth taken"
        applied = "capped wet trim" if mode == "preview" else "held"
        self.event(Event.KIND_PEN_TRIM, f"{selected} at {len(rows)} samples (keyed {keys.min() * 1e3:+.2f}.."
                   f"{keys.max() * 1e3:+.2f} mm, {applied} {min(held) * 1e3:+.2f}..{max(held) * 1e3:+.2f}): {cart} draws at "
                   f"{base * 1e3:+.2f} mm {ride}{self._depth_advisory(base)}; dipping", op["id"])

    def _take_chained(self, op: dict, from_arc: float):
        """Pop and return `(traj, sent)` if `op` was already spliced onto JTC by the previous stroke."""
        chained = self._chained_next
        if chained is not None and chained[0] == op["id"] and from_arc <= 0.0:
            self._chained_next = None
            _, traj, sent, snap = chained
            self._use_snap(op, snap)
            return traj, sent
        if chained is not None:
            self._chained_next = None
            if hasattr(self.io, "cancel_handoff"):
                self.io.cancel_handoff()
        return None

    def _finish_stroke_ok(self, program: dict, op: dict, index: int, traj, length: float, from_arc: float,
                          status: str, ledger) -> None:
        self._stop_skin_rise_m = self._pending_gap_rise = None
        self.inked_m += length - from_arc
        ledger.append("done", self.arm, op=op["id"], index=index, arc_m=length, **self._drawn_row(op["id"], traj))
        self.event(Event.KIND_OP_DONE, "chained" if status == "chained" else "", op["id"])
        if status == "chained":
            if self.tracker is not None and hasattr(self.tracker, "after_chained_lift"):
                self.tracker.after_chained_lift(op)
        else:
            self._chained_next = None
            self._track_lift(program, op, ledger)

    def _prepare_stroke(self, program: dict, op: dict, index: int, from_arc: float, ledger, judged: bool):
        """Prepare a non-chained stroke: hover/dip/ride/machine checks and dispatch_plan.
        Returns `('ready', traj, sent)`, `('retry', None, None)`, or `('dip', None, None)`."""
        if not self._over_start(program, op, index, from_arc, ledger, judge=not judged):
            return "retry", None, None
        if self._dip_first(program["ops"], index, from_arc):
            return "dip", None, None
        self._ride_over(program, index, from_arc)
        self.snag_guard(True)   # a riding pen's only
        if self.pen and self.pen.machine and not self.machine_running(op["id"], index, ledger, again=False):
            # going on after a pause or a latch (below): the needle off the skin along its normal first, and the
            # skin measured again before it goes back in (a person may have moved while the arm waited)
            self.lift_off(f"{op['id']} lift to measure the skin again", ledger)
            return "retry", None, None
        traj, sent = self._dispatched(program, op, from_arc, ledger)
        return "ready", traj, sent

    def stroke(self, program: dict, index: int, ledger) -> None:
        op = self._aimed(program["ops"][index], ledger)
        length = geometry.stroke_length(op["points_m"], closed=bool(op.get("closed")))
        from_arc, trips, judged = ledger_mod.resume_arc(ledger.rows(), self.arm, op["id"]), 0, False
        self._blind_why = self._await_pictures()   # off the skin: a pressed probe lifts between ops (lift_at_end)
        self._end_blind(op, ledger)
        while True:
            self._carry_gap_lift(op, from_arc)
            handed = self._take_chained(op, from_arc)
            if handed is not None:
                traj, sent = handed
            else:
                state, traj, sent = self._prepare_stroke(program, op, index, from_arc, ledger, judged)
                if state == "retry":
                    judged = True
                    continue
                if state == "dip":
                    return   # _run_ops dips, and the stroke goes on from from_arc
            self._blind_why, self._down_from = "", self.clock.now()   # an earlier goal's, latched and continued
            ledger.append("sent", self.arm, op=op["id"], index=index, arc_m=from_arc, **self._correction_row(),
                          **({"ride_m": round(self._ride[1], 6)} if self._ride[1] else {}),
                          **({"trim_cap_m": round(self._trim_cap, 6)} if self._trim_cap is not None else {}),
                          **({"fold_m": round(self._fold, 6)} if self._fold else {}),
                          **({"rise_m": round(self._rise, 6)} if self._rise else {}),
                          **({"gap_lift_m": round(self._gap_lift, 6)} if self._gap_lift else {}))
            self.event(Event.KIND_OP_SENT, f"{len(traj.t)} knots, {traj.t[-1]:.1f} s from arc {from_arc * 1000:.1f} mm"
                       + self._ends_text(traj) + (" [chained]" if handed is not None else ""), op["id"])
            self._arc_from, self._arc_now, self._stop_why = from_arc, from_arc, None
            self._stop_skin_rise_m = self._pending_gap_rise = None
            stop, stopped = self._seen_stop(functools.partial(self._scan_stop, from_arc))
            exec_kw = ({"handoff": self._handoff_offer(program, index, op, traj)}
                       if hasattr(self.io, "cancel_handoff") else {})
            ticker, spots = self._spot_ticks(op, traj, self._ticker(program, index, op, traj, ledger))
            ticker, ticks = self._tilt_ticks(op, ticker)
            status, reached, text = self.io.execute(sent, should_stop=stop, on_tick=ticker,
                                                    retarget=self._retarget(traj, stop), **exec_kw)
            self.inked_at = self.clock.now()
            sent = self.io.active   # a trim change mid-goal replaced it
            self._record_goal_done(sent, reached, ended=status != "ok", status=status,
                                   stopped_s=stopped[0] if stopped else None)
            self.trim_end = float(sent.info["trim"].value(sent.t[reached]))
            status = self._seen_through(status)
            if status in ("ok", "chained"):
                self._judge_probe_contact(op, spots)
                self._find_aim(op, traj, ticks, ledger)
                self._finish_stroke_ok(program, op, index, traj, length, from_arc, status, ledger)
                return
            self._preplan = self._preplan_splice = self._chained_next = None
            depth_stop = self._finish_depth_stop(active=op["id"])
            reason, for_dip = self._stopped(status, text, depth_stop)
            arc, finished = self._ended_short(op, index, traj, reached, from_arc, reason, ledger)
            if for_dip:
                return   # _run_ops lifts and dips, and the stroke goes on from its arc
            self._end_blind(op, ledger, status)
            if status == "cancelled" and not self.land_requested and self._stop_why is None:
                raise Cancelled()
            if self._stop_why is None:   # a moved sheet waits for no decision: the checks between strokes take it
                trips = self._latched(program, op, index, ledger, status, trips,
                                      pre_refusal=(status in ("error", "failed") and "not sent" in text
                                                   and arc == from_arc))
                self._stop_why = self._stop_why or depth_stop
            self._stuck(op, from_arc, arc, finished, ledger)
            self._leave_stopped(program, op, arc, finished, ledger)
            if finished:
                return
            from_arc = arc

    def _probe_room_m(self, plan) -> float:
        """How much deeper a planned `probe_fan` may be trimmed before its deepest knot meets the plan-time depth bound,
        which is measured along the page's normal and the trim along the plan's own axis, less what the joints' first
        order of a trim is off by (6 um at 4 mm)."""
        bound = (self.motion.get("safety") or {}).get("max_depth_below_surface_m")
        lowest = plan.info.get("min_height_m")
        if bound is None or lowest is None:
            return 0.0
        along = float(np.min(np.asarray(plan.axis, float) @ self.used()[:3, 2]))
        return max(0.0, float(bound) + float(lowest) - 5e-5) * max(0.0, along)

    # A probe's contact is held by its picture: how many lines hear anything CONTACT_BAND_MM deep at each spot, against
    # the most since the last touch. Too few, and the skin is touched again before the next part, which puts the page
    # back on it; nothing presses deeper than planned. The status's coupled lines cannot say: on a neck (2026-12-24)
    # they read 160 of 160 to the end of a 4 min scan, in the air between spots too, while the lines that heard deep
    # fell from 158 to 98. Shallower than this band the lens's ringing still counts lines in the air.
    CONTACT_BAND_MM = (25.0, 45.0)
    CONTACT_KEEP = 0.85        # of the most lines since the last touch
    STATUS_KEEP = 0.5          # of all lines, by the status: on skin it wandered down to 113 of 160
    CONTACT_LAST = 12          # pictures, a second of them: a spot that ends in the air is no better for its start
    CONTACT_PICTURES = 5       # fewer pictures of a spot say nothing

    def _spot_ticks(self, op: dict, traj, tick):
        """(on_tick, [[from, to, coupled]]): when the lens stood on each spot of a pressed `probe_fan`, by the pictures'
        clock, and the contact the probe's status last gave there (None: none came)."""
        spots: list[list[float]] = []
        if op.get("op") != "probe_fan" or (self.resource or {}).get("pen_mode") != "press":
            return tick, spots
        at, pressed_at, came = None, None, (getattr(self, "ultrasound_status", None) or (0.0,))[0]

        def wrapped(i: int) -> None:
            nonlocal at, pressed_at, came
            tick(i)
            phase = int(traj.phase[i])
            if phase not in (P.PHASE_SETTLE, P.PHASE_DRAW):   # a settle presses on the first spot already
                at = pressed_at = None
                return
            pressed_at = self.clock.now() if pressed_at is None else pressed_at
            if phase != P.PHASE_DRAW:
                return
            if float(traj.arc_m[i]) != at:
                at = float(traj.arc_m[i])
                spots.append([self.clock.utc(), 0.0, None])
            spots[-1][1] = self.clock.utc()
            newest, status = getattr(self, "ultrasound_status", None) or (came, {})
            if newest > came:
                came, contact = newest, status.get("contact") or {}   # its lines go unsaid at a gain with no air reference
                frame_s = (status.get("link") or {}).get("frame_s_ago")
                if (contact.get("coupled_lines") is not None and self._probe_head(status) and frame_s is not None
                        and newest - float(frame_s) - float(status.get("latency_s") or 0.0) >= pressed_at):   # not from the way here
                    spots[-1][2] = contact

        return wrapped, spots

    @staticmethod
    def _probe_head(status: dict) -> bool:
        """Whether a status tells of the fitted head of the real probe."""
        return status.get("source") == "probe" and bool(status.get("fitted")) and not status.get("head_mismatch")

    @staticmethod
    def _fan_ranges(op: dict) -> tuple[tuple[float, float], tuple[float, float]]:
        """The (fan, rock) ranges of a `probe_fan` as plan_probe_fan flies them (deg): a sweep turns from level, so one of
        no width is not flown, nor is a wobble whose both have none."""
        ranges = tuple(op.get("fan_deg", (-20.0, 20.0))), tuple(op.get("rock_deg", (0.0, 0.0)))
        kind, wide = op.get("motion", "sweep"), [r[0] != r[1] for r in ranges]
        if kind == "sweep" or (kind == "wobble" and not any(wide)):
            return tuple(r if w else (0.0, 0.0) for r, w in zip(ranges, wide, strict=True))
        return ranges

    def _judge_probe_contact(self, op: dict, spots: list) -> None:
        """A finished part with a spot whose pictures heard deep on fewer lines than CONTACT_KEEP of the most: the next
        part touches the skin again first (_hold_due). Nothing for a head that hears skin but never this deep."""
        read_at, status = getattr(self, "ultrasound_status", None) or (-math.inf, {})
        if op.get("op") != "probe_fan" or (self.resource or {}).get("pen_mode") != "press":
            return
        if not spots:   # a fan that neither dwells nor rolls: too short to judge
            self._force_probe_hold = True
            return
        rows = list(self.echo_profiles)
        band = self._under_pad(self.CONTACT_BAND_MM)
        seen = [[aim.lines_in(row[1], row[2], band) for row in rows if a <= row[0] <= b] for a, b, _ in spots]
        dark = any(len(counts) < self.CONTACT_PICTURES and not spot[2] for counts, spot in zip(seen, spots, strict=True))
        seen = [counts for counts in seen if len(counts) >= self.CONTACT_PICTURES]
        n, medians = self.CONTACT_LAST, lambda parts: [int(np.median(part)) for part in parts]
        lines, first, last = medians(seen), medians(c[:n] for c in seen), medians(c[-n:] for c in seen)
        said = min((c for *_, c in spots if c), key=lambda c: c["coupled_lines"], default={})   # the worst spot's
        coupled, of = said.get("coupled_lines", math.inf), said.get("lines") or 0
        if coupled < max(self.PICTURE_SKIN, self.STATUS_KEEP * of):
            self._force_probe_hold = True
            self.event(Event.KIND_PAGE, f"{op['id']}: the probe says {coupled} lines touch skin: the skin is touched again before "
                       "the next part", op["id"])
        if not self._probe_head(status) or (not said and self.clock.now() - read_at > self.PICTURE_S):
            return   # which head is on is not known: not now, nor as it pressed
        self._force_probe_hold |= dark   # a spot with neither pictures nor a status enough to judge by
        if not lines:
            return
        # a lens rolled further hears deep on fewer lines; the ranges left out are plan_probe_fan's
        tilts = self._fan_ranges(op)
        tilts = (op.get("motion", "sweep"), *tilts) if any(map(any, tilts)) else "level"
        # whole spots against whole spots, and their ends, where a roll stands level, against ends; a first second is
        # never the low one: the lens still settles
        for part, heard, best in (("a spot", lines, lines), ("a spot's end", last, first + last)):
            most = self._probe_peak_lines[tilts, part] = max(self._probe_peak_lines.get((tilts, part), 0), *best)
            if most >= self.PICTURE_SKIN and min(heard) < self.CONTACT_KEEP * most:
                self._force_probe_hold = True
                self.event(Event.KIND_PAGE, f"{op['id']}: {part} heard deep on {min(heard)} lines, {most} at most since the "
                           "touch: the skin is touched again before the next part", op["id"])

    # A probe hides the skin it is over from the wrist cameras, but not the stickers beside it. They time the touches:
    # on a neck they read it sink 7-8 mm in 4 min under a page that stood still (2026-12-24). They set no height
    # themselves, since their place drifts up to 3 mm with the arm's posture: the guarded touch measures it.
    # Their tilt wandered 2-4 deg between that scan's hovers and came back: only a larger one is acted on.
    PROBE_MOVED_M = 0.0015
    PROBE_TILT_RAD = math.radians(5.0)
    PROBE_ROSE_M = 0.005    # a touch starts approach.standoff_m, 10 mm, over the page: skin this much higher is set up again
    PROBE_SANK_M = 0.010    # and so is skin this much lower: a touch reaches 15 mm under the page

    def _probe_skin_moves(self, op: dict, then: np.ndarray | None, now: np.ndarray | None) -> np.ndarray | None:
        """How far the stickers read the skin under each spot of `op` move along the page's normal from `then` to `now`
        (_probe_warp; m, + up); None with either unread."""
        if now is None or then is None:
            return None
        page, xy = self.used(), np.asarray(op["points_m"], float)[:, :2]
        at = np.c_[xy, np.zeros(len(xy)), np.ones(len(xy))] @ page.T
        return (at @ (now @ np.linalg.inv(then)).T - at)[:, :3] @ page[:3, 2]

    def _probe_warp(self, since: float) -> np.ndarray | None:
        """The stickers' move since the set-up (base 4 x 4) as any camera last read it on two or more, None if not since
        `since`."""
        read_at, warp = self._sticker_warp or (-math.inf, None)
        return None if warp is None or read_at < since else warp.se3

    def _probe_out_of_reach(self, op: dict, now: np.ndarray | None) -> str:
        """Why the skin under a placed probe's `op` cannot be measured by a touch at its start, or "": the stickers read
        it tilted since the page was set up, which no later touch measures, or moved since the last touch by more than
        one can start over or reach."""
        moved = self._probe_skin_moves(op, self._probe_touch_warp, now)
        if moved is not None and not -self.PROBE_SANK_M <= np.min(moved) <= np.max(moved) <= self.PROBE_ROSE_M:
            return f"the stickers read the skin {moved[np.argmax(np.abs(moved))] * 1e3:+.1f} mm from where the last touch met it"
        set_up = np.asarray(self._setup_slid, float)
        turned = self._probe_skin_moves(op, set_up, now)
        if turned is None:
            return ""
        normal = self.used()[:3, 2]
        tilt = math.acos(min(1.0, float(normal @ (now @ np.linalg.inv(set_up))[:3, :3] @ normal)))
        if tilt <= self.PROBE_TILT_RAD and np.ptp(turned) <= self.PROBE_MOVED_M:
            return ""
        return (f"the stickers read the skin tilted {math.degrees(tilt):.1f} deg since the set-up, "
                f"{np.ptp(turned) * 1e3:.1f} mm over the spots")

    def _probe_lost_stickers(self, op: dict, from_arc: float) -> bool:
        """Whether op goes on a probe's touched page whose stickers no camera reads any more (its tracker closed)."""
        return (self.tracker is None and self._constellation_tracker is not None and len(op.get("points_m") or ()) > 0
                and bool((self.page_record or {}).get("touches")) and self._ungaugeable() and not self._joins(op, from_arc))

    def _probe_left(self, op: dict) -> bool:
        """Whether the stickers read the skin move under a probe since the last touch: a sweep in parts does not go on
        pressed there."""
        if self._sticker_warp is self._constellation_warp is None or not self._ungaugeable():
            return False
        now = self._probe_warp(-math.inf)
        solved = now if self._constellation_warp is None else self._constellation_warp.se3   # the newest, on one sticker even
        moves = [self._probe_skin_moves(op, self._probe_touch_warp, read) for read in (now, solved)]
        return bool(self._probe_out_of_reach(op, now)) or moves[0] is None or bool(np.max(np.abs(moves)) > self.PROBE_MOVED_M)   # None: unread at the touch, so not known

    def _probe_watched(self, op: dict, from_arc: float) -> bool:
        """Whether op's hover reads the stickers beside a probe to say if the skin moved: a rehearsal's too, 1 mm over it."""
        return (self.tracker is not None and len(op.get("points_m") or ()) > 0 and self._ungaugeable()
                and self._hover_on() and not self._joins(op, from_arc))

    def _probe_retouch(self, program: dict, op: dict, index: int, from_arc: float, ledger, placed: bool) -> bool:
        """At a tracked probe's hover: the skin touched before `op` on a page touched before (`placed`; else its own touches
        were made just now, and the skin may have moved since the set-up read it) when one is due (_hold_due), or the
        stickers read the skin moved, or read too little to say, and the hover made again, since it may move as the probe
        lifts. False when they read it where a touch here cannot measure it, or still moving: the page was set up again."""
        now = self._probe_warp(self._hover_at)
        if not placed:
            self._probe_touch_warp = np.array(self._setup_slid, float)
        if not self._probe_in_reach(program, op, ledger, now, travels=True):
            return False
        why = self._probe_touch_due(op, from_arc, now) if placed or now is not None else ""
        if not why:
            return True
        self._ask_probe_touch(op, ledger, why)
        page = self.page_record
        touched_at = self.clock.now()
        self._stroke_hold(program, op, from_arc, ledger)
        if self.page_record is page:
            self._probe_touch_warp = now   # the hover that follows is judged against this one; None: no reading says how it stood
        if not self._hover_clears(program, op, index, from_arc, ledger):
            return False
        after = self._probe_warp(touched_at)
        renewed = self.page_record is not page   # set up afresh meanwhile, on its own touches
        if renewed:
            return self._probe_retouch(program, op, index, from_arc, ledger, False)
        return after is None or self._probe_stayed(program, op, ledger, now, after)

    def _probe_stayed(self, program: dict, op: dict, ledger, now: np.ndarray | None, after: np.ndarray) -> bool:
        """Whether the skin stands at the hover `after` a touch as it did `now`, before it, which stays what later moves
        are measured from. The page is set up again if not, or when nothing read it before (_probe_in_reach)."""
        if not self._probe_in_reach(program, op, ledger, after, travels=True):
            return False
        moves = self._probe_skin_moves(op, now, after)
        if np.max(np.abs(moves)) > self.PROBE_MOVED_M:
            self._probe_set_up(program, op, ledger, f"the stickers read the skin move {np.max(np.abs(moves)) * 1e3:.1f} mm "
                               "while it was touched")
            return False
        return True

    def _ask_probe_touch(self, op: dict, ledger, why: str) -> None:
        """The next hold touches the skin at op's start, a rehearsal's too; never without a picture to tell skin from air
        by."""
        self._blind_why = self._await_pictures() or self._pictures_lost()
        self._end_blind(op, ledger)
        self.event(Event.KIND_PAGE, f"{op['id']}: {why}: touching the skin again", op["id"])
        self._force_probe_hold = True

    def _probe_in_reach(self, program: dict, op: dict, ledger, now: np.ndarray | None, *, travels: bool = False) -> bool:
        """Whether a touch at op's start can measure the skin (_probe_out_of_reach); the page is set up again if not. An
        arm that `travels` there or down from there needs to know how high the skin stands: read since, but not at the last
        touch, it may stand anywhere."""
        why = self._probe_out_of_reach(op, now)
        if travels and not why and now is not None and self._probe_touch_warp is None:
            why = "the stickers read the skin again, and were not read when the last touch met it"
        if why:
            self._probe_set_up(program, op, ledger, why)
        return not why

    def _probe_set_up(self, program: dict, op: dict, ledger, why: str) -> None:
        """The page set up again for skin that moved under a probe, SETUP_MOVES times for one op: skin that shifts at
        every touch would be touched without end."""
        self._probe_setups[op["id"]] = times = self._probe_setups.get(op["id"], 0) + 1
        if times > self.SETUP_MOVES:
            raise RuntimeError(f"{op['id']}: {why}. The page was set up {self.SETUP_MOVES} times for it and the skin still "
                               "moves: not scanned. Steady it, then scan again")
        self._reacquire_move(program, ledger, why, op["id"])

    def _probe_touch_due(self, op: dict, from_arc: float, now: np.ndarray | None) -> str:
        """Why the skin is touched again before a placed probe's `op`, or "": never in a hover whose touches are off, its
        page being the whole limb's (_untouched_hover); one that moved out of reach is set up again all the same."""
        if self._untouched_hover():
            return ""
        moves = self._probe_skin_moves(op, self._probe_touch_warp, now)
        if moves is None:
            return "the cameras read under two stickers"
        if np.max(np.abs(moves)) > self.PROBE_MOVED_M:
            return f"the stickers read the skin {np.mean(moves) * 1e3:+.1f} mm from where the last touch met it"
        if self._hold_due(op, from_arc):
            return "the last part lost contact" if self._force_probe_hold else "no touch stands near its start"
        return ""

    def _aimed(self, op: dict, ledger) -> dict:
        """A `probe_fan` op with `aim_from`: its tilts moved to the one that op found (tatbot_session.aim). As
        written when it found none."""
        source = op.get("aim_from")
        if source is None:
            return op
        found = [row for row in ledger.rows() if row.get("event") == "aim" and row.get("op") == source]
        rock = found[-1]["rock_deg"] if found else None
        if rock is None:
            self.event(Event.KIND_REPLAN, f"{source} found no best angle: tilted as written", op["id"])
            return op
        fan = found[-1].get("fan_deg") or 0.0
        self.event(Event.KIND_REPLAN, f"tilted to {aim.words(rock, fan)}, where {source} saw the most", op["id"])
        return aim.aimed(op, rock, fan)

    # A probe that dies or leaves its Wi-Fi mid-scan left the arm pressing on through a roll nobody could see, and the
    # run read complete (2026-12-23). The owner: "Stop and lift off." Over 18 scans a live probe never paused longer
    # than 0.2 s between pictures; on one its Wi-Fi dropped out for up to 1.6 s and came back (2026-12-22). A picture is
    # 0.1 s old by the stamp it is dated by when it comes.
    PICTURE_LOST_S = 2.0
    PICTURE_WAIT_S = 8.0     # before a scan goes down: time for a sleeping probe to wake or rejoin
    STATUS_LOST_S = 1.5      # the 1 Hz status this old: its node is gone
    HEARD_S = 0.25           # a frozen probe still sends its own status, 0.04 s ago at most: silent this long, its link is

    def _ultrasound(self, resource: dict | None) -> bool:
        tool = ((resource or {}).get("tool") or {}).get("id")
        return bool(tool and config.ultrasound_tool(self.repo, tool))

    def _pressed_probe(self) -> bool:
        """Whether this goal draws with an ultrasound tool pressed. A Touch goal of its own does not, whatever the draw
        before it left fitted."""
        return self._draw_goal and (self.resource or {}).get("pen_mode") == "press" and self._ultrasound(self.resource)

    def _blind(self) -> str:
        """Why a scan in contact has no pictures, or "": only for a pressed ultrasound tool, whatever the op. A rehearsal
        and any other tool go on. A real arm never presses by simulated pictures, however fresh, nor by those of the
        probe's end that is not on the skin."""
        if not self._pressed_probe():
            return ""
        status = (getattr(self, "ultrasound_status", None) or (0.0, {}))[1]
        if self.stack.get("hardware") != "real":
            return self._pictures_lost()
        if status.get("source") in ("sim", "fake"):
            return "the ultrasound source is set to simulated pictures, not the real probe"
        return self._pictures_lost() or self._wrong_end(status)

    @staticmethod
    def _wrong_end(status: dict) -> str:
        """Why the pictures of the probe's end away from the skin are none, or "". An end not reported yet is no mismatch
        and is not waited for: the probe says it with every status, some 25 a second, and the check goes on all the way
        down."""
        if not status.get("head_mismatch"):
            return ""
        fitted = (status.get("fitted") or {}).get("head")
        active = "convex" if fitted == "linear" else "linear"
        return (f"the ultrasound probe's {active} end is active, but its {fitted} end is the one fitted to the skin (hold "
                "the probe's button about 3 s to switch, then press it once if the picture freezes)")

    def _pictures_stopped(self) -> bool:
        """Whether this scan's pictures have stopped since it last had to wait for them; why stays in _blind_why."""
        self._blind_why = self._blind_why or self._blind()
        return bool(self._blind_why)

    def _pictures_lost(self) -> str:
        """Why no ultrasound pictures come, or "". Any source counts while it sends them, but a mirrored screen, which
        shows a frozen picture as a live one. A stack off real hardware may run without the ultrasound node, which presses on
        nobody. A rehearsal's touches ask it of the real probe alone."""
        at, status = getattr(self, "ultrasound_status", None) or (-math.inf, {})
        now = self.clock.now()
        if not self._pressed_probe() and not (status.get("source") == "probe" and status.get("fitted")):
            return ""
        if now - self.pictured_at <= self.PICTURE_LOST_S:   # it may have stopped and come again as the arm waited pressed
            return "the ultrasound pictures stopped on the skin" if self.pictures_back_at > self._down_from else ""
        if now - at > self.STATUS_LOST_S:
            return "the ultrasound software is not running" if self.stack.get("hardware") == "real" else ""
        if status.get("source") == "mirror":
            return "the ultrasound picture is a mirrored screen's, which cannot show that it is live"
        link = status.get("link") or {}
        if link.get("state") in ("not joined", "connecting", "no model") or (
                heard := link.get("heard_s_ago", 0.0)) is None or heard > self.HEARD_S:
            return "the ultrasound probe is not linked (it is off, or off its Wi-Fi)"
        return "the ultrasound probe's picture is frozen"

    def _seen_through(self, status: str) -> str:
        """A goal's end; one that ended as its pictures stopped, past its last poll, is cancelled for them."""
        return "cancelled" if status in ("ok", "cancelled") and self._pictures_stopped() else status

    def _await_pictures(self) -> str:
        """`_blind`, once the probe has had PICTURE_WAIT_S to send one."""
        until, self._down_from = self.clock.now() + self.PICTURE_WAIT_S, math.inf
        while (why := self._blind()) and self.clock.now() < until and not self.stopping():
            self.clock.sleep(0.1)
        return why

    # Over a gel pad the picture proves less. The lens rings in the air until it meets the pad, so the touch that finds
    # the pad's top is as sure as one on skin. A pad stuck to the lens takes that away: its far side answers from the
    # pad's own depth, in the air and on the skin alike. The lens alone rings no further than 15.6 mm (convex) or 4.6 mm
    # (flat) in nine recorded runs, so an air picture that rings to within PAD_CLEAR_M of the pad's thickness is refused
    # as not known to be bare. What the status never says is whether the pad's far side is on the skin: that is read off
    # the echoes under it.
    PAD_CLEAR_M = 0.002

    def _await_bare_lens(self) -> str:
        """Why a pressed scan over a gel pad does not start, or "": the picture taken now, the arm still clear of the
        skin, must show the bare lens in the air (_lens_covered), for which the probe has PICTURE_WAIT_S. It is asked
        for: the flat head's air never passes for air on its own, and one read with a pad on the lens would stay. A
        stack off real hardware has no lens to ring."""
        if not self.pad_m or self.stack.get("hardware") != "real" or not self._pressed_probe():
            return ""
        if not self.node.capture_air():
            return "the ultrasound software did not take a picture of the probe's lens in the air"
        since = self.clock.now() + self.PICTURE_LAG_S
        until = since + self.PICTURE_WAIT_S
        while (why := self._lens_covered(since)) and self.clock.now() < until and not self.stopping():
            self.clock.sleep(0.1)
        return why

    def _lens_covered(self, since: float = -math.inf) -> str:
        """Why no status later than `since` shows a bare lens in the air, or "" when the newest does."""
        at, status = getattr(self, "ultrasound_status", None) or (-math.inf, {})
        contact = status.get("contact") or {}
        air = contact.get("reference") or {}
        rings, pad_mm, clear_mm = air.get("ringdown_mm"), self.pad_m * 1e3, self.PAD_CLEAR_M * 1e3
        if at < since or contact.get("asked") or rings is None or contact.get("coupled_lines") is None:
            return "the probe's picture has not shown its lens in the air; hold it clear of everything, wiped dry"
        if contact["coupled_lines"]:
            return "something is on the probe's lens; take it off, and lay the gel pad on the skin"
        if float(air.get("searched_mm") or 0) < pad_mm + clear_mm:
            return f"the picture is too shallow to show a {pad_mm:g} mm pad stuck to the lens; set it deeper"
        if float(rings) > pad_mm - clear_mm:
            return (f"the picture cannot tell the bare lens from one with a {pad_mm:g} mm pad stuck to it (it rings to "
                    f"{float(rings):g} mm); lay the pad on the skin, not on the probe")
        return ""

    def _scan_stop(self, from_arc: float) -> bool:
        """_stroke_stop, or a scan that lost its pictures."""
        return self._pictures_stopped() or self._stroke_stop(from_arc)

    def _end_blind(self, op: dict, ledger, status: str = "") -> None:
        """A scan stopped for its lost pictures (_blind_why): off the skin and back to rest, and the run ends. One whose
        goal had begun (`status`) lifts first however high it stands, as after a trip: skin that rose meets it over the
        page. Nothing for any other end: a latch, a land or a cancel is answered as ever."""
        why = self._blind_why
        if not why or status not in ("", "cancelled") or self.stopping():
            return
        self.event(Event.KIND_OP_ABORTED, f"{why}: lifting off, the scan ends", op["id"])
        if status:
            self.lift(f"{op['id']} lift", ledger)
        self.clear_view(ledger)
        raise RuntimeError(f"{op['id']}: {why}. The scan stopped and the arm lifted off. {self.PICTURE_ADVICE}")

    PICTURE_ADVICE = "Get a live picture on the screen, then scan again"

    def _touch_blind(self) -> bool:
        """stopping, or a scan's touch that lost its pictures."""
        return self._pictures_stopped() or self.stopping()

    def _touch_pictures(self, ledger, i: int, *, down: bool = False) -> None:
        """A scan's touch `i` goes on only with pictures: before its descent the probe has its time to wake; one that lost
        them on its way `down` lifts off as after a trip, and the scan ends."""
        if not down:
            self._blind_why, self._down_from = self._await_pictures(), self.clock.now()
            self._pad_up = bool(self.pad_m and self._lens_covered())
        else:
            self._pictures_stopped()
        self._end_blind({"id": f"touch {i}"}, ledger, "cancelled" if down else "")

    def _under_pad(self, band_mm):
        """A band of depths under the skin as the lens sees it, a gel pad further off ("auto" has none)."""
        return [v + self.pad_m * 1e3 for v in band_mm] if self.pad_m and band_mm != "auto" else band_mm

    def _tilt_ticks(self, op: dict, tick):
        """(on_tick, [(time, knot)]): the ticks kept for an op that looks for the best angle."""
        ticks: list[tuple[float, int]] = []
        if op.get("find_band_mm") is None:
            return tick, ticks
        self.echo_profiles.clear()

        def kept(i: int) -> None:
            ticks.append((self.clock.utc(), i))
            tick(i)

        return kept, ticks

    def _find_aim(self, op: dict, traj, ticks: list, ledger) -> None:
        """The best angle of a finished roll with `find_band_mm`, in the ledger for the ops that aim from it."""
        if op.get("find_band_mm") is None:
            return
        if op.get("cross_plane"):  # the perpendicular hold is not a level sample of the finder
            ticks = [(t, i) for t, i in ticks if traj.arc_m[i] != len(op["points_m"])]
        tilts = aim.tilts(ticks, traj, lambda q: self.kin.fk(q)[:3, :3])
        found = aim.best_tilt(tilts, list(self.echo_profiles), self._under_pad(op["find_band_mm"]))
        ledger.append("aim", self.arm, op=op["id"], **found)
        if found["rock_deg"] is None:
            said = f"no best angle: {found['why']}"
        elif found.get("mode") == "confidence":
            said = (f"best acoustic window at {aim.words(found['rock_deg'], found['fan_deg'])}: confidence {found['score']:.2f} there, "
                    f"{found['score_level']:.2f} standing level"
                    + (", at the end of its range: the best may lie past it" if found["edge"] else ""))
        else:
            said = (f"sees the most at {aim.words(found['rock_deg'], found['fan_deg'])}: {found['lines']} lines there, "
                    f"{found['lines_level']} standing level"
                    + (", at the end of its range: the best may lie past it" if found["edge"] else ""))
        self.event(Event.KIND_REPLAN, said, op["id"])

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
        if self._stop_why is not None and (self._curved() or self._afresh
                                           or self._is_constellation_active(program)):
            return self._reacquire(program, ledger, f"{self._stop_why} at arc {arc * 1e3:.1f} mm", op["id"])
        self.lift_off(f"{op['id']} lift" + ("" if finished else " to measure the skin again"), ledger)

    # A stroke goal that latched or failed waits for a decision (land lands), but a snag-guard trip takes the needle out
    # at once (_withdraw) and goes on by itself, measured again; its second on the stroke sets the page up again first,
    # its third waits for a decision with the needle out. Returns the stroke's snag trips.
    def _latched(self, program: dict, op: dict, index: int, ledger, status: str, trips: int, *,
                 pre_refusal: bool = False) -> int:
        if pre_refusal and not self.io.latched:
            self.event(Event.KIND_DECISION, f"{op['id']}: pre-motion refusal; landing immediately", op["id"])
            self.land()
        trips, second_snag = self._answer_latch(op, index, ledger, status, trips)
        if second_snag:
            self._reacquire(program, ledger, f"the snag guard tripped twice on {op['id']}", op["id"])
        return trips

    def _answer_latch(self, op: dict, index: int, ledger, status: str, trips: int) -> tuple[int, bool]:
        """Withdraw a snag and honour any required decision. A second withdrawal requires a new page setup."""
        trips += (snag := status == "latched" and self.io.latch_reason == names.LATCH_GUARD_SNAG)
        out = snag and self._withdraw(op["id"], trips > 2)
        if not (out and trips < 3) and self.wait_decision("latched", op["id"], index, ledger) == rules.LAND:
            self.land()
        return trips, out and trips == 2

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
        # one that lost its pictures went its last PICTURE_LOST_S unseen: not done, though its final lift had begun, and
        # scanned again from where this goal began
        finished = bool(not self._blind_why and ((len(drawn) and reached > drawn[-1]) or near_end))
        arc = from_arc if self._blind_why else arc
        self.inked_m += max(0.0, (length if finished else arc) - from_arc)
        if finished:
            ledger.append("done", self.arm, op=op["id"], index=index, arc_m=length, reason=reason, **samples)
            self.event(Event.KIND_OP_DONE, f"{reason} after the stroke was drawn", op["id"])
        else:
            ledger.append("aborted", self.arm, op=op["id"], index=index, arc_m=arc, reason=reason, **samples)
            self.event(Event.KIND_OP_ABORTED, f"{reason} at arc {arc * 1000:.1f} mm", op["id"])
        return arc, finished

    MOVED_EVERY_S = 0.5   # a stroke's correction checked against the filter's this often (its readings' stroke_s)
    PREPLAN_LEAD_S = 0.5  # defer next-stroke pre-plan until this far before goal end (or post-draw lift)

    SPLICE_WINDOW_S = 0.35   # earliest before t_splice to offer a chained JTC handoff
    SPLICE_MIN_LEAD_S = 0.08  # latest before t_splice to offer a chained JTC handoff
    SPLICE_JOIN_RAD = 0.005   # max joint mismatch allowed at splice_idx

    def _handoff_ready_for_adaptive(self, op_id: str) -> bool:
        """In adaptive lift_reading mode, only splice if while_drawing already logged an accepted reading."""
        if self.tracker is None or getattr(self.tracker, "_lift_mode", lambda: "always")() != "adaptive":
            return True
        if hasattr(self.tracker, "_take"):
            self.tracker._take(wait=False)
        if hasattr(self.tracker, "drain"):
            self.tracker.drain(wait=False)
        return op_id in (getattr(self.tracker, "_drawn_end", None) or {})

    def _handoff_offer(self, program: dict, index: int, op: dict, traj):
        """ArmIO.execute handoff callback: when a fly-to-fly pre-plan is ready and valid inside the
        splice window before fly_end_t, return `(splice_idx, next_sent)` for seamless JTC splicing."""
        ops = program["ops"]

        def offer(elapsed: float, active):
            pre, splice_idx = self._preplan, self._preplan_splice
            if pre is None or splice_idx is None or not pre[1].done():
                return None
            if self._stop_why is not None or self.land_requested:
                return None
            t_splice = float(active.t[splice_idx])
            rem = t_splice - elapsed
            if rem > self.SPLICE_WINDOW_S or rem < self.SPLICE_MIN_LEAD_S:
                return None
            if not self._handoff_ready_for_adaptive(op["id"]):
                return None
            next_op = next((o for o in ops[index + 1:] if o.get("id") == pre[0]), None)
            if next_op is None or not self._same_field(next_op, pre[3], self._snap(next_op)):
                return None
            try:
                next_traj = pre[1].result()[1]
            except Exception:
                return None
            if next_traj is None or next_traj.info.get("ends", {}).get("start") != "fly":
                return None
            trim_at = (float(active.info["trim"].value(t_splice))
                       if "trim" in getattr(active, "info", {}) else self.trim_end)
            next_sent = self.trimmed(next_traj, trim_at)
            if float(np.max(np.abs(next_sent.q[0] - active.q[splice_idx]))) > self.SPLICE_JOIN_RAD:
                return None
            self._chained_next = (next_op["id"], next_traj, next_sent, pre[3])
            self._preplan = self._preplan_splice = None
            return splice_idx, next_sent

        return offer

    def _fly_splice_idx(self, traj) -> int | None:
        if traj.info.get("ends", {}).get("end") != "fly" or "fly_end_t" not in traj.info:
            return None
        idx = int(np.searchsorted(traj.t, float(traj.info["fly_end_t"])))
        return idx if 0 < idx < len(traj.t) - 1 else None

    def _ticker(self, program, index, op, traj, ledger):
        """on_tick for a stroke goal: the arc reached, feedback at 10 Hz, drawn samples at 20 Hz and one when the pen-down
        knots end (the stroke's last instant, for its drawn dose), the pre-plan once (deferred until the ending lift or
        PREPLAN_LEAD_S before fly_end_t / goal end so in-stroke tracking updates feed into the next plan), the tracker's
        frames while it draws."""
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
        splice_idx = self._fly_splice_idx(traj) if hasattr(self.io, "cancel_handoff") else None
        target_end_t = float(traj.t[splice_idx]) if splice_idx is not None else float(traj.t[-1])

        sample = (functools.partial(self._stopping_sample, traj, state, last_draw, inv_page) if flight is None
                  else self._flying_samples(traj, state, last_draw, flight))

        lead_s = 0.75 if splice_idx is not None else self.PREPLAN_LEAD_S

        def tick(i: int) -> None:
            now = self.clock.now()
            if np.isfinite(traj.arc_m[i]):
                self._arc_now = max(self._arc_now, float(traj.arc_m[i]))
            if not state["pre"] and (float(target_end_t - traj.t[i]) <= lead_s
                                     or (i > last_draw and int(traj.phase[i]) == P.PHASE_LIFT)
                                     or i >= len(traj.t) - 1):
                state["pre"] = True
                if splice_idx is not None:
                    self.preplan(program, index, np.asarray(traj.q[-1]), ledger.rows(),
                                 splice_idx=splice_idx, splice_seed=np.asarray(traj.q[splice_idx]))
                else:
                    self.preplan(program, index, np.asarray(traj.q[-1]), ledger.rows())
            if now - state["fb"] >= 0.1:
                state["fb"] = now
                arc = float(traj.arc_m[i]) if np.isfinite(traj.arc_m[i]) else 0.0
                self.feedback(phase=int(traj.phase[i]), op_id=op["id"], index=index, arc_m=arc)
            sample(i, now)
            if self._planned_on and i <= last_draw and traj.t[i] - state["rise"] >= self.FOLLOW_EVERY_S:
                state["rise"] = float(traj.t[i])
                self._follow_surface(op, self._arc_now)   # over its start through the approach, then under the pen
            self._watch_tick(program, op, traj, i, state, slide, flight, last_draw)

        return tick

    def _watch_tick(self, program, op, traj, i, state, slide, flight=None, last_draw=-1, *, held=False) -> None:
        """A goal's watch for a sheet that moved, at its tick `i`: the overhead's slide while it comes in (and, `held`,
        while it holds there), then the wrist's reading and the checks under the pen (_read_stroke_phase), each setting
        _stop_why with the machine off."""
        if (self._stop_why is None and (held or traj.phase[i] in (P.PHASE_TRAVEL, P.PHASE_DESCEND))
                and (why := slide())):
            self._accept_stop(why)
            if self._is_constellation_active(program) or self._track_stop_m():
                self._afresh = True
            self.machine_off()
            self.event(Event.KIND_PAGE, f"track: {why}: stopping the approach", op["id"])
        if self.tracker is not None:
            self._read_stroke_phase(op, traj, i, state, flight, last_draw)

    def _hold_ticker(self, program, op, traj, slide):
        """on_tick for one window of a depth hold's goal (`traj`, its dwell): the stroke's watch for a moved sheet
        (_watch_tick) as the pen comes down and while it holds there, nothing drawn. Its last knot is the hold's, so
        nothing reads as a lift. The overhead's `slide` is the hold's, read all the while: each new exposure on its
        own, so a late shove is not outvoted by the still ones before it, and with no wrist tracker it is the watch."""
        state = {"moved": -np.inf, "marks_at": self._unseen_since(), "risen": -np.inf}
        last = len(traj.t) - 1

        def watch():
            return slide() or self._held_overhead_moved(state)

        return lambda i: self._watch_tick(program, op, traj, i, state, watch, last_draw=last, held=True)

    def _held_overhead_moved(self, state: dict) -> str:
        """The overhead's watch of a depth hold for what its slide (a lateral offset) cannot read: a sheet risen along
        its normal past WATCH_RISE_M, turned or tilted past MOVED_RAD, which the set-up and the look stop on when its
        newest exposures since the hover all read it (_overhead_moved). Asked every MOVED_EVERY_S."""
        now = self.clock.now()
        if now - state["risen"] < self.MOVED_EVERY_S:
            return ""
        state["risen"] = now
        return self._overhead_moved(since=self._unseen_since())

    def _read_stroke_phase(self, op, traj, i, state, flight, last_draw):
        if traj.phase[i] in self.READ_PHASES:
            read = self.tracker.while_drawing
            if flight is not None:
                plan_at = functools.partial(flight.frame_at, self.io.active, self.io.active_start_s)
                read = functools.partial(read, plan_at=plan_at)
            self._read_under(op, traj, i, state, read=read)
        elif i > last_draw and getattr(self.tracker, "depth_pending", False):
            why = self._finish_depth_stop(lifting=self._stop_why is None, active=op["id"])
            if why and self._stop_why is None:
                self._accept_stop(why)
                self.event(Event.KIND_PAGE, f"track: {why}: stopping at lift", op["id"])
            else:
                self._pending_gap_rise = None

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
            self._afresh = True
            self._accept_stop(peel_why)
        elif why := self._take_skin_stop(op["id"]):
            self._accept_stop(why)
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
                self._accept_stop(self._moved_under(op, arc))
            else:
                self._accept_stop((self._seen_off_under(op) if new_marks else None) or self._jumped(op))
        if self._stop_why is not None:
            self.machine_off()
            self.event(Event.KIND_PAGE, f"track: {self._stop_why}: stopping it, lifted", op["id"])
        else:
            self._follow_gap(op)


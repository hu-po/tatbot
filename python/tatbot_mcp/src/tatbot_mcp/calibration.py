"""Which calibration a request at the kiosk runs, and what is said about it.

`tatbot ros setup --due` says when each part was measured and whether it is due. A plain request runs what is due and
nothing else; a part someone names is measured again however recent it is. A tool that meets the palette's touch probe
is sent there by the overhead camera, so a camera that has moved is measured before it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from tatbot_mcp.backend import RobotBackend, calibration_refusal, pen_step_refusal, run_busy
from tatbot_mcp.models import CalibrateAction, CalibrateResult, CalibrateWhat, CalibrationPart, LiveState

ASKED: dict[str, tuple[str, ...]] = {
    "overhead_camera": ("overhead",), "wrist_cameras": ("wrist",), "cameras": ("overhead", "wrist"), "tool": ("tool",),
    "everything": ("overhead", "wrist", "tool"),
}


@dataclass(frozen=True)
class CalibrationPlan:
    """What a request runs: `parts`, or for a pen its own chain, all of it (`chain`) or from `resume_from` on."""

    parts: list[CalibrationPart] = field(default_factory=list)
    left: list[CalibrationPart] = field(default_factory=list)
    resume_from: str | None = None
    chain: bool = False

    @property
    def label(self) -> str:
        """What a person approves."""
        if self.parts:
            return f"calibrate {named(self.parts)} (the arm moves for about {minutes(self.parts)} minutes)"
        return f"resume calibration from {self.resume_from}" if self.resume_from else "full calibration (~45 min)"


def named(parts: list[CalibrationPart]) -> str:
    names = [f"the {part.name}" for part in parts]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def minutes(parts: list[CalibrationPart]) -> int:
    return sum(part.minutes for part in parts)


def _lines(parts: list[CalibrationPart]) -> str:
    return " ".join(f"{part.name.capitalize()}: {part.why}." for part in parts)


def _answer(status: str, spoken: str, *, ok: bool = True, action: CalibrateAction = "calibrate", code: int = 0,
            left: list[CalibrationPart] | None = None) -> CalibrateResult:
    return CalibrateResult(ok=ok, status=status, action=action, spoken=spoken, message=spoken, exit_code=code,  # type: ignore[arg-type]
                           skipped_steps=[part.part for part in left or []])


def overview(parts: list[CalibrationPart], action: CalibrateAction, busy: str = "") -> CalibrateResult:
    """What is due and why, with nothing started: the answer to a question, or to a request that finds nothing due.
    `busy` is what runs already, and then no start is offered."""
    due = [part for part in parts if part.state == "due"]
    if busy:
        opening = f"{busy}When each part was last measured, before this:"
    elif action == "check" and due:
        opening = f"{named(due).capitalize()} should be calibrated, about {minutes(due)} minutes. Shall I start?"
    else:
        redo = ", ".join(f"{part.name} {part.minutes} minutes" for part in parts if part.state != "blocked")
        opening = f"Nothing needs calibrating now. I can still redo one part if you name it: {redo}."
    said = [f"{opening} {_lines(parts)}"]
    tool = next((part.name for part in parts if part.part == "tool" and not busy), "")
    if tool:   # a question's answer opens with it: last, it came after "yes, it is calibrated" for a tool that was off
        said.insert(0 if action == "check" else 1, f"I have the {tool} on record and cannot sense which tool is on the arm: "
                                                   "tell me if it is another one.")
    return _answer("explained" if action == "check" else "up_to_date", " ".join(said), action=action, left=parts)


def _under_way(state: LiveState) -> str:
    """What the arm is busy with, which a question about calibrations is answered with first, or ""."""
    calibrating = state.active_calibrate
    if calibrating is not None and run_busy(calibrating):
        step = f": {calibrating.step}" if calibrating.step else ""
        return f"A calibration is running now{step}, {calibrating.minutes:.0f} minutes so far. "
    if run_busy(state.active_draw) or run_busy(state.active_scan):
        return f"A {'drawing' if run_busy(state.active_draw) else 'scan'} is running, so nothing can be calibrated now. "
    return ""


def _how(part: CalibrationPart) -> str:
    """What the people around the arm will see the tool do."""
    if "probe" in part.name:
        return "At the end the ultrasound probe touches the palette's touch probe lightly."
    if part.touches:
        return (f"The side of the {part.name} touches the palette's touch probe lightly, then the wrist cameras look at "
                "its tip.")
    return "The palette's camera looks at its tip, so it touches nothing, the touch probe included."


def started(result: CalibrateResult, plan: CalibrationPlan, fitted_tool: str | None, *, was_down: bool = False) -> CalibrateResult:
    """What the started parts do and ask of the people around the arm; a start that was refused keeps its own words.
    `was_down`: the drawing software did not run when they asked, and the kiosk went on to say it still did not."""
    update: dict[str, object] = {"action": "calibrate", "fitted_tool": fitted_tool,
                                 "skipped_steps": [part.part for part in plan.left]}
    if not result.ok:
        return result.model_copy(update={**update, "spoken": result.spoken or result.message})
    how = next((_how(part) for part in plan.parts if part.part == "tool"), "")
    spoken = " ".join(filter(None, (
        f"I started calibrating {named(plan.parts)}, so stay clear of the arm.",
        f"It takes about {minutes(plan.parts)} minutes. Keep the palette still and uncovered.",
        how,
        "It started the drawing software too." if was_down else "",
        f"Why: {_lines(plan.parts)}" if any(part.state == "due" for part in plan.parts) else "",
        f"Left as they are: {_lines(plan.left)}" if plan.left else "")))
    return result.model_copy(update={**update, "spoken": spoken, "message": spoken,
                                     "ran_steps": [part.part for part in plan.parts]})


def _pens_plan(what: CalibrateWhat, resume_from: str | None) -> CalibrationPlan | None:
    """A tattoo pen's dips rest on its own chain of steps, so all of it, one step of it, or what of it is out of date."""
    if resume_from or what == "everything":
        return CalibrationPlan(resume_from=resume_from, chain=True)
    return CalibrationPlan() if what == "due" else None


def _moved_camera_first(parts: list[CalibrationPart], run: list[CalibrationPart]) -> list[CalibrationPart]:
    """`run`, with the overhead camera ahead of a tool that has to find the touch probe if that camera has moved. On
    2026-12-28 it had turned on its mount, and the marker felt for the probe 5 cm from where it stood."""
    tool = next((part for part in run if part.touches), None)
    if tool is None or any(part.part == "overhead" for part in run):
        return run
    return [part.model_copy(update={"why": f"{part.why}, and the {tool.name} finds the palette's touch probe by it"})
            for part in parts if part.part == "overhead" and part.moved] + run


def _choose(parts: list[CalibrationPart], what: CalibrateWhat) -> CalibrationPlan | CalibrateResult:
    if what == "due":
        run = [part for part in parts if part.state == "due"]
        if not run:
            return overview(parts, "calibrate")
    else:
        asked = [part for part in parts if part.part in ASKED[what]]
        run = [part for part in asked if part.state != "blocked"]
        if not run:
            return _answer("refused", f"I cannot measure {named(asked)} now: {asked[0].why}. The last calibration is "
                           "kept.", ok=False, code=3)
    run = _moved_camera_first(parts, run)
    ran = {part.part for part in run}
    return CalibrationPlan(parts=run, left=[part for part in parts if part.part not in ran])


def plan(backend: RobotBackend, action: CalibrateAction, what: CalibrateWhat,
         resume_from: str | None) -> CalibrationPlan | CalibrateResult:
    """What a request runs, or the answer when it runs nothing."""
    state: LiveState = backend.live_state()
    if action == "calibrate" and (refused := calibration_refusal(state)) is not None:
        return refused
    if state.fitted_tool_kind == "rotary_pen":
        if action == "calibrate" and (pens := _pens_plan(what, resume_from)) is not None:
            return pens
    elif resume_from == "station":   # the touch probe's own step, by its name in a pen's chain
        what = "tool"
    elif resume_from is not None:
        return pen_step_refusal(state, resume_from)
    parts, why = backend.calibration_parts()
    if why is not None:
        said = "I could not check which calibrations are due."
        return _answer("failed", said, ok=False, action=action, code=5).model_copy(update={"message": f"{said} {why}"})
    return overview(parts, "check", _under_way(state)) if action == "check" else _choose(parts, what)


class LastRefusal:
    """The last start the rig refused, which leaves no run for `explain_fault` to read. "What is wrong with the camera?"
    was answered with the drawing software being down, which had not stopped it."""

    KEPT_S = 900.0

    def __init__(self) -> None:
        self._said: tuple[float, str] | None = None

    def note(self, result: CalibrateResult) -> CalibrateResult:
        self._said = None if result.ok else (time.monotonic(), result.spoken or result.message)
        return result

    def explained(self) -> CalibrateResult | None:
        if self._said is None or time.monotonic() - self._said[0] > self.KEPT_S:
            return None
        return _answer("explained", self._said[1], action="explain_fault")


def run(backend: RobotBackend, chosen: CalibrationPlan) -> CalibrateResult:
    if chosen.parts:
        was_down = not backend.live_state().arm.stack_up
        result = backend.execute_calibrate(parts=[part.part for part in chosen.parts])
        after = backend.live_state()
        return started(result, chosen, after.fitted_tool, was_down=was_down and after.arm.stack_up)
    if chosen.chain:
        return backend.execute_calibrate(resume_from=chosen.resume_from)
    return backend.calibrate_stale()

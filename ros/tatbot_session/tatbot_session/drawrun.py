"""A draw run's steps around ArmExecutor, shared by the session node and any other driver of the executor (its ports,
tatbot_session.ports): check the program, build an arm's executor and its collision guard, draw and name the
outcome, and write the page and the drawn lines into the run. No ROS.
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

from tatbot_contracts import ros_drawn as drawn

from tatbot_session import geometry, hold_record
from tatbot_session.executor import ArmExecutor, Cancelled, Landed
from tatbot_session.executor_common import PlanSlowdowns
from tatbot_session.ledger import Ledger
from tatbot_session.ports import Event


def check_program(program: dict, stack: dict, arms: list[str]) -> str | None:
    """A program fit to execute on `arms` within the stack's page (ValueError otherwise)."""
    from tatbot_contracts.ros_program import validate_for_execution

    validate_for_execution(program)
    if arms != [program['arm']]:
        raise ValueError(f"the program was prepared for the {program['arm']} arm")
    off = geometry.off_print(program, stack["page"])
    if off:
        raise ValueError(off)
    return None


def fixed_page(stack: dict, arm: str):
    """page.source fixed: (base_from_page, info) from stack.yaml page.fixed.<arm>."""
    from tatbot_description import names

    fixed = stack["page"]["fixed"][arm]
    return geometry.rpy_matrix(fixed["xyz"], fixed.get("rpy", [0, 0, 0])), {
        "source": "fixed", "pattern_id": names.fixed_pattern_id(arm)}


def build_executor(stack: dict, arm: str, *, io, node, clock, sensing, machine, repo, motion,
                   planner=None, surface_source=None, wrist=None) -> ArmExecutor:
    """The arm's executor on the kinematics the description gives (config/workspace.yaml's tool and offsets)."""
    from tatbot_description import robot_description
    from tatbot_motion import Kinematics

    kin = Kinematics(robot_description(repo, arms=(arm,)), arm)
    ex = ArmExecutor(node, io, kin, motion, stack, repo, clock=clock, sensing=sensing, planner=planner,
                     surface_source=surface_source, wrist=wrist)
    ex.machine = machine
    return ex


def wire_guard(repo, stack: dict, motion: dict, ios: dict):
    """The collision guard (tatbot_motion.collision.Guard.from_stack) on the arm's io: each goal's way is checked
    against the arm folding onto itself. (guard or None, a line for the log)."""
    from tatbot_motion.collision import Guard

    guard, text = Guard.from_stack(repo, stack, motion)
    if guard is None:
        return None, text
    for io in ios.values():
        io.clearance = guard.refusal
    return guard, text


def draw(ex: ArmExecutor, program: dict, ledger, *, from_op: str, touch: bool, on_error=None) -> str:
    """The arm's draw and its outcome: complete, landed (why), not landed (why: a landing refused holds the arm over
    the skin), cancelled or error: what. An error is the arm's event, and its traceback goes to `on_error`."""
    try:
        return ex.draw(program, ledger, from_op=from_op, touch=touch)
    except Landed as exc:
        return f"{'landed' if ex.io.flag('landed') else 'not landed, held'} ({exc})"
    except Cancelled:
        return "cancelled"
    except Exception as exc:
        ex.node.event(Event.KIND_ERROR, arm=ex.arm, text=str(exc))
        if on_error is not None:
            on_error(traceback.format_exc())
        return f"error: {exc}"


def console(run_dir, line: str) -> None:
    """A line in the run's console.log, as the session's events are."""
    with open(Path(run_dir) / "console.log", "a", encoding="utf-8") as stream:
        stream.write(f"{time.strftime('%H:%M:%S')} {line}\n")


def _safe_list(obj, attr: str) -> list:
    raw = getattr(obj, attr, ())
    if raw is None or isinstance(raw, (str, bytes, dict)):
        return []
    try:
        return list(raw)
    except TypeError:
        return []


def release_arms(execs) -> list[SimpleNamespace]:
    """End a goal on each of its arms (end_goal) and return what its run records of each from this goal: the arm,
    its plan slow-downs and its go_ready postures, taken before that arm's end_goal. end_goal frees the arm, and a
    next goal's begin_goal then starts fresh ones: record_plan_slowdowns, record_ready_posture, record_wrist_decode,
    record_wrist_depth and record_wrist_gauge_skin read these."""
    goal = []
    for ex in execs:
        try:
            goal.append(SimpleNamespace(arm=ex.arm, plan_slowdowns=ex.plan_slowdowns.snapshot(),
                                        ready_postures=list(getattr(ex, "ready_postures", ())),
                                        wrist_decodes=list(getattr(ex, "wrist_decodes", ())),
                                        wrist_depth_reads=list(getattr(ex, "wrist_depth_reads", ())),
                                        wrist_gauge_skin=list(getattr(ex, "wrist_gauge_skin", ())),
                                        wrist_exposure=_safe_list(ex, "wrist_exposure")))
        finally:   # the arm is released whatever the snapshot did
            ex.end_goal()
            ex.pipeline_trace = ex.io.pipeline_trace = None
    return goal


def record_plan_slowdowns(run, execs) -> str:
    """The planner's slow-downs over this goal's plans, every arm's counted together (a diagnostic that gates
    nothing): run.jsonl's `plan_slowdowns` row, meta.json's `plan_slowdowns` (a resumed run's last attempt) and a
    console line. Returns the line."""
    slowed = PlanSlowdowns.combined(ex.plan_slowdowns.summary() for ex in execs)
    run.event("plan_slowdowns", **slowed)
    run.update(plan_slowdowns=slowed)
    line = "plan slow-downs (diagnostic): " + PlanSlowdowns.words(slowed)
    console(run.dir, line)
    return line


def record_ready_posture(run, execs) -> str | None:
    """One-line tail summary of each arm's go_ready posture(s) in this goal, appended to console.log and
    run.jsonl so end-of-console readers see the reached joint branch and elbow height."""
    parts = [f"{ex.arm} {entry}" for ex in execs for entry in getattr(ex, "ready_postures", ())]
    if not parts:
        return None
    line = "ready posture: " + "; ".join(parts)
    run.event("ready_posture", entries=parts)
    console(run.dir, line)
    return line


def record_wrist_decode(run, execs) -> str | None:
    """One-line tail summary of this goal's wrist sticker decodes, every arm's counted together (a diagnostic that
    gates nothing; track.decode_summary): console.log and run.jsonl's `wrist_decode` row. None, and nothing written,
    when no constellation reading decoded a frame."""
    from tatbot_session import track

    decodes = [d for ex in execs for d in getattr(ex, "wrist_decodes", ())]
    line = track.decode_summary(decodes)
    if line is None:
        return None
    run.event("wrist_decode", **track.decode_stats(decodes))
    console(run.dir, line)
    return line


def record_wrist_depth(run, execs) -> str | None:
    """One-line tail summary of this goal's depth-only skin reads, every arm's together (a diagnostic that gates
    nothing; track.depth_summary): console.log and run.jsonl's `wrist_depth` row. None, and nothing written, when
    the goal took none."""
    from tatbot_session import track

    reads = [r for ex in execs for r in getattr(ex, "wrist_depth_reads", ())]
    line = track.depth_summary(reads)
    if line is None:
        return None
    run.event("wrist_depth", n=len(reads), read_s=[round(r["read_s"], 4) for r in reads])
    console(run.dir, line)
    return line


def record_wrist_gauge_skin(run, execs) -> list[str]:
    """One concise diagnostic console line per set-up summarizing its gauge holds' saturated and missing-depth skin
    shares (gates nothing; gauge.skin_summary_lines), plus run.jsonl's `wrist_gauge_skin` row. Empty list, and
    nothing written, when the goal recorded no gauge skin shares."""
    from tatbot_session import gauge

    entries = [r for ex in execs for r in getattr(ex, "wrist_gauge_skin", ())]
    setups = gauge.skin_stats(entries)
    if not setups:
        return []
    lines = gauge.skin_summary_lines(entries)
    run.event("wrist_gauge_skin", setups=setups)
    for line in lines:
        console(run.dir, line)
    return lines


def record_wrist_exposure(run, execs) -> str | None:
    """One concise diagnostic console line summarizing applied wrist AE ROI/limits and observed sensor gain/exposure
    (gates nothing; inspect.exposure_summary), plus run.jsonl's `wrist_exposure` row. None when absent."""
    from tatbot_session import inspect as ins

    entries = [r for ex in execs for r in _safe_list(ex, "wrist_exposure")]
    stats = ins.exposure_stats(entries)
    if not stats:
        return None
    line = ins.exposure_summary(entries)
    if line is None:
        return None
    run.event("wrist_exposure", **stats)
    console(run.dir, line)
    return line


def write_page_and_drawn(run_dir, ex: ArmExecutor, program: dict | None, multi: bool, *, terminal_aborts=None) -> None:
    """page[-<arm>].json, and drawn[-<arm>].svg, passes[-<arm>].json and dose[-<arm>].json from the ledger's
    measured lines across every attempt."""
    hold_record.after_retract(ex)   # also keep a stop whose recovery itself failed
    tag = f"-{ex.arm}" if multi else ""
    (run_dir / f"page{tag}.json").write_text(json.dumps(ex.page_record, indent=1) + "\n")
    ledger = Ledger(run_dir / "ledger.jsonl") if program is not None else None
    if ledger is not None and ex._aborted_pages:
        lines, ex._aborted_pages = ex._aborted_pages, []
        if terminal_aborts is None:
            ledger.flush_aborts(lines)
        else:
            terminal_aborts.append((ledger, lines))
    rows = ledger.rows() if ledger is not None else []
    if program is not None:
        ex.drawn = drawn.from_rows(rows, ex.arm)
    if program is not None and ex.drawn:
        page = ex.stack["page"]
        drawn.write(run_dir / f"drawn{tag}.svg", program, ex.drawn, size_m=page["size_m"], clear_m=page["clear_m"])
        write_passes(run_dir / f"passes{tag}.json", ex, program)
        write_dose(run_dir / f"dose{tag}.json", ex, program, rows)


def write_passes(path, ex: ArmExecutor, program: dict) -> None:
    """How often the pen passed over each spot of the skin, planned and drawn (tatbot_ink.passes) at the marks the
    program was prepared with, and a line of it. Tracking only: a failure to count is a line, never the run's error."""
    try:
        from tatbot_ink import passes

        record = {"planned": passes.summary(passes.program_lines(program)),
                  "drawn": passes.summary(passes.drawn_lines(program, ex.drawn)), "marks": passes.marks(program)}
        path.write_text(json.dumps(record, indent=1) + "\n")
        text = f"passes over the skin at {passes.at_marks(program)} marks: " + ", ".join(
            f"{name} max {record[name]['max']}, p95 {record[name]['p95']}, {record[name]['mm2_at_least']['3']:.0f} mm2 at 3+"
            for name in ("planned", "drawn")) + f" ({path.name})"
    except Exception as exc:
        text = f"passes: not counted ({exc})"
    ex.node.event(Event.KIND_PAGE, arm=ex.arm, text=text)


def write_dose(path, ex: ArmExecutor, program: dict, rows) -> None:
    """The needle pokes the run laid along each finished stroke, from when its measured tip passed each part of it,
    beside those its commanded arc gives (tatbot_ink.dose.drawn), and a line of it. Tracking only, as write_passes;
    a ledger whose goals recorded no sample times writes nothing."""
    try:
        from tatbot_ink import dose

        record = dose.drawn(program, ex.motion, drawn.timed_from_rows(rows, ex.arm))
        if record is None:
            return
        path.write_text(json.dumps(record, indent=1) + "\n")
        text = f"{dose.drawn_headline(record)} ({path.name})"
    except Exception as exc:
        text = f"dose drawn: not counted ({exc})"
    ex.node.event(Event.KIND_PAGE, arm=ex.arm, text=text)

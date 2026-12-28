"""`ros2 run tatbot_session client <verb> ...`: what `tatbot ros draw|touch|decide|status` run on the arm node.

    client draw PROGRAM [--from-op ID] [--run-id ID]     # PROGRAM may be '' with --run-id
    client touch                                         # set up the page and return its plane
    client jog --joint N --delta D [--speed RAD_S]       # one joint from its measured position
    client inspect [--run ID] [--frames N] [--poses N] [--closeup|--no-closeup]   # photograph a finished drawing with the wrist D405
    client views --out DIR [--points='X,Y;...'] [--overhead] [--no-wrist]
    client decide continue|land|skip|redraw
    client land [--run ID] [--logs DIR] [--speed RAD_S]
    client wake                                          # wake a landed arm back from idle
    client cancel                                        # every draw/touch goal; the arm holds
    client status [--json]

Events print as they arrive; decisions go through `client decide` from another shell. Exit 0 when the
goal succeeded, 1 otherwise. With a keypad in stack.yaml, a draw that lands for a cartridge swap waits for its
enter (Fn+Enter), the new cartridge in the mount, and exits EXIT_SWAPPED with the swap written beside PROGRAM
(<stem>.swap.json): a cartridge nothing measured is not drawn with, so `tatbot ros draw` records the fit, calibrates the
swap and resumes the run. Ctrl-C there leaves the run to resume by hand. A cancelled draw, by Ctrl-C before then or
`client cancel`, does not wait: it too is resumed by hand.

Ctrl-C, SIGTERM and SIGHUP (a dropped ssh) during a draw or touch cancel its goal and wait for the arm to
hold. rclpy's own SIGINT handler is off: it shut the context down before the cancel could be sent, so the
goal kept drawing. Every wait wakes at least every WAKE_S (`_spin`), or the handler would run only when a
callback arrived: a page touch sends none between its trips, and a SIGTERM 25 s into one was still unhandled
60 s later (2026-10-04).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import queue
import signal
import sys
import time
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from tatbot_description import names
from tatbot_interfaces.action import Draw, Land, Touch
from tatbot_interfaces.msg import Event, SafetyState
from tatbot_interfaces.srv import Decide

from tatbot_session import config, geometry, rules
from tatbot_session import ledger as ledger_mod
from tatbot_session.arm import LATCH_TEXT

PHASES = {v: k[6:].lower() for k, v in vars(Draw.Feedback).items() if k.startswith("PHASE_")}
DECISIONS = {"continue": Decide.Request.CONTINUE, "land": Decide.Request.LAND, "skip": Decide.Request.SKIP,
             "redraw": Decide.Request.REDRAW}
WAKE_S = 0.2   # the longest a signal waits for its handler
EXIT_SWAPPED = 10   # a draw stopped at a cartridge swap whose new cartridge is in (tatbot_cli.tatbot_ros.DRAW_SWAPPED)


def _print_event(msg: Event) -> None:
    print(f"{time.strftime('%H:%M:%S')} [{msg.arm or '-'}] {msg.kind} {msg.op_id} {msg.text}".rstrip(), flush=True)


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def _spin(node: Node, future, timeout_sec: float | None = None) -> None:
    """rclpy.spin_until_future_complete, waking every WAKE_S. A signal handler runs only once rclpy's wait
    returns, and without a timeout that wait returns only for a callback."""
    end = None if timeout_sec is None else time.monotonic() + timeout_sec
    while not future.done():
        left = WAKE_S if end is None else min(WAKE_S, end - time.monotonic())
        if left <= 0:
            return
        rclpy.spin_once(node, timeout_sec=left)


def _cancel(node: Node, name: str, sent, result_future) -> None:
    """Cancel a sent goal and wait for its result: the executor stops at its next check and the arm holds.
    Further interrupts are ignored until then, so a second Ctrl-C cannot abandon a half-sent cancel."""
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    print(f"{name}: cancelling; the arm holds", file=sys.stderr, flush=True)
    if not sent.done():
        _spin(node, sent, 5.0)
    handle = sent.result() if sent.done() else None
    if handle is None or not handle.accepted:
        print(f"{name}: no accepted goal to cancel", file=sys.stderr)
        return
    cancel = handle.cancel_goal_async()
    _spin(node, cancel, 5.0)
    if not cancel.done() or not cancel.result().goals_canceling:
        print(f"{name}: the cancel was not accepted; run `client cancel` or `client land`", file=sys.stderr)
        return
    result_future = result_future or handle.get_result_async()
    _spin(node, result_future, 30.0)
    if not result_future.done():
        print(f"{name}: cancel accepted but the goal has not ended after 30 s", file=sys.stderr)


def _rejection(node: Node, goal) -> str:
    """Why the session rejected a Draw or Touch goal, which a rejection does not say: the landed arms of the goal
    as /tatbot/safety reports them (every arm for a Draw that names none), else a busy or unknown arm."""
    wanted = [arm for arm in (list(getattr(goal, "arms", [])) or [getattr(goal, "arm", "")]) if arm]
    states: dict[str, SafetyState] = {}
    sub = node.create_subscription(SafetyState, names.SAFETY_TOPIC, lambda m: states.__setitem__(m.arm, m), 10)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not (wanted and all(arm in states for arm in wanted)):
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_subscription(sub)
    landed = [arm for arm, s in sorted(states.items()) if s.landed and (not wanted or arm in wanted)]
    return "; ".join(rules.landed_refusal(arm) for arm in landed) or "the arm is busy or unknown"


def _run_goal(node: Node, action_type, name: str, goal, on_feedback=None) -> tuple[bool, object, bool]:
    """Send a goal and wait for it: (succeeded, its result or None, cancelled). Cancelled is a goal stopped on purpose,
    by an interrupt here or a cancel from anywhere; nothing that waits for the operator may follow it, since an
    interrupt leaves every further signal ignored (`_cancel`). A draw interrupted while it landed for a cartridge swap
    used to go on to wait for the keypad, where only a kill ended it."""
    client = ActionClient(node, action_type, name)
    if not client.wait_for_server(timeout_sec=10.0):
        print(f"{name}: no server (is the stack up?)", file=sys.stderr)
        return False, None, False
    sent, result_future, interrupted = client.send_goal_async(goal, feedback_callback=on_feedback), None, False
    try:
        _spin(node, sent)
        handle = sent.result()
        if not handle.accepted:
            print(f"{name}: goal rejected: {_rejection(node, goal)}", file=sys.stderr)
            return False, None, False
        result_future = handle.get_result_async()
        _spin(node, result_future)
    except KeyboardInterrupt:
        interrupted = True
        _cancel(node, name, sent, result_future)
        if result_future is None or not result_future.done():
            return False, None, True
    response = result_future.result()
    status = GoalStatus.STATUS_UNKNOWN if response is None else response.status
    return (status == GoalStatus.STATUS_SUCCEEDED, response.result if response else None,
            interrupted or status == GoalStatus.STATUS_CANCELED)


def _cancel_all(node: Node, args) -> int:
    """Cancel every draw and touch goal on the session, whoever sent it (a zero goal id and stamp)."""
    from action_msgs.srv import CancelGoal

    canceling = 0
    for name in (names.DRAW_ACTION, names.TOUCH_ACTION):
        srv = node.create_client(CancelGoal, f"{name}/_action/cancel_goal")
        if not srv.wait_for_service(timeout_sec=5.0):
            print(json.dumps({"ok": False, "message": f"{name}: no server (is the stack up?)"}))
            return 1
        future = srv.call_async(CancelGoal.Request())
        _spin(node, future, 5.0)
        if not future.done():
            print(json.dumps({"ok": False, "message": f"{name}: no answer to the cancel"}))
            return 1
        canceling += len(future.result().goals_canceling)
    print(json.dumps({"ok": True, "canceling": canceling,
                      "message": f"{canceling} goal(s) cancelling; the arm holds" if canceling else "no goal running"}))
    return 0


def _draw(node: Node, args) -> int:
    program = Path(args.program).read_text() if args.program else ""
    goal = Draw.Goal(program_json=program, arms=[args.arm] if args.arm else [], from_op=args.from_op,
                     run_id=args.run_id)
    last = {}

    def feedback(msg):
        fb = msg.feedback
        key = (fb.arm, fb.op_id, fb.phase)
        if key != last.get("key"):
            last["key"] = key
            print(f"{time.strftime('%H:%M:%S')} [{fb.arm}] {fb.index + 1}/{fb.total} {fb.op_id} "
                  f"{PHASES.get(fb.phase, fb.phase)}", flush=True)

    ok, result, cancelled = _run_goal(node, Draw, names.DRAW_ACTION, goal, feedback)
    if result is not None:
        if ok:
            arm = args.arm or "-"
            skipped = f", {result.skipped} skipped" if result.skipped else ""
            print(f"{time.strftime('%H:%M:%S')} [{arm}] drawing complete ({result.done} ops done{skipped})",
                  flush=True)
        print(json.dumps({"ok": ok, "done": result.done, "skipped": result.skipped,
                          "uncertain": list(result.uncertain), "run_id": result.run_id, "run_dir": result.run_dir,
                          "message": result.message}), flush=True)
    swap = None if ok or cancelled or result is None else _swap(result.run_dir)
    if swap is None:
        return 0 if ok else 1
    by_hand = (f"tatbot ros cartridge fit {swap['tool']}, tatbot ros calib cartridge, then tatbot ros draw <program> "
               f"--resume {result.run_id}")
    print(f"{time.strftime('%H:%M:%S')} [{swap['arm']}] cartridge swap {swap['op']} ({swap['resource_id']}): fit the "
          f"{swap['tool']}, then press Fn+Enter on the station keyboard (Ctrl-C leaves it to: {by_hand})", flush=True)
    if not _enter(node, swap["arm"]):
        return 1
    swap["run_id"] = result.run_id
    if args.program:
        Path(args.program).with_suffix(".swap.json").write_text(json.dumps(swap) + "\n")
    print(json.dumps({"swapped": swap, "next": by_hand}), flush=True)
    return EXIT_SWAPPED


def _swap(run_dir: str) -> dict | None:
    """The cartridge swap the run stopped at, when the keypad can answer it: its next op a tool change to a cartridge
    fitted by hand left `sent` (the arm landed for it) while stack.yaml runs a keypad, which serves the arm the stack
    drives, the program's. A rinse left `sent` is no swap: something cut it short and a resume rinses again (the
    executor's `_rinses`). A controller trip in the rinse cup once asked for the very cartridge in the mount and held
    the arm there for the keypad (2026-11-21). {arm, op, resource_id, tool}; else None."""
    keypad = config.load_stack().get("keypad") or {}
    run = Path(run_dir or "")
    if not keypad.get("port") or not (run / "program.json").is_file():
        return None
    program = json.loads((run / "program.json").read_text())
    arm, ops, rows = program["arm"], program["ops"], ledger_mod.read(run / "ledger.jsonl")
    index = ledger_mod.next_index(ops, rows, arm)
    if index is None or ops[index]["op"] != "tool_change" or ledger_mod.op_status(rows, arm, ops[index]["id"]) != "sent":
        return None
    op = ops[index]
    resource = next(r for r in program["resources"] if r["id"] == op["resource_id"])
    if (resource.get("activation") or {}).get("method") == "rinse":
        return None
    return {"arm": arm, "op": op["id"], "resource_id": op["resource_id"], "tool": resource["tool"]["id"]}


def _enter(node: Node, arm: str) -> bool:
    """Wait for the keypad's enter (Fn+Enter) for this arm; False on Ctrl-C."""
    from std_msgs.msg import String

    keys: queue.Queue = queue.Queue()
    sub = node.create_subscription(String, names.keys_topic(arm), lambda msg: keys.put(msg.data), 10)
    try:
        while True:
            rclpy.spin_once(node, timeout_sec=0.2)
            while not keys.empty():
                if keys.get() == "enter":
                    return True
    except KeyboardInterrupt:
        return False
    finally:
        node.destroy_subscription(sub)


def _touch_goal(args) -> Touch.Goal:
    """Page set-up, or with --start a single touch or move along --direction (--probe uses the station probe)."""
    if args.start is None:
        return Touch.Goal(mode=Touch.Goal.MODE_PAGE, arm=args.arm)
    guard = Touch.Goal.GUARD_PROBE if args.probe else (0 if args.move else Touch.Goal.GUARD_TIP_LAG)
    goal = Touch.Goal(mode=Touch.Goal.MODE_MOVE if args.move else Touch.Goal.MODE_SINGLE, arm=args.arm,
                      max_travel_m=args.max_travel, speed_m_s=args.speed, prior_distance_m=args.prior, guard=guard)
    goal.start_pose.header.frame_id = f"{args.arm}/base_link"
    p = goal.start_pose.pose.position
    p.x, p.y, p.z = args.start
    o = goal.start_pose.pose.orientation   # zero: the session keeps the tool's measured orientation
    o.x, o.y, o.z, o.w = (0.0, 0.0, 0.0, 0.0) if args.rpy is None else geometry.matrix_quat(
        geometry.rpy_matrix((0.0, 0.0, 0.0), args.rpy))
    goal.direction.x, goal.direction.y, goal.direction.z = args.direction
    return goal


def _touch(node: Node, args) -> int:
    ok, result, _ = _run_goal(node, Touch, names.TOUCH_ACTION, _touch_goal(args))
    if result is not None:
        print(json.dumps({"ok": ok, "tripped": result.tripped, "plane": list(result.plane),
                          "contacts": [[p.pose.position.x, p.pose.position.y, p.pose.position.z]
                                       for p in result.contact_poses],
                          "run_dir": result.run_dir, "message": result.message}))
    return 0 if ok else 1


def _run_name_ns(name: str) -> int:
    """UTC epoch nanoseconds from a run directory's `YYYYMMDDTHHMMSSZ` prefix, or 0 if unparseable."""
    from datetime import datetime, timezone

    try:
        dt = datetime.strptime(name.partition("-")[0], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        return int(dt.timestamp()) * 1_000_000_000
    except ValueError:
        return 0


def _run_recency_ns(run: Path) -> int:
    """Newest activity timestamp (ns) for `run`: max of `page.json`, `ledger.jsonl`, and `run.jsonl` mtimes
    and the UTC timestamp prefix of `run.name`. Excludes `meta.json` and the directory mtime, which startup
    log pruning rewrites on old runs."""
    best = _run_name_ns(run.name)
    for name in ("page.json", "ledger.jsonl", "run.jsonl"):
        try:
            best = max(best, (run / name).stat().st_mtime_ns)
        except OSError:
            continue
    return best


def _meta_running_reason(run: Path) -> str | None:
    """Reason `run`'s `page.json` cannot be trusted because `meta.json` is unreadable, malformed, or still
    `status == "running"` (e.g. a crashed resumed attempt whose `page.json` is from an earlier attempt),
    or None when `meta.json` is absent or records a closed run."""
    meta_path = run / "meta.json"
    try:
        raw = meta_path.read_text()
    except FileNotFoundError:
        return None
    except OSError as err:
        return f"{run.name}: unreadable meta.json ({err})"
    try:
        meta = json.loads(raw)
    except json.JSONDecodeError as err:
        return f"{run.name}: corrupt meta.json ({err})"
    if not isinstance(meta, dict):
        return f"{run.name}: invalid meta.json"
    if meta.get("status") == "running":
        return f"{run.name}: run is still marked running (page.json may be stale)"
    return None


def _usable_land_page(page):
    """Return finite rigid 4x4 SE(3) `used` matrix from a parsed `page.json` dict, or None if missing/unusable."""
    import numpy as np

    if not isinstance(page, dict) or page.get("used") is None:
        return None
    try:
        used = np.asarray(page["used"], dtype=float)
    except (TypeError, ValueError):
        return None
    if used.shape != (4, 4) or not bool(np.all(np.isfinite(used))):
        return None
    rot = used[:3, :3]
    if not (np.allclose(used[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6)
            and np.allclose(rot.T @ rot, np.eye(3), atol=1e-3)
            and abs(float(np.linalg.det(rot)) - 1.0) <= 1e-3):
        return None
    return used


def _land_skin(page: dict, used):
    """Build curved `PageSurface` from `page.json`, rejecting non-dict `surface` values."""
    from tatbot_session import curved

    surface = page.get("surface")
    if surface is not None and not isinstance(surface, dict):
        raise TypeError("page.json surface must be an object or null")
    return curved.page_skin(page, used)


def _latest_land_run(logs: Path) -> Path | None:
    """Most recently active ros-draw/ros-touch run directory under `logs` (activity recency ns, then run id)."""
    from tatbot_session import views

    runs = [p for wf in views.WORKFLOWS for p in (logs / wf).glob("2*") if p.is_dir()]
    return sorted(runs, key=lambda p: (_run_recency_ns(p), p.name), reverse=True)[0] if runs else None


def _land_page(args) -> tuple[object | None, object | None, str | None]:
    """Resolve `(used, skin, error)` for `client land` from `--run` or the single most recent ros-draw/ros-touch
    run under `--logs`. When `--run` is omitted, a missing, incomplete, still-running, or malformed latest run
    returns `(None, None, None)` without falling back to older runs; an explicit `--run` that is missing,
    still-running, or unusable returns `(None, None, reason)`."""
    from tatbot_session import views

    logs = Path(getattr(args, "logs", "~/tatbot-logs")).expanduser()
    run_id = getattr(args, "run", "") or ""
    if run_id:
        try:
            run_dir = views.page_run(logs, run_id)
            if (meta_err := _meta_running_reason(run_dir)) is not None:
                return None, None, meta_err
            _, page = views.page_record(run_dir)
            if (used := _usable_land_page(page)) is None:
                return None, None, f"{run_id}: unusable page.json"
            return used, _land_skin(page, used), None
        except (OSError, KeyError, ValueError, TypeError, AttributeError, json.JSONDecodeError) as err:
            return None, None, str(err)
    latest = _latest_land_run(logs)
    if latest is None or not (latest / "page.json").is_file() or _meta_running_reason(latest) is not None:
        return None, None, None
    try:
        page = json.loads((latest / "page.json").read_text())
        if (used := _usable_land_page(page)) is None:
            return None, None, None
        return used, _land_skin(page, used), None
    except (OSError, KeyError, ValueError, TypeError, AttributeError, json.JSONDecodeError):
        return None, None, None


def _io_faulted(io) -> bool:
    """Whether `ArmIO` currently reports a hardware latch or controller error."""
    if getattr(io, "latched", False):
        return True
    if hasattr(io, "flag"):
        return bool(io.flag("controller_error"))
    val = (getattr(io, "safety", None) or {}).get("controller_error", 0.0)
    return bool(val) and not math.isnan(val) and val >= 0.5


def _land_delegate_now(io, goal_latest: dict[str, object] | None) -> bool:
    """Whether pre-land must delegate to hardware/session Land because an active goal or fault arrived."""
    return _has_active_goal(goal_latest) or _io_faulted(io)


def _land_load_plan(args, arm: str):
    """Load `(used, skin, motion, guard, error)` for guarded pre-land rest; missing page/guard gives `guard=None`."""
    from tatbot_motion import load_motion

    used, skin, page_err = _land_page(args)
    if page_err is not None or used is None:
        return used, skin, None, None, page_err
    motion = load_motion()
    guard = getattr(_inspect_self_gap(arm, motion), "guard", None)
    return used, skin, motion, guard, None


def _land_pre_rest_body(io, args, arm: str, *,
                        goal_latest: dict[str, object] | None = None) -> tuple[bool, bool, str | None]:
    """Core pre-land rest check and guarded move while `io`'s executor is spinning."""
    from types import SimpleNamespace

    import numpy as np
    from tatbot_description import robot_description
    from tatbot_motion import Kinematics

    kin = Kinematics(robot_description(None, arms=(arm,)), arm)
    q = io.measured()
    if not io.wait(lambda: bool(io.safety), timeout=2.0) or not io.safety:
        return True, False, None
    if _land_delegate_now(io, goal_latest):
        return True, False, None
    rest = np.array(kin.arm_model.rest, float)
    if float(np.max(np.abs(q - rest))) <= LAND_REST_TOL_RAD:
        return True, True, None
    used, skin, motion, guard, page_err = _land_load_plan(args, arm)
    if page_err is not None:
        return False, False, page_err
    if guard is None or _land_delegate_now(io, goal_latest):
        return True, False, None
    rest_args = SimpleNamespace(arm=arm, rest=True, speed=float(getattr(args, "speed", 0.3)))
    refused = _rest(io, kin, rest_args, guard=guard, used=used, skin=skin, motion=motion)
    if _io_faulted(io):
        return True, False, None
    if refused is not None:
        return False, False, refused
    off = float(np.max(np.abs(io.measured() - rest)))
    if off > LAND_REST_TOL_RAD:
        return False, False, f"pre-land rest move ended {off:.3f} rad from rest (> {LAND_REST_TOL_RAD} rad)"
    return True, True, None


def _land_pre_rest(node: Node, args, arm: str) -> tuple[bool, bool, str | None]:
    """Move an idle, unlatched arm cleanly to `rest` before hardware `Land` when it is not already within
    `LAND_REST_TOL_RAD` of `rest`, requiring both a loaded `Guard(..., check_tool=True)` and a usable page from
    `--run` or the latest run's `page.json`. Delegates with `clear_of_skin=False` when latched, controller-faulted,
    missing safety states, when a goal starts before motion, without a guard, or when the latest run has no usable
    page. Returns `(ok_to_land, clear_of_skin, error)`."""
    import threading

    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from sensor_msgs.msg import JointState

    from tatbot_session.arm import ArmIO

    subs: list = []
    executor = spinner = None
    added = False
    try:
        group = ReentrantCallbackGroup()
        io = ArmIO(node, arm, group)
        subs.append(node.create_subscription(JointState, names.JOINT_STATES_TOPIC, io.on_joint_state, 20, callback_group=group))
        goal_latest: dict[str, object] = {}
        subs.extend(_goal_status_subs(node, arm, goal_latest, callback_group=group))
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)
        added = True
        spinner = threading.Thread(target=executor.spin, daemon=True)
        spinner.start()
        return _land_pre_rest_body(io, args, arm, goal_latest=goal_latest)
    except Exception as err:
        return False, False, str(err) or type(err).__name__
    finally:
        if executor is not None:
            executor.shutdown(timeout_sec=1.0)
        if spinner is not None:
            spinner.join(timeout=2.0)
        if added and hasattr(executor, "remove_node"):
            with contextlib.suppress(Exception):
                executor.remove_node(node)
        if hasattr(node, "destroy_subscription"):
            for sub in subs:
                if sub is not None:
                    with contextlib.suppress(Exception):
                        node.destroy_subscription(sub)


def _land_refuse(arm: str, err: str) -> int:
    print(f"{time.strftime('%H:%M:%S')} [{arm}] land: refused ({err}); holding without hardware land",
          file=sys.stderr, flush=True)
    print(json.dumps({"ok": False, "landed": [False], "refused": err, "message": err}))
    return 1


def _land_prepare(node: Node, args, arm: str) -> tuple[bool, bool, str | None]:
    """Check active goals, in-cap marker, `/tatbot/safety`, and guarded pre-rest before hardware `Land`."""
    from tatbot_session import lease

    if _goal_running(node, arm):
        return True, False, None
    try:
        if (cap_why := lease.in_cap_refusal(arm)) is not None:
            return False, False, cap_why
    except Exception as err:
        return False, False, f"in-cap check failed: {err}"
    state = _safety(node, arm)
    if state is None:
        return False, False, f"no /tatbot/safety for the {arm} arm (is it in the stack?)"
    if state.landed:
        return True, True, None
    if state.latched or state.controller_error:
        return True, False, None
    ok_land, clear_of_skin, err = _land_pre_rest(node, args, arm)
    if not ok_land or not clear_of_skin:
        return ok_land, clear_of_skin, err
    post = _safety(node, arm)
    if post is None:
        return False, False, f"no /tatbot/safety for the {arm} arm after pre-land rest"
    return True, not (post.latched or post.controller_error), None


def _land(node: Node, args) -> int:
    arm = getattr(args, "arm", "") or "xarm"
    ok_land, clear_of_skin, err = _land_prepare(node, args, arm)
    if not ok_land:
        return _land_refuse(arm, err or "land refused")
    goal = Land.Goal(arms=[arm] if getattr(args, "arm", "") else [], clear_of_skin=clear_of_skin)
    ok, result, _ = _run_goal(node, Land, names.LAND_ACTION, goal)
    if result is not None:
        print(json.dumps({"ok": ok, "landed": list(result.landed), "message": result.message}))
    return 0 if ok and result is not None and all(result.landed) else 1


CONTROLLER_MANAGER = "/controller_manager"
WAKE_TIMEOUT_S = 10.0


def _safety(node: Node, arm: str, timeout_s: float = 2.0) -> SafetyState | None:
    """The arm's latest /tatbot/safety, or None within timeout_s."""
    got: list = []
    sub = node.create_subscription(SafetyState, names.SAFETY_TOPIC,
                                   lambda m: got.append(m) if m.arm == arm else None, 10)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and not got:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_subscription(sub)
    return got[-1] if got else None


def _call(node: Node, srv_type, name: str, request, timeout_s: float = WAKE_TIMEOUT_S):
    client = node.create_client(srv_type, name)
    try:
        if not client.wait_for_service(timeout_sec=timeout_s):
            raise RuntimeError(f"{name}: no service (is the stack up?)")
        future = client.call_async(request)
        _spin(node, future, timeout_s)
        if not future.done() or future.result() is None:
            raise RuntimeError(f"{name}: no answer within {timeout_s:g} s")
        return future.result()
    finally:
        node.destroy_client(client)


def _switch(node: Node, *, activate=(), deactivate=()) -> None:
    from controller_manager_msgs.srv import SwitchController

    req = SwitchController.Request(activate_controllers=list(activate), deactivate_controllers=list(deactivate),
                                   strictness=SwitchController.Request.STRICT)
    if not _call(node, SwitchController, f"{CONTROLLER_MANAGER}/switch_controller", req).ok:
        raise RuntimeError(f"switch_controller refused (activate {list(activate)}, deactivate {list(deactivate)})")


def _hardware(node: Node, arm: str, state_id: int, label: str) -> None:
    from controller_manager_msgs.srv import SetHardwareComponentState
    from lifecycle_msgs.msg import State

    req = SetHardwareComponentState.Request(name=names.hardware_name(arm), target_state=State(id=state_id, label=label))
    if not _call(node, SetHardwareComponentState, f"{CONTROLLER_MANAGER}/set_hardware_component_state", req).ok:
        raise RuntimeError(f"{names.hardware_name(arm)} did not go {label}")


def _wake(node: Node, args) -> int:
    """A landed arm taken back without restarting the stack: its two controllers off, its hardware alone cycled inactive and
    active (the driver re-enters control at the rest it measures and holds it, as at the stack's start), its
    controllers on again, the trajectory controller starting from the measured pose. An arm that has not
    landed is left as it is; a stack that cannot find the arm, or one whose cycle fails, exits 1."""
    from lifecycle_msgs.msg import State

    arm = args.arm
    state = _safety(node, arm)
    if state is None:
        print(json.dumps({"ok": False, "arm": arm, "message": f"no /tatbot/safety for the {arm} arm (is it in the stack?)"}))
        return 1
    if not state.landed:
        print(json.dumps({"ok": True, "arm": arm, "woken": False, "message": f"{arm}: not landed; left as it is"}))
        return 0
    controllers = [names.arm_controller(arm), names.safety_controller(arm)]
    try:
        _switch(node, deactivate=controllers)
        try:
            _hardware(node, arm, State.PRIMARY_STATE_INACTIVE, "inactive")
            _hardware(node, arm, State.PRIMARY_STATE_ACTIVE, "active")
        finally:
            _switch(node, activate=controllers)   # a failed cycle leaves the arm landed, its controllers back
    except RuntimeError as error:
        print(json.dumps({"ok": False, "arm": arm, "message": str(error)}))
        return 1
    deadline = time.monotonic() + WAKE_TIMEOUT_S
    while time.monotonic() < deadline:
        state = _safety(node, arm, 1.0)
        if state is not None and not state.landed:
            ok = not state.latched and state.estop_ok and not state.controller_error
            print(json.dumps({"ok": ok, "arm": arm, "woken": True, "latched": state.latched,
                              "message": f"{arm}: awake, holding its rest" if ok else
                              f"{arm}: awake but held ({LATCH_TEXT.get(state.latch_reason, state.latch_reason)})"}))
            return 0 if ok else 1
    print(json.dumps({"ok": False, "arm": arm, "message": f"{arm}: still reports landed after the cycle"}))
    return 1


def _goal_status_topics(arm: str) -> tuple[str, ...]:
    return (
        f"{names.follow_joint_trajectory(arm)}/_action/status",
        f"{names.DRAW_ACTION}/_action/status",
        f"{names.TOUCH_ACTION}/_action/status",
    )


def _has_active_goal(latest: dict[str, object] | None) -> bool:
    if not latest:
        return False
    active = (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_CANCELING)
    return any(g.status in active for msg in list(latest.values()) for g in msg.status_list)


def _goal_status_subs(node: Node, arm: str, latest: dict[str, object], callback_group=None) -> list:
    from action_msgs.msg import GoalStatusArray
    from rclpy.qos import DurabilityPolicy, QoSProfile

    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    kwargs = {"callback_group": callback_group} if callback_group is not None else {}
    return [
        node.create_subscription(GoalStatusArray, topic, lambda m, t=topic: latest.__setitem__(t, m), qos, **kwargs)
        for topic in _goal_status_topics(arm)
    ]


def _goal_running(node: Node, arm: str) -> bool:
    """Whether the arm's trajectory controller or the session's Draw/Touch action reports an active goal."""
    latest: dict[str, object] = {}
    subs = _goal_status_subs(node, arm, latest)
    try:
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            if _has_active_goal(latest):
                return True
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        for sub in subs:
            node.destroy_subscription(sub)
    return _has_active_goal(latest)


def _inspect_self_gap(arm: str, motion=None):
    """How far `arm` at joints q stands from itself (tatbot_motion.collision.Guard.self_gap), or None, said on stderr,
    when no registration places it. The inspection's moves go through this process's ArmIO, not the session's guarded
    goals, so its view choice checks each view and its joint way against the arm itself (inspect.path_clear) and
    exposes `.guard` for full workspace obstacle checks. Build the guard for the arm the inspection drives rather than
    assuming stack.yaml's default `arms`."""
    from tatbot_description import repo_root
    from tatbot_motion import load_motion
    from tatbot_motion.collision import Guard

    from tatbot_session import config

    cfg = load_motion() if not motion or "collision" not in motion else motion
    guard, why = Guard.from_stack(repo_root(None), {**config.load_stack(), "arms": [arm]}, cfg)
    if guard is None:
        print(f"inspect: views chosen WITHOUT a self-collision check: {why}", file=sys.stderr)
        return None

    def self_gap(q):
        return guard.self_gap(arm, q)

    self_gap.guard = guard
    return self_gap


def _inspect_max_y(used, centre, args, *, has_guard: bool = True) -> float | None:
    """Base-y side limit for far views: omitted (`None`) on single-arm stacks when `Guard` is loaded and
    `--side-margin` is unset; preserves the legacy side split when `--side-margin` is given explicitly (including 0),
    on multi-arm stacks, or fail-closed whenever no guard is loaded."""
    side_margin = getattr(args, "side_margin", None)
    arms = config.load_stack().get("arms") or [args.arm]
    if len(arms) <= 1 and has_guard and side_margin is None:
        return None
    return float((used @ [centre[0], centre[1], 0.0, 1.0])[1]) - float(side_margin or 0.0)


def _stride_joint_rows(rows, *, max_step_rad: float = 0.05):
    """Subsample joint trajectory rows so consecutive checked poses move at least `max_step_rad`, keeping endpoints."""
    import numpy as np

    arr = np.asarray(rows, float)
    if len(arr) <= 2:
        return arr
    kept = [0]
    last = arr[0]
    for idx in range(1, len(arr) - 1):
        if float(np.max(np.abs(arr[idx] - last))) >= max_step_rad:
            kept.append(idx)
            last = arr[idx]
    kept.append(len(arr) - 1)
    return arr[kept]


def _surface_min_gap(points, used, skin=None) -> float:
    """Minimum signed height (m) of 3D base-frame `points` over both the page plane `used` and curved `skin`."""
    import numpy as np

    pts = np.asarray(points, float).reshape(-1, 3)
    gap = float(np.min((pts - used[:3, 3]) @ used[:3, 2]))
    if skin is not None and hasattr(skin, "heights_over"):
        gap = min(gap, float(np.min(skin.heights_over(pts))))
    return gap


SKIN_ESCAPE_SLACK_M = 0.0005  # tolerance (0.5 mm) for non-worsening escape when already below the skin floor


def _lateral_mask(pts, used, bounds):
    """Boolean mask for base-frame `pts` (N, 3) within `margin_m` of page-XY box `(x0, y0, x1, y1)`."""
    import numpy as np

    if bounds is None:
        return np.ones(len(pts), dtype=bool)
    x0, y0, x1, y1, margin_m = bounds
    local = (pts - used[:3, 3]) @ used[:3, :3]
    dx = np.maximum(0.0, np.maximum(x0 - local[:, 0], local[:, 0] - x1))
    dy = np.maximum(0.0, np.maximum(y0 - local[:, 1], local[:, 1] - y1))
    return np.hypot(dx, dy) <= float(margin_m)


def _pose_surface_gaps(points, used, *, skin=None, bounds=None):
    """Per-pose minimum signed height (m) over page plane `used` and (optionally) curved `skin`, gating both checks
    to points inside `bounds` (`+inf` outside). Accepts `(K, 3)` or `(K, M, 3)` base-frame points."""
    import numpy as np

    pts = np.asarray(points, float)
    if pts.size == 0:
        empty = np.empty(0, dtype=float)
        return empty, (empty if skin is not None and hasattr(skin, "heights_over") else None)
    if pts.ndim == 1:
        pts = pts.reshape(1, 1, 3)
    elif pts.ndim == 2:
        pts = pts[:, None, :]
    n_poses, n_per_pose = pts.shape[:2]
    flat = pts.reshape(-1, 3)
    in_zone = _lateral_mask(flat, used, bounds)
    plane = np.full(len(flat), np.inf, dtype=float)
    if np.any(in_zone):
        plane[in_zone] = (flat[in_zone] - used[:3, 3]) @ used[:3, 2]
    plane_by_pose = np.min(plane.reshape(n_poses, n_per_pose), axis=1)
    if skin is None or not hasattr(skin, "heights_over"):
        return plane_by_pose, None
    skin_gaps = np.full(len(flat), np.inf, dtype=float)
    if np.any(in_zone):
        skin_gaps[in_zone] = skin.heights_over(flat[in_zone])
    return plane_by_pose, np.min(skin_gaps.reshape(n_poses, n_per_pose), axis=1)


def _has_invalid_gap(gaps) -> bool:
    """Whether any clearance gap is NaN or -inf (+inf is the outside-bounded-zone sentinel)."""
    for val in gaps:
        v = float(val)
        if math.isnan(v) or v == -math.inf:
            return True
    return False


def _escape_refusal(gaps, min_m: float, label: str, surface: str) -> str | None:
    """Validate an escape trajectory that starts below `min_m`: must end `>= min_m`, never dip closer to the surface
    while below `min_m` (within `SKIN_ESCAPE_SLACK_M`), and never re-enter below `min_m` once clear."""
    if _has_invalid_gap(gaps):
        return f"{label} has non-finite clearance over {surface}"
    if float(gaps[-1]) < min_m:
        return f"{label} stays at {float(gaps[-1]) * 1e3:.1f} mm over {surface} (< {min_m * 1e3:.1f} mm)"
    cleared = False
    high_water = float(gaps[0])
    for val in gaps[1:]:
        v = float(val)
        if cleared:
            if v < min_m:
                return f"{label} dips to {v * 1e3:.1f} mm over {surface} (< {min_m * 1e3:.1f} mm)"
        elif v < high_water - SKIN_ESCAPE_SLACK_M:
            return (f"{label} worsens to {v * 1e3:.1f} mm over {surface} "
                    f"(below start {float(gaps[0]) * 1e3:.1f} mm)")
        elif v >= min_m:
            cleared = True
        elif v > high_water:
            high_water = v
    return None


def _sequence_clearance_refusal(gaps, min_m: float, label: str, surface: str, *,
                                allow_escape: bool = False) -> str | None:
    """Refusal string if per-pose clearance sequence `gaps` violates `min_m` over `surface`."""
    import numpy as np

    if not len(gaps):
        return None
    if _has_invalid_gap(gaps):
        return f"{label} has non-finite clearance over {surface}"
    worst = float(np.min(gaps))
    if worst >= min_m:
        return None
    if allow_escape and float(gaps[0]) < min_m:
        return _escape_refusal(gaps, min_m, label, surface)
    return f"{label} dips to {worst * 1e3:.1f} mm over {surface} (< {min_m * 1e3:.1f} mm)"


def _escape_lateral_refusal(points, used, gaps, min_m: float, max_lateral_m: float,
                            label: str, surface: str) -> str | None:
    """Refuse a low-start escape that drags sideways past `max_lateral_m` in page XY before reaching `min_m`."""
    import numpy as np

    pts = np.asarray(points, float)
    if pts.ndim != 2 or not len(gaps):
        return None
    if _has_invalid_gap(gaps):
        return f"{label} has non-finite clearance over {surface}"
    if len(gaps) < 2 or float(gaps[0]) >= min_m:
        return None
    clear_idx = next((i for i, v in enumerate(gaps) if float(v) >= min_m), len(gaps) - 1)
    sub = pts[:clear_idx + 1]
    if clear_idx > 0 and np.isfinite(float(gaps[clear_idx])):
        g0, g1 = float(gaps[clear_idx - 1]), float(gaps[clear_idx])
        if g1 > g0 + 1e-12:
            alpha = (min_m - g0) / (g1 - g0)
            cross = pts[clear_idx - 1] + alpha * (pts[clear_idx] - pts[clear_idx - 1])
            sub = np.vstack([pts[:clear_idx], cross[None, :]])
    delta_xy = ((sub - pts[0]) @ used[:3, :3])[:, :2]
    lateral = float(np.max(np.linalg.norm(delta_xy, axis=1)))
    if not math.isfinite(lateral) or lateral > max_lateral_m:
        return (f"{label} slides {lateral * 1e3:.1f} mm sideways over {surface} "
                f"before clearing {min_m * 1e3:.1f} mm (> {max_lateral_m * 1e3:.1f} mm)")
    return None


def _points_clearance_refusal(points, used, min_m: float, label: str, skin=None, *,
                              bounds=None, allow_escape: bool = False,
                              max_escape_lateral_m: float | None = None) -> str | None:
    """Refusal string if base-frame points violate `min_m` over page plane `used` or curved `skin`, else None."""
    plane_gaps, skin_gaps = _pose_surface_gaps(points, used, skin=skin, bounds=bounds)
    for gaps, surface in ((plane_gaps, "page plane"), (skin_gaps, "skin")):
        if gaps is None:
            continue
        if (why := _sequence_clearance_refusal(gaps, min_m, label, surface, allow_escape=allow_escape)) is not None:
            return why
        if (allow_escape and max_escape_lateral_m is not None
                and (why := _escape_lateral_refusal(points, used, gaps, min_m, max_escape_lateral_m,
                                                    label, surface)) is not None):
            return why
    return None


def _path_skin_refusal(kin, rows, used, *, tip_clearance_m: float, body_clearance_m: float,
                       skin=None, body=None, bounds=None, allow_escape: bool = False,
                       max_escape_lateral_m: float | None = None) -> str | None:
    """Verify every sampled joint pose keeps the pen tip and wrist bodies clear of both page plane `used` and `skin`."""
    import numpy as np

    from tatbot_session import inspect as ins

    if kin is None or not hasattr(kin, "fk"):
        return None
    sampled = _stride_joint_rows(rows)
    if not len(sampled):
        return None
    page = np.asarray(used, float)
    tips = np.asarray([kin.fk(v)[:3, 3] for v in sampled], float)
    if (why := _points_clearance_refusal(tips, page, tip_clearance_m, "tip", skin=skin,
                                         bounds=bounds, allow_escape=allow_escape,
                                         max_escape_lateral_m=max_escape_lateral_m)) is not None:
        return why
    frames = list(body) if body is not None else (ins.wrist_bodies(kin) if hasattr(kin, "model") else [])
    if not frames or not hasattr(kin, "frame"):
        return None
    bpts = np.asarray([[kin.frame(v, f)[:3, 3] for f in frames] for v in sampled], float)
    return _points_clearance_refusal(bpts, page, body_clearance_m, "wrist body", skin=skin,
                                     bounds=bounds, allow_escape=allow_escape)


def _pose_skin_margin(kin, q, used, *, tip_clearance_m: float, body_clearance_m: float, body, skin=None) -> float:
    """Signed margin (m) of one pose's tip and wrist bodies over page plane `used` and `skin` (`< 0` violates)."""
    if kin is None or not hasattr(kin, "fk"):
        return float("inf")
    tip_gap = _surface_min_gap(kin.fk(q)[:3, 3], used, skin=skin) - tip_clearance_m
    if tip_gap < 0.0 or not body or not hasattr(kin, "frame"):
        return tip_gap
    bpts = [kin.frame(q, f)[:3, 3] for f in body]
    return min(tip_gap, _surface_min_gap(bpts, used, skin=skin) - body_clearance_m)


def _inspect_view_gap(kin, used, arm: str, clearance_m: float, self_gap, guard, skin=None):
    """Pose/path margin callback for `inspect.aim`: self-gap, workspace keep-outs (with tool), and skin clearance."""
    import numpy as np

    from tatbot_session import inspect as ins

    if self_gap is None:
        return None
    page = np.asarray(used, float)
    body = ins.wrist_bodies(kin) if kin is not None and hasattr(kin, "model") else []
    has_pose_clear = guard is not None and hasattr(guard, "pose_clearance_m")

    def view_gap(q_v):
        if has_pose_clear:
            clearance = guard.pose_clearance_m(arm, q_v, check_tool=True)
            if clearance < 0.0:
                return clearance
        skin_margin = _pose_skin_margin(kin, q_v, page, tip_clearance_m=clearance_m,
                                        body_clearance_m=ins.BODY_CLEARANCE_M, body=body, skin=skin)
        if skin_margin < 0.0:
            return skin_margin
        return self_gap(q_v)

    return view_gap


def _view_traj_refusal(kin, traj_q, used, arm: str, guard, clearance_m: float, skin=None) -> str | None:
    """Authoritative whole-path check on a far-view trajectory against Guard+tool and skin/page clearance."""
    from tatbot_session import inspect as ins

    if (guard is not None and hasattr(guard, "refusal")
            and (why := guard.refusal(arm, traj_q, check_tool=True)) is not None):
        return f"guard refused ({why})"
    return _path_skin_refusal(kin, traj_q, used, tip_clearance_m=clearance_m,
                              body_clearance_m=ins.BODY_CLEARANCE_M, skin=skin)


def _photo_aim(kin, cam, used, centre, q, first, program, frame, args, view_gap, max_y, skin):
    """`first` (ins.aim's view of the design's centre) looked at a little aside, so the pen covers none of the design
    (photo.seen_by): the same tilt, distance and turn, so few views are solved. `first` itself when none is reachable."""
    import numpy as np
    from tatbot_description import repo_root

    from tatbot_session import gauge, photo
    from tatbot_session import inspect as ins
    from tatbot_session.ready import solve_ik

    sys.path.insert(0, str(repo_root(None) / "scripts/lib"))
    import tool_spec

    q_t, view = first
    fit = gauge.calibration_path(args.arm)
    tip = json.loads(fit.read_text()).get("tip_cam_m") if fit.exists() else None
    covered = ins.tool_footprint(kin, q_t, cam.k, tool_spec.load_active_tool(repo_root(None), args.arm).profile, frame,
                                 tip_cam=tip)
    see = photo.seen_by(program, used, cam.k, cam.dist, covered, surface=skin)
    return ins.aim(kin, solve_ik, used, centre, q, frame=frame, clearance_m=args.clearance,
                   azimuths=[np.radians(view["azimuth_deg"])], tilts_deg=(view["tilt_deg"],),
                   distances_m=(view["distance_m"],), rolls_deg=(view["roll_deg"],), max_arm_rad=0.65, max_y=max_y,
                   self_gap=view_gap, see=see, around=photo.around()) or first


def _page_to_view(node: Node, page: dict, used, group, args):
    """The page the views aim by: the set-up's (`used`), or for --photo, which takes one view and no close-up holds,
    that page where the skin is now (photo.page_now), from the overhead's sticker readings of the next READ_S. None,
    said on stderr, when they cannot place it: the arm does not move."""
    if not getattr(args, "photo", ""):
        return used
    args.poses, args.closeup = 1, False
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String
    from tatbot_cli.ros_constellation import TOPIC

    from tatbot_session import photo
    from tatbot_session.limb_constellation import RefusedError

    frames: list[dict] = []

    def on_reading(msg) -> None:
        with contextlib.suppress(ValueError, AttributeError):
            frames.append({int(m): c for m, c in (json.loads(msg.data).get("corners") or {}).items()})

    reading = node.create_subscription(String, TOPIC, on_reading, qos_profile_sensor_data, callback_group=group)
    time.sleep(photo.READ_S)
    node.destroy_subscription(reading)
    try:
        return photo.page_now(page, used, frames)
    except RefusedError as refused:
        print(f"photo: {refused}", file=sys.stderr)
        return None


def _write_photo(views, program: dict, extent, args) -> str | None:
    """--photo's picture at its path, or None without one."""
    import cv2

    from tatbot_session import photo

    if not (views and getattr(args, "photo", "")):
        return None
    path = Path(args.photo).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), photo.crop(views[0], program, extent, args.px_per_mm))
    return str(path)


def _inspect_views(io, kin, cam, used, centre, extent, frame, out_dir, args, skin=None, photo_of=None):
    """Visit the inspect poses: aim, move, settle, grab and rectify. Returns (views, poses), or (None, [])
    when a move does not finish. `photo_of` (a program) takes its one view with the pen off that design."""
    import cv2
    import numpy as np

    from tatbot_session import inspect as ins
    from tatbot_session import photo
    from tatbot_session.ready import joint_move, solve_ik

    self_gap = _inspect_self_gap(args.arm)
    guard = getattr(self_gap, "guard", None)
    view_gap = _inspect_view_gap(kin, used, args.arm, args.clearance, self_gap, guard, skin=skin)
    max_y = _inspect_max_y(used, centre, args, has_guard=guard is not None)
    views, poses = [], []
    best = None
    round_it = None if photo_of is None else np.radians(np.arange(0.0, 360.0, photo.AZIMUTH_STEP_DEG))
    for n in range(max(1, args.poses)):
        q = io.measured()
        side = 1 if n % 2 else -1
        azimuths = round_it if best is None else [np.radians(best["azimuth_deg"] + side * d) for d in (15, 30, 45)]
        aimed = ins.aim(kin, solve_ik, used, centre, q, frame=frame, clearance_m=args.clearance, azimuths=azimuths,
                        tilts_deg=(20, 25, 30), distances_m=(0.18, 0.20), max_arm_rad=0.65,
                        max_y=max_y, self_gap=view_gap)
        if aimed is None:
            print(f"pose {n}: no reachable camera pose with the pen {args.clearance * 1000:.0f} mm clear", file=sys.stderr)
            if best is None:
                break
            continue
        if photo_of is not None:
            aimed = _photo_aim(kin, cam, used, centre, q, aimed, photo_of, frame, args, view_gap, max_y, skin)
        q_t, view = aimed
        traj = joint_move(kin.joint_names, q, q_t, max_rad_s=args.speed, rate_hz=100.0, kin=kin)
        if (why := _view_traj_refusal(kin, traj.q, used, args.arm, guard, args.clearance, skin=skin)) is not None:
            print(f"pose {n}: refused view move ({why})", file=sys.stderr)
            if best is None:
                break
            continue
        best = best or view
        status, _, text = io.execute(traj)
        if status != "ok":
            print(f"pose {n}: {status} {text}", file=sys.stderr)
            return None, []
        time.sleep(args.settle)
        images = cam.grab(args.frames)
        q_m = io.measured()
        base_from_cam = kin.frame(q_m, frame)
        rectified = []
        for j, img in enumerate(images):
            cv2.imwrite(str(out_dir / f"pose{n}-{j}.png"), img)
            rectified.append(ins.rectify(img, used, base_from_cam, cam.k, cam.dist, extent, args.px_per_mm,
                                         surface=skin))   # a curved page: onto its skin, in the print's mm
        # One page image per pose: the mount pose is CAD, so views from other directions do not overlay
        # to the millimetre (40 deg views disagreed by several mm, bench 2026-09-26).
        views.append(ins.median_stack(rectified))
        poses.append({"pose": n, "xy_m": centre.tolist(), **view, "q": q_m.tolist(),
                      "base_from_camera": base_from_cam.tolist(), "frames": len(images)})
        print(f"{time.strftime('%H:%M:%S')} [{args.arm}] pose {n}: camera {view['distance_m'] * 1000:.0f} mm from the "
              f"design, {view['tilt_deg']:.0f} deg off the normal at azimuth {view['azimuth_deg']:.0f} deg, "
              f"{len(images)} frames", flush=True)
    return views, poses


REST_TIP_CLEARANCE_M = 0.008
# Lateral clearance margin (80 mm) around the skin measured support extent (or flat work footprint) for `_rest`'s
# hard clearance gate: covers the ~83 mm scalp dome radius plus ~35-45 mm wrist camera/cube half-width beyond a
# ~70-100 mm skin patch (and the full 128x172 mm paper card) without trapping the distant parked `rest` pose under a
# raised/tilted plane. A limb continuing past the page (beyond 80 mm) is NOT covered by the hard gate alone; instead,
# `_plan_rest_move` prefers a lifted/bridge exit clearing `REST_LIMB_MARGIN_M` (200 mm) while keeping the hard gate
# bounded so distant `rest` poses are never falsely refused.
REST_LATERAL_MARGIN_M = 0.080
REST_LIMB_MARGIN_M = 0.200
REST_ESCAPE_MAX_LATERAL_M = 0.005  # max tip sideways travel (5 mm) while escaping from below REST_TIP_CLEARANCE_M
LAND_REST_TOL_RAD = 0.02           # max joint distance (rad) treated as already at rest by `client land`
_REST_FLAT_HALF_EXTENT_M = (0.050, 0.050)
_REST_LIFT_M = (0.08, 0.12, 0.16, 0.20)
_REST_PLAN_LIFT_M = (0.08, 0.12, 0.16)
_REST_OVER_REST_DZ_M = (0.14, 0.20)
_REST_ELEVATED_LIFT_M = (0.0, 0.005, 0.015, 0.030, 0.060, 0.10, 0.14, 0.20)
_REST_END_EXEMPT_M = 0.04


def _rest_clearance_bounds(skin) -> tuple[float, float, float, float, float]:
    """Page-frame XY clearance zone `(x0, y0, x1, y1, margin_m)` for `_rest`."""
    from tatbot_session import curved

    ext = curved._support_extent(skin) if skin is not None else None
    if ext is not None and len(ext) == 4:
        x0, y0, x1, y1 = (float(v) for v in ext)
        if x1 > x0 and y1 > y0:
            return (x0, y0, x1, y1, REST_LATERAL_MARGIN_M)
    hx, hy = _REST_FLAT_HALF_EXTENT_M
    return (-hx, -hy, hx, hy, REST_LATERAL_MARGIN_M)


def _rest_traj_refusal(kin, traj_q, used, arm: str, guard, skin=None) -> str | None:
    """Authoritative whole-path check on a rest move against Guard+tool and bounded page/skin clearance."""
    from tatbot_session import inspect as ins

    if (guard is not None and hasattr(guard, "refusal")
            and (why := guard.refusal(arm, traj_q, check_tool=True)) is not None):
        return f"guard refused ({why})"
    if used is not None:
        return _path_skin_refusal(kin, traj_q, used, tip_clearance_m=REST_TIP_CLEARANCE_M,
                                  body_clearance_m=ins.BODY_CLEARANCE_M, skin=skin,
                                  bounds=_rest_clearance_bounds(skin), allow_escape=True,
                                  max_escape_lateral_m=REST_ESCAPE_MAX_LATERAL_M)
    return None


def _rest_start_low(kin, q, used, skin, bounds) -> bool:
    """Whether the starting tip pose lies inside `bounds` and below `REST_TIP_CLEARANCE_M`."""
    if used is None or kin is None or not hasattr(kin, "fk"):
        return False
    plane_gaps, skin_gaps = _pose_surface_gaps(kin.fk(q)[:3, 3], used, skin=skin, bounds=bounds)
    if len(plane_gaps) and float(plane_gaps[0]) < REST_TIP_CLEARANCE_M:
        return True
    return bool(skin_gaps is not None and len(skin_gaps) and float(skin_gaps[0]) < REST_TIP_CLEARANCE_M)


def _rest_extended_clear(kin, traj_q, used, rest, skin=None) -> bool:
    """Soft preference check: whether tip waypoints not yet laterally over `rest` (`hypot(dx, dy) > _REST_END_EXEMPT_M`
    in base XY) clear the page plane across the extended limb-continuation zone (`REST_LIMB_MARGIN_M`)."""
    import numpy as np

    if used is None or kin is None or not hasattr(kin, "fk"):
        return True
    sampled = _stride_joint_rows(traj_q)
    if not len(sampled):
        return True
    page = np.asarray(used, float)
    tips = np.asarray([kin.fk(v)[:3, 3] for v in sampled], float)
    rest_tip = np.asarray(kin.fk(rest), float)[:3, 3]
    far = np.linalg.norm(tips[:, :2] - rest_tip[:2], axis=1) > _REST_END_EXEMPT_M
    if not np.any(far):
        return True
    x0, y0, x1, y1, _ = _rest_clearance_bounds(skin)
    ext_bounds = (x0, y0, x1, y1, REST_LIMB_MARGIN_M)
    return _points_clearance_refusal(tips[far], page, REST_TIP_CLEARANCE_M, "tip",
                                     bounds=ext_bounds, allow_escape=True) is None


def _rest_over_rest_waypoints(kin, rest) -> list:
    """In-range IK waypoints lifted in base +z directly above `rest` for bridging over a continuing limb."""
    import numpy as np

    if not all(hasattr(kin, attr) for attr in ("fk", "jacobian", "revolute", "lower", "upper")):
        return []
    rest_pose = np.asarray(kin.fk(rest), float)
    out = []
    for dz in _REST_OVER_REST_DZ_M:
        target = rest_pose.copy()
        target[2, 3] = rest_pose[2, 3] + dz
        for q_r in _rest_lift_solutions(kin, target, rest, rest):
            out.append(q_r)
            break
    return out


def _rest_exit_dirs(used):
    """Unit lift directions (base frame) for safe rest exits: page normal first, then base +z if tilted."""
    import numpy as np

    up = np.array([0.0, 0.0, 1.0])
    if used is None:
        return [up]
    normal = np.asarray(used, float)[:3, 2]
    norm = float(np.linalg.norm(normal))
    if norm < 1e-9:
        return [up]
    normal = normal / norm
    return [normal, up] if abs(float(normal[2])) < 0.99 else [normal]


def _rest_checked_stops(kin, raw_stops, speed: float, arm: str, guard, used, skin, *,
                        require_extended: bool = False, rest=None):
    """Build and verify a multi-waypoint joint move through `raw_stops`; returns Trajectory or None if refused."""
    import numpy as np

    from tatbot_session import transit
    from tatbot_session.ready import joint_move

    stops = [np.asarray(raw_stops[0], float)]
    for stop in raw_stops[1:]:
        arr = np.asarray(stop, float)
        if float(np.max(np.abs(arr - stops[-1]))) > 1e-6:
            stops.append(arr)
    if len(stops) < 2:
        return None
    fast = np.vstack([_sample_joint_segment(a, b, min_steps=12) for a, b in zip(stops, stops[1:], strict=False)])
    if _rest_traj_refusal(kin, fast, used, arm, guard, skin=skin) is not None:
        return None
    if require_extended and rest is not None and not _rest_extended_clear(kin, fast, used, rest, skin=skin):
        return None
    legs = [joint_move(kin.joint_names, a, b, max_rad_s=speed, rate_hz=100.0, kin=kin)
            for a, b in zip(stops, stops[1:], strict=False)]
    way = transit.concat(legs) if len(legs) > 1 else legs[0]
    return way if _rest_traj_refusal(kin, way.q, used, arm, guard, skin=skin) is None else None


def _rest_lift_solutions(kin, target, q, rest):
    """Yield in-range IK candidates for a lifted rest waypoint: 5-DOF free-yaw toward rest first, then 6-DOF."""
    from tatbot_session import inspect as ins
    from tatbot_session import ready

    for solver in (lambda: ready.solve_ik_5dof_seeded(kin, target, q, posture_target=rest),
                   lambda: ready.solve_ik_seeded(kin, target, q)):
        try:
            q_up = solver()
        except ValueError:
            continue
        if not hasattr(kin, "arm_model") or ins.wrist_in_range(kin, q_up):
            yield q_up


def _rest_try_tail_stops(kin, prefix_stops, rest, tails, speed: float, arm: str, guard, used, skin,
                         *, prefer_extended: bool = False, require_extended: bool = False):
    """Evaluate `[...prefix_stops, *tail]` for each `tail` in `tails`. Returns `(best_way, extended_clear)`."""
    fallback = None
    for tail in tails:
        need_ext = require_extended or (prefer_extended and fallback is not None)
        if (way := _rest_checked_stops(kin, [*prefix_stops, *tail], speed, arm, guard, used, skin,
                                       require_extended=need_ext, rest=rest)) is None:
            continue
        if not prefer_extended or _rest_extended_clear(kin, way.q, used, rest, skin=skin):
            return way, True
        fallback = fallback or way
    return fallback, False


def _rest_ik_lift_exit(kin, q, rest, speed: float, arm: str, guard, used, skin, *,
                       tails=None, prefer_extended: bool = False, require_extended: bool = False):
    """Try lifting along page normal / +z to a checked IK waypoint before finishing via `tails` (default `[rest]`)."""
    import numpy as np

    if not all(hasattr(kin, attr) for attr in ("fk", "jacobian", "revolute", "lower", "upper")):
        return None
    tail_list = ([rest],) if tails is None else tails
    here = np.asarray(kin.fk(q), float)
    fallback = None
    for dvec in _rest_exit_dirs(used):
        for d_lift in _REST_LIFT_M:
            target = here.copy()
            target[:3, 3] = here[:3, 3] + d_lift * dvec
            for q_up in _rest_lift_solutions(kin, target, q, rest):
                if _rest_traj_refusal(kin, _sample_joint_segment(q, q_up, min_steps=12),
                                      used, arm, guard, skin=skin) is not None:
                    continue
                way, ext_ok = _rest_try_tail_stops(kin, [q, q_up], rest, tail_list, speed, arm, guard, used, skin,
                                                   prefer_extended=prefer_extended,
                                                   require_extended=require_extended or fallback is not None)
                if way is None:
                    continue
                if ext_ok:
                    return way
                fallback = fallback or way
    return fallback


def _rest_plan_lift_tail(kin, lift_traj, q_up, rest, tails, speed: float, arm: str, guard, used, skin,
                         *, prefer_extended: bool = False, require_extended: bool = False):
    """Join a Cartesian `lift_traj` with each `tail` in `tails`. Returns `(way, ext_ok)`."""
    import numpy as np

    from tatbot_session import transit
    from tatbot_session.ready import joint_move

    fallback = None
    for tail in tails:
        stops = [q_up, *tail]
        fast = np.vstack([lift_traj.q,
                          *(_sample_joint_segment(a, b, min_steps=12) for a, b in zip(stops, stops[1:], strict=False))])
        if _rest_traj_refusal(kin, fast, used, arm, guard, skin=skin) is not None:
            continue
        if (require_extended or (prefer_extended and fallback is not None)) and not _rest_extended_clear(
                kin, fast, used, rest, skin=skin):
            continue
        legs = [lift_traj, *(joint_move(kin.joint_names, a, b, max_rad_s=speed, rate_hz=100.0, kin=kin)
                             for a, b in zip(stops, stops[1:], strict=False))]
        way = transit.concat(legs)
        if _rest_traj_refusal(kin, way.q, used, arm, guard, skin=skin) is not None:
            continue
        if not prefer_extended or _rest_extended_clear(kin, way.q, used, rest, skin=skin):
            return way, True
        fallback = fallback or way
    return fallback, False


def _rest_plan_lift_exit(kin, q, rest, speed: float, arm: str, guard, used, skin, motion, *,
                         tails=None, prefer_extended: bool = False, require_extended: bool = False):
    """Try a straight Cartesian `plan_lift` followed by `tails` (default `[rest]`)."""
    import numpy as np
    from tatbot_motion import PlanError, plan_lift, to_knots

    from tatbot_session import inspect as ins

    if motion is None or not hasattr(kin, "fk"):
        return None
    tail_list = ([rest],) if tails is None else tails
    fallback = None
    for dvec in _rest_exit_dirs(used):
        for d_lift in _REST_PLAN_LIFT_M:
            try:
                lift_traj = to_knots(plan_lift(q_seed=q, direction=dvec, distance_m=d_lift,
                                               kin=kin, motion=motion), 100.0)
            except (PlanError, ValueError):
                continue
            q_up = np.asarray(lift_traj.q[-1], float)
            if hasattr(kin, "arm_model") and not ins.wrist_in_range(kin, q_up):
                continue
            if _rest_traj_refusal(kin, lift_traj.q, used, arm, guard, skin=skin) is not None:
                continue
            way, ext_ok = _rest_plan_lift_tail(kin, lift_traj, q_up, rest, tail_list, speed, arm, guard, used, skin,
                                               prefer_extended=prefer_extended,
                                               require_extended=require_extended or fallback is not None)
            if way is None:
                continue
            if ext_ok:
                return way
            fallback = fallback or way
    return fallback


def _rest_elevated_rest_exit(kin, q, rest, speed: float, arm: str, guard, used, skin, *,
                             prefer_extended: bool = False, require_extended: bool = False):
    """Try a 2-leg exit `[q, q_hi, rest]` through an elevated rest pose (6-DOF first, then 5-DOF free-yaw),
    skipping far-branch sweeps (`transit.needs_tuck`)."""
    import numpy as np

    from tatbot_session import inspect as ins
    from tatbot_session import transit

    fallback = None
    for five_dof in (False, True):
        for q_hi, _ in transit.elevated_rest_candidates(kin, q, rest, _REST_ELEVATED_LIFT_M, five_dof=five_dof):
            if float(np.max(np.abs(q_hi - rest))) <= 1e-3:
                continue
            if hasattr(kin, "arm_model") and not ins.wrist_in_range(kin, q_hi):
                continue
            need_ext = require_extended or (prefer_extended and fallback is not None)
            way = _rest_checked_stops(kin, [q, q_hi, rest], speed, arm, guard, used, skin,
                                      require_extended=need_ext, rest=rest)
            if way is None:
                continue
            if not prefer_extended or _rest_extended_clear(kin, way.q, used, rest, skin=skin):
                return way
            if not require_extended:
                fallback = fallback or way
    return fallback


def _rest_swing_tails(kin, q_swing, rest, base_tails):
    """Tails from a base-swung waypoint to `rest`: `base_tails`, plus tucked tails when a branch flip remains."""
    from tatbot_session import transit

    tails = list(base_tails)
    if transit.needs_tuck(kin, q_swing, rest) is not None and transit.roll_joints(kin):
        for share in transit.FOLDS:
            tails.append([transit.tuck(kin, q_swing, share), transit.tuck(kin, rest, share), rest])
    return tuple(tails)


def _rest_base_swing_exit(kin, q, rest, speed: float, arm: str, guard, used, skin, *,
                          tails=None, prefer_extended: bool = False, require_extended: bool = False):
    """Try a pure base-joint yaw swing toward `rest`'s azimuth followed by `tails` (default `[rest]`)."""
    from tatbot_session import inspect as ins
    from tatbot_session import transit

    base_tails = ([rest],) if tails is None else tails
    fallback = None
    for q_swing, _ in transit.base_swing_candidates(kin, q, rest):
        if hasattr(kin, "arm_model") and not ins.wrist_in_range(kin, q_swing):
            continue
        if _rest_traj_refusal(kin, _sample_joint_segment(q, q_swing, min_steps=12),
                              used, arm, guard, skin=skin) is not None:
            continue
        way, ext_ok = _rest_try_tail_stops(kin, [q, q_swing], rest, _rest_swing_tails(kin, q_swing, rest, base_tails),
                                           speed, arm, guard, used, skin,
                                           prefer_extended=prefer_extended,
                                           require_extended=require_extended or fallback is not None)
        if way is None:
            continue
        if ext_ok:
            return way
        if not require_extended:
            fallback = fallback or way
    return fallback


def _rest_tuck_exit(kin, q, rest, speed: float, arm: str, guard, used, skin, *, require_extended: bool = False):
    """Try a folded-arm tucked exit to rest (for workspace obstacles when already high or without a page plane)."""
    from tatbot_session import transit

    if not hasattr(kin, "jacobian") or not transit.roll_joints(kin):
        return None
    for share in transit.FOLDS:
        stops = [q, transit.tuck(kin, q, share), transit.tuck(kin, rest, share), rest]
        way = _rest_checked_stops(kin, stops, speed, arm, guard, used, skin,
                                  require_extended=require_extended, rest=rest)
        if way is not None and (not require_extended or _rest_extended_clear(kin, way.q, used, rest, skin=skin)):
            return way
    return None


def _rest_exit_stages(kin, q, rest, speed: float, arm: str, guard, used, skin, motion, *,
                      tails, cartesian_first: bool, prefer_ext: bool, require_extended: bool):
    """Ordered lift planners for one tail stage (2-leg direct-to-rest, or 3-leg over-rest bridge)."""
    plan_lift_fn = lambda need_ext=False: _rest_plan_lift_exit(  # noqa: E731
        kin, q, rest, speed, arm, guard, used, skin, motion,
        tails=tails, prefer_extended=prefer_ext, require_extended=require_extended or need_ext)
    ik_lift_fn = lambda need_ext=False: _rest_ik_lift_exit(  # noqa: E731
        kin, q, rest, speed, arm, guard, used, skin,
        tails=tails, prefer_extended=prefer_ext, require_extended=require_extended or need_ext)
    return (plan_lift_fn, ik_lift_fn) if cartesian_first else (ik_lift_fn, plan_lift_fn)


def _plan_rest_exits(kin, q, rest, speed: float, arm: str, guard, used, skin, motion, *,
                     cartesian_first: bool, require_extended: bool = False):
    """Search 2-leg lifts, 3-leg over-rest bridges, elevated-rest exits, base-swing exits, then tucked exits."""
    if motion is None and hasattr(kin, "model"):
        from tatbot_motion import load_motion

        motion = load_motion()
    prefer_ext = used is not None
    over_rest = _rest_over_rest_waypoints(kin, rest) if prefer_ext else []
    bridge_tails = tuple([q_r, rest] for q_r in over_rest)
    stages = list(_rest_exit_stages(kin, q, rest, speed, arm, guard, used, skin, motion,
                                    tails=([rest],), cartesian_first=cartesian_first,
                                    prefer_ext=prefer_ext, require_extended=require_extended))
    if bridge_tails:
        stages.extend(_rest_exit_stages(kin, q, rest, speed, arm, guard, used, skin, motion,
                                        tails=bridge_tails, cartesian_first=cartesian_first,
                                        prefer_ext=True, require_extended=require_extended))
    swing_tails = ([rest], *bridge_tails)
    stages.extend((
        lambda need_ext=False: _rest_elevated_rest_exit(
            kin, q, rest, speed, arm, guard, used, skin,
            prefer_extended=prefer_ext, require_extended=require_extended or need_ext),
        lambda need_ext=False: _rest_base_swing_exit(
            kin, q, rest, speed, arm, guard, used, skin,
            tails=swing_tails, prefer_extended=prefer_ext, require_extended=require_extended or need_ext),
        lambda need_ext=False: _rest_tuck_exit(
            kin, q, rest, speed, arm, guard, used, skin,
            require_extended=require_extended or need_ext),
    ))
    fallback = None
    for run_planner in stages:
        need_ext = require_extended or (prefer_ext and fallback is not None)
        if (way := run_planner(need_ext)) is None:
            continue
        if not prefer_ext or _rest_extended_clear(kin, way.q, used, rest, skin=skin):
            return way
        fallback = fallback or way
    return None if require_extended else fallback


def _plan_rest_move(kin, q, rest, speed: float, arm: str, guard, used, skin, motion=None):
    """Return `(traj, None)` for a safe direct or multi-waypoint exit to `rest`, or `(None, refusal)` if none clears."""
    from tatbot_session.ready import joint_move

    bounds = _rest_clearance_bounds(skin) if used is not None else None
    low_start = _rest_start_low(kin, q, used, skin, bounds)
    if low_start and (way := _plan_rest_exits(kin, q, rest, speed, arm, guard, used, skin, motion,
                                              cartesian_first=True)) is not None:
        return way, None
    direct = joint_move(kin.joint_names, q, rest, max_rad_s=speed, rate_hz=100.0, kin=kin)
    direct_why = _rest_traj_refusal(kin, direct.q, used, arm, guard, skin=skin)
    if direct_why is None:
        if _rest_extended_clear(kin, direct.q, used, rest, skin=skin):
            return direct, None
        way = _plan_rest_exits(kin, q, rest, speed, arm, guard, used, skin, motion,
                               cartesian_first=False, require_extended=True)
        return (way, None) if way is not None else (direct, None)
    if not low_start and (way := _plan_rest_exits(kin, q, rest, speed, arm, guard, used, skin, motion,
                                                  cartesian_first=False)) is not None:
        return way, None
    return None, direct_why


def _rest(io, kin, args, *, guard=None, used=None, skin=None, motion=None) -> str | None:
    """Back to the rest (sleep) pose by a checked joint move (or safe multi-waypoint lift, elevated-rest, base-swing,
    or tuck exit when the direct move fails Guard+tool or bounded page/skin clearance), motors holding. Returns `None`
    on success (or when skipped because uninitialized, latched, or `--no-rest`), or a non-empty refusal/failure string
    when holding in place."""
    import numpy as np

    if kin is None or io.latched or not args.rest:
        return None
    q = io.measured()
    rest = np.array(kin.arm_model.rest, float)
    traj, refused = _plan_rest_move(kin, q, rest, args.speed, args.arm, guard, used, skin, motion=motion)
    if traj is None:
        print(f"{time.strftime('%H:%M:%S')} [{args.arm}] rest: refused ({refused}); no safe exit found, holding",
              file=sys.stderr, flush=True)
        return refused
    status, _, text = io.execute(traj)
    print(f"{time.strftime('%H:%M:%S')} [{args.arm}] rest: {status} {text}".rstrip(), flush=True)
    return None if status in ("ok", "succeeded") else f"{status} {text}".rstrip()


LIFT_MIN_M = 0.001   # a shorter lift is skipped: under ~0.1 mm the pen-up profile stalls (the close-up's lift after
                     # the views, which left the pen at the lift height to IK round-off, 2026-10-18)


def _inspect_lift(io, kin, q, used, motion, args):
    from tatbot_motion import plan_lift, to_knots

    normal = used[:3, 2]
    height = float((kin.fk(q)[:3, 3] - used[:3, 3]) @ normal)
    if height < args.lift - LIFT_MIN_M:
        status, _, text = io.execute(to_knots(plan_lift(q_seed=q, direction=normal, distance_m=args.lift - height,
                                                        kin=kin, motion=motion), 100.0))
        if status != "ok":
            print(f"lift: {status} {text}", file=sys.stderr)
            raise RuntimeError(f"lift: {status} {text}")


def _closeup_pose(frame, bgr, cam, kin, q_m, used, skin, cal, normal, page, arm: str):
    """Resolve (pose, here, shape, pnp_info) for a close-up hold, falling back to sticker PnP when depth fails."""
    from tatbot_session import closeup
    from tatbot_session import inspect as ins

    if frame is None:
        fiducials = (page.get("constellation") or {}).get("fiducials") if isinstance(page, dict) else None
        pnp = closeup.pnp_pose(bgr, cam.k, cam.dist, fiducials, used,
                               dist_model=getattr(cam, "model", "")) if fiducials else None
        if pnp is None:
            return None
        return pnp[0], used, skin, pnp[1]
    tcp = kin.fk(q_m)[:3, 3]
    cam_frame = kin.frame(q_m, ins.camera_frame(arm))
    if skin is None:
        pose = closeup.anchored(cam_frame, tcp, frame, cal, normal)
        return pose, closeup.on_paper(used, pose, frame), None, None
    pose = closeup.anchored(cam_frame, tcp, frame, cal, skin.foot(tcp)[2])
    here, shape = closeup.on_skin(skin, pose, frame)
    return pose, here, shape, None


def _heading_yaw_offset_deg(used, heading, base_heading) -> float:
    """Signed yaw difference (deg, wrapped to (-180, 180]) of `heading` relative to `base_heading` in page frame."""
    import numpy as np

    from tatbot_session import ready

    delta = ready.heading_yaw(used, heading) - ready.heading_yaw(used, base_heading)
    return float(np.degrees((delta + np.pi) % (2.0 * np.pi) - np.pi))


def _camera_offset_tcp(kin, arm: str, q, cal: dict | None, frame: str):
    """3-vector from TCP tip to camera origin in the TCP frame (metres), or None if unavailable."""
    import numpy as np

    from tatbot_session import curved

    if kin is None or not hasattr(kin, "fk"):
        return None
    base_from_cam = curved.hand_eye_camera_pose(kin, arm, q, cal)
    if base_from_cam is None and hasattr(kin, "frame"):
        try:
            base_from_cam = np.asarray(kin.frame(q, frame), float)
        except Exception:
            base_from_cam = None
    if base_from_cam is None:
        return None
    base_from_tcp = np.asarray(kin.fk(q), float)
    return (np.linalg.inv(base_from_tcp) @ base_from_cam)[:3, 3]


def _sample_joint_segment(q_from, q_to, *, min_steps: int = 12, max_step_rad: float = 0.05):
    import numpy as np

    q0, q1 = np.asarray(q_from, float), np.asarray(q_to, float)
    steps = max(min_steps, int(np.ceil(float(np.max(np.abs(q1 - q0))) / max_step_rad)) + 1)
    return np.linspace(q0, q1, steps)


def _closeup_seeds(kin, q_cur):
    """IK seed order for a close-up hold: current joints first, then `default_seed(kin)` when distinct."""
    import numpy as np

    from tatbot_session import ready

    seeds = [np.asarray(q_cur, float)]
    if hasattr(kin, "arm_model"):
        rest = ready.default_seed(kin)
        if not np.allclose(rest, seeds[0]):
            seeds.append(rest)
    return seeds


def _closeup_segments_refusal(kin, used, q_cur, q_over, q_hover, stand: float, arm: str, guard, *,
                              skin=None, body=None, end_margin_m: float | None = None) -> str | None:
    """Check approach, descent, and lift segments against whole-path skin clearance, self-gap, and Guard+tool."""
    from tatbot_session import inspect as ins

    tip_clear = min(max(0.0, float(stand) - 0.001), 0.008)
    segments = (
        ("approach", _sample_joint_segment(q_cur, q_over, min_steps=12)),
        ("descent", _sample_joint_segment(q_over, q_hover, min_steps=8)),
        ("lift", _sample_joint_segment(q_hover, q_over, min_steps=8)),
    )
    for label, seg in segments:
        if (why := _path_skin_refusal(kin, seg, used, tip_clearance_m=tip_clear,
                                      body_clearance_m=ins.BODY_CLEARANCE_M, skin=skin, body=body)) is not None:
            return f"{label} skin clearance failed ({why})"
    if guard is None:
        return None
    self_gap = lambda v: guard.self_gap(arm, v)   # noqa: E731
    path_kw = {} if end_margin_m is None else {"end_margin_m": end_margin_m}
    if not ins.path_clear(self_gap, q_cur, q_over, **path_kw):
        return "approach path failed path_clear"
    if not ins.path_clear(self_gap, q_over, q_hover, **path_kw):
        return "descent path failed path_clear"
    for label, seg in segments:
        if (why := guard.refusal(arm, seg, check_tool=True)) is not None:
            return f"{label} guard refusal ({why})"
    return None


def _check_rotated_seed(kin, used, above, at_hover, stand: float, q_cur, seed, arm: str, guard, *, skin=None):
    """Evaluate one IK seed for a rotated close-up hold against all hard checks; `(q_over, None)` or `(None, reason)`."""
    from tatbot_session import inspect as ins
    from tatbot_session.ready import MARGIN_RAD, _near_branch, solve_ik_seeded

    if guard is None:
        return None, "no guard loaded"
    try:
        q_over = solve_ik_seeded(kin, above, seed)
        q_hover = solve_ik_seeded(kin, at_hover, q_over)
    except ValueError as err:
        return None, f"IK failed ({err})"
    if not ins.wrist_in_range(kin, q_over) or not ins.wrist_in_range(kin, q_hover):
        return None, "wrist outside wrist_range_rad"
    body = ins.wrist_bodies(kin) if hasattr(kin, "model") else []
    clearance_m = min(max(0.0, float(stand) - 0.001), 0.008)
    for label, q_pose in (("approach", q_over), ("hover", q_hover)):
        if not ins.view_clear(kin, q_pose, used, margin_rad=MARGIN_RAD, clearance_m=clearance_m,
                              body=body, body_clearance_m=ins.BODY_CLEARANCE_M, side=[], max_y=None):
            return None, f"{label} pose failed view_clear"
    if (why := _closeup_segments_refusal(kin, used, q_cur, q_over, q_hover, stand, arm, guard,
                                         skin=skin, body=body)) is not None:
        return None, why
    if hasattr(kin, "arm_model") and not _near_branch(kin, q_over, q_cur):
        return None, "approach elbow branch flip"
    return q_over, None


def _closeup_rotated_check(kin, used, xy, stand: float, approach: float, heading, q_cur, arm: str, guard, *,
                           skin=None):
    """Verify IK, wrist_in_range, view_clear, whole-path skin clearance, path_clear, and Guard+tool on both approach
    and hover poses for a rotated close-up hold. Fails closed when `guard is None`. Tries seeding from `q_cur` first,
    then `default_seed(kin)`. Returns `(q_over, None)` or `(None, reason)`."""
    from tatbot_session import geometry

    if guard is None:
        return None, "no guard loaded"
    above = geometry.tool_down_pose(used, xy, stand + approach, heading)
    at_hover = geometry.tool_down_pose(used, xy, stand, heading)
    last_why = "IK failed"
    for seed in _closeup_seeds(kin, q_cur):
        q_over, why = _check_rotated_seed(kin, used, above, at_hover, stand, q_cur, seed, arm, guard, skin=skin)
        if q_over is not None:
            return q_over, None
        last_why = why
    return None, last_why


def _base_hold_path_refusal(kin, used, xy, stand: float, heading, q_cur, q_over, arm: str, guard, *,
                            skin=None) -> str | None:
    """Whole-path skin and Guard+tool check for a 0 deg close-up hold (base or fallback)."""
    from tatbot_session import geometry
    from tatbot_session import inspect as ins
    from tatbot_session.ready import solve_ik_seeded

    at_hover = geometry.tool_down_pose(used, xy, stand, heading)
    try:
        q_hover = solve_ik_seeded(kin, at_hover, q_over)
    except ValueError as err:
        return f"hover IK failed ({err})"
    if not ins.wrist_in_range(kin, q_hover):
        return "hover wrist outside wrist_range_rad"
    return _closeup_segments_refusal(kin, used, q_cur, q_over, q_hover, stand, arm, guard,
                                     skin=skin, end_margin_m=0.0)


def _resolve_closeup_base(kin, used, xy, stand: float, approach: float, heading, q, arm: str, guard, n: int, *,
                          skin=None, fallback_reason: str | None = None):
    """Solve and safety-check a 0 deg close-up hold (base or fallback). Returns `(over, skip_reason)`."""
    import numpy as np

    from tatbot_session import geometry
    from tatbot_session import inspect as ins
    from tatbot_session.ready import solve_ik_seeded

    above = geometry.tool_down_pose(used, xy, stand + approach, heading)
    seeds = _closeup_seeds(kin, q) if (guard is not None or fallback_reason is not None) else [np.asarray(q, float)]
    last_why = "IK failed"
    for idx, seed in enumerate(seeds):
        try:
            over = solve_ik_seeded(kin, above, seed)
        except ValueError as err:
            if idx == 0 and fallback_reason is None and guard is None:
                raise
            last_why = f"IK failed ({err})"
            continue
        if not ins.wrist_in_range(kin, over):
            if idx == 0 and fallback_reason is None:
                wrist = np.round(over[list(kin.arm_model.wrist)], 2).tolist()
                raise RuntimeError(f"close-up hold {n}: the wrist would stand at {wrist} rad, "
                                   f"outside {kin.arm_model.wrist_range_rad}: is the run's page right?")
            last_why = "wrist outside wrist_range_rad"
            continue
        why = _base_hold_path_refusal(kin, used, xy, stand, heading, q, over, arm, guard, skin=skin)
        if why is None:
            return over, None
        last_why = why
    return None, last_why


def _resolve_closeup_over(kin, used, xy, stand: float, approach: float, heading, base_heading, q, args, guard, n: int,
                          *, skin=None):
    """Solve and safety-check the approach joint target for close-up hold `n`, falling back to `base_heading` if a
    rotated yaw fails any hard check, and returning `over=None` (skip) if the 0 deg hold also fails whole-path skin
    or guard checks. Returns `(over, yaw_deg, req_yaw_deg, reason)`."""
    arm_name = getattr(args, "arm", "xarm")
    req_yaw_deg = 0.0 if base_heading is None else _heading_yaw_offset_deg(used, heading, base_heading)
    yaw_deg, fallback_reason, over = req_yaw_deg, None, None
    if abs(req_yaw_deg) > 1e-3:
        over, why = _closeup_rotated_check(kin, used, xy, stand, approach, heading, q, arm_name, guard, skin=skin)
        if over is None:
            print(f"{time.strftime('%H:%M:%S')} [{arm_name}] close-up hold {n}: rotated yaw {req_yaw_deg:+.0f} deg "
                  f"failed ({why}); falling back to 0 deg", file=sys.stderr, flush=True)
            heading, yaw_deg, fallback_reason = base_heading, 0.0, why
    if over is None:
        over, base_why = _resolve_closeup_base(kin, used, xy, stand, approach, heading, q, arm_name, guard, n,
                                               skin=skin, fallback_reason=fallback_reason)
        if over is None:
            skip_why = f"{fallback_reason}; 0 deg fallback failed ({base_why})" if fallback_reason else base_why
            return None, 0.0, req_yaw_deg, skip_why
    return over, yaw_deg, req_yaw_deg, fallback_reason


def _log_closeup_hold(args, n: int, xy, yaw_deg: float, frame, cal, pnp_info) -> None:
    from tatbot_session import gauge

    if pnp_info is not None:
        print(f"{time.strftime('%H:%M:%S')} [{args.arm}] close-up hold {n} over ({xy[0] * 1e3:+.1f} {xy[1] * 1e3:+.1f}) "
              f"mm yaw {yaw_deg:+.0f} deg: posed by sticker PnP ({len(pnp_info['stickers'])} tags, "
              f"rms {pnp_info['rms_px']:.2f} px)", flush=True)
    else:
        print(f"{time.strftime('%H:%M:%S')} [{args.arm}] close-up hold {n} over ({xy[0] * 1e3:+.1f} {xy[1] * 1e3:+.1f}) "
              f"mm yaw {yaw_deg:+.0f} deg: the tip {gauge.height(frame, cal) * 1e3:.1f} mm over the paper",
              flush=True)


def _record_closeup_meta(meta_out: dict | None, n: int, xy, yaw_deg: float, req_yaw_deg: float,
                         fallback_reason: str | None, *, skipped: bool) -> None:
    if meta_out is None:
        return
    meta_out.update({"hold": n, "xy_m": [float(xy[0]), float(xy[1])],
                     "yaw_deg": round(float(yaw_deg), 2),
                     "requested_yaw_deg": round(float(req_yaw_deg), 2),
                     "source": "skipped" if skipped else "none"})
    if fallback_reason is not None:
        meta_out["fallback_reason"] = fallback_reason
    if skipped:
        meta_out["skip_reason"] = fallback_reason or "refused"


def _closeup_traj_refusal(kin, traj, used, stand: float, arm: str, guard, *, skin=None) -> str | None:
    """Whole-path skin, wrist-range, and Guard+tool check on an executed close-up `plan_lift` trajectory."""
    from tatbot_session import inspect as ins

    traj_q = getattr(traj, "q", None)
    if traj_q is None:
        return "trajectory has no joint waypoints"
    if hasattr(kin, "arm_model"):
        for q_row in _stride_joint_rows(traj_q):
            if not ins.wrist_in_range(kin, q_row):
                return "wrist outside wrist_range_rad"
    tip_clear = min(max(0.0, float(stand) - 0.001), 0.008)
    if (why := _path_skin_refusal(kin, traj_q, used, tip_clearance_m=tip_clear,
                                  body_clearance_m=ins.BODY_CLEARANCE_M, skin=skin,
                                  allow_escape=True)) is not None:
        return f"skin clearance failed ({why})"
    if (guard is not None and hasattr(guard, "refusal")
            and (why := guard.refusal(arm, traj_q, check_tool=True)) is not None):
        return f"guard refusal ({why})"
    return None


def _checked_closeup_lift(io, kin, direction, approach: float, motion, used, stand: float, arm: str, guard,
                          *, skin=None):
    """Plan a close-up `plan_lift` descent or lift and verify its waypoints against skin and Guard+tool."""
    from tatbot_motion import plan_lift, to_knots

    traj = to_knots(plan_lift(q_seed=io.measured(), direction=direction, distance_m=approach,
                              kin=kin, motion=motion), 100.0)
    why = _closeup_traj_refusal(kin, traj, used, stand, arm, guard, skin=skin)
    return (None, why) if why is not None else (traj, None)


def _execute_closeup_checked(io, traj, label: str) -> None:
    status, _, text = io.execute(traj)
    if status != "ok":
        raise RuntimeError(f"{label}: {status} {text}")


def _closeup_hold(io, kin, cam, used, xy, heading, cal, window, motion, cfg, args, out_dir, n, skin=None, page=None,
                  *, base_heading=None, guard=None, meta_out: dict | None = None):
    """One close-up hold (tatbot_session.closeup): a joint move over page point xy, straight down to the hover
    height at the hold's heading, frames grabbed, each put on the page through the gauge-anchored camera pose
    and kept within HOLD_RADIUS_M of the tip, then straight back up. Rotated headings require a loaded guard and
    are verified against IK, wrist_in_range, view_clear, whole-path skin clearance, path_clear and Guard+tool on
    approach, descent and lift, falling back cleanly to base_heading (with the same whole-path checks) or skipping
    the hold if 0 deg also fails. Each executed `plan_lift` descent and lift trajectory is checked against whole-path
    skin clearance and Guard+tool before `io.execute`. Returns the page image, or None when skipped or unread."""
    import cv2
    import numpy as np

    from tatbot_session import closeup, curved, gauge
    from tatbot_session import inspect as ins
    from tatbot_session.ready import joint_move

    normal = used[:3, 2]
    hover, approach = float(cfg.get("closeup_hover_m", 0.012)), float(cfg.get("closeup_approach_m", 0.040))
    # On a curved page the hover is the skin's, never under the plane's: a 30 mm drawing on a 40 mm forearm spans
    # 2.9 mm of sag and the holds' plane stands ~2 mm under the crest. Raised only: lowered toward the skin, a field
    # one hold extrapolated (1.5-1.8 mm off 10-15 mm from it) needs a rig hold first.
    stand = hover if skin is None else max(hover, curved.over_field(skin, used, xy, hover))
    q = io.measured()
    over, yaw_deg, req_yaw_deg, fallback_reason = _resolve_closeup_over(
        kin, used, xy, stand, approach, heading, base_heading, q, args, guard, n, skin=skin,
    )
    _record_closeup_meta(meta_out, n, xy, yaw_deg, req_yaw_deg, fallback_reason, skipped=over is None)
    arm_name = getattr(args, "arm", "xarm")
    if over is None:
        print(f"{time.strftime('%H:%M:%S')} [{arm_name}] close-up hold {n} over ({xy[0] * 1e3:+.1f} "
              f"{xy[1] * 1e3:+.1f}) mm: skipped ({fallback_reason})", file=sys.stderr, flush=True)
        return None
    _execute_closeup_checked(io, joint_move(kin.joint_names, q, over, max_rad_s=args.speed, rate_hz=100.0, kin=kin),
                             f"close-up hold {n}")
    descent, why = _checked_closeup_lift(io, kin, -normal, approach, motion, used, stand, arm_name, guard, skin=skin)
    if why is not None:
        _record_closeup_meta(meta_out, n, xy, yaw_deg, req_yaw_deg, f"descent trajectory refused ({why})", skipped=True)
        print(f"{time.strftime('%H:%M:%S')} [{arm_name}] close-up hold {n} over ({xy[0] * 1e3:+.1f} "
              f"{xy[1] * 1e3:+.1f}) mm: skipped descent ({why})", file=sys.stderr, flush=True)
        return None
    _execute_closeup_checked(io, descent, f"close-up hold {n}")
    try:
        time.sleep(args.settle)
        colors, _ = cam.grab_both(args.frames)
        q_m = io.measured()
        frame = gauge.measure(cam.raw_depth[0], colors[0], cam.depth_metadata, cal,
                              **({"curved": True} if skin is not None else {}))
        cv2.imwrite(str(out_dir / f"closeup-hold{n}.png"), colors[0])
        if skin is not None:   # its depth too, to read the skin again offline
            np.savez_compressed(out_dir / f"closeup-hold{n}.npz", depth_raw=cam.raw_depth[0], q=np.asarray(q_m, float),
                                meta=json.dumps(cam.depth_metadata))
        resolved = _closeup_pose(frame, colors[0], cam, kin, q_m, used, skin, cal, normal, page, args.arm)
        if resolved is None:
            print(f"close-up hold {n} yaw {yaw_deg:+.0f} deg: the wrist camera makes out no pen and paper",
                  file=sys.stderr)
            return None
        pose, here, shape, pnp_info = resolved
        if meta_out is not None:
            meta_out["source"] = "pnp" if pnp_info is not None else "gauge"
        gx, gy = ins.page_grid(window, args.px_per_mm)
        far = np.hypot(gx - xy[0], gy - xy[1]) > closeup.HOLD_RADIUS_M
        paper = (np.ones(colors[0].shape[:2], bool) if frame is None
                 else gauge.on_paper(cam.raw_depth[0], cam.depth_metadata, frame, colors[0].shape,
                                     curved=skin is not None))
        pages = []
        for img in colors:
            img = img.copy()
            img[~paper] = 0   # the cartridge, and anything else off the paper, by its depth
            page_img = ins.rectify(img, here, pose, cam.k, cam.dist, window, args.px_per_mm, surface=shape)
            page_img[far] = 0
            pages.append(page_img)
        _log_closeup_hold(args, n, xy, yaw_deg, frame, cal, pnp_info)
        stacked = ins.median_stack(pages)
        cv2.imwrite(str(out_dir / f"closeup-page{n}.png"), stacked)
        return stacked
    finally:
        lift, why = _checked_closeup_lift(io, kin, normal, approach, motion, used, stand, arm_name, guard, skin=skin)
        if why is not None:
            print(f"{time.strftime('%H:%M:%S')} [{arm_name}] close-up hold {n} lift: refused ({why})",
                  file=sys.stderr, flush=True)
            raise RuntimeError(f"close-up hold {n} lift: refused ({why})")
        _execute_closeup_checked(io, lift, f"close-up hold {n} lift")


def _closeup_skip_reason(args, program: dict, cfg: dict, gauge_path: Path) -> str | None:
    """Return why close-up holds are skipped, or None when they should run.
    On human_skin, close-up holds are skipped by default unless --closeup is passed explicitly."""
    choice = getattr(args, "closeup", None)
    if choice is False:
        return "off"
    if choice is None:
        if program.get("substrate") == "human_skin":
            return "skipped on human_skin (pass --closeup to include)"
        if not cfg.get("closeup", False):
            return "off"
    if not gauge_path.exists():
        return f"no wrist gauge fit at {gauge_path}"
    return None


def _closeup(io, kin, used, page, program, clear_m, out_dir, motion, args) -> dict | None:
    """The close-up ink inspection after the far views (tatbot_session.closeup), when enabled and a wrist gauge fit
    exists (skipped by default on human_skin unless --closeup): holds over the drawing at its heading, one page image
    of them, each stroke's ink share at the plan and at the shift that finds the most (closeup.json, closeup.png,
    closeup-overlay.png)."""
    import cv2
    import numpy as np

    from tatbot_session import closeup, config, curved, gauge
    from tatbot_session import inspect as ins

    cfg = (config.load_stack().get("page") or {}).get("inspect") or {}
    path = gauge.calibration_path(args.arm)
    if (why := _closeup_skip_reason(args, program, cfg, path)) is not None:
        print(f"{time.strftime('%H:%M:%S')} [{args.arm}] close-up: {why}", flush=True)
        return None
    cal = json.loads(path.read_text())
    skin = curved.page_skin(page, used)   # a curved page: its field over the page in use
    rows = page.get("gauge") or page.get("touches") or []
    heading = np.array(rows[0]["tcp"], float) if rows else kin.fk(io.measured())   # the drawing's own heading
    window = closeup.extent(program)
    _inspect_lift(io, kin, io.measured(), used, motion, args)
    cam = ins.open_wrist_camera(args.serial, depth=True)
    try:
        views, holds_meta = [], []
        self_gap = _inspect_self_gap(args.arm, motion)
        guard = getattr(self_gap, "guard", None)
        cam_offset = _camera_offset_tcp(kin, args.arm, io.measured(), cal, ins.camera_frame(args.arm))
        holds_xy = closeup.holds(program, float(cfg.get("closeup_step_m", 0.012)))
        plan = closeup.hold_headings(holds_xy, used, heading, skin, cam_offset)
        has_fiducials = bool(isinstance(page, dict) and (page.get("constellation") or {}).get("fiducials"))
        for n, (xy, hold_heading) in enumerate(plan):
            hold_meta: dict = {}
            v = _closeup_hold(io, kin, cam, used, xy, hold_heading, cal, window, motion, cfg, args, out_dir, n, skin,
                              page=page, base_heading=heading, guard=guard, meta_out=hold_meta)
            holds_meta.append(hold_meta)
            if v is not None:
                views.append(v)
            elif n == 0 and not has_fiducials and hold_meta.get("source") != "skipped":
                # If hold 0 could not read the pen/skin (not safety-skipped) and no constellation exists, skip rest.
                break
    finally:
        cam.close()
    if not views:
        return None
    image = ins.median_stack(views)
    valid = (image.max(axis=2) > 0) & closeup.in_clear(window, args.px_per_mm, clear_m)   # no printed border
    result = closeup.coverage(program, closeup.ink_score(image, valid, args.px_per_mm), valid, window, args.px_per_mm,
                              tol_m=float(cfg.get("closeup_tol_m", 0.0015)))
    cv2.imwrite(str(out_dir / "closeup.png"), image)
    cv2.imwrite(str(out_dir / "closeup-overlay.png"), closeup.overlay(image, result, program, window, args.px_per_mm))
    (out_dir / "closeup.json").write_text(json.dumps({"window_m": window, "px_per_mm": args.px_per_mm,
                                                      "holds": len(views), "holds_meta": holds_meta, **result},
                                                     indent=1))
    shift = result["best_shift_m"]
    for rid, r in result["resources"].items():
        best = result["at_best_shift"]["resources"][rid]
        seen = r.get("seen", 1.0)
        if r["ink"] is None:
            plan_txt = "unseen"
        elif seen < 0.995:
            plan_txt = f"{r['ink_of_plan'] * 100:.0f}% of the plan ({r['ink'] * 100:.0f}% of {seen * 100:.0f}% seen)"
        else:
            plan_txt = f"{r['ink'] * 100:.0f}% of the plan"
        print(f"{time.strftime('%H:%M:%S')} [{args.arm}] close-up {rid}: ink along {plan_txt}; "
              + ("no shift finds more" if best["ink"] is None or not any(shift)
                 else f"{best['ink'] * 100:.0f}% {shift[0] * 1e3:+.1f} {shift[1] * 1e3:+.1f} mm off it"),
              flush=True)
    return {"resources": result["resources"], "best_shift_m": shift}


def _strokes_centre(program: dict):
    """The middle of the strokes' box on the page, metres; the page's own for a drawing with none."""
    import numpy as np

    strokes = [p for op in program["ops"] if op.get("op") == "stroke" for p in op["points_m"]]
    return (np.min(strokes, axis=0) + np.max(strokes, axis=0)) / 2 if strokes else np.zeros(2)


def _inspect(node: Node, args) -> int:
    """Hover the wrist D405 over a finished drawing and write page-frame views of it (tatbot_session.inspect):
    lift the pen, move to a few camera poses looking down the page normal, grab frames, rectify each onto
    the page with the plan drawn over it. The drawing is the newest ros-draw run unless --run names one. With --photo,
    one view with the pen off the design, on the page where its stickers are now, cut to the design and written to that path."""
    import threading

    import numpy as np
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from sensor_msgs.msg import JointState
    from tatbot_description import robot_description
    from tatbot_motion import Kinematics, load_motion

    from tatbot_session import config, curved
    from tatbot_session import inspect as ins
    from tatbot_session.arm import ArmIO

    root = Path(args.logs).expanduser()
    run = ins.newest_run(root, args.run)
    if run is None:
        print(f"no draw run with page.json under {root}", file=sys.stderr)
        return 2
    page = json.loads((run / "page.json").read_text())
    program = json.loads((run / "program.json").read_text())
    if "used" not in page:
        print(f"{run.name}: its page set-up never finished, so there is no page to look at", file=sys.stderr)
        return 2
    used = np.array(page["used"], dtype=float)
    stack_page = config.load_stack().get("page") or {}
    clear, size = stack_page["clear_m"], stack_page["size_m"]
    if _goal_running(node, args.arm):
        print(f"{args.arm}: a trajectory goal is running (a draw or touch); inspect after it ends", file=sys.stderr)
        return 1
    group = ReentrantCallbackGroup()
    io = ArmIO(node, args.arm, group)
    node.create_subscription(JointState, names.JOINT_STATES_TOPIC, io.on_joint_state, 20, callback_group=group)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    out_dir = run / "inspect" / time.strftime("%Y%m%dT%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    cam = None
    guard = None
    skin = None
    motion = None
    rest_refused = None
    try:
        kin = Kinematics(robot_description(None, arms=(args.arm,)), args.arm)
        motion = load_motion()
        frame = ins.camera_frame(args.arm)
        q = io.measured()
        io.wait(lambda: bool(io.safety), timeout=2.0)
        if io.latched:
            print(f"{args.arm}: latched ({io.latch_text()}); decide first", file=sys.stderr)
            return 1
        if getattr(args, 'depth_only', False):
            from tatbot_cli.ros_depth import stationary

            stationary(node, io, kin, page, out_dir, args)
            return 0
        from tatbot_session import gauge

        if (used := _page_to_view(node, page, used, group, args)) is None:
            return 3
        skin = curved.page_skin(page, used)
        guard = getattr(_inspect_self_gap(args.arm, motion), "guard", None)
        will_closeup = _closeup_skip_reason(args, program, stack_page.get("inspect") or {},
                                            gauge.calibration_path(args.arm)) is None
        mode = "far views + close-up" if will_closeup else "far views only"
        print(f"{time.strftime('%H:%M:%S')} [{args.arm}] post-draw inspect starting ({mode}, {max(1, args.poses)} poses)",
              flush=True)
        _inspect_lift(io, kin, q, used, motion, args)
        cam = ins.open_wrist_camera(args.serial)
        centre = _strokes_centre(program)
        extent = ins.page_extent(size)
        # A curved page's far views go onto its skin (curved.page_skin), as the close-up's do: on its plane, 3 mm of
        # relief seen 20-50 deg off the normal moved the ink 1.1-3.6 mm against an ink gate of 3 mm.
        views, poses = _inspect_views(io, kin, cam, used, centre, extent, frame, out_dir, args, skin=skin,
                                      photo_of=program if getattr(args, "photo", "") else None)
        picture = _write_photo(views, program, extent, args)
        if views:   # none reachable (a design on the arm's own side of the page): the close-up still looks
            gate = stack_page.get("inspect") or {}
            # the views aim at the design's centre: the ink's shift is measured there
            analysis = ins.analyse(views, program, clear, extent, args.px_per_mm,
                                   ink_prior_m=gate.get("ink_prior_m"), ink_gate_m=float(gate.get("ink_gate_m", 0.003)),
                                   centre_m=centre)
            ins.write_inspection(out_dir, views, analysis, program, clear, extent, args.px_per_mm)
        meta = {"run": run.name, "camera": {"serial": cam.serial, "k": cam.k.tolist(), "dist": cam.dist.tolist(),
                                             "model": cam.model, "frame": frame},
                "base_from_page": used.tolist(), "extent_m": list(extent), "px_per_mm": args.px_per_mm, "poses": poses}
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
        cam.close()
        cam = None
        close = _closeup(io, kin, used, page, program, clear, out_dir, motion, args)
    finally:
        if cam is not None:
            cam.close()
        if not getattr(args, "depth_only", False):
            rest_refused = _rest(io, kin if "kin" in locals() else None, args,
                                 guard=guard, used=used, skin=skin, motion=motion)
        executor.shutdown(timeout_sec=1.0)
        spinner.join(timeout=2.0)
    ok = (bool(views) or close is not None) and rest_refused is None
    summary = {"ok": ok, "dir": str(out_dir),
               "overlays": [str(out_dir / f"overlay{n}.png") for n in range(len(views or []))],
               "poses": len(poses), "closeup": close, "photo": picture,
               **({} if rest_refused is None else {"rest_refused": rest_refused})}
    print(json.dumps(summary))
    return 0 if ok else 1


def _views_page(args) -> dict:
    """What the views aim by: {"points" (page m), "pages" (base_from_page each), "run", "page" (its record)}.
    With --points, targets those points on the page of the newest set-up (or --run's); no points, no page: the view
    where the arm stands. ValueError on a bad label, point or page."""
    from tatbot_session import views

    if not views.LABEL.fullmatch(Path(args.out).name):
        raise ValueError(f"--out {args.out}: its last part names the views, letters, digits and _ . - only")
    points = [(x / 1000.0, y / 1000.0) for x, y in views.points_mm(args.points)]
    if not points:
        return {"points": [], "pages": [], "run": None, "page": {}}
    run = views.page_run(Path(args.logs), args.run)
    used, page = views.page_record(run)
    return {"points": points, "pages": [used], "run": run, "page": page}


def _views_overhead(args, out_dir, write) -> dict:
    """The overhead D555's view (views.overhead) through its owner's capture on the bus."""
    from tatbot_bridge import capture
    from tatbot_description import repo_root

    from tatbot_session import views

    camera = capture.Camera(repo_root(None))
    try:
        return views.overhead(camera, args.frames, out_dir=out_dir, write=write, now_ns=time.time_ns, depth=args.depth)
    finally:
        camera.close()


def _views(node: Node, args) -> int:
    """The lab's views (tatbot_session.views): with --overhead the overhead D555 first, then (unless --no-wrist)
    every wrist D405 photographs the targets from _views_page. With no targets it captures the current pose.
    Frames and views.json go into --out."""
    import cv2
    import numpy as np

    if not (args.wrist or args.overhead):
        print("views: --no-wrist leaves only the overhead: add --overhead", file=sys.stderr)
        return 2
    try:
        aim = _views_page(args)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    write = lambda path, image: cv2.imwrite(str(path), image)   # noqa: E731
    meta = {"label": out_dir.name, "arm": args.arm, "page_run": aim["run"].name if aim["run"] else None,
            "base_from_page": [np.asarray(p).tolist() for p in aim["pages"]], "points_m": [list(p) for p in aim["points"]],
            "frames": args.frames, "views": [], "cameras": {}, "overhead": None,
            "taken": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if args.overhead:
        try:
            meta["overhead"] = _views_overhead(args, out_dir, write)
        except Exception as error:
            print(f"views: no overhead capture: {error}", file=sys.stderr)
            return 1
    if args.wrist:
        code = _views_wrist(node, args, aim, out_dir, write, meta)
        if code:
            if meta.get("rest_refused") is not None:
                (out_dir / "views.json").write_text(json.dumps(meta, indent=1) + "\n")
                print(json.dumps({"ok": False, "dir": str(out_dir), "views": len(meta["views"]),
                                  "cameras": sorted(meta["cameras"]), "overhead": meta["overhead"] is not None,
                                  "page_run": meta["page_run"], "rest_refused": meta["rest_refused"]}))
            return code
    (out_dir / "views.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"ok": True, "dir": str(out_dir), "views": len(meta["views"]), "cameras": sorted(meta["cameras"]),
                      "overhead": meta["overhead"] is not None, "page_run": meta["page_run"]}))
    return 0


def _views_wrist(node: Node, args, aim: dict, out_dir, write, meta) -> int:
    """The wrist views into `meta` (views, cameras): the holds over every page's points (`aim`, _views_page), or the
    view where the arm stands."""
    import threading

    import wrist_cameras
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from sensor_msgs.msg import JointState
    from tatbot_description import repo_root, robot_description
    from tatbot_motion import Kinematics, load_motion

    from tatbot_session import curved, views
    from tatbot_session import inspect as ins
    from tatbot_session.arm import ArmIO

    if _goal_running(node, args.arm):
        print(f"{args.arm}: a trajectory goal is running (a draw or touch); take views after it ends", file=sys.stderr)
        return 1
    group = ReentrantCallbackGroup()
    io = ArmIO(node, args.arm, group)
    node.create_subscription(JointState, names.JOINT_STATES_TOPIC, io.on_joint_state, 20, callback_group=group)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    cameras, kin, motion, guard, rest_used, rest_skin = {}, None, None, None, None, None
    rest_refused = None
    try:
        rest_used = aim["pages"][0] if aim["pages"] else None
        rest_skin = curved.page_skin(aim["page"], rest_used) if rest_used is not None else None
        kin = Kinematics(robot_description(None, arms=(args.arm,)), args.arm)
        io.wait(lambda: bool(io.safety), timeout=2.0)
        if io.latched:
            print(f"{args.arm}: latched ({io.latch_text()}); decide first", file=sys.stderr)
            return 1
        cfg = (config.load_stack().get("page") or {}).get("inspect") or {}
        hover = args.hover if args.hover is not None else float(cfg.get("closeup_hover_m", 0.012))
        approach = float(cfg.get("closeup_approach_m", 0.040))
        aims = views.targets(aim["pages"], aim["points"])
        over = (views.plan(kin, aims, views.heading(aim["page"], kin.fk(io.measured())), io.measured(),
                           height_m=hover + approach) if aims else [])
        for camera in wrist_cameras.mounted_for_arm(repo_root(None), args.arm):
            cameras[camera["role"]] = ins.open_wrist_camera(camera["serial"], depth=args.depth,
                                                            profile=args.wrist_profile)
        if not cameras:
            print(f"{args.arm}: carries no wrist camera (vision.toml)", file=sys.stderr)
            return 2
        if aims:
            motion = load_motion()
            guard = getattr(_inspect_self_gap(args.arm, motion), "guard", None)
            _inspect_lift(io, kin, io.measured(), aims[0][0], motion, args)
            records = views.capture(io, kin, cameras, [used for used, _ in aims], over, approach_m=approach,
                                    motion=motion, frames=args.frames, settle_s=args.settle, speed_rad_s=args.speed,
                                    out_dir=out_dir, write=write)
        else:
            records = views.rest_view(io, kin, cameras, frames=args.frames, out_dir=out_dir, write=write,
                                      arm=args.arm, reference_z_mm=getattr(args, "reference_z_mm", None))
        meta.update(views=records, wrist_profile=args.wrist_profile, cameras={role: {"serial": cam.serial, "k": cam.k.tolist(), "dist": cam.dist.tolist()}
                                            for role, cam in cameras.items()})
    except (RuntimeError, ValueError) as error:
        print(f"views: {error}", file=sys.stderr)
        return 1
    finally:
        for cam in cameras.values():
            cam.close()
        if aim["pages"]:
            rest_refused = _rest(io, kin, args, guard=guard, used=rest_used, skin=rest_skin, motion=motion)
            if rest_refused is not None:
                meta["rest_refused"] = rest_refused
        executor.shutdown(timeout_sec=1.0)
        spinner.join(timeout=2.0)
    return int(rest_refused is not None)


def _jog(node: Node, args) -> int:
    """A quintic move of one joint by --delta from its measured position (ready.joint_move), through the
    arm's trajectory controller; an e-stop press mid-jog holds the arm like any goal. Bench M0."""
    import threading

    import numpy as np
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from sensor_msgs.msg import JointState
    from tatbot_description import arm_model, robot_description
    from tatbot_motion import Kinematics

    from tatbot_session.arm import ArmIO
    from tatbot_session.ready import joint_move

    joints = arm_model.for_arm(args.arm).n
    if not 0 <= args.joint < joints:
        print(f"--joint is 0-{joints - 1}, in controller order (rad)", file=sys.stderr)
        return 2
    if _goal_running(node, args.arm):
        print(f"{args.arm}: a trajectory goal is running (a draw or touch); jog after it ends", file=sys.stderr)
        return 1
    group = ReentrantCallbackGroup()
    io = ArmIO(node, args.arm, group)
    node.create_subscription(JointState, names.JOINT_STATES_TOPIC, io.on_joint_state, 20, callback_group=group)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        kin = Kinematics(robot_description(None, arms=(args.arm,)), args.arm)
        q0 = io.measured()
        io.wait(lambda: bool(io.safety), timeout=2.0)
        q1 = q0.copy()
        q1[args.joint] += args.delta
        traj = joint_move(kin.joint_names, q0, q1, max_rad_s=args.speed or 0.02,
                          rate_hz=100.0, kin=kin)
        tip_mm = float(np.linalg.norm(kin.fk(q1)[:3, 3] - kin.fk(q0)[:3, 3]) * 1000)
        print(f"{time.strftime('%H:%M:%S')} [{args.arm}] jog {kin.joint_names[args.joint]} {args.delta:+.4f} over "
              f"{traj.t[-1]:.1f} s: tip moves {tip_mm:.1f} mm", flush=True)
        status, _, text = io.execute(traj)
        q2 = io.measured()
        print(json.dumps({"ok": status == "ok", "status": status, "text": text, "joint": kin.joint_names[args.joint],
                          "delta": args.delta, "moved": float(q2[args.joint] - q0[args.joint]),
                          "tip_moved_mm": round(float(np.linalg.norm(kin.fk(q2)[:3, 3] - kin.fk(q0)[:3, 3])) * 1000, 2),
                          "latched": io.latched, "latch_reason": io.latch_text(), "q_before": q0.tolist(),
                          "q_after": q2.tolist()}))
        return 0 if status == "ok" else 1
    finally:
        executor.shutdown(timeout_sec=1.0)
        spinner.join(timeout=2.0)


def _decide(node: Node, args) -> int:
    client = node.create_client(Decide, names.DECIDE_SERVICE)
    if not client.wait_for_service(timeout_sec=10.0):
        print(f"{names.DECIDE_SERVICE}: no server (is the stack up?)", file=sys.stderr)
        return 1
    future = client.call_async(Decide.Request(arm=args.arm, decision=DECISIONS[args.decision]))
    _spin(node, future, 60.0)
    response = future.result()
    if response is None:
        print("no answer", file=sys.stderr)
        return 1
    print(json.dumps({"accepted": response.accepted, "reason": response.reason}))
    return 0 if response.accepted else 1


# /tatbot/safety carries every arm on each 20 Hz tick (node._publish_safety): this long after the first message
# holds them all. A fixed 2 s wait made every probe, wake and ready step 2 s slower (2026-11-18).
STATUS_SETTLE_S = 0.25


def _status(node: Node, args) -> int:
    states: dict[str, SafetyState] = {}
    node.create_subscription(SafetyState, names.SAFETY_TOPIC, lambda m: states.__setitem__(m.arm, m), 10)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
        if states:
            deadline = min(deadline, time.monotonic() + STATUS_SETTLE_S)
    rows = {arm: {"estop_source": s.estop_source, "estop_ok": s.estop_ok, "estop_age_s": round(s.estop_age_s, 3),
                  "latched": s.latched, "latch_reason": LATCH_TEXT.get(s.latch_reason, s.latch_reason),
                  "guard_mode": s.guard_mode, "probe_triggered": s.probe_triggered, "landing": s.landing,
                  "landed": s.landed, "controller_error": s.controller_error, "machine_off": s.machine_off,
                  "machine_powered": s.machine_powered, "machine_reply_age_s": round(s.machine_reply_age_s, 3),
                  "rt_period_max_ms": round(s.rt_period_max_ms, 3)}
            for arm, s in sorted(states.items())}
    if args.json:
        print(json.dumps({"safety": rows}))
    else:
        for arm, row in rows.items():
            print(arm, " ".join(f"{k}={v}" for k, v in row.items()))
        if not rows:
            print("no /tatbot/safety (is the stack up?)")
    return 0 if rows else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tatbot_session client")
    sub = parser.add_subparsers(dest="verb", required=True)
    p = sub.add_parser("draw")
    p.add_argument("program")
    p.set_defaults(arm="xarm")
    p.add_argument("--from-op", default="")
    p.add_argument("--run-id", default="")
    p = sub.add_parser("touch")
    p.set_defaults(arm="xarm")
    p.add_argument("--start", type=float, nargs=3, metavar=("X", "Y", "Z"),
                   help="one touch from this tcp position in <arm>/base_link (m), at the tool's measured orientation")
    p.add_argument("--rpy", type=float, nargs=3, metavar=("R", "P", "Y"),
                   help="the tcp's orientation at the start (URDF roll-pitch-yaw in <arm>/base_link, rad; pi 0 yaw points "
                        "the tool straight down); default the measured one")
    p.add_argument("--direction", type=float, nargs=3, metavar=("DX", "DY", "DZ"), default=(0.0, 0.0, -1.0))
    p.add_argument("--prior", type=float, default=0.0, help="the expected contact this far along the direction, m")
    p.add_argument("--probe", action="store_true", help="the station probe's guard (a touch needs --prior)")
    p.add_argument("--move", action="store_true", help="no touch: travel to --start and hold there")
    p.add_argument("--speed", type=float, default=0.0, help="the slow leg, m/s (0: motion.yaml)")
    p.add_argument("--max-travel", dest="max_travel", type=float, default=0.0, help="m (0: motion.yaml)")
    p = sub.add_parser("inspect")
    p.add_argument("--depth-only", action="store_true", help="capture native depth at the current held pose; no motion")
    p.set_defaults(arm="xarm")
    p.add_argument("--run", default="", help="a ros-draw run id (default: the newest)")
    p.add_argument("--logs", default="~/tatbot-logs/ros-draw")
    p.add_argument("--serial", default="", help="the wrist D405 (default: stack.yaml page.locate.camera's)")
    p.add_argument("--clearance", type=float, default=0.015, help="pen tip over the page at least, m")
    p.add_argument("--lift", type=float, default=0.040, help="lift the pen to this height first, m")
    p.add_argument("--poses", type=int, default=3)
    p.add_argument("--side-margin", dest="side_margin", type=float, default=None,
                   help="optional legacy base-y margin keeping camera and wrist links on the arm's side of the design, "
                        "m (omitted when unset on single-arm stacks with a loaded Guard; pass explicitly, including 0, "
                        "to enforce the legacy side split)")
    p.add_argument("--frames", type=int, default=5)
    p.add_argument("--settle", type=float, default=0.8)
    p.add_argument("--speed", type=float, default=0.3, help="joint speed, rad/s")
    p.add_argument("--px-per-mm", dest="px_per_mm", type=float, default=10.0)
    p.add_argument("--no-rest", dest="rest", action="store_false", help="stay at the last camera pose")
    p.add_argument("--photo", default="", metavar="PATH",
                   help="write one picture of the drawing for the person who asked: the pen off it, no close-up holds")
    closeup_group = p.add_mutually_exclusive_group()
    closeup_group.add_argument("--closeup", dest="closeup", action="store_const", const=True, default=None,
                               help="run close-up ink holds after the far views (required to opt in on human_skin)")
    closeup_group.add_argument("--no-closeup", dest="closeup", action="store_const", const=False,
                               help="skip close-up ink holds (page.inspect.closeup) after the far views "
                                    "(already the default on human_skin)")
    p = sub.add_parser("views")
    p.add_argument("--reference-z-mm", type=float)
    p.add_argument("--wrist-profile", choices=("precision", "live"), default="precision")
    p.set_defaults(arm="xarm")
    p.add_argument("--out", required=True, help="where the frames and views.json go; its name labels the views")
    p.add_argument("--points", default="", help="wrist targets in page mm, e.g. '--points=-10,0;10,0'. "
                                                "Omit for one view from the current pose")
    p.add_argument("--run", default="", help="the ros-draw or ros-touch run whose page to aim by "
                                             "(default the newest finished page set-up)")
    p.add_argument("--logs", default="~/tatbot-logs", help="the log root holding ros-draw and ros-touch")
    p.add_argument("--frames", type=int, default=9)
    p.add_argument("--settle", type=float, default=0.8)
    p.add_argument("--speed", type=float, default=0.3, help="joint speed, rad/s")
    p.add_argument("--lift", type=float, default=0.040, help="lift the pen to this height first, m")
    p.add_argument("--no-rest", dest="rest", action="store_false", help="stay at the last view")
    p.add_argument("--hover", type=float, default=None, help="the pen's height over the page at a hold, m (default "
                                                            "page.inspect.closeup_hover_m, 0.012)")
    p.add_argument("--overhead", action="store_true", help="the overhead D555's view too, taken first")
    p.add_argument("--no-wrist", dest="wrist", action="store_false", help="no wrist views: the arm is not used")
    p.add_argument("--depth", action="store_true", help="each wrist view's depth too, beside its frame as the tracker "
                                                       "keeps a hover's (vNN-role.npz)")
    p = sub.add_parser("jog")
    p.set_defaults(arm="xarm")
    p.add_argument("--joint", type=int, required=True, help="a joint in controller order: rad")
    p.add_argument("--delta", type=float, required=True, help="rad")
    p.add_argument("--speed", type=float, default=None, help="peak speed: rad/s (default 0.02)")
    p = sub.add_parser("decide")
    p.set_defaults(arm="xarm")
    p.add_argument("decision", choices=sorted(DECISIONS))
    p = sub.add_parser("land")
    p.set_defaults(arm="xarm")
    p.add_argument("--run", default="", help="the ros-draw or ros-touch run whose page to guard against "
                                             "(default: the latest run's page set-up, if usable)")
    p.add_argument("--logs", default="~/tatbot-logs", help="the log root holding ros-draw and ros-touch")
    p.add_argument("--speed", type=float, default=0.3, help="pre-land rest transit joint speed, rad/s")
    sub.add_parser("wake").set_defaults(arm="xarm")
    sub.add_parser("cancel")
    sub.add_parser("status").add_argument("--json", action="store_true")
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv if argv is None else argv)[1:])
    rclpy.init(args=argv, signal_handler_options=SignalHandlerOptions.NO)
    # All three, SIGINT too: a job a script starts in the background inherits SIGINT ignored.
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _interrupt)
    node = rclpy.create_node("tatbot_session_client")
    if args.verb in ("draw", "touch"):
        node.create_subscription(Event, names.EVENTS_TOPIC, _print_event, 50)
    try:
        return {"draw": _draw, "touch": _touch, "jog": _jog, "inspect": _inspect, "views": _views, "decide": _decide,
                "land": _land, "wake": _wake, "cancel": _cancel_all, "status": _status}[args.verb](node, args)
    finally:
        try:
            node.destroy_node()
            rclpy.try_shutdown()
        except RuntimeError as exc:   # the verb's result stands: rmw_zenoh's session close timed out after a jog's ok
            print(f"middleware shutdown: {exc}", file=sys.stderr)   # (2026-10-21), and the exit said it failed

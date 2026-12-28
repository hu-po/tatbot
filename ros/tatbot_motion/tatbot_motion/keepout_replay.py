"""Offline replay of recorded `ros-draw` trajectories against calibrated workspace keep-outs.

Reads commanded trajectory goals (`goals.jsonl` or ROS 2 bag `/tatbot/goals`) or measured `/joint_states`
(with configurable decimation stride), evaluates each segment through `tatbot_motion.collision.Guard` with
`load_keepouts(inflate=False)` and/or `load_keepouts(inflate=True)` (plus optional station parts), and
reports per-segment and per-run minimum clearances and guard refusals.

Pure Python + numpy + pinocchio/coal; ROS 2 bag dependencies (`rosbag2_py`, `rclpy.serialization`,
`rosidl_runtime_py.utilities`) are imported lazily only when opening an MCAP/rosbag2 recording.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml

from tatbot_motion import (
    PHASE_DESCEND,
    PHASE_DRAW,
    PHASE_LIFT,
    PHASE_SETTLE,
    PHASE_TOUCH,
    PHASE_TRAVEL,
    load_motion,
)
from tatbot_motion.collision import FIXED_BODIES, RIG_KEEPOUTS, Guard, load_keepouts
from tatbot_motion.station import StationFix, StationTouch, inkcap_rims, palette_files, station_world_parts
from tatbot_motion.station import parts as station_parts

DEFAULT_KEEPOUTS = RIG_KEEPOUTS
DEFAULT_OBSTACLE_MARGIN_M = 0.010

PHASE_NAMES = {
    0: "idle",
    PHASE_TRAVEL: "travel",
    PHASE_DESCEND: "descend",
    PHASE_SETTLE: "settle",
    PHASE_DRAW: "draw",
    PHASE_LIFT: "lift",
    PHASE_TOUCH: "touch",
}


@dataclass(frozen=True)
class TrajectorySegment:
    """One recorded trajectory segment (a commanded goal or a `/joint_states` trace) in controller joint order."""

    index: int
    label: str
    source: str
    q: np.ndarray
    op: str = ""
    phases: tuple[tuple[float, int], ...] = ()
    duration_s: float = 0.0


@dataclass(frozen=True)
class PartClearance:
    """Closest approach of the arm's checked bodies to one obstacle or keep-out along a segment."""

    part: str
    group: str
    body: str
    distance_m: float
    raw_m: float
    start_m: float
    row: int | None = None


@dataclass(frozen=True)
class SegmentReport:
    """Guard verdict and tightest clearances for one trajectory segment."""

    index: int
    label: str
    source: str
    op: str
    samples: int
    duration_s: float
    refusal: str | None
    min_clearance: PartClearance | None
    group_min: dict[str, PartClearance]
    part_min: dict[str, PartClearance]


@dataclass(frozen=True)
class ModeReport:
    """Replay summary for one keep-out configuration (`inflate=False` or `inflate=True`)."""

    inflate: bool
    include_station: bool
    obstacle_margin_m: float
    segments: list[SegmentReport]
    refusal_count: int
    min_clearance: PartClearance | None
    min_segment_index: int | None
    min_segment_label: str
    group_min: dict[str, PartClearance]


@dataclass(frozen=True)
class RunReport:
    """Full replay report for one recorded run directory or trajectory source."""

    run: str
    source: str
    segment_count: int
    sample_count: int
    modes: dict[str, ModeReport]


def load_keepout_groups(spec_path: str | Path) -> dict[str, str]:
    """Map each obstacle id in a keep-out YAML spec to its declared group (default `'keepout'`)."""
    spec = yaml.safe_load(Path(spec_path).read_text(encoding="utf-8")) or {}
    return {str(row["id"]): str(row.get("group") or "keepout") for row in spec.get("obstacles") or () if "id" in row}


def validate_trajectory(rows, dof: int, *, context: str = "trajectory") -> np.ndarray:
    """Validate a `(N, dof)` finite joint trajectory array; raise `ValueError` on empty or malformed data."""
    try:
        arr = np.asarray(rows, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: trajectory rows are not numeric") from exc
    if arr.ndim != 2:
        raise ValueError(f"{context}: expected 2-D joint array (N, {dof}), got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{context}: trajectory is empty")
    if arr.shape[1] != dof:
        raise ValueError(f"{context}: expected {dof} joints per sample, got {arr.shape[1]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{context}: trajectory contains non-finite joint values")
    return arr


def _parse_goal_tag(raw_tag: str) -> tuple[str, tuple[tuple[float, int], ...]]:
    """Decode `/tatbot/goals` `header.frame_id` or `goals.jsonl` `tag` JSON into `(op, phases)`."""
    if not raw_tag:
        return "", ()
    try:
        data = json.loads(raw_tag)
    except json.JSONDecodeError:
        return "", ()
    if not isinstance(data, dict):
        return "", ()
    op = str(data.get("op") or "")
    phases: list[tuple[float, int]] = []
    for entry in data.get("phases") or ():
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            phases.append((float(entry[0]), int(entry[1])))
    return op, tuple(phases)


def _format_goal_label(index: int, op: str, phases: tuple[tuple[float, int], ...]) -> str:
    names = [PHASE_NAMES.get(code, f"p{code}") for _, code in phases]
    phase_str = "->".join(names) if names else "goal"
    return f"goal {index} {op} ({phase_str})" if op else f"goal {index} ({phase_str})"


def positive_stride(value, name: str = "stride") -> int:
    """A decimation stride: a positive integer, else ValueError naming it. The CLI refuses one at parse time
    (exit 2); the Python entry points refuse it here rather than read every row as if it were 1."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, not {value!r}")
    return int(value)


def _decimate(arr: np.ndarray, stride: int) -> np.ndarray:
    """Keep every `stride`-th row plus always the final row so endpoints are never dropped."""
    if stride <= 1 or len(arr) <= 2:
        return arr
    indices = list(range(0, len(arr), stride))
    if indices[-1] != len(arr) - 1:
        indices.append(len(arr) - 1)
    return arr[indices]


def load_goals_jsonl(path: str | Path, dof: int, *, stride: int = 1) -> list[TrajectorySegment]:
    """Read commanded goals from a `goals.jsonl` file (`session.goal_log: true`), every `stride`-th row of each
    (a positive integer; ValueError otherwise) and its last."""
    stride = positive_stride(stride)
    p = Path(path)
    segments: list[TrajectorySegment] = []
    for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}:{lineno}: malformed JSON") from exc
        if not isinstance(row, dict) or "q" not in row:
            raise ValueError(f"{p}:{lineno}: missing 'q' joint array")
        q = _decimate(validate_trajectory(row["q"], dof, context=f"{p}:{lineno}"), stride)
        op, phases = _parse_goal_tag(str(row.get("tag") or ""))
        op = op or str(row.get("op") or "")
        times = row.get("t") or ()
        dur = float(times[-1]) - float(times[0]) if len(times) >= 2 else (float(times[-1]) if times else 0.0)
        idx = len(segments)
        segments.append(
            TrajectorySegment(
                index=idx,
                label=_format_goal_label(idx, op, phases),
                source="goals.jsonl",
                q=q,
                op=op,
                phases=phases,
                duration_s=max(dur, 0.0),
            )
        )
    if not segments:
        raise ValueError(f"{p}: no goals recorded")
    return segments


def _joint_order_map(msg_names: Iterable[str], expected_names: list[str]) -> list[int] | None:
    index = {str(name): i for i, name in enumerate(msg_names)}
    if not all(name in index for name in expected_names):
        return None
    return [index[name] for name in expected_names]


def _resolve_bag_uri(path: Path) -> Path | None:
    if path.is_file() and path.suffix == ".mcap":
        return path
    if (path / "metadata.yaml").is_file() or any(path.glob("*.mcap")):
        return path
    bag = path / "bag"
    if bag.is_dir() and ((bag / "metadata.yaml").is_file() or any(bag.glob("*.mcap"))):
        return bag
    return None


def _open_bag_reader(bag_uri: Path):
    """Open a ROS 2 MCAP bag lazily; raises ImportError if ROS 2 bag packages are absent."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_uri), storage_id="mcap"),
        rosbag2_py.ConverterOptions("", ""),
    )
    topics = {t.name: t.type for t in reader.get_all_topics_and_types()}
    return rosbag2_py, reader, topics, deserialize_message, get_message


def load_bag_goals(bag_uri: Path, expected_joints: list[str], *, stride: int = 1) -> list[TrajectorySegment]:
    """Read commanded `/tatbot/goals` messages from a ROS 2 MCAP bag, decimated as load_goals_jsonl's."""
    stride = positive_stride(stride)
    rosbag2_py, reader, topics, deserialize_message, get_message = _open_bag_reader(bag_uri)
    if "/tatbot/goals" not in topics:
        return []
    reader.set_filter(rosbag2_py.StorageFilter(topics=["/tatbot/goals"]))
    msg_cls = get_message(topics["/tatbot/goals"])
    segments: list[TrajectorySegment] = []
    while reader.has_next():
        _, data, _ = reader.read_next()
        msg = deserialize_message(data, msg_cls)
        order = _joint_order_map(msg.joint_names, expected_joints)
        if order is None or not msg.points:
            continue
        rows = [[float(pt.positions[i]) for i in order] for pt in msg.points if len(pt.positions) > max(order)]
        if not rows:
            continue
        q = _decimate(validate_trajectory(rows, len(expected_joints), context=f"{bag_uri}:/tatbot/goals"), stride)
        op, phases = _parse_goal_tag(str(msg.header.frame_id or ""))
        last_t = msg.points[-1].time_from_start
        dur = float(last_t.sec) + float(last_t.nanosec) * 1e-9
        idx = len(segments)
        segments.append(
            TrajectorySegment(
                index=idx,
                label=_format_goal_label(idx, op, phases),
                source="/tatbot/goals",
                q=q,
                op=op,
                phases=phases,
                duration_s=max(dur, 0.0),
            )
        )
    return segments


def _joint_sample(msg, expected_joints: list[str], order: list[int] | None) -> tuple[list[int] | None, list[float] | None]:
    if order is None:
        order = _joint_order_map(msg.name, expected_joints)
    if order is None or len(msg.position) <= max(order):
        return order, None
    return order, [float(msg.position[i]) for i in order]


def load_bag_joint_states(bag_uri: Path, expected_joints: list[str], *, stride: int = 10) -> list[TrajectorySegment]:
    """Read measured `/joint_states` from a ROS 2 MCAP bag as one segment of every `stride`-th sample (a positive
    integer; ValueError otherwise) and the last."""
    step = positive_stride(stride)
    rosbag2_py, reader, topics, deserialize_message, get_message = _open_bag_reader(bag_uri)
    if "/joint_states" not in topics:
        return []
    reader.set_filter(rosbag2_py.StorageFilter(topics=["/joint_states"]))
    msg_cls = get_message(topics["/joint_states"])
    rows: list[list[float]] = []
    first_ns: int | None = None
    last_ns: int | None = None
    seen = 0
    order: list[int] | None = None
    while reader.has_next():
        _, data, ts_ns = reader.read_next()
        keep = seen % step == 0 or not reader.has_next()
        seen += 1
        if not keep:
            continue
        order, sample = _joint_sample(deserialize_message(data, msg_cls), expected_joints, order)
        if sample is None:
            continue
        first_ns = int(ts_ns) if first_ns is None else first_ns
        last_ns = int(ts_ns)
        rows.append(sample)
    if not rows:
        return []
    q = validate_trajectory(rows, len(expected_joints), context=f"{bag_uri}:/joint_states")
    dur = 0.0 if first_ns is None or last_ns is None else max((last_ns - first_ns) * 1e-9, 0.0)
    return [TrajectorySegment(index=0, label="joint_states", source="/joint_states", q=q, duration_s=dur)]


def load_run_segments(
    target: str | Path,
    arm: str = "xarm",
    *,
    source: str = "auto",
    goal_stride: int = 1,
    joint_state_stride: int = 10,
) -> tuple[str, list[TrajectorySegment]]:
    """Load trajectory segments from a run directory, `goals.jsonl`, or ROS 2 bag. A stride not a positive
    integer: ValueError, before anything is read."""
    from tatbot_description import names

    positive_stride(goal_stride, "goal_stride")
    positive_stride(joint_state_stride, "joint_state_stride")

    if source not in ("auto", "goals", "joint_states", "both"):
        raise ValueError(f"unsupported source {source!r}: expected auto, goals, joint_states, or both")
    expected_joints = list(names.joint_names(arm))
    path = Path(target).expanduser()
    if path.is_file() and path.suffix == ".jsonl":
        return "goals.jsonl", load_goals_jsonl(path, len(expected_joints), stride=goal_stride)
    goals_file = path / "goals.jsonl" if path.is_dir() else None
    bag_uri = _resolve_bag_uri(path)
    if source in ("auto", "goals") and goals_file is not None and goals_file.is_file():
        return "goals.jsonl", load_goals_jsonl(goals_file, len(expected_joints), stride=goal_stride)
    if bag_uri is None:
        raise FileNotFoundError(f"{path}: no goals.jsonl or MCAP bag found")
    return _load_from_bag(bag_uri, expected_joints, source=source, goal_stride=goal_stride,
                          joint_state_stride=joint_state_stride)


def _load_from_bag(
    bag_uri: Path,
    expected_joints: list[str],
    *,
    source: str,
    goal_stride: int,
    joint_state_stride: int,
) -> tuple[str, list[TrajectorySegment]]:
    goals = load_bag_goals(bag_uri, expected_joints, stride=goal_stride) if source in ("auto", "goals", "both") else []
    if source == "goals":
        if not goals:
            raise ValueError(f"{bag_uri}: no /tatbot/goals messages found for {expected_joints[0]}")
        return "/tatbot/goals", goals
    if source == "auto" and goals:
        return "/tatbot/goals", goals
    js = load_bag_joint_states(bag_uri, expected_joints, stride=joint_state_stride)
    if source == "both":
        combined = [*goals, *[TrajectorySegment(len(goals) + i, s.label, s.source, s.q, s.op, s.phases, s.duration_s)
                              for i, s in enumerate(js)]]
        if not combined:
            raise ValueError(f"{bag_uri}: neither /tatbot/goals nor /joint_states had samples")
        label = "goals+joint_states" if goals and js else ("/tatbot/goals" if goals else "/joint_states")
        return label, combined
    if not js:
        raise ValueError(f"{bag_uri}: no /joint_states samples found")
    return "/joint_states", js


def load_station_obstacles(
    station_path: str | Path,
    world_from_base: np.ndarray,
    *,
    repo: str | Path | None = None,
) -> list:
    """Build `station_world_parts` from a `StationTouch` or `StationFix` JSON record, the table at the palette's
    base height (`base_from_palette[2, 3]`) as the dip and the calibration place it. A geometric what-if: the
    station recorded with the run, never one the run itself measured unless it is that run's own fix."""
    from tatbot_description import repo_root

    root = repo_root(repo)
    raw = json.loads(Path(station_path).expanduser().read_text(encoding="utf-8"))
    if raw.get("schema") == "tatbot.station-touch/1":
        base_from_palette = StationTouch.from_dict(raw).fix.base_from_palette
    else:
        base_from_palette = StationFix.from_dict(raw).base_from_palette
    palette_urdf, palette = palette_files(root)
    rims = inkcap_rims(palette_urdf, palette, base_from_palette=base_from_palette)
    zones = station_parts(base_from_palette, inkcaps=rims, palette_urdf=palette_urdf)
    return station_world_parts(zones, world_from_base, float(base_from_palette[2, 3]))


def build_guard(
    *,
    arm: str = "xarm",
    keepouts_path: str | Path = DEFAULT_KEEPOUTS,
    inflate: bool = False,
    registration: str | Path | np.ndarray | None = None,
    station_path: str | Path | None = None,
    repo: str | Path | None = None,
    step_rad: float | None = None,
    obstacle_margin_m: float = DEFAULT_OBSTACLE_MARGIN_M,
) -> tuple[Guard, dict[str, str]]:
    """Construct a `Guard` with calibrated keep-outs (and optional station parts) plus obstacle group lookup."""
    from tatbot_description import arm_model, repo_root

    root = repo_root(repo)
    spec_path = Path(keepouts_path).expanduser()
    spec_path = spec_path if spec_path.is_absolute() else root / spec_path
    motion = load_motion()
    if step_rad is not None:
        motion = {**motion, "collision": {**motion["collision"], "step_rad": float(step_rad)}}
    reg = np.eye(4) if registration is None else registration
    rest = {arm: np.asarray(arm_model.for_arm(arm, root).rest, float)}
    guard = Guard.from_registrations(root, {arm: reg}, motion, rest)
    guard.obstacle_margin_m = float(obstacle_margin_m)
    base = guard.scene.base_pose(arm)
    optical = None if np.allclose(base, np.eye(4)) else np.linalg.inv(base)
    keepout_arm, keepouts = load_keepouts(spec_path, repo=root, inflate=inflate, base_from_optical=optical)
    if keepout_arm != arm:
        raise ValueError(f"{spec_path}: keep-outs are in {keepout_arm}/base_link, not {arm}/base_link")
    guard.set_keepouts(keepouts, keepout_arm)
    groups = load_keepout_groups(spec_path)
    groups.update({p[0]: "gantry" for p in keepouts if p[0].startswith("overhead/")})
    if station_path is not None:
        st_parts = load_station_obstacles(station_path, guard.scene.base_pose(arm), repo=root)
        guard.set_obstacles(st_parts)
        for part in st_parts:
            groups.setdefault(str(part[0]), "station")
    return guard, groups


def evaluate_segment(
    guard: Guard,
    arm: str,
    segment: TrajectorySegment,
    groups: dict[str, str],
    *,
    check_tool: bool = False,
) -> SegmentReport:
    """Evaluate one trajectory segment against `guard`, returning its refusal and per-part/group clearances."""
    dof = len(guard.scene._iq[arm])
    q = validate_trajectory(segment.q, dof, context=segment.label)
    refusal = guard.refusal(arm, q, check_tool=check_tool)
    skip = (*FIXED_BODIES, "tattoo_needle") if check_tool else (*FIXED_BODIES, "tool", "tattoo_needle")
    with guard._lock:
        parts = list(guard._keepouts) + list(guard._obstacles) + list(guard._station)   # as refusal
        gaps = guard.scene.parts_clearances(arm, q, parts, skip=skip, max_step_rad=guard.step_rad)
        starts = guard.scene.parts_clearances(arm, q[:1], parts, skip=skip, max_step_rad=guard.step_rad)
    part_min: dict[str, PartClearance] = {}
    group_min: dict[str, PartClearance] = {}
    for name, gap in gaps.items():
        grp = groups.get(name, "other")
        pc = PartClearance(
            part=name,
            group=grp,
            body=gap.body_a.split("/", 1)[-1],
            distance_m=float(gap.distance_m),
            raw_m=float(gap.raw_m),
            start_m=float(starts[name].distance_m),
            row=gap.row,
        )
        part_min[name] = pc
        if grp not in group_min or pc.distance_m < group_min[grp].distance_m:
            group_min[grp] = pc
    tightest = min(part_min.values(), key=lambda c: c.distance_m, default=None)
    return SegmentReport(
        index=segment.index,
        label=segment.label,
        source=segment.source,
        op=segment.op,
        samples=int(len(q)),
        duration_s=float(segment.duration_s),
        refusal=refusal,
        min_clearance=tightest,
        group_min=group_min,
        part_min=part_min,
    )


def evaluate_segments(
    guard: Guard,
    arm: str,
    segments: list[TrajectorySegment],
    groups: dict[str, str],
    *,
    inflate: bool,
    include_station: bool,
    check_tool: bool = False,
) -> ModeReport:
    """Evaluate a sequence of segments in one guard configuration and aggregate tightest clearances."""
    if not segments:
        raise ValueError("no trajectory segments to evaluate")
    reports = [evaluate_segment(guard, arm, seg, groups, check_tool=check_tool) for seg in segments]
    best: PartClearance | None = None
    best_idx: int | None = None
    best_label = ""
    group_min: dict[str, PartClearance] = {}
    for seg_rep in reports:
        if seg_rep.min_clearance is not None and (best is None or seg_rep.min_clearance.distance_m < best.distance_m):
            best = seg_rep.min_clearance
            best_idx = seg_rep.index
            best_label = seg_rep.label
        for grp, pc in seg_rep.group_min.items():
            if grp not in group_min or pc.distance_m < group_min[grp].distance_m:
                group_min[grp] = pc
    refusal_count = sum(1 for r in reports if r.refusal is not None)
    return ModeReport(
        inflate=inflate,
        include_station=include_station,
        obstacle_margin_m=guard.obstacle_margin_m,
        segments=reports,
        refusal_count=refusal_count,
        min_clearance=best,
        min_segment_index=best_idx,
        min_segment_label=best_label,
        group_min=group_min,
    )


def replay_run(
    target: str | Path,
    *,
    arm: str = "xarm",
    keepouts_path: str | Path = DEFAULT_KEEPOUTS,
    modes: tuple[bool, ...] = (False, True),
    registration: str | Path | np.ndarray | None = None,
    station_path: str | Path | None = None,
    repo: str | Path | None = None,
    source: str = "auto",
    goal_stride: int = 1,
    joint_state_stride: int = 10,
    step_rad: float | None = None,
    obstacle_margin_m: float = DEFAULT_OBSTACLE_MARGIN_M,
    check_tool: bool = False,
    guards: dict[bool, tuple[Guard, dict[str, str]]] | None = None,
) -> RunReport:
    """Replay one run directory / bag / `goals.jsonl` through the requested keep-out inflation modes. A stride
    not a positive integer: ValueError, before anything is read or a guard is built."""
    positive_stride(goal_stride, "goal_stride")
    positive_stride(joint_state_stride, "joint_state_stride")
    src_used, segments = load_run_segments(
        target,
        arm=arm,
        source=source,
        goal_stride=goal_stride,
        joint_state_stride=joint_state_stride,
    )
    mode_reports: dict[str, ModeReport] = {}
    for inflate in modes:
        key = "inflated" if inflate else "measured"
        if guards is not None and inflate in guards:
            guard, groups = guards[inflate]
        else:
            guard, groups = build_guard(
                arm=arm,
                keepouts_path=keepouts_path,
                inflate=inflate,
                registration=registration,
                station_path=station_path,
                repo=repo,
                step_rad=step_rad,
                obstacle_margin_m=obstacle_margin_m,
            )
        mode_reports[key] = evaluate_segments(
            guard,
            arm,
            segments,
            groups,
            inflate=inflate,
            include_station=station_path is not None,
            check_tool=check_tool,
        )
    return RunReport(
        run=Path(target).name,
        source=src_used,
        segment_count=len(segments),
        sample_count=sum(len(s.q) for s in segments),
        modes=mode_reports,
    )


def format_summary_table(reports: list[RunReport], *, verbose: bool = False) -> str:
    """Render a compact ASCII summary table of replay verdicts and tightest clearances across runs."""
    lines = [
        f"{'run':<30} {'src':<13} {'segs':>4} {'mode':<8} {'ref':>3} {'min_mm':>7} "
        f"{'part':<40} {'body':<24} {'segment'}"
    ]
    lines.append("-" * 150)
    for rep in reports:
        for mode_name, m in rep.modes.items():
            mc = m.min_clearance
            mm = f"{mc.distance_m * 1000:+.1f}" if mc is not None else "n/a"
            part = f"{mc.part} ({mc.group})" if mc is not None else "-"
            body = mc.body if mc is not None else "-"
            lines.append(
                f"{rep.run:<30} {rep.source:<13} {rep.segment_count:>4} {mode_name:<8} "
                f"{m.refusal_count:>3} {mm:>7} {part:<40} {body:<24} {m.min_segment_label}"
            )
            if verbose or m.refusal_count > 0:
                for seg in m.segments:
                    if seg.refusal is not None:
                        lines.append(f"    REFUSED [{seg.label}]: {seg.refusal}")
            if verbose:
                grp_parts = ", ".join(
                    f"{grp}={pc.distance_m * 1000:+.1f}mm({pc.part}/{pc.body})"
                    for grp, pc in sorted(m.group_min.items(), key=lambda kv: kv[1].distance_m)
                )
                lines.append(f"    groups: {grp_parts}")
    return "\n".join(lines)


def _json_report(reports: list[RunReport]) -> str:
    return json.dumps([asdict(r) for r in reports], indent=2)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python3 -m tatbot_motion.keepout_replay",
        description="Replay recorded ros-draw trajectories against calibrated workspace keep-outs.",
    )
    parser.add_argument("runs", nargs="+", help="One or more run directories, bag directories, .mcap or goals.jsonl files")
    parser.add_argument("--keepouts", default=DEFAULT_KEEPOUTS, help=f"Keep-out spec YAML (default: {DEFAULT_KEEPOUTS})")
    parser.add_argument("--arm", default="xarm", help="Arm id (default: xarm)")
    parser.add_argument("--registration", default=None, help="Optional arm registration JSON (default: identity)")
    parser.add_argument("--station", default=None,
                        help="Optional StationTouch or StationFix JSON for palette parts: a geometric what-if, the "
                             "palette where that record put it and its table at the palette's base height")
    parser.add_argument("--source", choices=("auto", "goals", "joint_states", "both"), default="auto",
                        help="Trajectory source (default: auto -> goals.jsonl or /tatbot/goals, else /joint_states)")
    parser.add_argument("--mode", choices=("both", "measured", "inflated"), default="both",
                        help="Keep-out inflation modes to evaluate (default: both)")
    parser.add_argument("--stride", type=int, default=1, help="Decimation stride for /tatbot/goals or goals.jsonl")
    parser.add_argument("--joint-state-stride", type=int, default=10, help="Decimation stride for /joint_states")
    parser.add_argument("--step-rad", type=float, default=None, help="Override Guard max_step_rad (default: motion.yaml)")
    parser.add_argument("--margin-m", type=float, default=DEFAULT_OBSTACLE_MARGIN_M,
                        help=f"Guard obstacle clearance margin in metres (default: {DEFAULT_OBSTACLE_MARGIN_M})")
    parser.add_argument("--check-tool", action="store_true", help="Also check the fitted tool capsules against keep-outs")
    parser.add_argument("--fail-on-refusal", action="store_true", help="Exit 2 if any evaluated segment is refused")
    parser.add_argument("--json", action="store_true", help="Emit full machine-readable JSON report")
    parser.add_argument("-v", "--verbose", action="store_true", help="Include per-group clearances for every run")
    args = parser.parse_args(argv)
    for flag, value in (("--stride", args.stride), ("--joint-state-stride", args.joint_state_stride)):
        if value <= 0:
            parser.error(f"{flag} must be a positive integer, not {value}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    modes = (False,) if args.mode == "measured" else ((True,) if args.mode == "inflated" else (False, True))
    guards = {
        inflate: build_guard(
            arm=args.arm,
            keepouts_path=args.keepouts,
            inflate=inflate,
            registration=args.registration,
            station_path=args.station,
            step_rad=args.step_rad,
            obstacle_margin_m=args.margin_m,
        )
        for inflate in modes
    }
    reports = [
        replay_run(
            run,
            arm=args.arm,
            keepouts_path=args.keepouts,
            modes=modes,
            registration=args.registration,
            station_path=args.station,
            source=args.source,
            goal_stride=args.stride,
            joint_state_stride=args.joint_state_stride,
            step_rad=args.step_rad,
            obstacle_margin_m=args.margin_m,
            check_tool=args.check_tool,
            guards=guards,
        )
        for run in args.runs
    ]
    print(_json_report(reports) if args.json else format_summary_table(reports, verbose=args.verbose))
    if args.fail_on_refusal and any(m.refusal_count > 0 for r in reports for m in r.modes.values()):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

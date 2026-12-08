"""Shared types, exceptions, and pure helpers for ArmExecutor and its mixins."""
from __future__ import annotations

import dataclasses
import os
import queue
import shutil
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from tatbot_session import track
from tatbot_session.ports import Phase

if TYPE_CHECKING:
    from tatbot_motion.surface import HeightField

    from tatbot_session.executor import ArmExecutor

P = Phase   # Draw.Feedback's PHASE_* numbers
# After a probe touch's back-off the probe must read released within PROBE_SETTLE_S and stay so PROBE_QUIET_S, at most
# PROBE_SETTLE_TRIES times. Its own switch chatters as a 3RL's nozzle leaves the stylus: bursts of 2-5 triggers over
# up to 0.9 s, its LED with them (palette camera at 10 fps, 2026-11-02); a 0.5 s wait failed three runs that day.
PROBE_SETTLE_S = 2.0
PROBE_QUIET_S = 0.3
PROBE_SETTLE_TRIES = 3


class PlanSlowdowns:
    """What tatbot_motion's slow-downs did to the plans an executor knotted (diagnostic only; never gates motion):
    plans counted, plans slowed for joint speed and for tracking lag (a re-solve each), the most re-solves of each
    kind one plan took and the lowest group scale. A plan with no info["slowdowns"] (a joint move, or no
    Trajectory at all) was not solved by _solve and is not counted. Plans knotted on the preplan worker count
    too, so `add` takes a lock."""

    def __init__(self):
        self._lock = threading.Lock()
        self.plans = self.speed_slowed = self.lag_slowed = self.max_speed_tries = self.max_lag_tries = 0
        self.min_scale: float | None = None

    def add(self, plan) -> None:
        info = getattr(plan, "info", None) or {}
        if "slowdowns" not in info:
            return
        speed, lag = int(info.get("speed_tries", 0)), int(info.get("lag_tries", 0))
        scale = min(info["slowdowns"].values(), default=None)
        with self._lock:
            self.plans += 1
            self.speed_slowed += speed > 0
            self.lag_slowed += lag > 0
            self.max_speed_tries = max(self.max_speed_tries, speed)
            self.max_lag_tries = max(self.max_lag_tries, lag)
            if scale is not None:
                self.min_scale = float(scale) if self.min_scale is None else min(self.min_scale, float(scale))

    def summary(self) -> dict:
        with self._lock:
            return {"plans": self.plans, "speed_slowed": self.speed_slowed, "lag_slowed": self.lag_slowed,
                    "max_speed_tries": self.max_speed_tries, "max_lag_tries": self.max_lag_tries,
                    "min_scale": self.min_scale}

    def snapshot(self) -> PlanSlowdowns:
        """This count as it stands, apart from any plan counted after it was taken."""
        frozen = PlanSlowdowns()
        for key, value in self.summary().items():
            setattr(frozen, key, value)
        return frozen

    @staticmethod
    def combined(summaries) -> dict:
        """Several summaries counted as one (a goal's arms): counts summed, the most re-solves, the lowest scale."""
        summaries = list(summaries)
        scales = [s["min_scale"] for s in summaries if s["min_scale"] is not None]
        return {**{k: sum(s[k] for s in summaries) for k in ("plans", "speed_slowed", "lag_slowed")},
                **{k: max((s[k] for s in summaries), default=0) for k in ("max_speed_tries", "max_lag_tries")},
                "min_scale": min(scales, default=None)}

    @staticmethod
    def words(summary: dict) -> str:
        scale = f", lowest group scale {summary['min_scale']:.3g}" if summary["min_scale"] is not None else ""
        return (f"{summary['speed_slowed']} of {summary['plans']} plans slowed for joint speed "
                f"(at most {summary['max_speed_tries']} re-solves), {summary['lag_slowed']} for tracking lag "
                f"(at most {summary['max_lag_tries']}){scale}")


def motion_result(status, text, activity, allowed=('ok',)):
    if status == 'cancelled':
        raise Cancelled()
    if status not in allowed:
        raise RuntimeError(f'{activity}: {status}: {text}')


def _rinses(resource: dict) -> bool:
    """The resource takes the cartridge from the last ink by a rinse in a cap of water, not a landing."""
    return (resource.get("activation") or {}).get("method") == "rinse"


class Landed(Exception):  # noqa: N818 - control flow, not an error
    """The arm landed (a decision, a Land request, or the resume timeout); the goal ends."""


class Cancelled(Exception):  # noqa: N818 - control flow, not an error
    """The goal was cancelled; the arm holds where it is."""


class SheetMoved(Exception):  # noqa: N818 - control flow, not an error
    """The sheet moved during a set-up (ArmExecutor._setup_watch): what read it so; the set-up stops at once."""



@dataclasses.dataclass
class _HoldPlacement:
    page: np.ndarray
    votes: dict | None
    cached: dict | None

    def install(self, ex: ArmExecutor) -> np.ndarray:
        if self.votes is None:
            ex.page_record.pop("holds", None)
        else:
            ex.page_record["holds"] = self.votes
        ex.placed = self.cached
        return self.page


@dataclasses.dataclass
class _SurfaceFit:
    base: np.ndarray
    holds: list
    field: HeightField
    report: dict

    def save_patches(self, directory: Path, kept: Path | None = None) -> None:
        """directory/surface.npz, the latest set-up's; with `kept` (the set-up's own directory, setup_dir) written
        there first and published as the latest beside it, so an earlier set-up's stays readable."""
        into = directory if kept is None else kept
        into.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=into) as staging:
            path = Path(staging) / "surface.npz"
            np.savez_compressed(path, **{f"hold{k}": h["patch"] for k, h in enumerate(self.holds)})
            path.replace(into / path.name)
        if kept is not None:
            publish(kept / "surface.npz", directory / "surface.npz")


# Each page set-up keeps its own surface.npz and session-camera touches/<name>.npz under touches/setups/<setup_index>/
# (setup_dir); the run's surface.npz and touches/<name>.npz stay the latest set-up's, the same file by a hard link.
# A re-setup used to overwrite them, and 3 of 6 holds of a run had no raw depth patch left (2026-12). Under touches/,
# runlog's media prune takes them with the rest, and no reader's glob (touches/gauge-*.npz, touches/*.npz,
# */surface.npz) reaches two directories down.
SETUPS = Path("touches") / "setups"


def setup_dir(run_dir: Path | None, page_record: dict | None) -> Path | None:
    """The set-up page_record names its own directory in run_dir (SETUPS), or None without a run or a set-up."""
    index = (page_record or {}).get("setup_index")
    if run_dir is None or not isinstance(index, int) or index < 0:
        return None
    return Path(run_dir) / SETUPS / f"{index:03d}"


def publish(kept: Path, latest: Path) -> None:
    """Make `latest` the file `kept` is: a hard link (a copy where the filesystem has none), renamed into place, so a
    reader of `latest` meets the old file or the new one whole, and `kept` is never written through it."""
    staged = latest.with_name(f".{latest.name}.tmp")
    staged.unlink(missing_ok=True)
    try:
        os.link(kept, staged)
    except OSError:
        shutil.copy2(kept, staged)
    staged.replace(latest)


def _median_pose(base: np.ndarray, poses) -> np.ndarray:
    """The median of page poses about `base`: their centres' displacement and turn in base's own page frame, each
    the median (sheet_slide's way), as a pose."""
    moves = [inv @ pose for inv in [np.linalg.inv(base)] for pose in poses]
    turn, local = float(np.median([_yaw(m) for m in moves])), np.eye(4)
    local[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    local[:2, 3] = np.median([m[:2, 3] for m in moves], axis=0)
    return base @ local

def _yaw(m: np.ndarray) -> float:
    """The turn of a pose (or a motion) about its z axis, rad."""
    return float(np.arctan2(m[1, 0], m[0, 0]))


def _median_move(moves) -> tuple[float, float, int, float] | None:
    """(slide m, turn rad, readings, rise m): the medians of geometry.marks_moved's moves; None without one."""
    if not moves:
        return None
    return (float(np.median([m[0] for m in moves])), float(np.median([m[1] for m in moves])), len(moves),
            float(np.median([m[3] for m in moves])))


def _placed_page(rows, arm: str) -> dict | None:
    """The newest page the ledger `rows` measured for `arm` and kept: the last the gauge holds placed on the print,
    else the last kept at all."""
    pages = [row["page"] for row in rows if row.get("arm") == arm and row.get("event") == "page"]
    placed = [page for page in pages if (page.get("holds") or {}).get("used")]
    return (placed or pages or [None])[-1]


def _tracked_path(op, snap):
    """Move the planner's vertices with the stencil while retaining addresses on the original design."""
    if snap is None:
        return op, {}
    return snap.corrected(op)[0], {"design_points_m": op["points_m"]}


def _print_from_page(snap, centre) -> np.ndarray:
    """The print's point for a point of the page in use, 2 x 3 (x y 1 -> x y), about `centre` (print, m): the inverse
    of the correction `snap` gives a stroke there, its turn in it. A stroke's mean correction alone puts its measured
    line on the print askew once the sheet has turned: 16 mm at the mean was 29 mm at one end (2026-11-14)."""
    on_print = np.asarray(centre, float) + np.array([[0.0, 0.0], [0.01, 0.0], [0.0, 0.01]])
    on_page = np.asarray(snap.corrected({"points_m": on_print.tolist()})[0]["points_m"], float)
    return np.linalg.solve(np.c_[on_page, np.ones(3)], on_print).T


class _FlyingStroke:
    """Resolve wrist references on the print and measured ledger samples on the page in use."""

    def __init__(self, ex, op):
        self.op, self.kin = op, ex.kin
        self.page, self.surface = ex.used(), ex.surface()
        self.inv_page = np.linalg.inv(self.page)
        self.print_from_page = None if ex._correction is None else ex._correction[2]
        self.delay = float(ex.stack.get("safety", {}).get("command_delay_s", self.kin.arm_model.command_delay_s))

    def design_xy(self, xy):
        return xy if self.print_from_page is None else self.print_from_page @ np.r_[xy, 1.]

    def wrist_xy(self, q):
        # The wrist sees the foot down the pen axis, even when the pen leans at its standoff.
        xy = track.Tracker.tcp_on_print(self.page, self.kin.fk(q), self.surface)
        return self.design_xy(xy)

    def drawn_xy(self, q):
        # The ledger keeps the normal foot in the page chart. Its sent row carries the map to the print.
        tip = self.kin.fk(q)[:3, 3]
        return self.surface.foot(tip)[0] if self.surface is not None else (self.inv_page @ np.r_[tip, 1.])[:2]

    def frame_at(self, sent, start_s, captured_at):
        """The phase and print reference at camera receipt, even if the grab crossed a phase boundary."""
        elapsed = captured_at - start_s - self.delay
        knot = max(int(np.searchsorted(sent.t, elapsed, side="right")) - 1, 0)
        phase = int(sent.phase[knot]) if sent.t[0] <= elapsed <= sent.t[-1] else None
        xy = track.point_at(self.op, sent.arc_m[knot]) if phase == P.PHASE_DRAW else self.wrist_xy(sent.q[knot])
        return phase, xy


def _dense(polylines, step: float = 0.001) -> np.ndarray:
    """The polylines' points (page metres) no farther than `step` apart along them."""
    out = []
    for p in polylines:
        p = np.asarray(p, float).reshape(-1, 2)
        out += [a + (b - a) * np.linspace(0.0, 1.0, max(1, int(np.ceil(np.linalg.norm(b - a) / step))),
                                          endpoint=False)[:, None] for a, b in zip(p[:-1], p[1:], strict=True)] + [p[-1:]]
    return np.concatenate(out)


def _layer_row(at, lift) -> dict:
    """A cartridge's depth samples' layer (ArmExecutor.depth_layers) as its ledger rows keep it."""
    return {"at_m": [[round(float(v), 6) for v in xy] for xy in np.reshape(at, (-1, 2))],
            "lift_m": [round(float(v), 7) for v in lift]}


def _past(moved, translation_m: float, rotation_rad: float) -> bool:
    """Whether a sheet's move (_median_move) is past a limit: its slide and rise along the page's normal together
    (a skin lifted toward the overhead reads ~0.7 of the lift as a slide), or its turn."""
    return float(np.hypot(moved[0], moved[3])) > translation_m or abs(moved[1]) > rotation_rad


class Ask:
    """One Decide call handed to a waiting executor. It answers only the wait it was made for: an Ask
    left over from an earlier wait, or one its caller gave up on, is never applied."""

    def __init__(self, decision: int, wait_id: int):
        self.decision, self.wait_id = decision, wait_id
        self.reply: queue.Queue = queue.Queue()
        self.taken = self.abandoned = False



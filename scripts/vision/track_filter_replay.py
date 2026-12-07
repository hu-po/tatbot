"""Offline page-filter replay scorer: a print read once, then carried by a relative tracker's motions.

``internal/evidence/page_replay.py`` replays the session's page filter on a finished ros-draw run copy and
scores each stop's tag reading as predicted before it is fed (``next``). This scorer runs that replay with
the wrist readings changed, to say what a relative tracker (bare skin between two wrist frames) is worth to
the filter:

  tags          every reading, as the session took it
  tags_framed   only the readings whose frame the run stored
  skin          each anchor, then at every later stored frame a reading made from the tracker's motion
  anchor        each anchor and nothing after it
  skin_alone, anchor_alone   those two with the overhead's readings left out

An anchor is a camera's first stored tag reading after a set-up, and with ``--reset move`` (the default)
after every recorded move of the sheet as well (a retrack, a rebase, a follow): nothing from before a move
carries a print pose past it. A made reading stands where its tag reading stood, with that reading's weight
and without its turn: the anchor's print pose moved by the tracker's motion to this frame, the gauge's pen
tip followed down the pen's axis onto it (the session's ``inspect.tip_on_print``).

Every ``next`` residual is held out. A stop is one capture by the session camera and by each further view
after it, and its cutoff the earliest time any of them carries, a view the filter never took among them (it is
fed to nothing). A page event times a capture only where it is that capture's own (its stop has as many events
as stopped rows, each paired) and its row's fit time is a duration: a retried stop short of an event has no
capture timed by another retry's. Its session reading is scored against the
filter and the page's follow as both stood at that cutoff: before any reading of the stop, any overhead
reading from that time on and any retrack or rebase past it. Every reading is fed at its own time, as the
harness orders them, and a copy whose times put a reading ahead of a stop that was read before it is not
scored. A stop, its cutoff and its stored frame are a row of track.jsonl by that row's place, never by what it
fitted or by its time alone: two stops timed alike are each scored at their own cutoff.
The pen tip in the camera is frozen from the readings logged up to the camera's first anchor, by their times
and their rows both (``--tip prefix``), or is the calibration file's (``--tip file``); ``--tip run`` fits it to every reading of
the run, as the first replays did, and is not held out.

Motions come from ``--motions`` (``tatbot.track-reading/1`` rows of ``tatbot track replay``, or this scorer's
own ``star-motions.jsonl``), or with ``--frames`` are matched here from each anchor's frame to every later frame
it may carry to (torch and kornia, as ``tatbot track replay``; bare skin, ``skin_dense``, each pair on a RANSAC
stream of its own). A motion that names no run is its one copy's whose captures stand at both its times; where
two copies' do, the rows must name their run. A motion is bound to the two captures it names, rows of
track.jsonl in the order they were taken, and used forward in that order as in time: a capture logged after a
stop is no frame on the way to it, whatever time its page event less its fit gives it. Two captures of one
camera at one time are not told apart by a motion's times, and such a copy is not scored; nor is one with a
capture it gives no time, for a motion that capture could be an end of: a row of track.jsonl, or a capture the
copy has no row of and still names by a page event or keeps a frame of. A file's row and a pair --frames is
about to match are asked in one order: forward in time, captures told apart, enough matches. A star file keeps the
frames that were usable and the anchors it was matched from, and serves the ``--reset`` it was made under; it is
held against the copy's own cameras and states none. The session camera is what the copy states or ``--camera``
names, for frames and motions alike, and every stored frame's capture serial, a rejected stop's too, is held to
the camera the copy has its stop by. The summary records the OpenCV version that ran and the one behind each motions file, since the tag
and ink figures move between OpenCV 4.10 and 5.0.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import subprocess
import sys
import zlib
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
from track_replay import finite_number, fit_seconds, numbers

REPO = Path(__file__).resolve().parents[2]
OUTPUT, STAR = "filter-replay.json", "star-motions.jsonl"
VARIANTS = ("tags", "tags_framed", "skin", "anchor", "skin_alone", "anchor_alone")
SCORED = ("next", "next_few", "ink")
AXIS_MIN_COS = 0.5        # tatbot_session.inspect.AXIS_MIN_COS
TIP_SCALE_M = 1e-4        # the soft-L1 scale of the gauge tip's recovery from a run's logged tips
TIP_MISS_MM = 0.2         # logged tips this far (p90) from the axis foot on the fitted plane: said, not refused
REQUIRED = ("track.jsonl", "ledger.jsonl", "program.json")
LIVE = ("filter", "wrist")   # page_replay's names for the estimator a run corrected its strokes by
ROW = "track_row"            # on each of the replay's rows: its place in track.jsonl
FRAME_TRACKERS = {"skin_dense": "skin"}   # the trackers --frames can match here: track_replay's method for each
TIPS = {"prefix": "the run's logged tips up to its first anchor", "file": "the calibration file",
        "run": "the run's logged tips, every reading (not held out)"}


class MissingInputError(ValueError):
    """An input the replay cannot run without, named with what would supply it."""


@dataclasses.dataclass(frozen=True)
class Motion:
    """A relative tracker's rigid motion of the skin in `camera`'s frame, from the frame at t0 to the one at t1."""
    camera: str
    t0: float
    t1: float
    matrix: np.ndarray
    count: int
    run: str | None = None   # the run copy it was made on, where its row says


@dataclasses.dataclass(frozen=True)
class Capture:
    """A stopped capture the copy shows was taken: one frame a tracker may have matched, whether or not the copy
    times it. It is a stopped row of track.jsonl, or one the copy has no row of and still names by a page event
    or keeps a frame of: that one has no time, and nothing says which camera took it."""
    place: int | None     # its row in track.jsonl: the order the captures were taken in; None without a row
    op: str
    camera: str | None    # the row's own word: None for the session camera's
    t: float | None       # its page event less its fit; None where the copy gives it no time (event_times)
    shown: str = ""       # without a row: what in the copy shows it was taken

    def said(self) -> str:
        return f"{self.op} ({self.shown or f'track.jsonl line {self.place + 1}'})"


@dataclasses.dataclass(frozen=True)
class Hop:
    """A motion bound to the two captures it was matched between, each by its place in track.jsonl."""
    a: int
    b: int
    motion: Motion


@dataclasses.dataclass(frozen=True)
class Stored:
    """A stopped reading whose frame the run kept: the replay's row, its camera's role and its frame's time."""
    row: dict
    camera: str
    t: float


@dataclasses.dataclass
class Copy:
    """A run copy read once, before any motion is matched to it."""
    path: Path
    run: object       # page_replay's Run
    held: dict
    missing: list
    left: Counter     # why stops are left out
    fits: dict        # {stop: its final capture's logged fit}
    final: dict       # {stop: its final capture's place in track.jsonl}
    cuts: dict        # {id(a session camera's stopped row): its stop's cutoff} (stop_cutoffs)
    captures: list    # [Capture] of every stopped row, in the order taken (capture_times)
    serials: dict     # {stop: (the serial its stored frame's depth file keeps, the wrist role of that serial)}
    stated: dict      # {role: [what in the copy says the session camera is that one]}
    moves: dict       # {a set-up's index: [(when, why)]}: the moves the ledger's page rows record
    camera: str | None = None   # the session camera's role, once established

    @property
    def name(self) -> str:
        return self.path.name

    def cameras(self) -> set:
        return {self.camera, *self.run.views}

    def frames(self) -> dict:
        """{(camera, time): its captures there, in the order taken}: every timed capture a tracker may have matched,
        a retry's and one the filter never took. A motion names its two frames by a camera and a time alone."""
        held = defaultdict(list)
        for capture in self.captures:
            if capture.t is not None:
                held[capture.camera or self.camera, _key(capture.t)].append(capture)
        return dict(held)

    def untimed(self, camera: str) -> list:
        """The captures the copy gives no time that may be `camera`'s, frames a tracker may have matched all the
        same: its rows of that camera, and every capture it has no row of, whose camera nothing says."""
        return [c for c in self.captures if c.t is None and (c.place is None or (c.camera or self.camera) == camera)]

    def taken_by(self, stop: str) -> str:
        """The camera the copy has a stop's stored frame by: its final capture's row, the session camera's where
        that row names none. A retry writes over the frame, so no earlier capture of the stop has a say."""
        return next(c.camera for c in self.captures if c.place == self.final[stop]) or self.camera


def _modules(dev: Path):
    """(page_replay and the stack's page filter from the checkout `dev`, track_replay from this one). An earlier
    revision's filter and replay score a run as they did then; the frame tools are always this checkout's."""
    if not (dev / "internal/evidence/page_replay.py").is_file():
        raise MissingInputError(f"{dev}: internal/evidence/page_replay.py is private evidence tooling and is not "
                                "in this checkout; name one that has it with --dev")
    stack = [dev / "ros" / name for name in ("tatbot_session", "tatbot_description", "tatbot_motion", "tatbot_ink")]
    for root in reversed([dev / "internal/evidence", *stack, REPO / "scripts/vision", REPO / "scripts/lib"]):
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    import page_replay
    import track_replay

    return page_replay, track_replay


# --- the gauge: where the pen tip is in a camera ----------------------------------------------------------------------
def _foot(cam_from_print: np.ndarray, axis_cam) -> tuple[np.ndarray, np.ndarray]:
    """(A, b) with tip_on_print(cam_from_print, tip, axis_cam) = A tip + b: the reading is linear in the tip."""
    pfc = np.linalg.inv(cam_from_print)
    a, b = pfc[:3, :3].copy(), pfc[:3, 3].copy()
    if axis_cam is not None:
        d = a @ np.asarray(axis_cam, float)
        if abs(d[2]) >= AXIS_MIN_COS * np.linalg.norm(d):
            a[:2] -= np.outer(d[:2] / d[2], a[2])
            b[:2] -= d[:2] / d[2] * b[2]
    return a, b


def tip_on_print(cam_from_print, tip_cam, axis_cam=None) -> np.ndarray:
    """The session's inspect.tip_on_print: a camera-frame point in the print's frame, its x, y where the pen's
    axis through it meets the print's plane, so a tilted fit does not slide a hovering tip's foot."""
    a, b = _foot(np.asarray(cam_from_print, float), axis_cam)
    return a @ np.asarray(tip_cam, float) + b


def gauge_tip(poses, logged, axis_cam) -> tuple[np.ndarray, float, float]:
    """(the pen tip in the camera as this run's gauge calibration had it, how well it gives back the logged tips
    in mm: the median over their coordinates, and the 90th percentile of the readings' distances): the point
    whose tip_on_print under every fit is that fit's logged tip_m, by soft-L1 least squares. The calibration file
    changes between runs, so each run's tip is recovered from its own readings."""
    parts = [_foot(np.asarray(p, float), axis_cam) for p in poses]
    a, y = np.vstack([p[0] for p in parts]), (np.asarray(logged, float) - [p[1] for p in parts]).ravel()
    weight = np.ones(len(y))
    for _ in range(30):
        tip = np.linalg.lstsq(a * weight[:, None], y * weight, rcond=None)[0]
        weight = (1.0 + ((a @ tip - y) / TIP_SCALE_M) ** 2) ** -0.25   # the square root of soft-L1's weight
    off = a @ tip - y
    return tip, float(np.median(np.abs(off)) * 1e3), float(np.percentile(np.linalg.norm(off.reshape(-1, 3), axis=1), 90) * 1e3)


# --- the motions, by the captures they join ---------------------------------------------------------------------------
def _key(t: float) -> int:
    return round(float(t) * 1e6)


def _shaped(value, shape: tuple) -> bool:
    """Whether `value` is finite JSON numbers of `shape`."""
    try:
        return numbers(value).shape == shape
    except ValueError:
        return False


def _star(row: dict, where: str) -> dict:
    """A star file's own row for a run: the --reset it was matched under, {stop: camera} of the frames that
    were usable, and the stops it was matched from."""
    star = row["star"]
    if not (isinstance(row.get("run"), str) and isinstance(star, dict) and isinstance(star.get("frames"), dict)
            and isinstance(star.get("anchors"), list) and star.get("reset") in ("move", "setup")
            and all(isinstance(name, str) for name in (*star["anchors"], *star["frames"], *star["frames"].values()))):
        raise ValueError(f"{where}: a star row names its run, its reset, its frames and its anchors")
    return star


def _motion(row: dict, value: dict, where: str) -> Motion:
    """A motion row as numbers: a string or `true` for a time, an element or a count is no number here."""
    t0, t1 = (finite_number(value.get(end)) for end in ("t0", "t1"))
    if not _shaped(value["matrix"], (4, 4)) or t0 is None or t1 is None or not isinstance(value.get("frame"), str):
        raise ValueError(f"{where}: a motion needs a camera frame, finite t0 and t1 and a 4x4 matrix")
    count, run = row.get("count", 0), row.get("run")
    count = 0 if count is None else count
    if isinstance(count, bool) or not isinstance(count, int) or count < 0 or not isinstance(run, str | None):
        raise ValueError(f"{where}: a motion's count is a whole number of matches, and its run a name where it has one")
    return Motion(value["frame"], t0, t1, numbers(value["matrix"]), count, run)


def forward(t0: float, t1: float) -> bool:
    """Whether a motion from the frame at t0 to the one at t1 runs forward in time, to the microsecond its frames
    are told apart by: asked first of every motion, a file's row and a pair --frames is about to match alike."""
    return _key(t1) > _key(t0)


def load_motions(paths, tracker: str, min_count: int) -> tuple[list[Motion], dict, dict]:
    """(the tracker's motions of `min_count` matches or more, {run: its star row}, what was left out and why) from
    reading rows in any order. The replay itself reads every forward motion (read_motions) and leaves the weak
    ones out only once their captures are told apart (hops), as --frames can only do for a pair it has matched."""
    motions, stars, left = read_motions(paths, tracker)
    kept = [m for m in motions if m.count >= min_count]
    return kept, stars, dict(Counter(left) + Counter(below_min_matches=len(motions) - len(kept)))


def read_motions(paths, tracker: str) -> tuple[list[Motion], dict, dict]:
    """(the tracker's motions forward in time, {run: its star row}, what was left out and why)."""
    motions, stars, left = [], {}, Counter()
    for path in paths:
        if not path.is_file():
            raise MissingInputError(f"{path}: no such motions file")
        for n, line in enumerate(path.read_text().splitlines(), 1):
            row = json.loads(line) if line.strip() else {"tracker": None}   # a blank line is no row
            value = row.get("value") if isinstance(row, dict) else None
            if not isinstance(row, dict) or not isinstance(value, dict | None):
                raise ValueError(f"{path}:{n}: a reading row is an object with an object value")
            if not line.strip():
                continue
            if row.get("tracker") != tracker or not ("star" in row or "matrix" in (value or {})):
                left["other_tracker_or_kind"] += 1
            elif "star" in row:
                if stars.setdefault(row.get("run"), _star(row, f"{path}:{n}")) != row["star"]:
                    raise ValueError(f"{path}:{n}: a second, different star row for {row['run']}")
            else:
                motion = _motion(row, value, f"{path}:{n}")
                if forward(motion.t0, motion.t1):
                    motions.append(motion)
                else:
                    left["not_forward_in_time"] += 1
    return motions, stars, dict(left)


def bind(motions, copies, min_count: int = 0) -> tuple[dict, dict]:
    """({run: its own motions, each bound to its two captures}, what was left out): ownership is settled before any
    run's chain is built, on every capture of every copy. A motion that names its run is that run's. One that names
    none is the one copy's whose captures stand at both its times: frames the filter never took and frames between
    an anchor and its goal count, since a tracker matched them all the same. Where two copies' do, nothing here can
    say whose skin moved.

    A motion of fewer than `min_count` matches carries nothing and is asked only what --frames asks of a pair
    before it can count its matches: whether the copy tells its captures apart for it (unplaced here, the rest in
    hops). It is refused for no other camera's frame and no second holder."""
    owned, left = {c.name: [] for c in copies}, Counter()
    frames = {c.name: c.frames() for c in copies}
    for m in motions:
        ends = [(m.camera, _key(m.t0)), (m.camera, _key(m.t1))]
        mine, weak = [c for c in copies if m.run in (None, c.name)], m.count < min_count
        if mine and not weak and not any(m.camera in c.cameras() for c in mine):
            raise ValueError(f"a motion of {m.camera}, which is neither the session camera nor a further view of "
                             f"{', '.join(f'{c.name} ({c.camera})' for c in mine)}: the motions are another "
                             "camera's, and no frame is relabelled to take them")
        for c in mine:   # before a copy is found to hold both ends: an untimed capture may stand at either
            unplaced(c, frames[c.name], m)
        holders = [c.name for c in mine if all(end in frames[c.name] for end in ends)]
        if len(holders) > 1 and not weak:
            raise ValueError(f"{' and '.join(holders)} hold frames of one camera at one time, and the motions "
                             "name no run to tell them apart: name each row's run, or score them one at a time")
        if len(holders) == 1:
            owned[holders[0]].append(m)
        else:
            left["below_min_matches" if weak else "of_another_run" if not mine else "between_no_captures_of_a_copy"] += 1
    for copy in copies:
        owned[copy.name], against = hops(copy, owned[copy.name], frames[copy.name], min_count)
        left += against
    return owned, dict(left)


def unplaced(copy: Copy, frames: dict, m) -> None:
    """Raise where a capture of `copy` without a time could be an end of the motion `m` (its camera, t0 and t1). A
    motion names its frames by a camera and a time alone, and a capture no page event times stands at a time the
    copy does not give: it may be the frame the motion was matched to, taken after stops its motion would then
    move, whatever timed capture stands there too. It could be an end where the copy times a capture of that
    camera at the other end, or has two such captures; a motion neither of whose times is a capture's cannot be
    between the copy's one untimed capture and another."""
    lost = copy.untimed(m.camera)
    if lost and sum((m.camera, _key(t)) not in frames for t in (m.t0, m.t1)) <= len(lost):
        named, some = " and ".join(c.said() for c in lost), "is a capture" if len(lost) == 1 else "are captures"
        whose = (f"of {m.camera} that the copy gives no time (no page event is its capture's alone, or its row has "
                 "no fit time that is a duration)" if all(c.place is not None for c in lost) else
                 f"that the copy gives no time, and that may be {m.camera}'s (a capture with no row of track.jsonl "
                 "has no time and names no camera; one with a row has no page event that is its capture's alone, "
                 "or no fit time that is a duration)")
        raise ValueError(
            f"{copy.name}: {named} {some} {whose}, and a motion of {m.camera} from {m.t0:.6f} s to {m.t1:.6f} s "
            "names its frames by that camera and their times alone: nothing says it was not matched to that "
            "capture, which may have been taken after stops the motion would move. The copy does not tell its "
            "captures apart for a motion of that camera, so it is not scored")


def captured(copy: Copy, frames: dict, camera: str, t: float) -> Capture | None:
    """The capture of `copy` a motion names by its camera and a time; None where none stands there. Two of one
    camera at one time are refused: a retry, or a capture the filter never took, can be timed where another
    stands, and the row says nothing more of which it was matched to. Taken as the one the replay scores, the
    other's motion would carry that one's print, and the other may have been taken after the stops it would move."""
    found = frames.get((camera, _key(t)), ())
    if len(found) > 1:
        raise ValueError(
            f"{copy.name}: {' and '.join(c.op for c in found)} are both {camera}'s captures at {t:.6f} s (track.jsonl "
            f"lines {' and '.join(str(c.place + 1) for c in found)}), and a motion names its frame by that camera and "
            "time alone: nothing says which capture it was matched to, and the later one may not move a score from "
            "before it was taken. The copy's times do not tell its captures apart, so it is not scored")
    return found[0] if found else None


def told_apart(copy: Copy, frames: dict, m) -> tuple[Capture | None, Capture | None]:
    """The two captures of `copy` a forward motion names, None where none stands at a time; raises where the copy
    cannot say which capture the motion was matched to (unplaced, captured). --frames asks this of each pair
    before it matches any, and a file's motion is asked it before its matches are counted."""
    unplaced(copy, frames, m)
    return captured(copy, frames, m.camera, m.t0), captured(copy, frames, m.camera, m.t1)


def hops(copy: Copy, motions, frames: dict | None = None, min_count: int = 0) -> tuple[list[Hop], Counter]:
    """(each motion bound to the two captures of `copy` it was matched between, what was left out and why). A
    capture is a row of track.jsonl, and its place there is the order the frames were taken in whatever time each
    was given: a discarded capture is timed by its page event less its fit like any other, and can be timed ahead
    of stops read before it. A motion whose second capture was taken before its first runs against that order,
    though forward in time, and is left out: through it a frame would be reached by one taken after it.

    One order, whether the motions are a file's rows or the pairs --frames makes: forward in time, then its
    captures told apart (the one refusal), then enough matches, then two captures of this copy in the order
    taken. So a motion that is not forward in time is left out and refuses nothing, and a weak one is refused
    where a strong one would be."""
    frames = copy.frames() if frames is None else frames
    bound, left = [], Counter()
    for m in motions:
        why = None if forward(m.t0, m.t1) else "not_forward_in_time"
        if why is None:
            a, b = told_apart(copy, frames, m)
            why = ("below_min_matches" if m.count < min_count else
                   "between_no_captures_of_a_copy" if a is None or b is None else
                   "against_capture_order" if b.place <= a.place else None)
        left.update([why] if why else [])
        bound += [] if why else [Hop(a.place, b.place, m)]
    return bound, left


class Carry:
    """A run's motions by the captures they join. A later frame is reached from an anchor's by one motion, or by
    the fewest of them through the frames between: every hop runs forward in the order the frames were captured
    in, to a capture no later than the goal's, so nothing captured after a frame helps to reach it."""

    def __init__(self, bound):
        self.edges: dict = defaultdict(dict)
        for hop in sorted(bound, key=lambda h: (h.a, h.b, -h.motion.count, h.motion.matrix.tobytes())):
            if hop.b > hop.a:   # of two between one pair of captures, the one of more matches
                self.edges[hop.a].setdefault(hop.b, hop.motion)

    def between(self, a: int, b: int, max_hops: int = 1) -> tuple[np.ndarray, int] | None:
        """(the motion from the capture at place a to the one at b, its hops), None when no chain within max_hops."""
        reached = {a: np.eye(4)}
        seen = set(reached)
        for hop in range(1, max_hops + 1):
            step = {}
            for node in sorted(reached):
                for end, m in self.edges.get(node, {}).items():
                    if end <= b and end not in seen and end not in step:
                        step[end] = m.matrix @ reached[node]
            if b in step:
                return step[b], hop
            seen |= set(step)
            reached = step
        return None


# --- a run copy, read once ---------------------------------------------------------------------------------------------
def _objects(path: Path) -> list[dict]:
    """A log's rows, each a JSON object: a list or a number on a line is a row of none of the logs read here."""
    rows = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{n}: not JSON ({exc})") from exc
            if not isinstance(rows[-1], dict):
                raise ValueError(f"{path}:{n}: a row of this log is a JSON object, not a {type(rows[-1]).__name__}")
    return rows


def inputs(run_dir: Path, refs: Path | None) -> tuple[dict, list[str]]:
    """(what the copy holds, what is missing and what that costs); raises MissingInputError for what cannot be done
    without. A current run records the filter's own inputs in track-readings.jsonl and run.jsonl; a run from
    before them needs events.jsonl and overhead.jsonl extracted from its bag (internal/evidence/page_from_bag.py)."""
    names = (*REQUIRED, "events.jsonl", "run.jsonl", "track-readings.jsonl", "overhead.jsonl", "page.json", "stack.yaml")
    held = {name: (run_dir / name).is_file() for name in names}
    held["frames"] = len(list((run_dir / "track").glob("*.png")))
    held["bag"] = any(p.is_dir() and p.name.startswith("bag") for p in run_dir.iterdir()) if run_dir.is_dir() else False
    absent = [name for name in REQUIRED if not held[name]]
    if absent:
        raise MissingInputError(f"{run_dir}: no {', '.join(absent)}; copy the run's log directory, not its frames alone")
    if not (held["events.jsonl"] or held["run.jsonl"]):
        raise MissingInputError(f"{run_dir}: neither run.jsonl nor events.jsonl, so no stop has a time; a run "
                                "from before run.jsonl carried page events needs its bag's (page_from_bag.py)")
    missing = []
    for name in ("track.jsonl", "ledger.jsonl", "events.jsonl" if held["events.jsonl"] else "run.jsonl"):
        _objects(run_dir / name)   # the logs every replay of the copy reads, the page events' by the one it reads
    rows = _objects(run_dir / "track-readings.jsonl") if held["track-readings.jsonl"] else ()
    recorded = any((row.get("ran"), row.get("tracker")) == ("session", "overhead_tags") for row in rows)   # the replay's own test
    if recorded:
        held["overhead"] = "track-readings.jsonl"
    elif held["overhead.jsonl"]:
        held["overhead"] = "overhead.jsonl"
        if not held["page.json"] or refs is None:
            raise MissingInputError(f"{run_dir}: overhead.jsonl holds marker corners, which read as a move only "
                                    "against the print's layout: page.json and --refs <stencil references>")
    else:
        held["overhead"] = None
        missing.append("no overhead marker feed (neither overhead_tags rows in track-readings.jsonl nor a bag's "
                       "overhead.jsonl): skin and anchor score as skin_alone and anchor_alone")
    if not held["frames"]:
        missing.append("no track/ frames in the copy: every stop's final accepted reading counts as stored")
    if not held["stack.yaml"]:
        missing.append("no stack.yaml: the filter runs on its defaults and the session camera alone")
    if not held["track-readings.jsonl"]:
        missing.append("no track-readings.jsonl: a stop's time is its page event's less its fit time")
    return held, missing


def _stop_named(tr, event) -> str | None:
    """The stop a page event names a stopped capture of; None for any other event."""
    found = event.get("kind") == "page" and tr._TRACK_EVENT_RE.match(str(event.get("text", "")))
    return found[1] if found else None


def _stop_events(tr, events) -> dict:
    """{a stop: the page events that name a stopped capture of it, in the order logged}."""
    named = defaultdict(list)
    for event in events:
        if (stop := _stop_named(tr, event)) is not None:
            named[stop].append(event)
    return named


def _stopped(rows) -> dict:
    """{a stop: the places in track.jsonl of its stopped rows}: its captures, a retry's among them."""
    places = defaultdict(list)
    for i, row in enumerate(rows):
        if not row.get("moving"):
            places[row["op"]].append(i)
    return places


def paired(tr, rows, events) -> dict:
    """{a stopped row's place in track.jsonl: the page event that is its capture's and no other's}. A stop's name
    repeats on a retry and either log can miss a line, so the harness pairs the longest ordered run of rows and
    events it can (stop_timestamps), which is one of several pairings wherever a stop has more captures than
    events or more events than captures: an event of a later retry is then taken for an earlier one's. An event
    is a capture's own only where its stop has as many events as stopped rows and that pairing holds every one of
    them, each event stamped with a finite number: then the stop's k-th event is its k-th capture's, whatever the
    stamps say. Of any other stop no capture is timed by a page event."""
    named, stamps = _stop_events(tr, events), tr.stop_timestamps(rows, events)
    return {i: event for op, taken in _stopped(rows).items()
            if len(named[op]) == len(taken) and all(i in stamps for i in taken)
            for i, event in zip(taken, named[op], strict=True)}


def event_times(tr, rows, events) -> dict:
    """{a stopped row's place: when its frame was taken, on the events' clock}: the stamp of the page event that
    is its capture's own (paired) less its fit, where that is a duration (track_replay.fit_seconds: a finite
    number, not negative). Asked wherever a page event times a stopped capture: a motion's frames
    (capture_times), a view the filter never took (stop_cutoffs) and the rows the harness feeds (_placed). A
    capture not in it has no time the copy can vouch for."""
    times = {}
    for i, event in paired(tr, rows, events).items():
        fit = fit_seconds(rows[i])
        if fit is not None and math.isfinite(event["stamp"] - fit):
            times[i] = event["stamp"] - fit
    return times


def _placed(pr, tr):
    """page_replay's Run with every row it keeps carrying its place in track.jsonl (ROW), and with the page events
    it timed them by (`paged`, on the replay's own clock). The harness drops the rows it discards and keeps no
    place for the rest, and two captures of a stop can fit the very same pose; a row it discards is still a
    capture of its stop, timed by its page event like the rest (stop_cutoffs).

    The harness times a stopped row the session stamped no time for by a page event, any its longest pairing
    gives it, less whatever its row has for a fit time. It is handed the page events that time a capture beyond
    doubt (event_times) and no other stop's, so such a row is fed at its capture's own time or not at all, and a
    row whose time is no finite number is fed nowhere: both are counted as without a recoverable time (untimed)."""
    class Placed(pr.Run):
        paged = None

        @staticmethod
        def _timed(rows, events, exact=None, offset=0.0):
            Placed.paged = events
            times = event_times(tr, rows, events)
            merged = {**times, **(exact or {})}
            plain = [e for e in events if _stop_named(tr, e) is None]
            timed = pr.Run._timed([{**row, ROW: i} for i, row in enumerate(rows)], plain, merged, offset)
            return [row for row in timed if finite_number(row["t"]) is not None]

    return Placed


def _replayed(run_dir: Path, pr, tr, refs: Path | None):
    """page_replay's Run of the copy, its failures said as what the copy lacks."""
    import yaml

    try:
        run = _placed(pr, tr)(run_dir, refs or Path())
    except (KeyError, TypeError, AttributeError, IndexError, yaml.YAMLError) as exc:
        raise ValueError(f"{run_dir}: the replay cannot read this copy ({type(exc).__name__}: {exc})") from exc
    if not run.segs:
        raise MissingInputError(f"{run_dir}: ledger.jsonl records no set-up, so no reading belongs to one")
    if any(ROW not in row for row in run.rows):
        raise MissingInputError(f"{run_dir}: the replay at --dev times its rows by another path than Run._timed, so "
                                "no row keeps its place in track.jsonl and no stop can be bound to its capture")
    return run


def held_to_views(run_dir: Path, run, rows) -> None:
    """Raise unless every row of track.jsonl that names a camera names a further view of the copy's stack.yaml.
    The replay would feed and score any other as the session camera's, and a capture the filter never took would
    be a frame of a camera the copy does not have: a motion of the session camera named by its time would pass
    it by, though nothing says which camera took it."""
    unnamed = sorted({str(row["camera"]) for row in rows if row.get("camera") and row["camera"] not in run.views})
    if unnamed:
        raise MissingInputError(f"{run_dir}: readings of {', '.join(unnamed)}, which no stack.yaml here names as a "
                                "further view (page.track.cameras); copy the stack run's stack.yaml beside them")


def untimed(run_dir: Path, pr, run, rows) -> int:
    """How many accepted stopped readings the replay could give no time, and so neither feeds nor scores; raises
    when no accepted stop of the session camera has one. Its stops alone are scored and a further view's time times
    none of them, so a copy with every view timed and fed would otherwise pass as a run with nothing to score:
    whether its own stops had no time, or the filter took none of them."""
    taken = getattr(pr, "_accepted", lambda row: row.get("accepted") and row.get("residual_m") is not None)
    stopped = [row for row in rows if not row.get("moving")]
    stops = Counter(row.get("camera") in run.views for row in stopped if taken(row))
    timed = Counter(bool(row["cam"]) for row in run.rows if not row["moving"])   # {is it a further view's: how many}
    if not timed[False]:
        views = f"the {timed[True]} further views with a time time no stop"
        if stops[False]:
            raise MissingInputError(f"{run_dir}: none of its {stops[False]} accepted stops has a time: no page event "
                                    "is one of the session camera's captures' own, with a fit time that is a duration "
                                    "(events.jsonl, or run.jsonl's page events), and track-readings.jsonl times none; "
                                    f"{views}")
        own = sum(row.get("camera") not in run.views for row in stopped)
        raise MissingInputError(f"{run_dir}: the filter took none of the session camera's {own} stopped readings "
                                f"(rejected, without a residual, or standing apart), so no stop is scored; {views}")
    return max(sum(stops.values()) - sum(timed.values()), 0)


def capture_times(tr, run_dir: Path, rows) -> list[Capture]:
    """Every stopped capture the copy shows was taken: the stopped rows of track.jsonl in the order taken, each
    with its place, stop, camera and its capture's time, and after them the captures it has no row of (rowless).
    The time is None where the copy gives none (event_times): a stop whose captures are not each paired with a
    page event of their own (as logged_fits has it, the stop's every capture: which of them an event names is
    then not known), or a row whose fit time is no duration. Such a capture is kept, since a tracker may have
    matched its frame all the same."""
    events = tr.load_page_events(run_dir)
    times = event_times(tr, rows, events)
    taken = [Capture(i, str(row["op"]), row.get("camera"), times.get(i)) for i, row in enumerate(rows) if not row.get("moving")]
    return taken + rowless(tr, run_dir, rows, events)


def rowless(tr, run_dir: Path, rows, events) -> list[Capture]:
    """The stopped captures the copy shows were taken and has no row of in track.jsonl: a stop that more page
    events name than it has stopped rows, and a frame kept in track/ under a stop with no stopped row. The
    session writes a stop's frame, then its row and its page event, so a copy cut or edited between them still
    shows the capture. Such a capture has no time, and nothing says which camera took it: it is fed, scored and
    carried to nowhere, and it is an end any motion could have (unplaced)."""
    stopped, named = _stopped(rows), _stop_events(tr, events)
    kept = {p.stem for p in (run_dir / "track").glob("*") if p.suffix in (".png", ".npz")}
    out = []
    for op in sorted({*named, *kept}, key=str):
        said, logged = len(named.get(op, ())), len(stopped.get(op, ()))
        shown = [f"{said} page event{' names' if said == 1 else 's name'} it"] if said > logged else []
        shown += ["track/ keeps a frame of it"] if op in kept and not logged else []
        if shown:
            has = f"{logged or 'no'} stopped row{'s' if logged > 1 else ''} of it in track.jsonl"
            out += [Capture(None, str(op), None, None, f"{has}: {' and '.join(shown)}")] * max(said - logged, 1)
    return out


def _stack_page(run_dir: Path) -> dict:
    """The `page` block of the stack.yaml page_replay reads for this copy; empty without one."""
    import yaml

    beside = [run_dir.parent / "inputs/stack.yaml"] if run_dir.name == "draw" else []
    beside += [run_dir.parents[1] / "inputs/stack.yaml"] if beside and run_dir.parent.name == "batch" else []
    stack = next((p for p in (run_dir / "stack.yaml", *beside) if p.is_file()), None)
    return (yaml.safe_load(stack.read_text()) or {}).get("page") or {} if stack else {}


def capture_serials(run_dir: Path, tr, stops) -> dict:
    """{stop: (the serial its stored frame's depth file keeps, the wrist role that serial is here or None)} of the
    `stops` whose file states one: every stop the copy has a capture of, a rejected one's too, since a tracker
    matched its frame like any other. A capture that cannot be read says nothing: a truncated one is no zip file
    at all, a damaged member fails to inflate, and metadata that is no object names no serial."""
    held = {op: path for op in stops if (path := run_dir / "track" / f"{op}.npz").is_file()}
    if not held:
        return {}
    tr._ensure_repo_paths()
    import wrist_cameras

    roles, serials = {c["serial"]: c["role"] for c in wrist_cameras.registry(REPO)}, {}
    for op, path in held.items():
        try:
            with np.load(path, allow_pickle=False) as data:
                serial = tr.capture_meta(data).get("serial")
        except tr.CAPTURE_ERRORS:
            continue
        if isinstance(serial, str) and serial:
            serials[op] = (serial, roles.get(serial))
    return serials


def stated_cameras(run_dir: Path, run, rows, final: dict, serials: dict) -> dict:
    """{role: [what in the copy says the session camera is that one]}: the stack's page.locate.camera, the
    session's own wrist_tags rows of the fits its session camera logged, and its stored frames' capture serials
    (a stop's frame is its final capture's, whose row names no camera where the session camera took it)."""
    stated = defaultdict(set)
    named = (_stack_page(run_dir).get("locate") or {}).get("camera")
    if named:
        stated[str(named)].add("stack.yaml's page.locate.camera")
    own = {json.dumps(row["cam_from_print"]) for row in rows if not row.get("camera") and row.get("cam_from_print")}
    log = run_dir / "track-readings.jsonl"
    for row in map(json.loads, filter(str.strip, log.read_text().splitlines() if log.is_file() else ())):
        value = row.get("value") or {}
        role = value.get("frame")
        if ((row.get("ran"), row.get("tracker")) == ("session", "wrist_tags") and isinstance(role, str)
                and role not in run.views and json.dumps(value.get("matrix")) in own):
            stated[role].add("track-readings.jsonl's wrist_tags rows")
    for op, (_, role) in serials.items():
        if role and rows[final[op]].get("camera") is None:
            stated[role].add("its frames' capture serials")
    return {role: sorted(why) for role, why in sorted(stated.items())}


def session_camera(copy: Copy, named: str | None) -> str:
    """The session camera's role as the copy states it, else as named with --camera: asked the same whether the
    motions are read from a file or matched from the copy's frames. Nothing is taken from which cameras the
    motions happen to be of, nor from a star file's word for its frames (held_to_copy checks that against this).
    Sources that disagree are refused, and so is a copy that states no role and is named none."""
    said = {role: list(why) for role, why in copy.stated.items()}
    if named:
        said.setdefault(named, []).append("--camera")
    if len(said) > 1:
        raise ValueError(f"{copy.name}: its session camera is " + " but ".join(
            f"{role} by {' and '.join(why)}" for role, why in sorted(said.items())))
    role = next(iter(said), None)
    if role in copy.run.views:
        raise ValueError(f"{copy.name}: {role} is its session camera by {' and '.join(said[role])}, and a further "
                         "view by stack.yaml's page.track.cameras")
    if role is None:
        raise MissingInputError(f"{copy.name}: nothing in the copy says which wrist camera its session readings "
                                "are (no page.locate.camera in a stack.yaml, no wrist_tags row in "
                                "track-readings.jsonl, no stored frame's capture serial): name it with --camera")
    return role


def held_to_copy(frames: dict, copy: Copy, whose: str) -> None:
    """Raise unless {stop: camera} names stops this copy has a final capture of, each by the camera the copy has
    it by. A star file is a cache of what was matched on a copy: it is checked against the session camera the
    copy or --camera established, and a file matched on another copy, or as another camera, is refused."""
    for stop, camera in sorted(frames.items()):
        fit = copy.fits.get(stop)
        mine = fit and (fit.camera or copy.camera)   # a further view's row names its camera, the session's none
        if camera != mine:
            has = f"it as {mine}'s" if fit else "no such stop"
            raise ValueError(f"{copy.name}: {whose} hold {stop} as {camera}'s frame and the copy has {has}: they "
                             "were matched on another copy or as another camera, and no frame is relabelled")


def held_to_serials(copy: Copy) -> None:
    """Raise unless each stored frame whose depth file names a wrist camera of this checkout's registry is the
    camera's the copy has its stop by: the session camera's stops and every further view's, whether the frames are
    then matched here or a file's motions are taken for them. Every stop with a capture is asked, by its final
    capture's row: a stop the session rejected has no fit and its frame is still one a motion may pass through.
    A serial the registry does not know states no role (a public checkout's registry names no real device); the
    decoder refuses one it is asked to match."""
    for stop, (serial, role) in sorted(copy.serials.items()):
        mine = copy.taken_by(stop)
        if role and role != mine:
            whose = "the session camera" if mine == copy.camera else "a further view by its row of track.jsonl"
            raise ValueError(f"{copy.name}: {stop}'s stored frame was captured by {role} (its depth file's serial "
                             f"{serial}) and the copy has that stop as {mine}'s ({whose}): the frame is another "
                             "camera's, and no frame is relabelled")


def ledger_moves(run, pages: list[dict]) -> tuple[dict, str | None]:
    """({a set-up's index: [(when, why)]}, what could not be read): the moves the ledger's page rows record by
    their own lists, an entry more in `retracked` or `followed` than the row before had. A follow can leave the
    page's projected pose as it was, so the poses alone miss it."""
    at = [(k, t) for k, seg in enumerate(run.segs) for t, _ in seg["follows"]]
    if len(at) != len(pages):
        return {}, ("the replay keeps no time for each of the ledger's page rows, so --reset move takes a follow "
                    "only where the page's projected pose changed")
    moves, last, before = defaultdict(list), None, {}
    for (k, t), page in zip(at, pages, strict=True):
        if k == last:
            moves[k] += [(t, kind) for kind in ("retracked", "followed")
                         if page.get(kind) and page[kind] != before.get(kind)]
        last, before = k, page
    return dict(moves), None


def read_copy(run_dir: Path, pr, tr, args) -> Copy:
    """One run copy, everything about it that needs no motion: what it holds, its replay, its captures' times,
    what it says of its session camera and the moves its ledger records."""
    held, missing = inputs(run_dir, args.refs)
    run = _replayed(run_dir, pr, tr, args.refs)
    rows, reasons = tr._read_jsonl(run_dir / "track.jsonl"), {}
    held_to_views(run_dir, run, rows)
    fits = tr.logged_fits(run_dir, rows, reasons)
    left = Counter(reasons.values())
    lost = untimed(run_dir, pr, run, rows)
    if lost:
        left["no_recoverable_time"] = lost
        missing.append(f"{lost} accepted stops have no recoverable time (no page event is that capture's alone, "
                       "or its fit time is no duration): they are neither fed nor scored")
    pages = [row["page"] for row in tr._read_jsonl(run_dir / "ledger.jsonl") if row.get("event") == "page"]
    moves, unread = ledger_moves(run, pages)
    if args.reset == "move":
        missing += [unread] if unread else []
        if any("changes" not in seg for seg in run.segs):
            missing.append("the replay at --dev records no retrack or rebase of its own: --reset move reads "
                           "retracks and follows from the ledger, finds no rebase, and that filter is told of none")
    final = {row["op"]: i for i, row in enumerate(rows) if not row.get("moving")}   # as logged_fits takes the last
    serials = capture_serials(run_dir, tr, final)
    cuts, unseen = stop_cutoffs(run_dir.name, rows, run, tr)
    if unseen:
        missing.append(f"{len(unseen)} views not fed to the filter have no time of their own ({', '.join(unseen)}: "
                       "no page event is that capture's alone, or its fit time is no duration): each one's stop is "
                       "scored as of its other readings")
    captures = capture_times(tr, run_dir, rows)
    bare = [capture for capture in captures if capture.place is None]
    if bare:
        missing.append(f"{len(bare)} stopped captures have no row of track.jsonl ({'; '.join(c.said() for c in bare)}): "
                       "they are neither fed nor scored, and a motion one of them could be an end of is refused")
    return Copy(run_dir, run, held, missing, left, fits, final, cuts, captures, serials,
                stated_cameras(run_dir, run, rows, final, serials), moves)


def _views(name: str, rows) -> dict:
    """{a view's place in track.jsonl: its stop's}: a stop is logged as `<stop>` by the session camera and then as
    `<stop>-<role>` by each further view. Raises for a view logged any other way: its stop is the one whose
    cutoff it sets, and a view that is no stop's would set none, wherever it was taken."""
    owner, last = {}, None
    for i, row in enumerate(rows):
        if row.get("moving"):
            continue
        if not row.get("camera"):
            last = i
        elif last is not None and row["op"] == f"{rows[last]['op']}-{row['camera']}":
            owner[i] = last
        else:
            after = f"follows {rows[last]['op']} (line {last + 1})" if last is not None else "follows no stop"
            raise ValueError(f"{name}: {row['op']} (track.jsonl line {i + 1}) is a stopped reading of {row['camera']} "
                             f"and {after}: a further view is logged as <stop>-{row['camera']} after its stop's own "
                             "reading, and this one is no stop's, so the stop it was taken at cannot be scored as of "
                             "before it. The copy's rows do not say which stop each view belongs to, so it is not scored")
    return owner


def _never_taken(rows, run, tr, owner: dict, fed: dict) -> tuple[dict, list]:
    """({its place: its time}, the ones without a time) of each view the harness discarded of a stop it kept and
    scores: the page event that is that capture's own less its fit, on the replay's clock (event_times). A view
    whose stop has more captures than page events, or whose fit time is no duration, has no time: an event of
    another retry is never taken for its own. A hold is asked no prediction, so its cutoff is no score's and a
    view of it the filter never took matters to none."""
    times, cast = event_times(tr, rows, run.paged or []), [i for i, stop in owner.items()
                                                           if i not in fed and stop in fed and not fed[stop]["hold"]]
    return {i: times[i] for i in cast if i in times}, [rows[i]["op"] for i in cast if i not in times]


def _in_order(name: str, seen, fed: dict, cuts: dict) -> None:
    """Raise where a capture of `seen`, [(its place, time, stop name, the stop's scored row)] in the order taken,
    is timed before the cutoff of a stop that was read ahead of it."""
    ahead, current = None, None   # the latest scored stop read ahead of the current one, and the current one
    for i, t, op, stop in seen:
        if stop is not current:
            ahead, current = (ahead if current is None or current["hold"] else current), stop
        if ahead is not None and t < cuts[id(ahead)]:
            cost = ("fed at that time it would be in that stop's score" if i in fed or stop is None else
                    "the filter never took it, and its own stop would be scored as of before that one was read")
            raise ValueError(f"{name}: {op} is timed {cuts[id(ahead)] - t:.3f} s before {ahead['op']}, a stop read "
                             f"ahead of it: {cost}. The copy's times do not order its stops (without a time "
                             "logged by the session a stopped reading is its page event less its fit), so it is "
                             "not scored")


def stop_cutoffs(name: str, rows, run, tr) -> tuple[dict, list]:
    """({id(a session camera's stopped row): its stop's cutoff, the earliest time any capture of the stop carries},
    the views the filter never took that the copy gives no time).
    A stop is one capture by the session camera and then by each further view, logged in that order as `<stop>`
    and `<stop>-<role>`. A retry logs the stop again and is a stop of its own, told from the first by its place
    in track.jsonl. A run from before track-readings.jsonl times each reading as its page event less its fit, so
    a view that fitted longer is timed ahead of the session camera's own reading, and the cutoff with it.

    A view the filter never took (rejected, without a residual, standing apart) is a capture of its stop like
    any other, and the stop was no less under way when it was taken: it is timed by the page event that is its
    own less its fit, and the cutoff is no later than that. It is fed to nothing. Where no event is its own (a
    retried stop short of an event) it has no time and sets no cutoff: it is named in the summary.

    Raises where a capture is timed before the cutoff of a stop that was read ahead of it. A reading fed at that
    time would be in that stop's score, and held back would be fed out of its place among the overhead's
    readings; a view never fed would have its own stop scored as of before the other was read. That last is a
    scored stop's alone: a hold is asked no prediction, so a view of it that was never fed is in no score and
    orders nothing. The hold's own readings are fed, and are held to the order like any other."""
    owner = _views(name, rows)
    fed = {row[ROW]: row for row in run.rows if not row["moving"]}
    stop_of = {i: fed.get(owner.get(i) if row["cam"] else i) for i, row in fed.items()}
    times = {i: row["t"] for i, row in fed.items()}
    never, unseen = _never_taken(rows, run, tr, owner, fed)
    for i, t in never.items():
        stop_of[i], times[i] = fed[owner[i]], t
    cuts = {}
    for i, stop in stop_of.items():
        if stop is not None:
            cuts[id(stop)] = min(cuts.get(id(stop), np.inf), times[i])
    moving = [(row[ROW], row["t"], row["op"], None) for row in run.rows if row["moving"]]
    stopped = [(i, times[i], rows[i]["op"], stop) for i, stop in stop_of.items()]
    _in_order(name, sorted(moving + stopped, key=lambda seen: seen[0]), fed, cuts)
    return cuts, unseen


# --- a run's stored readings and its anchors --------------------------------------------------------------------------
def stored_readings(copy: Copy, usable: dict | None = None) -> tuple[dict, dict]:
    """({camera index: [Stored]}, why other stops' frames are left out). A frame is kept under its stop's name and
    a retry writes over it, so it is the stop's final capture's: the row at that capture's place in track.jsonl,
    and no stop's where the harness discarded that row. An earlier reading of the stop is never taken for it,
    though it fitted the very same pose. `usable` names the stops whose frame a matcher could read (decoded
    here, or kept in a star file): without it a stored PNG is taken."""
    run = copy.run
    on_disk = {p.stem for p in (copy.path / "track").glob("*.png")}
    left, stored = Counter(copy.left), defaultdict(list)
    fed = {row[ROW]: row for row in run.rows if not row["moving"]}
    for op, fit in copy.fits.items():
        row = fed.get(copy.final[op])
        if row is None:
            left["not_fed_to_the_filter"] += 1
        elif usable is not None and op not in usable:
            left["no_usable_frame"] += 1
        elif usable is None and on_disk and op not in on_disk:
            left["no_stored_frame"] += 1
        else:
            stored[row["cam"]].append(Stored(row, run.views[row["cam"] - 1] if row["cam"] else copy.camera, fit.t))
    return dict(stored), dict(left)


def epochs(seg: dict, reset: str, recorded=()) -> list[tuple[float, str]]:
    """[(its start, why)]: the stretches of a set-up over which one anchor may carry a print pose. A move is one
    the replay itself marks (a retrack, a rebase), one the ledger `recorded` (ledger_moves), or a page whose
    projected pose changed."""
    marks = {seg["t0"]: "setup"}
    if reset == "move":
        for t, kind, _ in seg.get("changes", ()):   # an earlier replay records no retrack or rebase
            marks.setdefault(t, kind)
        for t, kind in recorded:
            marks.setdefault(t, kind)
        for (_, before), (t, after) in zip(seg["follows"], seg["follows"][1:], strict=False):
            if not np.allclose(before, after, atol=1e-9):
                marks.setdefault(t, "followed")
    return sorted(marks.items())


def anchored(run, stored: dict, reset: str, moves: dict | None = None):
    """Yield (why, the anchor, the later stored readings it may carry to), a camera and a stretch at a time."""
    for k, seg in enumerate(run.segs):
        marks = epochs(seg, reset, (moves or {}).get(k, ()))
        ends = [t for t, _ in marks[1:]] + [seg["t1"]]
        for cam in sorted(stored):
            for (start, why), end in zip(marks, ends, strict=True):
                group = sorted((s for s in stored[cam] if start <= s.row["t"] < end),
                               key=lambda s: (s.row["t"], s.row[ROW]))   # timed alike: in the order taken
                if group:
                    yield why, group[0], group[1:]


def pair_stream(seed: int, fa, fb) -> np.random.Generator:
    """A pair's own RANSAC stream, from --seed and the pair's camera and stops alone: what another pair matched,
    or whether another pair is there at all, moves no draw of this one's."""
    return np.random.default_rng([seed, zlib.crc32(f"{fa.camera}\0{fa.name}\0{fb.name}".encode())])


def star_motions(copy: Copy, spans, frames: dict, tr, matcher, seed: int, min_count: int, method: str):
    """(each anchor's frame matched to every later frame of its stretch, what was left out): tatbot track replay's
    own fit of `method` on a pair, with no least move and no marker floor."""
    motions, left, held = [], Counter(), copy.frames()
    pairs = [(frames[first.row["op"]], frames[reading.row["op"]]) for _, first, later in spans for reading in later]
    ahead = [(fa, fb) for fa, fb in pairs if forward(fa.t, fb.t)]   # a file's row of any other pair is left out unread
    left["not_forward_in_time"] = len(pairs) - len(ahead)
    for fa, fb in ahead:   # asked what a file's motion of this pair is asked, before any pair is matched: a copy
        told_apart(copy, held, Motion(fa.camera, fa.t, fb.t, np.eye(4), 0))   # with no pair has no motion to refuse
    for fa, fb in ahead:
        pair = tr.evaluate_pair(fa, fb, copy.fits[fa.name], copy.fits[fb.name], pair_stream(seed, fa, fb), matcher,
                                min_move_m=0.0, methods=(method,))
        fit, count = pair.fits.get(method), int(pair.counts.get(method, 0))
        if fit is None:
            left["unsolved"] += 1
        elif count < min_count:
            left["below_min_matches"] += 1
        else:
            motions.append(Motion(fa.camera, fa.t, fb.t, np.asarray(tr.rigid_matrix(fit), float), count, copy.name))
    return motions, +left


def off_star(star: dict, spans, reset: str) -> str | None:
    """What separates this replay's anchors from the ones a star file's motions were matched from, if anything:
    the star holds no motion from an anchor it did not have."""
    anchors = sorted(first.row["op"] for _, first, _ in spans)
    if anchors == sorted(star["anchors"]):
        return None
    new = sorted(set(anchors) - set(star["anchors"]))
    return (f"the star motions were matched under --reset {star['reset']} from {len(star['anchors'])} anchors and "
            f"this replay (--reset {reset}) has {len(anchors)}: no reading is made from {', '.join(new) or 'the others'}")


# --- the made readings and their score --------------------------------------------------------------------------------
def _apart_mm(rows, tip, axis) -> float | None:
    """How far (p90, mm) the pen axis's foot under `tip` stands from the tips these readings logged."""
    off = [np.linalg.norm(tip_on_print(r["cam_from_print"], tip, axis) - np.asarray(r["tip_m"], float)) for r in rows]
    return float(np.percentile(off, 90) * 1e3) if off else None


def pen_tip(logged, cal: dict, mode: str, first: dict | None, who: str) -> tuple[np.ndarray | None, dict, list[str]]:
    """(the pen tip in the camera, how it was had, what to say of it). `prefix` fits it to the readings logged up
    to the camera's first anchor `first` and freezes it there, so no reading taken later moves a made reading or an
    earlier score: up to it by their times and by their rows of track.jsonl both, since the session can stamp two
    readings alike and the one logged after the anchor is still a later one. `file` takes the calibration
    file's; `run` fits it to every reading, the ones scored among them."""
    axis, said = cal["axis_cam"], []
    early = [r for r in logged if first is not None and r["t"] <= first["t"] and r[ROW] <= first[ROW]]
    used = {"prefix": early, "run": logged if len(logged) >= 3 else [], "file": []}[mode]
    if used:
        tip, miss, far = gauge_tip([r["cam_from_print"] for r in used], [r["tip_m"] for r in used], axis)
        before = {id(r) for r in early}
        later = _apart_mm([r for r in logged if id(r) not in before], tip, axis) if mode == "prefix" else None
        had = {"tip_source": TIPS[mode], "tip_asked": mode, "tip_readings": len(used), "tip_miss_mm": miss,
               "tip_miss_p90_mm": far, "tip_later_p90_mm": later}
        if mode == "run":
            said.append(f"{who}: --tip run fits the pen tip to every reading of the run, so the recovered tip is "
                        "fitted to the readings it is scored against: for reproducing an earlier result")
        if max(far, later or 0.0) > TIP_MISS_MM:
            said.append(f"{who}: the pen axis's foot on the fitted print gives back the logged tips only to "
                        f"{max(far, later or 0.0):.2f} mm (p90; a curved page logs the tip on its skin), so the "
                        "made readings stand that far from where the session would have read them")
        if "tip_cam_m" in cal:
            had["tip_from_file_mm"] = float(np.linalg.norm(tip - np.asarray(cal["tip_cam_m"], float)) * 1e3)
    elif "tip_cam_m" in cal:
        tip, had = np.asarray(cal["tip_cam_m"], float), {"tip_source": TIPS["file"], "tip_asked": mode, "tip_miss_mm": None}
        short = {"run": f"fits a tip to 3 logged tips or more and the run logs {len(logged)}",
                 "prefix": "found no tip logged up to the first anchor"}.get(mode)
        said += [f"{who}: --tip {mode} {short}, so the pen tip is the calibration file's"] if short else []
    else:
        lacks = "" if mode == "file" else "its readings log no tip_m to recover the pen tip from and "
        return None, {}, [f"{who}: {lacks}its calibration holds no tip_cam_m (--tip {mode}), so the pen tip in the "
                          "camera is unknown and no reading is made"]
    return tip, had, said


def camera_gauges(run, stored: dict, gauges: dict, mode: str, spans) -> tuple[dict, list[str]]:
    """({camera index: its tip, axis and how the tip was had}, what could not be had)."""
    out, missing = {}, []
    for cam, readings in sorted(stored.items()):
        name = readings[0].camera
        cal = gauges.get(name, None if cam else gauges.get(None))   # a bare --gauge is the session camera's
        if cal is None or "axis_cam" not in cal:
            missing.append(f"no gauge calibration with axis_cam for {name or 'the session camera'}: no reading of "
                           "it is made from motion (--gauge [CAMERA=]<its wrist-gauge calibration>)")
            continue
        logged = sorted((r for r in run.rows if r["cam"] == cam and _shaped(r.get("cam_from_print"), (4, 4))
                         and _shaped(r.get("tip_m"), (3,))), key=lambda r: r["t"])   # a tip that is no point fits none
        first = min((first.row for _, first, _ in spans if first.row["cam"] == cam),
                    key=lambda row: (row["t"], row[ROW]), default=None)
        tip, had, said = pen_tip(logged, cal, mode, first, name or "the session camera")
        missing += said
        if tip is not None:
            out[cam] = {"camera": name, "tip_cam_m": tip, "axis_cam": np.asarray(cal["axis_cam"], float), **had}
    return out, missing


def skin_readings(spans, carry: Carry, gauge: dict, max_hops: int):
    """(id(row) -> the residual made from motion there, id(anchor row) -> why it anchors, the counts)."""
    made, anchors, counts, hops = {}, {}, Counter(), Counter()
    for why, first, later in spans:
        anchors[id(first.row)] = why
        counts["anchors"] += 1
        counts[f"anchor_{why}"] += 1
        cal = gauge.get(first.row["cam"])
        pose = np.asarray(first.row["cam_from_print"], float)
        for reading in later:
            counts["framed"] += 1
            found = carry.between(first.row[ROW], reading.row[ROW], max_hops) if cal else None
            if found is None:
                counts["no_gauge" if not cal else "no_motion"] += 1
                continue
            tip = tip_on_print(found[0] @ pose, cal["tip_cam_m"], cal["axis_cam"])
            made[id(reading.row)] = tip[:2] - np.asarray(reading.row["tcp_page_m"], float)
            counts["made"] += 1
            hops[found[1]] += 1
    return made, anchors, dict(counts), {str(k): v for k, v in sorted(hops.items())}


class StopOrder:
    """Over page_replay's estimator: a stop is scored on the filter and the page's follow as both stood at the
    stop's cutoff (stop_cutoffs). The harness feeds each reading at its own time and asks for a stop's prediction
    only when it reaches the session camera's row. By then a view of that stop timed ahead of it, an overhead
    reading from the cutoff on, or a rebase between the two has been fed. So the filter is copied aside before
    the first reading at or after a cutoff still to be asked and before the first retrack or rebase past it, and
    the stop is predicted from that copy under the follow of the cutoff: both from one side of any move.

    A cutoff is its stop's own, by the row and not by the row's time. The harness asks for a prediction by a time
    and then feeds that stop's row, in the order of its rows, so the stop asked of at a time is the first one
    timed there that has not been fed. Two stops timed alike keep their own cutoffs: the later one is scored on
    what was read up to its own, the earlier one's reading at that time left out as any reading from a cutoff on.

    Nothing waits. Every estimator is fed in the harness's own order and plans a stroke, at its dispatch, on all
    that was read before it. A copy set aside is dropped once the last stop scored at its cutoff has been fed."""

    def _stops(self, run, seg, cuts: dict) -> None:
        stops = [row for row in run.rows if id(row) in cuts and seg["t0"] <= row["t"] < seg["t1"]]
        self.cut = {id(row): max(seg["t0"], cuts[id(row)]) for row in stops}   # {a stop of this set-up: its cutoff}
        self.unfed = defaultdict(list)              # {a time: the stops timed there, the next to be fed first}
        for row in stops:
            self.unfed[row["t"]].append(row)
        self.claims = Counter(self.cut.values())    # {cutoff: how many stops are still to be scored at it}
        self.due = sorted(self.claims)              # the cutoffs the filter is still to be copied aside at
        self.aside = {}                             # {cutoff: the filter as it stood there}
        self.moves = iter(sorted(t for t, *_ in seg.get("changes", ())))   # the harness gives a change no time

    def _reached(self, t: float, change: bool = False) -> None:
        """Copy the filter aside for each cutoff that what is fed next lies past: a reading at t, a change after it."""
        while self.due and (self.due[0] < t if change else self.due[0] <= t):
            self.aside[self.due.pop(0)] = deepcopy(self.kf)

    def _fed(self, row) -> None:
        """A stop's own row has been fed, so its prediction has been asked: its claim on a copy set aside ends."""
        cut = self.cut.get(id(row))
        if cut is None:
            return
        self.unfed[row["t"]] = [stop for stop in self.unfed[row["t"]] if stop is not row]
        self.claims[cut] -= 1
        if not self.claims[cut]:
            self.aside.pop(cut, None)

    def wrist(self, row):
        self._reached(row["t"])
        said = self._wrist(row)
        self._fed(row)
        return said

    def overhead(self, t, move, read) -> None:
        self._reached(t)
        super().overhead(t, move, read)

    def changed(self, kind, detail) -> None:   # the n-th retrack or rebase the harness tells of is the set-up's n-th
        self._reached(next(self.moves), change=True)
        super().changed(kind, detail)

    def predict(self, t, points):
        stop = next(iter(self.unfed.get(t, ())), None)
        cut = t if stop is None else self.cut[id(stop)]
        self._reached(cut)
        kf = deepcopy(self.aside.get(cut, self.kf))   # the filter is fed on from where it stands, not from t
        kf.to(t)
        return kf.predict(points, self.run.follow(self.seg, cut))[0]


def makers(pr, stored_ids: set, made: dict, anchors: dict, filter_kw: dict, live: str | None = None,
           cuts: dict | None = None) -> dict:
    """page_replay's filter with its wrist readings chosen: `keep` says whether a row is fed, `made` gives a
    reading's residual in place of its own, `cuts` the cutoff each stop is scored at. A made reading has no turn
    of its own to offer. `live` names the estimator the run drew with ('filter', or 'wrist' without the
    overhead). It is replayed under that name by the harness's own estimator, as page_replay replays it: on the
    run's settings and never the candidates' --filter, with nothing of this scorer around it. From it the
    harness scores `ink`, by the logged correction and that estimator's gradient at each stroke's dispatch."""
    base = pr.FilterEstimator

    class Fed(StopOrder, base):
        def __init__(self, run, seg, keep, swap=None, **kw):
            base.__init__(self, run, seg, **(filter_kw | kw))
            self.keep, self.swap = keep, swap or {}
            self._stops(run, seg, cuts or {})

        def _wrist(self, row):
            if not self.keep(row):
                return None
            if id(row) in self.swap:
                row = {**row, "residual_m": self.swap[id(row)], "yaw_rad": None}
            return base.wrist(self, row)

    def carried(row):
        return id(row) in anchors or id(row) in made

    ran = {live: lambda run, seg: base(run, seg, wrist_only=live == "wrist")} if live in LIVE else {}
    return ran | {
        "tags": lambda run, seg: Fed(run, seg, lambda r: True),
        "tags_framed": lambda run, seg: Fed(run, seg, lambda r: id(r) in stored_ids),
        "skin": lambda run, seg: Fed(run, seg, carried, made),
        "anchor": lambda run, seg: Fed(run, seg, lambda r: id(r) in anchors),
        "skin_alone": lambda run, seg: Fed(run, seg, carried, made, wrist_only=True),
        "anchor_alone": lambda run, seg: Fed(run, seg, lambda r: id(r) in anchors, wrist_only=True),
    }


def held_out(values) -> dict:
    """A list of residuals (m) as its count, median, rms and p90 in mm; no figure where nothing was scored."""
    v = np.asarray(values, float) * 1e3
    if not len(v):
        return {"n": 0, "median_mm": None, "rms_mm": None, "p90_mm": None}
    return {"n": len(v), "median_mm": float(np.median(v)), "rms_mm": float(np.sqrt(np.mean(v ** 2))),
            "p90_mm": float(np.percentile(v, 90))}


def _decoded(copy: Copy, tr, args) -> tuple[dict, Counter]:
    """({stop: its frame, read and masked}, why other stored frames are no use): each frame by the camera the copy
    has it by, as a star file's are."""
    by_camera, _, dropped = tr.load_run_frames(copy.path, min_markers=1, hide_print=args.hide_print)
    frames = {f.name: f for group in by_camera.values() for f in group}
    held_to_copy({name: f.camera for name, f in frames.items()}, copy, "the frames decoded")
    return frames, Counter(dropped)


def score_run(copy: Copy, pr, tr, args, motions, gauges, star=None, matcher=None):
    """One run copy and its bound motions: (its report, {variant: {metric: [m]}}, the star rows it matched itself)."""
    run, own, frames, dropped, said = copy.run, [], None, Counter(), []
    if args.frames:
        frames, dropped = _decoded(copy, tr, args)
    usable = {name: f.camera for name, f in frames.items()} if args.frames else star and star["frames"]
    stored, left = stored_readings(copy, usable)
    spans = list(anchored(run, stored, args.reset, copy.moves))
    if args.frames:
        made_here, unmatched = star_motions(copy, spans, frames, tr, matcher, args.seed, args.min_matches,
                                            FRAME_TRACKERS[args.tracker])
        motions, against = hops(copy, made_here)   # bound to the copy's captures as a file's motions are
        left = dict(Counter(left) + dropped + unmatched + against)
        own = [{"run": copy.name, "tracker": args.tracker, "star": {
            "reset": args.reset, "frames": usable, "anchors": sorted(first.row["op"] for _, first, _ in spans)}}]
        own += [{"run": copy.name, "tracker": args.tracker, "count": m.count,
                 "value": {"frame": m.camera, "t0": m.t0, "t1": m.t1, "matrix": m.matrix.tolist()}} for m in made_here]
    elif star and (note := off_star(star, spans, args.reset)):
        said.append(note)
    gauge, absent = camera_gauges(run, stored, gauges, args.tip, spans)
    made, anchors, counts, chained = skin_readings(spans, Carry(motions), gauge, args.max_hops)
    stored_ids = {id(s.row) for group in stored.values() for s in group}
    out = pr.replay(run, makers(pr, stored_ids, made, anchors, json.loads(args.filter), getattr(run, "live", None),
                                copy.cuts), args.good)
    if not any(out["tags"][k] for k in SCORED):   # whatever the harness at --dev asks of a stop: no empty success
        stops = [row for row in run.rows if not row["moving"] and not row["cam"]]
        raise MissingInputError(f"{copy.path}: the replay scored none of its {len(stops)} timed stops of the session "
                                f"camera ({sum(row['hold'] for row in stops)} are holds, read with no stroke planned, "
                                "and no stroke's end was read after a planned correction): there is nothing to report")
    apart = [float(np.linalg.norm(made[id(r)] - np.asarray(r["residual_m"])) * 1e3) for r in run.rows if id(r) in made]
    report = {
        "inputs": copy.held, "missing": copy.missing + said + absent, "setups": len(run.segs),
        "readings": len(run.rows), "camera": copy.camera, "camera_stated_by": copy.stated,
        "stored": {group[0].camera or "session": len(group) for group in stored.values()},
        "left_out": left, "counts": counts, "hops": chained,
        "gauge": {g["camera"] or "session": {**{k: v for k, v in g.items() if k not in ("camera", "axis_cam")},
                                             "tip_cam_m": g["tip_cam_m"].tolist()} for g in gauge.values()},
        "skin_vs_tag_mm": apart,
        "scores": {name: {k: held_out(out[name][k]) for k in SCORED} for name in VARIANTS},
        "residuals_mm": {name: {k: [float(v) * 1e3 for v in out[name][k]] for k in SCORED} for name in VARIANTS},
    }
    return report, {name: {k: out[name][k] for k in SCORED} for name in VARIANTS}, own


# --- the summary ------------------------------------------------------------------------------------------------------
def opencv_versions(motion_paths) -> dict:
    """The OpenCV that ran here, and the one each motions file's own summary states."""
    try:
        import cv2
        ran = cv2.__version__
    except ImportError:
        ran = None
    stated = {}
    for path in motion_paths:
        stated[str(path)] = None
        for name in ("scoreboard.json", "summary.json", OUTPUT):
            beside = path.parent / name
            if beside.is_file():
                version = json.loads(beside.read_text()).get("opencv_version")
                stated[str(path)] = version.get("runtime") if isinstance(version, dict) else version
                break
    return {"runtime": ran, "motions": stated}


def _revision(dev: Path) -> str | None:
    """The commit of the checkout whose filter and replay ran; None for a tree that is no git checkout."""
    done = subprocess.run(["git", "-C", str(dev), "rev-parse", "--show-toplevel", "HEAD"], capture_output=True, text=True)
    top, _, head = done.stdout.strip().partition("\n")
    return head if done.returncode == 0 and Path(top).resolve() == dev.resolve() else None


def _checked(args) -> dict:
    """The gauge calibrations by camera role (None: the session camera's), once the arguments and every copy's
    files are seen to be there: no matcher is built for a batch whose inputs are plainly short."""
    if args.out.resolve().is_relative_to(REPO):
        raise ValueError("--out must be outside the checkout")
    if bool(args.frames) == bool(args.motions):
        raise MissingInputError("give the tracker's motions with --motions <readings.jsonl>, or --frames to match "
                                "each anchor's stored frame to the later ones here")
    if args.frames and args.tracker not in FRAME_TRACKERS:   # before a matcher is built or a frame decoded
        raise ValueError(f"--frames matches {', '.join(FRAME_TRACKERS)} (bare skin) and makes no motion of "
                         f"{args.tracker}: give that tracker's own motions with --motions")
    if len({r.name for r in args.runs}) != len(args.runs):
        raise ValueError("run directories must have distinct basenames")
    if not isinstance(json.loads(args.filter), dict):
        raise ValueError("--filter takes a JSON object of PageFilter keywords")
    for run_dir in args.runs:
        if not run_dir.is_dir():
            raise MissingInputError(f"{run_dir}: no such run copy")
        inputs(run_dir, args.refs)
    gauges = {}
    for spec in args.gauge or ():
        camera, sep, path = spec.rpartition("=")
        gauges[camera if sep else None] = _gauge(Path(path))
    return gauges


def _gauge(path: Path) -> dict:
    """A wrist-gauge calibration as the replay uses it: an object whose pen axis and tip, where it holds them, are
    three finite numbers each, the axis with a length. A made reading is computed from both."""
    cal = json.loads(path.read_text())
    if not isinstance(cal, dict):
        raise ValueError(f"{path}: a gauge calibration is a JSON object")
    for name, needs in (("axis_cam", "three finite numbers, not all zero"), ("tip_cam_m", "three finite numbers")):
        if name in cal and not (_shaped(cal[name], (3,)) and (name != "axis_cam" or any(cal[name]))):
            raise ValueError(f"{path}: {name} is {needs}")
    return cal


def replay_runs(args) -> dict:
    """Score every run copy and write the summary (and the star motions made here) under --out."""
    gauges = _checked(args)
    pr, tr = _modules(args.dev)
    motions, stars, left = ([], {}, {}) if args.frames else read_motions(args.motions, args.tracker)
    copies = [read_copy(run_dir, pr, tr, args) for run_dir in args.runs]
    for held in copies:   # each copy's session camera by its own word or --camera, before a motion or a frame is its
        held.camera = session_camera(held, args.camera)
        held_to_copy(stars.get(held.name, {"frames": {}})["frames"], held, "the star motions")
        held_to_serials(held)
    owned = {}
    if not args.frames:   # whose each motion is, on every copy's captures, before any run's chain is built
        owned, unowned = bind(motions, copies, args.min_matches)
        left = dict(Counter(left) + Counter(unowned))
    matcher = tr.LoFTRMatcher(device=args.device, cache_dir=args.cache_dir) if args.frames else None
    per_run, pooled, star = {}, {name: {k: [] for k in SCORED} for name in VARIANTS}, []
    for held in copies:
        report, out, own = score_run(held, pr, tr, args, owned.get(held.name, []), gauges, stars.get(held.name), matcher)
        per_run[held.name] = report
        star += own
        for name in VARIANTS:
            for k in SCORED:
                pooled[name][k] += out[name][k]
    payload = {
        "runs": [r.name for r in args.runs], "tracker": args.tracker, "reset": args.reset, "tip": args.tip,
        "max_hops": args.max_hops, "min_matches": args.min_matches, "good_markers": args.good,
        "filter": json.loads(args.filter), "seed": args.seed if args.frames else None,
        "filter_revision": _revision(args.dev),
        "motion_source": "frames" if args.frames else [str(p) for p in args.motions],
        "motions_left_out": left, "opencv_version": opencv_versions(args.motions or ()),
        "per_run": per_run,
        "pooled": {name: {k: held_out(pooled[name][k]) for k in SCORED} for name in VARIANTS},
    }
    summary, rows = json.dumps(payload, indent=1, allow_nan=False) + "\n", "".join(json.dumps(r) + "\n" for r in star)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.frames:
        (args.out / STAR).write_text(rows)
    (args.out / OUTPUT).write_text(summary)
    return payload


def _figures(score: dict) -> str:
    if not score["n"]:
        return f"-/-/- ({0})"
    return "{median_mm:.2f}/{rms_mm:.2f}/{p90_mm:.2f} ({n})".format(**score)


def format_summary(payload: dict) -> str:
    lines = []
    for name, run in payload["per_run"].items():
        c = run["counts"]
        apart = f"{np.median(run['skin_vs_tag_mm']):.2f} mm (median) from its tag reading" if run["skin_vs_tag_mm"] else "none made"
        lines.append(f"{name}: {run['setups']} set-ups, {c.get('anchors', 0)} anchors, {run['readings']} readings, "
                     f"{c.get('framed', 0)} with a later stored frame, {c.get('made', 0)} made from motion; {apart}")
        lines += [f"  pen tip of {camera}: {g['tip_source']}" + (f" ({g['tip_readings']} logged)" if g.get("tip_readings") else "")
                  for camera, g in run["gauge"].items()]
        lines += [f"  missing: {text}" for text in run["missing"]]
    lines.append("pooled, median/rms/p90 mm (readings):")
    for name, scores in payload["pooled"].items():
        lines.append(f"  {name:13s} " + "  ".join(f"{k} {_figures(scores[k])}" for k in SCORED))
    cv = payload["opencv_version"]
    behind = sorted({v or "unstated" for v in cv["motions"].values()}) or ["this run's"]
    lines.append(f"OpenCV {cv['runtime'] or 'absent'} ran this replay; the motions were made with {', '.join(behind)}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("runs", nargs="+", type=Path, help="ros-draw run copies")
    ap.add_argument("--out", type=Path, required=True, help=f"directory for {OUTPUT} (outside the checkout)")
    ap.add_argument("--motions", type=Path, action="append", help="a relative tracker's reading rows (repeatable)")
    ap.add_argument("--frames", action="store_true", help="match each anchor's stored frame to the later ones here")
    ap.add_argument("--gauge", action="append", metavar="[CAMERA=]FILE",
                    help="a camera's wrist-gauge calibration (axis_cam); bare, the session camera's")
    ap.add_argument("--camera", help="the session camera's role, for a copy that does not state it")
    ap.add_argument("--tip", choices=tuple(TIPS), default="prefix",
                    help="the pen tip in the camera: fitted to the readings logged up to the first anchor and frozen "
                         "(default), the calibration file's, or fitted to the whole run (not held out)")
    ap.add_argument("--refs", type=Path, help="the prints' stencil references, for a bag's overhead.jsonl")
    ap.add_argument("--tracker", default="skin_dense",
                    help="the tracker whose motions carry the print (--frames matches skin_dense alone)")
    ap.add_argument("--reset", choices=("move", "setup"), default="move",
                    help="a new anchor at every set-up and move (default), or at set-ups alone")
    ap.add_argument("--max-hops", type=int, default=1, help="the most motions chained from an anchor to a frame")
    ap.add_argument("--min-matches", type=int, default=60, help="the least agreeing matches of a motion taken")
    ap.add_argument("--good", type=int, default=4, help="the least markers of a reading scored as good")
    ap.add_argument("--filter", default="{}", help="PageFilter keywords as JSON over the run's own")
    ap.add_argument("--dev", type=Path, default=REPO,
                    help="the checkout whose page filter (ros/) and replay (internal/evidence) to run")
    ap.add_argument("--seed", type=int, default=0, help="RANSAC seed with --frames: each pair's own stream is drawn from it")
    ap.add_argument("--hide-print", action="store_true", help="with --frames, inpaint print, tags and ink first")
    ap.add_argument("--device", default=None, help="torch device with --frames")
    ap.add_argument("--cache-dir", type=Path, default=None, help="model weights cache with --frames")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        payload = replay_runs(args)
    except (OSError, ValueError, LookupError, TypeError, AttributeError, ArithmeticError, RuntimeError, ImportError) as exc:
        # A refusal is a ValueError or a missing file and reads as written; anything else is named for what it is
        kind = "" if isinstance(exc, ValueError | OSError) else f"{type(exc).__name__}: "
        print(f"track filter-replay: {kind}{exc}", file=sys.stderr)
        return 1
    print(format_summary(payload))
    print(f"wrote {args.out / OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

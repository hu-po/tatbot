"""What the ROS stack's Rerun bridge (ros/tatbot_rerun) shows of a drawing run, as plain data.

The bridge loads program.json when it follows a run and tails ledger.jsonl by byte offset. During replay it applies
ledger rows as the replay clock reaches them.
  strokes   planned: the program's stroke ops; done: the ledger's done/aborted rows' measured `line` (a partial stroke
            too), over the planned ghost; current: Draw feedback in PHASE_DRAW, the planned stroke cut at arc_m. Never
            from op_sent/op_done events: op_sent fires before a dip, op_done for tool changes too. All three are kept
            in the print's frame: a measured line through its stroke's sent `print_from_page` (stencil tracking drew
            the stroke there to follow a print that slid and turned, so the ink sits on the print where the design has
            it), and on the page in use by the newest stroke's (DrawState.on_page), where the print is now
  placement while drawing, compose tf world -> <arm>/base_link with the latest ledger page's `used` pose if present.
            Otherwise use tf world -> page/<pattern> for the pattern named by `/tatbot/page`.
            A page.surface.mode fitted page lifts points onto
            its height field (tatbot_motion.surface.PageSurface); the page's own grid and edges hold the field's edge
            height past its extent, where the spline extrapolates along its edge plane
  design    the print's millimetres oriented like drawn.svg (ros_drawn: x right, the print's top up the image); unlike
            drawn.svg, whose lines are on the page each stroke used, a corrected stroke's line here is on the print,
            whose installed stencil.png lies faintly under the strokes, cut to the design's frame
  palette   the newest eligible station fix, from the draw run or a ros-station run, corrected by the station touch
            when usable. Cap rims use the support frames in urdf/palette.urdf and dimensions in config/palette.yaml.
            Cap states and levels come from the deployed config/palette_load.yaml. The ledger supplies dip counts.
            Each cap carries a mark over its rim. The label column gives each loaded or highlighted cap its own
            row and groups the rest. The print takes the arm's colour and its tag uses a textured quad.
  robot     the URDF's visuals, per link; the wrist tags' quads stand out of their carrier's faces
numpy; no ROS and no rerun. PyYAML, tatbot_description (its transforms), tatbot_motion and scripts/lib's ink_spec are
imported lazily by the functions that need them, from the bridge's own path.
"""
from __future__ import annotations

import datetime as dt
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np

from tatbot_contracts.ros_program import cartridge
from tatbot_contracts.ros_progress import counts, next_index

PLANNED_RGBA = (154, 170, 187, 64)   # drawn.svg's planned #9ab, translucent
CURRENT_RGB = (255, 60, 60)
PAGE_RGB, LOST_RGB = (40, 160, 220), (160, 160, 160)
STENCIL_RGBA = (150, 120, 220, 40)   # the print's black under the design map: a transfer's violet, faint (Rerun blends
                                     # in linear light, so 40 reads as a mid violet) under a lifted black ink line
CONSTELLATION_DESIGN_RGBA = (255, 200, 40, 180)   # nearby constellation stickers on the design map
CONSTELLATION_REF_RGBA = (255, 200, 40, 90)       # muted 3D anchored constellation reference stickers in Scene
NEXT_RGB = (0, 220, 255)             # the next dip's cap and its label (a cap's own ink colour can be near black)
# A cap by its state (caps), in the status board's colours (ros_status.RGB): loaded and available to dip green, empty
# or no cap grey, unknown yellow. Never its ink's colour: black ink would not read on the dark palette.
CAP_RGB = {"loaded": (0x2E, 0xCC, 0x71), "empty": (0x7F, 0x8C, 0x8D), "absent": (0x7F, 0x8C, 0x8D),
           "unknown": (0xF1, 0xC4, 0x0F)}
# A cap's plastic and the rinse cup's, drawn clear so the ink or water inside shows through (RGBA).
CAP_BODY_RGBA = (235, 232, 222, 90)
CUP_BODY_RGBA = (200, 225, 240, 70)
ARM_MATERIAL = "xarm/Black"          # the palette and rinse holder share this material from the robot URDF
TAG_LIFT_M = 0.003                   # a tag's quad out of its face: the right arm's measured wrist tags lie up to 2.4 mm
                                     # inside its nominal printed carrier (2026-10-19), which hid all but a sliver of them


# --- geometry -------------------------------------------------------------------------------------------------------
def transform(matrix, points) -> np.ndarray:
    points = np.asarray(points, float)
    return points @ np.asarray(matrix, float)[:3, :3].T + np.asarray(matrix, float)[:3, 3]


def moved(previous, pose, tolerance: float = 5e-4) -> bool:
    """Whether a 4x4 pose differs from the one logged before (None: never logged) by more than tolerance in any
    element: 0.5 mm, or about 0.5 mrad of turn, under a pixel of the Demo scene. A landed arm's encoder noise mostly
    stays under it, so a still robot logs (almost) nothing."""
    return previous is None or float(np.abs(np.asarray(pose) - previous).max()) > tolerance


def rectangle(width_m: float, height_m: float, per_side: int = 1) -> np.ndarray:
    """A closed rectangle centred on the page origin, in the page plane (z = 0), each side cut into per_side segments
    (lifted onto a curved page, its edges then follow the surface instead of cutting chords), (4 per_side + 1) x 3."""
    w, h = width_m / 2, height_m / 2
    corners = np.array([[-w, -h, 0], [w, -h, 0], [w, h, 0], [-w, h, 0], [-w, -h, 0]], float)
    share = np.arange(per_side)[:, None] / per_side
    return np.vstack([a + share * (b - a) for a, b in zip(corners[:-1], corners[1:], strict=True)] + [corners[-1:]])


def closed_polyline(points, closed: bool = False) -> np.ndarray:
    """(N, 2) polyline vertices, appending the first vertex when `closed` and not already repeated."""
    pts = np.asarray(points, float).reshape(-1, 2)
    if closed and len(pts) > 1 and not np.array_equal(pts[-1], pts[0]):
        return np.vstack([pts, pts[:1]])
    return pts


def cut(points, arc_m: float, closed: bool = False) -> np.ndarray:
    """The polyline's first arc_m metres (a closed stroke runs back to its start), (M, 2)."""
    pts = closed_polyline(points, closed)
    run = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    arc_m = max(float(arc_m), 0.0)
    if arc_m >= run[-1]:
        return pts
    k = int(np.searchsorted(run, arc_m, side="right"))
    share = (arc_m - run[k - 1]) / max(run[k] - run[k - 1], 1e-12)
    return np.vstack([pts[:k], pts[k - 1] + share * (pts[k] - pts[k - 1])])


def lift(rgb) -> tuple[int, int, int]:
    """An ink colour moved 30% toward white, so black ink still reads on the viewer's dark background."""
    rgb = np.asarray(rgb, float)[:3]
    return tuple(int(v) for v in rgb + (255.0 - rgb) * 0.3)


def design_mm(points, size_m) -> np.ndarray:
    """Page metres -> the design map's millimetres, drawn.svg's convention (ros_drawn._xy)."""
    pts = np.asarray(points, float).reshape(-1, 2)
    return np.column_stack([(pts[:, 0] + size_m[0] / 2) * 1000.0, (size_m[1] / 2 - pts[:, 1]) * 1000.0])


def design_frame(strokes_mm, margin: float = 0.08, pad_mm: float = 2.0) -> np.ndarray | None:
    """A closed rectangle round the design's strokes (design-map mm) with a margin: the Demo's Design view fits to
    it, so the design sits centred in its pane instead of wherever it lies on the print. None without strokes."""
    pts = [np.asarray(s, float).reshape(-1, 2) for s in strokes_mm if len(s)]
    if not pts:
        return None
    lo, hi = np.min([q.min(0) for q in pts], 0), np.max([q.max(0) for q in pts], 0)
    m = margin * float(np.max(hi - lo)) + pad_mm
    (x0, y0), (x1, y1) = lo - m, hi + m
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])


def within(frame, point) -> bool:
    """Whether a design-map point lies inside design_frame's rectangle."""
    lo, hi = np.asarray(frame)[:4].min(0), np.asarray(frame)[:4].max(0)
    return bool(np.all(np.asarray(point, float).reshape(2) >= lo) and np.all(np.asarray(point, float).reshape(2) <= hi))


def constellation_stickers_page(reference: dict | None, base_from_page) -> dict[int, np.ndarray]:
    """Transform constellation reference `corners_base` ({id_str: 4x3}) into page metres via `base_from_page`.
    Returns a dict sorted by numeric tag id (`int -> (4, 3)`), or `{}` when inputs are missing or malformed."""
    if not isinstance(reference, dict) or base_from_page is None:
        return {}
    corners_base = reference.get("corners_base")
    if not isinstance(corners_base, dict) or not corners_base:
        return {}
    try:
        mat = np.asarray(base_from_page, float)
        if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
            return {}
        page_from_base = np.linalg.inv(mat)
    except (ValueError, np.linalg.LinAlgError):
        return {}
    parsed: list[tuple[int, np.ndarray]] = []
    for key, raw in corners_base.items():
        try:
            mid = int(key)
            pts = np.asarray(raw, float)
        except (TypeError, ValueError):
            continue
        if pts.shape != (4, 3) or not np.all(np.isfinite(pts)):
            continue
        parsed.append((mid, transform(page_from_base, pts)))
    parsed.sort(key=lambda item: item[0])
    return dict(parsed)


def constellation_design_stickers(reference: dict | None, base_from_page, size_m, frame,
                                  pad_mm: float = 15.0) -> list[dict]:
    """Constellation stickers in design-map mm, medium-framed to `frame` expanded by `pad_mm` on each side.
    Stickers whose centre lies outside the expanded box are omitted so far stickers never force the Design
    view to zoom out. Returns `[{"id": str(mid), "quad": (5, 2), "center": (2,)}, ...]`."""
    if frame is None or size_m is None:
        return []
    stickers_page = constellation_stickers_page(reference, base_from_page)
    if not stickers_page:
        return []
    arr = np.asarray(frame, float)[:4]
    lo, hi = arr.min(0) - float(pad_mm), arr.max(0) + float(pad_mm)
    out: list[dict] = []
    for mid, pts_page in stickers_page.items():
        pts_mm = design_mm(pts_page[:, :2], size_m)
        center = pts_mm.mean(axis=0)
        if np.all(center >= lo) and np.all(center <= hi):
            out.append({
                "id": str(mid),
                "quad": np.vstack([pts_mm, pts_mm[:1]]),
                "center": center,
            })
    return out


def stencil_underlay(gray, page_mm, size_m, frame, max_px: int = 640, rgba=STENCIL_RGBA) -> dict | None:
    """The print under the design map: its stencil.png (greyscale, spanning page_mm) cut to design_frame's rectangle,
    so the Design view still fits the frame, block-averaged to at most max_px a side, its ink `rgba` with alpha by
    darkness and its paper clear. {rgba (H, W, 4) uint8, translation, scale}: a Transform3D putting the image's pixel
    corners in design-map mm. None without a frame or where the frame misses the print."""
    if any(value is None for value in (frame, gray, page_mm, size_m)):
        return None
    gray = np.asarray(gray, float)
    if gray.ndim != 2 or 0 in gray.shape:
        return None
    image_wh = gray.shape[1::-1]
    mm_per_px = np.asarray(page_mm, float) / image_wh
    origin = design_mm([[-page_mm[0] / 2000.0, page_mm[1] / 2000.0]], size_m)[0]   # the print's top left
    lo, hi = np.asarray(frame)[:4].min(0), np.asarray(frame)[:4].max(0)
    x0, y0 = np.clip(np.ceil((lo - origin) / mm_per_px), 0, image_wh).astype(int)
    x1, y1 = np.clip(np.floor((hi - origin) / mm_per_px), 0, image_wh).astype(int)
    block_px = max(1, -(-max(x1 - x0, y1 - y0) // max_px))
    x1 = x0 + (x1 - x0) // block_px * block_px   # whole blocks, inside the frame
    y1 = y0 + (y1 - y0) // block_px * block_px
    if x1 <= x0 or y1 <= y0:
        return None
    block = gray[y0:y1, x0:x1].reshape((y1 - y0) // block_px, block_px, (x1 - x0) // block_px, block_px).mean(
        axis=(1, 3))
    out = np.empty(block.shape + (4,), np.uint8)
    out[..., :3] = rgba[:3]
    out[..., 3] = np.round((1.0 - block / 255.0) * rgba[3])
    return {"rgba": out, "translation": [*(origin + np.array([x0, y0]) * mm_per_px), 0.0],
            "scale": [*(mm_per_px * block_px), 1.0]}


class TipPath:
    """The measured tip path of one arm, in chunks so each log carries at most `chunk` points: a point is
    added once the tip moved `min_step_m` from the last one; a full chunk is closed and the next starts
    at its last point."""

    def __init__(self, min_step_m: float = 0.0002, chunk: int = 200):
        self.min_step_m, self.chunk = min_step_m, chunk
        self.index = 0
        self.points: list[np.ndarray] = []

    def add(self, point) -> bool:
        p = np.asarray(point, float)
        if self.points and np.linalg.norm(p - self.points[-1]) < self.min_step_m:
            return False
        if len(self.points) >= self.chunk:
            self.index, self.points = self.index + 1, self.points[-1:]
        self.points.append(p)
        return True

    def clear(self) -> None:
        self.index, self.points = 0, []

    def array(self) -> np.ndarray:
        """The open chunk (number `index`)."""
        return np.array(self.points, float).reshape(-1, 3)


# --- the run --------------------------------------------------------------------------------------------------------
class LedgerTail:
    """ledger.jsonl read incrementally by byte offset: each poll returns the complete lines appended since the last;
    a partial last line waits for its newline, and a torn line (a crash the ledger later ended) is skipped."""

    def __init__(self, path):
        self.path, self.offset = Path(path), 0

    def poll(self) -> list[dict]:
        try:
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                data = stream.read()
        except OSError:
            return []
        end = data.rfind(b"\n") + 1
        self.offset += end
        rows = []
        for line in data[:end].splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        return rows


def stamp_s(text) -> float | None:
    """Seconds since the epoch of a run id's or a fix's leading UTC stamp (20261018T173448Z...) or of an ISO-8601 UTC
    time (meta.json's started_at), else None."""
    text = str(text)
    try:
        if text[10:11] == "T":
            stamp = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
        else:
            stamp = dt.datetime.strptime(text[:16], "%Y%m%dT%H%M%SZ")
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=dt.timezone.utc)
    return stamp.timestamp()


def newest_run(workflow_dir, now_s: float | None = None, *, containing: str | None = None) -> Path | None:
    """The newest run directory of a workflow (run ids lead with their UTC stamp), or None; with now_s, the newest
    one started by then (a bag replayed on its own clock never meets a later run)."""
    for run in sorted(Path(workflow_dir).glob("*T*Z-*"), reverse=True):
        stamp = stamp_s(run.name)
        if (not run.is_symlink() and run.is_dir() and stamp is not None and (now_s is None or stamp <= now_s)
                and (containing is None or (run / containing).is_file())):
            return run
    return None


def palette_fix_path(log_root, run_dir=None, now_s: float | None = None) -> Path | None:
    """The newest station fix by its UTC stamp: a draw run's own (<run>/station/<op>-<stamp>/station.json, one per dip)
    or the newest ros-station run containing station.json; with now_s, only directory stamps at or before it."""
    own = Path(run_dir).glob("station/*/station.json") if run_dir else ()
    fixes = [(path.parent.name.rsplit("-", 1)[-1], path) for path in own if path.is_file()]
    run = newest_run(Path(log_root) / "ros-station", now_s, containing="station.json")
    if run is not None:
        fixes.append((run.name.split("-", 1)[0], run / "station.json"))
    eligible = [(text, path) for text, path in fixes
                if (stamp := stamp_s(text)) is not None and (now_s is None or stamp <= now_s)]
    return max(eligible, key=lambda fix: (fix[0], fix[1].parent.name))[1] if eligible else None


PAGE_ON_PRINT = np.c_[np.eye(2), np.zeros(2)]   # a print_from_page with no correction


def mapped(print_from_page, points) -> np.ndarray:
    """Points (N, 2) through a 2 x 3 print_from_page."""
    m = np.asarray(print_from_page, float)
    return np.asarray(points, float).reshape(-1, 2) @ m[:, :2].T + m[:, 2]


def sent_print_from_page(row: dict) -> np.ndarray:
    """A stroke's sent row's print_from_page (2 x 3: the page in use's points on the print, the tracked sheet's slide
    and turn in it); from a run that logged its mean correction alone, that shift; no correction, none. A turned
    sheet's strokes drawn by the shift alone lay askew on the design map (2026-11-14)."""
    if row.get("print_from_page") is not None:
        return np.asarray(row["print_from_page"], float).reshape(2, 3)
    return np.c_[np.eye(2), np.asarray(row.get("correction_m") or (0.0, 0.0), float)]


def _file_stamp(path) -> tuple[int, int, int]:
    """What says a file changed: its mtime alone misses a rewrite within one kernel clock tick (milliseconds on
    some kernels), so its size and inode (an atomic replace) count too."""
    st = path.stat()
    return st.st_mtime_ns, st.st_size, st.st_ino


class DrawState:
    """One ros-draw run of one arm, from its program and its ledger's rows. Rows are applied once the node's clock
    reaches their `t` (a bag replayed on its own clock meets them in order; a live run's are always due)."""

    def __init__(self, run_dir, program: dict, arm: str):
        self.run_dir, self.arm = Path(run_dir), arm
        self.page_kind = (program.get("page") or {}).get("kind")
        self.page_constellation = (program.get("page") or {}).get("constellation") or None
        self.ops = program.get("ops", [])
        self.rinse_first = program.get("rinse_first", False)
        self.by_id = {op["id"]: op for op in self.ops}
        self.resources = {r["id"]: r for r in program.get("resources", [])}
        self.planned = {op["id"]: closed_polyline(op["points_m"], bool(op.get("closed"))) for op in self.ops
                        if op.get("op") == "stroke" and len(op.get("points_m") or []) > 1}
        self.tail = LedgerTail(self.run_dir / "ledger.jsonl")
        self.rows: list[dict] = []
        self.pending: list[dict] = []
        self.lines: dict[str, list] = {}   # op id -> its measured lines (N, 2), in the print's frame
        self.on_print_by: dict[str, np.ndarray] = {}   # stroke op id -> its newest sent row's print_from_page
        self.print_from_page = PAGE_ON_PRINT   # the newest stroke's: where the page in use's points are on the print
        self.page: dict | None = None
        self.dips: Counter = Counter()
        self.trims: dict[str, float] = {}   # cartridge (tool id) -> its pen trim (m), the newest pen_trim row's
        self.trim_cap: tuple = (None, None)   # (op, m): the newest sent or holding depth_hold row's trim_cap_m, its deepest trim
        self.holding: str | None = None       # the cartridge whose depth hold waits for the keys (depth_hold rows)
        self.hold_sample: tuple | None = None  # ...at its sample (number, how many) when it holds at more than one
        self.t: float | None = None
        self.meta: dict = {}
        self.meta_stamp = self.motion_stamp = self.trim_limit_m = None

    @classmethod
    def load(cls, run_dir) -> DrawState | None:
        path = Path(run_dir) / "program.json"
        if not path.is_file():
            return None
        program = json.loads(path.read_text())
        return cls(run_dir, program, program["arm"])

    def poll(self, now_s: float | None = None) -> set[str]:
        """Apply the rows due by now_s (None: all); the layers they change (design, planned, done, page, palette)."""
        self._read_meta()
        rows = self.pending + self.tail.poll()
        due = [row for row in rows if now_s is None or float(row.get("t", 0.0)) <= now_s]
        self.pending = [row for row in rows if now_s is not None and float(row.get("t", 0.0)) > now_s]
        changed = set()
        for row in due:
            changed |= self._apply(row)
        return changed

    def _read_meta(self) -> None:
        """meta.json (the run log's status and start, its end once finalized), read again when it changes."""
        try:
            stamp = _file_stamp(self.run_dir / "meta.json")
            if stamp != self.meta_stamp:
                self.meta, self.meta_stamp = json.loads((self.run_dir / "meta.json").read_text()), stamp
        except (OSError, ValueError):
            pass

    def drawing(self, now_s: float | None = None) -> bool:
        """Whether the run still draws at now_s: its run log not finalized yet, or finalized after now_s (a bag
        replayed on its own clock meets the end when it gets there). A run that has ended draws nothing on the
        viewer: between draws the design map and the strokes are blank (2026-11-09)."""
        if self.meta.get("status") in (None, "running"):
            return True
        ended = stamp_s(self.meta.get("ended_at"))
        return ended is not None and now_s is not None and now_s < ended

    def summary(self) -> dict:
        """The run for the status (ros_status.items): {id, t, index, total, done, started_s, ended_s, status}."""
        status = self.meta.get("status")
        return {"id": self.run_dir.name, "t": self.t, "index": self.next_op(), "total": len(self.ops),
                "done": sum(counts(self.rows, self.arm).values()), "status": status,
                "started_s": stamp_s(self.meta.get("started_at") or self.run_dir.name),
                "ended_s": stamp_s(self.meta.get("ended_at")) if status not in (None, "running") else None}

    def _apply(self, row: dict) -> set[str]:
        if row.get("arm") != self.arm:
            return set()
        self.rows.append(row)
        self.t = float(row.get("t", self.t or 0.0))
        event = row.get("event")
        if event == "page" and row.get("page"):
            self.page, self.print_from_page = row["page"], PAGE_ON_PRINT   # set up again: the page in use is on the print
            return {"page", "planned", "done"}
        if event in ("pen_trim", "depth_hold"):
            return self._trim_row(row)
        if event == "sent":
            return self._sent_row(row)
        if event == "dip_phase" and row.get("phase") == "dwell" and row.get("status") == "ok":
            self.dips[row.get("slot")] += 1
            return {"palette"}
        if event in ("done", "aborted") and row.get("line"):
            line = mapped(self.on_print_by.get(row["op"], PAGE_ON_PRINT), row["line"])
            self.lines.setdefault(row["op"], []).append(line)
            return {"done", "design"}
        return set()

    def _sent_row(self, row: dict) -> set[str]:
        """A sent row: its trim cap, and for planned strokes the print_from_page it drew under."""
        self.trim_cap = (row.get("op"), row.get("trim_cap_m"))
        if row.get("op") not in self.planned:
            return set()
        m = self.on_print_by[row["op"]] = sent_print_from_page(row)
        if np.array_equal(m, self.print_from_page):
            return set()
        self.print_from_page = m
        return {"planned", "done"}

    def _trim_row(self, row: dict) -> set[str]:
        """A pen_trim row: its cartridge's trim. A depth_hold row: the cartridge whose depth hold waits for the keys
        (`holding`; none once sampled, taken or left), the cap that hold takes them at, and its sample of how many."""
        if row["event"] == "pen_trim":
            self.trims[row.get("cartridge") or self._cartridge(row.get("resource"))] = float(row.get("trim_m", 0.0))
            return set()
        self.holding = row.get("cartridge") if row.get("state") == "holding" else None
        if self.holding:
            self.trim_cap = (row.get("op"), row.get("trim_cap_m"))
        self.hold_sample = (row["sample"], row["samples"]) if self.holding and row.get("samples", 1) > 1 else None
        return set()

    @property
    def pattern_id(self) -> str | None:
        """The print the run draws on (its run log's arms.<arm>.pattern_id); None before meta.json says."""
        return ((self.meta.get("arms") or {}).get(self.arm) or {}).get("pattern_id") or None

    def colour(self, op_id: str) -> tuple[int, int, int]:
        """The stroke's ink colour, lifted (black ink reads on a dark view)."""
        return lift(self.resources.get(self.by_id[op_id].get("resource_id"), {}).get("rgb") or (0, 0, 0))

    def next_op(self) -> int | None:
        """Index of the op the run is on, or does next, from the ledger."""
        return next_index(self.ops, self.rows, self.arm)

    def ink(self, index: int | None) -> dict | None:
        """{ink, slot} of the op at index (its resource), or None."""
        if index is None or not 0 <= index < len(self.ops):
            return None
        resource = self.resources.get(self.ops[index].get("resource_id")) or {}
        return {"ink": resource.get("ink_id"), "slot": resource.get("slot")}

    def _cartridge(self, resource_id) -> str | None:
        """The cartridge (its tool) whose trim a resource takes, as the executor keys it; an unknown one stands alone."""
        resource = self.resources.get(resource_id)
        return cartridge(resource) if resource else resource_id

    def _read_trim_limit(self) -> None:
        """motion.yaml's pen.trim.limit_m as the run directory holds it, read again when it changes."""
        import yaml

        path = self.run_dir / "motion.yaml"
        try:
            stamp = _file_stamp(path)
            if stamp != self.motion_stamp:
                self.trim_limit_m = float(yaml.safe_load(path.read_text())["pen"]["trim"]["limit_m"])
                self.motion_stamp = stamp
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
            pass

    def trim(self, index: int | None) -> dict | None:
        """{m, limit_m, used_m, hold} (plus `sample` on a multi-sample hold) of the op at index's resource
        (ros_status.trim_item), or None when index is out of range: its pen trim (0 before its first pen_trim row),
        motion.yaml's pen.trim limit_m as the run directory holds it (each draw goal writes it; None unread), and the
        trim that op takes (m, or capped at its sent/held row's trim_cap_m, the skin read along it). hold: its
        cartridge's depth hold waits for the keys (a depth_hold row), at the cap of the stroke it holds on, whichever
        op that is; sample: (its number, how many) for a hold at several."""
        if index is None or not 0 <= index < len(self.ops):
            return None
        self._read_trim_limit()
        op = self.ops[index]
        cart = self._cartridge(op.get("resource_id"))
        hold = self.holding == cart
        m = self.trims.get(cart, 0.0)
        cap = self.trim_cap[1] if hold or self.trim_cap[0] == op.get("id") else None
        result = {"m": m, "limit_m": self.trim_limit_m, "used_m": m if cap is None else max(m, float(cap)),
                  "hold": hold}
        if hold and self.hold_sample:
            result["sample"] = self.hold_sample
        return result

    def dip_slot(self, index: int | None) -> str | None:
        """The next dip's cap or rinse slot, including an initial rinse when the program requests one."""
        if index is None:
            return None
        for i in range(index, len(self.ops)):
            op = self.ops[i]
            if op.get("op") == "dip":
                return op.get("slot")
            if op.get("op") == "tool_change" and (slot := self._rinse_slot(i)):
                return slot
        return None

    def _rinse_slot(self, index: int) -> str | None:
        op = self.ops[index]
        resource = self.resources.get(op.get("resource_id")) or {}
        activation = resource.get("activation") or {}
        if activation.get("method") != "rinse":
            return None
        if op.get("initial"):
            return activation.get("slot") if self.rinse_first else None
        previous = self.resources.get(self.ops[index - 1].get("resource_id")) if index else None
        if previous and cartridge(previous) == cartridge(resource) and previous.get("ink_id") == resource.get("ink_id"):
            return None
        return activation.get("slot")

    def current(self, op_id: str, arc_m: float) -> np.ndarray | None:
        """The stroke the pen is drawing, cut at arc_m, in the print's frame (on_page puts it where the pen is)."""
        points = self.planned.get(op_id)
        return None if points is None else cut(points, arc_m)

    def on_page(self, points) -> np.ndarray:
        """Print-frame points on the page in use, where the print is now: the newest stroke's correction undone."""
        m = self.print_from_page
        return (np.asarray(points, float).reshape(-1, 2) - m[:, 2]) @ np.linalg.inv(m[:, :2]).T

    def on_print(self, points) -> np.ndarray:
        """Points of the page in use (the tip, measured there) on the print, by the newest stroke's correction."""
        return mapped(self.print_from_page, points)


# --- placement ------------------------------------------------------------------------------------------------------
def page_surface(page: dict | None, fitted: bool):
    """The page row's curved surface (tatbot_motion.surface.PageSurface over `used`) on a fitted page, else None."""
    field = ((page or {}).get("surface") or {}).get("field")
    if not fitted or not field or "used" not in (page or {}):
        return None
    from tatbot_motion.surface import HeightField, PageSurface

    return PageSurface(page["used"], HeightField.from_dict(field))


def page_local(points, surface=None, *, chart: bool = True, within_fit: bool = False) -> np.ndarray:
    """(N, 3) page-frame points of print (u, v) points (chart) or base-plane (x, y) points (a measured line): the
    plane's z = 0, or on a curved surface its height there (PageSurface.lift without the base). within_fit: past the
    field's extent the height of its nearest edge, not the spline's tangent-plane extrapolation; a stroke keeps the
    lift the arm follows."""
    pts = np.asarray(points, float).reshape(-1, 2)
    if surface is None:
        return np.column_stack([pts, np.zeros(len(pts))])
    xy = surface.chart.to_plane(pts) if chart else pts
    x0, y0, x1, y1 = surface.height.extent if within_fit else (-np.inf, -np.inf, np.inf, np.inf)
    return np.column_stack([xy, surface.height(np.column_stack([np.clip(xy[:, 0], x0, x1), np.clip(xy[:, 1], y0, y1)]))])


def page_grid(size_m, surface=None, step_m: float = 0.01) -> list[np.ndarray]:
    """The page as lines of constant u and v every step_m over its size, page frame (on the surface when curved,
    within its fit)."""
    w, h = size_m[0] / 2, size_m[1] / 2
    us, vs = np.linspace(-w, w, max(2, round(2 * w / step_m) + 1)), np.linspace(-h, h, max(2, round(2 * h / step_m) + 1))
    fine_u, fine_v = np.linspace(-w, w, 24), np.linspace(-h, h, 32)
    lines = [np.column_stack([np.full(len(fine_v), u), fine_v]) for u in us]
    lines += [np.column_stack([fine_u, np.full(len(fine_u), v)]) for v in vs]
    return [page_local(line, surface, within_fit=True) for line in lines]


def page_lines(size_m, clear_m, surface=None) -> list[np.ndarray]:
    """The page layer, page frame: the print's edge and its clear centre (each side cut in 24), then page_grid."""
    edges = [page_local(rectangle(*s, per_side=24)[:, :2], surface, within_fit=True) for s in (size_m, clear_m)]
    return edges + page_grid(size_m, surface)


def table_grid(span_x=(-0.10, 0.60), span_y=(-0.45, 0.45), step_m: float = 0.05) -> list[np.ndarray]:
    """A nominal table plane, the arm base's z = 0, as a line grid in the base frame."""
    xs, ys = np.arange(span_x[0], span_x[1] + 1e-9, step_m), np.arange(span_y[0], span_y[1] + 1e-9, step_m)
    lines = [np.array([[x, span_y[0], 0.0], [x, span_y[1], 0.0]]) for x in xs]
    return lines + [np.array([[span_x[0], y, 0.0], [span_x[1], y, 0.0]]) for y in ys]


# --- the robot ------------------------------------------------------------------------------------------------------
def mesh_asset(path) -> tuple[bytes, str | None]:
    """A visual mesh's bytes for Rerun's Asset3D, and its media type (None: from the file name). A binary glTF loses
    its texture samplers: Rerun 0.36 always samples mesh textures repeating and trilinear and warns once per
    primitive about any other setting (the wrist tags ask for nearest and clamp-to-edge), so the look is the same
    and only the warnings go."""
    import struct

    data = Path(path).read_bytes()
    if data[:4] != b"glTF" or len(data) < 20 or data[16:20] != b"JSON":
        return data, None
    size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + size])
    if "samplers" not in doc:
        return data, None
    doc.pop("samplers")
    for texture in doc.get("textures", []):
        texture.pop("sampler", None)
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    rest = data[20 + size:]
    head = data[:8] + struct.pack("<I", 20 + len(text) + len(rest)) + struct.pack("<I", len(text)) + b"JSON"
    return head + text + rest, "model/gltf-binary"


def visuals_digest(meshes, cylinders) -> str:
    """A digest of what a set of visuals puts on screen: `meshes` as (visual, bytes, media type), `cylinders` as
    `cylinders()` gives them. Two sets with one digest draw the same, so a viewer holding the first needs no second."""
    import hashlib

    digest = hashlib.sha256()
    for v, contents, media in meshes:
        digest.update(json.dumps([v["link"], v["name"], media, np.asarray(v["link_from_visual"], float).round(9).tolist(),
                                  np.asarray(v["scale"], float).tolist(),
                                  None if v["rgba"] is None else np.asarray(v["rgba"], float).tolist()]).encode())
        digest.update(hashlib.sha256(contents).digest())
    digest.update(json.dumps(cylinders, sort_keys=True, default=lambda x: np.asarray(x, float).round(9).tolist()).encode())
    return digest.hexdigest()


def mesh_path(uri: str, base_dir, packages=None) -> Path | None:
    """A URDF mesh filename as a local path: file://, package://<pkg>/ (through `packages(pkg) -> share dir`), or
    relative to the URDF's directory."""
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        return Path(unquote(parsed.path))
    if parsed.scheme == "package":
        share = packages(parsed.netloc) if packages else None
        return Path(share) / unquote(parsed.path).lstrip("/") if share else None
    return Path(base_dir) / uri if not parsed.scheme else None


def tag_asset(family: str, tag_id: int, edge_m: float) -> str:
    """A tag's textured quad under urdf/, as scripts/vision/generate_wrist_tags.py --viewer-assets writes it: the
    marker and its one-module white quiet zone, the black square edge_m wide, in the tag frame (+z out of the face)."""
    return f"meshes/tags/{family.removeprefix('apriltag_')}_{int(tag_id):03d}_{round(edge_m * 1000)}mm/tag.glb"


def is_tag_quad(path) -> bool:
    """Whether a visual's mesh is a tag's quad (tag_asset)."""
    return Path(path).name == "tag.glb" and Path(path).parent.parent.name == "tags"


def _out_of_face(pose) -> np.ndarray:
    """A tag quad's pose TAG_LIFT_M along its own +z, out of the face it is stuck on."""
    lifted = np.array(pose, float)
    lifted[:3, 3] += lifted[:3, 2] * TAG_LIFT_M
    return lifted


def _materials(root) -> dict[str, str]:
    return {m.get("name"): m.find("color").get("rgba") for m in root.findall("material") if m.find("color") is not None}


def _rgba(text: str | None):
    return tuple(int(round(float(v) * 255)) for v in text.split()) if text else None


def _visual_rgba(visual, materials: dict):
    material = visual.find("material")
    if material is None:
        return None
    color = material.find("color")
    return _rgba(color.get("rgba") if color is not None else materials.get(material.get("name")))


def material_rgba(urdf_path, name: str = ARM_MATERIAL):
    """A URDF's named top-level material as 0-255 RGBA, or None."""
    return _rgba(_materials(ET.parse(urdf_path).getroot()).get(name))


def _visual(link: str, k: int, visual, materials: dict, base_dir, packages) -> dict | None:
    from tatbot_description.transforms import rpy_matrix

    geometry = visual.find("geometry")
    shape = geometry[0] if geometry is not None and len(geometry) else None
    origin = visual.find("origin")
    if origin is None:
        pose = np.eye(4)
    else:
        xyz = [float(v) for v in (origin.get("xyz") or "0 0 0").split()]
        rpy = [float(v) for v in (origin.get("rpy") or "0 0 0").split()]
        pose = rpy_matrix(xyz, rpy)
    out = {"link": link, "name": f"visual_{k}", "link_from_visual": pose, "rgba": _visual_rgba(visual, materials)}
    if shape is not None and shape.tag == "mesh":
        path = mesh_path(shape.get("filename", ""), base_dir, packages)
        scale = [float(v) for v in (shape.get("scale") or "1 1 1").split()]
        if path and is_tag_quad(path):
            out["link_from_visual"] = _out_of_face(pose)
        return {**out, "kind": "mesh", "path": path, "scale": scale} if path and path.is_file() else None
    if shape is not None and shape.tag == "cylinder":
        return {**out, "kind": "cylinder", "radius": float(shape.get("radius")), "length": float(shape.get("length"))}
    return None


def urdf_visuals(urdf_path, packages=None, rgba=None) -> list[dict]:
    """Every link's mesh and cylinder visuals (collision geometry ignored; a mesh not found on disk is left out):
    {link, name, kind, link_from_visual, rgba, path + scale | radius + length}. rgba: the colour of a visual that names
    none. A tag's quad (is_tag_quad) is moved out of its face (TAG_LIFT_M)."""
    root = ET.parse(urdf_path).getroot()
    materials = _materials(root)
    out = []
    for link in root.findall("link"):
        for k, visual in enumerate(link.findall("visual")):
            item = _visual(link.get("name"), k, visual, materials, Path(urdf_path).parent, packages)
            if item is not None:
                out.append({**item, "rgba": item["rgba"] or rgba})
    return out


def cylinders(visuals) -> dict[str, dict]:
    """A link's cylinder visuals batched, in its frame: {link: {centers, quaternions, radii, lengths, colors}}."""
    from tatbot_description.transforms import matrix_quat

    out: dict[str, dict] = {}
    for v in visuals:
        if v["kind"] != "cylinder":
            continue
        batch = out.setdefault(v["link"], {"centers": [], "quaternions": [], "radii": [], "lengths": [], "colors": []})
        batch["centers"].append(v["link_from_visual"][:3, 3])
        batch["quaternions"].append(matrix_quat(v["link_from_visual"]))
        batch["radii"].append(v["radius"])
        batch["lengths"].append(v["length"])
        batch["colors"].append(v["rgba"] or (200, 200, 200, 255))
    return out


# --- the palette ----------------------------------------------------------------------------------------------------
def _tagged_visuals(repo: Path, robot_urdf, urdf: Path, target_name: str, link: str, tag_pose) -> list[dict]:
    target = json.loads((repo / "config" / "fiducials.json").read_text())["targets"][target_name]
    path = repo / "urdf" / tag_asset(target["family"], target["ids"][0], target["edge_m"])
    tag = {"link": link, "name": f"tag_{target['ids'][0]}", "kind": "mesh", "rgba": None, "path": path,
           "scale": [1.0, 1.0, 1.0], "link_from_visual": _out_of_face(tag_pose)}
    return urdf_visuals(urdf, rgba=material_rgba(robot_urdf)) + ([tag] if path.is_file() else [])


def palette_visuals(repo, robot_urdf) -> list[dict]:
    """The palette's visuals in palette_root, as urdf_visuals gives them: its URDF's print in the arm's colour (robot_urdf's
    ARM_MATERIAL), then the palette tag's quad (fiducials.json's palette target; the seat holds its first id) at the
    URDF's palette_tag, TAG_LIFT_M out of its seat; no quad when the repo has no asset for it."""
    from tatbot_motion import station

    repo = Path(repo)
    urdf = repo / "urdf" / "palette.urdf"
    return _tagged_visuals(repo, robot_urdf, urdf, "palette", "palette_root", station.palette_from_tag(urdf))


def palette_pose(repo, arm: str, fix_path, touch_path=None) -> dict:
    """{base_from_palette, base_from_rinse, measured_s, how}: the station touch carried over the fix (touched_palette
    with the touch's own tool and tcp), else the fix alone, saying why; and the rinse holder as the same fix placed it,
    carried with the palette (tatbot_motion.rinse), None when that fix did not place it."""
    from tatbot_motion import rinse, station

    fix = station.StationFix.from_dict(json.loads(Path(fix_path).read_text()))
    urdf = Path(repo) / "urdf" / "palette.urdf"
    try:
        touch = station.load_touch(arm, touch_path)
        pose = station.touched_palette(touch, fix, tool_id=touch.tool_id, tcp_m=touch.tcp_m,
                                       joint_offsets=touch.joint_offsets, palette_urdf=urdf)
        how = "touched"
    except (station.StaleStationError, ValueError, KeyError, OSError) as why:
        pose, how = np.asarray(fix.base_from_palette, float), f"fix only: {why}"
    return {"base_from_palette": pose, "base_from_rinse": None if fix.rinse is None else rinse.carried(fix, pose),
            "measured_s": station.parse_utc(fix.measured_utc), "how": how}


def _cap_state(load, inks: dict) -> tuple[str, str]:
    """(state, what the label says of a cap that is not loaded). loaded: what a dip admits (tatbot_session.cap): the
    cap there, a catalog ink and its level; empty: a cap declared with no ink; absent: no cap; unknown: anything else,
    a cap never declared or declared unknown, an ink with no level, or an ink the catalog does not hold."""
    if load is None or load.cap_present is None:
        return "unknown", "unknown"
    if load.cap_present is False:
        return "absent", "no cap"
    if not load.ink_id:
        return "empty", "empty"
    if load.ink_id not in inks:
        return "unknown", f"{load.ink_id}? not an ink"
    return ("loaded", "") if load.level_lower_bound_m is not None else ("unknown", f"{ink_word(load.ink_id)}, level?")


def ink_word(ink_id: str) -> str:
    """An ink id's last word, the colour in every catalog id (nighthawk_black -> black, snow_white -> white)."""
    return str(ink_id).rsplit("_", 1)[-1]


def _cap(slot: str, rim, radius: float, size: dict, load, inks: dict, dips: int) -> dict:
    state, said = _cap_state(load, inks)
    loaded = state == "loaded"
    wall, outside = float(size.get("wall_m", 0.0005)), float(size["height_m"])
    height = outside if state != "absent" else 0.0
    level = float(load.level_lower_bound_m) if loaded else None
    trimmed = slot.removeprefix("inkcap_")
    prefix = trimmed[0] if trimmed != slot else ""
    alias = f"{prefix}{trimmed.rsplit('_', 1)[-1]}".upper()   # inkcap_large_1 -> L1, rinse_cup -> CUP
    took = f" · {dips} dip{'' if dips == 1 else 's'}" if dips else ""
    fill = None if level is None else min(level / (outside - wall), 1.0)
    if loaded:
        brief = f"{alias} {ink_word(load.ink_id)} ≥{fill:.0%}"
        text = f"{alias} {ink_word(load.ink_id)} ≥{level * 1000:.1f} mm {fill:.0%}{took}"
    else:
        brief = text = f"{alias} {said}{took}"
    return {"slot": slot, "alias": alias, "state": state, "ink": load.ink_id if loaded else None,
            "rgb": lift(inks[load.ink_id].rgb) if loaded else None, "rim": rim, "radius": float(radius),
            "height": height, "inner_radius": float(radius) - wall, "floor": rim - [0.0, 0.0, outside - wall],
            "level": level, "fill": fill, "dips": dips, "text": text, "brief": brief}


def caps(repo, base_from_palette, dips: Counter) -> list[dict]:
    """Each cap in palette_root, in its slot's order: {slot, alias (L1), state (loaded, empty, unknown, absent; see
    _cap_state), ink, rgb (lifted ink colour, loaded caps only), rim (where it would stand without a cap), radius
    (outside), height (0 without a cap), inner_radius, floor (inside), level (m of ink over the floor, a lower bound
    recorded at load), fill (level over the inner depth), dips (the run's from it), text (its label), brief (the
    status board's)}. The DEPLOYED repo's palette load; never the simulator's ink volume model."""
    import ink_spec
    import yaml
    from tatbot_motion import station

    repo = Path(repo)
    load = ink_spec.load_palette_load(repo)
    inks = ink_spec.load_inks(repo)
    sizes = yaml.safe_load((repo / "config" / "palette.yaml").read_text())
    rims = station.inkcap_rims(repo / "urdf" / "palette.urdf", repo / "config" / "palette.yaml",
                               base_from_palette=base_from_palette)
    return [_cap(slot, rim, radius, sizes["sizes"][sizes["slots"][slot]["size"]], load.get(slot), inks, dips[slot])
            for slot, rim, radius in rims]


# The Demo scene's default eye (rust/visiond/src/rerun_viewer.rs DEMO_EYE and DEMO_LOOK_AT, z up; keep in step) in the
# arm base, Rerun's 55° vertical field of view, and the station's Scene pane under its title bar, pixels.
DEMO_VIEW = {"eye": (0.44, 0.68, 0.60), "look_at": (0.24, 0.10, 0.15), "fov_y_deg": 55.0, "pane_px": (860.0, 642.0)}
# The caps' labels, laid out in the Demo eye's pixels as the station draws a label (1.35 px/pt: Xft.dpi 144 times the
# viewer's zoom 0.9): Rerun centres a label's box on its point, the box's top `top_px` under it, `box_px` high, its text
# `em_px` an em (label_px) and `pad_px` a side. At the Scene's scale the palette's seventeen caps sit only millimetres
# apart, so labels on the caps pile up: they stand in a column `gap_px` left of the caps instead, centred on one line,
# rows `pitch_px` apart (half again a box), so they stay apart and off the caps while a touch turns the eye up to 30°
# or tilts it 15° at the same zoom; `tatbot viewer reset` brings the eye back. Each cap's mark stands `lift_m` over its
# rim, clear of the D555 cloud, which lies on the caps' tops; the column stands `toward_eye_m` nearer the eye, so its
# leaders clear it too.
CAP_LABELS = {"lift_m": 0.02, "toward_eye_m": 0.06, "em_px": 17.0, "pad_px": 6.0, "top_px": 1.5, "box_px": 30.0,
              "gap_px": 48.0, "pitch_px": 48.0, "end_px": 6.0, "stub_px": 12.0, "margin_px": 8.0}
CAP_FOOTNOTE = "≥ level as recorded at load"
MARK_RADII = {"next": -4.0, "loaded": -3.5, "unknown": -3.0, "empty": -2.0, "absent": -2.0}   # UI points


def demo_camera(view=DEMO_VIEW) -> tuple[np.ndarray, np.ndarray, float]:
    """(eye, rows [right, down, forward] of the view, focal length in pixels)."""
    eye = np.asarray(view["eye"], float)
    forward = np.asarray(view["look_at"], float) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    return eye, np.array([right, np.cross(forward, right), forward]), view["pane_px"][1] / 2 / np.tan(
        np.radians(view["fov_y_deg"]) / 2)


def to_screen(points, view=DEMO_VIEW) -> tuple[np.ndarray, np.ndarray]:
    """Points in the arm base -> (their pixels in the Scene pane, x right and y down; their depth from the eye)."""
    eye, axes, focal = demo_camera(view)
    local = (np.asarray(points, float) - eye) @ axes.T
    return focal * local[:, :2] / local[:, 2:] + np.asarray(view["pane_px"]) / 2, local[:, 2]


def from_screen(pixels, depth, view=DEMO_VIEW) -> np.ndarray:
    """Pixels in the Scene pane at a depth from the eye -> points in the arm base (to_screen's inverse)."""
    eye, axes, focal = demo_camera(view)
    xy = (np.asarray(pixels, float) - np.asarray(view["pane_px"]) / 2) * depth / focal
    return eye + np.column_stack([xy, np.full(len(xy), depth)]) @ axes


def _char_em(ch: str) -> float:
    if ch in " .,'·!ijlrtfI1":
        return 0.3
    if ch in "mwMW%":
        return 0.85
    if ch.isupper() or ch.isdigit() or ch == "≥":
        return 0.63
    return 0.55


def label_px(text: str, layout=CAP_LABELS) -> float:
    """A label's box width on the station, pixels, from its characters' widths in the viewer's font (Inter), in ems."""
    return sum(_char_em(ch) for ch in text) * layout["em_px"] + 2 * layout["pad_px"]


def label_column(marks, led, rest, footnote: str | None, view=DEMO_VIEW, layout=CAP_LABELS):
    """The label column at the Demo eye, in the arm base: (rows top to bottom as (text, mark index or None), each row's
    label point, {mark index: its leader's elbow and end}). marks: every cap's mark; led: (text, mark index) for each
    cap with its own row and leader, ordered as the eye sees their marks so no leader crosses another, centred on
    them; rest: texts with no cap, then the footnote, under them (the least needed rows are the first a moved eye
    loses past the pane's foot, near which the palette sits). Rows stand `pitch_px` apart, the column moved into the
    pane; the labels centred on one line (a label's width does not move its row when the eye turns), the widest
    `gap_px` left of the leftmost mark; a leader runs from its mark to `end_px + stub_px` right of the widest label,
    then level to `end_px` from its own label's edge, never through a label. Layouts without leaders can omit those
    two dimensions."""
    pixels, depth = to_screen(marks, view)
    led = sorted(led, key=lambda row: pixels[row[1], 1])
    rows = led + [(text, None) for text in rest] + [(footnote, None)] * bool(footnote and led)
    centred = len(led) or len(rows)   # the led rows on their marks, else every row on every mark
    anchor_indices = [k for _, k in led] or slice(None)
    y = pixels[anchor_indices, 1].mean() + (np.arange(len(rows)) - (centred - 1) / 2) * layout["pitch_px"]
    margin = layout["box_px"] / 2 + layout["margin_px"]
    shift_up = min(0.0, view["pane_px"][1] - margin - y.max())
    shift_down = margin - y.min()
    y += max(shift_up, shift_down)   # into the pane, the top first
    widths = np.array([label_px(text, layout) for text, _ in rows])
    right_edge = pixels[:, 0].min() - layout["gap_px"]
    near_depth = depth.mean() - layout["toward_eye_m"]
    max_width = widths.max()
    label_xy = np.column_stack([np.full(len(rows), right_edge - max_width / 2),
                                y - layout["top_px"] - layout["box_px"] / 2])
    points = from_screen(label_xy, near_depth, view)
    leaders = {}
    for n, (_, k) in enumerate(led):
        elbow_x = right_edge + layout["end_px"] + layout["stub_px"]
        end_x = right_edge - (max_width - widths[n]) / 2 + layout["end_px"]
        leaders[k] = from_screen(np.column_stack([[elbow_x, end_x], [y[n]] * 2]), near_depth, view)
    return rows, points, leaders


def _cap_label_rows(caps: list[dict], highlight: str | None) -> tuple[list, dict[str, str]]:
    """Individual (label, cap index) pairs and grouped labels mapped to their display state, in slot order."""
    individual = []
    groups: dict[str, list[dict]] = {}
    for index, cap in enumerate(caps):
        if cap["slot"] == highlight:
            individual.append(("next dip: " + cap["text"], index))
        elif cap["state"] == "loaded":
            individual.append((cap["text"], index))
        else:
            description = cap["text"].removeprefix(cap["alias"] + " ")
            groups.setdefault(description, []).append(cap)

    grouped = {}
    for description, group in groups.items():
        aliases = " ".join(cap["alias"] for cap in group)
        grouped[f"{aliases} {description}"] = group[0]["state"]
    return individual, grouped


def _cap_rgb(cap: dict, highlight: str | None) -> tuple[int, int, int]:
    return NEXT_RGB if cap["slot"] == highlight else CAP_RGB[cap["state"]]


def _mark_radius(cap: dict, highlight: str | None) -> float:
    return MARK_RADII["next" if cap["slot"] == highlight else cap["state"]]


def _bodies(caps: list[dict], rgba) -> tuple[str, dict]:
    """Caps as clear solids, outside dimensions; an empty batch clears what an earlier log drew."""
    return ("Cylinders3D", {
        "centers": [c["rim"] - [0.0, 0.0, c["height"] / 2] for c in caps], "radii": [c["radius"] for c in caps],
        "lengths": [c["height"] for c in caps], "colors": [rgba for _ in caps], "fill_mode": "solid"})


def _cap_rings(caps: list[dict], highlight: str | None, *, idle_radius: float) -> tuple[str, dict]:
    """Wireframe rings around each cap's outside (flat ring where an absent cap's rim would sit)."""
    return ("Cylinders3D", {
        "centers": [c["rim"] - [0.0, 0.0, c["height"] / 2] for c in caps],
        "radii": [c["radius"] + 0.0005 for c in caps], "lengths": [max(c["height"], 0.0002) for c in caps],
        "colors": [_cap_rgb(c, highlight) for c in caps], "fill_mode": "majorwireframe",
        "line_radii": [-1.5 if c["slot"] == highlight else -1.0 if c["state"] == "loaded" else idle_radius
                       for c in caps]})


def _liquid_columns(caps: list[dict]) -> tuple[str, dict]:
    """Each loaded cap's ink or water as a solid column from its inner floor up to its recorded level."""
    loaded = [c for c in caps if c["state"] == "loaded"]
    return ("Cylinders3D", {
        "centers": [c["floor"] + [0.0, 0.0, c["level"] / 2] for c in loaded], "lengths": [c["level"] for c in loaded],
        "radii": [c["inner_radius"] for c in loaded], "colors": [c["rgb"] for c in loaded], "fill_mode": "solid"})


def palette_layers(caps: list[dict], base_from_palette, highlight: str | None = None) -> dict[str, tuple[str, dict]]:
    """{entity under the palette: (rerun archetype, its arguments)}, in palette_root, each cap by its state (CAP_RGB;
    widths in UI points, so they hold at the scene's scale):
      caps    a ring round each cap's outside, full height: loaded bold, the current or next dip's slot bolder in
              NEXT_RGB; no cap a flat ring where its rim would be
      bodies  each cap that is there as a clear solid (CAP_BODY_RGBA), so it reads as a cap whatever its state
      ink     each loaded cap's ink as a solid column from its inner floor up to the level recorded at load
      marks   each cap's mark `lift_m` over its rim (the ring and ink can hide under the D555 cloud; this cannot)
      labels  in a column (label_column): each loaded or next cap's own row (alias, ink, level, fill, the run's dips),
              the others grouped by what they say (`M1 S1 S2 M2 L2 empty`), then CAP_FOOTNOTE
      leaders each cap's stem from its rim to its mark, and on from a loaded or next cap's mark to its row"""
    pose = np.asarray(base_from_palette, float)
    marks = [c["rim"] + [0.0, 0.0, CAP_LABELS["lift_m"]] for c in caps]
    led, rest = _cap_label_rows(caps, highlight)
    rows, points, leaders = label_column(transform(pose, marks), led, list(rest), CAP_FOOTNOTE)
    to_palette = np.linalg.inv(pose)
    return {
        "bodies": _bodies([c for c in caps if c["height"] > 0], CAP_BODY_RGBA),
        "caps": _cap_rings(caps, highlight, idle_radius=-0.6),
        "ink": _liquid_columns(caps),
        "marks": ("Points3D", {
            "positions": marks, "colors": [_cap_rgb(c, highlight) for c in caps],
            "radii": [_mark_radius(c, highlight) for c in caps]}),
        "labels": ("Points3D", {
            "positions": transform(to_palette, points), "radii": -0.5, "labels": [text for text, _ in rows],
            "colors": [_cap_rgb(caps[k], highlight) if k is not None else CAP_RGB[rest.get(text, "empty")]
                       for text, k in rows],
            "show_labels": True}),
        "leaders": ("LineStrips3D", {
            "strips": [[c["rim"], mark, *transform(to_palette, leaders[k])] if k in leaders else [c["rim"], mark]
                       for k, (c, mark) in enumerate(zip(caps, marks, strict=True))],
            "radii": -0.75, "colors": [(*_cap_rgb(c, highlight), 160) for c in caps]}),
    }


# --- the rinse holder -----------------------------------------------------------------------------------------------
def rinse_visuals(repo, robot_urdf) -> list[dict]:
    """The rinse holder's visuals in rinse_root, as palette_visuals gives the palette's: its print in the arm's
    colour, then its tag's quad (fiducials.json's rinse target) at the URDF's rinse_tag."""
    from tatbot_motion import rinse

    repo = Path(repo)
    urdf = repo / rinse.URDF
    return _tagged_visuals(repo, robot_urdf, urdf, "rinse", "rinse_root", rinse.frame(urdf, "rinse_tag"))


def rinse_cup(repo, dips: Counter) -> dict:
    """The rinse cup in rinse_root, as `caps` gives each of the palette's: its water by the owner's palette load."""
    import ink_spec
    import yaml
    from tatbot_motion import rinse

    repo = Path(repo)
    sizes = yaml.safe_load((repo / "config" / "palette.yaml").read_text())
    size = sizes["sizes"][sizes["slots"][rinse.SLOT]["size"]]
    rim = rinse.frame(repo / rinse.URDF, rinse.SLOT) @ [0.0, 0.0, float(size["height_m"]), 1.0]
    return _cap(rinse.SLOT, rim[:3], float(size["diameter_m"]) / 2, size, ink_spec.load_palette_load(repo).get(rinse.SLOT),
                ink_spec.load_inks(repo), dips[rinse.SLOT])


def rinse_layers(cup: dict, highlight: str | None = None) -> dict[str, tuple[str, dict]]:
    """{entity under the rinse holder: (rerun archetype, its arguments)}, in rinse_root: the cup's ring, its clear body
    (CUP_BODY_RGBA; none when the cup is declared gone) and its water as palette_layers draws a cap's (NEXT_RGB when
    the next thing the tool goes into is the cup), and its label on a mark over the rim. The holder stands alone, so
    its one label needs no column."""
    rgb = _cap_rgb(cup, highlight)
    mark = cup["rim"] + [0.0, 0.0, CAP_LABELS["lift_m"]]
    text = ("next: " if cup["slot"] == highlight else "") + cup["text"]
    return {
        "body": _bodies([cup] if cup["height"] > 0 else [], CUP_BODY_RGBA),
        "cup": _cap_rings([cup], highlight, idle_radius=-1.0),
        "water": _liquid_columns([cup]),
        "label": ("Points3D", {"positions": [mark], "radii": _mark_radius(cup, highlight),
                               "labels": [text], "colors": [rgb], "show_labels": True}),
        "leader": ("LineStrips3D", {"strips": [[cup["rim"], mark]], "radii": -0.75, "colors": [(*rgb, 160)]}),
    }


# --- the wrist camera -----------------------------------------------------------------------------------------------
WRIST_RANGE_M = (0.07, 0.50)   # the D405's working range: nearer is noise, farther the room beyond the page


def wrist_depth(frames: dict, max_width: int = 320, range_m=WRIST_RANGE_M) -> dict | None:
    """The depth stream of one wrist-tap frame set (frame_set_wire.unpack's frames; '<camera>_depth'), every n-th pixel
    to at most max_width, a pixel outside range_m set to 0 (invalid, not drawn): {stamp_ns, ros_frame, depth (H, W) raw
    units, focal, principal (scaled to it), meter, source_size (width, height), step}."""
    name = next((key for key in frames if key.endswith("_depth")), None)
    if name is None:
        return None
    metadata, payload, data = frames[name]
    attributes, width, height = metadata["attributes"], int(payload["width"]), int(payload["height"])
    step = max(1, -(-width // max_width))
    k = json.loads(attributes["intrinsics"])
    scale = width / float(k.get("width") or width)
    units = float(attributes["depth_units_m"])
    depth = np.frombuffer(data, "<u2").reshape(height, width)[::step, ::step].copy()
    depth[(depth < range_m[0] / units) | (depth > range_m[1] / units)] = 0
    # RealSense centres pixel zero at 0, Rerun at 0.5. Slicing keeps source pixels 0, step, 2*step, ...
    principal = [((k[key] + 0.5) * scale - 0.5) / step + 0.5 for key in ("ppx", "ppy")]
    return {"stamp_ns": int(metadata["timestamps"]["normalized_unix_ns"]), "ros_frame": attributes["ros_frame"],
            "depth": depth, "focal": [k["fx"] * scale / step, k["fy"] * scale / step],
            "principal": principal, "meter": 1.0 / units, "source_size": (width, height), "step": step}


# The wrist cloud's look beside the overhead one (rust/visiond/src/depth_cloud.rs, keep in step): measured RGB with a
# tenth of a warm tint (the D555's is cool), each point `radius_share` of the gap to its neighbours at its range, so
# the cloud reads as a surface. `band` points per Points3D row keep each row the hub streams on within the cockpit's
# 60 KiB (12 B of position and 4 of colour a point); `max_points` bounds the cloud (a 320x180 plane at every 2nd pixel).
WRIST_CLOUD = {"tint": (255, 150, 40), "tint_share": 0.1, "radius_share": 0.6, "band": 3600, "max_points": 14400}


def wrist_cloud(frames: dict, decode=None, max_width: int = 320, range_m=WRIST_RANGE_M, style=WRIST_CLOUD) -> dict | None:
    """wrist_depth's frame plus its returns as an RGB cloud in the camera's optical frame: `points` (N, 3) float32
    metres (Rerun's pixel-centre rays under the same pinhole), `colors` (N, 3) uint8 sampled from the tap's colour at
    the same image position and tinted, and `bands`, (points, colors, radius m) rows of at most style['band'] points (a
    fixed count, so a smaller cloud's leftover rows come back empty and clear the last one's), each radius
    style['radius_share'] of the gap between neighbours at the row's mean range. `decode(jpeg bytes)` returns
    an (H, W, 3) RGB array or None; without it, or without a colour frame, every point takes the tint alone. A display
    derivative: no lens distortion (scripts/lib/rgbd_geometry.py owns deprojection)."""
    frame = wrist_depth(frames, max_width, range_m)
    if frame is None:
        return None
    depth = frame["depth"]
    stride = max(1, int(np.ceil(np.sqrt(np.count_nonzero(depth) / style["max_points"]))))
    ys, xs = np.nonzero(depth[::stride, ::stride])
    ys, xs = ys[:style["max_points"]] * stride, xs[:style["max_points"]] * stride   # a lumpy plane can still overshoot
    z = depth[ys, xs].astype(np.float64) / frame["meter"]
    (fx, fy), (px, py) = frame["focal"], frame["principal"]
    points = np.stack([(xs + 0.5 - px) / fx * z, (ys + 0.5 - py) / fy * z, z], axis=1).astype(np.float32)
    colors = _wrist_colors(frames, decode, xs, ys, frame, style)
    bands = _wrist_bands(points, colors, z, stride, frame["focal"], style)
    return {**frame, "points": points, "colors": colors, "bands": bands}


def _wrist_colors(frames: dict, decode, xs: np.ndarray, ys: np.ndarray, frame: dict, style: dict) -> np.ndarray:
    """Sample the tap's RGB at each retained depth pixel and blend with the wrist cloud's tint."""
    tint = np.asarray(style["tint"], np.float64)
    rgb = _wrist_rgb(frames, decode)
    if rgb is None:
        measured = np.broadcast_to(tint, (len(xs), 3))
    else:
        ch, cw = rgb.shape[:2]
        width, height = frame["source_size"]
        cx = ((xs * frame["step"] + 0.5) * cw / width).astype(int)
        cy = ((ys * frame["step"] + 0.5) * ch / height).astype(int)
        measured = rgb[cy, cx].astype(np.float64)
    share = float(style["tint_share"])
    return np.round(measured * (1.0 - share) + tint * share).astype(np.uint8)


def _wrist_bands(points: np.ndarray, colors: np.ndarray, z: np.ndarray, stride: int, focal: list[float],
                 style: dict) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Split the cloud into fixed-count streaming bands, each with a point radius from its mean range."""
    fx, fy = focal
    band = int(style["band"])
    gap_per_m = stride * 2.0 / (fx + fy)
    band_count = -(-int(style["max_points"]) // band)
    bands = []
    for i in range(band_count):
        start, stop = i * band, (i + 1) * band
        radius = float(style["radius_share"] * gap_per_m * z[start:stop].mean()) if start < len(z) else 0.0
        bands.append((points[start:stop], colors[start:stop], radius))
    return bands


def _wrist_rgb(frames: dict, decode):
    """The tap's colour as (H, W, 3) RGB, or None: no decoder, no '<camera>_color' JPEG, or one that will not decode."""
    name = next((key for key in frames if key.endswith("_color")), None)
    if decode is None or name is None:
        return None
    try:
        rgb = decode(bytes(frames[name][2]))
    except Exception:  # noqa: BLE001  (a bad JPEG costs the colours, never the cloud)
        return None
    if rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[2] != 3 or 0 in rgb.shape[:2]:
        return None
    return rgb

"""Where on a limb the work goes: a spot on the skin between its two sticker patches, for a drawing and a scan alike.

A spot is chosen by a tap on the 3D limb or in words, and is kept from the middle of the clear stretch toward the
stickers of one end, as the arm's program states it (tatbot_contracts.ros_program.limb_spot): the limb may move or be
learned again, and the spot stays on its skin. Everything here is in the limb's own frame, in millimetres: x along the
limb, y across it, z off the skin.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from tatbot_mcp.placement import (
    Point,
    SkinCorridor,
    StickerBox,
    Stroke,
    _convex_hull,
    _page_centre,
    _stroke_hits_box,
    _stroke_in_corridor,
    _turned,
    boxes_from_stickers,
    corridor_from_layout,
)

SPOT_FILE = "kiosk-spot.json"      # the spot chosen, and what goes there now: the kiosk's page draws it on the 3D limb
SPOT_SCHEMA = "tatbot.kiosk-spot/1"
SpotWord = Literal["middle", "wrist end", "elbow end", "closer to wrist", "closer to elbow", "beside last drawing"]
SPOT_WORDS: tuple[SpotWord, ...] = (
    "middle", "wrist end", "elbow end", "closer to wrist", "closer to elbow", "beside last drawing")
CLOSER_MM = 20.0
NEAR_MIDDLE_MM = 3.0               # a spot this near the middle is the middle
GAP_MM = 4.0                       # kept clear about what is drawn already
GRID_MM = (2.0, 1.0)               # spots tried along the limb, and across it
SPARE_MM = 1.0                     # a spot moved to fit has this much room, so that it still fits as the limb is read again
UNKNOWN_TURNS = range(0, 360, 15)  # the arm has not said which way the limb lies: a design may be turned any way
MOVED_MM = 2.0
LINE_POINTS = 48                   # a design's line on the 3D limb is drawn through this many points at most
KEPT_DRAWINGS = 8


@dataclass(frozen=True)
class Spot:
    along_mm: float              # from the middle of the clear stretch toward `toward`
    across_mm: float             # to the left of that way, looking down on the skin
    toward: tuple[int, ...]      # the stickers of one end patch

    def for_program(self) -> dict[str, Any]:
        return {"toward": list(self.toward), "along_m": round(self.along_mm / 1000.0, 4),
                "across_m": round(self.across_mm / 1000.0, 4)}


@dataclass(frozen=True)
class Shape:
    """What goes at a spot, about its own middle, in the page's millimetres: a design's strokes, or the probe's reach
    along the limb (`on_limb`: already in the limb's axes)."""

    kind: Literal["drawing", "scan"]
    name: str
    strokes: tuple[tuple[Point, ...], ...]
    on_limb: bool = False


class Limb:
    """A limb as measured: its stickers in its own frame, and which way it lies on the page a draw would lay now."""

    def __init__(self, layout: Mapping[str, Any]) -> None:
        self.stickers: list[Mapping[str, Any]] = list(layout["stickers"])
        self.patches = [tuple(int(m) for m in patch) for patch in layout["patches"]]
        self.corridor: SkinCorridor = corridor_from_layout(
            self.stickers, forearm_width_mm=layout.get("forearm_width_mm"), patches=self.patches)
        # A probe may lie beside a sticker, over none: its skin ends where the outer stickers do.
        ax, ay = self.corridor.along_axis
        along = [c[0] * ax + c[1] * ay for s in self.stickers for c in s.get("corners_mm") or ()]
        self.probe_corridor = replace(self.corridor, y_min_mm=min(along, default=0.0), y_max_mm=max(along, default=0.0))
        self.boxes: list[StickerBox] = boxes_from_stickers(self.stickers)
        self.middle_x = _page_centre(self.stickers, (1.0, 0.0))[0]
        lies = layout.get("lies_deg")
        self.lies_deg = None if lies is None else float(lies)
        wrist = {int(m) for m in layout.get("wrist") or ()}
        self.wrist = next((patch for patch in self.patches if wrist & set(patch)), ())

    @classmethod
    def of(cls, layout: Mapping[str, Any] | None) -> Limb | None:
        """None until a sticker patch at each end is known: there is no middle to count from."""
        if not layout or len(layout.get("patches") or ()) != 2:
            return None
        limb = cls(layout)
        return limb if all(limb._way(patch) for patch in limb.patches) and limb._way(limb.patches[0]) != limb._way(
            limb.patches[1]) else None

    def _way(self, toward: Sequence[int]) -> int:
        """+1 or -1: which way along x these stickers lie; 0 when the limb carries none of them."""
        xs = [sum(c[0] for c in s["corners_mm"]) / 4.0 for s in self.stickers
              if s.get("corners_mm") and s.get("id") is not None and int(s["id"]) in toward]
        return 0 if not xs else 1 if sum(xs) > 0.0 else -1

    def point(self, spot: Spot | None) -> Point | None:
        """Where the spot is, or the middle; None when it is another limb's."""
        if spot is None:
            return self.middle_x, 0.0
        way = self._way(spot.toward)
        return (self.middle_x + way * spot.along_mm, way * spot.across_mm) if way else None

    def spot(self, point: Point) -> Spot | None:
        """The spot there, toward the wrist where that end is known; None for the middle itself."""
        along, across = point[0] - self.middle_x, point[1]
        if math.hypot(along, across) < NEAR_MIDDLE_MM:
            return None
        toward = self.wrist or max(self.patches, key=self._way)
        way = self._way(toward)
        return Spot(round(way * along, 1), round(way * across, 1), toward)

    def turns(self) -> Sequence[float]:
        """How a page's design may lie turned on the limb, in degrees."""
        return UNKNOWN_TURNS if self.lies_deg is None else (-self.lies_deg,)

    def outline(self, shape: Shape, turn: float) -> list[Point]:
        strokes = [list(stroke) for stroke in shape.strokes]
        points = [p for s in (strokes if shape.on_limb else _turned(strokes, turn, (0.0, 0.0))) for p in s]
        return _convex_hull(points)

    def fits(self, shape: Shape, at: Point, drawn: Sequence[Sequence[Point]] = ()) -> bool:
        """Whether it lies clear of the stickers, the skin's edge and what is drawn already, centred at `at`."""
        corridor = self._corridor(shape)
        for turn in (0.0,) if shape.on_limb else self.turns():
            strokes = _turned([list(s) for s in shape.strokes], 0.0 if shape.on_limb else turn, at)
            if all(_stroke_in_corridor(s, corridor) for s in strokes) and not any(
                _stroke_hits_box(s, box) for s in strokes for box in self.boxes
            ) and not any(_meet(_convex_hull([p for s in strokes for p in s]), other) for other in drawn):
                return True
        return False

    def nearest(self, shape: Shape, want: Point, drawn: Sequence[Sequence[Point]] = ()) -> Point | None:
        """The spot nearest `want` where it fits; None where it fits nowhere."""
        if self.fits(shape, want, drawn):
            return want
        outlines = [_grown(self.outline(shape, turn), SPARE_MM) for turn in ((0.0,) if shape.on_limb else self.turns())]
        boxes, corridor = [_box_corners(box) for box in self.boxes], self._corridor(shape)
        for at in sorted(self._grid(corridor), key=lambda p: math.dist(p, want)):
            for outline in outlines:
                there = [(x + at[0], y + at[1]) for x, y in outline]
                if _stroke_in_corridor(there, corridor) and not any(_meet(there, o) for o in (*boxes, *drawn)):
                    return at
        return None

    def _corridor(self, shape: Shape) -> SkinCorridor:
        return self.probe_corridor if shape.kind == "scan" else self.corridor

    def _grid(self, corridor: SkinCorridor) -> Iterator[Point]:
        """Spots to try over the clear skin, those on its middle line among them."""
        (ax, ay), (step, step_across) = corridor.along_axis, GRID_MM
        across = int(corridor.half_width_mm // step_across)
        for i in range(math.ceil((corridor.y_min_mm - self.middle_x) / step), math.floor((corridor.y_max_mm - self.middle_x) / step) + 1):
            for j in range(-across, across + 1):
                a, c = i * step, j * step_across
                yield self.middle_x + a * ax - c * ay, a * ay + c * ax

    def asked(self, word: SpotWord, now: Spot | None, last: Point | None) -> tuple[Point | None, str]:
        """Where somebody means, from where the spot is now; or why that cannot be told."""
        here = self.point(now) or (self.middle_x, 0.0)
        if word == "middle":
            return (self.middle_x, 0.0), ""
        if word == "beside last drawing":
            return last, "" if last else "Nothing has been drawn on this arm since the screen was last cleared."
        if not self.wrist:
            return None, "I cannot tell yet which end of the arm is the wrist. Tap the spot on the arm on the screen."
        way = self._way(self.wrist) * (1 if "wrist" in word else -1)
        if word.startswith("closer"):
            return (here[0] + way * CLOSER_MM, here[1]), ""
        return (self.corridor.y_max_mm if way > 0 else self.corridor.y_min_mm, 0.0), ""

    def in_words(self, spot: Spot | None, ends: tuple[str, str] = ("wrist", "elbow")) -> str:
        """Where the spot is, as a person would say it: "in the middle", "35 mm toward the wrist"."""
        if spot is None or self.point(spot) is None:
            return "in the middle"
        along = round(spot.along_mm)
        if abs(along) < NEAR_MIDDLE_MM:
            return f"beside the middle, {round(abs(spot.across_mm))} mm across"
        if not self.wrist:
            return f"{abs(along)} mm from the middle"
        toward_wrist = (along > 0) == (self._way(spot.toward) == self._way(self.wrist))
        return f"{abs(along)} mm toward the {ends[0] if toward_wrist else ends[1]}"


def _box_corners(box: StickerBox) -> list[Point]:
    return [(box.cx + su * box.half_u * box.ux + sv * box.half_v * box.vx,
             box.cy + su * box.half_u * box.uy + sv * box.half_v * box.vy)
            for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _meet(a: Sequence[Point], b: Sequence[Point]) -> bool:
    """Whether two convex outlines overlap: no edge of either has the other wholly on its far side."""
    if not a or not b:
        return False
    for outline in (a, b):
        for (x0, y0), (x1, y1) in zip(outline, (*outline[1:], outline[0]), strict=True):
            nx, ny = y0 - y1, x1 - x0
            if nx == 0.0 and ny == 0.0:
                continue
            of_a, of_b = [x * nx + y * ny for x, y in a], [x * nx + y * ny for x, y in b]
            if max(of_a) <= min(of_b) or max(of_b) <= min(of_a):
                return False
    return True


def _grown(outline: Sequence[Point], by: float) -> list[Point]:
    """An outline with `by` mm of clear skin kept about it."""
    return _convex_hull([(x + dx * by, y + dy * by) for x, y in outline
                         for dx, dy in ((1, 0), (0.7, 0.7), (0, 1), (-0.7, 0.7), (-1, 0), (-0.7, -0.7), (0, -1), (0.7, -0.7))])


def scan_shape(name: str, places_mm: Sequence[float], lens_deg: float, housing_mm: tuple[float, float]) -> Shape:
    """The skin a scan plan's probe covers along the limb: its places, and the housing's outline as the lens is turned.
    Set across the limb the housing hangs over its sides, so across it takes its short side at most."""
    c, s = abs(math.cos(math.radians(lens_deg))), abs(math.sin(math.radians(lens_deg)))
    along = max(abs(p) for p in places_mm) + (housing_mm[0] * c + housing_mm[1] * s) / 2.0
    across = min(housing_mm[0] * s + housing_mm[1] * c, *housing_mm) / 2.0
    return Shape("scan", name, (((-along, -across), (along, -across), (along, across), (-along, across), (-along, -across)),),
                 on_limb=True)


def design_shape(name: str, strokes: Sequence[Stroke]) -> Shape:
    return Shape("drawing", name, tuple(tuple(stroke) for stroke in strokes if stroke))


def _thinned(stroke: Sequence[Point]) -> list[list[float]]:
    step = max(1, math.ceil((len(stroke) - 1) / LINE_POINTS)) if len(stroke) > 1 else 1
    kept = [*stroke[:-1:step], stroke[-1]] if len(stroke) > 1 else list(stroke)
    return [[round(x, 1), round(y, 1)] for x, y in kept]


@dataclass(frozen=True)
class Drawn:
    """A drawing made on this limb since the screen was cleared: its lines in the limb's axes, about its spot."""

    design: str
    spot: Spot
    lines: tuple[tuple[Point, ...], ...]


@dataclass(frozen=True)
class Board:
    """All the kiosk keeps of where the work goes: the spot chosen, and the drawings made on this limb."""

    chosen: Spot | None = None
    drawn: tuple[Drawn, ...] = ()

    def of_limb(self, limb: Limb) -> Board:
        """What of it is on this limb: another person's stickers are other stickers."""
        chosen = self.chosen if self.chosen and limb.point(self.chosen) is not None else None
        return Board(chosen, tuple(d for d in self.drawn if limb.point(d.spot) is not None))

    def outlines(self, limb: Limb) -> list[list[Point]]:
        out = []
        for d in self.drawn:
            if (at := limb.point(d.spot)) is None:
                continue
            way = limb._way(d.spot.toward)
            out.append(_grown(_convex_hull([(at[0] + way * x, at[1] + way * y) for line in d.lines for x, y in line]), GAP_MM))
        return out

    def with_drawn(self, limb: Limb, shape: Shape, spot: Spot | None) -> Board:
        """This drawing among those made. Its lines are kept the way its spot is, from the stickers it is toward."""
        kept = spot or Spot(0.0, 0.0, limb.wrist or max(limb.patches, key=limb._way))
        way = limb._way(kept.toward)
        turned = _turned([list(s) for s in shape.strokes], limb.turns()[0], (0.0, 0.0))
        lines = tuple(tuple((way * x, way * y) for x, y in _thinned(s)) for s in turned)
        return replace(self, drawn=(*self.drawn, Drawn(shape.name, kept, lines))[-KEPT_DRAWINGS:])


def _spot_json(spot: Spot | None) -> dict[str, Any] | None:
    return None if spot is None else {"along_mm": spot.along_mm, "across_mm": spot.across_mm, "toward": list(spot.toward)}


def _spot_of(raw: Any) -> Spot | None:
    try:
        return Spot(float(raw["along_mm"]), float(raw["across_mm"]), tuple(int(m) for m in raw["toward"]))
    except (KeyError, TypeError, ValueError):
        return None


def load_board(path: Path | None) -> Board:
    if path is None:
        return Board()
    data = read_spots(path)
    drawn = tuple(
        Drawn(str(d.get("design") or ""), spot, tuple(tuple((float(x), float(y)) for x, y in line) for line in d.get("lines") or ()))
        for d in data.get("drawn") or () if isinstance(d, dict) and (spot := _spot_of(d.get("spot"))) is not None)
    return Board(_spot_of(data.get("chosen")), drawn)


def save_board(path: Path | None, board: Board, *, limb: Limb | None = None, shape: Shape | None = None,
               at: Spot | None = None, words: str = "") -> None:
    """Keep the board, and what goes at the spot now (`shape`, at `at`, where it fits), for the page to draw it."""
    if path is None:
        return
    now = None
    if limb is not None:
        now = {"kind": shape.kind if shape else None, "design": shape.name if shape else None, "spot": _spot_json(at),
               "on_limb": bool(shape and shape.on_limb), "words": words,
               "lines": [_thinned(s) for s in shape.strokes] if shape else []}
    drawn = [{"design": d.design, "spot": _spot_json(d.spot), "lines": [[list(p) for p in line] for line in d.lines]}
             for d in board.drawn]
    text = {"schema": SPOT_SCHEMA, "chosen": _spot_json(board.chosen), "now": now, "drawn": drawn}
    if {k: v for k, v in read_spots(path).items() if k != "updated_unix_s"} == json.loads(json.dumps(text)):
        return
    tmp = path.with_suffix(".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({**text, "updated_unix_s": round(time.time(), 4)}) + "\n", encoding="utf-8")
        tmp.replace(path)
    except OSError:
        return


def frame_moved(old: Sequence[Sequence[float]], new: Sequence[Sequence[float]]) -> bool:
    """Whether the page has moved on the limb by more than its stickers' own jitter: 1.5 mm, or 2 degrees."""
    return math.hypot(new[0][3] - old[0][3], new[1][3] - old[1][3]) > 0.0015 or abs(
        old[0][0] * new[1][0] - old[1][0] * new[0][0]) > 0.035 or old[0][0] * new[0][0] + old[1][0] * new[1][0] < 0.0


def limb_point_mm(page_from_limb: Sequence[Sequence[float]], x_m: float, y_m: float) -> Point:
    """A point of the page (metres) in the limb's frame: both lie on the skin, so the turn between them is about z."""
    r, dx, dy = page_from_limb, x_m - page_from_limb[0][3], y_m - page_from_limb[1][3]
    return 1000.0 * (r[0][0] * dx + r[1][0] * dy), 1000.0 * (r[0][1] * dx + r[1][1] * dy)


def read_spots(path: Path) -> dict[str, Any]:
    """The kept file as it is; empty where there is none."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) and data.get("schema") == SPOT_SCHEMA else {}


def on_page(kept: Mapping[str, Any], limb: Limb, page_from_limb: Sequence[Sequence[float]]) -> dict[str, Any] | None:
    """The kept board as the page draws it, in the 3D view's page frame (metres): what goes at the spot now, turned as
    the arm would draw it, and what is drawn already."""
    def place(points: Sequence[Sequence[float]], at: Point, turn_deg: float) -> list[list[float]]:
        moved = _turned([[(float(x), float(y)) for x, y in points]], turn_deg, at)[0]
        return [[round(r[0] * x / 1000.0 + r[1] * y / 1000.0 + r[3], 5) for r in page_from_limb[:2]] for x, y in moved]

    now = kept.get("now") or {}
    spot = _spot_of(now.get("spot"))
    at = limb.point(spot)
    if at is None:
        return None
    drawn = []
    for d in kept.get("drawn") or ():
        there = _spot_of(d.get("spot"))
        centre = limb.point(there) if there else None
        if centre is not None and there is not None:
            turn = 0.0 if limb._way(there.toward) > 0 else 180.0
            drawn.append({"design": d.get("design"), "lines": [place(line, centre, turn) for line in d.get("lines") or ()]})
    turn = 0.0 if now.get("on_limb") else limb.turns()[0]
    return {
        "kind": now.get("kind"), "design": now.get("design"), "chosen": spot is not None, "words": now.get("words") or "",
        "center_m": place([(0.0, 0.0)], at, 0.0)[0], "lines": [place(line, at, turn) for line in now.get("lines") or ()],
        "drawn": drawn,
    }

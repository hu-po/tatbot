"""Where on the visitor's arm or leg the next drawing or scan goes (tatbot_mcp.spots), for the real and the mock robot.

The daemon keeps the spot, because it knows the design and the tool: it moves a chosen spot to the nearest one where what
goes there is clear of the stickers, and writes both for the kiosk's page to show on the 3D limb.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tatbot_mcp.models import SpotResult
from tatbot_mcp.spots import (
    MOVED_MM,
    SPOT_FILE,
    Board,
    Limb,
    Point,
    Shape,
    Spot,
    SpotWord,
    load_board,
    save_board,
    scan_shape,
)

if TYPE_CHECKING:
    from tatbot_mcp.backends.real import RealBackend

    _Host = RealBackend
else:
    _Host = object

# It does not offer the middle: told to choose it, the chat did, and tried to draw over another drawing (2026-12-31).
NOT_LEARNED = ("The robot has not learned the shape of this arm yet, so I cannot place a spot on it. Hold it still where "
               "the overhead camera sees both sticker patches, then ask again. The spot chosen is kept.")
SOFTWARE_OFF = ("The robot arm's software is off, and without it the robot cannot learn the shape of this arm or leg, so I "
                "cannot place a spot on it yet. Until then the work goes in the middle of the stickers.")
NO_LIMB = "A spot can be chosen on an arm or a leg only. On a head the work goes on the bare skin nearest the top."
# With no design yet, a spot is tried with a small square: the design made for it moves it as far as it must.
PLAIN = Shape("drawing", "", (((-7.5, -7.5), (7.5, -7.5), (7.5, 7.5), (-7.5, 7.5), (-7.5, -7.5)),))


class SpotKeeper(_Host):
    """The spot on the limb. A backend says where the station's folder is, which site is on the screen, its stickers
    (`_read_forearm_layout`) and what would go at the spot (`_shape`)."""

    def _spot_path(self) -> Path | None:
        return self.station_dir / SPOT_FILE if self.station_dir is not None else None

    def _board(self) -> Board:
        path = self._spot_path()
        return self._spot_board if path is None else load_board(path)

    def _keep_board(self, board: Board, **now: Any) -> None:
        self._spot_board = board
        save_board(self._spot_path(), board, **now)

    def _limb(self) -> Limb | None:
        from tatbot_mcp.scan_sites import is_limb

        site = self._active_site_id()
        return Limb.of(self._read_forearm_layout()) if site and is_limb(site, self.repo_root) else None

    def _chosen_spot(self) -> Spot | None:
        limb = self._limb()
        return None if limb is None else self._board().of_limb(limb).chosen

    def _scan_shape(self, site: str, tool_id: str) -> Shape | None:
        import yaml

        from tatbot_mcp.scan_sites import scan_plans

        try:
            saved = scan_plans(self.repo_root)
            plan = saved.for_site(self.repo_root, site)
            sheet = yaml.safe_load((self.repo_root / "config" / "tools" / f"{tool_id}.yaml").read_text(encoding="utf-8"))
            face = sheet["calibration"]
            housing = [1000.0 * float(face.get(f"housing_width_{axis}_m") or face[key])
                       for axis, key in (("x", "lens_chord_x_m"), ("y", "lens_width_y_m"))]
            return None if plan is None else scan_shape(
                site, saved.instruction(plan)["scan"]["places_mm"],
                saved.lens_deg(plan, self.repo_root, site.partition(":")[2] or "left"), (housing[0], housing[1]))
        except (ImportError, OSError, KeyError, TypeError, ValueError):
            return None

    def _placed(self, limb: Limb, board: Board, shape: Shape | None, want: Spot | None) -> tuple[Spot | None, bool]:
        """The spot nearest `want` where `shape` fits, and whether one was found. The middle is taken as it is: a design
        too big for it is refused in its own words, and a scan is never refused for where it goes."""
        if want is None:
            return None, True
        point = limb.point(want)
        if point is None:
            return None, False
        at = limb.nearest(shape or PLAIN, point)
        return (None, False) if at is None else (limb.spot(at), True)

    def choose_spot(self, word: SpotWord | None = None, *, point_mm: Point | None = None) -> SpotResult:
        """Put the next drawing or scan at the spot said, or tapped (`point_mm`, in the limb's frame). Moves nothing."""
        limb = self._limb()
        if limb is None:
            from tatbot_mcp.scan_sites import is_limb

            if not is_limb(str(self._active_site_id() or ""), self.repo_root):
                return SpotResult(ok=False, message=NO_LIMB, exit_code=3)
            if point_mm is None and (word or "middle") == "middle":   # the middle needs no shape
                self._keep_board(Board(None, self._board().drawn))
                return SpotResult(ok=True, spot="in the middle", message="The work goes in the middle of the stickers.")
            why = NOT_LEARNED if self.live_state().arm.stack_up else SOFTWARE_OFF
            return SpotResult(ok=False, message=why, exit_code=3)
        board = self._board().of_limb(limb)
        now, outlines, avoid = board.chosen, board.outlines(limb), []
        if point_mm is None:
            last = limb.point(board.drawn[-1].spot) if board.drawn else None
            point, why = limb.asked(word or "middle", board.chosen, last)
            if point is None:
                return SpotResult(ok=False, message=why, exit_code=2)
            avoid = outlines if word == "beside last drawing" else []
        else:
            point = point_mm
        shape = self._shape()
        want = limb.spot(point)
        if avoid:
            free = limb.nearest(shape or PLAIN, point, avoid)
            if free is None:
                return SpotResult(ok=False, message="There is no room beside the last drawing for one this size. Make it "
                                                    "smaller, or choose another spot.", exit_code=2)
            spot, fits = limb.spot(free), True
        else:
            spot, fits = self._placed(limb, board, shape, want)
        board = Board(spot if fits else None, board.drawn)
        words = limb.in_words(spot, self._end_words())
        self._keep_board(board, limb=limb, shape=shape, at=spot, words=words)
        what = "scan" if shape is not None and shape.kind == "scan" else "drawing"
        if not fits:
            return SpotResult(ok=False, spot="in the middle", exit_code=2,
                              message=f"The {what} is too big to go anywhere but the middle, so it stays there.")
        said, there = f"The {what} goes {words}.", limb.point(spot)
        if word is not None and word.startswith("closer") and there is not None:
            end = self._end_words()[0 if "wrist" in word else 1]
            if spot == now:
                return SpotResult(ok=True, spot=words, message=f"{said} That is as close to the {end} as it fits.")
            moved = round(_apart(limb.point(now) or limb.asked("middle", None, None)[0] or there, there))
            from_middle = ", counted from the middle" if " toward the " in words else ""
            return SpotResult(ok=True, spot=words, message=f"The {what} moved {moved} mm closer to the {end}. "
                                                           f"It is now {words}{from_middle}.")
        if want is not None and there is not None and _apart(there, limb.point(want)) > MOVED_MM and point_mm is not None:
            said += " That is the nearest place clear of the stickers and the edge of the arm."
        return SpotResult(ok=True, spot=words, message=said)

    def _end_words(self) -> tuple[str, str]:
        site = str(self._active_site_id() or "")
        return ("ankle", "knee") if site.partition(":")[0] in ("calf", "shin") else ("wrist", "elbow")

    def show_spot(self) -> None:
        """Write what goes at the spot now, for the page to draw it, when any of it has changed since."""
        limb = self._limb()
        if limb is None:
            return
        board = self._board().of_limb(limb)
        shape = self._shape()
        key = (board.chosen, shape and (shape.kind, shape.name, len(shape.strokes)), tuple(limb.patches), limb.wrist,
               None if limb.lies_deg is None else round(limb.lies_deg / 3.0))
        if key == self._spot_shown and (path := self._spot_path()) is not None and path.is_file():
            return
        spot, fits = self._placed(limb, board, shape, board.chosen)
        self._keep_board(board, limb=limb, shape=shape, at=spot if fits else None,
                         words=limb.in_words(spot if fits else None, self._end_words()))
        self._spot_shown = key

    def _spot_for(self, shape: Shape) -> tuple[dict[str, Any] | None, str, str]:
        """The program's spot on the limb for this, where it is in words, and a refusal: `(None, "", "")` with none
        chosen, for the middle. The spot moves as far as it must to fit, and stays there."""
        chosen = self._board().chosen
        if chosen is None:
            return None, "", ""
        limb = self._limb()
        if limb is None:
            return None, "", NOT_LEARNED
        board = self._board().of_limb(limb)
        if board.chosen is None:
            return None, "", ""   # another limb's stickers: nobody has chosen a spot on this one
        spot, fits = self._placed(limb, board, shape, board.chosen)
        words = limb.in_words(spot, self._end_words())
        if not fits:
            return None, "", (f"This {shape.kind} does not fit clear of the stickers and the edge of the arm at the spot "
                              "chosen, or anywhere near it: make it smaller, or say where else it should go.")
        if spot != board.chosen:
            words += ", the nearest place it fits"
            self._keep_board(Board(spot, board.drawn), limb=limb, shape=shape, at=spot, words=limb.in_words(spot, self._end_words()))
        return (spot.for_program() if spot is not None else None), words, ""

    def _note_drawn(self, shape: Shape, program: str | None = None) -> None:
        """Keep where a drawing that has just started goes: the page shows it, and "beside the last one" is from it."""
        self._drawn_program = None
        self._shown_design = None
        limb = self._limb()
        if limb is None:
            return
        board = self._board().of_limb(limb)
        made = board.with_drawn(limb, shape, board.chosen)
        self._keep_board(made, limb=limb, at=board.chosen, words=limb.in_words(board.chosen, self._end_words()))
        self._drawn_program = program

    def _forget_undrawn(self, program: str | None) -> None:
        """Drop the drawing just kept, whose run ended before the pen touched: that skin is bare."""
        if program is None or program != self._drawn_program:
            return
        board, self._drawn_program, self._spot_shown = self._board(), None, None   # the next state read writes the page's
        self._keep_board(Board(board.chosen, board.drawn[:-1]))


def _apart(a: Point, b: Point | None) -> float:
    return 0.0 if b is None else ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def write_spot_page(folder: Path, spot: dict[str, Any]) -> Path:
    """The spot as `ros compile --constellation` takes it."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "spot.json"
    path.write_text(json.dumps({"spot": spot}) + "\n", encoding="utf-8")
    return path

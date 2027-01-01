"""The session's jobs that need cameras, whole, through the installed client (jobs 12 and 13): the fake arm of
test_session_fake_e2e.py, and beside it standin_cameras.py, which shows what the wrist cameras and the overhead would see
from where the arm really is and moves the sheet. The stack's own page is a lie, 25 mm aside and 6 mm too high, and nothing
can be touched, so only the cameras can say where the sheet lies. Where a line lies on the skin comes from the driver's
400 Hz record and the stand-in's truth.

TATBOT_JOB_BREAK breaks the world, never the program, and the job must then fail (but for `gaps` and `one_wrist`: see there):

| Job (-k) | TATBOT_JOB_BREAK | What is broken |
|---|---|---|
| 7 on_a_sheet_that_moved | fresh | a second drawing instead of going on with the first |
| 8 over_a_sticker | beside | the second line runs 2 mm outside the edge kept clear |
| 12 set_up_with_no_drawing | sticker_aside | as in the curved limb's |
| 12 curved_limb | depth_lies | the wrist cameras measure everything 3 mm too far |
|    | sticker_aside | one sticker was stuck on 12 mm aside, so the design belongs elsewhere |
|    | unseen | the sheet moves 5 mm while the wrist camera is silent, so the page has to be found again |
| 12 skin_that_rises | no_rise | it lies still |
| 12 while_it_is_set_up | no_slide | as above (`stays` is that) |
| 12 measured_limb | no_record | nobody measured the limb |
| 12 nobody_told_of | beside | the sticker lies next to the line |
| 13 slides_in_a_stroke, comes_up_under_a_hover | no_slide | the sheet stays |
| 13 has_to_stay | no_rise | it does not come up |
| 13 keys_down | loose_bound | motion.yaml allows 5 mm, not 1 |
| 13 keys_up | no_keys | nobody presses a key |
| 13 rises_under_a_needle | no_rise | as in the other rise |
| 13 loose_sticker | stuck_fast | none comes off |
| 13 slow_drift | in_the_dark | every camera goes silent as the sheet starts to drift |
| 13 still_sheet | drifts | it does move, 3 mm |
| 13 nothing_seen, wrist_camera_falls_silent | lit | nobody covers or silences anything |
| 13 without_a_page | lit | as above |
| 13 overhead_camera_that_moved | aligned | the stack's watch says that it stands where it was calibrated |
"""
from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import math
import re
import signal
import threading
import time
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import session_graph as sg
import standin
import standin_cameras
import test_session_fake_e2e as fake

pytestmark, BREAK = [fake.slow, fake.pytestmark], fake.BREAK
SHEET = {"xyz": [0.388, 0.010, standin.PAGE_Z_M + 0.003], "rpy": [-0.036, -0.087, -1.45], "size_m": [0.128, 0.172]}   # where it truly lies: 5 deg off level, as the rig's did
# A forearm, along the sheet's y: about the base's x. It lies on a cushion on the case that the room's list has under the page.
LIMB = {**SHEET, "xyz": [0.388, 0.010, standin.PAGE_Z_M + 0.105], "radius_m": 0.045, "size_m": [0.090, 0.172]}
SPEED_M_S = 0.004


def _stickers(x_m: float, y_m: float) -> list[dict]:
    """Four, one at each corner; their middle is the sheet's."""
    at = [(x_m, y_m), (-x_m, -y_m), (-x_m, y_m), (x_m, -y_m)]
    if BREAK == "sticker_aside":
        at[0] = (x_m, y_m - 0.012)
    return [{"id": 198 + i, "edge_m": 0.015, "at_m": list(p), "turn_deg": 0.0} for i, p in enumerate(at)]


def _seen(tmp: Path, sheet: dict, stickers: list[dict], pen: str | None = None, bound_m: float | None = None, room: bool = True,
          change=lambda stack: None, home: Path | None = None, **more):
    """A world with cameras and no paper. `pen`: the tool the wrist cameras see, when it is not the fitted one. `bound_m`:
    motion.yaml's depth bound, when it is another. `room` false: nothing stands about the arm. `change` and `home` as
    fake._world has them. `more` of its scene, as standin_cameras.SCENE has it."""
    def on_stickers(stack):
        page = stack["page"]
        page["source"], page["locate"]["wrist"] = "constellation", True
        if not room:
            stack.pop("keepouts")
        page["fixed"]["xarm"]["xyz"] = [sheet["xyz"][0] + 0.025, sheet["xyz"][1], sheet["xyz"][2] + 0.006]
        return change(stack)

    motion = fake._fake_motion()
    motion["touch"]["start_above_m"] = 0.010          # as on the rig: nothing here is touched, and the holds go by it
    if bound_m is not None:
        motion["safety"]["max_depth_below_surface_m"] = bound_m
    over = motion["pen"]["ride"]["fraction"] * 0.004 + motion["draw"]["fly"]["band_m"]   # below this the needles may mark
    scene = {"sheet": sheet, "stickers": stickers, "ink_m": over,
             "wrist": {"depth_off_m": 0.003 if BREAK == "depth_lies" else 0.0, "pen": pen}, **more}
    return fake._world(tmp, motion=motion, paper=False, touch=True, change=on_stickers, home=home, scene=scene)   # touch: as on the rig


def _flat(tmp: Path, pen: str | None = None, **more):
    return _seen(tmp, SHEET, _stickers(0.0520, 0.0560), pen, **more)   # none over 160 mm from another: one group, whose middle is the page's


def _beside(tmp: Path):
    """As on the silicone head of 31 December: five stickers of 12 mm in a patch, the drawing beside it. The arm over the drawing
    leaves the overhead camera one or two of them, 30 mm apart, and it then reads the one 1.6 mm nearer than before and the other
    0.4 mm farther: a turn of 3 degrees of a sheet that lies still."""
    at = standin_cameras.placed(np.array([(0, 4), (24, 12), (-24, 14), (30, -14), (-30, -16)]) / 1000,
                                _placing(standin_cameras.pose(SHEET["xyz"], SHEET["rpy"])))
    stickers = [{"id": 198 + i, "edge_m": 0.012, "at_m": p.tolist(), "turn_deg": 0.0} for i, p in enumerate(at)]
    return _seen(tmp, SHEET, stickers, overhead={"off_by_arm": [[200, 0.0016], [202, -0.0004]]})


def _placing(sheet: np.ndarray) -> tuple[float, float, float]:
    """Where a design belongs on the sheet when its stickers alone say (x, y, turn): its middle on theirs, its x along the
    arm base's x laid into the sheet."""
    x = sheet[:3, :3].T @ [1.0, 0.0, 0.0]
    return 0.0, 0.0, math.atan2(x[1], x[0])


class OnSkin(fake.Way):
    """Way over the true sheet as it lay at each moment (`still`: at the start): `xy` in the design's own frame, lengths
    along the skin, and `height` over the skin. The first page that held says where the design lies on the sheet: `placed`,
    any time while the sheet lay as it did then."""

    def __init__(self, graph, since: int = 0, *, still: bool = False, placed: float = 0.0):
        super().__init__(graph, since)
        self.world, _, self.rows = standin_cameras.truth(graph.truth)
        tips = self.tips = standin_cameras.moved(graph.base_from_paper, np.column_stack([self.xy, self.height]))
        sheets = self.world.sheets(np.zeros(len(self.t)) if still else self.t)
        uv, self.height = self.world.surface.foot(np.einsum("nji,nj->ni", sheets[:, :3, :3], tips - sheets[:, :3, 3]))
        self.xy = on_design(uv, _placing(self.world.sheets(placed)[0]))


def on_design(uv: np.ndarray, placing) -> np.ndarray:
    """standin_cameras.placed, back."""
    c, s = math.cos(placing[2]), math.sin(placing[2])
    return (uv - placing[:2]) @ np.array([[c, -s], [s, c]])


def _marked(way, lines: dict, over_m: float, motion: dict, *, since: float = 0.0, until: float = math.inf) -> dict:
    """What each line got: its marks (times, places), how far the design is from the nearest (`missed`), they from the
    design (`strayed`), their height off `over_m` away from where the pen came down or went up, and how long they are.
    A line that rides higher than planned is `missed` by its marks at its own height: how high it rides is judged by itself."""
    from scipy.spatial import cKDTree

    on = np.flatnonzero(fake._marks(way, over_m, motion, since) & (way.t < until))
    assert len(on), f"the pen never came down to {over_m * 1000:.1f} mm over the skin"
    high = np.flatnonzero(fake._marks(way, over_m + HEIGHT_M, motion, since) & (way.t < until))
    off, off_high = (np.stack([cKDTree(line).query(way.xy[at])[0] for line in lines.values()]) for at in (on, high))
    out = {}
    for k, (op, line) in enumerate(lines.items()):
        mine = on[off.argmin(0) == k]
        assert len(mine), f"nothing of {op} was drawn"
        xy, heights = way.xy[mine], way.height[mine] - over_m
        breaks = np.flatnonzero(np.diff(mine) > 1)
        ends = xy[np.concatenate([[0], breaks, breaks + 1, [-1]])]
        inner = np.linalg.norm(xy[:, None] - ends, axis=2).min(axis=1) > 0.004
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)[np.diff(mine) == 1].sum()
        near = high[off_high.argmin(0) == k]
        rides = float(np.clip(np.quantile(way.height[near], 0.25) - over_m, 0.0, HEIGHT_M))
        own = way.xy[near[way.height[near] < over_m + rides + motion["draw"]["fly"]["band_m"]]]
        out[op] = {"t": way.t[mine], "xy": xy, "missed": fake._far(line, own), "strayed": float(off[k, off.argmin(0) == k].max()),
                   "height": float(np.quantile(np.abs(heights[inner]), 0.99)) if inner.any() else rides,
                   "deepest": float(-heights.min()), "travelled": step,
                   "length": float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())}
    return out


# The wrist gauge reads the skin half a millimetre off from one look to the next (2026-12-31). A person keys the pen's height by
# quarters of a millimetre, for all lines alike: what is asked here is that none leaves it by more than they would see.
HEIGHT_M = 0.0010


def _lie(marked: dict, *, missed_m: float = 0.0008, strayed_m: float = 0.0015, height_m: float = HEIGHT_M) -> str:
    """Every line lies whole on its design, once, at its height all along, and nowhere deeper than twice that."""
    for op, m in marked.items():
        said = ", ".join(f"{key} {m[key] * 1000:.2f} mm" for key in ("missed", "strayed", "height", "deepest", "travelled", "length"))
        assert m["missed"] < missed_m and m["strayed"] < strayed_m, f"{op} lies elsewhere: {said}"
        assert m["height"] < height_m and m["deepest"] < 2 * height_m, f"{op} is not at its height: {said}"
        assert m["travelled"] < m["length"] + 0.004, f"{op} was drawn over: {said}"
    worst = {key: max(m[key] for m in marked.values()) * 1000 for key in ("missed", "strayed", "height")}
    return (f"{len(marked)} lines at most {worst['missed']:.2f} mm off the design, {worst['strayed']:.2f} mm aside of it and "
            f"{worst['height']:.2f} mm off their height")


def _shift(marks: np.ndarray, line: np.ndarray) -> np.ndarray:
    """How far aside of its design a line with a corner lies as a whole: the one move that explains its marks."""
    at = np.array([np.linalg.norm(line - p, axis=1).argmin() for p in marks[::10]]).clip(1, len(line) - 2)
    along = line[at + 1] - line[at - 1]
    normal = np.column_stack([-along[:, 1], along[:, 0]]) / np.linalg.norm(along, axis=1)[:, None]
    return np.linalg.lstsq(normal, np.sum(normal * (marks[::10] - line[at]), axis=1), rcond=None)[0]


def _held_still(way, over_m: float, until: float) -> int:
    """At how many places the arm stood close over the skin before `until`, as a look at the skin from there needs."""
    still = np.linalg.norm(np.gradient(way.q, axis=0), axis=1) < 1e-5
    close = still & (way.height > over_m + 0.001) & (way.height < 0.025) & (way.t < until)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], close.astype(int), [0]])))
    return sum(b - a > 40 for a, b in zip(edges[::2], edges[1::2], strict=True))   # 0.4 s


def _looked(way, run: str, least_m: float) -> str:
    """How near the pen came to the skin before the first stroke was sent."""
    sent = next(r["t"] for r in fake._strokes(run) if r["event"] == "sent")
    low = way.height[way.t < sent].min()
    assert low > least_m, f"{low * 1000:.1f} mm over the skin while it was only looked at"
    return f"never nearer than {low * 1000:.1f} mm while it looked"


def _placed(tmp: Path, name: str, centres, path) -> Path:
    """A program with the same path at each of these places."""
    import tatbot_ink

    whole, at = tatbot_ink.compile, iter(centres)
    with mock.patch("tatbot_ink.compile", lambda *a, at_m, **k: whole(*a, at_m=list(next(at)), **k)):
        return sg.path_program(tmp, name=name, paths=[path] * len(centres), speed_m_s=SPEED_M_S)


def _begun(graph, program: Path, log: str, drawn_mm: float = 1.0):
    """A drawing begun, and its first line `drawn_mm` long already by the stand-in's own eyes."""
    before = graph.tell("where")["drawn_mm"]
    proc = graph.client_bg("draw", str(program), log=log)
    assert fake._until(lambda: proc.poll() is not None or graph.tell("where")["drawn_mm"] >= before + drawn_mm, 300)
    assert proc.poll() is None, (graph.tmp / log).read_text()[-4000:]
    return proc


def _ended(graph, proc, log: str, seconds: float) -> tuple[int, dict]:
    try:
        code = proc.wait(timeout=seconds)
    finally:
        graph.end(proc)
    return code, sg.last_json((graph.tmp / log).read_text())


def _in_the_dark(graph) -> None:
    graph.tell("cover", camera="overhead")
    graph.tell("silence", camera="both")


def _keeps_off(graph, since: int, until: int | None = None) -> str:
    """From `since` to `until`, places in the flight log, neither the pen nor any other part of the arm came nearer to the true limb
    than at the start or the end."""
    from tatbot_motion.collision import Scene

    way = OnSkin(graph, since)
    last = None if until is None else (until - since) // 4
    way.q, way.height = way.q[:last], way.height[:last]
    axis, r = way.world.start[:3, 1], way.world.surface.r
    limb = ("limb", "post", (way.world.start[:3, 3] - r * way.world.start[:3, 2] + 0.3 * axis).tolist(), r, 0.6, axis.tolist())
    scene = Scene.from_repo(registrations={"xarm": np.eye(4)})
    parts = [scene.parts_clearance("xarm", q, [limb], None, ("base_link",)) for q in (way.q, way.q[[0]], way.q[[-1]])]
    said = f"pen {way.height.min() * 1000:.1f} mm, arm {parts[0].distance_m * 1000:.1f} mm ({parts[0].body_a})"
    assert way.height.min() > min(way.height[0], way.height[-1]) - 0.002, f"over the true limb: {said}"
    assert parts[0].distance_m > min(p.distance_m for p in parts[1:]) - 0.002, f"over the true limb: {said}"
    return f"at least {said} off the true limb"


# The jobs -----------------------------------------------------------------------------------------------------------
def test_8_a_line_over_a_sticker(tmp_path):
    """Job 8. A line from one sticker to another, and one 3 mm beside a sticker, which runs 1 mm into the edge kept clear round it
    (a quarter more than the sticker, and 2 mm). Both are refused, naming the stroke and the sticker, and the arm does not move."""
    x, y, below = 0.045, 0.030, 0.0134 if BREAK == "beside" else 0.0104   # the edge ends 11.4 mm from the sticker's middle
    lines = {"over": [[-x, -y], [x, y]], "edge": [[x - 0.008, y - below], [x + 0.008, y - below]]}
    with _seen(tmp_path, SHEET, _stickers(x, y)) as graph:
        fake._ready(graph)
        with fake._job(graph, "over_a_sticker") as facts, fake._nothing_moves(graph, facts):
            for name, ends in lines.items():
                line = on_design(np.array(ends), _placing(standin_cameras.pose(SHEET["xyz"], SHEET["rpy"])))
                program = _placed(tmp_path, name, [line.mean(0).tolist()], (line - line.min(0)).tolist())
                fake._refused_draw(graph, program, facts, r"s0001 would run into .* sticker 198\b")


def _drawn(run, strokes: int) -> None:
    """Every stroke at its first go. Only where the cameras' pictures come and go (`gaps`) may one stop, for want of a picture,
    and it is then drawn to its end."""
    rows = fake._strokes(run)
    stops = [r["reason"] for r in rows if r["event"] == "aborted"]
    assert not stops or BREAK == "gaps" and all("no picture" in why for why in stops), rows
    assert [r["op"] for r in rows if r["event"] == "done"] == [f"s{k + 1:04d}" for k in range(strokes)], rows


def test_12_a_curved_limb_held_still(tmp_path):
    """Job 12. A limb of 45 mm radius with stickers at both ends: one line across it, which bends down 1.9 mm, and one along
    its side, 15 mm round it. The page comes from the stickers and the skin from holds over it, for nothing is touched. Both
    lines must lie where the true sheet has them, measured along the skin, at the ride's height over it all along. As the pen
    stands at its first hold the wrist camera sends nothing for 6.2 s, as it once did at night: it waits higher up, reads that hold
    whole, and goes on with the page it has. Then a glare puts one look there 8 mm deeper than the last. The sheet lay still, so
    that look counts for nothing and the pen looks from the side."""
    with _seen(tmp_path, LIMB, _stickers(0.022, 0.0700)) as graph:
        fake._ready(graph)
        program = sg.path_program(tmp_path, name="limb", paths=[[[0, 0], [0.004, 0.026]], [[0, 0], [0.026, 0.006]]], speed_m_s=SPEED_M_S)
        lines, over = fake._lines(program), fake._ride_m(program, graph.motion)
        with fake._job(graph, "curved_limb") as facts:
            began, log = len(fake._flight(graph)), tmp_path / "limb.log"
            proc = graph.client_bg("draw", str(program), log=log.name)
            holds = lambda: "looked at the stickers" in log.read_text() and graph.tell("where")["tip_mm"][2] < 30  # noqa: E731
            assert fake._until(lambda: proc.poll() is not None or holds(), 200)
            silent = time.time()
            graph.tell("silence", camera="wrist_1", for_s=6.2)
            if BREAK == "unseen":
                graph.tell("slide", x_mm=5, over_s=1)
            assert fake._until(lambda: proc.poll() is not None or "touch 0: the wrist gauge puts" in log.read_text(), 60)
            graph.tell("glare", off_mm=12)
            fake._until(lambda: proc.poll() is not None or re.search("Not used|set up again|touch 1", log.read_text()), 60)
            graph.tell("glare", off_mm=0)
            code, result = _ended(graph, proc, log.name, 600)
            facts["run"] = run = result["run_dir"]
            assert code == 0, log.read_text()
            assert "set up again" not in log.read_text().split("op_sent")[0], "a gap or a glare threw the page away"
            facts["glare"] = f'"{re.search("Not used: (.*)", log.read_text())[1]}"'
            _drawn(run, 2)
            way = OnSkin(graph, began)
            waited = way.height[(way.t > silent + 4.5) & (way.t < silent + 6.0)].min()
            facts["blind"] = f"waited {waited * 1000:.0f} mm over the skin for the camera"
            assert waited > 0.035, facts["blind"]
            assert way.latched == [], "it touched something"
            marked = _marked(way, lines, over, graph.motion)
            skin = way.world.surface.point(standin_cameras.placed(np.concatenate(list(lines.values())), _placing(way.world.start)))
            assert np.ptp(skin[:, 2]) > 0.0025, "the lines do not bend"
            facts["held"] = f"stood over the skin at {_held_still(way, over, marked['s0001']['t'][0])} places first"
            facts["lines"] = _lie(marked)


@pytest.mark.parametrize("again", [False, True], ids=["same_session", "another_session"])
def test_12_home_from_the_side_of_a_limb(tmp_path, again):
    """Job 12. A line on the side of the limb, which lies lower than its crest: the holds measure a narrow strip there and nobody
    the crest. Then the arm lands: neither the pen nor anything else of the arm comes nearer to the true limb than it stood when
    the landing began. The pen once went 38 mm deep on that way, and 6 mm through skin that nobody had measured. The same for its way
    to rest in the middle of the run, when the second hold reads no skin: the wrist camera is covered there. It once went 1.5 mm
    through the top of a head. `again`: when the session was killed there and a new one lands the arm. That one does not land while
    nobody can read where the limb lies, and refuses a move down beside the limb's far side, where nobody measured either. Landed,
    it knows of no limb any more, and goes from rest over what carries the stickers to a place beyond, not through it."""
    here = {**LIMB, "xyz": [0.388, -0.030, LIMB["xyz"][2]]}   # nearer to the overhead camera nothing comes straight up: the elbow is under its boom
    with _seen(tmp_path, here, _stickers(0.0350, 0.0600)) as graph:
        fake._ready(graph)
        program = sg.path_program(tmp_path, name="side", paths=[[[0, 0], [0.018, 0]]], speed_m_s=SPEED_M_S)
        asked = json.loads(program.read_text())
        asked["ops"][1]["points_m"] = [[-0.018, 0.035], [0.0, 0.035]]
        program.write_text(json.dumps(asked))
        began, log = len(fake._flight(graph)), tmp_path / "side.log"
        proc = graph.client_bg("draw", str(program), log=log.name)
        said = lambda pattern: proc.poll() is not None or re.search(pattern, log.read_text())  # noqa: E731
        if not again:
            assert fake._until(lambda: said(r"touch 0: .* paper 1?\d\.\d mm"), 200)   # read from as low as a hold goes
            graph.tell("cover", camera="wrist_1")
            assert fake._until(lambda: said("touch 1: .* made out no pen"), 60)
            blind = len(fake._flight(graph))          # it stands at its second hold
            assert fake._until(lambda: said("the page is set up again: no skin was read"), 100)
            rested = len(fake._flight(graph))
            graph.tell("uncover", camera="wrist_1")
        code, drawn = _ended(graph, proc, log.name, 600)
        assert code == 0 and ("set up again" in log.read_text()) is not again, log.read_text()
        leaves = len(fake._flight(graph))
        (known,) = Path(graph.env["TATBOT_LOG_ROOT"]).glob("limb-*.json")
        limb = known.read_text()
        if again:
            known.write_text(limb[:200])
            fake._again(graph)
        with fake._job(graph, "side_of_a_limb") as facts:
            facts["run"] = drawn["run_dir"]
            if not again:
                facts["set_up_again"] = _keeps_off(graph, blind, rested)
            if again:
                told = fake._decide(graph, "land")
                assert told["accepted"] is False and str(known) in told["reason"], told
                known.write_text(limb)
                across = graph.client("touch", "--move", "--start", "0.39", "-0.14", f"{LIMB['xyz'][2] - 0.02:.3f}", timeout=60)
                facts["said"] = f'"{fake._refusal(across, "nobody measured")}"'
            told = fake._decide(graph, "land")
            assert told["accepted"] is True, told["reason"]
            assert fake._until(lambda: fake._status(graph)["landed"], 60), "it did not land"
            facts["home"] = _keeps_off(graph, leaves)
            assert not known.exists(), "it landed, and the next one is still kept off a limb that may be gone"
            if again:
                fake._ready(graph)
                rests = len(fake._flight(graph))
                beyond = graph.client("touch", "--move", "--start", "0.39", "0.035", f"{LIMB['xyz'][2] - 0.03:.3f}", timeout=60)
                assert beyond.returncode == 0, beyond.stdout + beyond.stderr
                facts["beyond"] = _keeps_off(graph, rests)
            assert OnSkin(graph, began).height.min() > fake._ride_m(program, graph.motion) - 0.001, "the pen went into the skin"


def test_12_a_wide_drawing_on_a_forearm(tmp_path):
    """Job 12. Five short lines, the first on the crown of the limb and four round it, 25 mm across: there the skin lies 7 mm
    lower. The crown is read last, coming from the side, and nowhere may the pen come nearer than 6 mm while it only looks
    (it is to look from 10). Then all five are drawn."""
    with _seen(tmp_path, LIMB, _stickers(0.022, 0.0700)) as graph:
        fake._ready(graph)
        at = [(0, 0), (0.008, 0.025), (-0.008, -0.025), (0.008, -0.025), (-0.008, 0.025)]
        program = _placed(tmp_path, "wide", at, [[0, 0], [0.004, 0]])
        lines, over = fake._lines(program), fake._ride_m(program, graph.motion)
        with fake._job(graph, "wide_drawing") as facts:
            began = len(fake._flight(graph))
            drawn = graph.client("draw", str(program), timeout=600)
            facts["run"] = run = sg.last_json(drawn.stdout)["run_dir"]
            assert drawn.returncode == 0, drawn.stdout + drawn.stderr
            way = OnSkin(graph, began)
            marked = _marked(way, lines, over, graph.motion)
            facts["held"] = _looked(way, run, 0.006)
            facts["lines"] = _lie(marked)


@pytest.mark.parametrize("how", ["rises", "leans"])
def test_12_skin_that_rises_while_it_is_read(tmp_path, how):
    """Job 12. Skin that comes up under the pen while its height is read: first nearly to the pen, then along with it as it
    goes up. In the pictures that looks like the pen's own collar, and once the pen went 10 mm into the skin by that mistake.
    It keeps off, sets the page up again, and the line lies on the skin where that is now. `leans`: the limb comes up at one end,
    far from two small stickers, read on their curve only: they cannot say whether it did."""
    small = [{"id": 198 + i, "edge_m": 0.009, "at_m": standin_cameras.placed(np.array([0.007 * x, 0]), _placing(standin_cameras.pose(
        SHEET["xyz"], SHEET["rpy"]))).tolist(), "turn_deg": 0.0} for i, x in enumerate((-1, 1))]
    with _flat(tmp_path) if how == "rises" else _seen(tmp_path, SHEET, small, overhead={"curved": [198, 199]}) as graph:
        fake._ready(graph)
        program = _placed(tmp_path, "rises", [(0, 0) if how == "rises" else (0, 0.066)], [[0, 0], [0.020, 0]])
        with fake._job(graph, f"skin_that_{how}") as facts:
            began = len(fake._flight(graph))
            proc = graph.client_bg("draw", str(program), log="rises.log")
            for said, up_mm, lean_deg in (("looked at the stickers from", 21, 18), ("touch 0: the wrist gauge puts", 6, 5)):
                assert fake._until(lambda now=said: proc.poll() is not None or now in (tmp_path / "rises.log").read_text(), 120)
                if BREAK != "no_rise":
                    time.sleep(0.5)
                    graph.tell("slide", **({"up_mm": up_mm} if how == "rises" else {"lean_deg": lean_deg}), over_s=0.3)
            code, result = _ended(graph, proc, "rises.log", 400)
            facts["run"] = run = result["run_dir"]
            assert code == 0, result
            log = (tmp_path / "rises.log").read_text()
            assert float(re.search("touch 0: the wrist gauge puts the paper (.*?) mm", log)[1]) < 5, "it was not near the pen"
            again = re.findall("the page is set up again: (.*)", log)
            assert again, "the skin rose 6 mm between two looks at one place, and it went on"
            facts["again"] = f'"{again[0]}"'
            way = OnSkin(graph, began)
            facts["held"] = _looked(way, run, 0.001)  # it looks from 4 mm, and the skin comes up faster than the pen
            sent = next(r["t"] for r in fake._strokes(run) if r["event"] == "sent")
            marked = _marked(way, fake._lines(program), fake._ride_m(program, graph.motion), graph.motion, since=sent)
            # 66 mm from two small stickers a degree is 1.2 mm, and two holds of the gauge say how high it is there.
            facts["line"] = _lie(marked) if how == "rises" else _lie(marked, missed_m=0.0015, height_m=0.0015)


@pytest.mark.parametrize("how", ["stays", "slides", "turns", "again_and_again"])
def test_12_a_sheet_half_hidden_while_it_is_set_up(tmp_path, how):
    """Job 12. The arm stands over the drawing to read its skin and hides most of the stickers beside it from the overhead camera.
    On a sheet that lies still that never sets the page up again. One that slides 3 mm or turns 3 degrees meanwhile is found
    before the pen goes down, and the line is drawn in one go where the sheet now has it. One that rises or sinks 7 mm in each of five set-ups
    does not end the run: a person is asked, with the arm clear of it, and after `continue` the sixth draws the line."""
    times = {"stays": 0, "again_and_again": 5}.get(how, 1)
    move = {"slides": {"x_mm": 2, "y_mm": -2.3}, "turns": {"turn_deg": 3}}.get(how)
    with _beside(tmp_path) as graph:
        fake._ready(graph)
        program = _placed(tmp_path, "beside", [(0.030, 0.045)], [[0, 0], [0.020, 0]])
        with fake._job(graph, f"hidden_while_it_is_set_up_{how}") as facts:
            began, log = len(fake._flight(graph)), tmp_path / "beside.log"
            proc = graph.client_bg("draw", str(program), log=log.name)
            for k in range(times):
                reads = lambda k=k: re.search("(stickers in view.*?touch 0: the wrist gauge puts.*?){%d}" % (k + 1), log.read_text(), re.S)  # noqa: E731
                assert fake._until(lambda reads=reads: proc.poll() is not None or reads(), 150)
                assert proc.poll() is None, log.read_text()
                if BREAK != "no_slide":
                    graph.tell("slide", over_s=0.3, **(move or {"up_mm": -7 if k % 2 else 7}))
            if how == "again_and_again":
                asked = lambda: re.search("waiting for a decision: (.*)", log.read_text())  # noqa: E731
                assert fake._until(lambda: proc.poll() is not None or asked(), 90) and asked(), "nobody was asked:\n" + log.read_text()
                facts["asked"] = f'"{asked()[1]}"'
                time.sleep(1.0)
                x, y, high = graph.tell("where")["tip_mm"]
                assert high > 40 and math.hypot(x, y) > 120, f"{high:.0f} mm over the skin at ({x:.0f}, {y:.0f}) mm while a person is asked"
                assert fake._decide(graph, "continue")["accepted"] is True
            code, result = _ended(graph, proc, log.name, 400)
            facts["run"] = run = result["run_dir"]
            assert code == 0, log.read_text()
            again = re.findall("the page is set up again: (.*)", log.read_text().split("op_sent")[0])
            assert len(again) == times, f"the sheet moved {times} times, and it was set up again for {again}"
            facts["again"] = f'"{again[-1]}"' if again else "set up once"
            way = OnSkin(graph, began, placed=time.time())   # no page held before the last move
            low = [len(r["seen"]) for r in way.rows if r["event"] == "overhead" and np.interp(r["middle"], way.t, way.height) < 0.030]
            facts["hidden"] = f"{min(low)} to {max(low)} of 5 stickers in view over the skin"
            assert min(low) < 4, facts["hidden"]
            facts["held"] = _looked(way, run, 0.003)
            _drawn(run, 1)
            facts["line"] = _lie(_marked(way, fake._lines(program), fake._ride_m(program, graph.motion), graph.motion))


def test_12_set_up_with_no_drawing(tmp_path):
    """Job 12. `tatbot ros setup`: no program, so the page is the stickers' own. It is placed to a millimetre and half a degree
    by both cameras' word, nothing is touched, and the arm goes back out of the overhead's sight. At the first look neither wrist
    camera sends anything for over 4 s: no view is missing afterwards. And again with the camera that steers gone for good: refused,
    naming it and what to do. So it is while its pictures are dated wrong, as for a minute after its own clock turned over at
    night, too early or in the future: the set-up once waited over the skin without a word for as long as that lasted."""
    with _flat(tmp_path) as graph:
        fake._ready(graph)
        with fake._job(graph, "set_up_with_no_drawing") as facts:
            began, log = len(fake._flight(graph)), tmp_path / "session.log"
            proc = graph.client_bg("touch", log="setup.log")
            assert fake._until(lambda: "seen from above" in log.read_text(), 60)
            graph.tell("silence", camera="both")
            looks = lambda at: np.hypot(*at[:2]) < 20 and 60 < at[2] < 100   # noqa: E731
            assert fake._until(lambda: looks(graph.tell("where")["tip_mm"]) and fake._stands_still(graph, 4.0), 60)
            graph.tell("speak", camera="both" if BREAK != "one_wrist" else "wrist_1")
            code, result = _ended(graph, proc, "setup.log", 300)
            facts["run"] = run = result["run_dir"]
            assert code == 0 and result["tripped"] is False and result["contacts"] == [], result
            facts["views"], = re.findall("looked at the stickers (from .* pictures)", log.read_text())
            assert facts["views"] == f"from 3 places, {3 if BREAK == 'one_wrist' else 6} wrist pictures", facts["views"]
            used = np.array(json.loads((Path(run) / "page.json").read_text())["used"])
            way = OnSkin(graph, began)
            true = way.world.start
            turn = _placing(true)[2]
            along = true[:3, :3] @ [math.cos(turn), math.sin(turn), 0.0]
            off = np.linalg.norm(used[:3, 3] - true[:3, 3])
            tilt, turned = (math.degrees(math.acos(min(1.0, float(a @ b)))) for a, b in ((used[:3, 2], true[:3, 2]), (used[:3, 0], along)))
            facts["page"] = f"{off * 1000:.2f} mm, {tilt:.2f} deg of tilt and {turned:.2f} of turn off the true sheet"
            assert off < 0.001 and tilt < 0.5 and turned < 0.5, facts["page"]
            low = way.height.min()
            assert low > 0.030, f"{low * 1000:.0f} mm over the skin with nothing to draw"
            time.sleep(2.0)
            looks = [r for r in standin_cameras.truth(graph.truth)[2] if r["event"] == "overhead" and r["middle"] > way.t[-1]]
            assert looks and min(len(r["seen"]) for r in looks) == 4, "the arm stands between the overhead and the stickers"
            facts["way"] = f"never under {low * 1000:.0f} mm, and out of the overhead's sight again"
            for name, age in (("early", 1.2), ("future", -0.18)):
                graph.tell("misdate", camera="wrist_1", age_s=age)
                facts[name] = f'"{fake._refusal(graph.client("touch", timeout=120), "wrist_1", "wrong time", "start again")}"'
            graph.tell("misdate", camera="wrist_1", age_s=0.18, for_s=0)
            graph.tell("silence", camera="wrist_1")
            facts["gone"] = f'"{fake._refusal(graph.client("touch", timeout=300), "wrist_1", "USB cable")}"'


def test_7_resumed_on_a_sheet_that_moved(tmp_path):
    """Job 7 on stickers. A drawing is stopped in its first line and the arm landed; then the sheet moves 12 mm and turns 8
    degrees. With one sticker left in sight it will not go on: a fresh page would lay the second half beside the first. With
    all four, both halves are one line on the sheet, and the second line lies where it belongs beside it."""
    with _flat(tmp_path) as graph:
        fake._ready(graph)
        program = sg.path_program(tmp_path, name="moved", paths=[[[0, 0], [0.040, 0]], [[0, 0], [0.030, 0]]], speed_m_s=SPEED_M_S)
        lines, over = fake._lines(program), fake._ride_m(program, graph.motion)
        with fake._job(graph, "resumed_on_a_sheet_that_moved") as facts:
            began = len(fake._flight(graph))
            proc = _begun(graph, program, "first.log", drawn_mm=12)
            proc.send_signal(signal.SIGTERM)
            code, first = _ended(graph, proc, "first.log", 60)
            facts["run"] = run = first["run_dir"]
            assert code == 1 and fake._decide(graph, "land")["accepted"] is True, first
            assert fake._until(lambda: fake._status(graph)["landed"], 60)
            graph.tell("slide", x_mm=9, y_mm=-8, turn_deg=8, over_s=1)
            graph.tell("cover", ids="198,199,200")
            time.sleep(1.5)
            fake._ready(graph)
            again = ["draw", str(program), *([] if BREAK == "fresh" else ["--run-id", first["run_id"]])]
            alone = len(fake._flight(graph))
            asked = graph.client(*again, timeout=400)
            facts["said"] = f'"{fake._refusal(asked, r"(?i)sticker")}"'
            assert OnSkin(graph, alone).height.min() > 0.008, "it went to a page nobody could place"
            graph.tell("uncover", ids="198,199,200")
            fake._ready(graph)
            drawn = graph.client(*again, timeout=600)
            assert drawn.returncode == 0, drawn.stdout + drawn.stderr
            rows = fake._strokes(run)
            assert [r["event"] for r in rows] == ["sent", "aborted", "sent", "done", "sent", "done"], rows
            assert rows[2]["arc_m"] == rows[1]["arc_m"], rows
            facts["again"] = f"resumed at {rows[2]['arc_m'] * 1000:.1f} mm"
            facts["lines"] = _lie(_marked(OnSkin(graph, began), lines, over, graph.motion))


WRIST_SILENT = {"silence": {"camera": "both"}}
HALF_HIDDEN = {"cover": {"camera": "overhead", "ids": "198,200"}}   # two of the four stickers, and the overhead sees nothing
LONG_UNSEEN = {"cover": {"camera": "overhead"}}       # for 11 s before it slides: from 10 s on the wrist cameras count alone


@pytest.mark.parametrize(("move", "dark", "pace"), [
    ({"y_mm": 10, "up_mm": 4}, {}, "strict"), ({"up_mm": 4}, {}, "strict"), ({"y_mm": 10}, HALF_HIDDEN, "balanced"),
    ({"up_mm": 3.2}, WRIST_SILENT, "strict"), ({"up_mm": 12}, WRIST_SILENT, "balanced"), ({"up_mm": 20}, WRIST_SILENT, "balanced"),
    ({"y_mm": 10, "over_s": 2.5}, LONG_UNSEEN, "strict"),
], ids=["aside_and_up", "up", "aside_half_hidden", "up_seen_from_above", "pushed_up_seen_from_above", "far_up_seen_from_above",
        "slowly_long_unseen"])
def test_13_the_sheet_slides_in_a_stroke(tmp_path, move, dark, pace):
    """Job 13. Half way along a stroke the sheet slides 10 mm aside, the skin comes up into the needles, or both. The pen is up within
    3.5 s, and out of skin that rose, without being drawn on through it, 1.0 s after the picture that shows it had come
    (`risen`); it stays up until the sheet has lain still for a while, and where it waits the overhead sees the stickers; the
    rest of the line then lies on the sheet where it belongs, and what was drawn before is not drawn again. `dark`: what the
    cameras lose just before, until the pen is up. The wrist cameras silent, skin that the overhead alone sees come up once took
    the pen 10 mm deep to the end of the drawing, or left it 2 mm over skin that had come up by as much as the pen was lifted; a slide in what was left of the wrist's picture was not believed; and one too
    slow for a jump, long after the overhead had seen anything, was drawn on for 9 s. The 12 mm in 0.6 s are the case that the
    owner asked for."""
    slowly = dark is LONG_UNSEEN
    with _flat(tmp_path) as graph:
        fake._ready(graph)
        program = sg.path_program(tmp_path, name="slides", paths=[[[0, 0], [0.056, 0]]], speed_m_s=0.003 if slowly else SPEED_M_S)
        program.write_text(json.dumps({**json.loads(program.read_text()), "draw_pace": pace}))
        line, over = fake._lines(program)["s0001"], fake._ride_m(program, graph.motion)
        with fake._job(graph, f"{'slides' if 'y_mm' in move else 'rises'}_in_a_stroke") as facts:
            began = len(fake._flight(graph))
            proc = _begun(graph, program, "slides.log", drawn_mm=4 if slowly else 15)
            for what, whom in dark.items():
                for key, value in whom.items():
                    graph.tell(what, **{key: value})
            time.sleep(11 if slowly else 0)
            if BREAK != "no_slide":
                graph.tell("slide", **{"over_s": 0.6, **move})
            fake._until(lambda: proc.poll() is not None or "the page is set up again" in (tmp_path / "slides.log").read_text(), 60)
            for what, whom in dark.items():
                for key, value in whom.items():
                    graph.tell({"silence": "speak", "cover": "uncover"}[what], **{key: value})
            code, result = _ended(graph, proc, "slides.log", 400)
            facts["run"] = run = result["run_dir"]
            assert code == 0, result
            facts["why"] = f'"{re.search("the page is set up again: (.*)", (tmp_path / "slides.log").read_text())[1]}"'
            facts["ledger"] = f"{sum(r['event'] == 'page' for r in fake._rows(run))} pages"
            # A slow slide takes its time to the 5 mm that stop it, and the first 3 mm up off a sheet that only slid are slow.
            way = OnSkin(graph, began)
            if "up_mm" in move:
                facts["risen"] = risen(way, over, graph.motion, past_m=0.0025)
            facts.update(slid(way, line, over, graph.motion, up_in_s=5.0 if slowly else 3.5))


OUT_S, SIDEWAYS_S = 1.0, 0.6   # after the picture that shows it had come: the tip is out of the skin; it stands
ALONE_S = 0.5                  # so old the wrist camera's last picture is when one from above counts by itself (`kAlone` in follow.cpp)
REACH_M = 0.004                # so far under the tip the needles come: that far off the skin it is half a second later, and stays


def risen(way, over_m: float, motion: dict, *, past_m: float, speed_m_s: float = SPEED_M_S, which: int = 0, twice: bool = False) -> str:
    """How deep the pen truly was in skin that came up, how far it went sideways in it, and for how long past the depth bound.
    Nobody does better than the cameras: `shown` is when the picture had arrived in which the skin stood `past_m` over the plan
    under the pen, by the stand-in's own times. One picture may read a millimetre low, so it is the second such, or the first with
    a millimetre more; `twice`: the second in any case, because a pen that only waits believes two from above. In a stroke one from
    above counts once the wrist camera has been silent for ALONE_S. What comes after that is the session's, and has its limits
    here. It goes no deeper than the skin would come up over a pen that stands still, and a millimetre."""
    moves, bound = way.world.moves, motion["safety"]["max_depth_below_surface_m"]
    began, end = moves[which]["t0"], moves[which + 1]["t0"] if which + 1 < len(moves) else math.inf
    during = (way.t > began) & (way.t < min(end, began + 15.0))
    t, height, xy = way.t[during], way.height[during], way.xy[during]
    lies = way.world.sheets(np.array([began + moves[which]["over_s"]]))[0]
    foot, high = way.world.surface.foot((lies[:3, :3].T @ (way.tips[during][0] - lies[:3, 3]))[None])
    still = -float(high[0])
    assert still > 0.0, "the skin did not come up to where the pen stood: this shows nothing"
    pictures, spoke = [], -math.inf
    for r in way.rows:
        if r["event"] in ("frame", "overhead") and r.get("camera") != "wrist_2" and len(r.get("seen", r.get("tags"))) >= 2:
            if r["event"] == "frame":
                spoke = r["middle"]
            pictures.append((r["t"] if r["event"] == "frame" or twice else max(r["t"], spoke + ALONE_S), r["middle"]))
    showing = [(came, over_m - np.interp(middle, t, height)) for came, middle in sorted(pictures) if began < middle < t[-1]]
    showing = [(came, much) for came, much in showing if much >= past_m]
    if not showing:                                   # up before a picture truly showed it: how soon, `slid` judges
        assert height.min() > -bound, f"{-height.min() * 1000:.1f} mm deep, and no picture showed the skin over the plan"
        return f"up before a picture showed it, {max(0.0, -height.min()) * 1000:.1f} mm deep at most"
    shown = min(came for k, (came, much) in enumerate(showing) if k or len(showing) == 1 or (much >= past_m + 0.001 and not twice))
    inside, lasts = height < 0.0, np.diff(t, append=t[-1])
    said = f"shown after {shown - began:.2f} s"
    if not inside.any():
        return f"{said}, never under the skin, which came {still * 1000:.1f} mm past where the pen stood"
    out = t[inside][-1]
    step, over_s, by = np.r_[np.linalg.norm(np.diff(xy, axis=0), axis=1), 0.0], moves[which]["over_s"], moves[which]["by"]
    rise, normal = lies[2, :3] * by[2], way.world.surface.normal(foot[0])        # skin that leans slides along itself as it rises
    leans_m_s, still_rises_s = np.linalg.norm(rise - normal * (normal @ rise)) / over_s, max(0.0, began + over_s - shown)
    skin_m = math.hypot(*by[:2]) / over_s * OUT_S + leans_m_s * min(OUT_S, still_rises_s)
    sideways, before = step[inside].sum(), step[inside & (t < shown)].sum()
    past, least = lasts[height < -bound].sum(), lasts[(height < -bound) & (t < shown)].sum()
    said += (f", out of the skin {out - shown:.2f} s later; {-height.min() * 1000:.1f} mm deep at most, {still * 1000:.1f} had it stood, {sideways * 1000:.1f} mm sideways "
             f"in it ({before * 1000:.1f} before it was shown), past {bound * 1000:.0f} mm for {past:.2f} s ({least:.2f} before)")
    near = t[height < REACH_M][-1] - shown
    way_out_s = max(0.0, -height.min() - 0.010) / motion["approach"]["lift_m_s"]   # from deeper than 10 mm the lift itself takes longer
    assert -height.min() < still + 0.001, f"it went down into the skin, {still * 1000:.1f} mm would have been the skin's own: {said}"
    assert out < shown + OUT_S + way_out_s, f"the pen stayed in the skin: {said}"
    assert near < OUT_S + way_out_s + 0.5, f"the needles still reached the skin {near:.2f} s later: {said}"
    # What the session has in hand is its own drawing: skin that slides goes on sliding until the tip is out of it.
    assert sideways < before + speed_m_s * SIDEWAYS_S + skin_m, f"it was drawn through the skin: {said}, {skin_m * 1000:.1f} of it the skin's"
    assert past < least + OUT_S - 0.2 + way_out_s, f"too long past the depth bound: {said}"
    return said


def slid(way, line: np.ndarray, over_m: float, motion: dict, *, up_in_s: float = 3.5) -> dict[str, str]:
    """The judgement of a slide in a stroke, on `way`: an OnSkin with the world's one move in it."""
    assert way.world.moves, "the sheet never moved"
    move, facts = way.world.moves[0], {}
    began, ended = move["t0"], move["t0"] + move["over_s"]
    up = np.flatnonzero((way.t > began) & (way.height > over_m + 0.005))
    assert len(up) and way.t[up[0]] < began + up_in_s, f"the pen stayed on a sheet that slid: {[round(way.t[k] - began, 1) for k in up[:1]]} s"
    up = up[0]
    back = up + np.flatnonzero(way.height[up:] < over_m + motion["draw"]["fly"]["band_m"])
    assert len(back), "it never came down again"
    back = back[0]
    facts["up"] = f"up {way.t[up] - began:.1f} s after it began to slide"
    # The last time the pen stood clear of the skin before it came down: the wait was there.
    low = up + np.flatnonzero(way.height[up:back] < 0.008)
    assert not len(low[(way.t[low] > began + 6.0) & (way.t[low] < ended + 1.0)]), "it went near a sheet that was not still"
    looks = [r for r in way.rows if r["event"] == "overhead" and max(way.t[up], ended) < r["middle"] < way.t[back]]
    clear = [len(r["seen"]) >= 3 for r in looks]
    longest = max((len(list(run)) for seen, run in itertools.groupby(clear) if seen), default=0)
    assert longest >= 5, f"where it waited it hid the stickers from the overhead camera: {[r['seen'] for r in looks]}"
    facts["wait"] = f"waited {way.t[back] - ended:.0f} s with the stickers in the overhead's sight"

    design = {"the line": line}
    first = _marked(way, design, over_m, motion, until=began)["the line"]
    rest = _marked(way, design, over_m, motion, since=way.t[up])["the line"]
    assert first["strayed"] < 0.0015 and rest["strayed"] < 0.0015, f"off by {first['strayed'] * 1000:.2f}, then {rest['strayed'] * 1000:.2f} mm"
    assert rest["height"] < HEIGHT_M and rest["deepest"] < 2 * HEIGHT_M, f"the rest is {rest['height'] * 1000:.2f} mm off its height"
    # What the pen drew between the slide and its stop is on the skin beside the line: that much may be missing on it.
    lost = fake._arc(line, first["xy"][-1]), fake._arc(line, rest["xy"][0])
    ink = np.concatenate([first["xy"], rest["xy"]])
    bare = [arc for arc, p in zip(np.linspace(0, first["length"], len(line)), line, strict=True)
            if np.linalg.norm(ink - p, axis=1).min() > 0.0008]
    assert not [arc for arc in bare if not lost[0] - 0.001 < arc < lost[1] + 0.001], f"bare at {np.round(np.array(bare) * 1000, 1)} mm"
    assert lost[1] - lost[0] < up_in_s * SPEED_M_S + 0.001, f"{(lost[1] - lost[0]) * 1000:.0f} mm of the line are missing"
    assert first["travelled"] + rest["travelled"] < first["length"] + 0.006, "drawn twice"
    facts["rest"] = (f"{first['travelled'] * 1000:.0f} mm before, {rest['travelled'] * 1000:.0f} mm after on the moved sheet at most "
                     f"{rest['strayed'] * 1000:.2f} mm off, {max(0.0, lost[1] - lost[0]) * 1000:.0f} mm lost beside it")
    return facts


def test_13_keys_down_and_the_skin_comes_up(tmp_path):
    """Interlock. motion.yaml bounds the depth, here to 1 mm, and that counts from the skin as it stands now. It comes up 0.6 mm
    in a stroke, as a breath may take it, which stops nothing. A person takes the needles down with the keys, 0.8 mm into the
    skin as it was fitted: they stay at the bound under where it is, and the line goes on. Then it comes up 1.5 mm more. The
    stroke stops and the page is set up again. Once the line was drawn to its end 6 mm deep so."""
    bound = 0.001
    steady = {"depth_picture_m": 0.0, "depth_place_m": 0.0}   # a single picture 1 mm over the fit stops needles keyed so deep
    with _flat(tmp_path, bound_m=0.005 if BREAK == "loose_bound" else bound, wrist=steady) as graph:
        fake._ready(graph)
        program = sg.path_program(tmp_path, name="both", paths=[[[0, 0], [0.056, 0]]], speed_m_s=0.003)
        with fake._job(graph, "keys_down_and_the_skin_comes_up") as facts:
            began = len(fake._flight(graph))
            proc = _begun(graph, program, "both.log", drawn_mm=3)
            graph.tell("slide", up_mm=0.6, over_s=1)
            time.sleep(2.5)                           # up, and seen
            fake._keys(graph, "down", 16)
            time.sleep(4)                             # down as far as they may, and a while on
            graph.tell("slide", up_mm=1.5, over_s=1.5)
            code, result = _ended(graph, proc, "both.log", 400)
            facts["run"] = run = result["run_dir"]
            assert code == 0, result
            way = OnSkin(graph, began)
            again = way.world.moves[1]["t0"]
            keyed, deepest = -way.height[way.t < again].min(), -way.height.min()
            past = way.t[(way.t > again) & (way.height < -bound - 0.0001)]
            facts["deep"] = (f"keyed {keyed * 1000:.2f} mm deep, then {deepest * 1000:.2f} mm at most, "
                             f"past {bound * 1000:.1f} mm for {len(past) / 100:.1f} s")
            assert bound - 0.0006 < keyed < bound + 0.0002, facts["deep"]
            # A picture, the second that follow.cpp kDeep leaves skin that breathes, a stop of half a second, and the lift.
            assert len(past) < 180 and deepest < bound + 0.0015, facts["deep"]
            assert [r["event"] for r in fake._strokes(run)] == ["sent", "aborted", "sent", "done"]
            facts["why"] = f'"{next(r["reason"] for r in fake._strokes(run) if r["event"] == "aborted")}"'


def test_13_keys_up_and_the_skin_comes_up(tmp_path):
    """Job 13. A person keys the needles 1 mm up in the first line, and the skin comes 3 mm up. Net of the keys that is under the
    2.5 mm of stack.yaml `skin_stop_m`, at the hover over the second line as in a line: the page is not set up again, which stopped
    a tattoo twice, and the second line lies 1 mm over its height on the skin where that is now."""
    steady = {"depth_picture_m": 0.0, "depth_place_m": 0.0}   # 3 mm of skin less 1 mm of keys is half a millimetre from a stop
    with _flat(tmp_path, wrist=steady) as graph:
        fake._ready(graph)
        program = sg.path_program(tmp_path, name="keyed", paths=[[[0, 0], [0.030, 0]], [[0, 0.010], [0.030, 0.010]]], speed_m_s=0.003)
        lines, over = fake._lines(program), fake._ride_m(program, graph.motion)
        with fake._job(graph, "keys_up_and_the_skin_comes_up") as facts:
            began = len(fake._flight(graph))
            proc = _begun(graph, program, "keyed.log", drawn_mm=3)
            fake._keys(graph, "up", round(0.001 / graph.motion["pen"]["trim"]["step_m"]))
            time.sleep(1.5)                           # up, before the skin is
            graph.tell("slide", up_mm=3, over_s=1)
            code, result = _ended(graph, proc, "keyed.log", 400)
            facts["run"] = run = result["run_dir"]
            assert code == 0, result
            assert [r["event"] for r in fake._strokes(run)] == ["sent", "done"] * 2, fake._strokes(run)
            assert sum(r["event"] == "page" for r in fake._rows(run)) == 1, "the page was set up again"
            way = OnSkin(graph, began)
            sent = next(r["t"] for r in fake._strokes(run) if r["op"] == "s0002")
            facts["line"] = _lie(_marked(way, {"s0002": lines["s0002"]}, over + 0.001, graph.motion, since=sent))


@pytest.mark.parametrize("how", ["up", "limb_pushed_aside"])
def test_13_the_skin_rises_under_a_needle(tmp_path, how):
    """Job 13, the interlock on a needle's depth. The skin comes up 4 mm under a needle in a stroke. No pace gives a needle more
    than the 2.5 mm of stack.yaml `skin_stop_m`: it is out again within 1.0 s of the picture that shows it, the page is set
    up again, and the rest of the line lies at its height on the skin where that is now. A limb pushed 24 mm sideways brings its
    crown under a needle that stood at its side, 8 mm higher, and no sticker on it rises. There the wrist cameras are silent, and
    one picture from above has to do."""
    aside = how == "limb_pushed_aside"
    move = {"y_mm": 24, "over_s": 2.0} if aside else {"up_mm": 4, "over_s": 1.0}
    with _seen(tmp_path, LIMB, _stickers(0.022, 0.0700)) if aside else _flat(tmp_path) as graph:
        fake._ready(graph)
        program = _placed(tmp_path, "under", [(0, 0.026 if aside else 0)], [[0, 0], [0.050, 0]])
        asked = json.loads(program.read_text())
        assert [pen["pen_mode"] for pen in asked["resources"]] == ["ride"], "this is no needle"
        program.write_text(json.dumps(asked | {"draw_pace": "balanced" if aside else "fast"}))
        line, over = fake._lines(program), fake._ride_m(program, graph.motion)
        with fake._job(graph, "rises_under_a_needle") as facts:
            began = len(fake._flight(graph))
            proc = _begun(graph, program, "under.log", drawn_mm=15)
            if aside:
                graph.tell("silence", camera="both")
            if BREAK != "no_rise":
                graph.tell("slide", **move)
            fake._until(lambda: proc.poll() is not None or "the page is set up again" in (tmp_path / "under.log").read_text(), 60)
            if aside:
                graph.tell("speak", camera="both")
            code, result = _ended(graph, proc, "under.log", 600)
            facts["run"] = run = result["run_dir"]
            assert code == 0, result
            way = OnSkin(graph, began)
            assert way.world.moves, "the skin never rose"
            assert way.height.min() < over - 0.0025, "the skin never stood 2.5 mm over the plan"
            facts["deep"] = risen(way, over, graph.motion, past_m=0.0025)
            rows = fake._strokes(run)
            facts["again"] = f'"{next((r["reason"] for r in rows if r["event"] == "aborted"), "never stopped")}"'
            again = [r["t"] for r in rows if r["event"] == "sent"][-1]
            rest = _marked(way, line, over, graph.motion, since=again)
            facts["line"] = _lie(rest, missed_m=math.inf)
            first = _marked(way, line, over, graph.motion, until=way.world.moves[0]["t0"])
            ink = np.concatenate([first["s0001"]["xy"], rest["s0001"]["xy"]])
            bare = np.mean([np.linalg.norm(ink - p, axis=1).min() > 0.0015 for p in line["s0001"]]) * rest["s0001"]["length"]
            facts["bare"] = f"{bare * 1000:.1f} mm of it bare"
            assert bare < 0.010, facts["bare"]


@pytest.mark.parametrize("where", ["over_the_start", "on_the_way"])
def test_13_the_skin_comes_up_under_a_hover(tmp_path, where):
    """Job 13. The arm stands 10 mm over the start of the second line, or is on its way there, as the skin comes 13 mm up, past the
    needles. They are out of it 1.0 s after the picture that shows it had come (`risen`), and not dragged through it on the way to
    where the arm waits. Then the line is drawn. Over the start the wrist cameras are silent: the arm waited 2 s for them there with
    the needles in the skin. On the way nobody looked, and they were dragged to its end."""
    waits = where == "over_the_start"
    with _flat(tmp_path) as graph:
        fake._ready(graph)
        program = sg.path_program(tmp_path, name="hover", paths=[[[0, 0], [0.012, 0]]] * 2, speed_m_s=SPEED_M_S) if waits else \
            _placed(tmp_path, "hover", [(-0.034, 0), (0.034, 0)], [[0, 0], [0.008, 0]])
        lines, over = fake._lines(program), fake._ride_m(program, graph.motion)
        with fake._job(graph, "comes_up_under_a_hover") as facts:
            began = len(fake._flight(graph))
            proc = _begun(graph, program, "hover.log")
            _over_the_second(graph, proc, began, stands=waits)
            if waits:
                graph.tell("silence", camera="both")
            if BREAK != "no_slide":
                graph.tell("slide", up_mm=13, over_s=0.15)
            fake._until(lambda: proc.poll() is not None or "the page is set up again" in (tmp_path / "hover.log").read_text(), 60)
            graph.tell("speak", camera="both")
            code, result = _ended(graph, proc, "hover.log", 400)
            facts["run"] = result["run_dir"]
            assert code == 0, result
            way = OnSkin(graph, began)
            inside = np.flatnonzero(way.height < 0.0)
            assert len(inside), "the skin never came up to the needles"
            assert inside[0] + len(inside) == inside[-1] + 1, "the needles went into the skin again"
            facts["out"] = risen(way, 0.005, graph.motion, past_m=0.0025, speed_m_s=0.002 if waits else 0.05, twice=waits)
            first = _marked(way, {"s0001": lines["s0001"]}, over, graph.motion, until=way.world.moves[0]["t0"])
            facts["lines"] = _lie(first | _marked(way, {"s0002": lines["s0002"]}, over, graph.motion, since=way.t[inside[-1]] + 1.0))


def _over_the_second(graph, proc, began: int, *, stands: bool = True) -> None:
    """Until the arm has come to rest over the start of the second line: the first place where it stands after its lift there.
    `stands` false: until it is 8 mm on its way."""
    ended = lambda: any(r["event"] == "done" and r["op"] == "s0001" for path in (graph.tmp / "logs/ros-draw").glob("*/ledger.jsonl")  # noqa: E731
                        for r in map(json.loads, path.read_text().splitlines()) if "op" in r)
    assert fake._until(lambda: proc.poll() is not None or ended(), 120) and proc.poll() is None
    from_, was, end = graph.tell("where")["tip_mm"], None, time.time() + 30
    while time.time() < end:
        at = graph.tell("where")["tip_mm"]
        if was and math.dist(at[:2], from_[:2]) > 8 and (math.dist(at, was) < 0.05 or not stands):
            return
        was = at
        time.sleep(0.015)
    raise AssertionError("it never stood over the second line")


def test_13_the_skin_comes_up_while_the_arm_has_to_stay(tmp_path):
    """Job 13. The sheet slides in a line, and something stands where the arm rests: no way leads out of the overhead camera's
    sight. So the pen stays 20 mm over the skin until the sheet has lain still, and the run says why. Then the skin comes up 30 mm:
    the pen goes up before it, never touches it, and the line is drawn to its end. Nobody compared the two there once."""
    import tatbot_motion

    away = {"id": "judge_box", "kind": "box", "size_m": [0.05, 0.05, 0.05]}
    with _flat(tmp_path, overhead={"arm_radius_m": 0.0},   # it sees the sheet past the arm that stays over it
               change=lambda stack: stack.update(keepouts=fake._keepout(tmp_path, **away, center_m=[-0.6, 0.0, 0.5]))) as graph:
        rest = tatbot_motion.Kinematics.from_repo(arm="xarm").fk(fake._flight(graph)["q"][-1].astype(float))[:3, 3]
        fake._ready(graph)
        before = graph.client("draw", str(_placed(tmp_path, "before", [(0, -0.015)], [[0, 0], [0.006, 0]])), timeout=300)
        assert before.returncode == 0, before.stdout + before.stderr   # it ends over the sheet, not at rest
        fake._keepout(tmp_path, **away, center_m=rest.tolist())
        program = _placed(tmp_path, "stays", [(0, 0)], [[0, 0], [0.040, 0]])
        line, over = fake._lines(program)["s0001"], fake._ride_m(program, graph.motion)
        with fake._job(graph, "has_to_stay") as facts:
            began, log = len(fake._flight(graph)), tmp_path / "stays.log"
            proc = _begun(graph, program, log.name, drawn_mm=10)
            graph.tell("slide", y_mm=10, over_s=0.3)
            assert graph.wait_for(log.name, "the page is set up again", 120) and proc.poll() is None, log.read_text()[-4000:]
            graph.tell("slide", up_mm=0 if BREAK == "no_rise" else 30, over_s=7)
            code, result = _ended(graph, proc, log.name, 500)
            facts["run"] = result["run_dir"]
            assert code == 0, log.read_text()[-4000:]
            way = OnSkin(graph, began)
            comes = way.world.moves[1]
            during = (way.t > comes["t0"]) & (way.t < comes["t0"] + comes["over_s"] + 2.0)
            stood, least = way.height[during][0], way.height[during].min()
            facts["least"] = f"{stood * 1000:.0f} mm over the skin as it began to rise, {least * 1000:.1f} mm at least"
            assert 0.015 < stood < min(0.025, comes["by"][2]), facts["least"]   # else the skin would not have reached it
            assert least > 0.0, f"the skin came up into the pen: {facts['least']}"
            stays = re.search("the arm stays in the overhead camera's sight: .*judge_box.*", log.read_text())
            assert stays, "nobody said why it stayed"
            facts["said"] = f'"{stays[0]}"'
            ahead = _marked(way, {"line": line}, over, graph.motion, since=comes["t0"] + comes["over_s"])["line"]   # it never was in
            assert ahead["strayed"] < 0.0015 and ahead["height"] < HEIGHT_M, f"the rest: {ahead['strayed'] * 1000:.2f} mm off"


def test_13_a_loose_sticker_says_nothing_any_more(tmp_path):
    """Job 13. One of the four stickers comes off in the first line and is stuck on again 14 mm aside: it is left out, and the
    drawing goes on. Then the sheet slides and the page is set up again. That sticker says nothing there either: it would lay
    the rest 3.5 mm off. A sticker of another sheet lies 23 cm away all the time, and would lay the page 45 mm off."""
    stray = {"id": 300, "edge_m": 0.030, "xyz": [0.400, 0.236, standin.PAGE_Z_M + 0.016], "rpy": [0.0, 0.0, 0.3], "board_m": [0.05, 0.05]}
    with _flat(tmp_path, tags=[stray]) as graph:
        fake._ready(graph)
        program = sg.path_program(tmp_path, name="loose", paths=[[[0, 0], [0.016, 0], [0.016, 0.012]]] * 3, speed_m_s=SPEED_M_S)
        lines, over = fake._lines(program), fake._ride_m(program, graph.motion)
        with fake._job(graph, "loose_sticker") as facts:
            began = len(fake._flight(graph))
            proc = _begun(graph, program, "loose.log", drawn_mm=3)
            if BREAK != "stuck_fast":
                graph.tell("aside", id=199, y_mm=-14)
            assert fake._until(lambda: proc.poll() is not None or graph.tell("where")["drawn_mm"] > 38, 120)
            graph.tell("slide", y_mm=10, over_s=0.6)
            code, result = _ended(graph, proc, "loose.log", 500)
            facts["run"] = run = result["run_dir"]
            assert code == 0, result
            pages = [r for r in fake._rows(run) if r["event"] == "page"]
            on = [r["page"]["markers"] for r in pages]
            facts["pages"] = f"{len(on)} pages, on {on[0]} and then on {on[-1]}"
            assert on[0] == [198, 199, 200, 201] and on[1:] and on[-1] == [198, 200, 201], facts["pages"]
            way = OnSkin(graph, began)
            slid_at = way.world.moves[0]["t0"]
            up = way.t[np.flatnonzero((way.t > slid_at) & (way.height > over + 0.005))[0]]
            before = _marked(way, {op: lines[op] for op in ("s0001", "s0002")}, over, graph.motion, until=slid_at)
            after = _marked(way, {op: lines[op] for op in ("s0002", "s0003")}, over, graph.motion, since=up)
            facts["lines"] = _lie({"s0001": before["s0001"], "s0003": after["s0003"]})
            assert after["s0002"]["strayed"] < 0.0015, f"the rest of s0002 lies {after['s0002']['strayed'] * 1000:.1f} mm aside"


def test_13_a_slow_drift_is_followed(tmp_path):
    """Job 13. The sheet creeps 5 mm in 80 s, no faster than skin does, while three lines are drawn across its way. None
    stops, and each lies on its place on the sheet but for what crept by while it was drawn."""
    with _flat(tmp_path) as graph:
        fake._ready(graph)
        program = sg.path_program(tmp_path, name="drift", paths=[[[0, 0], [0.030, 0]]] * 3, speed_m_s=SPEED_M_S)
        with fake._job(graph, "slow_drift") as facts:
            began = len(fake._flight(graph))
            graph.tell("slide", y_mm=5, over_s=80, after_drawn_mm=2)
            proc = _begun(graph, program, "drift.log")
            if BREAK == "in_the_dark":
                _in_the_dark(graph)
            code, result = _ended(graph, proc, "drift.log", 400)
            facts["run"] = run = result["run_dir"]
            assert code == 0, result
            assert [r["event"] for r in fake._strokes(run)] == ["sent", "done"] * 3, "a drift this slow stops nothing"
            way = OnSkin(graph, began)
            marked = _marked(way, fake._lines(program), fake._ride_m(program, graph.motion), graph.motion)
            start = [way.world.sheets(m["t"][0])[0][1, 3] for m in marked.values()]
            assert np.ptp(start) > 0.0015, "the sheet hardly moved between the first line and the last"
            facts["lines"] = _lie(marked, missed_m=0.0012, strayed_m=0.0018)
            facts["drift"] = f"while the sheet crept {np.ptp(start) * 1000:.1f} mm"


def test_13_a_marker_rides_on_skin_that_swells(tmp_path, monkeypatch):
    """Job 13. Under a felt marker a forearm swells: 2.5 mm in 4 s, past what stops a needle. At the pace the kiosk draws with the
    pen rides up with it, but for the millimetre it may press deeper, and the line is drawn in one go. So is the next, joined on:
    planned before the skin came up, it once went the whole 2.5 mm into it."""

    monkeypatch.setenv("TATBOT_REPO", str(standin.fitted(tmp_path, "kasimir-felt-marker")))
    with _flat(tmp_path, pen="lutin-7rl") as graph:   # the drawn nib's cone shows the gauge fewer points than the real one does
        fake._ready(graph)
        program = sg.path_program(tmp_path, name="swells", paths=[[[0, 0], [0.050, 0]], [[0, 0], [0.030, 0]]], speed_m_s=SPEED_M_S,
                                  tool="kasimir-felt-marker")
        program.write_text(json.dumps({**json.loads(program.read_text()), "draw_pace": "balanced"}))
        with fake._job(graph, "swells") as facts:
            began = len(fake._flight(graph))
            graph.tell("slide", up_mm=2.5, over_s=4, after_drawn_mm=10)
            drawn = graph.client("draw", str(program), timeout=600)
            facts["run"] = run = sg.last_json(drawn.stdout)["run_dir"]
            assert drawn.returncode == 0, drawn.stdout + drawn.stderr
            assert [r["event"] for r in fake._strokes(run)] == ["sent", "done"] * 2, "it stopped"
            way = OnSkin(graph, began)
            move = way.world.moves[0]
            on = way.height < way.height.min() + 0.004
            planned = np.median(way.height[on & (way.t < move["t0"]) & (way.t > move["t0"] - 1.0)])
            swollen = (way.t > move["t0"] + move["over_s"] + 2.5) & (way.t < way.t[on].max() - 1.0)
            pressed = planned - way.height[swollen].min()
            facts["rode"] = f"at most {pressed * 1000:.2f} mm deeper than before the skin came up 2.5 mm"
            # The millimetre, and what the wrist gauge reads off from one place to the next: 0.4 mm, twice that at most.
            assert 0.0 < pressed < 0.0018, facts["rode"]


class Breathing:
    """The sheet goes 0.4 mm to and fro across the lines, 5 s a breath, as a chest or a held arm does."""

    def __init__(self, graph):
        self.graph, self.over = graph, threading.Event()
        self.thread = threading.Thread(target=self._run)

    def _run(self) -> None:
        for up in itertools.cycle([0.4, -0.4]):
            self.graph.tell("slide", y_mm=up, over_s=2.0)
            if self.over.wait(2.5) and up < 0:        # it ends where it began
                return

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.over.set()
        self.thread.join()


@pytest.mark.parametrize("sheet", ["all_seen", "read_on_the_curve", "overhead_covered", "breathes", "wrist_misreads"])
def test_13_a_still_sheet_gets_no_correction(tmp_path, sheet):
    """Job 13. Nothing moves; the overhead's readings scatter and lie millimetres from the wrist cameras', the arm hides one to
    three of the four stickers from it, and it reads each small sticker some degrees askew: the page is set up once. So it is
    when it reads three of them on their curve only. Three lines with a corner each must lie by one and the same placing to
    0.5 mm, the line's own width: lines that meet in the design still meet. With two stickers left to the wrist cameras their
    noise alone moves a line by 0.4. The overhead covered in the first line changes nothing: that it sees nothing is its normal
    state over a working arm. Nor does a breath that carries the sheet 0.4 mm to and fro: it stops nothing, and the lines do not
    go after it. `wrist_misreads`: on the side of a limb, 20 to 36 degrees steep, the wrist camera sees the sheet 3 to 7 mm from
    where it lies, because it does not sit on the mount where its calibration says, and the overhead sees two stickers lie still.
    The session once believed the wrist camera, called those two loose, and drew each line of a forearm 5 to 8 mm aside (31
    December)."""
    overhead = {"curved": [199, 200, 201] if sheet == "read_on_the_curve" else []}
    steep, path = sheet == "wrist_misreads", [[0, 0], [0.016, 0], [0.016, 0.012]]
    misreads = {"eye_off_m": [0.0, 0.0, 0.017]}
    with _seen(tmp_path, LIMB, _stickers(0.022, -0.0700), wrist=misreads) if steep else _flat(tmp_path, overhead=overhead) as graph:
        fake._ready(graph)
        program = (_placed(tmp_path, "still", [(x, 0.022) for x in (-0.020, 0.0, 0.020)], path) if steep else
                   sg.path_program(tmp_path, name="still", paths=[path] * 3, speed_m_s=SPEED_M_S))
        if steep:                                     # that forearm's pace, at which the sheet may slide 10 mm
            program.write_text(json.dumps({**json.loads(program.read_text()), "draw_pace": "balanced"}))
        lines = fake._lines(program)
        with fake._job(graph, f"still_sheet_{sheet}") as facts:
            began = len(fake._flight(graph))
            if BREAK == "drifts":
                graph.tell("slide", x_mm=2, y_mm=2, over_s=30, after_drawn_mm=2)
            proc = graph.client_bg("draw", str(program), log="still.log") if steep else _begun(graph, program, "still.log")
            if sheet == "overhead_covered":
                graph.tell("cover", camera="overhead")
            with Breathing(graph) if sheet == "breathes" else contextlib.nullcontext():
                code, result = _ended(graph, proc, "still.log", 700)
            facts["run"] = run = result["run_dir"]
            aside = max(r.get("correction_max_m", 0.0) for r in fake._strokes(run))
            assert aside < 0.001, f"nothing moved, and a line was put {aside * 1000:.1f} mm aside"
            assert code == 0, result
            assert [r["event"] for r in fake._strokes(run)] == ["sent", "done"] * 3, "nothing moved, and it stopped"
            assert not (again := re.findall("set up again: .*", (tmp_path / "still.log").read_text())), f"nothing moved: {again}"
            marked = _marked(OnSkin(graph, began, still=True), lines, fake._ride_m(program, graph.motion), graph.motion)
            shifts = np.array([_shift(m["xy"], lines[op]) for op, m in marked.items()])
            apart = np.ptp(shifts, axis=0).max()
            facts["placing"] = f"each by one placing to {apart * 1000:.2f} mm"
            assert apart < 0.0005, f"the lines were moved against each other: {np.round(shifts * 1000, 2)} mm"
            facts["lines"] = _lie(marked)


@pytest.mark.parametrize("what", ["cameras_silent", "limb_taken_away", "blind_with_gaps"])
def test_13_nothing_seen_in_a_stroke(tmp_path, what):
    """Job 13. In a stroke the overhead is covered, and both wrist cameras stop sending, or send pictures in which there is
    neither sheet nor skin any more: the arm would go on tracing in the air (a forearm taken away, 13 December). The pen is up
    within 5.5 s of the silence (the last picture counts for 2.5 s), or 2.5 s of the empty pictures, and stays up while it is so.
    `blind_with_gaps`: something lies over the wrist cameras, which send one black picture in 1.8 s. That is no silence, and the
    second of them is enough: eight once had to come. The goal may end
    there in an error. One that waits finishes the line where it belongs when all is as before, with a person's `continue` if
    it asks for one."""
    gaps = what == "blind_with_gaps" and BREAK != "lit"
    with _flat(tmp_path) as graph:
        fake._ready(graph)
        program = sg.path_program(tmp_path, name="dark", paths=[[[0, 0], [0.056, 0]]], speed_m_s=SPEED_M_S)
        line, over = fake._lines(program), fake._ride_m(program, graph.motion)
        with fake._job(graph, f"nothing_seen_{what}") as facts:
            began = len(fake._flight(graph))
            proc = _begun(graph, program, "dark.log", drawn_mm=12)
            dark = time.time()
            if BREAK != "lit":
                graph.tell("cover", camera="overhead")
                if gaps:
                    graph.tell("cover", camera="both")
                if what == "limb_taken_away":
                    graph.tell("slide", up_mm=-150, over_s=0.5)
                else:
                    graph.tell("silence", camera="both", **({"for_s": 1.6} if gaps else {}))
            while gaps and time.time() < dark + 20 and proc.poll() is None:
                time.sleep(1.8)
                graph.tell("silence", camera="both", for_s=1.6)
            waits = not fake._until(lambda: proc.poll() is not None, 0.5 if gaps else 20)
            light = time.time()
            if BREAK != "lit" and what == "limb_taken_away":
                graph.tell("slide", up_mm=150, over_s=0.5)
                time.sleep(0.6)
            graph.tell("speak", camera="both")
            graph.tell("uncover", camera="both")
            graph.tell("uncover", camera="overhead")
            asked = lambda: re.search(" paused |waiting for a decision", (tmp_path / "dark.log").read_text())  # noqa: E731
            if waits and fake._until(lambda: proc.poll() is not None or asked(), 90) and asked():
                facts["asked"] = "asked a person"
                fake._decide(graph, "continue")
            code, result = _ended(graph, proc, "dark.log", 300)
            facts["run"] = result["run_dir"]
            way = OnSkin(graph, began, still=True)
            low = (way.height < over + 0.005) & (way.t > dark) & (way.t < light)
            assert low.any(), "the pen was not on the skin when it went dark"
            facts["up"] = f"up {way.t[low].max() - dark:.1f} s after it went dark"
            most = {"cameras_silent": 5.5, "limb_taken_away": 2.5, "blind_with_gaps": 6.5}[what]   # two gaps, a stand and a slow lift
            assert way.t[low].max() < dark + most, f"near the skin {way.t[low].max() - dark:.0f} s into the dark"
            facts["end"] = "waited" if waits else f'"{result["message"]}"'
            assert (code == 0) is waits, result
            if waits:
                facts["line"] = _lie(_marked(way, line, over, graph.motion))


@pytest.mark.parametrize("back", ["comes_back", "stays_away"])
def test_13_the_wrist_camera_falls_silent(tmp_path, back):
    """Job 13. In a stroke the camera beside the pen stops sending; the overhead goes on, and the skin lies still. In a night of
    ten hours its newest picture was never older than 1.7 s: a gap of that length stops nothing. At 2.5 s the pen comes up and
    waits off the skin. Pictures are back, and the line goes on at its place by itself, on the same page unless the first of them
    puts the skin a millimetre higher. They stay away, and a person is asked, the arm out of the way; told `continue`, once they are back, it sets the page up again and ends the line."""
    with _flat(tmp_path) as graph:
        fake._ready(graph)
        program = sg.path_program(tmp_path, name="silent", paths=[[[0, 0], [0.056, 0]]], speed_m_s=SPEED_M_S)
        line, over = fake._lines(program), fake._ride_m(program, graph.motion)
        with fake._job(graph, f"wrist_camera_silent_{back}") as facts:
            began = len(fake._flight(graph))
            proc = _begun(graph, program, "silent.log", drawn_mm=8)
            graph.tell("silence", camera="wrist_1", for_s=1.3)
            time.sleep(4.0)                           # 1.3 s without, and drawing on
            silent, gone = time.time(), BREAK != "lit"
            if gone:
                graph.tell("silence", camera="wrist_1")
            log = lambda: (tmp_path / "silent.log").read_text()  # noqa: E731
            if back == "comes_back":
                time.sleep(12)
            else:
                assert fake._until(lambda: proc.poll() is not None or "waiting for a decision" in log(), 150) and proc.poll() is None, "nobody was asked"
                facts["asked"] = f"asked after {time.time() - silent:.0f} s"
            speaks = time.time()
            graph.tell("speak", camera="wrist_1")
            if back == "stays_away":
                time.sleep(1.0)
                fake._decide(graph, "continue")
            code, result = _ended(graph, proc, "silent.log", 300)
            facts["run"] = run = result["run_dir"]
            assert code == 0, result
            way = OnSkin(graph, began, still=True)
            down = way.height < over + 0.005
            missing = way.t[~down & (way.t > silent - 4.0) & (way.t < silent)]
            assert not len(missing), "the pen came up for a gap that a healthy camera has"
            low = way.t[down & (way.t > silent) & (way.t < speaks)]
            # 2.5 s, a stand, and the slow first 3 mm of a lift off skin that has not moved.
            assert len(low) and low.max() < silent + 5.0, f"on the skin {low.max() - silent:.1f} s into the silence"
            again = way.t[down & (way.t > speaks)][0] - speaks
            facts["up"] = f"up {low.max() - silent:.1f} s into the silence, down again {again:.1f} s after it ended"
            anew = "the page is set up again" in log()
            if back == "comes_back" and anew:         # the first picture decides, and one may put still skin a millimetre up
                rows = [json.loads(row) for row in (Path(run) / "track.jsonl").read_text().splitlines()]
                first = next(row["skin_gap_m"] for row in rows if row["utc"] > speaks and row["accepted"])
                assert first > 0.0009, f"set up anew for skin {first * 1000:.2f} mm over its page: {log()}"
            else:
                assert anew is (back == "stays_away"), log()
            assert [r["event"] for r in fake._strokes(run)] == ["sent", "aborted", "sent", "done"]
            facts["line"] = _lie(_marked(way, line, over, graph.motion))


def test_13_the_joints_fall_silent_in_a_stroke(tmp_path):
    """Job 13. In a stroke on a page with stickers nobody hears the joints for 10 s (an old zenoh goes deaf). The stroke stops, for
    nobody can say where the pen is over the skin, and no way up can be planned. Heard again, the pen comes up by itself: the
    goal once ended there with the pen in the skin. Then the line is finished where it belongs."""
    with _flat(tmp_path) as graph:
        fake._ready(graph)
        program = sg.path_program(tmp_path, name="deaf", paths=[[[0, 0], [0.056, 0]]], speed_m_s=SPEED_M_S)
        line, over = fake._lines(program), fake._ride_m(program, graph.motion)
        with fake._job(graph, "joints_silent_on_stickers") as facts:
            began = len(fake._flight(graph))
            proc = _begun(graph, program, "deaf.log", drawn_mm=12)
            fake._switch(graph, "deactivate", "joint_state_broadcaster")
            deaf = time.time()
            time.sleep(10)
            fake._switch(graph, "activate", "joint_state_broadcaster")
            heard = time.time()
            code, result = _ended(graph, proc, "deaf.log", 300)
            facts["run"], way = result["run_dir"], OnSkin(graph, began, still=True)
            low = way.t[(way.height < over + 0.005) & (way.t > deaf)]
            up = low[np.flatnonzero(np.diff(low) > 0.5)[0]] if (np.diff(low) > 0.5).any() else low[-1]
            assert deaf + 5 < up < heard + 4, f"up {up - heard:.1f} s after the joints were heard again"
            facts["up"] = f"up {up - heard:.1f} s after the joints were heard again"
            assert code == 0, result
            facts["line"] = _lie(_marked(way, line, over, graph.motion))


class Watched:
    """The stack's watch of the overhead camera (tatbot_calib.registration_watch), which leaves its word beside the repository."""

    def __init__(self, graph):
        registration = (graph.calib / "arm-registration-xarm-current.json").read_bytes()
        self.file, self.digest = Path(graph.env["TATBOT_REPO"]).parent / "registration-watch.json", hashlib.sha256(registration).hexdigest()
        self.moved, self.off_px, self.over = False, 23.0, threading.Event()
        self.thread = threading.Thread(target=self._run)

    def _run(self) -> None:
        while not self.over.wait(1.0):
            fresh = self.file.with_suffix(".tmp")
            fresh.write_text(json.dumps({"updated_ns": time.time_ns(), "registration": self.digest, "wrist_alert": self.moved,
                                         "last": {"high": self.moved, "median_px": self.off_px if self.moved else 0.8, "limit_px": 4.0}}))
            fresh.replace(self.file)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.over.set()
        self.thread.join()


@pytest.mark.parametrize("then", ["registered", "as_it_stands", "page_seen_too_low", "wrist_sees_none"])
def test_13_an_overhead_camera_that_moved(tmp_path, monkeypatch, then):
    """Job 13. The arm's elbow pushed the overhead camera's boom by 2 degrees (28 December), and the stack's watch says so. No
    page is placed by that camera: a person is asked and told what to do, and the arm stays away from the skin. When it is
    registered again and the person says `continue`, the line is drawn where it belongs. So it is when he says `continue` and the
    alarm stands: that is an answer when it is typed, no key is one, nobody asks again, and the wrist cameras place the page. They
    do so from high up: the pen once went into the skin to look, for that camera put the page 130 mm too low. Where they see no
    sticker, it is refused far over the skin; and the camera pushed further is asked about once more. One sticker only the wrist
    cameras see: their second look once ended in "map::at" over it."""
    import tool_spec

    monkeypatch.setenv("TATBOT_REPO", str(standin.fitted(tmp_path, tool_spec.active_tool_id(sg.repo(), "xarm"))))
    # In the rig's room a page seen that low lies in the case under it, and the drawing is refused before any look.
    four = [{**s, "at_m": [s["at_m"][0], s["at_m"][1] - 0.0175]} for s in _stickers(0.0520, 0.0560)]   # the middle of all five is the sheet's
    stickers = [*four, {"id": 202, "edge_m": 0.015, "at_m": [0.0, 0.070], "turn_deg": 0.0}]
    with _seen(tmp_path, SHEET, stickers, room=then != "page_seen_too_low", overhead={"misses": [202]}) as graph, Watched(graph) as watch:
        fake._ready(graph)
        program = sg.path_program(tmp_path, name="pushed", paths=[[[0, 0], [0.030, 0]]], speed_m_s=SPEED_M_S)
        with fake._job(graph, f"overhead_camera_that_moved_{then}") as facts:
            began, log = len(fake._flight(graph)), tmp_path / "pushed.log"
            watch.moved = BREAK != "aligned"
            if then != "registered":
                graph.tell("push", **({"up_mm": -130} if then == "page_seen_too_low" else {"turn_deg": 2}))
            if then == "wrist_sees_none":
                graph.tell("cover", camera="both")
            time.sleep(2.0)
            proc = graph.client_bg("draw", str(program), log=log.name)
            asked = lambda: re.findall("waiting for a decision: (.*)", log.read_text())  # noqa: E731
            assert fake._until(lambda: proc.poll() is not None or asked(), 60) and asked(), "nobody was asked"
            facts["asked"] = f'"{asked()[0]}"'
            assert "overhead camera" in asked()[0] and "tatbot ros register" in asked()[0]
            low = OnSkin(graph, began).height.min()
            assert low > 0.030, f"{low * 1000:.0f} mm over the skin by a camera that moved"
            if then == "registered":
                watch.moved = False
            elif then == "wrist_sees_none":
                watch.off_px = 28.0
            time.sleep(2.0)
            if then == "as_it_stands":                # whoever holds the kiosk's or the station's key down has not read it
                graph.keypad.press("enter", 3)
                time.sleep(2.0)
                assert "goes on by a person's word" not in log.read_text(), "a key was the answer"
            assert fake._decide(graph, "continue")["accepted"] is True
            if then == "wrist_sees_none":
                assert fake._until(lambda: proc.poll() is not None or len(asked()) > 1, 60) and proc.poll() is None, log.read_text()
                assert "28 px" in asked()[1] and fake._decide(graph, "continue")["accepted"] is True
            assert fake._until(lambda: proc.poll() is not None or len(asked()) > 1 + (then == "wrist_sees_none"), 300)
            assert proc.poll() is not None, f"asked again: {asked()}"
            code, result = _ended(graph, proc, log.name, 300)
            facts["run"] = result["run_dir"]
            assert ("goes on by a person's word: the overhead camera has moved" in log.read_text()) is (then != "registered"), log.read_text()
            way = OnSkin(graph, began)
            if then == "wrist_sees_none":
                facts["refused"] = f'"{result["message"]}"'
                assert code == 1 and "tatbot ros register" in result["message"] and not fake._strokes(result["run_dir"]), result
                assert (low := way.height.min()) > 0.050, f"{low * 1000:.0f} mm over the skin by a camera that moved"
                return
            assert code == 0, result
            facts["lines"] = _lie(_marked(way, fake._lines(program), fake._ride_m(program, graph.motion), graph.motion))
            seen = [json.loads(row) for row in Path(result["run_dir"], "run.jsonl").read_text().splitlines()]
            looks = [datetime.fromisoformat(row["t"]).timestamp() for row in seen if row.get("text", "").startswith("looked at the stickers")]
            near = way.height[way.t < looks[-1]].min()
            facts["looked"] = f"{len(looks)} times, from {near * 1000:.0f} mm over the skin"
            assert near > 0.050, f"the pen was {near * 1000:.0f} mm over the skin before a wrist camera had placed the page"


@pytest.mark.parametrize("camera", ["overhead", "both"])
def test_13_without_a_page_nothing_starts(tmp_path, camera):
    """Job 13. Neither wrist camera sends a picture, from the start: refused, saying what is missing. Or nobody sees the sheet
    from above: it says so every 30 s and what to do about it, for the five minutes it takes to put stickers right, and `land`
    ends it at once. The pen was never near the skin."""
    with _flat(tmp_path) as graph:
        fake._ready(graph)
        if BREAK != "lit":
            graph.tell("cover" if camera == "overhead" else "silence", camera=camera)
            time.sleep(2.0)                           # a camera that sent a moment ago is waited for, and then a person is asked
        program = sg.path_program(tmp_path, name="nowhere", paths=[[[0, 0], [0.030, 0]]], speed_m_s=SPEED_M_S)
        with fake._job(graph, f"without_a_page_{camera}") as facts:
            began = len(fake._flight(graph))
            if camera == "both":
                asked = graph.client("draw", str(program), timeout=240)
                facts["said"] = f'"{fake._refusal(asked, r"(?i)wrist")}"'
                facts["run"] = run = sg.last_json(asked.stdout).get("run_dir") if asked.stdout.strip() else None
            else:
                proc = graph.client_bg("draw", str(program), log="nowhere.log")
                waits = lambda: re.findall("waiting for the sheet: (.*)", (tmp_path / "nowhere.log").read_text())  # noqa: E731
                assert fake._until(lambda: proc.poll() is not None or len(waits()) > 2, 100) and proc.poll() is None, "it gave up:\n" + (
                    tmp_path / "nowhere.log").read_text()
                facts["said"] = f'"{waits()[-1]}"'
                assert re.search("(?i)sticker", waits()[-1])
                asked = time.time()
                assert fake._decide(graph, "land")["accepted"] is True
                code, result = _ended(graph, proc, "nowhere.log", 60)
                facts["landed"] = f"landed {time.time() - asked:.0f} s after it was told"
                assert code == 1, result
                facts["run"] = run = result["run_dir"]
            assert not run or not fake._strokes(run), "the ledger says a stroke was sent"
            lowest = OnSkin(graph, began).height.min()
            assert lowest > 0.008, f"{lowest * 1000:.1f} mm over skin nobody saw"
            facts["low"] = f"never under {lowest * 1000:.0f} mm"


@pytest.mark.parametrize("spot", [None, (0.020, -0.006)], ids=["middle", "spot"])
def test_12_a_measured_limb_places_the_page(tmp_path, spot):
    """Job 12. The person's limb was measured before (`tatbot ros constellation`), and its two stickers sit on one side of
    it. The stickers alone would lay the page 20 mm off its middle and 25 degrees over. The record puts it on the crown
    between them, and there both lines must lie, one along the limb and one across it. `spot`: this far toward 198 and to the
    left on the way there, as the kiosk and a scan ask for it."""
    stickers = [{"id": 198 + i, "edge_m": 0.015, "at_m": list(at), "turn_deg": 0.0} for i, at in enumerate([(-0.018, 0.070), (-0.024, -0.070)])]
    with _seen(tmp_path, LIMB, stickers) as graph:
        fake._ready(graph)
        if BREAK != "no_record":
            _measured(graph, "forearm-left", stickers)
        program = sg.path_program(tmp_path, name="measured", paths=[[[0, 0], [0.026, 0]], [[0, 0], [0, 0.012]]], speed_m_s=SPEED_M_S)
        asked, there = json.loads(program.read_text()), np.zeros(2)
        asked["placement"] = {"site": "forearm:left"}
        if spot:
            asked["page"]["constellation"]["spot"] = {"toward": [198], "along_m": spot[0], "across_m": spot[1]}
            sheet = standin_cameras.pose(LIMB["xyz"], LIMB["rpy"])
            there = on_design(np.array([-spot[1], spot[0]]), _placing(sheet))   # 198 lies at the sheet's +y
        program.write_text(json.dumps(asked))
        with fake._job(graph, "measured_limb") as facts:
            began = len(fake._flight(graph))
            drawn = graph.client("draw", str(program), timeout=600)
            facts["run"] = run = sg.last_json(drawn.stdout)["run_dir"]
            assert drawn.returncode == 0, drawn.stdout + drawn.stderr
            _drawn(run, 2)
            lines = {op: line + there for op, line in fake._lines(program).items()}
            facts["lines"] = _lie(_marked(OnSkin(graph, began), lines, fake._ride_m(program, graph.motion), graph.motion))


def test_12_a_sticker_nobody_told_of(tmp_path):
    """Job 12. The limb was measured with two stickers, and a third lies on it now, across the line. It says nothing about the
    page, but no pen goes over a sticker: refused by its number, before the arm goes near the skin."""
    two = [{"id": 198 + i, "edge_m": 0.015, "at_m": list(at), "turn_deg": 0.0} for i, at in enumerate([(-0.018, 0.070), (-0.024, -0.070)])]
    third = {"id": 205, "edge_m": 0.015, "at_m": [0.0, 0.040 if BREAK == "beside" else 0.0], "turn_deg": 0.0}
    with _seen(tmp_path, LIMB, [*two, third]) as graph:
        fake._ready(graph)
        _measured(graph, "forearm-left", two)
        program = sg.path_program(tmp_path, name="told", paths=[[[0, 0], [0.026, 0]]], speed_m_s=SPEED_M_S)
        asked = json.loads(program.read_text())
        asked["placement"] = {"site": "forearm:left"}
        program.write_text(json.dumps(asked))
        with fake._job(graph, "nobody_told_of") as facts:
            began = len(fake._flight(graph))
            fake._refused_draw(graph, program, facts, "sticker 205")
            low = OnSkin(graph, began).height.min()
            assert low > 0.030, f"{low * 1000:.0f} mm over the skin"
            facts["low"] = f"never under {low * 1000:.0f} mm"


def _measured(graph, name: str, stickers: list[dict]) -> None:
    """The limb's record as `tatbot ros constellation measure` leaves it: its stickers and its skin in a frame along the limb,
    here the sheet's, with x along the sheet's y."""
    surface = standin_cameras.truth(graph.truth)[0].surface
    along = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    step, half = 0.004, (0.060, 0.032)
    x, y = (np.arange(-h, h, step) + step / 2 for h in half)
    skin = [[1000 * float(surface.point([-v, u])[2]) for u in x] for v in (surface.r * np.arcsin(y / surface.r))]
    record = {"schema": "tatbot.limb-constellation/1", "site": "forearm:left", "patches": [[s["id"]] for s in stickers],
              "stickers": {str(s["id"]): {"edge_m": s["edge_m"]} for s in stickers},
              "measured": {"prior": {
                  "stickers": {str(s["id"]): (surface.point(standin_cameras.Print.corners(s)) @ along.T).tolist() for s in stickers},
                  "surface": {"x0": -half[0], "y0": -half[1], "step": step, "nx": len(x), "ny": len(y), "z_mm": skin}}}}
    path = graph.calib / "constellations" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(record))

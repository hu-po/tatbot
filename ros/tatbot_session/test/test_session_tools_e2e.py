"""The session's jobs with a probe or a needle, whole, through the installed client (jobs 14 and 15): the fake arm of
test_session_fake_e2e.py, and beside it the ultrasound probe (standin_probe.py), or the palette (standin_palette.py) and the
tattoo machine's switch (standin_machine.py). What the lens met and when the needles ran are the stand-ins' own records;
where the tool was is the driver's, set in the skin and the cap as they truly lie.

TATBOT_JOB_BREAK breaks the world, never the program, and the job must then fail:

| Job (-k) | TATBOT_JOB_BREAK | What is broken |
|---|---|---|
| 14 saved_scan | skin_sinks | the skin lies 5 mm lower than the arm was told |
| 14 touches_the_skin | contact_holds | the lens never loses the skin |
| 14 sheet_that_sinks | stays | it lies still |
| 14 wet_lens | smooth | the joints have no friction |
| 14 post_beside | no_post | nothing stands there |
| 14 flat_lens | level | the program does not roll it |
| 14 gel_pad | other_pad | where the pad should lie there is none, and where it should not it does |
| 14 pictures_stop | pictures_go_on | they do not stop |
| 14 without_a_probe | well | the probe is well |
| 15 way_from_a_dip | no_rise | the limb stays |
| 15 needle_hold | no_keys | nobody presses a key |
| 15 dip_draw_dip | touch_lies | the touch the dips aim by was made 4 mm beside the ball |
| 15 snag | nothing_catches | the skin is soft and nothing holds the needle |
|   | stuck | the machine's switch stays on once it is on |
| 15 dry_needle | no_keys | nobody presses a key, so the program's own dips count |
| 15 estop_in_a_cap | driver_lands | the driver is told to land past the session |
| 15 killed_in_a_cap | file_lost | the file that says so is lost with the session |
| 15 does_not_stop, stuck_in_a_line | stops | it stops when it is asked to |
| 15 dies_in_a_stroke, dies_over | goes_on | the relay lives on |
| 15 rinse_between | no_cup | the overhead camera sees no rinse holder |
| 15 another_cartridge | nobody | nobody presses Enter |
"""
from __future__ import annotations

import contextlib
import copy
import itertools
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import pytest
import session_graph as sg
import standin
import standin_machine
import standin_palette
import standin_probe
import test_session_cameras_e2e as cameras
import test_session_fake_e2e as fake

pytestmark, BREAK = [fake.slow, fake.pytestmark], fake.BREAK


class OnPage(fake.Way):
    """Way, and `tips` over the paper; off the page there is no paper, so `height` is endless there."""

    def __init__(self, graph, since: int = 0):
        super().__init__(graph, since)
        self.tips = np.column_stack([self.xy, self.height])
        self.height = np.where(np.abs(self.xy).max(axis=1) < 0.09, self.height, math.inf)


def _runs(on: np.ndarray) -> list[slice]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    return [slice(a, b) for a, b in zip(edges[::2], edges[1::2], strict=True)]


# Job 14 -------------------------------------------------------------------------------------------------------------
SKIN_Z_M = standin.PAGE_Z_M
PRESS_M = 0.0005            # motion.yaml pen.press.lift_m, on top of the plan's own press


@contextlib.contextmanager
def _scanning(tmp: Path, monkeypatch, *, head: str = "convex", fault: str = "none", told_m: float = 0.0, touch: bool = False,
              room=lambda page: None, sheet: dict | None = None, believed: str | None = None, pad_m=(0.0, 0.0), friction: dict | None = None,
              sinks: float = 0.0):
    """The probe on the arm over skin that lies where the stack says, or `told_m` lower, and the saved scan `forearm` as the
    kiosk makes it. `room`: the file of what stands there. `sheet`: it lies there with stickers on it, as the cameras see it, and
    the stack says it lies elsewhere. `believed`: the tool that the ultrasound node thinks is on the arm. `pad_m`: how thick a gel
    pad the program names, and how thick the one is that lies on the skin. No camera sees it. `friction`: the fake arm's joints
    (tatbot_hardware backend.hpp). `sinks`: a sheet and its skin go down by so many mm a minute, for half an hour, and a touch is as
    slow as the rig's."""
    repo = standin.fitted(tmp, f"eagleview-dual-{head}")
    monkeypatch.setenv("TATBOT_REPO", str(repo))
    monkeypatch.syspath_prepend(str(repo / "python/tatbot_ultrasound/src"))
    from tatbot_ultrasound import aimed, scan_plan

    began = time.time()

    def high(stack):
        stack["page"]["fixed"]["xarm"]["xyz"][2] = SKIN_Z_M
        stack["fake"].update(friction or {})
        if file := room(fake._pose(stack["page"]["fixed"]["xarm"])):
            stack["keepouts"] = file
        if sheet:
            driver = copy.deepcopy(stack)
            driver["page"]["fixed"]["xarm"].update(xyz=list(sheet["xyz"]), rpy=list(sheet["rpy"]))
            driver["fake"].update(page_sinks_m_s=sinks / 6e4, page_sinks_from=began)
            page = stack["page"]
            page["source"], page["locate"]["wrist"] = "constellation", True
            page["fixed"]["xarm"]["xyz"] = (np.array(sheet["xyz"]) + [0.025, 0.0, 0.006]).tolist()
        elif pad_m[1]:
            driver = copy.deepcopy(stack)
        else:
            return None
        driver["page"]["fixed"]["xarm"]["xyz"][2] += pad_m[1]   # what the lens meets
        return driver

    program = aimed.program(repo, scan_plan.load(repo, "forearm"), along_deg=90.0, head=head, substrate="human_skin" if sheet else "silicon_skin")
    if not sheet:
        program["page"].pop("constellation", None)
    motion = fake._fake_motion()
    if pad_m[0]:
        program["page"].setdefault("constellation", {})["pad"] = {"on": "skin", "thickness_m": pad_m[0]}
    if pad_m[0] or friction is not None:
        motion["touch"]["max_travel_m"] = 0.025       # the rig's: how far a touch goes is what keeps it off the bare skin
    if sinks:
        motion["touch"].update(face_slow_m_s=0.0004, max_travel_m=0.025)   # the rig's travel. There a touch often goes down once more
    (tmp / "scan.json").write_text(json.dumps(program))
    # Within 40 mm of the lens along the base's x: further off, a wrist camera sees none past the head and in its picture.
    scene = sheet and {"sheet": sheet, "stickers": cameras._stickers(0.052, 0.030), "ink_m": 0.0001,
                       "wrist": {"depth_off_m": 0.0}}
    with (fake._world(tmp, home=tmp / "home", motion=motion, change=high, told_m=told_m, touch=touch or bool(sheet), scene=scene) as graph,
          standin_probe.running(graph.env, tmp, z=SKIN_Z_M + pad_m[1], head=head, fault=fault, tool=believed) as graph.probe):
        fake._ready(graph)
        assert fake._until(lambda: graph.probe()["pictures"] > 5 or fault != "none", 20), "the probe sends no pictures"
        if sinks:
            graph.tell("slide", up_mm=-sinks * (time.time() - began) / 60, over_s=0)
            graph.tell("slide", up_mm=-sinks * 30, over_s=1800)
            graph.probe(f"skin {-sinks * (time.time() - began) / 60}")
            graph.probe(f"sinks {sinks}")
        yield graph, tmp / "scan.json"


def _presses(rows: list[dict], page: np.ndarray) -> list[dict]:
    """Each time the lens was in the true skin of the page, by the probe's own pictures: when, where the tip was, how deep, the
    way it leant (rock, fan) and how many of its lines touched."""
    pictures, out = [r for r in rows if r["event"] == "picture" and r["tip"] is not None], []
    on = lambda r: r["depth_mm"] > 0.0 and np.linalg.norm(np.array(r["tip"][:2]) - page[:2, 3]) < 0.08  # noqa: E731 - an arm rests lower
    for wet, run in itertools.groupby(pictures, key=on):
        run = list(run)
        if wet:
            deepest = max(r["depth_mm"] for r in run)
            full = [r for r in run if r["depth_mm"] > deepest - 0.2]
            out.append({"from": run[0]["at"], "to": run[-1]["at"], "deepest": deepest, "held": full[-1]["at"] - full[0]["at"],
                        "tip": np.median([r["tip"] for r in full], axis=0), "tilts": np.array([r["tilt"] for r in run]),
                        "tilt": np.median([r["tilt"] for r in full], axis=0), "coupled": np.median([r["coupled"] for r in full])})
    return out


def _turned_deg(q_a: np.ndarray, q_b: np.ndarray) -> float:
    """How far the lens is turned about itself between two postures."""
    import tatbot_motion

    a, b = (tatbot_motion.Kinematics.from_repo(arm="xarm").fk(q)[:3, 0] for q in (q_a, q_b))
    return math.degrees(math.acos(min(1.0, abs(float(a @ b)))))


def scanned(rows: list[dict], program: dict, way: OnPage, base_from_paper: np.ndarray, best=(0.0, 14.0), tripped_mm: float = 0.0) -> dict[str, str]:
    """The judgement of a scan, by the probe's own record: it looked round to both ends of both ranges, where the plan has a
    look, then tapped every place of the plan in its order, each at the asked press and for the asked time with the lens on
    skin, off the skin in between, and at the best angle that look can have seen, or level. A plan that wants a view across
    gets it at the middle place, a second tap turned by 90 deg. `tripped_mm`: how far in the guard trips on the fake skin; a press
    counts from there."""
    *looks, taps = (op for op in program["ops"] if op["op"] == "probe_fan")
    pressed = [p for p in _presses(rows, base_from_paper) if p["deepest"] > 0.5]
    assert pressed, "the lens never met the skin"
    bound = max(p["deepest"] for p in pressed)
    assert bound < 5.0 + tripped_mm, f"{bound:.1f} mm into the skin"
    widest = max(pressed, key=lambda p: np.ptp(p["tilts"], axis=0).max())   # a touch before it stands upright
    for look, (k, name) in itertools.product(looks, enumerate(("rock_deg", "fan_deg"))):
        round_ = widest["tilts"][:, k]
        assert round_.min() < look[name][0] + 1 and round_.max() > look[name][1] - 1, (
            f"looked round {round_.min():.0f} to {round_.max():.0f} deg, not {look[name]}")
    best = best if looks else (0.0, 0.0)
    places = (np.c_[np.array(taps["points_m"]), np.zeros((len(taps["points_m"]), 1))] @ base_from_paper[:3, :3].T + base_from_paper[:3, 3])
    middle = len(places) // 2
    if taps.get("cross_plane"):
        places = np.insert(places, middle, places[middle], axis=0)
    got = pressed[-len(places):]
    assert len(pressed) >= len(looks) + len(places), f"the lens met the skin {len(pressed)} times for {len(looks)} looks, {len(places)} taps"
    away = [float(np.linalg.norm(p["tip"][:2] - place[:2])) for p, place in zip(got, places, strict=True)]
    assert max(away) < 0.001, f"the taps lie {np.round(np.array(away) * 1000, 1)} mm from the plan's places"
    asked = (taps["press_m"] + PRESS_M) * 1000 + tripped_mm   # of its middle: the edge of a lens that leans goes farther in
    for i, p in enumerate(got):
        assert asked - 0.4 < p["deepest"] < asked + 1.0, f"tap {i}: {p['deepest']:.1f} mm in, not {asked:.1f}"
        assert p["held"] > taps["dwell_s"] - 0.15 and p["coupled"] >= 80, f"tap {i}: {p['held']:.1f} s on {p['coupled']:.0f} lines"
        assert np.linalg.norm(p["tilt"] - best) < 4.0, f"tap {i} at {np.round(p['tilt'], 1)} deg, the best is {best}"
    if taps.get("cross_plane"):
        turned = _turned_deg(*(way.q[np.searchsorted(way.t, (p["from"] + p["to"]) / 2)] for p in got[middle:middle + 2]))
        assert turned > 88, f"the view across is turned by {turned:.0f} deg"
    return {"rows": f"{len(got)} of {len(places)} places tapped at most {max(away) * 1000:.1f} mm off, {asked:.1f} mm in",
            "angle": f"at {got[0]['tilt'][0]:.0f}, {got[0]['tilt'][1]:.0f} deg of a best {best[0]:.0f}, {best[1]:.0f}"}


@pytest.mark.parametrize("head", ["convex", "linear"])
def test_14_a_saved_scan_covers_its_rows(tmp_path, monkeypatch, head):
    """Job 14. The saved forearm scan: with the convex head a look round for the best angle, then a tap at each of its places at
    that angle; with the linear one the level taps alone."""
    with _scanning(tmp_path, monkeypatch, head=head) as (graph, program), fake._job(graph, f"saved_scan_{head}") as facts:
        if BREAK == "skin_sinks":
            graph.probe("skin -5")
        drawn = graph.client("draw", str(program), timeout=400)
        facts["run"] = run = sg.last_json(drawn.stdout)["run_dir"]
        assert drawn.returncode == 0, drawn.stdout + drawn.stderr
        plan = json.loads(program.read_text())
        assert [r["op"] for r in fake._rows(run) if r["event"] == "done"] == [op["id"] for op in plan["ops"]], fake._rows(run)
        facts.update(scanned(graph.probe.rows(), plan, OnPage(graph), graph.base_from_paper))


def test_14_a_scan_touches_the_skin_first(tmp_path, monkeypatch):
    """Job 14, as on the rig: the skin lies 2 mm lower than the arm was told, so it is touched before the look round. Then the
    lens loses its contact, and the skin is touched again before the taps. A press counts from where the guard tripped."""
    with _scanning(tmp_path, monkeypatch, touch=True, told_m=0.002) as (graph, program), fake._job(graph, "touches_the_skin") as facts:
        proc = graph.client_bg("draw", str(program), log="scan.log")
        if BREAK != "contact_holds":
            assert graph.wait_for("scan.log", " op_sent f0001", 300)   # a trip in the air makes the next way down a slow one: 50 s
            graph.probe("contact 0")
            assert graph.wait_for("scan.log", " touch f0002", 120)
            graph.probe("contact 1")
        code, result = cameras._ended(graph, proc, "scan.log", 300)
        facts["run"] = run = result["run_dir"]
        assert code == 0, result
        rows = [r for r in fake._rows(run) if r["event"] in ("page", "sent", "done") and r.get("op") != "t0000"]
        assert [r["event"] for r in rows if r.get("op")] == ["page", "sent", "done"] * 2, rows
        lies = [r["page"]["used"][2][3] - SKIN_Z_M for r in rows if r["event"] == "page" and r.get("op")]
        assert all(-0.003 < z < 0.0 for z in lies), f"the skin was found {np.round(np.array(lies) * 1000, 1)} mm from where it is"
        taps = json.loads(program.read_text())["ops"][-1]
        got = _presses(graph.probe.rows(), graph.base_from_paper)[-len(taps["points_m"]):]
        deep = (taps["press_m"] + PRESS_M - lies[-1]) * 1000
        off = [p["deepest"] - deep for p in got]
        assert max(map(abs, off)) < 0.5, f"taps {np.round([p['deepest'] for p in got], 1)} mm in, not {deep:.1f}"
        facts["skin"] = f"found {-lies[0] * 1000:.1f} and {-lies[-1] * 1000:.1f} mm in, {len(got)} taps at most {max(map(abs, off)):.1f} mm off"


def test_14_a_wet_lens_and_friction_in_the_air(tmp_path, monkeypatch):
    """Job 14, as on the rig on 2026-12-31. On both ways down to the skin a joint slows, its friction goes, and the guard trips some
    40 mm over it. Gel stays on the lens after the first touch, so at the second its picture shows skin in the air: the scan was
    refused for a gel pad where nothing lay. Both touches find the true skin, and press no deeper than one trip does. Nobody wipes the
    lens: the taps go on with it, and a second scan starts with it, which was refused on the rig too."""
    friction = {"friction_nm": 0.0} if BREAK == "smooth" else {"friction_nm": 7.0, "friction_rad_s": 0.0147}   # 4 N along the tool here
    with (_scanning(tmp_path, monkeypatch, head="linear", touch=True, told_m=0.002, friction=friction) as (graph, program),
          fake._job(graph, "wet_lens") as facts):
        proc, log = graph.client_bg("draw", str(program), log="scan.log"), tmp_path / "scan.log"
        assert graph.wait_for("scan.log", " op_done t0000", 60)   # over the page: an arm rises through the stand-in's skin from its rest
        graph.probe("fault wet")
        fake._until(lambda: proc.poll() is not None or " page f0001 the skin is " in log.read_text(), 200)
        touching = graph.probe.rows()
        code, result = cameras._ended(graph, proc, "scan.log", 300)
        facts["run"] = run = result["run_dir"]
        air = {int(n): float(mm) for n, mm in re.findall(r"touch (\d): a trip ([\d.]+) mm over the page", log.read_text())}
        assert code == 0, result
        assert air.get(1, 0.0) > 10, f"the guard did not trip in the air on the way down with the wet lens: {air}"
        page, = (r["page"] for r in fake._rows(run) if r["event"] == "page" and r.get("op"))
        met = [(at["contact"][2] - SKIN_Z_M) * 1000 for at in page["touches"]]
        deepest = max(r["depth_mm"] for r in touching if r["event"] == "picture" and r["tip"] is not None
                      and np.linalg.norm(np.array(r["tip"][:2]) - graph.base_from_paper[:2, 3]) < 0.08)
        facts["skin"] = (f"tripped {' and '.join(f'{mm:.0f}' for mm in air.values())} mm over it in the air, found at {met[0]:.1f} and {met[1]:.1f} mm, "
                         f"the lens at most {deepest:.1f} mm in")
        assert len(met) == 2 and all(-2.5 < z < 0.0 for z in met) and deepest < 2.5, facts["skin"]
        facts.update(scanned(graph.probe.rows(), json.loads(program.read_text()), OnPage(graph), graph.base_from_paper,
                             tripped_mm=(SKIN_Z_M - page["used"][2][3]) * 1000))
        again = graph.client("draw", str(program), timeout=300)
        assert again.returncode == 0, again.stdout + again.stderr


@pytest.mark.parametrize("when", ["between", "in_a_wait"])
def test_14_a_scan_on_a_sheet_that_sinks(tmp_path, monkeypatch, when):
    """Job 14, on stickers as on the rig. Between the look round and the taps the sheet sinks 6 mm and slides 3 mm, as far as a
    pressed limb gives. Or it does so before the look, when that is planned already and waits over the skin for the picture to come
    back. The page is not set up again: the skin is touched, and the taps lie on the moved sheet. Only the sheet moves: the
    driver's own skin cannot, so the second touch has to find it where it was, 6 mm over where the stickers say."""
    lies = {"xyz": [0.400, 0.0, SKIN_Z_M], "rpy": [0.0, 0.0, -math.pi / 2], "size_m": [0.128, 0.172]}
    with _scanning(tmp_path, monkeypatch, sheet=lies) as (graph, program), fake._job(graph, f"sheet_that_sinks_{when}") as facts:
        proc = graph.client_bg("draw", str(program), log="scan.log")
        # Seconds before anyone reads the stickers: a picture from above of a sheet that still slides shows part of the way, and then
        # the page is rightly set up again.
        log, waits = tmp_path / "scan.log", when == "in_a_wait"
        ready = lambda: " page f0001 the skin is " in log.read_text() if waits else log.read_text().count(" f0001 lift") == 2  # noqa: E731
        assert fake._until(lambda: proc.poll() is not None or ready(), 200) and proc.poll() is None, log.read_text()
        if waits:
            graph.probe("fault frozen")
            time.sleep(3.5)
        if BREAK != "stays":
            graph.tell("slide", x_mm=3, up_mm=-6, over_s=0.5)
        if waits:
            time.sleep(2.5)
            graph.probe("fault none")
        code, result = cameras._ended(graph, proc, "scan.log", 300)
        facts["run"] = run = result["run_dir"]
        assert code == 0, result
        rows = [r for r in fake._rows(run) if r["event"] in ("page", "sent", "done") and r.get("op") != "t0000"]
        assert [(r["event"], r.get("op")) for r in rows] == [("page", None)] + [
            (event, op) for op, events in (("f0001", ("page", "page", "sent", "done") if waits else ("page", "sent", "done")),
                                           ("f0002", ("sent", "done") if waits else ("page", "sent", "done"))) for event in events], rows
        found = [(r["page"]["used"][2][3] - SKIN_Z_M) * 1000 for r in rows if r["event"] == "page"]
        facts["skin"] = f"seen {-found[0]:.1f}, touched {-found[1]:.1f} and {-found[2]:.1f} mm in"
        assert all(-3.0 < z < 0.0 for z in found[1:]), facts["skin"]
        moved = fake._pose({"xyz": [0.403, 0.0, SKIN_Z_M], "rpy": [0.0, 0.0, 0.0]})   # a design lies along the arm's own axes
        facts.update(scanned(graph.probe.rows(), json.loads(program.read_text()), OnPage(graph), moved, tripped_mm=-found[-1]))


def test_14_a_scan_on_a_sheet_that_sinks_all_the_time(tmp_path, monkeypatch):
    """Job 14, on a person who sinks by 2 mm a minute from the start on, as a neck did: the sheet, the skin that the lens meets and the
    skin that the probe hears together. The first two touches take longer than 1.5 mm of that. The page is not set up again: the
    look's own spot is touched once more. Every place is tapped, in the skin as it lies then, and the lens goes no deeper than the
    depth bound under where a touch ended."""
    lies = {"xyz": [0.400, 0.0, SKIN_Z_M], "rpy": [0.0, 0.0, -math.pi / 2], "size_m": [0.128, 0.172]}
    with (_scanning(tmp_path, monkeypatch, sheet=lies, sinks=0.0 if BREAK == "stays" else 2.0) as (graph, program),
          fake._job(graph, "sheet_that_sinks_all_the_time") as facts):
        proc = graph.client_bg("draw", str(program), log="scan.log")
        code, result = cameras._ended(graph, proc, "scan.log", 600)
        facts["run"] = run = result["run_dir"]
        assert code == 0, result
        rows = [r for r in fake._rows(run) if r["event"] in ("page", "sent", "done") and r.get("op") != "t0000"]
        assert [(r["event"], r.get("op")) for r in rows[:4]] == [("page", None), ("page", "f0001"), ("page", "f0001"), ("sent", "f0001")], rows
        assert sum(r["event"] == "page" and not r.get("op") for r in rows) == 1, "the page was set up again"
        assert [r["op"] for r in rows if r["event"] == "done"] == ["f0001", "f0002"], rows
        height = [r["page"]["used"][2][3] for r in rows if r["event"] == "page"]
        pressed = [p for p in _presses(graph.probe.rows(), graph.base_from_paper) if p["deepest"] > 0.5]
        places = len(json.loads(program.read_text())["ops"][-1]["points_m"])
        touches, taps = [p for p in pressed if p["to"] < rows[3]["t"]], pressed[-places:]
        met, deepest = max(p["deepest"] for p in touches), max(p["deepest"] for p in pressed)
        facts["skin"] = (f"met {len(touches)} times in {touches[-1]['to'] - touches[0]['from']:.0f} s before the look, the page "
                         f"{(height[1] - height[-1]) * 1000:.1f} mm lower in the end")
        facts["deep"] = (f"tripped {met:.1f} mm in, then {deepest:.1f} mm in at most, {places} taps "
                         f"{min(p['deepest'] for p in taps):.1f} to {max(p['deepest'] for p in taps):.1f} mm in")
        assert deepest < met + 5.0, facts["deep"]
        assert all(p["deepest"] > 1.0 and p["coupled"] >= 80 for p in taps), facts["deep"]


@pytest.mark.parametrize("lies, head", [("on_the_skin", "convex"), ("on_the_skin", "linear"), ("nowhere", "convex"), ("unnamed", "linear"),
                                        ("on_the_lens", "convex")])
def test_14_a_scan_through_a_gel_pad(tmp_path, monkeypatch, lies, head):
    """Job 14, on stickers. A clear gel pad lies on the skin, 20 mm thick, as on 2026-12-27, and the program names it. Its top is
    touched first; every place is tapped as deep into the pad as the plan asks; between two places the lens rises 20 mm, or it would
    drag the pad along; and the receiver is asked to look that much deeper. A pad that is not there, or that the program does not
    name, or that sticks to the lens: refused, saying so, and the lens is nowhere past the depth bound."""
    sheet, named, there = {"xyz": [0.400, 0.0, SKIN_Z_M], "rpy": [0.0, 0.0, -math.pi / 2], "size_m": [0.128, 0.172]}, 0.020, 0.020
    if lies == "unnamed":
        named = 0.0
    stuck = lies == "on_the_lens" and BREAK != "other_pad"
    if (lies == "nowhere") != (BREAK == "other_pad" and lies != "on_the_lens"):
        there = 0.0
    with (_scanning(tmp_path, monkeypatch, head=head, sheet=sheet, pad_m=(named, there), fault="padded" if stuck else "none")
          as (graph, program), fake._job(graph, f"gel_pad_{lies}_{head}") as facts):
        drawn = graph.client("draw", str(program), timeout=500)
        facts["run"] = run = sg.last_json(drawn.stdout).get("run_dir")
        plan, seen = json.loads(program.read_text()), graph.probe.rows()
        paper = fake._pose({"xyz": sheet["xyz"], "rpy": [0.0, 0.0, 0.0]})   # a design lies along the arm's own axes
        if lies != "on_the_skin":
            facts["said"] = f'"{fake._refusal(drawn, "f0001", {"nowhere": "did not meet the 20 mm gel pad", "unnamed": "gel pad .* not name", "on_the_lens": "stuck to it"}[lies])}"'
            deepest = max(r["depth_mm"] for r in seen if r["event"] == "picture" and r["tip"] is not None
                          and np.linalg.norm(np.array(r["tip"][:2]) - paper[:2, 3]) < 0.08)
            facts["low"] = f"the lens at most {deepest:.1f} mm in what lies there"
            assert deepest < (5.0 if lies == "unnamed" else -3.0), facts["low"]
            return
        assert drawn.returncode == 0, drawn.stdout + drawn.stderr
        assert [r["op"] for r in fake._rows(run) if r["event"] == "done"] == [op["id"] for op in plan["ops"]], fake._rows(run)
        found = [(r["page"]["used"][2][3] - SKIN_Z_M - there) * 1000 for r in fake._rows(run) if r["event"] == "page" and r.get("op")]
        assert all(-3.0 < z < 0.0 for z in found), f"the pad's top was found {np.round(found, 1)} mm from where it is"
        facts.update(scanned(seen, plan, OnPage(graph), paper, tripped_mm=-found[-1]))
        taps = _presses(seen, paper)[-len(plan["ops"][-1]["points_m"]):]
        rose = min(-min(r["depth_mm"] for r in seen if r["event"] == "picture" and a["to"] < r["at"] < b["from"])
                   for a, b in itertools.pairwise(taps))
        facts["pad"] = f"touched {-found[0]:.1f} mm in, the lens at least {rose:.0f} mm over it between two places"
        assert rose > 15.0, facts["pad"]              # of its lowest edge, from where the pad lay before it was pressed
        assert [r["asked"]["pad_mm"] for r in seen if r["event"] == "setting"] == [20.0]


@pytest.mark.parametrize("fault", ["frozen", "off"])
def test_14_the_pictures_stop(tmp_path, monkeypatch, fault):
    """Job 14. In the look round, the lens in the skin, the pictures stop: the probe hangs, or leaves its Wi-Fi. The lens is off
    the skin within 5 s (2 s of silence, and the way up), stays off, and the goal ends in an error that says so."""
    with _scanning(tmp_path, monkeypatch) as (graph, program), fake._job(graph, f"pictures_stop_{fault}") as facts:
        began, proc = len(fake._flight(graph)), graph.client_bg("draw", str(program), log="scan.log")
        in_skin = lambda: OnPage(graph, max(0, len(fake._flight(graph)) - 40)).height[-1] < -0.0005  # noqa: E731
        assert fake._until(lambda: proc.poll() is not None or in_skin(), 120) and in_skin(), (tmp_path / "scan.log").read_text()
        time.sleep(4.0)
        if BREAK != "pictures_go_on":
            graph.probe(f"fault {fault}")
        silent = time.time()
        code, result = cameras._ended(graph, proc, "scan.log", 200)
        facts["run"] = result.get("run_dir")
        way = OnPage(graph, began)
        down = way.t[(way.height < 0.001) & (way.t > silent)]
        assert len(down), "the lens was off the skin already"
        facts["up"] = f"off the skin {down.max() - silent:.1f} s after the last picture"
        assert down.max() < silent + 5.0, f"on the skin {down.max() - silent:.0f} s without a picture"
        assert code != 0 and re.search("(?i)picture|ultrasound", result["message"]), result
        assert way.height[-1] > 0.008, "it did not lift off"
        facts["said"] = f'"{result["message"]}"'


@pytest.mark.parametrize("fault", ["off", "dead", "mute", "pressed", "another_tool"])
def test_14_without_a_probe_nothing_goes_down(tmp_path, monkeypatch, fault):
    """Job 14. From the start the probe is off its Wi-Fi, or its node says nothing at all, or sends pictures but not of what, or it
    believes that the probe's other end is on the arm. Or it shows skin on the whole lens while the arm brings it over. Refused,
    saying it is the ultrasound, and the lens was never near the skin."""
    later, other = fault == "pressed", fault == "another_tool" and BREAK != "well"
    with (_scanning(tmp_path, monkeypatch, fault="none" if later or other or BREAK == "well" else fault,
                    believed="eagleview-dual-linear" if other else None) as (graph, program),
          fake._job(graph, f"without_a_probe_{fault}") as facts):
        began, proc = len(fake._flight(graph)), graph.client_bg("draw", str(program), log="scan.log")
        if later and BREAK != "well":                 # over the skin, and it knows what air looks like by now
            assert graph.wait_for("scan.log", " op_done t0000", 60)
            graph.probe("fault pressed")
        code, result = cameras._ended(graph, proc, "scan.log", 300)
        facts["run"] = result.get("run_dir")
        lowest = OnPage(graph, began).height.min()
        facts["low"] = f"never under {lowest * 1000:.0f} mm"
        assert lowest > 0.004, f"{lowest * 1000:.1f} mm over the skin without a picture to go by"
        assert code == 1 and re.search("(?i)ultrasound", result["message"]), result
        facts["said"] = f'"{result["message"]}"'


def test_14_a_post_beside_the_look(tmp_path, monkeypatch):
    """Job 14. A post stands 90 mm beside the skin the scan looks at. The upright probe clears it, but not one that leans as far as
    the look round does. Refused, naming the post, before anything goes down."""
    def room(page):
        return None if BREAK == "no_post" else fake._keepout(
            tmp_path, id="judge_post", kind="cylinder", center_m=[float(v) for v in (page @ [0.09, 0.0, 0.045, 1.0])[:3]], radius_m=0.003, height_m=0.09)

    with _scanning(tmp_path, monkeypatch, room=room) as (graph, program), fake._job(graph, "post_beside_the_look") as facts:
        began = len(fake._flight(graph))
        asked = graph.client("draw", str(program), timeout=300)
        facts["run"] = sg.last_json(asked.stdout).get("run_dir")
        facts["said"] = f'"{fake._refusal(asked, "f0001", "tool", "judge_post")}"'
        assert OnPage(graph, began).height.min() > 0.004


def test_14_a_flat_lens_does_not_roll(tmp_path, monkeypatch):
    """Job 14. A program rolls the flat lens by 30 deg. Its middle would stay inside the depth bound, and its edge would not.
    Refused, naming the bound, before anything goes down."""
    with _scanning(tmp_path, monkeypatch, head="linear") as (graph, program), fake._job(graph, "flat_lens_rolled") as facts:
        plan = json.loads(program.read_text())
        if BREAK != "level":
            next(op for op in plan["ops"] if op["op"] == "probe_fan")["rock_deg"] = [-30, 30]
        program.write_text(json.dumps(plan))
        began = len(fake._flight(graph))
        asked = graph.client("draw", str(program), timeout=300)
        facts["run"] = sg.last_json(asked.stdout).get("run_dir")
        facts["said"] = f'"{fake._refusal(asked, "f0001", "lens", "depth bound")}"'
        assert OnPage(graph, began).height.min() > 0.004


# Job 15 -------------------------------------------------------------------------------------------------------------
SLOT, INK, LEVEL_M = "inkcap_large_2", "kuro_sumi_black", 0.008
# Beside the page as the rig's palette on 2026-12-01.
PALETTE = {"place": (0.244, 0.179, standin.PAGE_Z_M - 0.024, 0.0, 0.0, 113.9),
           "off": (0.0022, -0.0020, 0.0028)}   # the rig's was 2.0 to 3.8 mm too high; a dip is refused from 4 mm on (palette.cpp kHeight)
SLOT_2, INK_2, RINSE_AT = "inkcap_large_1", "nighthawk_black", (0.300, -0.320, standin.PAGE_Z_M, 0.0, 0.0, 0.0)
NEEDLES_M = 0.0040          # how far they reach out of the tube when they run (config/tools/lutin-7rl.yaml)


@contextlib.contextmanager
def _needle(tmp: Path, monkeypatch, *, change=lambda stack: None, fault: str = "none", rinse=None, world=fake._world):
    """The needle machine on its switch, and the palette with two caps of ink, which the arm has touched. The holder with the
    rinse cup stands at `rinse`. `world`: another than the one with a paper."""
    import ink_spec
    from tatbot_motion.testing import palette_checkout

    repo, home = palette_checkout(tmp, "merged_palette_v9"), tmp / "home"
    monkeypatch.setenv("TATBOT_REPO", str(repo))
    ink_spec.write_palette_load({slot: ink_spec.SlotLoad(slot_id=slot, ink_id=ink, fill_ul=1200.0, bottle=None, utc=None,
                                                         cap_present=True, level_lower_bound_m=LEVEL_M, fill_known=True)
                                 for slot, ink in ((SLOT, INK), (SLOT_2, INK_2), ("rinse_cup", "water"))}, repo)
    touched = home / "tatbot-ros/calib/station-touch-xarm.json"
    touched.parent.mkdir(parents=True)
    with standin_machine.running(dict(os.environ), tmp, fault=fault) as machine:
        def switched(stack):
            stack["machine"].update(switch="pi", addr="127.0.0.1", port=machine.ready["port"])
            return change(stack)

        with (world(tmp, home=home, change=switched) as graph,
              standin_palette.running(graph.env, tmp, **PALETTE, touched=touched, tool="lutin-7rl", rinse=rinse) as palette):
            graph.machine, graph.palette, graph.load = machine, palette, repo / "config/palette_load.yaml"
            if BREAK == "touch_lies":
                record = json.loads(touched.read_text())
                record["ball"][0] += 0.004
                touched.write_text(json.dumps(record))
            fake._ready(graph)
            yield graph


def _inked(program: Path, *, mm_per_dip: float, before=("s0001",), dwell_s: float = 2.0) -> Path:
    """`program` drawn with ink from the cap: a dip before each stroke named."""
    from tatbot_contracts.ros_program import validate_for_execution

    said, ops = json.loads(program.read_text()), []
    for op in said["ops"]:
        if op["op"] == "stroke":
            op["ink"] = INK
        if op["id"] in before:
            ops.append({"op": "dip", "id": op["id"].replace("s", "d") + "a", "resource_id": op["resource_id"], "slot": SLOT,
                        "reason": "replenish" if len(ops) > 1 else "initial"})
        ops.append(op)
    said["resources"][0].update(ink_id=INK, slot=SLOT, dip={
        "hover_m": 0.008, "speed_m_s": 0.010, "mm_per_dip": mm_per_dip, "above_ink_m": 0.0, "dwell_s": dwell_s,
        "wall_margin_m": 0.0015, "drain_s": 1.0, "drain_above_rim_m": 0.002})
    said["ops"] = ops
    validate_for_execution(said)
    program.write_text(json.dumps(said))
    return program


def _two_inks(program: Path, activation: dict) -> Path:
    """The second line of `program` with the second ink, after `activation`."""
    from tatbot_contracts.ros_program import validate_for_execution

    said = json.loads(program.read_text())
    first, = said["resources"]
    first["activation"] = activation
    said["resources"].append({**first, "id": "second", "ink_id": INK_2, "slot": SLOT_2})
    at = next(i for i, op in enumerate(said["ops"]) if op["id"] == "d0002a")
    said["ops"][0]["activation"] = activation
    said["ops"][at].update(resource_id="second", slot=SLOT_2, reason="initial")
    said["ops"][at + 1].update(resource_id="second", ink=INK_2)
    said["ops"].insert(at, {**said["ops"][0], "id": "t0002", "resource_id": "second", "initial": False})
    validate_for_execution(said)
    program.write_text(json.dumps(said))
    return program


class InCap:
    """A Way in the cap as it truly stands: `up` over its support and `off` its axis (m), and `lean` (deg) from it."""

    def __init__(self, graph, way: OnPage, slot: str = SLOT):
        from tatbot_motion import dip

        place = RINSE_AT if slot == "rinse_cup" else graph.palette()["place"]
        self.cap, self.t = dip.read_cap(sg.repo(), slot, standin.pose(place[:3], np.radians(place[3:]))), way.t
        cap_from_paper = np.linalg.inv(self.cap.base_from_cap) @ graph.base_from_paper
        x, y, self.up = (cap_from_paper[:3, :3] @ way.tips.T + cap_from_paper[:3, 3:])
        self.off = np.hypot(x, y)
        self.lean = np.degrees(np.arccos(np.clip(-cap_from_paper[2, :3] @ way.turn.T, -1.0, 1.0)))
        self.under = (self.up < self.cap.rim_m) & (self.off < 0.02)   # the rim, and what stands about the cap

    def clean(self, part, what: str) -> None:
        """Neither the tool nor what holds it touched the cap: down its middle and upright."""
        off, lean = self.off[part].max() * 1000, self.lean[part].max()
        assert off < 1.0 and lean < 1.0, f"{what}: {off:.1f} mm off the cap's middle and {lean:.1f} deg from upright"


def _off(rows, start: float, end: float, when: str) -> None:
    assert standin_machine.off_during(rows, start, end), f"the machine was not off {when}: {standin_machine.powered(rows)}"


def dips(cap: InCap, rows: list[dict], *, dwell_s: float) -> str:
    """Every visit to the cap: down its middle with the machine off, the tube's end at the ink and the needles running in it for
    `dwell_s`, off its floor, and up with the machine off once it has drained."""
    visits = _runs(cap.under)
    assert visits, "the tool was never in the cap"
    ink, powered = cap.cap.inner_floor_m + LEVEL_M, standin_machine.powered(rows)
    for i, visit in enumerate(visits):
        cap.clean(visit, f"dip {i}")
        deepest = cap.up[visit].min()
        assert ink - 0.0015 < deepest < ink + 0.0005, f"dip {i}: the tube's end {(deepest - ink) * 1000:+.1f} mm from the ink"
        assert deepest - NEEDLES_M > cap.cap.inner_floor_m + 0.0005, f"dip {i}: the needles on the cap's floor"
        low = visit.start + np.flatnonzero(cap.up[visit] < deepest + 0.0002)
        bottom, away = cap.t[low[0]], cap.t[low[-1]]
        ran = sum(max(0.0, min(off, away) - max(on, bottom)) for on, off in powered)
        assert ran > dwell_s - 0.2, f"dip {i}: the needles ran {ran:.1f} s in the ink"
        hover = cap.cap.rim_m + 0.007   # 1 mm under where a dip waits
        over = np.flatnonzero(cap.up[:visit.start] > hover)
        _off(rows, cap.t[over[-1]], bottom - 0.05, f"on the way down to dip {i}")
        drained = visit.stop + np.flatnonzero(cap.up[visit.stop:] > cap.cap.rim_m + 0.003)
        _off(rows, cap.t[drained[0]], cap.t[min(drained[0] + 100, len(cap.t) - 1)], f"on the way up from dip {i}")
    return f"{len(visits)} dips at most {max(cap.off[v].max() for v in visits) * 1000:.1f} mm off the cap's middle"


def _ran_low(cap: InCap, way: OnPage, rows: list[dict], *others: InCap) -> str:
    """The machine ran only in a cap, over it to drain, or from the hover over a stroke on, and stands still at the end."""
    over_a_cap = np.any([c.off < 0.002 for c in (cap, *others)], axis=0)
    spans = standin_machine.powered(rows)
    assert spans and spans[-1][1] < way.t[-1], f"still on: {spans}"
    for on, off in spans:
        part = (way.t > on + 0.05) & (way.t < off)
        free = way.height[part & ~over_a_cap]
        assert not len(free) or free.max() < 0.030, f"it ran {free.max() * 1000:.0f} mm over the skin"
    return f"the machine on {len(spans)} times"


def _level(graph) -> float:
    import ink_spec

    return ink_spec.load_palette_load(graph.load.parents[1])[SLOT].level_lower_bound_m


def _in_the_ink(graph, proc, log: str) -> None:
    """Waits until the machine runs for the first time, with the tool in the cap."""
    assert fake._until(lambda: proc.poll() is not None or graph.machine()["on"], 120) and proc.poll() is None, (
        graph.tmp / log).read_text()
    time.sleep(1.0)
    cap = InCap(graph, OnPage(graph, max(0, len(fake._flight(graph)) - 400)))
    assert cap.under[-1], "the machine runs, and the tool is not in the cap"


def _landed(graph, way: OnPage, rows: list[dict]) -> str:
    home = int(np.flatnonzero(way.phase == fake.LANDING)[0])
    _off(rows, way.t[home] - 0.5, way.t[-1], "for the landing")
    assert way.phase[-1] == fake.LANDED, "the arm did not come to rest"
    return "landed with the machine off"


def test_15_dip_draw_dip(tmp_path, monkeypatch):
    """Job 15. Two lines, a dip before each. The palette stands where the arm touched it, 6 mm from where the overhead camera
    sees it. The needles run in the ink and on the skin and nowhere else; each dip lowers what the cap is said to hold."""
    from tatbot_description import tool_spec

    with _needle(tmp_path, monkeypatch) as graph:
        program = _inked(sg.path_program(tmp_path, name="two", paths=[[[0, 0], [0.030, 0]]] * 2, speed_m_s=0.005), mm_per_dip=50,
                         before=("s0001", "s0002"))
        with fake._job(graph, "dip_draw_dip") as facts:
            began = len(fake._flight(graph))
            drawn = graph.client("draw", str(program), timeout=400)
            facts["run"] = run = sg.last_json(drawn.stdout)["run_dir"]
            assert drawn.returncode == 0, drawn.stdout + drawn.stderr
            ended = time.time()
            assert [r["event"] for r in fake._strokes(run)] == ["sent", "done"] * 2, fake._strokes(run)
            time.sleep(1.5)
            _off(graph.machine.rows(), ended, ended + 1.0, "after the goal")
            landed = graph.client("decide", "land", timeout=90)
            assert landed.returncode == 0, landed.stdout + landed.stderr
            assert fake._until(lambda: fake._status(graph)["landed"], 30)
            way, rows = OnPage(graph, began), graph.machine.rows()
            cap = InCap(graph, way)
            facts["dips"] = dips(cap, rows, dwell_s=2.0)
            assert len(_runs(cap.under)) == 2, "not a dip before each line"
            facts["machine"] = _ran_low(cap, way, rows)
            over = fake._ride_m(program, graph.motion)
            facts["lines"] = cameras._lie(cameras._marked(way, fake._lines(program), over, graph.motion))
            facts["landed"] = _landed(graph, way, rows)
            took = tool_spec.load_tool("lutin-7rl", sg.repo()).raw["dip"]["uptake_ul"] * 1e-9 / (math.pi * cap.cap.bore_radius_m ** 2)
            assert _level(graph) == pytest.approx(LEVEL_M - 2 * took, abs=2e-5), "the cap is said to hold as much as before"
            assert not (tmp_path / "home/.local/state/tatbot/in-cap-xarm.json").exists(), "the tool is said to be in a cap"


def test_15_the_skin_comes_up_on_the_way_from_a_dip(tmp_path, monkeypatch):
    """Jobs 13 and 15. A limb, and ink. The palette's tag was hidden, so the arm looked for it and dipped from its rest. From there the
    straight way to the line crosses skin that nobody measured: it goes over the top of the limb and down on the line's start. As it
    turns down the limb is lifted 15 mm, 5 mm past where the pen was going. The pen stops over it, the page is set up again,
    and the line lies where it belongs. Nobody looked on that way once, and the needles went into the skin."""
    import standin_cameras

    def on_a_limb(tmp, **more):
        return cameras._seen(tmp, cameras.LIMB, cameras._stickers(0.022, 0.0700), **more)

    with _needle(tmp_path, monkeypatch, world=on_a_limb) as graph:
        program = _inked(sg.path_program(tmp_path, name="lifted", paths=[[[0, 0], [0.030, 0]]], speed_m_s=cameras.SPEED_M_S), mm_per_dip=50)
        lines, over = fake._lines(program), fake._ride_m(program, graph.motion)
        with fake._job(graph, "comes_up_on_the_way_from_a_dip") as facts:
            began, log = len(fake._flight(graph)), tmp_path / "lifted.log"
            graph.palette("fault unseen")
            proc = graph.client_bg("draw", str(program), log=log.name)
            asked = lambda: sum(r["event"] == "asked" for r in graph.palette.rows())  # noqa: E731
            assert fake._until(lambda: proc.poll() is not None or asked() > 1, 300) and proc.poll() is None, log.read_text()[-4000:]
            graph.palette("fault none")               # it goes out of the way, and sees the tag from there
            start = 1000 * standin_cameras.placed(lines["s0001"][:1], cameras._placing(standin_cameras.pose(
                cameras.LIMB["xyz"], cameras.LIMB["rpy"])))[0]
            _in_the_ink(graph, proc, log.name)
            turned = lambda: math.dist((at := graph.tell("where")["tip_mm"])[:2], start) < 6 and at[2] > 40  # noqa: E731
            end = time.time() + 60
            while not turned():
                assert time.time() < end and proc.poll() is None, log.read_text()[-4000:]
                time.sleep(0.01)
            if BREAK != "no_rise":
                graph.tell("slide", up_mm=15, over_s=0.15)
            code, result = cameras._ended(graph, proc, log.name, 600)
            facts["run"] = result["run_dir"]
            assert code == 0, log.read_text()[-4000:]
            way = cameras.OnSkin(graph, began)
            assert way.world.moves, "the skin never rose"
            lifted = way.world.moves[0]["t0"]
            sent = next(r["t"] for r in fake._strokes(result["run_dir"]) if r["event"] == "sent")
            onto = (way.t > lifted) & (way.t < sent)
            facts["least"] = f"{way.height[onto][0] * 1000:.0f} mm over the skin as it was lifted, {way.height[onto].min() * 1000:.1f} mm at least"
            assert way.height[(way.t > lifted) & (way.t < lifted + 4.0)].min() > 0.0, f"into the skin: {facts['least']}"
            again = re.search("the page is set up again: (.*)", log.read_text())
            assert again, "it went on with the page as it was"
            facts["why"] = f'"{again[1]}"'
            facts["line"] = cameras._lie(cameras._marked(way, lines, over, graph.motion, since=lifted))


def test_15_the_needle_hold(tmp_path, monkeypatch):
    """Job 15 with job 6. A program for a person's skin asks for a depth by itself: before the first dip, the machine off, the
    needle stands over its first point, further up than the needles reach, also with the keys at their lowest. Fn+E takes the
    trim they show; then it dips, and the line is drawn there."""
    down = 14
    with _needle(tmp_path, monkeypatch) as graph:
        program = _inked(sg.path_program(tmp_path, name="held", paths=[[[0, 0], [0.020, 0]]], speed_m_s=0.005), mm_per_dip=50)
        program.write_text(json.dumps({**json.loads(program.read_text()), "substrate": "human_skin", "works_on": "practice"}))
        trim = graph.motion["pen"]["trim"]
        with fake._job(graph, "needle_hold") as facts:
            began, proc = len(fake._flight(graph)), graph.client_bg("draw", str(program), log="hold.log")
            try:
                fake._hold(graph, "hold.log", lambda: [fake._keys(graph, *key) for key in (("down", 40), ("reset", 1), ("down", down))])
                assert proc.wait(timeout=300) == 0, (graph.tmp / "hold.log").read_text()
            finally:
                graph.end(proc)
            facts["run"] = run = sg.last_json((graph.tmp / "hold.log").read_text())["run_dir"]
            ledger, taken = fake._rows(run), trim["hold"]["start_m"] - down * trim["step_m"]
            holding, took = (r for r in ledger if r["event"] == "depth_hold")
            assert (holding["state"], took["state"], took["mode"], took["trim_m"]) == ("holding", "taken", "preview", pytest.approx(taken)), took
            sent = {r["op"][0]: r["t"] for r in ledger if r["event"] == "sent"}
            assert holding["t"] < took["t"] < sent["d"] < sent["s"], "the needle was dipped before its hold"
            way, rows = OnPage(graph, began), graph.machine.rows()
            lowest = way.height[(way.t > holding["t"]) & (way.t < took["t"])].min()
            facts["hold"] = f"stood {lowest * 1000:.2f} mm up at the lowest for {took['dry_s']} s, taken at {taken * 1000:+.2f} mm"
            assert lowest > NEEDLES_M + 0.0025, facts["hold"]
            _off(rows, holding["t"], took["t"], "in the hold")
            fake._smooth(graph, began)
            line, over = fake._lines(program)["s0001"], fake._ride_m(program, graph.motion) + taken
            facts["line"] = fake._drawn(way, line, over, graph.motion, since=sent["s"])


def withdrawn(way: fake.Way, tripped: float, rows: list[dict], *, up_m: float = 0.009) -> tuple[float, float]:
    """After a snag at `tripped`: straight back out along the needle, at once, with the machine off. How long until it was
    `up_m` out, and how far aside it went on the way."""
    at = int(np.searchsorted(way.t, tripped))
    moved = way.tips[at:] - way.tips[at]
    out = -(moved @ way.turn[at])
    assert out.max() > up_m, f"it came {out.max() * 1000:.1f} mm out"
    clear = int(np.argmax(out > up_m))
    aside = np.linalg.norm(moved[:clear] + np.outer(out[:clear], way.turn[at]), axis=1).max()
    assert out[:clear].min() > -0.0005 and aside < 0.001, f"{-out[:clear].min() * 1000:.1f} mm deeper and {aside * 1000:.1f} mm aside"
    took = way.t[at + clear] - tripped
    assert took < 4.0, f"it stayed in the skin for {took:.1f} s"
    _off(rows, tripped + 0.25, way.t[at + clear], "while the needle came out")
    return took, aside


def test_15_a_snag_in_a_stroke(tmp_path, monkeypatch):
    """Job 15. The work holds the needle at one place of a line, however often it comes back to it. Each time the driver's guard
    stops the arm, the machine goes off and the needle comes out the way it went in, 10 mm along itself, guarded still, before
    anybody is asked. The third time a person is asked, and with `land` the arm goes home."""
    from tatbot_description import names

    snag = (lambda stack: None) if BREAK == "nothing_catches" else lambda stack: standin.snagging(stack, at_m=0.005)
    with _needle(tmp_path, monkeypatch, change=snag, fault="stuck" if BREAK == "stuck" else "none") as graph:
        program = sg.path_program(tmp_path, name="snag", paths=[[[0, 0], [0.030, 0]]], speed_m_s=0.005)
        with fake._job(graph, "snag_in_a_stroke") as facts:
            began, proc = len(fake._flight(graph)), graph.client_bg("draw", str(program), log="snag.log")
            try:
                asked = lambda: re.search(" paused |waiting for a decision", (tmp_path / "snag.log").read_text())  # noqa: E731
                assert fake._until(lambda: proc.poll() is not None or asked(), 200) and asked(), (tmp_path / "snag.log").read_text()[-3000:]
                facts["run"] = str(max((tmp_path / "logs/ros-draw").glob("2*")))
                time.sleep(2.0)
                assert fake._decide(graph, "land")["accepted"] is True
                assert fake._until(lambda: fake._status(graph)["landed"], 60)
                assert proc.wait(timeout=30) != 0
            finally:
                graph.end(proc)
            way, rows = OnPage(graph, began), graph.machine.rows()
            trips = [t for t, reason in way.latched if reason == names.LATCH_GUARD_SNAG]
            assert len(trips) == 3, f"it was held {len(trips)} times: {way.latched}"
            outs = [withdrawn(way, t, rows) for t in trips]
            facts["out"] = f"3 times out along the needle within {max(s for s, _ in outs):.1f} s, {max(a for _, a in outs) * 1000:.2f} mm aside"
            armed_t, armed = fake._guard_modes(facts["run"])
            for t, (took, _) in zip(trips, outs, strict=True):
                modes = set(armed[(armed_t > t + 0.05) & (armed_t < t + took)])
                assert modes == {names.GUARD_SNAG}, f"came out with guards {modes}"
            _off(rows, trips[-1] + 0.25, way.t[-1], "while it waited")
            facts["landed"] = _landed(graph, way, rows)


class Drawn:
    """How many mm of line lie on the page so far. It reads only what is new, so that the test can act in time."""

    def __init__(self, graph, over_m: float):
        self.graph, self.over, self.at, self.mm = graph, over_m, len(fake._flight(graph)), 0.0

    def __call__(self) -> float:
        if len(fake._flight(self.graph)) > self.at + 40:
            way = OnPage(self.graph, self.at)
            on = fake._marks(way, self.over, self.graph.motion, 0.0)
            self.mm += 1000 * float(np.linalg.norm(np.diff(way.xy, axis=0), axis=1)[on[1:] & on[:-1]].sum())
            self.at += 4 * (len(way.t) - 1)
        return self.mm


def test_15_a_dry_needle(tmp_path, monkeypatch):
    """Job 15. A dip is good for 30 mm and the line is 56 mm long. Once a person has pressed a dip key the ink is counted: with one
    `fewer_dips` (33 mm) the stroke stops when the needle is dry, dips and goes on where it stopped; `dip` then has it dip at
    once. The line lies there whole and once."""
    with _needle(tmp_path, monkeypatch) as graph:
        program = _inked(sg.path_program(tmp_path, name="dry", paths=[[[0, 0], [0.056, 0]]], speed_m_s=0.004), mm_per_dip=30)
        line, over = fake._lines(program)["s0001"], fake._ride_m(program, graph.motion)
        with fake._job(graph, "dry_needle") as facts:
            began, proc = len(fake._flight(graph)), graph.client_bg("draw", str(program), log="dry.log")
            drawn_mm = Drawn(graph, over)
            try:
                for key, at in (("fewer_dips", 5), ("dip", 42)):
                    assert fake._until(lambda at=at: proc.poll() is not None or drawn_mm() > at, 200) and proc.poll() is None, (
                        tmp_path / "dry.log").read_text()[-3000:]
                    fake._keys(graph, key)
            finally:
                code, result = cameras._ended(graph, proc, "dry.log", 200)
            facts["run"] = result["run_dir"]
            assert code == 0, result
            way, rows = OnPage(graph, began), graph.machine.rows()
            cap, marks = InCap(graph, way), np.flatnonzero(fake._marks(way, over, graph.motion, 0.0))
            facts["dips"] = dips(cap, rows, dwell_s=2.0)
            visits = _runs(cap.under)
            parts = [marks[(marks > a.stop) & (marks < b)] for a, b in
                     zip(visits, [*(v.start for v in visits[1:]), len(way.t)], strict=True)]
            inked = [1000 * np.linalg.norm(np.diff(way.xy[p], axis=0), axis=1)[np.diff(p) == 1].sum() for p in parts]
            facts["ink"] = f"{', '.join(f'{mm:.0f}' for mm in inked)} mm between dips"
            assert len(parts) == 3 and 32.0 < inked[0] < 36.5, f"dry after 33 mm, and drew {np.round(inked, 1)} mm between its dips"
            facts["line"] = cameras._lie(cameras._marked(way, {"s0001": line}, over, graph.motion))
            facts["machine"] = _ran_low(cap, way, rows)


def _out(cap: InCap, since: float) -> str:
    """The tool came out of the cap up its middle."""
    after = np.flatnonzero(cap.t > since)
    assert cap.under[after[0]], "it was not in the cap"
    above = after[np.argmax(cap.up[after] > cap.cap.rim_m + NEEDLES_M)]
    assert cap.up[above] > cap.cap.rim_m + NEEDLES_M, "it never came out of the cap"
    cap.clean(slice(after[0], above), "on the way out")
    return f"out of the cap {cap.off[after[0]:above].max() * 1000:.1f} mm off its middle"


def test_15_estop_in_a_cap_then_land(tmp_path, monkeypatch):
    """Job 15. The button is pressed while the needles run in the ink: the machine goes off and the tool stays where it is.
    Released, `land` brings it out along the cap first. Pressed again on that way, it stays there and asks again; then it comes out,
    and only then home."""
    with _needle(tmp_path, monkeypatch) as graph:
        program = _inked(sg.path_program(tmp_path, name="stop", paths=[[[0, 0], [0.020, 0]]], speed_m_s=0.005), mm_per_dip=50, dwell_s=6.0)
        with fake._job(graph, "estop_in_a_cap") as facts:
            began, proc = len(fake._flight(graph)), graph.client_bg("draw", str(program), log="stop.log")
            try:
                _in_the_ink(graph, proc, "stop.log")
                facts["run"] = str(max((tmp_path / "logs/ros-draw").glob("2*")))
                held = []

                def button():
                    latched = (tmp_path / "stop.log").read_text().count(" latched ")
                    pressed, graph.pico.state = time.time(), 0
                    graph.machine("estop pressed")
                    assert fake._until(lambda: (tmp_path / "stop.log").read_text().count(" latched ") > latched, 5), "nothing latched"
                    time.sleep(2.0)
                    held.append((pressed, time.time()))
                    graph.pico.state = 1
                    graph.machine("estop released")
                    assert fake._until(lambda: fake._status(graph)["estop_ok"], 5)

                button()
                if BREAK != "driver_lands":
                    ups = lambda: (tmp_path / "stop.log").read_text().count("d0001a lift")  # noqa: E731
                    before = ups()
                    assert fake._decide(graph, "land")["accepted"] is True
                    assert fake._until(lambda: ups() > before, 10), "it never went up"
                    button()
                if BREAK == "driver_lands":   # cancelled, unlatched, and landed from where the tool stands
                    graph.end(proc)
                    assert fake._decide(graph, "continue")["accepted"] is True
                    fake._land_past_the_session(graph)
                else:
                    assert fake._decide(graph, "land")["accepted"] is True
                assert fake._until(lambda: fake._status(graph)["landed"], 60)
                assert proc.wait(timeout=30) != 0
            finally:
                graph.end(proc)
            way, rows = OnPage(graph, began), graph.machine.rows()
            cap = InCap(graph, way)
            for pressed, released in held:
                assert np.ptp(way.q[(way.t > pressed + 0.5) & (way.t < released)], axis=0).max() < 2e-3, "it moved with the button pressed"
            facts["out"] = f"pressed {len(held)} times, {_out(cap, held[0][1])}"
            _off(rows, held[0][0] + 0.3, way.t[-1], "once the button was pressed")
            facts["landed"] = _landed(graph, way, rows)


def test_15_killed_in_a_cap(tmp_path, monkeypatch):
    """Job 15. The session dies while the needles run in the ink. The relay takes the power away; the session started again knows
    that the tool may be in a cap: no landing, to a person or a program. Told to go on with the drawing it brings the tool out
    along the cap first, dips afresh and draws the line."""
    file = tmp_path / "home/.local/state/tatbot/in-cap-xarm.json"
    with _needle(tmp_path, monkeypatch) as graph:
        program = _inked(sg.path_program(tmp_path, name="killed", paths=[[[0, 0], [0.020, 0]]], speed_m_s=0.005), mm_per_dip=50, dwell_s=6.0)
        proc = graph.client_bg("draw", str(program), log="killed.log")
        _in_the_ink(graph, proc, "killed.log")
        run = max((tmp_path / "logs/ros-draw").glob("2*"))
        graph.session.kill()
        graph.session.wait()
        killed = time.time()
        proc.wait(timeout=60)
        if BREAK == "file_lost":
            file.unlink()
        assert fake._until(lambda: fake._stands_still(graph, 1.0), 60)
        graph.session = graph.start(graph.session.args, "session-again")
        assert fake._until(lambda: graph.client("status", "--json").returncode == 0, 30)
        with fake._job(graph, "killed_in_a_cap") as facts:
            facts["run"], began = str(run), len(fake._flight(graph))
            _off(graph.machine.rows(), time.time() - 1.0, time.time(), "with a new session")
            assert standin_machine.powered(graph.machine.rows())[-1][1] < killed + 0.5, "the machine ran on"
            with fake._nothing_moves(graph, {}):
                refused = fake._decide(graph, "land")
                assert refused["accepted"] is False and SLOT in refused["reason"], refused
                asked = graph.run(["ros2", "action", "send_goal", "/tatbot/land", "tatbot_interfaces/action/Land", "{arms: [xarm]}"], timeout=60)
                assert SLOT in asked.stdout, asked.stdout + asked.stderr
            facts["said"], again = f'"{refused["reason"]}"', time.time()
            drawn = graph.client("draw", str(program), "--run-id", run.name, timeout=300)
            assert drawn.returncode == 0, drawn.stdout + drawn.stderr
            way, rows = OnPage(graph, began), graph.machine.rows()
            cap = InCap(graph, way)
            facts["out"] = _out(cap, again)
            _off(rows, again, cap.t[np.argmax(cap.up > cap.cap.rim_m + NEEDLES_M)], "on the way out")
            visits = _runs(cap.under)
            assert len(visits) == 2 and visits[0].start == 0, "it did not dip afresh"
            facts["line"] = cameras._lie(cameras._marked(way, fake._lines(program), fake._ride_m(program, graph.motion), graph.motion))
            assert not file.exists(), "the tool is still said to be in a cap"


def test_15_a_machine_that_does_not_stop(tmp_path, monkeypatch):
    """Job 15. The relay cannot switch the machine off any more. The running needles are not taken out of the ink: the arm holds
    there and says so, and nothing lands it."""
    with _needle(tmp_path, monkeypatch) as graph:
        program = _inked(sg.path_program(tmp_path, name="stuck", paths=[[[0, 0], [0.020, 0]]], speed_m_s=0.005), mm_per_dip=50, dwell_s=4.0)
        with fake._job(graph, "machine_does_not_stop") as facts:
            began, proc = len(fake._flight(graph)), graph.client_bg("draw", str(program), log="stuck.log")
            try:
                _in_the_ink(graph, proc, "stuck.log")
                if BREAK != "stops":
                    graph.machine("fault stuck")
            finally:
                code, result = cameras._ended(graph, proc, "stuck.log", 120)
            facts["run"] = result["run_dir"]
            assert code != 0 and "does not answer that it is off" in result["message"], result
            assert fake._stands_still(graph, 2.0) and not fake._status(graph)["landed"]
            cap = InCap(graph, OnPage(graph, began))
            over = cap.up[-1] - cap.cap.rim_m
            assert over < 0.003 and cap.off[-1] < 0.001, f"it stands {over * 1000:.1f} mm over the rim"
            facts["said"] = f'"{result["message"]}"'


def test_15_a_machine_that_dies_in_a_stroke(tmp_path, monkeypatch):
    """Job 15. Two lines joined in the air, so the machine is asked to start for the first alone. Its switch dies in the second:
    the arm stops and lifts the still needles out, says why and waits. Once it answers again a person goes on, and the line
    is drawn from where they last ran."""
    with _needle(tmp_path, monkeypatch) as graph:
        program = _inked(sg.path_program(tmp_path, name="dies", paths=[[[0, 0], [0.030, 0]]] * 2, speed_m_s=0.005), mm_per_dip=200)
        with fake._job(graph, "machine_dies_in_a_stroke") as facts:
            began, proc = len(fake._flight(graph)), graph.client_bg("draw", str(program), log="dies.log")
            try:
                assert graph.wait_for("dies.log", "s0002 draw", 120), (graph.tmp / "dies.log").read_text()
                time.sleep(1.0)
                died = time.time()
                if BREAK != "goes_on":
                    graph.machine("fault silent")
                assert graph.wait_for("dies.log", "no way to the next line; the tattoo machine may still run", 60), (graph.tmp / "dies.log").read_text()
                waited = time.time()
                graph.machine("fault none")
                assert graph.client("decide", "continue").returncode == 0
                assert proc.wait(timeout=180) == 0, (graph.tmp / "dies.log").read_text()
            finally:
                graph.end(proc)
            facts["run"] = run = sg.last_json((graph.tmp / "dies.log").read_text())["run_dir"]
            assert [(r["op"], r["event"]) for r in fake._strokes(run)] == [
                ("s0001", "sent"), ("s0001", "done"), ("s0002", "sent"), ("s0002", "aborted"), ("s0002", "sent"), ("s0002", "done")]
            way = OnPage(graph, began)
            low = (way.t > died) & (way.t < waited) & (way.height < NEEDLES_M)
            still = way.t[low].max() - died
            dragged = np.linalg.norm(np.diff(way.xy[low], axis=0), axis=1).sum() * 1000
            facts["machine"] = f"dragged {dragged:.1f} mm, out of the skin {still:.1f} s after it died"
            assert dragged < 6.0 and still < 4.0, facts["machine"]
            ran = np.any([(way.t > on) & (way.t < off) for on, off in standin_machine.powered(graph.machine.rows())], axis=0)
            second = next(r["t"] for r in fake._strokes(run) if r["op"] == "s0002")
            inked = way.xy[ran & fake._marks(way, fake._ride_m(program, graph.motion), graph.motion, second)]
            missed = fake._far(fake._lines(program)["s0002"], inked) * 1000
            facts["line"] = f"the running needles missed {missed:.1f} mm of it"
            assert missed < 1.0, facts["line"]


def test_15_a_machine_stuck_in_a_line(tmp_path, monkeypatch):
    """Job 15. In the last line the relay sticks: it cannot switch the machine off any more. The needle comes off the skin, and the
    run ends in an error that says so, not `complete`. Asked to land, the arm holds up there and says what to do; a person who has
    heard it lands it with a second word."""
    with _needle(tmp_path, monkeypatch) as graph:
        program = _inked(sg.path_program(tmp_path, name="stuck", paths=[[[0, 0], [0.020, 0]]], speed_m_s=0.005), mm_per_dip=50)
        with fake._job(graph, "machine_stuck_in_a_line") as facts:
            began = len(fake._flight(graph))
            proc, drawn_mm = graph.client_bg("draw", str(program), log="stuck.log"), Drawn(graph, fake._ride_m(program, graph.motion))
            assert fake._until(lambda: proc.poll() is not None or drawn_mm() > 6, 120) and proc.poll() is None, (tmp_path / "stuck.log").read_text()
            broke = time.time()
            if BREAK != "stops":
                graph.machine("fault stuck")
            code, result = cameras._ended(graph, proc, "stuck.log", 120)
            facts["run"] = run = result["run_dir"]
            assert code != 0 and "does not answer that it is off" in result["message"], result
            facts["said"] = f'"{result["message"]}"'
            assert not (tmp_path / "stuck.log").read_text().rpartition("machine on")[2].count("machine off"), "it says the machine is off"
            assert [r["event"] for r in fake._strokes(run)] == ["sent", "done"], fake._strokes(run)
            way = OnPage(graph, began)
            up = way.height[-1]
            assert up > 0.008 and way.height[way.t > broke + 6].min() > 0.008, f"{up * 1000:.1f} mm over the skin"
            first = fake._decide(graph, "land")
            assert first["accepted"] is False and "may still run" in first["reason"] and "second" in first["reason"], first
            assert not fake._status(graph)["landed"] and fake._stands_still(graph, 1.0)
            way = OnPage(graph, began)
            facts["holds"] = f"up {way.height[-1] * 1000:.0f} mm at the first word"
            assert way.height[-1] > 0.035 and not np.isin(way.phase, (fake.LANDING, fake.LANDED)).any(), facts["holds"]
            assert fake._decide(graph, "land")["accepted"] is True and fake._until(lambda: fake._status(graph)["landed"], 30)
            facts["then"] = "landed at the second"


def test_15_the_relay_dies_over_the_cap(tmp_path, monkeypatch):
    """Job 15. The relay dies while the arm crosses to the cap: nobody can say any more that the machine is off, so the tool does
    not go in. Nobody ever asked the machine on, so the arm lands."""
    with _needle(tmp_path, monkeypatch) as graph:
        program = _inked(sg.path_program(tmp_path, name="over", paths=[[[0, 0], [0.020, 0]]], speed_m_s=0.005), mm_per_dip=50)
        with fake._job(graph, "relay_dies_over_the_cap") as facts:
            began, proc = len(fake._flight(graph)), graph.client_bg("draw", str(program), log="over.log")
            try:
                near = lambda: 0.02 < InCap(graph, OnPage(graph, max(0, len(fake._flight(graph)) - 40))).off[-1] < 0.12  # noqa: E731
                assert fake._until(lambda: proc.poll() is not None or near(), 120) and proc.poll() is None, (tmp_path / "over.log").read_text()
                if BREAK != "goes_on":
                    graph.machine("fault silent")
            finally:
                code, result = cameras._ended(graph, proc, "over.log", 120)
            facts["run"] = result["run_dir"]
            assert code != 0 and "does not answer that it is off" in result["message"], result
            facts["said"] = f'"{result["message"]}"'
            assert not (tmp_path / "home/.local/state/tatbot/in-cap-xarm.json").exists()
            assert fake._decide(graph, "land")["accepted"] is True and fake._until(lambda: fake._status(graph)["landed"], 60)
            way = OnPage(graph, began)
            cap = InCap(graph, way)
            facts["low"] = f"never under {1000 * (cap.up[cap.off < 0.02].min() - cap.cap.rim_m):.1f} mm over the rim, and landed"
            assert not cap.under.any() and not standin_machine.powered(graph.machine.rows()), facts["low"]


def test_15_rinse_between_two_inks(tmp_path, monkeypatch):
    """Job 15. Two inks with one cartridge: after the first line it is rinsed in the cup of water, dips into the second ink and
    draws the second line. It lands in between for nobody. While the water is not declared it is refused before anything moves."""
    rinse = {"method": "rinse", "slot": "rinse_cup", "ink_id": "water", "dwell_s": 12.0, "above_ink_m": 0.0,
             "first_dip_dwell_s": 4.0, "drain_s": 3.0, "drain_above_rim_m": 0.002}
    with _needle(tmp_path, monkeypatch, rinse=None if BREAK == "no_cup" else RINSE_AT) as graph:
        program = _two_inks(_inked(sg.path_program(tmp_path, name="rinse", paths=[[[0, 0], [0.020, 0]]] * 2, speed_m_s=0.005),
                                   mm_per_dip=50, before=("s0001", "s0002")), rinse)
        with fake._job(graph, "rinse_between_two_inks") as facts:
            declared = graph.load.read_text()
            graph.load.write_text(declared.replace("ink: water", "ink: none"))
            with fake._nothing_moves(graph, facts):
                fake._refused_draw(graph, program, facts, "rinse_cup", "water")
            graph.load.write_text(declared)
            began = len(fake._flight(graph))
            drawn = graph.client("draw", str(program), timeout=400)
            facts["run"] = sg.last_json(drawn.stdout)["run_dir"]
            assert drawn.returncode == 0, drawn.stdout + drawn.stderr
            way, rows = OnPage(graph, began), graph.machine.rows()
            assert not np.isin(way.phase, (fake.LANDING, fake.LANDED)).any(), "it landed for a rinse"
            first, cup, second = (InCap(graph, way, slot) for slot in (SLOT, "rinse_cup", SLOT_2))
            order = [_runs(cap.under) for cap in (first, cup, second)]
            assert [len(visits) for visits in order] == [1, 1, 1] and order[0][0].stop < order[1][0].start < order[2][0].start, order
            facts["dips"] = f"ink, water, ink: {dips(first, rows, dwell_s=2.0)}, {dips(cup, rows, dwell_s=12.0)}, {dips(second, rows, dwell_s=4.0)}"
            facts["machine"] = _ran_low(first, way, rows, cup, second)
            facts["lines"] = cameras._lie(cameras._marked(way, fake._lines(program), fake._ride_m(program, graph.motion), graph.motion))


def test_15_another_cartridge(tmp_path, monkeypatch):
    """Job 15. Two inks with two cartridges: after the first line the arm goes home, machine off, and the client asks for the
    other one. A person presses Enter; the drawing resumed dips and draws the second line and not the first again."""
    with _needle(tmp_path, monkeypatch) as graph:
        program = _two_inks(_inked(sg.path_program(tmp_path, name="swap", paths=[[[0, 0], [0.020, 0]]] * 2, speed_m_s=0.005),
                                   mm_per_dip=50, before=("s0001", "s0002")), {"method": "manual", "action": "exchange"})
        with fake._job(graph, "another_cartridge") as facts:
            began, proc = len(fake._flight(graph)), graph.client_bg("draw", str(program), log="swap.log")
            try:
                assert graph.wait_for("swap.log", "cartridge swap", 200), (tmp_path / "swap.log").read_text()[-3000:]
                assert fake._until(lambda: fake._status(graph)["landed"], 5)
                way, rows = OnPage(graph, began), graph.machine.rows()
                facts["landed"] = _landed(graph, way, rows)
                if BREAK != "nobody":
                    fake._keys(graph, "enter")
            finally:
                code, result = cameras._ended(graph, proc, "swap.log", 60)
            assert code == 10 and result["swapped"]["op"] == "t0002", result
            run = result["swapped"]["run_id"]
            facts["run"] = str(tmp_path / "logs/ros-draw" / run)
            fake._ready(graph)
            drawn = graph.client("draw", str(program), "--run-id", run, timeout=400)
            assert drawn.returncode == 0, drawn.stdout + drawn.stderr
            way, rows = OnPage(graph, began), graph.machine.rows()
            first, second = InCap(graph, way), InCap(graph, way, SLOT_2)
            assert len(_runs(first.under)) == len(_runs(second.under)) == 1, "not one dip in each ink"
            facts["dips"] = f"{dips(first, rows, dwell_s=2.0)}, then {dips(second, rows, dwell_s=2.0)}"
            facts["machine"] = _ran_low(first, way, rows, second)
            facts["lines"] = cameras._lie(cameras._marked(way, fake._lines(program), fake._ride_m(program, graph.motion), graph.motion))

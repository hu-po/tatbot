"""A program's dose: pokes per millimetre of each stroke from the planner's time law and the machine's rate, the
pokes each spot of the page takes, and both in the compile's stats and its preview."""
from __future__ import annotations

import copy
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import tatbot_ink
from ink_designs import REPO, artwork, element, program, write
from tatbot_contracts.ros_drawn import timed_from_rows
from tatbot_ink import dose
from tatbot_motion import load_motion

W = 0.0003


@pytest.fixture(scope="module")
def motion():
    return load_motion()


def flying(motion):
    return {**motion, "draw": {**motion["draw"], "ends": "fly"}}


def stopping(motion):
    return {**motion, "draw": {**motion["draw"], "ends": "stop"}}


def _program(strokes, speed=0.0035, continues=()):
    ops = [{"op": "stroke", "id": f"s{k:04d}", "resource_id": "ink", "closed": False, "continues": k in continues,
            "generation_width_m": W, "points_m": points} for k, points in enumerate(strokes)]
    return {"draw_speed_m_s": speed, "page": {"kind": "constellation", "size_m": [0.1, 0.1], "clear_m": [0.1, 0.1]},
            "resources": [{"id": "ink", "pen_mode": "ride", "tool": {"id": "tool", "line_width_m": None}}], "ops": ops}


def test_a_long_stroke_takes_the_steady_dose_in_its_middle_and_twice_it_at_its_stopping_ends(motion):
    stop = stopping(motion)
    record = dose.summary(_program([[[0.0, 0.0], [0.03, 0.0]]]), stop)
    steady = stop["machine"]["rate_hz"] / 3.5
    assert record["model"] == "tatbot-dose/1" and record["ends"] == "stop" and record["ends_drawn"] == {"stop": 2}
    assert record["steady_per_mm"] == pytest.approx(steady, abs=0.01)
    start, middle, end, corner, over, down, up = record["strokes"]["s0000"]
    assert (down, up) == (record["touchdown_pokes"], record["liftoff_pokes"])
    assert middle == pytest.approx(steady, abs=0.1) and corner is None
    assert 1.7 < start / steady < 2.0 and 1.7 < end / steady < 2.0   # the 0.5 s ease over its first 0.9 mm
    assert 50 < record["touchdown_pokes"] < 58 and 50 < record["liftoff_pokes"] < 58   # ~1 s in the last 1.5 mm
    assert 0.0 < over < 0.02 and record["over_2x"]["mm"] == pytest.approx(over * 30, abs=0.06)


def test_a_cell_takes_the_pokes_laid_while_the_mark_covered_it(motion):
    stop = stopping(motion)
    once = dose.summary(_program([[[0.0, 0.0], [0.03, 0.0]]]), stop)["cells"]
    assert 53 < once["max_pokes"] < 110 and once["max_passes"] > 10   # the descent's dwell under the first point
    pokes, passes, origin, cell = dose.grid(_program([[[0.0, 0.0], [0.03, 0.0]]]), stop)
    row, col = np.floor((np.array([0.0, 0.015]) - origin[::-1]) / cell).astype(int)
    assert passes[row, col] == pytest.approx(1.0, abs=0.2)           # the middle of the line: one steady pass
    assert pokes[row, col] == pytest.approx(stop["machine"]["rate_hz"] / 3.5 * 0.3, rel=0.2)
    thrice = dose.grid(_program([[[0.0, 0.0], [0.03, 0.0]]] * 3), stop)[1]
    assert thrice[row, col] == pytest.approx(3.0, abs=0.6)
    assert dose.cells(None)["hotspots"] == [] and dose.cells(None)["max_pokes"] == 0.0


def test_a_continuing_chunk_is_eased_on_the_skin_without_a_dwell(motion):
    stop = stopping(motion)
    chunks = _program([[[0.0, 0.0], [0.03, 0.0]], [[0.03, 0.0], [0.06, 0.0]]], continues={1})
    record = dose.summary(chunks, stop)
    assert record["ends_drawn"] == {"join": 2, "stop": 2}
    doses = dose.strokes(chunks, stop)
    assert doses["s0000"].touchdown > 50 and doses["s0000"].liftoff == 0.0
    assert doses["s0001"].touchdown == 0.0 and doses["s0001"].liftoff > 50
    assert record["strokes"]["s0000"][2] > 25   # the join still stops: its ease is on the skin


def test_dwell_pokes_cover_the_discs_centred_on_the_stroke_endpoints(motion):
    from dataclasses import replace

    line = [[0, 0], [.002, 0]]
    program = _program([line])
    d = dose.strokes(program, motion)["s0000"]
    dwells = replace(d, pokes=np.zeros_like(d.pokes))
    pokes, steady, origin, cell = dose.grid(program, motion, {"s0000": dwells})
    rows, cols = np.indices(pokes.shape)
    centres = origin + (np.stack((cols, rows), axis=-1) + .5) * cell
    expected = sum(count * (np.linalg.norm(centres - point, axis=-1) <= W / 2)
                   for point, count in zip(line, (d.touchdown, d.liftoff), strict=True))
    np.testing.assert_allclose(pokes, expected)
    np.testing.assert_allclose(steady, np.round(expected / (W * 1000 * d.steady_per_mm), 2))


def test_flying_ends_take_the_steady_dose_and_no_dwell(motion):
    record = dose.summary(_program([[[0.0, 0.0], [0.03, 0.0]], [[0.0, 0.01], [0.004, 0.01]]]), flying(motion))
    steady = record["steady_per_mm"]
    assert record["ends"] == "fly" and record["ends_drawn"] == {"fly": 4}
    assert record["touchdown_pokes"] == 0.0 and record["liftoff_pokes"] == 0.0 and record["over_2x"]["mm"] == 0.0
    for start, middle, end, *_ in record["strokes"].values():
        assert max(start, middle, end) < 1.05 * steady and min(start, middle, end) > 0.95 * steady
    assert record["cells"]["max_passes"] < 1.5
    at_edge = dose.summary(_program([[[0.0, 0.0], [0.049, 0.0]]]), flying(motion))   # 1 mm inside the clear area
    assert at_edge["ends_drawn"] == {"fly": 1, "stop": 1} and at_edge["liftoff_pokes"] > 50


def test_the_compile_and_its_preview_carry_the_dose(tmp_path, motion):
    lines = [element([[.002, .01], [.018, .01]], width=W) for _ in range(3)]
    result = tatbot_ink.compile(write(tmp_path, artwork(program([("pen-1", lines)]))), repo=REPO)
    record = result["stats"]["dose"]
    assert record["rate_hz"] == motion["machine"]["rate_hz"] and set(record["strokes"]) == {
        op["id"] for op in result["ops"] if op["op"] == "stroke"}
    assert record["cells"]["mm2_at_least"]["3"] > 4 and record["cells"]["max_passes"] >= 2.5
    drawing = sum(d.drawing_s for d in dose.strokes(result, motion).values())
    assert result["stats"]["time_estimate"]["components_s"]["drawing"] == pytest.approx(drawing, abs=1e-3)
    svg = tatbot_ink.write_preview(result, tmp_path / "preview.svg").read_text()
    assert "dose at 51 Hz, ends fly: 14.6 pokes/mm steady" in svg
    assert ET.fromstring(svg).find(".//{*}g[@id='dose']/{*}rect") is not None
    without = copy.deepcopy(result)
    del without["stats"]["dose"]
    assert '<g id="dose"' not in tatbot_ink.preview.preview_svg(without)


@pytest.mark.parametrize("explicit_repo", [True, False])
def test_preview_uses_the_motion_settings_that_compiled_the_program(tmp_path, motion, monkeypatch, explicit_repo):
    from resource_fixtures import fixture_repo, save
    from tatbot_ink.__main__ import main

    repo = fixture_repo(tmp_path / "repo")
    save(repo / "ros/tatbot_motion/config/motion.yaml", stopping(motion))
    monkeypatch.setenv("TATBOT_REPO", str(REPO if explicit_repo else repo))
    path = write(tmp_path, artwork(program([("pen", [element([[.002, .01], [.018, .01]])])])))
    options = ["--repo", str(repo)] if explicit_repo else []
    assert main(["compile", str(path), "--ee-tool", "refill", "-o", str(tmp_path), *options]) == 0
    record = json.loads((tmp_path / "program.json").read_text())["stats"]["dose"]
    assert record["ends_drawn"] == {"stop": 2} and record["cells"]["max_passes"] > 10
    overlay = ET.parse(tmp_path / "preview.svg").find(".//{*}g[@id='dose']")
    assert overlay is not None and len(overlay) > 0


def _followed(points, motion, *, noise=0.0, seed=0, speed=0.0035, stand=None, from_m=0.0, to_m=None, lag_s=0.0,
              done=True):
    """A goal's timed samples (20 Hz, and its last instant) for a pen commanded along the plan's own time law from
    `from_m` to `to_m`, its measured tip `lag_s` behind that and `noise` (m) about it, with `stand` (arc m, s): the
    command standing there that long."""
    from tatbot_motion.plan import _cfg, drawing_time_law

    points = np.asarray(points, float)
    _, s, _, _ = drawing_time_law(points, speed, motion)
    at = np.r_[0.0, s]
    ticks = _cfg(motion)[0] * np.arange(len(at))
    if stand is not None:
        k = int(np.searchsorted(at, stand[0]))
        at, ticks = np.r_[at[:k], stand[0], at[k:]], np.r_[ticks[:k], ticks[k], ticks[k:] + stand[1]]
    t = np.r_[np.arange(0.0, ticks[-1], 0.05), ticks[-1]]
    commanded, measured = np.interp(t, ticks, at), np.interp(t - lag_s, ticks, at)
    keep = (commanded >= from_m) & (commanded <= (np.inf if to_m is None else to_m))
    t, commanded, measured = t[keep] - t[keep][0], commanded[keep], measured[keep]
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    xy = np.c_[np.interp(measured, length, points[:, 0]), np.interp(measured, length, points[:, 1])]
    xy += np.random.default_rng(seed).normal(0.0, noise, xy.shape)
    return {"line": xy.tolist(), "t": np.round(t, 3).tolist(), "arc": np.round(commanded, 7).tolist(), "done": done}


LINE = [[0.0, 0.0], [0.03, 0.0]]
CORNERS = [[0.0, 0.0], [0.01, 0.0], [0.01, 0.01], [0.0215, 0.01]]


def _drawn(strokes, motion, goals):
    program = _program(strokes)
    return dose.drawn({**program, "stats": {"dose": dose.summary(program, motion)}}, motion, goals)


@pytest.mark.parametrize("points", [LINE, CORNERS])
def test_a_stroke_drawn_as_commanded_takes_the_programs_dose(motion, points):
    stop = stopping(motion)
    record = _drawn([points], stop, {"s0000": [_followed(points, stop)]})
    assert record["model"] == "tatbot-dose-drawn/1" and record["bin_mm"] == 1.0 and record["drawn"]["ends"] == "stop"
    assert (record["finished"], record["unfinished"]) == (1, 0)
    sent, drawn = record["sent"]["strokes"]["s0000"], record["drawn"]["strokes"]["s0000"]
    compiled = dose.summary(_program([points]), stop)["strokes"]["s0000"]
    assert sent[:3] == pytest.approx(compiled[:3], rel=0.01) and sent[5:] == compiled[5:]   # the dwells: the program's
    assert drawn[:3] == pytest.approx(sent[:3], rel=0.01) and drawn[5:] == sent[5:]
    assert record["drawn"]["pokes"] == pytest.approx(record["sent"]["pokes"], rel=0.001)
    assert record["sent"]["pokes"] == pytest.approx(dose.summary(_program([points]), stop)["pokes"], rel=0.002)
    if points is LINE:
        assert sent[3] is drawn[3] is None
    else:   # the samples' running mean (0.25 s) eases the corner's slow-down a little
        assert drawn[3] == pytest.approx(sent[3], rel=0.03) and drawn[3] > 1.15 * drawn[1]


def _measured_row(goal, page_xy):
    return {"arm": "xarm", "op": "s0000", "event": "done" if goal["done"] else "aborted",
            "line": page_xy.tolist(), "line_t": goal["t"], "line_arc": goal["arc"]}


@pytest.mark.parametrize("shift_m", [0., .0015])
def test_tracking_translation_preserves_the_zigzags_corner_and_endpoint_doses(motion, shift_m):
    # The first 135-degree turn is centred in a 1 mm bin. Both end segments run along the shift.
    d = .0095 / np.sqrt(2)
    points = [[0., 0.], [.0105, 0.], [.0105 - d, d], [.0205 - d, d]]
    program = _program([points], speed=.004)
    goal = _followed(points, motion, speed=.004)
    rows = [{"arm": "xarm", "op": "s0000", "event": "sent", "correction_m": [-shift_m, 0.],
             "print_from_page": [[1., 0., -shift_m], [0., 1., 0.]]},
            _measured_row(goal, np.asarray(goal["line"]) + [shift_m, 0.])]
    record = dose.drawn(program, motion, timed_from_rows(rows, "xarm"))
    start, middle, end, corner = record["drawn"]["strokes"]["s0000"][:4]
    assert corner / middle == pytest.approx(1.32, abs=.05)  # 1.323 at s_curve_s=0.12 (81e7fd731)
    assert min(start, end) > 0.
    reference = dose.drawn(program, motion, {"s0000": [goal]})
    assert json.dumps(record) == json.dumps(reference)


def test_resumed_goals_apply_their_own_print_transforms_to_a_trailing_tip(motion):
    # An older ledger recorded only the mean shift. On resume the print has turned as well.
    first = _followed(LINE, motion, to_m=.016, lag_s=.1, done=False)
    again = _followed(LINE, motion, from_m=.015, lag_s=.1)
    sent = {"arm": "xarm", "op": "s0000", "event": "sent"}
    shift = [.001, -.002]
    turn = np.array([[0., -1.], [1., 0.]])
    rows = [{**sent, "correction_m": shift}, _measured_row(first, np.asarray(first["line"]) - shift),
            {**sent, "print_from_page": np.c_[turn, shift].tolist(), "correction_m": shift},
            {**sent, "arm": "another", "correction_m": [.01, 0.]},
            _measured_row(again, (np.asarray(again["line"]) - shift) @ turn)]
    program = _program([LINE])
    record = dose.drawn(program, motion, timed_from_rows(rows, "xarm"))
    assert record == dose.drawn(program, motion, {"s0000": [first, again]})
    assert record["drawn"]["start_per_mm"]["median"] > record["sent"]["start_per_mm"]["median"]


def test_blended_dose_bins_use_the_rounded_line_for_page_frame_goals(motion):
    from tatbot_motion.plan import blend_corners
    from tatbot_motion.timelaw import arc_lengths

    program = _program([CORNERS])
    op = program["ops"][0]
    op["generation_width_m"] = .004
    motion = {**motion, "corners": {**motion["corners"], "blend_radius_m": .002}}
    rounded, source = blend_corners(np.array(CORNERS), .002)
    legacy = _followed(rounded, motion)
    design = {**legacy, "arc_frame": "design_page",
              "arc": np.interp(legacy["arc"], arc_lengths(rounded), source)}
    assert np.max(abs(design["arc"] - legacy["arc"])) > .001
    assert dose.drawn(program, motion, {op["id"]: [design]}) == dose.drawn(program, motion, {op["id"]: [legacy]})


def test_repeated_page_vertices_supply_increasing_addresses_to_dose_interpolation(motion, monkeypatch):
    from tatbot_motion.plan import blend_corners
    from tatbot_motion.timelaw import arc_lengths

    points = [[0., 0.], [.010, 0.], [.010, .010], [.010, .010]]
    op = {"points_m": points, "generation_width_m": .004}
    motion = {**motion, "corners": {**motion["corners"], "blend_radius_m": .002}}
    rounded, _ = blend_corners(np.array(points), .002)
    end = arc_lengths(rounded)[-1]
    interp = np.interp

    def interpolate(x, xp, fp):
        # NumPy requires increasing xp even when tied vertices have the same value.
        assert np.all(np.diff(xp) > 0)
        return interp(x, xp, fp)

    monkeypatch.setattr(np, "interp", interpolate)
    goal, = dose._dose_goals(op, motion, [{"arc_frame": "design_page", "arc": [.018, .020]}])
    np.testing.assert_allclose(goal["arc"], [end - .002, end], atol=1e-12)


def test_a_run_drawn_with_other_ends_says_so(motion):
    program = {**_program([LINE]), "draw_ends": "fly"}
    record = dose.drawn(program, motion, {"s0000": [_followed(LINE, motion)]})
    assert record["drawn"]["ends"] == record["sent"]["ends"] == "fly"


def test_drawn_dose_recomputes_dwells_when_run_ends_or_rate_differ_from_compiled_stats(motion):
    base = _program([LINE])
    compiled_stop = {**base, "stats": {"dose": dose.summary(base, motion)}}
    fly_run = dose.drawn({**compiled_stop, "draw_ends": "fly"}, motion, {"s0000": [_followed(LINE, motion)]})
    for name in ("sent", "drawn"):
        assert fly_run[name]["ends"] == "fly" and fly_run[name]["ends_drawn"] == {"fly": 2}
        assert fly_run[name]["touchdown_pokes"] == 0.0 and fly_run[name]["liftoff_pokes"] == 0.0

    compiled_fly = {**base, "stats": {"dose": dose.summary(base, flying(motion))}}
    stop_run = dose.drawn({**compiled_fly, "draw_ends": "stop"}, motion, {"s0000": [_followed(LINE, motion)]})
    for name in ("sent", "drawn"):
        assert stop_run[name]["ends"] == "stop" and stop_run[name]["ends_drawn"] == {"stop": 2}
        assert stop_run[name]["touchdown_pokes"] > 50 and stop_run[name]["liftoff_pokes"] > 50

    faster = {**motion, "machine": {**motion["machine"], "rate_hz": 2.0 * motion["machine"]["rate_hz"]}}
    doubled = dose.drawn(compiled_stop, faster, {"s0000": [_followed(LINE, motion)]})
    assert doubled["drawn"]["touchdown_pokes"] == pytest.approx(2.0 * compiled_stop["stats"]["dose"]["touchdown_pokes"], abs=0.2)


def test_continuing_chunk_join_is_not_double_counted_as_two_steady_passes(motion):
    from dataclasses import replace

    chunks = _program([[[0.0, 0.0], [0.03, 0.0]], [[0.03, 0.0], [0.06, 0.0]]], continues={1})
    doses = dose.strokes(chunks, motion)
    flat = {k: replace(d, pokes=np.diff(d.edges_m) * 1000.0 * d.steady_per_mm, touchdown=0.0, liftoff=0.0)
            for k, d in doses.items()}
    assert float(dose.grid(chunks, motion, flat)[1].max()) == 1.0
    _, steady, origin, cell = dose.grid(chunks, motion, doses)
    row, col = int(np.floor((0.0 - origin[1]) / cell)), int(np.floor((0.03 - origin[0]) / cell))
    r = W / 2
    exact = (doses["s0000"].between(0.03 - r, 0.03) + doses["s0001"].between(0.0, r)) / (
        W * 1000.0 * doses["s0000"].steady_per_mm)
    assert steady[row, col] == pytest.approx(exact, rel=0.2)


@pytest.mark.parametrize("join", [.002, .01])
def test_a_return_in_another_chunk_adds_its_own_steady_passes(motion, join):
    from dataclasses import replace

    # The return grazes a cell from the outgoing pass. The chunk boundary may fall inside that visit.
    outward = [[0, 0], [join, 0]]
    tail = [[.01, 0]] if join < .01 else []
    lines = [outward, [[join, 0], *tail, [.01, .002], [.005, .00019], [0, .00019]]]
    program = _program(lines, continues={1})
    doses = dose.strokes(program, motion)
    for op_id, d in doses.items():
        scale = np.where(d.edges_m[:-1] > .01 - join + .002, 4, 1) if op_id == "s0001" else 1
        doses[op_id] = replace(d, pokes=np.diff(d.edges_m) * 1000 * d.steady_per_mm * scale, touchdown=0, liftoff=0)
    _, steady, origin, cell = dose.grid(program, motion, doses)
    col, row = np.floor((np.array([.002, .00008]) - origin) / cell).astype(int)
    assert steady[row, col] == 5.0


def test_drawn_dose_keeps_contacts_separate_across_a_missing_stroke(motion):
    # The middle stroke returns to its start. Only its continuation has timed samples.
    lines = [LINE, [[.03, 0], [.03, .01], [.03, 0]], [[.03, 0], [.045, 0]]]
    program = _program(lines, continues={2})
    goals = {name: [_followed(lines[k], motion)] for k, name in ((0, "s0000"), (2, "s0002"))}
    program["stats"] = {"dose": dose.summary(program, motion)}
    cells = dose.drawn(program, motion, goals)["drawn"]["cells"]
    # Keep the same prepared dwells and samples, but explicitly start a new contact.
    first, _, last = program["ops"]
    separate = {**program, "ops": [first, {**last, "continues": False}]}
    assert cells == dose.drawn(separate, motion, goals)["drawn"]["cells"]


def test_dose_cells_handle_a_zero_poke_raster_without_crashing(motion):
    single = {"line": [LINE[0]], "t": [0.0], "arc": [0.0], "done": True}
    record = dose.drawn({**_program([LINE]), "draw_ends": "fly"}, motion, {"s0000": [single]})
    assert record["drawn"]["cells"]["inked_mm2"] == 0.0 and record["drawn"]["cells"]["p95_pokes"] == 0.0
    assert record["drawn"]["cells"]["p95_passes"] == 0.0


def test_a_program_prepared_without_its_dose_is_planned_for_its_dwells(motion):
    goals = {"s0000": [_followed(CORNERS, motion)]}
    planned, compiled = dose.drawn(_program([CORNERS]), motion, goals), _drawn([CORNERS], motion, goals)
    for name in ("sent", "drawn"):   # the program's rows are rounded to 0.1 poke
        assert planned[name]["strokes"]["s0000"] == pytest.approx(compiled[name]["strokes"]["s0000"], abs=0.051)
        assert planned[name]["pokes"] == pytest.approx(compiled[name]["pokes"], abs=1)


def test_the_measured_tips_steps_leave_the_drawn_dose_where_the_sent_one_is(motion):
    """FK of the encoders steps the tip 0.1-0.4 mm about its path at 20 Hz: over 20 strokes a drawn figure reads its
    sent one within a few percent on the median, its corner where the sent one is rather than at its own high tail."""
    goals = {f"s{k:04d}": [_followed(CORNERS, motion, noise=0.0002, seed=k)] for k in range(20)}
    record = _drawn([CORNERS] * 20, motion, goals)
    for key in ("start_per_mm", "middle_per_mm", "end_per_mm", "corner_peak_per_mm"):
        assert record["drawn"][key]["median"] == pytest.approx(record["sent"][key]["median"], rel=0.06), key
    assert record["drawn"]["pokes"] == pytest.approx(record["sent"]["pokes"], rel=0.001)


def test_a_tip_that_trails_its_command_lays_its_start_longer_than_sent(motion):
    rate, lag = motion["machine"]["rate_hz"], 0.1
    record = _drawn([LINE], motion, {"s0000": [_followed(LINE, motion, lag_s=lag)]})
    sent, drawn = record["sent"]["strokes"]["s0000"], record["drawn"]["strokes"]["s0000"]
    assert drawn[0] - sent[0] == pytest.approx(rate * lag, rel=0.15) and drawn[1] == pytest.approx(sent[1], rel=0.01)
    assert record["drawn"]["pokes"] == pytest.approx(record["sent"]["pokes"], rel=0.001)


def test_a_pen_that_stood_on_its_line_shows_the_pokes_it_laid_there(motion):
    stop = stopping(motion)
    rate = stop["machine"]["rate_hz"]
    record = _drawn([LINE], stop, {"s0000": [_followed(LINE, stop, noise=0.0002, stand=(0.012, 1.0))]})
    assert record["drawn"]["pokes"] == pytest.approx(dose.summary(_program([LINE]), stop)["pokes"] + rate, rel=0.01)
    assert record["drawn"]["over_2x"]["mm"] >= 1.0 and record["sent"]["over_2x"]["mm"] >= 1.0
    near = [abs(spot["at_mm"][0] - 12.0) < 1.0 for spot in record["drawn"]["cells"]["hotspots"]]
    assert any(near) and record["sent"]["cells"] is None   # the sent dose's cells are the program's
    headline = dose.drawn_headline(record)
    assert headline.startswith("dose drawn at 51 Hz over 1 finished strokes, sent -> drawn")
    assert "middles 14.6 -> 14." in headline and headline.endswith("% -> 7%")   # the 2 mm it stood in, of 30


def test_a_stroke_that_comes_back_beside_itself_is_read_on_the_pass_the_pen_is_on():
    hairpin = np.array([[0.0, 0.0], [0.01, 0.0], [0.01, 0.0004], [0.0, 0.0004]])
    arc = np.linspace(0.0, 0.0204, 120)
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(hairpin, axis=0), axis=1))]
    xy = np.c_[np.interp(arc, length, hairpin[:, 0]), np.interp(arc, length, hairpin[:, 1])]
    # the measured tip 0.25 mm towards the other pass, nearer it than its own, and its command 0.5 mm ahead
    read = dose.along(hairpin, xy + [0.0, 0.00025], np.clip(arc + 0.0005, 0.0, 0.0204))
    far = np.abs(arc - 0.0102) > 0.0011
    # within its lead of the turn it is off by no more than its offset from the command, 0.75 mm
    assert read[far] == pytest.approx(arc[far], abs=1e-9) and read == pytest.approx(arc, abs=0.00075)


def test_a_resumed_stroke_counts_every_goal_over_what_each_covered(motion):
    first, again = _followed(LINE, motion, to_m=0.015, done=False), _followed(LINE, motion, from_m=0.014)
    record = _drawn([LINE, LINE], motion, {"s0000": [first, again], "s0001": [first]})
    assert (record["finished"], record["unfinished"]) == (1, 1) and list(record["drawn"]["strokes"]) == ["s0000"]
    whole = _drawn([LINE], motion, {"s0000": [_followed(LINE, motion)]})["drawn"]["pokes"]
    overlap = motion["machine"]["rate_hz"] * (first["t"][-1] + again["t"][-1] - _followed(LINE, motion)["t"][-1])
    assert record["drawn"]["pokes"] - whole == pytest.approx(overlap, abs=1.0)


def test_a_dots_pen_down_hold_is_the_time_it_held(motion):
    rate, spot = motion["machine"]["rate_hz"], [[0.01, 0.01], [0.01, 0.01]]
    goal = {"line": [[0.01, 0.01]] * 41, "t": np.round(np.linspace(0.0, 2.0, 41), 3).tolist(), "arc": [0.0] * 41,
            "done": True}
    record = _drawn([spot], motion, {"s0000": [goal]})
    hold = 2.0 * motion["draw"]["min_ease_s"]
    planned = dose.summary(_program([spot]), motion)["pokes"]
    assert record["drawn"]["pokes"] == record["sent"]["pokes"] == pytest.approx(planned + rate * (2.0 - hold), abs=0.5)


def test_no_drawn_dose_without_a_goal_that_timed_its_samples(motion):
    assert _drawn([LINE], motion, {}) is None
    assert _drawn([LINE], motion, {"t0000": [_followed(LINE, motion)]}) is None   # no such stroke
    record = _drawn([LINE], motion, {"s0000": [_followed(LINE, motion, to_m=0.01, done=False)]})
    assert record["sent"] is record["drawn"] is None and record["unfinished"] == 1
    assert dose.drawn_headline(record) == "dose drawn: no stroke finished (1 drawn on)"


def test_mutating_strokes_result_does_not_corrupt_cached_dose(motion):
    from dataclasses import replace

    prog = _program([[[0.0, 0.0], [0.025, 0.0]]])
    first = dose.strokes(prog, motion)
    original = first["s0000"]
    first["s0000"] = replace(original, touchdown=0.0, liftoff=0.0)
    second = dose.strokes(prog, motion)
    assert second["s0000"] is original
    second.clear()
    assert dose.strokes(prog, motion)["s0000"] is original
    assert dose.summary(prog, motion)["touchdown_pokes"] == round(original.touchdown, 1)


def test_compiled_drawn_dose_preserves_joined_dot_end_and_nonnegative_touchdown(motion):
    """A continuing dot's compiled touchdown is its pen-down hold, not a stopping descent; reconstructing it in
    dose.drawn() must keep its start as join and avoid negative touchdown pokes from 0.1-poke rounding."""
    fractional = {**stopping(motion), "machine": {**motion["machine"], "rate_hz": 51.4}}
    prog = _program([[[0.0, 0.0], [0.01, 0.0]], [[0.01, 0.0], [0.01, 0.0]]], continues={1})
    prog["stats"] = {"dose": dose.summary(prog, fractional)}
    goals = {
        "s0000": [_followed([[0.0, 0.0], [0.01, 0.0]], fractional)],
        "s0001": [{"line": [[0.01, 0.0]], "t": [0.0], "arc": [0.0], "done": True}],
    }
    record = dose.drawn(prog, fractional, goals)
    assert record["sent"]["ends_drawn"] == {"join": 2, "stop": 2}
    assert record["drawn"]["ends_drawn"] == {"join": 2, "stop": 2}
    assert record["sent"]["strokes"]["s0001"][5] == 0.0
    assert record["drawn"]["strokes"]["s0001"][5] == 0.0

"""Physical frames, size and footprint bounds survive rigid placement."""
import json
import math

import numpy as np
import pytest
import tatbot_ink
from ink_designs import REPO, artwork, element, placement, program, write
from tatbot_description import repo_root
from tatbot_ink import CompileError
from tatbot_ink.input import read_input
from tatbot_ink.place import place_points, placed_strokes, print_page, relocate, stencil_page


def test_rotation_mirror_and_page_y_turn_the_canvas_about_its_centre():
    canvas = (.02, .02)
    p = placement(canvas, anchor=(.01, -.02))
    np.testing.assert_allclose(place_points([[.02, .02]], canvas, p), [[.02, -.01]])
    p = placement(canvas, rotation=math.pi/2, mirrored=True)
    np.testing.assert_allclose(place_points([[.02, .01]], canvas, p), [[0, -.01]], atol=1e-15)
    with pytest.raises(CompileError, match="regenerate"):
        place_points([[.02, .01]], canvas, placement((.04, .04)))


def test_canvas_height_and_line_footprint_must_fit_clear_area():
    """The canvas reaches the clear centre's edge (45 mm from the page centre): a line at its edge does not fit."""
    doc = relocate(read_input(artwork(program([("pen", [element([[0, .01], [.02, .01]])])]))), at_m=[.035, 0])
    with pytest.raises(CompileError, match="footprint"):
        placed_strokes(doc, .0005)
    assert placed_strokes(relocate(doc, at_m=[.034, 0]), .0005)[1] == stencil_page()
    tall = artwork(program([("pen", [element([[.002, .05], [.018, .05]])])], canvas=(.02, .14)))
    with pytest.raises(CompileError, match="canvas"):
        placed_strokes(read_input(tall), .0005)


def test_a_generated_print_is_the_page_its_design_must_fit(tmp_path):
    """--stencil: the program's page is the print's, with its clear centre; a design the nominal 128 x 172 mm page
    holds can leave a half-skin print's centre."""
    (tmp_path / "tracking.json").write_text(json.dumps({
        "pattern_id": "stencil-half", "page_mm": [83, 127], "clear_center_uv": [19 / 83, 19 / 127, 64 / 83, 108 / 127]}))
    page = print_page(tmp_path / "tracking.json", repo_root(None))
    assert page == {"kind": "stencil", "size_m": [0.083, 0.127], "clear_m": [0.045, 0.089], "margin_m": 0.005}
    wide = read_input(artwork(program([("pen", [element([[.001, .01], [.045, .01]])])], canvas=(.046, .02))))
    assert placed_strokes(wide, .0005)[1]["clear_m"] == [0.090, 0.134]
    with pytest.raises(CompileError, match="canvas"):
        placed_strokes(wide, .0005, page=page)
    narrow = read_input(artwork(program([("pen", [element([[.001, .01], [.039, .01]])])], canvas=(.04, .02))))
    assert placed_strokes(narrow, .0005, page=page)[1] == page
    # a print whose band is shallower than the 5 mm margin keeps its whole clear centre
    (tmp_path / "tracking.json").write_text(json.dumps({
        "pattern_id": "stencil-thin", "page_mm": [40, 60], "clear_center_uv": [4 / 40, 4 / 60, 36 / 40, 56 / 60]}))
    thin = print_page(tmp_path, repo_root(None))
    assert thin["clear_m"] == [0.032, 0.052] and thin["margin_m"] == 0.004
    square = read_input(artwork(program([("pen", [element([[.001, .001], [.031, .031]])])], canvas=(.032, .032))))
    assert placed_strokes(square, .0005, page=thin)[1] == thin
    (tmp_path / "empty").mkdir()
    with pytest.raises(CompileError, match="not a generated stencil print"):
        print_page(tmp_path / "empty", repo_root(None))


def test_missing_stencil_does_not_use_its_parents_print(tmp_path):
    (tmp_path / "tracking.json").write_text(json.dumps({
        "pattern_id": "parent", "page_mm": [83, 127], "clear_center_uv": [.1, .1, .9, .9]}))
    with pytest.raises(CompileError, match="missing-print"):
        print_page(tmp_path / "missing-print", repo_root(None))


def test_acquired_layers_stack_on_one_origin_and_move_together():
    """One Artwork/2 acquisition per pen, drawn in order: the layers share one origin and move together."""
    from tatbot_ink.input import read_layers

    first = artwork(program([("ink", [element([(0, 0), (0.01, 0)])])]))
    second = artwork(program([("ink", [element([(0, 0.01), (0.01, 0.01)])])]))
    stacked = read_layers([first, second])
    assert [item["id"] for item in stacked["placements"]] == ["layer1", "layer2"]
    moved = relocate(stacked, at_m=[0.005, -0.01])
    assert {tuple(item["placement"]["target"]["anchor_uv_m"]) for item in moved["placements"]} == {(0.005, -0.01)}
    with pytest.raises(CompileError, match="one canvas size"):
        read_layers([first, artwork(program([("ink", [element([(0, 0), (0.01, 0)])])], canvas=(0.03, 0.03)))])


def _stroke(points, path):
    from tatbot_ink.place import Stroke

    return Stroke(np.asarray(points, float), False, .0003, {"placement": "p", "layer": "l", "path": path})


def test_a_fading_path_cut_at_a_keep_region_keeps_its_deposition_by_arc():
    from tatbot_ink.place import Stroke, keep_region

    whip = Stroke(np.array([[-.03, 0.], [.03, 0.]]), False, .0005, {"placement": "p", "layer": "l", "path": "whip"},
                  deposition=np.array([1., 0.]))   # 60 mm fading out, 30 mm each side: cut at x = 0
    (kept,), _ = keep_region([whip], [[0, -.03], [.03, -.03], [.03, .03], [0, .03]])
    np.testing.assert_allclose(kept.points_m, [[0, 0], [.03, 0]], atol=1e-15)
    np.testing.assert_allclose(kept.deposition, [.5, 0.])
    assert kept.deposition_at(np.array([.015])) == pytest.approx([.25])


def test_a_keep_region_keeps_its_paths_as_placed_and_cuts_one_drawn_on_both_sides():
    """A part of a design drawn again over its own (2026-10-21: one side of a forearm portrait): nothing moves; a
    crossing path goes with most of its length, unless both sides hold over KEEP_CUT_M of it."""
    from tatbot_ink.place import keep_region

    right = [[0, -.03], [.03, -.03], [.03, .03], [0, .03]]
    outline = [[-.025, -.02], [.025, -.02], [.025, -.01], [-.025, -.01]]     # 50 mm out, 60 in: cut
    wiggle = [[-.025, .02], [.0005, .02], [-.025, .021], [-.025, .022], [.025, .022]]   # its 0.5 mm in is a dot
    strokes = [_stroke([[.005, 0], [.015, 0]], "in"), _stroke([[-.015, 0], [-.005, 0]], "out"),
               _stroke([[-.002, .005], [.018, .005]], "tail"), _stroke([[-.018, .01], [.002, .01]], "mostly-out"),
               _stroke(outline, "outline"), _stroke(wiggle, "wiggle"), _stroke([[.01, .015]], "dot")]
    kept, record = keep_region(strokes, right)
    assert [s.src["path"] for s in kept] == ["in", "tail", "outline", "wiggle", "dot"]
    assert kept[0] is strokes[0] and kept[1] is strokes[2]
    np.testing.assert_array_equal(kept[2].points_m, [[0, -.02], [.025, -.02], [.025, -.01], [0, -.01]])
    assert kept[2].arc0_m == pytest.approx(.025) and not kept[2].closed
    np.testing.assert_allclose(kept[3].points_m, [[0, .022], [.025, .022]], atol=1e-15)
    assert kept[3].arc0_m == pytest.approx(.0255 + np.hypot(.0255, .001) + .001 + .025)
    assert record["paths"] == {"inside": 2, "outside": 1}
    assert [(c["path"], c["decision"], c["pieces"]) for c in record["crossing"]] == [
        ("tail", "kept", 1), ("mostly-out", "dropped", 0), ("outline", "cut", 1), ("wiggle", "cut", 1)]
    assert record["crossing"][2]["inside_m"] == pytest.approx(.06)
    with pytest.raises(CompileError, match="none of the design"):
        keep_region(strokes[1:2], right)
    with pytest.raises(CompileError, match="polygon"):
        keep_region(strokes, right[:2])


def test_a_kept_region_compiles_on_the_whole_designs_placement(tmp_path):
    zigzag = [[.004, .018], [.016, .018], [.004, .017], [.016, .016], [.004, .015]]   # 24 mm each side of x = 0
    lines = [element([[.004, .01], [.018, .01]]), element([[.002, .004], [.008, .004]]), element(zigzag)]
    path = write(tmp_path, artwork(program([("pen", lines)])))
    whole = tatbot_ink.compile(path, repo=REPO)
    half = tatbot_ink.compile(path, repo=REPO, keep_region_m=[[0, -.01], [.01, -.01], [.01, .01], [0, .01]])
    ops = [op for op in half["ops"] if op["op"] == "stroke"]
    assert [op["src"]["path"] for op in ops] == ["path-0-0", "path-0-2", "path-0-2"]
    assert ops[0]["points_m"] == next(op["points_m"] for op in whole["ops"] if op["op"] == "stroke")
    np.testing.assert_allclose(ops[1]["points_m"], [[0, .008], [.006, .008], [0, .0075]], atol=1e-15)
    assert ops[1]["src"]["arc_m"] == pytest.approx([.006, .012 + np.hypot(.006, .0005)])
    assert [c["decision"] for c in half["preparation"]["keep_region"]["crossing"]] == ["kept", "cut"]
    assert half["stats"]["strokes"] == 3 and not any(op["continues"] for op in ops)
    assert '<polygon id="keep-region"' in tatbot_ink.write_preview(half, tmp_path / "p.svg").read_text()
    assert "keep_region" not in whole["preparation"]


def test_negative_zero_options_and_keep_region_rounding_write_canonical_program(tmp_path):
    path = write(tmp_path, artwork(program([("pen", [element([[.004, .01], [.018, .01]])])])))
    result = tatbot_ink.compile(
        path, repo=REPO, at_m=[-0.0, 0.0], min_stroke_m=-0.0,
        keep_region_m=[[-1e-12, -0.01], [0.01, -0.01], [0.01, 0.01], [-0.0, 0.01]],
    )
    out = tatbot_ink.write_program(result, tmp_path / "program.json")
    assert out.is_file()
    assert math.copysign(1.0, result["design"]["at_m"][0]) > 0
    assert math.copysign(1.0, result["preparation"]["min_stroke_m"]) > 0
    polygon = result["preparation"]["keep_region"]["polygon_m"]
    assert math.copysign(1.0, polygon[0][0]) > 0 and math.copysign(1.0, polygon[3][0]) > 0


def test_a_repeated_vertex_on_the_keep_region_edge_preserves_the_inside_turn(tmp_path):
    # Touch the right edge, turn back inside, then leave across the left edge.
    start, turn, end = [.0445, .0105], [.045, .010], [.001, .010]
    region = [[-.021, -.005], [0, -.005], [0, .005], [-.021, .005]]
    for points in ([start, turn, end], [start, turn, turn, end]):
        design = artwork(program([("pen", [element(points)])], canvas=(.090, .020)))
        result = tatbot_ink.compile(write(tmp_path, design), repo=REPO, keep_region_m=region)
        [stroke] = [op for op in result["ops"] if op["op"] == "stroke"]
        np.testing.assert_allclose(stroke["points_m"], [[-.0005, .0005], [0, 0], [-.021, 0]], atol=1e-12)
        assert stroke["src"]["arc_m"] == pytest.approx([0, np.hypot(.0005, .0005) + .021])


@pytest.mark.parametrize(("canvas_width", "start", "end"), [
    pytest.param(.020, .002, .018, id="half-inside"),
    pytest.param(.070, .015, .056, id="exactly-20-mm-outside"),
])
def test_keep_region_keeps_the_whole_path_at_its_length_thresholds(tmp_path, canvas_width, start, end):
    points = [[start, .010], [end, .010]]
    region = [[0, -.005], [.040, -.005], [.040, .005], [0, .005]]
    for ordered in (points, points[::-1]):
        path = write(tmp_path, artwork(program([("pen", [element(ordered)])], canvas=(canvas_width, .020))))
        result = tatbot_ink.compile(path, repo=REPO, keep_region_m=region)
        [stroke] = [op for op in result["ops"] if op["op"] == "stroke"]
        np.testing.assert_allclose(stroke["points_m"], np.asarray(ordered) - [canvas_width / 2, .010], atol=1e-12)


def test_a_cut_piece_spanning_exactly_the_minimum_is_dropped(tmp_path):
    # The first excursion into the right half spans 1 mm. The second spans 27 mm.
    points = [[.010, .010], [.041, .010], [.010, .010], [.010, .014], [.067, .014]]
    path = write(tmp_path, artwork(program([("pen", [element(points)])], canvas=(.080, .020))))
    region = [[0, -.010], [.040, -.010], [.040, .010], [0, .010]]
    result = tatbot_ink.compile(path, repo=REPO, keep_region_m=region)
    strokes = [op for op in result["ops"] if op["op"] == "stroke"]
    assert len(strokes) == 1
    np.testing.assert_allclose(strokes[0]["points_m"], [[0, .004], [.027, .004]], atol=1e-12)


def test_a_stroke_crossing_a_keep_region_vertex_is_cut_at_the_vertex(tmp_path):
    # Crosses the bottom-left vertex (1 mm, 1 mm) with 41.5 mm outside and 31.9 mm inside.
    region = [[.001, .001], [.031, .001], [.031, .031], [.001, .031]]
    path = write(tmp_path, artwork(program([("pen", [element([[.0137, .0098], [.062, .065]])])], canvas=(.080, .080))))
    result = tatbot_ink.compile(path, repo=REPO, keep_region_m=region)
    [stroke] = [op for op in result["ops"] if op["op"] == "stroke"]
    np.testing.assert_allclose(stroke["points_m"], [[.001, .001], [.022, .025]], atol=1e-12)
    assert result["preparation"]["keep_region"]["crossing"][0]["decision"] == "cut"


def test_touching_a_concave_keep_region_reflex_vertex_does_not_split_an_inside_stroke():
    from tatbot_ink.place import keep_region

    # L-shaped region whose reflex vertex sits at (15 mm, 15 mm).
    region = [[0.0, 0.0], [.030, .001], [.030, .016], [.015, .015], [.014, .030], [0.0, .030]]
    # Stays inside while passing through (15 mm, 15 mm); extending past 20 mm outside must cut only at the exit.
    inside_only = _stroke([[.006, .024], [.022, .008]], "tangent")
    kept, record = keep_region([inside_only], region)
    assert kept == [inside_only]
    assert record["paths"] == {"inside": 1, "outside": 0}
    assert record["crossing"] == []

    exiting = _stroke([[.006, .024], [.022, .008], [.055, .008]], "tangent-exit")
    kept, record = keep_region([exiting], region)
    assert len(kept) == 1
    assert record["crossing"][0]["decision"] == "cut"
    assert record["crossing"][0]["pieces"] == 1
    np.testing.assert_allclose(kept[0].points_m[0], [.006, .024], atol=1e-12)
    np.testing.assert_allclose(kept[0].points_m[-1], [.030, .008], atol=1e-12)


@pytest.mark.parametrize("width", [2.0**-45, 2.0**-60])
def test_cut_stroke_lifts_across_a_narrow_notch(tmp_path, width):
    right = 1 / 64
    polygon = [[-.04, -.02], [right, -.02], [right, .02], [width, .02], [width, -.01],
               [0., -.01], [0., .02], [-.04, .02]]
    canvas = (.0859375, .020)
    start, end = -1 / 32, 5 / 128
    points = [[x + canvas[0] / 2, .010] for x in (start, end)]
    path = write(tmp_path, artwork(program([("pen", [element(points)])], canvas=canvas)))
    result = tatbot_ink.compile(path, repo=REPO, keep_region_m=polygon)
    left, right_piece = [op for op in result["ops"] if op["op"] == "stroke"]
    assert not right_piece["continues"]
    np.testing.assert_array_equal(left["points_m"], [[start, 0.], [0., 0.]])
    np.testing.assert_array_equal(right_piece["points_m"], [[width, 0.], [right, 0.]])


def test_cut_stroke_clearing_a_notch_tip_has_no_intersection_with_its_sides():
    from tatbot_ink.place import keep_region

    polygon = [[-.04, -.02], [.015625, -.02], [.015625, .02],
               [.005, .02], [0., 1e-14], [-.005, .02], [-.04, .02]]
    stroke = _stroke([[-1 / 32, 0.], [3 / 64, 0.]], "below-notch")
    [kept], _ = keep_region([stroke], polygon)
    np.testing.assert_array_equal(kept.points_m, [stroke.points_m[0], [.015625, 0.]])


def test_constellation_page_supports_sites_bare_references_and_structured_specs(tmp_path):
    from tatbot_ink.place import constellation_page, site_compliance_profile

    assert site_compliance_profile("scalp") == "scalp_rigid"
    assert site_compliance_profile("forearm") == "forearm_medium"
    assert site_compliance_profile("abdomen") == "abdomen_spongy"
    assert site_compliance_profile("curved_mount") == "rigid"
    assert site_compliance_profile("forearm_medium") == "forearm_medium"
    with pytest.raises(CompileError, match="non-empty site"):
        site_compliance_profile("   ")

    bare_ref = {
        "corners_base": {"414": [[0.0, 0.0, 0.0], [0.012, 0.0, 0.0], [0.012, 0.012, 0.0], [0.0, 0.012, 0.0]]},
        "overhead_bias": {},
    }
    bare_path = tmp_path / "ref.json"
    bare_path.write_text(json.dumps(bare_ref))
    page_from_bare = constellation_page(site="forearm", constellation=bare_path)
    assert page_from_bare["kind"] == "constellation"
    assert page_from_bare["constellation"] == {"profile": "forearm_medium", "reference": bare_ref}

    structured = {
        "frame": np.eye(4).tolist(),
        "reference": bare_ref,
        "profile": "abdomen_spongy",
        "size_m": [0.08, 0.10],
        "clear_m": [0.05, 0.07],
        "site": "abdomen",
    }
    page_from_struct = constellation_page(constellation=structured)
    assert page_from_struct["size_m"] == [0.08, 0.10]
    assert page_from_struct["clear_m"] == [0.05, 0.07]
    assert page_from_struct["constellation"]["profile"] == "abdomen_spongy"
    assert page_from_struct["constellation"]["frame"] == structured["frame"]
    assert page_from_struct["constellation"]["reference"] == bare_ref

    with pytest.raises(CompileError, match="unsupported keys"):
        constellation_page(constellation={"bogus": 1})
    with pytest.raises(CompileError, match="unsupported keys"):
        constellation_page(constellation={**bare_ref, "bogus": 1})
    with pytest.raises(CompileError, match="unsupported keys"):
        constellation_page(constellation={**bare_ref, "reference": bare_ref})
    with pytest.raises(CompileError, match="overhead_bias cannot be null"):
        constellation_page(constellation={"corners_base": bare_ref["corners_base"], "overhead_bias": None})
    for bad_profile in ("", None, False, "unknown"):
        with pytest.raises(CompileError, match="profile must be one of"):
            constellation_page(site="scalp", constellation={"profile": bad_profile})
        with pytest.raises(CompileError, match="profile must be one of"):
            constellation_page(site="scalp", constellation={**bare_ref, "profile": bad_profile})
    bare_with_opts = constellation_page(
        constellation={**bare_ref, "profile": "rigid", "frame": np.eye(4).tolist()}
    )
    assert bare_with_opts["constellation"] == {
        "profile": "rigid",
        "frame": np.eye(4).tolist(),
        "reference": bare_ref,
    }
    with pytest.raises(CompileError, match="clear_m must fit inside size_m"):
        constellation_page(site="scalp", size_m=[0.05, 0.05], clear_m=[0.06, 0.04])

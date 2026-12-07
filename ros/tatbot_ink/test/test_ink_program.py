"""Artwork/2 preparation preserves acquired traversal, physical meaning and executor contracts."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import tatbot_ink
from ink_designs import REPO, artwork, element, program, write
from tatbot_contracts.canonical import canonical_digest
from tatbot_ink import CompileError
from tatbot_ink.__main__ import main
from tatbot_motion import load_motion
from tatbot_motion.estimate import drawing_seconds


def line_art(*, width=.0005, closed=False):
    return artwork(program([("pen-1", [element([[.002, .01], [.018, .01]], width=width, closed=closed)])]))


def test_a_plain_print_compiles_without_opencv_when_marker_counts_are_enforced(tmp_path, monkeypatch):
    import sys

    from tatbot_ink import markers

    (tmp_path / "tracking.json").write_text(json.dumps({
        "pattern_id": "stencil-plain", "page_mm": [83, 127], "clear_center_uv": [0.2, 0.2, 0.8, 0.8]}))
    enforced = {**markers.settings(REPO), "enforce": True}
    monkeypatch.setattr(markers, "settings", lambda repo: enforced)
    monkeypatch.setitem(sys.modules, "cv2", None)
    result = tatbot_ink.compile(write(tmp_path, line_art()), repo=REPO, stencil=tmp_path)
    assert "markers" not in result["stats"]
    assert not any(note.startswith("marker budget") for note in result["stats"]["notes"])


def test_a_fading_path_keeps_its_deposition_cut_by_arc(tmp_path):
    """A whip (deposition 1 to 0 over its last 6 mm) keeps its deposition through every chunk, continuous at each
    cut, drawn only by a tool whose datasheet records its fade lift; a path at full ink carries none."""
    import yaml
    from resource_fixtures import fixture_repo, save
    from tatbot_motion.timelaw import arc_lengths

    # The fixture's refill records no fade lift and refuses the whip; a copy of it with one draws it. Shipped datasheets
    # are left out of it: the 3RL has recorded one since 2026-11-03.
    repo = fixture_repo(tmp_path / "repo")
    save(repo / "config/tools/fading.yaml", {**yaml.safe_load((repo / "config/tools/refill.yaml").read_text()),
                                             "fade_lift_mm": .8})
    whip = dict(element([[.002, .01], [.012, .01], [.018, .01]]), deposition=[1., 1., 0.])
    path = write(tmp_path, artwork(program([("pen-1", [whip])])))
    with pytest.raises(CompileError, match="fade_lift_mm"):
        tatbot_ink.compile(path, repo=repo, tool_id="refill")
    result = tatbot_ink.compile(path, repo=repo, tool_id="fading", max_segment_s=2)
    assert result["resources"][0]["tool"]["fade_lift_mm"] == .8
    strokes = [op for op in result["ops"] if op["op"] == "stroke"]
    assert len(strokes) > 2 and all(b["continues"] for b in strokes[1:])
    for a, b in zip(strokes, strokes[1:], strict=False):
        assert a["deposition"][-1] == pytest.approx(b["deposition"][0])
    for op in strokes:
        arc = op["src"]["arc_m"][0] + arc_lengths(np.asarray(op["points_m"]))
        np.testing.assert_allclose(op["deposition"], np.interp(arc, [0, .01, .016], [1, 1, 0]), atol=1e-6)
    plain = tatbot_ink.compile(write(tmp_path, line_art(), "plain.json"), repo=repo, tool_id="fading")
    assert not any("deposition" in op for op in plain["ops"])


@pytest.mark.parametrize('seconds', [2, 60])
def test_compiled_closed_and_repeated_traversals_keep_source_addresses(tmp_path, seconds):
    from tatbot_motion.timelaw import polyline_length

    loop = [[.002, .002], [.018, .002], [.018, .018]]
    art = artwork(program([('pen-1', [element(loop, closed=True), element(loop, closed=True),
                                     element(list(reversed(loop)), closed=True)])]))
    strokes = [op for op in tatbot_ink.compile(write(tmp_path, art), repo=REPO, max_segment_s=seconds)['ops']
               if op['op'] == 'stroke']
    for op in strokes:
        assert op['src']['arc_m'][1] - op['src']['arc_m'][0] == pytest.approx(polyline_length(op['points_m']))
    assert len({op['src']['path'] for op in strokes}) == 3


def test_native_artwork_preserves_repeated_passes_and_direction(tmp_path):
    paths = [element([[.002, .01], [.018, .01]]), element([[.002, .01], [.018, .01]]),
             element([[.018, .005], [.002, .005]])]
    art = artwork(program([("pen-1", paths)]))
    path = write(tmp_path, art)
    result = tatbot_ink.compile(path, repo=REPO, at_m=[.015, -.028], width_m=.02)
    assert (result["format"], result["version"]) == ("tatbot-program", 2)
    assert result["design"]["at_m"] == [.015, -.028] and result["design"]["width_m"] == .02
    assert result["stats"]["paths"] == result["stats"]["strokes"] == 3
    ops = [op for op in result["ops"] if op["op"] == "stroke"]
    assert [op["src"]["path"] for op in ops] == ["path-0-0", "path-0-1", "path-0-2"]
    np.testing.assert_allclose(ops[0]["points_m"], [[.007, -.028], [.023, -.028]])
    assert ops[0]["points_m"] == ops[1]["points_m"]
    assert ops[2]["points_m"][0][0] > ops[2]["points_m"][-1][0]
    assert all(op["src"]["artwork_sha256"] == art["content_sha256"] and not op["continues"] for op in ops)
    assert result == tatbot_ink.compile(path, repo=REPO, at_m=[.015, -.028], width_m=.02)
    assert json.loads(tatbot_ink.write_program(result, tmp_path/'program.json').read_text()) == result
    bad = copy.deepcopy(result)
    bad["stats"]["est_s"] = -0.0
    with pytest.raises(ValueError, match="negative_zero"):
        tatbot_ink.write_program(bad, tmp_path/'bad.json')
    assert not (tmp_path/'bad.json').exists()


def test_closed_path_retains_closure_and_arc_when_chunked(tmp_path):
    art = artwork(program([("pen-1", [element([[.002, .002], [.018, .002], [.018, .018]], closed=True)])]))
    path = write(tmp_path, art)
    whole = tatbot_ink.compile(path, repo=REPO)
    assert whole["ops"][1]["closed"] and whole["ops"][1]["points_m"][0] == whole["ops"][1]["points_m"][-1]
    split = tatbot_ink.compile(path, repo=REPO, max_segment_s=2)
    ops = [op for op in split["ops"] if op["op"] == "stroke"]
    assert len(ops) > 2 and [op["continues"] for op in ops] == [False] + [True] * (len(ops)-1)
    assert all(not op["closed"] and op["src"]["closed"] for op in ops)
    assert ops[0]["points_m"][0] == ops[-1]["points_m"][-1]
    assert ops[-1]["src"]["arc_m"][1] == pytest.approx(whole["ops"][1]["src"]["arc_m"][1])
    motion = load_motion()
    for op in ops:
        assert drawing_seconds(op, split["draw_speed_m_s"], motion) <= 2 + 1e-10
        assert op["planned_drawing_s"] == drawing_seconds(op, split["draw_speed_m_s"], motion)
    for a, b in zip(ops, ops[1:], strict=False):
        assert a["points_m"][-1] == b["points_m"][0]
        assert a["src"]["arc_m"][1] == b["src"]["arc_m"][0]


def test_multicolour_requires_exact_bindings_and_keeps_colour_sequence(tmp_path):
    art = artwork(program([(pen, [element([[.002, y], [.018, y]])]) for pen, y in
                           [("black", .002), ("red", .01), ("black", .018)]],
                          inks={"black": [0, 0, 0], "red": [1, 0, 0]}))
    path = write(tmp_path, art)
    with pytest.raises(CompileError, match="explicit"):
        tatbot_ink.compile(path, repo=REPO)
    from resource_fixtures import fixture_repo, manifest, resource
    from tatbot_ink.input import read_input

    repo = fixture_repo(tmp_path/'repo')
    inkfile = manifest(tmp_path/'inks.yaml', read_input(art),
                       [resource('B'), resource('R', ink='red')], [('black', 'B'), ('red', 'R')])
    result = tatbot_ink.compile(path, repo=repo, inks_path=inkfile)
    assert [op['op'] for op in result['ops']] == ['tool_change', 'stroke', 'tool_change', 'stroke', 'tool_change', 'stroke']
    assert [op['resource_id'] for op in result['ops'] if op['op'] == 'stroke'] == ['B', 'R', 'B']
    assert result['stats']['dips'] == 0 and result['stats']['tool_changes'] == 3
    assert result['stats']['time_estimate']['unknown_operations'] == {'pen_change': 3}
    assert result["stats"]["time_estimate"]["total_s"] is None


def test_the_3rl_tattoos_human_skin_exactly_as_it_does_silicone(tmp_path):
    from resource_fixtures import manifest, resource
    from tatbot_ink.input import read_input

    art = line_art()
    path = write(tmp_path, art)
    results = {}
    for substrate in ('silicon_skin', 'human_skin'):
        inkfile = manifest(tmp_path/f'{substrate}.yaml', read_input(art),
                           [resource('black', tool='lutin-3rl-bugpin', ink='nighthawk_black', mode='ride',
                                     slot='inkcap_medium_1')], [('pen-1', 'black')], substrate=substrate)
        results[substrate] = tatbot_ink.compile(path, repo=REPO, inks_path=inkfile)
    skin, human = results['silicon_skin'], results['human_skin']
    assert human['substrate'] == 'human_skin' and human['preparation']['ink_binding']['substrate'] == 'human_skin'
    assert human['resources'] == skin['resources'] and human['resources'][0]['dip'] is not None
    assert human['ops'] == skin['ops'] and human['stats'] == skin['stats']
    assert human['preparation']['motion_sha256'] == skin['preparation']['motion_sha256']


def test_size_change_and_unbound_or_tampered_artwork_refused(tmp_path):
    art = line_art()
    with pytest.raises(CompileError, match="regenerate"):
        tatbot_ink.compile(write(tmp_path, art), repo=REPO, width_m=.026)
    corrupted = copy.deepcopy(art)
    corrupted["program"]["layers"][0]["elements"][0]["points_m"][0][0] += .001
    with pytest.raises(CompileError, match="digest"):
        tatbot_ink.compile(write(tmp_path, corrupted), repo=REPO)
    corrupted = copy.deepcopy(art)
    corrupted["conversion"]["adapter"] = "public-svg"
    corrupted["content_sha256"] = canonical_digest(corrupted)
    with pytest.raises(CompileError, match="DBV3"):
        tatbot_ink.compile(write(tmp_path, corrupted), repo=REPO)
    with pytest.raises(CompileError, match="clear area"):
        tatbot_ink.compile(write(tmp_path, art), repo=REPO, at_m=[.044, .05])


def test_at_moves_the_acquired_artwork_rigidly_and_only_artwork_compiles(tmp_path):
    art = line_art()
    centred = tatbot_ink.compile(write(tmp_path, art), repo=REPO)
    moved = tatbot_ink.compile(write(tmp_path, art), repo=REPO, at_m=[.01, .01], width_m=.02)
    np.testing.assert_allclose(np.subtract(moved["ops"][1]["points_m"], centred["ops"][1]["points_m"]),
                               [[.01, .01], [.01, .01]], atol=1e-15)
    assert moved["design"]["at_m"] == [.01, .01] and moved["design"]["width_m"] == .02
    assert moved["page"] == centred["page"] and moved["page"]["kind"] == "stencil"
    with pytest.raises(CompileError, match="acquired DBV3 artwork"):   # an Inkmap design is no input
        tatbot_ink.compile(write(tmp_path, {"schema": "tatbot.inkmap-design/1"}, "design.json"), repo=REPO)


def test_generation_width_is_not_a_measurement_or_a_geometry_edit(tmp_path, monkeypatch):
    import tatbot_ink.program as adapter
    from resource_fixtures import fixture_repo, save

    repo = fixture_repo(tmp_path/'repo')   # its refill records a measured 0.5 mm line; no shipped datasheet does
    path = write(tmp_path, line_art(width=.0003))
    result = tatbot_ink.compile(path, repo=repo, tool_id="refill")
    assert result["resources"][0]["tool"]["line_width_status"] == "measured"
    assert result["resources"][0]["tool"]["line_width_m"] == .0005
    assert result["preparation"]["generation_widths_m"] == [.0003]
    assert result["stats"]["notes"]
    save(repo / 'config/tools/probe.yaml', {'substrate': 'flat', 'ink': {'mode': 'none'}})
    motion = copy.deepcopy(load_motion())
    motion['pen']['mode'] = 'ride'
    monkeypatch.setattr(adapter, 'load_motion', lambda *args: copy.deepcopy(motion))
    with pytest.raises(CompileError, match='riding tool stroke_mm'):
        tatbot_ink.compile(path, repo=repo, tool_id='probe')
    motion['pen']['mode'] = 'press'
    prop = tatbot_ink.compile(path, repo=repo, tool_id='probe')
    assert prop["resources"][0]["tool"]["line_width_status"] == "unknown" and prop["resources"][0]["tool"]["line_width_m"] is None
    assert prop["ops"][1]["points_m"] == result["ops"][1]["points_m"]
    assert 'generation width' in tatbot_ink.write_preview(prop, tmp_path/'preview.svg').read_text()


def test_cli_prepares_native_artwork(tmp_path, capsys):
    assert main(["compile", str(write(tmp_path, line_art())), "--speed", "5", "--width", "20",
                 "--repo", str(REPO), "-o", str(tmp_path/'out')]) == 0
    assert json.loads(capsys.readouterr().out)["paths"] == 1
    result = json.loads((tmp_path/'out/program.json').read_text())
    assert result["draw_speed_m_s"] == .005
    assert (tmp_path/'out/preview.svg').is_file()


def test_unmeasured_and_invalid_tool_profiles(tmp_path):
    from tatbot_ink.tools import load_tool

    tools = tmp_path / "config/tools"
    tools.mkdir(parents=True)
    sheet = tools / "cartridge.yaml"
    sheet.write_text("line: {width_mm: 0.35, status: assumed}\nink: {mode: cartridge}\n")
    profile = load_tool(tmp_path, "xarm", "cartridge")
    assert profile["line_width_status"] == "assumed" and profile["line_width_m"] == .00035
    sheet.write_text("ink: {mode: cartridge}\n")
    profile = load_tool(tmp_path, "xarm", "cartridge")
    assert profile["line_width_status"] == "unknown" and profile["line_width_m"] is None
    sheet.write_text("ink: {mode: bogus}\n")
    with pytest.raises(CompileError, match="unsupported tool ink.mode"):
        load_tool(tmp_path, "xarm", "cartridge")
    for bad in ("0", "-0.5", "true", '"bad"', ".inf", ".nan"):
        sheet.write_text(f"ink: {{mode: cartridge}}\nfade_lift_mm: {bad}\n")
        with pytest.raises(CompileError, match="fade_lift_mm"):
            load_tool(tmp_path, "xarm", "cartridge")


def test_both_round_needle_groupings_publish_qualified_dips_and_resource_pen_modes(tmp_path):
    from resource_fixtures import fixture_repo, manifest, resource
    from tatbot_contracts.ros_program import validate_for_execution
    from tatbot_ink.input import read_input

    art = artwork(program([('outline', [element([[.002, .005], [.018, .005]])]),
                           ('shade', [element([[.002, .015], [.018, .015]])])]))
    repo = fixture_repo(tmp_path/'repo')
    bindings = manifest(tmp_path/'resources.yaml', read_input(art),
                        [resource('outline', tool='round-3'), resource('shade', tool='round-5', mode='ride')],
                        [('outline', 'outline'), ('shade', 'shade')], substrate='practice')
    result = tatbot_ink.compile(write(tmp_path, art), repo=repo, inks_path=bindings, max_segment_s=2)
    validate_for_execution(result)
    assert result['stats']['tool_changes'] == 2 and result['stats']['dips'] == 4
    assert [row['pen_mode'] for row in result['resources']] == ['press', 'ride']
    assert result['stats']['time_estimate']['total_s'] is None
    assert all(op['slot'] == next(row['slot'] for row in result['resources'] if row['id'] == op['resource_id'])
               for op in result['ops'] if op['op'] == 'dip')


def test_an_unusable_design_path_is_refused_before_the_repository_is_resolved(monkeypatch):
    from tatbot_ink import program as compiler

    def unreachable(*args):
        raise AssertionError("repo_root ran before the design path was checked")
    monkeypatch.setattr(compiler, "repo_root", unreachable)
    with pytest.raises(TypeError):
        tatbot_ink.compile(None)


def test_compile_with_site_or_constellation_emits_constellation_program_and_skips_marker_budget(tmp_path, monkeypatch):
    import sys

    from tatbot_contracts.ros_program import validate_for_execution
    from tatbot_ink import markers

    enforced = {**markers.settings(REPO), "enforce": True}
    monkeypatch.setattr(markers, "settings", lambda repo: enforced)
    monkeypatch.setitem(sys.modules, "cv2", None)

    art_path = write(tmp_path, line_art())
    by_site = tatbot_ink.compile(art_path, repo=REPO, site="forearm")
    validate_for_execution(by_site)
    assert by_site["page"]["kind"] == "constellation"
    assert by_site["page"]["constellation"] == {"profile": "forearm_medium"}
    assert by_site["placement"] == {"site": "forearm"}
    assert "markers" not in by_site["stats"]

    ref = {
        "corners_base": {"414": [[0.0, 0.0, 0.0], [0.012, 0.0, 0.0], [0.012, 0.012, 0.0], [0.0, 0.012, 0.0]]},
        "overhead_bias": {},
    }
    payload = {"frame": np.eye(4).tolist(), "reference": ref, "profile": "scalp_rigid", "site": "scalp"}
    ref_path = tmp_path / "constellation.json"
    ref_path.write_text(json.dumps(payload))

    out_dir = tmp_path / "cli_out"
    assert main(["compile", str(art_path), "--constellation", str(ref_path), "--repo", str(REPO), "-o", str(out_dir)]) == 0
    compiled = json.loads((out_dir / "program.json").read_text())
    validate_for_execution(compiled)
    assert compiled["page"]["kind"] == "constellation"
    assert compiled["page"]["constellation"]["profile"] == "scalp_rigid"
    assert compiled["page"]["constellation"]["reference"] == ref
    assert compiled["placement"] == {"site": "scalp"}
    assert (out_dir / "preview.svg").is_file()

    with pytest.raises(CompileError, match="cannot be combined"):
        tatbot_ink.compile(art_path, repo=REPO, stencil=tmp_path, site="scalp")
    with pytest.raises(CompileError, match="cannot be combined"):
        tatbot_ink.compile(art_path, repo=REPO, stencil=tmp_path, constellation=ref_path)

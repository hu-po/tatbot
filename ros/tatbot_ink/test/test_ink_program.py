"""Artwork/2 preparation preserves acquired traversal, physical meaning and executor contracts."""
from __future__ import annotations

import json

import numpy as np
import tatbot_ink
from ink_designs import REPO, artwork, element, program, write
from tatbot_ink.__main__ import main


def line_art(*, width=.0005, closed=False):
    return artwork(program([("pen-1", [element([[.002, .01], [.018, .01]], width=width, closed=closed)])]))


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


def test_compile_with_site_or_constellation_emits_constellation_program(tmp_path):
    from tatbot_contracts.ros_program import validate_for_execution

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

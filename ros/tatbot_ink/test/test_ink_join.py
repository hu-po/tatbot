"""--join-mm: paths of one ink that follow each other closely are drawn as one touch, the gap drawn with them."""
from __future__ import annotations

import numpy as np
import pytest
import tatbot_ink
from ink_designs import REPO, artwork, element, program, write
from tatbot_ink import CompileError
from tatbot_motion.timelaw import polyline_length

# A hatch of short parallel strokes 0.4 mm apart, drawn back and forth as DBV3 leaves a flow fill clipped to a band:
# each starts 0.4 mm from where the one before it ended.
HATCH = [[[.002 + .0004 * i, .010], [.002 + .0004 * i, .011]][:: 1 if i % 2 == 0 else -1] for i in range(6)]


def strokes(result):
    return [op for op in result["ops"] if op["op"] == "stroke"]


def compile_hatch(tmp_path, layers, **options):
    return tatbot_ink.compile(write(tmp_path, artwork(program(layers))), repo=REPO, **options)


def test_a_hatch_is_one_touch_its_gaps_drawn_and_its_paths_named(tmp_path):
    layers = [("pen-1", [element(points) for points in HATCH])]
    apart = compile_hatch(tmp_path, layers)
    joined = compile_hatch(tmp_path, layers, join_m=.0005)
    assert len(strokes(apart)) == 6 and "join" not in apart["preparation"]
    [stroke] = strokes(joined)
    np.testing.assert_allclose(stroke["points_m"], np.vstack([op["points_m"] for op in strokes(apart)]), atol=1e-12)
    assert stroke["src"]["path"] == strokes(apart)[0]["src"]["path"]
    assert [j["path"] for j in stroke["src"]["joined"]] == [op["src"]["path"] for op in strokes(apart)[1:]]
    assert joined["preparation"]["join"] == {"join_m": .0005, "paths_joined": 5,
                                             "connectors_m": pytest.approx(5 * .0004)}
    assert joined["stats"]["contact_m"] == pytest.approx(apart["stats"]["contact_m"] + 5 * .0004)
    assert stroke["src"]["arc_m"] == pytest.approx([0, polyline_length(stroke["points_m"])])
    # one descent and lift for six: the estimate's touches go with them
    assert joined["stats"]["time_estimate"]["components_s"]["descent"] == pytest.approx(
        apart["stats"]["time_estimate"]["components_s"]["descent"] / 6, rel=1e-3)


def test_the_next_path_is_turned_when_its_far_end_is_nearer(tmp_path):
    same_way = [[[.002 + .0004 * i, .010], [.002 + .0004 * i, .011]] for i in range(3)]
    layers = [("pen-1", [element(p) for p in same_way])]
    apart, joined = strokes(compile_hatch(tmp_path, layers)), strokes(compile_hatch(tmp_path, layers, join_m=.0015))
    assert len(joined) == 1 and [j["reversed"] for j in joined[0]["src"]["joined"]] == [True, False]
    np.testing.assert_allclose(joined[0]["points_m"][2:4], apart[1]["points_m"][::-1], atol=1e-12)


def test_a_wider_gap_another_ink_a_loop_and_a_fade_are_drawn_apart(tmp_path):
    far = [[[.002, .010], [.002, .011]], [[.004, .011], [.004, .010]]]   # 2 mm apart
    assert len(strokes(compile_hatch(tmp_path, [("pen-1", [element(p) for p in far])], join_m=.001))) == 2
    two_layers = [("pen-1", [element(HATCH[0])]), ("pen-1", [element(HATCH[1])])]
    assert len(strokes(compile_hatch(tmp_path, two_layers, join_m=.001))) == 2
    loop = element([[.0024, .011], [.0030, .011], [.0030, .012], [.0024, .011]], closed=True)
    assert len(strokes(compile_hatch(tmp_path, [("pen-1", [element(HATCH[0]), loop])], join_m=.001))) == 2
    fading = dict(element(HATCH[1]), deposition=[1., .5])
    drawn = strokes(compile_hatch(tmp_path, [("pen-1", [element(HATCH[0]), fading])], join_m=.001, tool_id="lutin-3rl-bugpin"))
    assert len(drawn) == 2 and "deposition" in drawn[1] and "deposition" not in drawn[0]


def test_paths_of_two_resources_are_never_joined(tmp_path):
    from resource_fixtures import fixture_repo, manifest, resource
    from tatbot_ink.input import read_input

    art = artwork(program([("black", [element(HATCH[0])]), ("red", [element(HATCH[1])])],
                          inks={"black": [0, 0, 0], "red": [1, 0, 0]}))
    repo = fixture_repo(tmp_path / "repo")
    inks = manifest(tmp_path / "inks.yaml", read_input(art), [resource("B"), resource("R", ink="red")],
                    [("black", "B"), ("red", "R")])
    result = tatbot_ink.compile(write(tmp_path, art), repo=repo, inks_path=inks, join_m=.001)
    assert [op["resource_id"] for op in strokes(result)] == ["B", "R"]
    assert result["preparation"]["join"]["paths_joined"] == 0


@pytest.mark.parametrize("join_m", [0.0, -.001, .0031, float("nan")])
def test_a_join_wider_than_a_mark_gap_or_not_a_length_is_refused(tmp_path, join_m):
    with pytest.raises(CompileError, match="join_m"):
        compile_hatch(tmp_path, [("pen-1", [element(p) for p in HATCH])], join_m=join_m)

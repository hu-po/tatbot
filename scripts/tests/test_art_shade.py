"""python/tatbot_art shade: shading from a tone image, with deposition along each stroke, compiled to a program."""
import json

import numpy as np
import pytest
from tatbot_art import cli
from tatbot_art.color import to_8bit
from tatbot_art.png import write_png


def _block():
    """A 30 x 15 mm block on a 40 x 20 mm page, full tone at its left, fading to none at its right."""
    tone = np.zeros((200, 400))
    tone[25:175, 50:350] = np.linspace(1.0, 0.0, 300)[None]
    return tone


def test_a_shade_artwork_compiles_to_strokes_that_fade(tmp_path):
    """`tatbot art shade` writes an acquired artwork (tatbot-art-shade/1) that `tatbot ros compile` turns into a
    program for a tool with a fade lift."""
    from pathlib import Path

    pytest.importorskip("PIL")
    import tatbot_ink
    import tool_spec

    image = tmp_path / "tone.png"
    write_png(image, to_8bit(np.repeat((1.0 - _block())[..., None], 3, axis=2)))
    out = tmp_path / "shade"
    assert cli.main(["shade", str(image), "--width-mm", "40", "--out", str(out)]) == 0
    repo = Path(__file__).resolve().parents[2]
    expected_fade_m = tool_spec.load_tool("lutin-3rl-bugpin", repo).fade_lift_m
    result = tatbot_ink.compile(out / "artwork.json", repo=repo, tool_id="lutin-3rl-bugpin")
    fade_m = result["resources"][0]["tool"]["fade_lift_mm"] / 1000.0
    assert expected_fade_m is not None and fade_m == pytest.approx(expected_fade_m)
    strokes = [op for op in result["ops"] if op["op"] == "stroke"]
    assert len(strokes) == json.loads((out / "shade.json").read_text())["strokes"]
    assert all("deposition" in op for op in strokes)
    whip = strokes[len(strokes) // 2]
    assert whip["deposition"][0] > 0.9 and whip["deposition"][-1] < 0.1   # full at its dark start, none where the tone ends

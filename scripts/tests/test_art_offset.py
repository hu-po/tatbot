"""python/tatbot_art offset fill: an ink's regions as passes one mark apart along their edges, and a separation that
binds each ink to its own cartridge."""
import json
from contextlib import redirect_stdout
from io import StringIO

import cv2  # noqa: F401 -- the offset fill imports it; without it the light profile skips this module
import numpy as np
import pytest
import yaml
from tatbot_art import acquire, cli, pipeline
from tatbot_art.color import from_8bit
from tatbot_art.inks import load_catalog
from tatbot_art.png import write_png

PX = 10.0


def _image(tmp_path):
    img = np.ones((200, 200, 3))
    img[40:160, 40:150] = from_8bit((20, 20, 22))      # black, with a yellow letter body inside it
    img[50:150, 50:140] = from_8bit((253, 201, 73))
    write_png(tmp_path / "piece.png", np.clip(np.rint(img * 255), 0, 255).astype(np.uint8))
    return tmp_path / "piece.png"


@pytest.fixture
def fitted_3rl(monkeypatch, ink_compile_repo):
    """Run the ink compiler CLI with a known cartridge and test palette."""
    from tatbot_ink.__main__ import main as compile_main

    def compile_program(artworks, inks, out, extra):
        output = StringIO()
        with redirect_stdout(output):
            assert compile_main(["compile", *map(str, artworks), "--repo", str(ink_compile_repo),
                                 "--inks", str(inks), "-o", str(out), *extra]) == 0
        return json.loads(output.getvalue())

    monkeypatch.setattr(acquire, "fitted_tool", lambda: "lutin-3rl-bugpin")
    monkeypatch.setattr(acquire, "compile_program", compile_program)


def test_the_offset_fill_separates_without_dbv3_and_draws_each_ink_with_its_cartridge(tmp_path, fitted_3rl):
    out = tmp_path / "sep"
    assert cli.main(["separate", str(_image(tmp_path)), "--inks", "golden_yellow,true_black", "--width-mm", "20",
                     "--style", "linocut", "--no-mixes", "--fill", "offset", "--tool", "golden_yellow=lutin-11rl-wormhole",
                     "--overlap-mm", "0.4", "--out", str(out)]) == 0
    report = json.loads((out / "separation.json").read_text())
    assert [(lay["ink"], lay["fill"]) for lay in report["layers"]] == [("golden_yellow", "solid:offset"),
                                                                        ("true_black", "solid:offset")]
    assert report["tools"] == {"golden_yellow": "lutin-11rl-wormhole", "true_black": acquire.fitted_tool()}
    assert report["pitch_mm"]["golden_yellow"] == pytest.approx(1.16, abs=0.05)
    assert not list((out / "jobs").glob("*/job.json")) and len(list((out / "jobs").glob("*/offset.json"))) == 2
    inks = {r["id"]: r for r in yaml.safe_load((out / "inks.yaml").read_text())["resources"]}
    assert inks["golden_yellow"]["tool_id"] == "lutin-11rl-wormhole"
    assert {r["activation"]["method"] for r in inks.values()} == {"manual"}
    assert report["compile"]["tool_changes"] == 2 and report["time"]["swaps"] == 1
    sep, *_ = pipeline.plan(_image(tmp_path), ["golden_yellow", "true_black"], load_catalog(), tmp_path / "flush",
                            width_mm=20.0, style="linocut", px_per_mm=PX, line_width_mm=0.6, mixes=False, seed=1,
                            tone_path=None, solid_fill="offset", tools=report["tools"])
    body = sep.layers[0].source < 255
    rows, cols = np.nonzero(body)
    edge_mm = 2 * (np.ptp(rows) + np.ptp(cols)) / PX
    grown = report["layers"][0]["area_mm2"] - body.sum() / PX ** 2
    assert grown == pytest.approx(0.4 * edge_mm, rel=0.15)   # the body reaches 0.4 mm under the black round it

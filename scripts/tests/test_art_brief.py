"""python/tatbot_art brief: `tatbot art separate --brief` separates an Inkmap placement's image at its placed width."""
import json
from pathlib import Path

import numpy as np
import pytest
from tatbot_art import brief, cli
from tatbot_contracts.art import validate_render
from tatbot_contracts.canonical import canonical_digest

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = json.loads((REPO / "config/inkmap/examples/forearm-placement-v7.json").read_text())


def _rehash(value: dict) -> dict:
    value["content_sha256"] = canonical_digest(value)
    return value


def _brief(tmp_path: Path, *, places=None, art=None, mirror=False) -> Path:
    """What Inkmap's Export brief writes for the example placement (web/inkmap/src/core/brief.ts makeBrief)."""
    record = art or EXAMPLE["designs"]["ring"]
    p = EXAMPLE["placements"][0]
    rows = places or [{"id": p["id"], "art_id": "ring", "width_mm": 30.0, "height_mm": 30.0, "rotation_rad": 0.5,
                       "mirror": mirror, "anchor": p["anchor"], "site": None, "sentence": "on the left forearm"}]
    doc = _rehash({"schema": "tatbot.inkmap-brief/1", "content_sha256": "", "name": "Forearm ring",
                   "body": EXAMPLE["body"], "art": {"ring": record}, "placements": rows})
    path = tmp_path / "brief.json"
    path.write_text(json.dumps(doc))
    return path


def test_a_tampered_brief_is_refused(tmp_path):
    path = _brief(tmp_path)
    doc = json.loads(path.read_text())
    doc["placements"][0]["width_mm"] = 60.0
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="content digest"):
        brief.source(path, None, tmp_path / "out")


def test_separate_plans_the_brief_at_its_width(tmp_path, capsys):
    out = tmp_path / "sep"
    assert cli.main(["separate", "--brief", str(_brief(tmp_path)), "--out", str(out)]) == 0
    report = json.loads((out / "separation.json").read_text())
    assert report["canvas_mm"][0] == 30.0 and report["style"] == "geometric" and list(report["inks"]) == ["true_black"]
    assert report["brief"]["placement"] == "p-forearm-spiral" and report["brief"]["width_mm"] == 30.0
    assert "planned only" in capsys.readouterr().out
    assert cli.main(["separate", "--brief", str(_brief(tmp_path)), "--width-mm", "40", "--out", str(out)]) == 2
    assert "Inkmap is where they change" in capsys.readouterr().err
    assert cli.main(["separate", "--out", str(out)]) == 2


FIXTURES = REPO / "web/inkmap/tests/fixtures"


def test_the_render_inkmap_loads_is_the_placements_ink_on_white_and_nothing_else(tmp_path):
    """web/inkmap/tests/render-record.test.ts reads this module's fixture: one record, two readers."""
    assert validate_render(json.loads((FIXTURES / "render.json").read_text()))["lost_inks"] == ["light_green"]
    report = {"weakest_source": "vendor-photo", "time": {"minutes": 12.5, "dips": 7, "rinses": 1},
              "brief": {"art_sha256": "a" * 64, "width_mm": 6.0, "height_mm": 4.0, "mirror": True}}
    picture = np.ones((40, 60, 3))
    picture[10:20, 20:30] = 0.2
    record = json.loads(brief.write_render(tmp_path, report, picture, ["light_green"]).read_text())
    assert validate_render(record) == record
    assert (record["width_mm"], record["mirror"], record["dips"]) == (6.0, True, 7)
    assert (record["image"]["width_px"], record["image"]["height_px"]) == (60, 40)
    assert "strokes" not in json.dumps({k: v for k, v in record.items() if k != "image"}), "a picture, never paths"
    with pytest.raises(ValueError, match="content digest"):
        validate_render({**record, "width_mm": 7.0})

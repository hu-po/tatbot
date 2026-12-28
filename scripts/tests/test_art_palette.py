"""python/tatbot_art palette: which inks to load, in what order, and what a missing hue would be worth."""
import json
from pathlib import Path

import numpy as np
import pytest
from tatbot_art import cli, image
from tatbot_art.color import from_8bit, to_8bit
from tatbot_art.gamut import mix
from tatbot_art.inks import InkLook, load_catalog, look
from tatbot_art.palette import Piece, choose, marginal
from tatbot_art.separate import WHITE

YELLOW, BLACK, SKY, RED, TEAL = (253, 201, 73), (60, 60, 63), (121, 199, 251), (250, 80, 50), (0, 128, 128)
RING = Path(__file__).resolve().parents[2] / "web/inkmap/tests/fixtures/art-ring.png"


def _look(ink_id, rgb):
    return InkLook(ink_id, ink_id, tuple(from_8bit(rgb)), "nominal", False)


POOL = [_look("golden_yellow", YELLOW), _look("true_black", BLACK), _look("blue_sky", SKY), _look("bright_red", RED)]


def _piece(name, blocks):
    img = np.ones((40, 60, 3))
    for i, rgb in enumerate(blocks):
        img[5:35, 5 + 15 * i:15 + 15 * i] = from_8bit(rgb)
    return Piece(name, img, px_per_mm=2.0)


def test_choose_loads_the_inks_a_piece_uses_lightest_first():
    piece = _piece("flash", [YELLOW, BLACK])
    best = choose([piece], POOL, max_inks=5)
    assert best.order == ["golden_yellow", "true_black"]
    assert best.rinses == 1
    assert best.delta_e[piece.name] < 1.0


def test_an_ink_that_only_adds_minutes_stays_out():
    piece = _piece("flash", [YELLOW, BLACK])
    best = choose([piece], POOL, max_inks=5)
    assert "bright_red" not in best.order and "blue_sky" not in best.order


def test_two_inks_are_mixed_only_where_the_piece_asks_for_a_colour_between_them():
    green = to_8bit(mix(WHITE, [(POOL[0], 1.0), (POOL[2], 1.0)]))
    best = choose([_piece("mixed", [YELLOW, SKY, green])], POOL, max_inks=3)
    assert {"golden_yellow", "blue_sky"} <= set(best.order)
    assert list(best.mixes["mixed"]) == ["golden_yellow+blue_sky"]


def test_marginal_value_is_large_for_a_hue_the_piece_needs_and_nothing_for_one_it_does_not():
    piece = _piece("sea", [YELLOW, TEAL, BLACK])
    lacking = {"teal": [_look("teal", TEAL)], "magenta": [_look("magenta", (230, 0, 160))]}
    rows = {r["hue"]: r for r in marginal([piece], POOL, lacking, 5, choose([piece], POOL, 5))}
    assert rows["teal"]["delta_e_gain"] > 3 and rows["teal"]["chosen"] == ["teal"]
    assert rows["magenta"]["delta_e_gain"] == pytest.approx(0, abs=1e-9) and rows["magenta"]["chosen"] == []


def test_a_collection_piece_pays_only_the_rinses_between_its_own_inks():
    alone, both = _piece("alone", [BLACK]), _piece("both", [YELLOW, SKY, BLACK])
    best = choose([alone, both], POOL, max_inks=5)
    assert best.rinses == 2 and best.minutes["alone"] == pytest.approx(choose([alone], POOL, 5).minutes["alone"])


def test_opaque_mix_is_scored_in_the_reported_drawing_order():
    red = _look("red", (179, 8, 13))
    silver = InkLook("silver", "silver", (0.8, 0.8, 0.8), "nominal", True)
    overlap = mix(WHITE, [(silver, 1), (red, 1)])
    piece = Piece("design", np.array([[silver.srgb, red.srgb, overlap, overlap]]), 2)
    best = choose([piece], [red, silver], 2)
    assert best == choose([piece], [silver, red], 2)
    assert best.order == ["silver", "red"]
    assert best.mixes["design"]["silver+red"] == pytest.approx(0.005)


def test_a_superseded_ink_does_not_take_a_cap_or_a_rinse():
    light, dark = (168,) * 3, (76,) * 3
    greys = [_look("light", light), _look("dark", dark)]
    pool = [*greys, _look("black", (0, 0, 0))]
    piece = _piece("stripes", [light, dark])
    assert choose([piece], pool, 1).order == ["black"]  # its tints approximate both stripes
    assert choose([piece], pool, 3) == choose([piece], greys, 2)


def test_a_full_load_can_drop_an_ink_with_no_spare_to_swap_in():
    piece = Piece("ring", image.prepare(RING, 20, 2), 2)
    catalog = load_catalog()
    four = [look(catalog, i) for i in ("silver", "mix_navy", "true_black", "nighthawk_black")]
    best = choose([piece], [*four, look(catalog, "kuro_sumi_black")], 5)
    assert best == choose([piece], four, 4)


def test_marginal_keeps_the_two_ink_green_when_a_near_green_traps_the_greedy_search():
    piece = _piece("leaf", [(0, 255, 0)])
    pool = [_look("yellow", (255, 255, 0)), _look("cyan", (0, 255, 255)), _look("mint", (50, 220, 140))]
    extra = [_look("near_green", (0, 225, 0))]
    base = choose([piece], pool, 3)  # the exact yellow+cyan mix supersedes mint
    trial = choose([piece], [*pool, *extra], 3)
    assert base.mixes["leaf"]["yellow+cyan"] > 0
    assert trial.order == ["near_green"] and trial.score > base.score
    assert marginal([piece], pool, {"green": extra}, 3, base) == [
        {"hue": "green", "chosen": [], "delta_e_gain": 0, "minutes_change": 0, "score_gain": 0,
         "order": ["yellow", "cyan"]}]


def test_palette_cli_validates_inputs_and_reports_only_drawn_inks(tmp_path, capsys):
    def run(images, width):
        return cli.main(["palette", *map(str, images), f"--width-mm={width}", "--out", str(tmp_path)])

    for images in ([RING, tmp_path / "art-ring.jpg"], [tmp_path / "collection.png"]):
        assert run(images, 20) == 2
        assert "distinct names" in capsys.readouterr().err
    for width in ("0", "-1", "nan", "inf", "-inf"):
        assert run([RING], width) == 2
        assert "finite, positive" in capsys.readouterr().err

    assert run([RING], 20) == 0
    report = json.loads((tmp_path / "palette.json").read_text())
    assert report["schema"] == "tatbot.art-palette/1"
    load = report["loads"]["art-ring"]
    assert report["loads"]["collection"] == load
    assert "snow_white" not in load["order"]
    assert load["rinses"] == len(load["order"]) - 1


@pytest.mark.parametrize("flags", [["--set", "absent"], ["--inks", ","]])
def test_palette_refuses_an_empty_search_pool(tmp_path, capsys, flags):
    assert cli.main(["palette", str(RING), "--width-mm", "20", "--out", str(tmp_path), *flags]) == 2
    assert "no catalogue inks" in capsys.readouterr().err
    assert not (tmp_path / "palette.json").exists()


def test_choose_bars_mix_even_when_an_unused_mix_sits_between_it_and_single_inks():
    """_admit left unused mixes unbarred, so barring a mix could fall back to a worse unused mix instead of single inks
    and falsely keep a mix that loses to single inks."""
    catalog = load_catalog()
    pool = [look(catalog, k) for k in ("lemon_yellow", "golden_yellow", "blue_sky", "light_green")]
    img = np.ones((20, 20, 3))
    for k, lk in enumerate(pool):
        img[0:4, k * 5:(k + 1) * 5] = lk.srgb
    img[4:, :] = (0.574, 0.308, 0.772)
    piece = Piece("p", img, px_per_mm=0.1)
    best = choose([piece], pool, max_inks=4)
    assert best.mixes["p"] == {}

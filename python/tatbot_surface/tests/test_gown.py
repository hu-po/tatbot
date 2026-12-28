"""The gown a body wears: its cut for each body site, its edges, and its file."""

import json

import numpy as np
import pytest
from tatbot_surface import gown
from tatbot_surface.repo import repo_root


def _sheet() -> gown.Gown:
    """Flat cloth over the front of the reference body at rest: 2 cm squares, every vertex over its own spot."""
    out, up = np.arange(-0.5, 0.501, 0.02), np.arange(-0.6, 0.601, 0.02)
    x, z = (a.ravel() for a in np.meshgrid(out, up, indexing="ij"))
    a = np.arange(len(x)).reshape(len(out), len(up))
    quads = np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], -1).reshape(-1, 4)
    return gown.Gown(np.column_stack([x, np.zeros_like(x), z]), np.concatenate([quads[:, :3], quads[:, [0, 2, 3]]]),
                     np.column_stack([np.abs(x), z]))


def _area(sheet: gown.Gown) -> float:
    a, b, c = (sheet.vertices[sheet.faces[:, i]] for i in range(3))
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)


@pytest.mark.parametrize(("site", "cut"), [("stomach", "none"), ("upper_back", "none"), ("chest", "none"),
                                           ("thigh", "short"), ("bicep", "sleeveless"), ("calf", "full")])
def test_the_body_site_picks_the_cut(site, cut):
    assert gown.cut_for(site) == cut


def test_every_lexicon_site_has_a_cut():
    lexicon = json.loads((repo_root() / "config/inkmap/sites.json").read_text())
    assert {gown.cut_for(site) for site in lexicon["sites"]} == set(gown.cuts())
    with pytest.raises(gown.GownError, match="no cut"):
        gown.cut_for("elbowish")


def test_the_cloth_gives_way_to_the_drawing():
    low, high = np.array([0.1, -0.1, -0.35]), np.array([0.1, -0.1, -0.14])
    assert gown.clear_cut("thigh", low, 0.05) == "short"
    assert gown.clear_cut("thigh", high, 0.05) == "none"
    below_the_knee = np.array([0.1, -0.05, -0.50])
    assert gown.clear_cut("shin", below_the_knee, 0.03) == "full"
    assert gown.clear_cut("shin", below_the_knee, 0.08) == "short"


@pytest.mark.parametrize("cut", ["full", "short", "sleeveless"])
def test_a_trimmed_gown_ends_on_its_levels(cut):
    sheet, at = gown.trim(_sheet(), cut), gown.levels(cut)
    out, up = sheet.pattern.T
    assert up.min() == pytest.approx(at["hem_m"], abs=1e-9)
    arm = up > gown.ARMPIT_M + 0.05
    assert out[arm].max() == pytest.approx(at["sleeve_m"], abs=1e-9)
    assert out[up < 0.2].max() == pytest.approx(0.5)   # a sleeve's edge leaves the hips dressed
    assert up[out < 0.05].max() < 0.45                 # open at the neck
    np.testing.assert_allclose(sheet.pattern, np.column_stack([np.abs(sheet.vertices[:, 0]), sheet.vertices[:, 2]]),
                               atol=1e-12)
    assert np.isin(np.arange(len(sheet.vertices)), sheet.faces).all()


def test_a_clean_edge_takes_off_only_what_is_past_it():
    sheet = _sheet()
    low = gown.clip(sheet, 0.107 - sheet.pattern[:, 1])
    assert _area(low) == pytest.approx(1.0 * 0.707, rel=0.003)
    assert _area(gown.clip(sheet, np.ones(len(sheet.vertices)))) == pytest.approx(_area(sheet))


def test_a_saved_gown_reads_back_and_is_refused_on_another_surface(tmp_path, monkeypatch):
    sheet, skin = _sheet(), np.random.default_rng(0).normal(size=(50, 3))
    file = tmp_path / "supine.gown.xz"
    file.write_bytes(gown.pack(sheet, gown.surface_digest(skin)))
    monkeypatch.setattr(gown, "path", lambda body, pose: tmp_path / f"{pose}.gown.xz")
    back, _ = gown.unpack(file.read_bytes())
    np.testing.assert_array_equal(back.faces, sheet.faces)
    np.testing.assert_allclose(back.vertices, sheet.vertices, atol=gown.STEP_M / 2 + 1e-9)
    np.testing.assert_allclose(back.pattern, sheet.pattern, atol=gown.PATTERN_STEP_M / 2 + 1e-9)
    assert len(gown.worn("reference", "supine", "short", skin).faces) < len(sheet.faces)
    with pytest.raises(gown.GownError, match="another reference surface"):
        gown.worn("reference", "supine", "short", skin + 0.001)
    with pytest.raises(gown.GownError, match="no gown is saved"):
        gown.worn("reference", "prone", "short", skin)

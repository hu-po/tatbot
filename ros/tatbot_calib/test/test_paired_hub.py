"""Independent overhead evidence for a proposed common translation of the wrist."""

from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_calib import paired_hub as hub


def _row(step, heading, tilt, dx, tag="8", height=100):
    points = np.array([[-.01, .01, 1.], [.01, .01, 1.], [.01, -.01, 1.], [-.01, -.01, 1.]])
    return {"base_from_mount": np.eye(4), "step": step, "height_mm": height, "heading_deg": heading, "tilt_deg": tilt,
            "hub_intrinsics": {"fx": 500., "fy": 500., "ppx": 0., "ppy": 0.},
            "tags": {tag: (500 * points[:, :2] + [dx, 0]).tolist()}, "points": points}


def _score(rows):
    # The wrist sees the palette move right by 2 mm when the camera moves left.
    scores = {"fit": {"candidate": {"steps": [r["step"] for r in rows],
                                    "delta_mm": [[np.sign(r["tilt_deg"]), 0, 0] for r in rows]}}}
    return hub.contrast(rows, scores, np.eye(4), lambda row, tag: row["points"])


@pytest.mark.parametrize("shift, expected", [(0., (0., 1.)), (.5, (1., 0.))])
def test_hub_distinguishes_stationary_and_translated_pairs(shift, expected):
    # A fixed common pixel bias must cancel, and step numbers need not be contiguous.
    result = _score([_row(15, 60, -8, 3 + shift), _row(2, 60, 8, 3 - shift)])
    assert result["diagnostic_only"]
    assert result["matched_pairs"] == 1
    assert result["pairs"][0]["steps"] == [2, 15]
    assert (result["fk_rms_px"], result["translated_rms_px"]) == pytest.approx(expected)


def test_no_mixing_ids_headings_heights_or_tilt_magnitudes():
    rows = [_row(2, 0, 8, 1.), _row(3, 0, -8, 0., "9"), _row(4, 90, -8, 2.),
            _row(5, 0, -8, 3., height=120), _row(6, 0, -12, 4.), _row(7, 0, 0, 5.)]
    result = _score(rows)
    assert result["matched_pairs"] == 0
    assert "fk_rms_px" not in result
    assert len(result["pairs"]) == 1
    rows[1]["extra_tags"] = {"8": rows[1]["tags"]["9"]}
    assert _score(rows)["matched_pairs"] == 1


def test_equal_weight_per_pose_pair():
    rows = [_row(2, 0, 8, 0.), _row(3, 0, -8, 0.), _row(4, 90, -8, 2.), _row(5, 90, 8, 0.)]
    for r in rows[:2]:
        r["tags"]["9"] = r["tags"]["8"]
    assert _score(rows)["fk_rms_px"] == pytest.approx(np.sqrt(2.))


def test_secondary_decode_rejects_duplicates_disagreement_and_primary_overwrites(monkeypatch):
    from fiducials import detector

    quad = np.array([[10., 10.], [10., 30.], [30., 30.], [30., 10.]])
    hits = [SimpleNamespace(tag_id=n, corners_px=quad + n) for n in [1, 2, 2, 3, 4]]
    det = SimpleNamespace(detect=lambda *args: hits)
    monkeypatch.setattr(detector, "refine_edges", lambda gray, uv: uv if uv[0, 0] != 13 else uv + 2)
    extra = hub.additional(det, np.zeros((50, 50), np.uint8), 12, {"1": quad.tolist()})
    assert extra == {"4": (quad + 4).tolist()}


def test_missing_images_keep_direct_evidence_and_moving_holds_fail(tmp_path):
    import json

    row = _row(8, 30, 12, 0.)
    hold = {"hold": 8, "intrinsics": row["hub_intrinsics"], "tags": row["tags"], "still_rad": 0.}
    path = tmp_path / "holds.jsonl"
    path.write_text(json.dumps(hold))
    replay, = hub._replay(tmp_path, [row], None)
    assert replay["tags"] == row["tags"] and replay["extra_tags"] == {}
    path.write_text(json.dumps(dict(hold, still_rad=0.1)))
    with pytest.raises(ValueError, match="moving"):
        list(hub._replay(tmp_path, [row], None))


def test_fixed_sticker_uncertainty_is_shared_across_observations():
    plus, minus = _row(1, 0, 8, 0.), _row(2, 0, -8, 0.)
    # Shared X/Y offsets cancel. A Z offset still changes projection scale.
    common = _score([plus, minus])["placement"]["sensitivity_px2_per_mm"]["8"]
    assert common == pytest.approx(.002, rel=1e-5)
    # One mm along local X projects to opposite half-pixel shifts here.
    minus["base_from_mount"][:2, :2] *= -1
    stats = _score([plus, minus])["placement"]
    assert stats["mse_gap_px2"] == pytest.approx(1)
    assert stats["linearized_tie_mm"] == pytest.approx(.5)
    # The same sticker cannot shift in opposite directions in two pairs.
    reversed_pair = [dict(plus, heading_deg=90, step=3, base_from_mount=minus["base_from_mount"]),
                     dict(minus, heading_deg=90, step=4, base_from_mount=plus["base_from_mount"])]
    joint = _score([plus, minus, *reversed_pair])["placement"]
    assert joint["sensitivity_px2_per_mm"]["8"] == pytest.approx(common)

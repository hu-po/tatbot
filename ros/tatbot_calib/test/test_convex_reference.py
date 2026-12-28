"""A second ball position, inferred without a lens touch. No installed gauges or cameras."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tatbot_calib import camera_fit
from tatbot_calib import convex_reference as reference
from tatbot_motion import station

URDF = Path(__file__).resolve().parents[3] / "urdf/ultrasound_palette_v1.urdf"
STAMP = "2026-01-01T00:00:00Z"
NOW = station.parse_utc(STAMP) + 120
CAMERAS = [{"role": f"wrist_{i}", "serial": str(i)} for i in (1, 2)]


MODEL = 0.023 * np.array([[-1., 1., 0.], [1., 1., 0.], [1., -1., 0.], [-1., -1., 0.]])
K, DIST = np.array([[650., 0., 640.], [0., 650., 360.], [0., 0., 1.]]), np.zeros(5)
DATA = Path(__file__).parent / "data/wand-ball-views.json"


def _seen(tag, side, leans=(0, 0, 0, 10, 10, 10, 10, 12, 12, 12)):
    """What a camera on one side of the tool sees of `tag` on a route of upright and leaning holds."""
    camera = station.rpy_matrix([0., side * .09, -.03], [side * .6, 0., 0.])
    mounts = []
    for i, lean in enumerate(leans):
        out = station.rpy_matrix([0., 0., 0.], [np.pi, 0., i * .7])
        out[:3, :3] = station.rpy_matrix([0., 0., 0.], [np.radians(lean), 0., i * 2.1])[:3, :3] @ out[:3, :3]
        out[:3, 3] = tag[:3, 3] - (out @ camera)[:3, 2] * .24 - out[:3, :3] @ camera[:3, 3]
        mounts.append(out)
    views = camera_fit.Views(np.array(mounts), np.zeros((len(leans), 4, 2)), K, DIST, camera)
    return replace(views, pixels=camera_fit.corner_errors(views, camera, tag, MODEL))


def _record(fix, camera, views, base_from_tag):
    return {"arm": fix.arm, "run": camera["role"],
            "optical_ball": reference.observation(fix, URDF, views, MODEL, base_from_tag, [], **camera)}


@pytest.fixture
def observations():
    pose = station.rpy_matrix([.4, -.2, -.17], [.02, -.04, 1.3])
    ball = (pose @ np.r_[station.ball_in_palette(URDF), 1.])[:3]
    fix = station.StationFix("xarm", pose, ball, STAMP, "overhead_tag",
                             {"registration_sha256": "reg", "palette_identity": "small"})
    tag = pose @ station.palette_from_tag(URDF)
    tag[2, 3] += .012
    off = station.rpy_matrix([.002, -.003, .004], [.01, 0., .02])   # each fit starts away from the answer
    records = [_record(fix, camera, replace(_seen(tag, side), seed=_seen(tag, side).seed @ off), tag @ off)
               for camera, side in zip(CAMERAS, (1, -1), strict=True)]
    return records, fix


def _shift(record, move):
    for mount in record["optical_ball"]["base_from_mount"]:
        for axis, value in enumerate(move):
            mount[axis][3] += value


def test_both_cameras_give_one_free_tag_pose_and_its_rotated_seat(observations):
    records, fix = observations
    result = reference.pair(records, CAMERAS, fix, [], NOW)
    np.testing.assert_allclose(result["ball_m"], fix.ball + [0., 0., .012], atol=2e-6)
    assert result["height_sigma_m"] < 1e-5 and len(result["runs"]) == 2 and result["views"] == [10, 10]
    assert "within 0.0 mm" in reference.describe(result)


def test_cameras_that_saw_the_palette_in_two_places_are_refused(observations):
    records, fix = observations
    _shift(records[1], (.003, 0., 0.))
    with pytest.raises(ValueError, match="do not see one palette"):
        reference.pair(records, CAMERAS, fix, [], NOW)


@pytest.mark.parametrize(("lean", "why"), [(4, "height is known to"), (0, "inclination")])
def test_views_that_barely_lean_do_not_hold_the_height(observations, lean, why):
    records, fix = observations
    tag, rng = np.array(records[0]["optical_ball"]["base_from_tag"]), np.random.default_rng(0)
    records = []
    for camera, side in zip(CAMERAS, (1, -1), strict=True):
        views = _seen(tag, side, (0, 0, 0, *(lean,) * 7))
        records.append(_record(fix, camera, replace(views, pixels=views.pixels + rng.normal(0., 1.5, (10, 1, 2))), tag))
    with pytest.raises(ValueError, match=why):
        reference.pair(records, CAMERAS, fix, [], NOW)


def test_recorded_wand_routes_find_the_touched_ball_and_refuse_a_moved_palette(observations):
    """Two real pairs. Alone, the second pair's cameras put the ball 5 mm apart."""
    _, fix = observations
    for day in json.loads(DATA.read_text())["days"]:
        records = []
        for camera, seen in zip(CAMERAS, day["cameras"], strict=True):
            views = camera_fit.Views(*(np.array(seen[key]) for key in
                                       ("base_from_mount", "pixels", "k", "dist", "mount_from_camera")))
            records.append(_record(fix, camera, views, seen["base_from_tag"]))
        result = reference.pair(records, CAMERAS, fix, [], NOW)
        assert .001 < result["height_sigma_m"] < .002 and result["cameras_apart"] < 1.05
        if day["touched_height_m"] is not None:
            assert result["ball_m"][2] == pytest.approx(day["touched_height_m"], abs=.001)
        _shift(records[1], (-.003, 0., 0.))
        with pytest.raises(ValueError, match="do not see one palette"):
            reference.pair(records, CAMERAS, fix, [], NOW)


@pytest.mark.parametrize(("change", "why"), [
    ({"serial": "replaced"}, "camera changed"), ({"joint_offsets": [.01]}, "offsets changed"),
    ({"dist": [np.nan] * 5}, "too few usable"), ({"ball_in_tag_m": [0., 0., 0.]}, "ball changed"),
])
def test_cannot_use_incompatible_cameras(observations, change, why):
    records, fix = observations
    records[1]["optical_ball"].update(change)
    with pytest.raises(ValueError, match=why):
        reference.pair(records, CAMERAS, fix, [], NOW)


def test_invalidate_on_changed_station_registration_or_time(observations):
    records, fix = observations
    with pytest.raises(station.StaleStationError):
        reference.pair(records, CAMERAS, fix, [], NOW + station.MAX_AGE_S)
    with pytest.raises(ValueError, match="moved"):
        reference.pair(records, CAMERAS, fix.posed(fix.base_from_palette, fix.ball + [.003, 0., 0.]), [], NOW)
    for field in ("registration_sha256", "palette_identity"):
        records[0]["optical_ball"]["fix"]["detail"] = {**fix.detail, field: "other"}
        with pytest.raises(ValueError, match="changed"):
            reference.pair(records, CAMERAS, fix, [], NOW)
        records[0]["optical_ball"]["fix"]["detail"][field] = fix.detail[field]


def test_wand_pair_is_separate_and_never_mixed_with_marker(observations, tmp_path, monkeypatch):
    from types import SimpleNamespace

    import wrist_cameras
    from tatbot_session import gauge

    records, fix = observations
    cal = SimpleNamespace(arm=fix.arm, fix=fix, repo=tmp_path, tool_id="wand")
    monkeypatch.setattr(gauge, "CALIB", tmp_path)
    monkeypatch.setattr(wrist_cameras, "mounted_for_arm", lambda *_: CAMERAS)
    monkeypatch.setattr(reference.station, "joint_offsets", lambda *_: [])
    monkeypatch.setattr(reference.time, "time", lambda: NOW)
    for camera, record in zip(CAMERAS, records, strict=True):
        gauge.calibration_path(cal.arm, camera["role"]).write_text(json.dumps(record))
    assert reference.read_pair(cal)["runs"] == ["wrist_1", "wrist_2"]
    assert "both wand" in reference.read_pair(cal, wand_only=True)["unavailable"]
    for index, record in enumerate(records):
        record["optical_ball"]["schedule"] = [[0, 100, 12]]
        record.update(schema=reference.SCHEMA, measured_with="wand", run=f"new{index}")
        path = reference.reference_path(cal.arm, CAMERAS[index]["role"])
        path.write_text(json.dumps(record))
        if not index:
            assert "need both" in reference.read_pair(cal)["unavailable"]
    assert reference.read_pair(cal, wand_only=True)["runs"] == ["new0", "new1"]
    first, second = (c["role"] for c in CAMERAS)
    assert reference.partner_headings(tmp_path, cal.arm, second) == (0, 0)     # the first one's route, to repeat
    path.unlink()
    assert reference.partner_headings(tmp_path, cal.arm, first) is None
    assert reference.partner_headings(tmp_path, cal.arm, second, now=NOW + 3600) is None
    path.write_text(json.dumps(record))
    cal.tool_id = "changed"
    assert "tool changed" in reference.read_pair(cal)["unavailable"]
    cal.tool_id = "wand"
    records[1]["optical_ball"]["schedule"] = [[90, 100, 12]]
    path.write_text(json.dumps(records[1]))
    assert "routes differ" in reference.read_pair(cal)["unavailable"]
    records[1]["optical_ball"]["schedule"] = [[0, 100, 12]]
    _shift(records[1], (.01, 0., 0.))
    path.write_text(json.dumps(records[1]))
    assert "one palette" in reference.read_pair(cal)["unavailable"]

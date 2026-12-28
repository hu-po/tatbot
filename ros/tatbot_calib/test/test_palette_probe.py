"""Fixture-local stereo measurements and the station pose used with them."""
import hashlib
import json
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fiducials import tag_model_corners
from tatbot_bridge import station as producer
from tatbot_calib import palette_probe
from tatbot_description import repo_root
from tatbot_motion import probe_geometry, station

BALL = np.array([.0143, -.0521, .0595])


def _tour(offset=0.):
    k = np.array([[600., 0, 640], [0, 600., 360], [0, 0, 1]])
    model = np.vstack((tag_model_corners(.046), BALL + [offset, 0, 0]))
    for i in range(5):
        pair, marks = [], []
        for x in (-.045, .045):
            uv = cv2.projectPoints(model, np.array([.12, .07*i, .3*i]), np.array([x, 0., .21+.01*i]),
                                   k, np.zeros(5))[0][:, 0]
            pair.append({"k": k, "dist": np.zeros(5), "pixels": uv[:4]})
            marks.append(uv[-1])
        yield pair, marks, 10*i


def test_ball_uses_no_fk_depth_or_overhead_and_requires_verification():
    result = palette_probe.solve(list(_tour()), list(_tour(.0003)), .046)
    np.testing.assert_allclose(result["fit"]["tag_ball_m"], BALL, atol=1e-6)
    assert result["verification_gap_m"] == pytest.approx(.0003, abs=1e-6)
    with pytest.raises(ValueError, match="held-out"):
        palette_probe.solve(list(_tour()), list(_tour(.002)), .046)
    with pytest.raises(ValueError, match="three"):
        palette_probe.solve(list(_tour()), list(_tour())[:2], .046)


def test_probe_binds_station_to_tag_and_urdf(tmp_path):
    urdf = tmp_path / "repo/urdf/ultrasound_palette_v1.urdf"
    urdf.parent.mkdir(parents=True)
    shutil.copy(repo_root() / "urdf" / urdf.name, urdf)
    seat = station.palette_from_tag(urdf, require_confirmed=True)
    target = SimpleNamespace(name="palette", ids=[1], edge_m=.046, family="apriltag_36h11")
    original = producer._identity(target, seat, urdf)
    assert "probe_m" not in original
    ball = (seat @ np.r_[BALL, 1.])[:3]
    path = probe_geometry.path(urdf)
    path.parent.mkdir()
    path.write_text(json.dumps({"schema": probe_geometry.SCHEMA, "revision": urdf.stem,
                                    "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
                                    "palette": original, "ball_m": ball.tolist()}))
    measured = producer._identity(target, seat, urdf)
    assert measured != original and measured["probe_m"] == ball.tolist()
    np.testing.assert_allclose(station.ball_in_palette(urdf), ball)
    target.ids = [2]
    with pytest.raises(producer.PaletteMismatchError):
        producer._identity(target, seat, urdf)
    urdf.write_text(urdf.read_text() + "\n")
    with pytest.raises(ValueError, match="fixture"):
        station.ball_in_palette(urdf)


def test_measured_station_retains_independent_depth_check():
    depth = np.eye(4)
    depth[2, 3] = .003
    row = {"placed_by": "depth", "base_from_palette": depth, "corner_pose": np.eye(4)}
    poses, check = producer.measured_poses([row, row], 2)
    np.testing.assert_array_equal(poses[0], np.eye(4))
    assert check["depth_minus_corners_m"] == [0, 0, .003]
    with pytest.raises(producer.UnmeasuredError, match="independent"):
        producer.measured_poses([row, {}], 2)
    depth[2, 3] = .006
    with pytest.raises(producer.UnmeasuredError, match="disagreement"):
        producer.measured_poses([row, row], 2)


@pytest.mark.parametrize("depth_z, placement, height", [(-.011, "corners", 0.), (.011, "depth", .011)])
def test_a_hovering_run_takes_the_higher_of_two_ranges_and_stays_unsettled(depth_z, placement, height):
    depth = np.eye(4)
    depth[2, 3] = depth_z
    row = {"placed_by": "depth", "base_from_palette": depth, "corner_pose": np.eye(4)}
    poses, check = producer.measured_poses([row, row], 2, hover=True)
    assert np.asarray(poses[0])[2, 3] == height
    assert check["placement"] == placement and check["settled"] is False
    depth[2, 3] = 3 * depth_z
    with pytest.raises(producer.UnmeasuredError, match="disagreement"):
        producer.measured_poses([row, row], 2, hover=True)

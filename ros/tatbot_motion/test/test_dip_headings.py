"""Dip headings at a fixed palette placement, with the wrist cameras and their bracket in the collision scene."""
import numpy as np
import pytest

pytest.importorskip("coal")

from tatbot_description import repo_root
from tatbot_description.transforms import rpy_matrix
from tatbot_motion import Kinematics, load_motion, plan_travel, station
from tatbot_motion.collision import PALETTE_BODY_MARGIN_M, Guard
from tatbot_motion.dip import read_cap


@pytest.fixture(scope="module")
def palette_scene():
    repo = repo_root()
    kin, motion = Kinematics.from_repo(repo), load_motion()
    guard = Guard.from_registrations(repo, {"xarm": np.eye(4)}, motion, {"xarm": kin.arm_model.rest})
    # A fixed base-to-palette pose from the heading study. Each cap's seat and the camera mount come from CAD.
    palette = rpy_matrix([0.3294, 0.2805, -0.0311], [0, 0, -0.1297])
    urdf = repo / "urdf/palette.urdf"
    rims = station.inkcap_rims(urdf, repo / "config/palette.yaml", base_from_palette=palette)
    parts = station.station_world_parts(station.parts(palette, rims, urdf), np.eye(4), palette[2, 3])
    caps = [read_cap(repo, name, palette) for name, *_ in rims]
    assert len(caps) == 17
    return kin, motion, guard, parts, caps


@pytest.mark.parametrize("heading", [0, -30, -45])
def test_caps_that_clear_the_station_from_hover_to_rim(palette_scene, heading):
    kin, motion, guard, parts, caps = palette_scene
    # Seed every cap from the same recorded dip posture to compare the same elbow configuration.
    seed = [0.3711, 0.1926, 0.1300, 0.4840, -0.0757, 0.2925, 0.5748]
    refused = set()
    for cap in caps:
        rim = rpy_matrix(cap.base_from_cap[:3, 3] + cap.axis * cap.rim_m, [np.pi, 0, np.radians(heading)])
        hover = rim.copy()
        hover[:3, 3] += 0.008 * cap.axis
        q = kin.solve(hover, seed)
        travel = plan_travel(q_seed=q, base_from_tcp=rim, kin=kin, motion=motion)
        path = np.vstack([q, travel.q])
        margin = motion["clik"]["joint_limit_margin_rad"]
        assert np.all(path >= kin.lower + margin) and np.all(path <= kin.upper - margin), cap.slot
        assert guard.refusal("xarm", path) is None, cap.slot
        gap = guard.scene.parts_clearance("xarm", path, parts, skip=("tool", "tattoo_needle"),
                                          max_step_rad=guard.step_rad)
        if gap.distance_m < PALETTE_BODY_MARGIN_M:
            refused.add(cap.slot)
    # With the wrist square to this palette its camera case and bracket approach the palette camera mount.
    square_refusals = {"inkcap_large_3", "inkcap_medium_3", "inkcap_medium_4",
                       *(f"inkcap_small_{n}" for n in (3, 4, 5, 8, 9, 10))}
    assert refused == (square_refusals if heading == 0 else set())

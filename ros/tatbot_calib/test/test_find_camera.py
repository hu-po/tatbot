"""The registration tour that finds a moved camera first (tatbot_calib.find_camera)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_calib import find_camera, register

K = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
OPTICS = {"k": K, "dist": np.zeros(5), "size": (1280, 720), "run": "last"}
TABLE_Z = -0.20


def looking(at, to) -> np.ndarray:
    """camera <- base for a camera at `at` aimed at `to`."""
    z = np.subtract(to, at) / np.linalg.norm(np.subtract(to, at))
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    base_from_camera = np.eye(4)
    base_from_camera[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    base_from_camera[:3, 3] = at
    return np.linalg.inv(base_from_camera)


LAST = looking((0.20, 0.47, 0.53), (0.28, 0.0, 0.12))
MOVED = looking((0.33, 0.35, 0.42), (0.26, 0.0, 0.05))    # 20 cm off, as on 2026-12-29


@pytest.fixture(scope="module")
def rig():
    repo = register.Path(__file__).resolve().parents[3]
    register._lib(repo)
    from fiducials import load_inventory
    from tatbot_calib import ready
    from tatbot_calib.inspect import VIEW_SELF_MARGIN_M
    from tatbot_description import robot_description
    from tatbot_motion import Kinematics, load_motion
    from tatbot_motion.collision import camera_housing

    kin = Kinematics(robot_description(None, arms=("xarm",)), "xarm")
    target = load_inventory(repo / "config" / "fiducials.json").target(register.wrist_target(repo, "xarm"))
    guard = register.self_guard(repo, kin)
    room = register.Clearance(guard, "xarm", [])

    def housing(camera_from_base):
        return camera_housing(repo, np.linalg.inv(camera_from_base))

    def posture_for(camera_from_base, berth_m):
        return register.Posture(kin, ready, TABLE_Z, lambda q: guard.self_gap("xarm", q),
                                register.berth_from(room, housing(camera_from_base), berth_m, VIEW_SELF_MARGIN_M),
                                tags=target.ids)

    def search(count):
        return find_camera.Search(kin, "xarm", {**OPTICS, "camera_from_base": LAST}, target, TABLE_Z, ready=ready,
                                  motion=load_motion(), posture_for=posture_for, count=count)

    def from_camera(camera_from_base, q):
        return register.Clearance(guard, "xarm", housing(camera_from_base)).keepout_gap(q).raw_m

    return SimpleNamespace(kin=kin, target=target, search=search, from_camera=from_camera)


def drive(rig, search, camera, refused=()):
    """The tour against a camera at `camera`: each hold's (joints, stickers it saw)."""
    from tatbot_motion import load_motion, plan_travel

    arm = SimpleNamespace(q=np.array(rig.kin.arm_model.rest, float))
    arm.joints = lambda: arm.q.copy()
    sightings, rows = [], []
    for i, pose in enumerate(search.holds(sightings, arm)):
        if i in refused:
            continue
        arm.q = np.asarray(plan_travel(q_seed=arm.q, base_from_tcp=pose, kin=rig.kin, motion=load_motion()).q)[-1]
        views = register.predicted_views(rig.kin, "xarm", arm.q, camera, K, OPTICS["dist"], rig.target, OPTICS["size"])
        seen = [tag for tag, (ok, _, _) in views.items() if ok]
        for tag in seen:
            points = register.corner_points(rig.kin, "xarm", arm.q, tag, rig.target.edge_of(tag))
            sightings.append({"hold": i, "tag": tag, "tcp": rig.kin.fk(arm.q), "points": points,
                              "pixels": register._project(camera, points, K, OPTICS["dist"])})
        rows.append((arm.q.copy(), seen))
    return rows


def test_a_moved_camera_is_found_then_shown_the_stickers_from_a_berth(rig, capsys):
    search = rig.search(24)
    rows = drive(rig, search, MOVED, refused=(1,))
    lens = np.linalg.inv(search.found["camera_from_base"])[:3, 3]
    assert np.linalg.norm(lens - np.linalg.inv(MOVED)[:3, 3]) < 0.02 and not search.why
    said = capsys.readouterr().out
    assert "found the camera" in said and "from the last registration's" in said
    after = rows[-15:]
    assert len(rows) >= 20 and sum(bool(seen) for _, seen in after) == len(after)
    assert min(rig.from_camera(MOVED, q) for q, _ in after) > find_camera.BERTHS_M[-1]

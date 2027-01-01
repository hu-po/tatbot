"""A cartridge swap's calibration (tatbot_calib.swap): the pen's end each wrist camera sees moves the tcp across its
axis through that camera's hand-eye, its length kept. A camera that moved on the bracket adopts nothing."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tatbot_calib import geometry, swap, wristcam

pytest.importorskip("cv2")

K = np.array([[651.08, 0.0, 650.44], [0.0, 650.32, 358.05], [0.0, 0.0, 1.0]])
DIST = np.zeros(5)
TCP = np.array([0.0031, -0.0026, 0.0733])   # the installed tcp in the mount, a 3RL's
TOOL = "lutin-3rl-bugpin"


def looking(eye, target) -> np.ndarray:
    """mount <- camera for a camera at `eye` (mount frame) whose optical axis meets `target`."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = np.c_[x, np.cross(z, x), z], eye
    return out


# the bracket's two D405s across the pen from each other, each ~154 mm from the tip
MOUNTS = {"wrist_2": looking(np.array([0.08, 0.0, -0.06]), TCP), "wrist_1": looking(np.array([-0.08, 0.0, -0.06]), TCP)}
GAUGES = {role: wristcam.gauge_record(mount, TCP, "xarm", TOOL) for role, mount in MOUNTS.items()}


def reading(role: str, end_mount, camera: np.ndarray | None = None) -> dict:
    """What read_end gives for a pen's end at `end_mount` seen by the camera that stands at `camera` (its gauge's by
    default)."""
    camera = MOUNTS[role] if camera is None else camera
    tip_cam = (np.linalg.inv(camera) @ np.append(end_mount, 1.0))[:3]
    return {"pixel": geometry.project([tip_cam], K, DIST)[0].tolist(),
            "was_px": geometry.project([GAUGES[role]["tip_cam_m"]], K, DIST)[0].tolist(),
            "apart_px": 0.3, "depth_m": float(tip_cam[2]), "tip_cam_m": tip_cam.tolist()}


def test_the_tcp_moves_across_to_where_the_cameras_see_the_end_and_keeps_its_length():
    end = TCP + [0.0004, -0.0003, 0.0005]   # the new tube's end: across, and 0.5 mm longer
    tcp, tips, lines = swap.measure(GAUGES, {role: reading(role, end) for role in MOUNTS}, TCP)
    assert tcp == pytest.approx([end[0], end[1], TCP[2]], abs=1e-9)
    assert all(tip == pytest.approx(end, abs=1e-9) for tip in tips.values())
    assert "(+0.40, -0.30) mm across" in lines[-1] and "+0.50 mm from the tcp" in lines[-1]


def test_a_camera_moved_on_its_bracket_is_refused():
    """A degree on the bracket puts that camera's tip 2.7 mm off across: nothing is adopted."""
    turned = MOUNTS["wrist_1"].copy()   # turned a degree about the mount's y, where it stands
    turned[:3, :3] = Rotation.from_rotvec(np.radians([0.0, 1.0, 0.0])).as_matrix() @ turned[:3, :3]
    readings = {"wrist_2": reading("wrist_2", TCP), "wrist_1": reading("wrist_1", TCP, turned)}
    with pytest.raises(swap.RefusedError, match="a camera moved on its bracket"):
        swap.measure(GAUGES, readings, TCP)

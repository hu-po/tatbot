"""Wrist D405 mounts: the xArm's dual-D405 bracket carriers on link7."""
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO/'scripts/lib'), str(REPO/'scripts/vision'), str(REPO/'scripts')]
from urdf_kinematics import UrdfChain  # noqa: E402
from wrist_cameras import optical_frames  # noqa: E402


def test_the_xarm_wrist_d405s_move_with_the_arm_and_keep_their_mount_on_link7():
    chain = UrdfChain(REPO/'urdf/xarm7.urdf')
    joints = {'xarm/joint1': .3, 'xarm/joint6': -.4}
    frames = optical_frames(REPO, arm='xarm', stream='color')
    assert sorted(frames) == ['wrist_1', 'wrist_2']
    for frame in frames.values():
        initial = chain.link_pose(frame, {})
        assert np.linalg.norm(chain.link_pose(frame, joints)-initial) > .1
        mount_before = np.linalg.inv(chain.link_pose('xarm/link7', {})) @ initial
        mount_after = np.linalg.inv(chain.link_pose('xarm/link7', joints)) @ chain.link_pose(frame, joints)
        np.testing.assert_allclose(mount_after, mount_before, atol=1e-12)


def test_both_xarm_wrist_d405s_see_the_pen_tip_from_either_side():
    """The bracket's requirement (its wiki page): each camera has the tip about 159-160 mm out along its view. The tip
    is the tool mount plus the 3RL's 73 mm protrusion on link7's axis. The cases mirror each other and the imager in
    the D405 does not, so the tip falls 1.3 deg off D405-2's axis and 5.2 deg off D405-1's."""
    chain = UrdfChain(REPO/'urdf/xarm7.urdf')
    link7 = np.linalg.inv(chain.link_pose('xarm/link7', {}))
    tip = (link7 @ chain.link_pose('xarm/tool_mount', {}))[:3, 3] + [0, 0, 0.073]
    sides = []
    for frame in optical_frames(REPO, arm='xarm', stream='color').values():
        camera = link7 @ chain.link_pose(frame, {})
        x, y, z = camera[:3, :3].T @ (tip - camera[:3, 3])
        assert 0.150 < z < 0.170 and np.degrees(np.arctan2(np.hypot(x, y), z)) < 6.0, (frame, x, y, z)
        sides.append(np.sign(camera[1, 3]))
    assert sorted(sides) == [-1, 1]


@pytest.mark.parametrize('parent', ['xarm/link6', 'right/link_6'])
def test_a_camera_off_its_arms_last_joint_cannot_be_used_as_an_optical_binding(tmp_path, parent):
    for name in ['config/arms.json', 'config/arm-models', 'rust/visiond/config/vision.toml', 'urdf/xarm7.urdf']:
        out = tmp_path/name
        out.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if (REPO/name).is_dir() else shutil.copyfile)(REPO/name, out)
    assert optical_frames(tmp_path, arm='xarm', stream='color')
    path = tmp_path/'urdf/xarm7.urdf'
    tree = ET.parse(path)
    tree.find('.//joint[@name="xarm/realsense2_mount_joint"]/parent').set('link', parent)
    tree.write(path)
    with pytest.raises(ValueError, match='own arm'):
        optical_frames(tmp_path, arm='xarm', stream='color')

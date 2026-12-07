"""Missing or misspelled frames must not silently become identity poses."""

from pathlib import Path

import numpy as np
import pytest
from urdf_kinematics import UrdfChain


def test_unknown_link_cannot_masquerade_as_the_root(tmp_path):
    urdf = tmp_path / 'rig.urdf'
    urdf.write_text('''<robot name="rig">
      <link name="root"/><link name="base"/><link name="tool"/>
      <joint name="mount" type="fixed"><parent link="root"/><child link="base"/>
        <origin xyz="0.1 -0.3 0.2" rpy="0 0 1.5707963267948966"/></joint>
      <joint name="offset" type="fixed"><parent link="base"/><child link="tool"/>
        <origin xyz="0.2 0 0"/></joint></robot>''')
    chain = UrdfChain(urdf)
    np.testing.assert_allclose(chain.link_pose('root'), np.eye(4))
    np.testing.assert_allclose(chain.link_pose('tool')[:3, 3], [.1, -.1, .2])
    for name in ('missing', 'palette_tag', 'right/base_link'):
        with pytest.raises(ValueError, match='unknown URDF link'):
            chain.link_pose(name)


def test_physical_rig_retains_its_frame_and_the_xarm_mount():
    repo = Path(__file__).resolve().parents[2]
    chain = UrdfChain(repo/'urdf/tatbot.urdf')
    mount = UrdfChain(repo/'urdf/xarm7.urdf').link_pose('xarm/base_link')
    center = chain.link_pose('rig_center')
    # +X is forward, +Y is the robot's own left, +Z up; the frame centred midway between the two arm mounts.
    np.testing.assert_allclose(mount[:3, 3], [0, -.2675, 0])
    np.testing.assert_allclose(center, np.eye(4))
    np.testing.assert_allclose((np.linalg.inv(center) @ chain.link_pose('600mm_vertical_top'))[:3, 3],
                               [-.0275, 0, .61])
    # The rig frame is separate from the articulated chain.
    assert not any(name.startswith('xarm/') for name in chain.links)


def test_the_xarms_attachments_follow_its_wrist():
    import xml.etree.ElementTree as ET
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    path = repo/'urdf/xarm7.urdf'
    links = {link.get('name'): link for link in ET.parse(path).getroot().findall('link')}
    assert links['xarm/tattoo_pen'].find('visual') is not None and 'xarm/tattoo_needle' in links
    chain = UrdfChain(path)
    pose = {'xarm/joint2': -.2, 'xarm/joint7': .008}
    for camera in ('xarm/realsense1_link', 'xarm/realsense2_link'):
        mesh = links[camera].find('visual/geometry/mesh')
        assert mesh is not None and mesh.get('filename') == 'meshes/cameras/d405.stl'
        moved = {**pose, 'xarm/joint7': .7}
        assert not np.allclose(chain.link_pose(camera, pose), chain.link_pose(camera, moved))


def test_mimic_uses_multiplier_offset_and_rejects_broken_sources(tmp_path):
    template = '''<robot name="rig"><link name="root"/><link name="drive"/><link name="copy"/>
      <joint name="drive" type="prismatic"><parent link="root"/><child link="drive"/>
        <axis xyz="1 0 0"/>{drive_mimic}</joint>
      <joint name="copy" type="prismatic"><parent link="root"/><child link="copy"/>
        <axis xyz="0 1 0"/><mimic joint="{source}" multiplier="-2" offset="0.01"/>
      </joint></robot>'''
    path = tmp_path/'mimic.urdf'
    path.write_text(template.format(source='drive', drive_mimic=''))
    chain = UrdfChain(path)
    np.testing.assert_allclose(chain.link_pose('copy', {'drive': .03})[:3, 3], [0, -.05, 0])
    np.testing.assert_allclose(chain.link_pose('copy')[:3, 3], [0, .01, 0])
    for source, drive_mimic, message in (
        ('missing', '', 'unknown URDF mimic source'),
        ('drive', '<mimic joint="copy"/>', 'cycle in URDF mimic'),
    ):
        path.write_text(template.format(source=source, drive_mimic=drive_mimic))
        with pytest.raises(ValueError, match=message):
            UrdfChain(path).link_pose('copy')

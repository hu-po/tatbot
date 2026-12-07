"""Configured arms resolve without deriving geometry from their names."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import wrist_cameras
from tatbot_cli import arms

REPO = Path(__file__).resolve().parents[2]


def _configured_arm_config(config):
    registry = json.loads((REPO / 'config/arms.json').read_text())
    registry['arms'] = {'test-arm': registry['arms']['xarm']}
    (config / 'arms.json').write_text(json.dumps(registry))
    shutil.copytree(REPO / 'config/arm-models', config / 'arm-models')


def _configured_vision(tmp_path):
    cameras = [
        {'name': role, 'serial': role, 'role': role, 'group': 'd405',
         'arm': 'test-arm', 'owner_role': 'capture',
         'optical_frame': f'xarm/{prefix}_color_optical_frame',
         'depth_optical_frame': f'xarm/{prefix}_depth_optical_frame'}
        for role, prefix in (('wrist_1', 'realsense1'), ('wrist_2', 'realsense2'))
    ]
    vision = tmp_path / 'rust/visiond/config/vision.toml'
    vision.parent.mkdir(parents=True)
    blocks = []
    for camera in cameras:
        fields = '\n'.join(f'{key} = {json.dumps(value)}' for key, value in camera.items())
        blocks.append('[[cameras.realsense]]\n' + fields + '\n'
                      '[cameras.realsense.color]\nwidth = 640\nheight = 480\nfps_num = 30\nfps_den = 1\n'
                      '[cameras.realsense.depth]\nwidth = 640\nheight = 480\nfps_num = 30\nfps_den = 1\n')
    vision.write_text('\n'.join(blocks))


def configured_repo(tmp_path):
    config = tmp_path / 'config'
    config.mkdir()
    _configured_arm_config(config)
    (tmp_path / 'urdf').mkdir()
    shutil.copyfile(REPO / 'urdf/xarm7.urdf', tmp_path / 'urdf/xarm7.urdf')
    _configured_vision(tmp_path)
    return tmp_path


def test_a_renamed_arm_resolves_its_camera_frames(tmp_path):
    repo = configured_repo(tmp_path)
    assert tuple(arms.load(repo)) == ('test-arm',)
    assert wrist_cameras.capture_roles(repo) == {'test-arm': ('wrist_1', 'wrist_2')}
    assert wrist_cameras.capture_arm(['wrist_1', 'wrist_2'], repo=repo) == 'test-arm'
    assert set(wrist_cameras.optical_frames(repo, arm='test-arm', stream='depth')) == {'wrist_1', 'wrist_2'}


def test_cross_arm_camera_frame_is_refused(tmp_path):
    repo = configured_repo(tmp_path)
    path = repo / 'rust/visiond/config/vision.toml'
    path.write_text(path.read_text().replace('xarm/realsense1_depth_optical_frame',
                                             'other/realsense1_depth_optical_frame', 1))
    with pytest.raises(ValueError, match='another arm'):
        wrist_cameras.optical_frames(repo, arm='test-arm', stream='depth')

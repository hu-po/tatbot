"""One USB owner per camera, with recording views scoped to each arm."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

import wrist_cameras as cameras  # noqa: E402


def write_config(root, entries):
    path = root / 'rust/visiond/config/vision.toml'
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks = []
    for entry in entries:
        lines = ['[[cameras.realsense]]']
        lines += [f'{key} = {json.dumps(value)}' for key, value in entry.items()]
        for stream in ('color', 'depth'):
            lines += [f'[cameras.realsense.{stream}]', 'width = 640', 'height = 480',
                      'fps_num = 30', 'fps_den = 1']
        blocks.append('\n'.join(lines))
    path.write_text('\n'.join(blocks))
    return path


@pytest.fixture
def rig(tmp_path):
    # The xArm wrist cameras, assigned to two synthetic USB owners.
    entries = [
        {'name': 'depth-a', 'serial': 'device-a', 'role': 'wrist_1', 'group': 'd405', 'arm': 'xarm',
         'owner_role': 'lower-cameras', 'optical_frame': 'xarm/realsense1_color_optical_frame',
         'depth_optical_frame': 'xarm/realsense1_depth_optical_frame'},
        {'name': 'depth-b', 'serial': 'device-b', 'role': 'wrist_2', 'group': 'd405', 'arm': 'xarm',
         'owner_role': 'realsense', 'optical_frame': 'xarm/realsense2_color_optical_frame',
         'depth_optical_frame': 'xarm/realsense2_depth_optical_frame'},
    ]
    write_config(tmp_path, entries)
    (tmp_path / 'config').mkdir()
    shutil.copyfile(REPO / 'config/arms.json', tmp_path / 'config/arms.json')
    shutil.copytree(REPO / 'config/arm-models', tmp_path / 'config/arm-models')   # each arm's model names its URDF
    (tmp_path / 'urdf').mkdir()
    shutil.copyfile(REPO / 'urdf/xarm7.urdf', tmp_path / 'urdf/xarm7.urdf')
    (tmp_path / 'config/nodes.json').write_text(json.dumps({
        'capture-a': {'roles': ['lower-cameras'], 'ssh': 'user@lower.invalid'},
        'capture-b': {'roles': ['realsense'], 'ssh': 'user@right.invalid'},
    }))
    return tmp_path, entries


def test_each_capture_owner_selects_only_its_device(rig):
    root, _ = rig
    assert cameras.owned_names(root, 'capture-a') == ['depth-a']
    assert cameras.owned_names(root, 'capture-b') == ['depth-b']
    with pytest.raises(ValueError, match='owns no'):
        cameras.owned_names(root, 'operator')


def test_an_arms_recording_needs_every_one_of_its_cameras_on_this_host(rig):
    root, _ = rig
    with pytest.raises(ValueError, match='another capture host'):
        cameras.for_arm(root, 'xarm', 'capture-b')
    with pytest.raises(ValueError, match="physical camera arm 'other' is not configured"):
        cameras.for_arm(root, 'other', 'capture-a')


def test_two_cameras_on_the_same_physical_arm_remain_supported(rig):
    root, entries = rig
    entries[0].update(owner_role='realsense')
    write_config(root, entries)
    assert len(cameras.for_arm(root, 'xarm', 'capture-b')) == 2
    assert cameras.owned_names(root, 'capture-b') == ['depth-a', 'depth-b']


def test_unknown_mount_allows_raw_capture_but_refuses_arm_observations(rig):
    root, entries = rig
    del entries[0]['arm']
    write_config(root, entries)
    assert cameras.owned_names(root, 'capture-a') == ['depth-a']
    with pytest.raises(ValueError, match='assignment is incomplete'):
        cameras.for_arm(root, 'xarm', 'capture-b')


@pytest.mark.parametrize('field', ['serial', 'name', 'role'])
def test_duplicate_camera_identity_is_rejected(rig, field):
    root, entries = rig
    entries[0][field] = entries[1][field]
    write_config(root, entries)
    with pytest.raises(ValueError, match='distinct'):
        cameras.owned_names(root, 'capture-a')


def test_ambiguous_capture_owner_never_chooses_first_node(rig):
    root, _ = rig
    path = root / 'config/nodes.json'
    mapping = json.loads(path.read_text())
    mapping['other'] = {'roles': ['realsense']}
    path.write_text(json.dumps(mapping))
    with pytest.raises(ValueError, match='exactly one owner'):
        cameras.owned_names(root, 'capture-b')


def _capture_module(root, monkeypatch, name):
    import importlib.util

    pytest.importorskip('numpy')
    spec = importlib.util.spec_from_file_location(name, REPO / 'scripts/vision_capture.py')
    capture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(capture)
    monkeypatch.setattr(capture, 'REPO', root)
    return capture


def test_session_capture_refuses_an_arm_whose_cameras_another_host_owns(rig, monkeypatch):
    root, entries = rig
    capture = _capture_module(root, monkeypatch, 'vision_capture_wrist_test')
    monkeypatch.setenv('TATBOT_NODE', 'capture-b')
    with pytest.raises(SystemExit, match='another capture host'):
        capture.registry_cameras()
    entries[0]['owner_role'] = 'realsense'
    write_config(root, entries)
    assert capture.registry_cameras() == {'wrist_1': 'device-a', 'wrist_2': 'device-b'}


def test_session_capture_uses_the_xarm_wrist_roles(rig, monkeypatch):
    np = pytest.importorskip('numpy')

    root, entries = rig
    capture = _capture_module(root, monkeypatch, 'vision_capture_arm_test')
    # The arm's owner answers for its wrist cameras under their retained roles; a registry role this
    # checkout keeps no geometry for is refused naming the arm, never a default.
    entries[0].update(owner_role='realsense', role='wrist_probe')
    write_config(root, entries)
    monkeypatch.setenv('TATBOT_NODE', 'capture-b')
    assert capture.registry_cameras() == {'wrist_probe': 'device-a', 'wrist_2': 'device-b'}
    out = root / 'fake-xarm'
    assert capture.main(['once', str(out), '--fake']) == 0
    assert (out / 'capture-1.done').is_file()
    with np.load(out / 'capture-1.npz') as arrays:
        assert json.loads(str(arrays['camera_roles'])) == ['wrist_probe', 'wrist_2']
        assert 'depth_wrist_probe' in arrays.files and 'depth_wrist_1' not in arrays.files


@pytest.mark.parametrize('node,expected', [('capture-a', 'depth-a'), ('capture-b', 'depth-b')])
def test_service_passes_an_exact_sensor_selection_before_running_capture(rig, node, expected):
    root, entries = rig
    stage = root / 'release'
    source = stage / 'source'
    scripts = source / 'scripts'
    lib = scripts / 'lib'
    lib.mkdir(parents=True)
    (scripts / 'fleet_service.sh').write_text((REPO / 'scripts/fleet_service.sh').read_text())
    (lib / 'wrist_cameras.py').symlink_to(REPO / 'scripts/lib/wrist_cameras.py')
    (lib / 'tatbot_cli').symlink_to(REPO / 'scripts/lib/tatbot_cli', target_is_directory=True)
    (lib / 'cli_hint.sh').write_text('cli_hint::note() { :; }\n')
    (lib / 'runlog.sh').write_text('runlog::init() { RUN_DIR=/tmp/test-run; }\n'
                                  'runlog::run() { printf "%s\\n" "$@"; }\n')
    (source / 'config').mkdir()
    mapping = json.loads((root / 'config/nodes.json').read_text())
    mapping['router'] = {'roles': ['bus-router'], 'lan': '192.0.2.10'}
    (source / 'config/nodes.json').write_text(json.dumps(mapping))
    shutil.copyfile(REPO / 'config/arms.json', source / 'config/arms.json')
    home = root / 'home'
    home.mkdir()
    write_config(source, entries)
    result = subprocess.run(['bash', str(scripts / 'fleet_service.sh'), 'visiond-d405'],
                            env={**os.environ, 'HOME': str(home), 'TATBOT_NODE': node},
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    argv = result.stdout.splitlines()
    assert argv.count('--sensor') == 1
    assert argv[argv.index('--sensor') + 1] == expected
    assert argv[argv.index('--group') + 1] == 'd405'


def test_live_manifest_puts_both_wrist_cameras_on_the_xarm_under_one_owner():
    """Both D405s ride the xArm's bracket and share a USB owner."""
    entries = cameras.registry(REPO)
    mapping = cameras.nodes.load(REPO)
    assert {c['arm'] for c in entries} == {'xarm'}
    assert len({cameras.owner(c, mapping) for c in entries}) == 1
    assert sorted(cameras.CAPTURE_ROLES['xarm']) == ['wrist_1', 'wrist_2']
    assert cameras.capture_arm(['wrist_2']) == 'xarm'
    assert cameras.capture_arm(['wrist_1', 'wrist_2']) == 'xarm'
    assert cameras.optical_frames(REPO, arm='xarm', stream='color') == {
        'wrist_2': 'xarm/realsense2_color_optical_frame', 'wrist_1': 'xarm/realsense1_color_optical_frame'}
    for roles in ([], ['wrist_left'], ['wrist_2', 'wrist_2'], ['wrist_probe']):
        with pytest.raises(ValueError, match='camera roles'):
            cameras.capture_arm(roles)

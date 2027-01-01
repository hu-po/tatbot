"""Shared palette-tag measurement with actual geometry/optics and synthetic capture transport."""
from __future__ import annotations

import copy
import hashlib
import json
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tatbot_bridge import capture
from tatbot_bridge import station as producer
from tatbot_description import repo_root
from tatbot_motion import station

REPO = repo_root()


@pytest.fixture
def observations(tmp_path, monkeypatch):
    import palette_fit
    from fiducials import load_inventory, tag_model_corners
    from fiducials.detector import FiducialDetector

    repo = tmp_path/'repo'
    for rel in ('config/fiducials.json', 'config/palette.yaml', 'config/palette_geometry.json',
                'urdf/merged_palette_v9.urdf', 'urdf/ultrasound_palette_v1.urdf', 'urdf/rinse.urdf'):
        path = repo/rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((REPO/rel).read_bytes())
    palette_fit.fit(repo, 'ultrasound_palette_v1')   # its record in tmp_path/calib
    pose = station.rpy_matrix([.25, .12, .02], [0, 0, .24])
    base = np.diag([1., -1., -1., 1.])
    base[:3, :3] = Rotation.from_rotvec([.22, -.13, 0]).as_matrix() @ base[:3, :3]
    base[2, 3] = 1.
    registration = repo/'registration.json'
    registration.write_text(json.dumps({'schema': 'tatbot.arm-registration/1', 'arm': 'xarm',
                                        'calibration_id': 'synthetic-bundle', 'world_from_arm_base': base.tolist()}))
    inventory = load_inventory(repo/'config/fiducials.json')
    target = inventory.target('palette')
    rinse_target = inventory.target('rinse')
    model = tag_model_corners(target.edge_m)
    k = np.array([[800., 0, 640], [0, 800., 360], [0, 0, 1.]])
    tag = base @ pose @ station.palette_from_tag(repo/'urdf/ultrasound_palette_v1.urdf')
    camera_corners = (tag @ np.c_[model, np.ones(4)].T)[:3].T
    corners = cv2.projectPoints(camera_corners, np.zeros(3), np.zeros(3), k, np.zeros(5))[0].reshape(4, 2)
    metadata = {'calibration_id': 'synthetic-bundle', 'attributes': {'intrinsics': json.dumps({
        'schema': 'tatbot.camera-intrinsics/1', 'fx': 800, 'fy': 800, 'ppx': 640, 'ppy': 360})}}
    state = SimpleNamespace(repo=repo, pose=pose, base=base, registration=registration, shots=[],
                            corners=corners, target=target, rinse_target=rinse_target, detections=True, closed=False,
                            fault=False, image=np.full((720, 1280, 3), 100, np.uint8), depth=None, metadata=metadata,
                            k=k, rinse_corners=None)

    class Camera:
        def __init__(self, repo):
            assert repo == state.repo

        def capture(self, after):
            if state.fault:
                raise RuntimeError('synthetic capture unavailable')
            shot = {'stamp_ns': max(after, time.time_ns()), 'image': state.image,
                    'metadata': copy.deepcopy(state.metadata), 'depth_m': state.depth}
            state.shots.append(shot)
            return shot

        def close(self):
            state.closed = True

    def detect(*args):
        state.looks += 1
        if not state.detections or state.looks % state.every:
            return []
        return [SimpleNamespace(tag_id=i, corners_px=state.corners) for i in state.target.ids] + \
            ([] if state.rinse_corners is None else
             [SimpleNamespace(tag_id=state.rinse_target.ids[0], corners_px=state.rinse_corners)])
    state.looks, state.every = 0, 1
    detector = SimpleNamespace(detect=detect)
    monkeypatch.setattr(capture, 'Camera', Camera)
    monkeypatch.setattr(FiducialDetector, 'from_inventory', lambda *a, **k: detector)
    return state


def observe(state, tmp_path, shots=3):
    return producer.observe(state.repo, 'xarm', shots, tmp_path/'evidence', state.registration)


def test_shared_producer_places_the_station_and_preserves_exposure_evidence(observations, tmp_path):
    s = observations
    fix = observe(s, tmp_path)
    assert fix.rinse is None and "tag unseen" in fix.detail['rinse']['why']   # no holder in view: the palette alone
    np.testing.assert_allclose(fix.base_from_palette, s.pose, atol=1e-7)
    assert fix.detail['shots'] == 3 and fix.source == 'overhead_tag'
    assert fix.detail['registration_sha256'] == hashlib.sha256(s.registration.read_bytes()).hexdigest()
    assert station.parse_utc(fix.measured_utc) == pytest.approx(s.shots[0]['stamp_ns']/1e9, abs=.001)
    assert s.closed and (tmp_path/'evidence/overhead.jpg').is_file()
    assert json.loads((tmp_path/'evidence/station.json').read_text()) == fix.as_dict()
    rows = [json.loads(row) for row in (tmp_path/'evidence/shots.jsonl').read_text().splitlines()]
    assert all(row['placed_by'] == 'corners' and row['rms_px'] < .001 for row in rows)


def test_the_palette_service_answers_with_the_fix_calibration_writes(observations, tmp_path, monkeypatch):
    """The session dips by what this answers, and stops a run on "wrong_palette" but not on a covered tag."""
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from tatbot_bridge import locate_palette_node
    from tatbot_description import names
    from tatbot_interfaces.srv import LocatePalette

    s = observations
    logs, config = tmp_path/'logs', tmp_path/'stack.yaml'
    config.write_text(f"arms: [xarm]\nhardware: mock\nregistration: {{xarm: {s.registration}}}\n")
    for name, value in (('TATBOT_LOG_ROOT', str(logs)), ('ROS_AUTOMATIC_DISCOVERY_RANGE', 'OFF'),
                        ('RMW_IMPLEMENTATION', 'rmw_fastrtps_cpp')):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(locate_palette_node, 'repo_root', lambda: s.repo)
    rclpy.init(args=['--ros-args', '-p', f'config:={config}'])
    node, spin = locate_palette_node.PaletteLocator(), SingleThreadedExecutor()
    try:
        spin.add_node(node)
        client = node.create_client(LocatePalette, names.LOCATE_PALETTE_SERVICE)
        assert client.wait_for_service(5)

        def ask(timeout_s=30.):
            future = client.call_async(LocatePalette.Request(shots=2, timeout_s=timeout_s))
            spin.spin_until_future_complete(future, 60)
            return future.result(), json.loads(future.result().record_json)

        answer, fix = ask()
        assert answer.ok, answer.message
        saved, = logs.glob('ros-station/2*/station.json')
        assert fix == json.loads(saved.read_text())
        np.testing.assert_allclose(fix['base_from_palette'], s.pose, atol=1e-7)
        s.detections = False
        answer, why = ask()
        assert not answer.ok and why == {'failure': 'unseen'} and 'tag unseen' in answer.message
        taken = len(s.shots)
        answer, why = ask(timeout_s=0.)
        assert not answer.ok and len(s.shots) == taken   # out of time: no picture taken
        import palette_fit
        palette_fit.fit(s.repo, 'merged_palette_v9')
        s.detections = True
        answer, why = ask()
        assert not answer.ok and why == {'failure': 'wrong_palette'}, answer.message
    finally:
        spin.shutdown()
        node.destroy_node()
        rclpy.shutdown()


def _biased_corners_and_true_depth(s):
    s.corners = s.corners.mean(axis=0) + 1.015*(s.corners-s.corners.mean(axis=0))
    tag = s.base @ s.pose @ station.palette_from_tag(s.repo/'urdf/ultrasound_palette_v1.urdf')
    ys, xs = np.mgrid[:s.image.shape[0], :s.image.shape[1]]
    rays = np.stack([(xs-640)/800, (ys-360)/800, np.ones_like(xs)], axis=-1)
    s.depth = ((tag[:3, 2] @ tag[:3, 3]) / (rays @ tag[:3, 2])).astype(np.float32)


def _lean(s, degrees):
    """Lean the palette in view over a level floor: its corners and the depth, 1 mm noisy, each capture its own."""
    s.pose = s.pose.copy()
    s.pose[:3, :3] = Rotation.from_rotvec(np.radians(degrees)*np.array([.6, .8, 0])).as_matrix() @ s.pose[:3, :3]
    tag = s.base @ s.pose @ station.palette_from_tag(s.repo/'urdf/ultrasound_palette_v1.urdf')
    from fiducials import tag_model_corners

    seen = (tag @ np.c_[tag_model_corners(s.target.edge_m), np.ones(4)].T)[:3].T
    s.corners = cv2.projectPoints(seen, np.zeros(3), np.zeros(3), s.k, np.zeros(5))[0].reshape(4, 2)
    _biased_corners_and_true_depth(s)
    s.corners = s.corners.mean(axis=0) + (s.corners-s.corners.mean(axis=0))/1.015
    ys, xs = np.mgrid[:s.image.shape[0], :s.image.shape[1]]
    up, under = s.base[:3, 2], (s.base @ [.25, .12, -.3, 1.])[:3]
    floor = (up @ under) / (np.stack([(xs-640)/800, (ys-360)/800, np.ones_like(xs)], axis=-1) @ up)
    s.depth = np.where(np.hypot(*(np.stack([xs, ys])-s.corners.mean(axis=0)[:, None, None])) < 70, s.depth, floor)
    clean, rng = s.depth, np.random.default_rng(0)
    return lambda: clean + rng.normal(0, .001, clean.shape).astype(np.float32)


@pytest.mark.parametrize('turned', [10., 18., 55.])
def test_a_moved_camera_is_named_and_not_taken_for_a_tilted_palette(observations, tmp_path, turned):
    """On 2026-12-29 a camera moved since its registration read a nearly level palette as leaning 16 to 18 degrees, and
    20 cm high."""
    s = observations
    s.depth = _lean(s, 0.)()
    record = json.loads(s.registration.read_text())
    off = np.eye(4)
    off[:3, :3] = Rotation.from_rotvec(np.radians(turned)*np.array([.8, -.6, 0])).as_matrix()
    record['world_from_arm_base'] = (s.base @ off).tolist()
    s.registration.write_text(json.dumps(record))
    with pytest.raises(producer.UnmeasuredError, match='overhead camera has moved since it was calibrated'):
        observe(s, tmp_path)
    assert not (tmp_path/'evidence/station.json').exists()


@pytest.mark.parametrize("seen", ["wrong", "both", "duplicate"])
def test_conflicting_palette_never_becomes_a_fix(observations, tmp_path, seen):
    from fiducials import load_inventory

    s = observations
    other = load_inventory(s.repo / "config/fiducials.json").target("inkcap_palette")
    assert set(other.ids).isdisjoint(s.target.ids + s.rinse_target.ids)
    s.target = SimpleNamespace(ids={"wrong": other.ids, "both": other.ids + s.target.ids,
                                    "duplicate": s.target.ids * 2}[seen])
    with pytest.raises(producer.PaletteMismatchError, match="expected one"):
        observe(s, tmp_path)
    assert s.closed and not (tmp_path / "evidence/station.json").exists()

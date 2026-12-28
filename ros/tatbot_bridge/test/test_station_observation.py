"""Shared palette-tag measurement with actual geometry/optics and synthetic capture transport."""
from __future__ import annotations

import copy
import hashlib
import json
import time
import xml.etree.ElementTree as ET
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


def _biased_corners_and_true_depth(s):
    s.corners = s.corners.mean(axis=0) + 1.015*(s.corners-s.corners.mean(axis=0))
    tag = s.base @ s.pose @ station.palette_from_tag(s.repo/'urdf/ultrasound_palette_v1.urdf')
    ys, xs = np.mgrid[:s.image.shape[0], :s.image.shape[1]]
    rays = np.stack([(xs-640)/800, (ys-360)/800, np.ones_like(xs)], axis=-1)
    s.depth = ((tag[:3, 2] @ tag[:3, 3]) / (rays @ tag[:3, 2])).astype(np.float32)


def test_aligned_depth_places_the_tag_without_apparent_size_bias(observations, tmp_path):
    s = observations
    _biased_corners_and_true_depth(s)
    fix = observe(s, tmp_path)
    np.testing.assert_allclose(fix.base_from_palette[:3, 3], s.pose[:3, 3], atol=.0001)
    assert fix.detail['placed_by_depth'] == 3


def _lean(s, degrees):
    """Lean the palette in view: its corners and the depth over it, 1 mm noisy, each capture its own."""
    s.pose = s.pose.copy()
    s.pose[:3, :3] = Rotation.from_rotvec(np.radians(degrees)*np.array([.6, .8, 0])).as_matrix() @ s.pose[:3, :3]
    tag = s.base @ s.pose @ station.palette_from_tag(s.repo/'urdf/ultrasound_palette_v1.urdf')
    from fiducials import tag_model_corners

    seen = (tag @ np.c_[tag_model_corners(s.target.edge_m), np.ones(4)].T)[:3].T
    s.corners = cv2.projectPoints(seen, np.zeros(3), np.zeros(3), s.k, np.zeros(5))[0].reshape(4, 2)
    _biased_corners_and_true_depth(s)
    s.corners = s.corners.mean(axis=0) + (s.corners-s.corners.mean(axis=0))/1.015
    clean, rng = s.depth, np.random.default_rng(0)
    return lambda: clean + rng.normal(0, .001, clean.shape).astype(np.float32)


def test_a_palette_leaning_four_degrees_is_measured_as_it_stands(observations, tmp_path, monkeypatch):
    s = observations
    noisy = _lean(s, 4.)
    capture_shot = capture.Camera.capture

    def capture_noisy(camera, after):
        s.depth = noisy()
        return capture_shot(camera, after)

    monkeypatch.setattr(capture.Camera, 'capture', capture_noisy)
    fix = observe(s, tmp_path, shots=8)
    np.testing.assert_allclose(fix.ball, (s.pose @ np.append(station.ball_in_palette(
        s.repo/'urdf/ultrasound_palette_v1.urdf'), 1.))[:3], atol=.001)
    assert fix.detail['lean_deg'] == pytest.approx(4., abs=.3)
    rows = [json.loads(row) for row in (tmp_path/'evidence/shots.jsonl').read_text().splitlines()]
    assert all('lean_deg' in row for row in rows)
    assert max(abs(row['depth_moved_mm'][2]) for row in rows) < 1.5   # the corners' range and the depth's agree


def test_a_palette_leaning_past_the_limit_is_refused(observations, tmp_path):
    s = observations
    s.depth = _lean(s, 12.)()
    with pytest.raises(producer.UnmeasuredError, match='leans 1[12]'):
        observe(s, tmp_path)


def test_one_depth_placement_in_24_shots_refuses_palette_fix(observations, tmp_path, monkeypatch):
    s = observations
    _biased_corners_and_true_depth(s)
    capture_shot = capture.Camera.capture

    def capture_depth_only_once(camera, after):
        shot = capture_shot(camera, after)
        s.depth = None
        return shot

    monkeypatch.setattr(capture.Camera, 'capture', capture_depth_only_once)
    with pytest.raises(producer.UnmeasuredError) as refused:
        observe(s, tmp_path, shots=8)
    evidence = tmp_path/'evidence'
    rows = [json.loads(row) for row in (evidence/'shots.jsonl').read_text().splitlines()]
    assert [row['placed_by'] for row in rows] == ['depth'] + ['corners'] * 23
    assert not (evidence/'station.json').exists()
    assert 'in 1 of 24 shots' in str(refused.value)
    assert '1 by depth, 23 by corners' in str(refused.value)


@pytest.mark.parametrize('change', ['missing', 'schema', 'arm', 'bundle', 'singular', 'tag', 'shots'])
def test_unidentified_or_unusable_observation_inputs_refuse_before_capture(observations, tmp_path, change):
    s = observations
    value = json.loads(s.registration.read_text())
    if change == 'missing':
        s.registration.unlink()
    elif change == 'tag':
        path = s.repo/'urdf/ultrasound_palette_v1.urdf'
        tree = ET.parse(path)
        tree.getroot().set('tag_pose_status', 'nominal')
        tree.write(path)
    elif change != 'shots':
        key = {'schema': 'schema', 'arm': 'arm', 'bundle': 'calibration_id', 'singular': 'world_from_arm_base'}[change]
        value[key] = np.zeros((4, 4)).tolist() if change == 'singular' else (None if change == 'bundle' else 'wrong')
        s.registration.write_text(json.dumps(value))
    with pytest.raises((producer.UnmeasuredError, ValueError)):
        observe(s, tmp_path, shots=1 if change == 'shots' else 3)
    assert not s.shots


@pytest.mark.parametrize('change,match', [('bundle', 'camera bundle'), ('capture', 'unavailable'), ('hidden', 'tag unseen'),
                                        ('dark', 'room may need a light')])
def test_capture_failures_close_transport_and_retain_rows(observations, tmp_path, change, match):
    s = observations
    if change == 'bundle':
        s.metadata['calibration_id'] = 'another-bundle'
    elif change == 'capture':
        s.fault = True
    else:
        s.detections = False
        if change == 'dark':
            s.image.fill(0)
    with pytest.raises((producer.UnmeasuredError, RuntimeError), match=match):
        observe(s, tmp_path)
    assert s.closed and (tmp_path/'evidence/shots.jsonl').is_file()
    assert not (tmp_path/'evidence/station.json').exists()


def test_calibration_delegates_to_the_same_producer_with_its_effective_registration(observations, tmp_path, monkeypatch):
    from tatbot_calib import cli, register

    s = observations
    monkeypatch.setattr(cli, '_stack', lambda repo: {'registration': {'xarm': str(s.registration)}})
    fix = cli.measure(s.repo, 'xarm', 3, tmp_path/'evidence')
    np.testing.assert_allclose(fix.base_from_palette, s.pose, atol=1e-7)
    assert register.Camera is capture.Camera and cli.UnmeasuredError is producer.UnmeasuredError


def test_too_few_placed_shots_keep_it_shooting_up_to_three_times_as_many(observations, tmp_path):
    """2026-10-06: the tag in plain view, a dimming room, 2 and 1 of 8 shots placed it, and the drawing stopped."""
    s = observations
    s.every = 8                                  # the tag found in one look in eight (two looks a shot when unseen)
    fix = observe(s, tmp_path, shots=4)          # two of four needed
    assert len(s.shots) > 4 and np.allclose(fix.base_from_palette, s.pose, atol=1e-7)
    rows = [json.loads(row) for row in (tmp_path/'evidence/shots.jsonl').read_text().splitlines()]
    assert len(rows) == len(s.shots) and sum('base_from_palette' in row for row in rows) == 2
    s.shots.clear()
    s.every, s.looks = 1000, 0
    with pytest.raises(producer.UnmeasuredError, match=r"in 0 of 12 shots"):
        observe(s, tmp_path, shots=4)
    assert len(s.shots) == 12


RINSE = station.rpy_matrix([.02, .30, .004], [0, 0, -.6])   # the holder on the palette's table, 230 mm from it


def test_rinse_reports_split_placements_when_depth_is_insufficient(observations):
    from fiducials import load_inventory

    s = observations
    target = load_inventory(s.repo/'config/fiducials.json').target('rinse')
    holder = producer._RinseView(s.repo, target, json.loads(s.registration.read_text()))
    rows = [{'placed_by': method, 'base_from_rinse': RINSE} for method in ('depth', 'corners', 'corners')]
    pose, detail = holder.fix(rows, s.pose)
    assert pose is None
    assert '1 by depth, 2 by corners' in detail['why']


def _holder_in_view(s):
    """The rinse holder at RINSE in the shots: its tag's corners, and a depth of the table and the tag's deck (the
    clear cup shows in no depth)."""
    from fiducials import tag_model_corners
    from tatbot_motion import rinse

    urdf = s.repo/'urdf/rinse.urdf'
    seat = rinse.frame(urdf, 'rinse_tag')
    tag = s.base @ RINSE @ seat
    corners = (tag @ np.c_[tag_model_corners(.046), np.ones(4)].T)[:3].T
    s.rinse_corners = cv2.projectPoints(corners, np.zeros(3), np.zeros(3), s.k, np.zeros(5))[0].reshape(4, 2)
    ys, xs = np.mgrid[:s.image.shape[0], :s.image.shape[1]]
    rays = np.stack([(xs-640)/800, (ys-360)/800, np.ones_like(xs)], axis=-1).astype(float)
    holder = s.base @ RINSE
    normal, depth = holder[:3, 2], np.full(xs.shape, np.inf)
    # what stands at each height over the holder's underside: (height, centre x in the holder, half width or radius)
    for height, centre, reach in ((0., 0., 9.), (.032, .084, .0316)):   # the table, then the tag's deck over it
        z = (normal @ (holder[:3, 3] + normal*height)) / (rays @ normal)
        local = (np.linalg.inv(holder) @ np.concatenate([rays*z[..., None], np.ones((*z.shape, 1))], -1)[..., None])[..., 0]
        off = np.maximum(abs(local[..., 0]-centre), abs(local[..., 1]))
        depth = np.where((off < reach) & (z < depth), z, depth)
    s.depth = depth.astype(np.float32)


def test_the_same_shots_place_the_rinse_holder_and_say_how_it_stands_from_the_palette(observations, tmp_path):
    s = observations
    _holder_in_view(s)
    fix = observe(s, tmp_path)
    np.testing.assert_allclose(fix.rinse, RINSE, atol=2e-4)
    seen = fix.detail['rinse']
    assert seen['shots'] == 3
    offset = (np.linalg.inv(fix.base_from_palette) @ RINSE @ [.084, 0, .032, 1])[:3]   # the palette as this depth has it
    assert seen['gap_mm'] == pytest.approx(np.hypot(*offset[:2])*1000, abs=.3)
    assert seen['rise_mm'] == pytest.approx(offset[2]*1000, abs=.3)
    assert station.StationFix.from_dict(json.loads((tmp_path/'evidence/station.json').read_text())).rinse is not None


@pytest.mark.parametrize('rinse_in_stretched', [False, True])
def test_stretched_fallback_preserves_raw_rinse_detection(observations, tmp_path, monkeypatch, rinse_in_stretched):
    from fiducials.detector import FiducialDetector

    s = observations
    _holder_in_view(s)
    s.depth = None

    def detect(sensor, image, stamp):
        if image is s.image:
            return [SimpleNamespace(tag_id=s.rinse_target.ids[0], corners_px=s.rinse_corners)]
        found = [SimpleNamespace(tag_id=s.target.ids[0], corners_px=s.corners)]
        if rinse_in_stretched:
            found.append(SimpleNamespace(tag_id=s.rinse_target.ids[0], corners_px=s.rinse_corners + [8., 0.]))
        return found

    monkeypatch.setattr(FiducialDetector, 'from_inventory', lambda *a, **k: SimpleNamespace(detect=detect))
    fix = observe(s, tmp_path)
    np.testing.assert_allclose(fix.base_from_palette, s.pose, atol=1e-7)
    assert fix.rinse is not None
    np.testing.assert_allclose(fix.rinse, RINSE, atol=1e-5)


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


def test_capped_station_requires_its_own_observed_id(observations, tmp_path):
    import palette_fit
    from fiducials import load_inventory

    s = observations
    palette_fit.fit(s.repo, "merged_palette_v9")
    urdf = s.repo / "urdf/merged_palette_v9.urdf"
    with pytest.raises(producer.PaletteMismatchError, match="inkcap_palette"):
        observe(s, tmp_path)
    s.target = load_inventory(s.repo / "config/fiducials.json").target("inkcap_palette")
    tag = s.base @ s.pose @ station.palette_from_tag(urdf)
    from fiducials import tag_model_corners

    xyz = (tag @ np.c_[tag_model_corners(s.target.edge_m), np.ones(4)].T)[:3].T.copy()
    s.corners = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), s.k, np.zeros(5))[0].reshape(4, 2)
    fix = observe(s, tmp_path)
    assert fix.detail["palette_identity"]["target"] == "inkcap_palette"
    np.testing.assert_allclose(fix.base_from_palette, s.pose, atol=1e-7)


def test_station_can_replay_the_depth_used_for_each_palette_observation(observations, tmp_path):
    s = observations
    _biased_corners_and_true_depth(s)
    producer.observe(s.repo, "xarm", 3, tmp_path / "evidence", s.registration, save_depth=True)
    for i, shot in enumerate(s.shots):
        with np.load(tmp_path / "evidence" / f"depth-{i}.npz") as record:
            assert record["stamp_ns"] == shot["stamp_ns"]
            np.testing.assert_array_equal(record["depth_m"], s.depth)

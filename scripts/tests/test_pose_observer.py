"""The body observer: a monocular skeleton placed by the overhead depth, guessed joints never called visible, and
the worker protocol posed speaks."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO/'scripts'), str(REPO/'scripts/lib'), str(REPO/'scripts/vision')]
import pose_observer  # noqa: E402

OBSERVER = REPO/'scripts/vision/pose_observer.py'
CALIBRATION = {'bundle_id': 'b' * 64}
ROBOT = {'calibration_id': 'b' * 64, 'frame': 'world', 'world_from_base': np.eye(4).tolist()}
NAMES = ['Hips', 'LeftArm', 'LeftForeArm', 'LeftHand', 'LeftHandIndex1', 'LeftHandIndex2', 'LeftHandPinky1',
         'LeftHandPinky2', 'LeftLeg', 'LeftShin', 'LeftFoot']
FX = FY = 640.
CX, CY = 640., 360.
TABLE_M, ARM_SKIN_M = 0.75, 0.66
INTRINSICS = [[FX, 0, CX], [0, FY, CY], [0, 0, 1]]


def project(points):
    return np.column_stack((FX * points[:, 0] / points[:, 2] + CX, FY * points[:, 1] / points[:, 2] + CY))


def scene(model_scale=1.07):
    """A forearm and hand resting over a table under the camera, and what a monocular model says of them: every
    joint `model_scale` too far along its ray, the legs guessed across the table, the hips outside the image."""
    depth = np.full((720, 1280), TABLE_M)
    depth[250:330, 300:900] = ARM_SKIN_M                       # the arm's skin, a band across the image
    below = pose_observer.below_skin_m(NAMES)
    truth = np.zeros((len(NAMES), 3))
    for index, u in zip(range(1, 8), (340, 480, 620, 700, 740, 780, 820), strict=True):
        z = ARM_SKIN_M + below[index]
        truth[index] = [(u - CX) * z / FX, (290 - CY) * z / FY, z]
    truth[0] = [-1.2, -0.2, 0.9]                               # hips: off the image's left edge
    for index, v in zip((8, 9, 10), (450, 550, 650), strict=True):   # legs guessed over bare table, far too deep
        truth[index] = [0.1, (v - CY) * 1.05 / FY, 1.05]
    predicted = truth * model_scale
    return depth, truth, predicted, project(predicted)


def test_the_depth_settles_the_scale_and_only_measured_joints_are_visible():
    depth, truth, predicted, pixels = scene()
    fit = pose_observer.anchored(predicted, pixels, depth, NAMES)
    assert fit['scale'] == pytest.approx(1 / 1.07, abs=1e-3) and fit['agreeing'] == 7
    assert [NAMES[i] for i in np.flatnonzero(fit['visible'])] == NAMES[1:8]
    assert np.abs(fit['joints_camera'][1:8] - truth[1:8]).max() < 1e-3
    assert np.isnan(fit['residual_m'][0])                      # the hips have no pixel in the image
    assert fit['residual_m'][8] > 0.2                          # a guessed leg lies far under the table it is drawn on


def test_a_joint_under_something_nearer_is_not_visible():
    depth, _, predicted, pixels = scene()
    u, v = pixels[3].astype(int)
    depth[v - 20:v + 20, u - 20:u + 20] = 0.30                 # the robot's wrist passes over the person's
    fit = pose_observer.anchored(predicted, pixels, depth, NAMES)
    assert not fit['visible'][3] and fit['visible'][[1, 2, 4, 5, 6, 7]].all()


def test_too_few_agreeing_joints_is_no_measurement():
    depth, _, predicted, pixels = scene()
    depth[:] = 0                                               # no depth anywhere
    fit = pose_observer.anchored(predicted, pixels, depth, NAMES)
    assert fit['scale'] is None and not fit['visible'].any()
    depth, _, predicted, pixels = scene(model_scale=2.0)       # a scale outside what a body model gets wrong
    assert pose_observer.anchored(predicted, pixels, depth, NAMES)['scale'] is None


PARENTS = [-1, -1, 1, 2, 3, 4, 3, 6, -1, 8, 9]


def keypoints_of(truth, confidence=0.9):
    """What the 2D detector says of the scene: sure of the arm and hand it sees, unsure of the rest."""
    keypoints = np.column_stack((project(truth), np.full(len(truth), confidence)))
    keypoints[8:, 2] = min(confidence, 0.1)
    return keypoints


def test_a_confident_keypoint_puts_its_joint_where_the_detector_found_it():
    """The body model's hand sits centimetres off in the image; the 2D detector's pixel, lifted to the skin's
    depth under it, is the joint."""
    depth, truth, predicted, pixels = scene()
    predicted[3:8, 0] += 0.03                                  # the model's hand, 30 mm along the arm from the real one
    pixels = project(predicted)
    fit = pose_observer.anchored(predicted, pixels, depth, NAMES)
    assert np.abs(fit['joints_camera'][3:8, 0] - truth[3:8, 0]).min() > 0.02
    pin = pose_observer.pinned(fit, pixels, keypoints_of(truth), depth, NAMES, INTRINSICS, PARENTS)
    assert [NAMES[i] for i in np.flatnonzero(pin['visible'])] == NAMES[1:8]
    assert np.abs(pin['joints_camera'][1:8] - truth[1:8]).max() < 1e-3
    assert np.abs(pin['pixels'][1:8] - project(truth)[1:8]).max() < 1e-6
    assert np.allclose(pin['joints_camera'][8:], fit['joints_camera'][8:])   # a guess stays the model's guess


def test_a_body_model_far_from_the_keypoints_does_not_veto_them():
    """The overhead recording of 2026-11-23: the body model's hands lay a median 68 mm from the confident
    keypoints, its head and feet 350 mm, and a veto on that distance dropped 45% of the hands the detector had
    found. The model's proportions are what it gets right."""
    depth, truth, predicted, pixels = scene()
    fit = pose_observer.anchored(predicted, pixels, depth, NAMES)
    fit['joints_camera'] = fit['joints_camera'] + [0.2, 0.1, 0.0]      # the whole body model, far to one side
    pin = pose_observer.pinned(fit, pixels, keypoints_of(truth), depth, NAMES, INTRINSICS, PARENTS)
    assert [NAMES[i] for i in np.flatnonzero(pin['visible'])] == NAMES[1:8]
    assert np.abs(pin['joints_camera'][1:8] - truth[1:8]).max() < 1e-3


def test_a_keypoint_without_a_plausible_bone_or_an_unsure_one_is_left_out():
    depth, truth, predicted, pixels = scene()
    fit = pose_observer.anchored(predicted, pixels, depth, NAMES)
    keypoints = keypoints_of(truth)
    keypoints[1, :2] += [0, 300]                               # the detector put the shoulder on bare table
    keypoints[5, 2] = 0.2                                      # is unsure of one finger joint
    u, v = keypoints[7, :2].astype(int)
    depth[v - 12:v + 12, u - 12:u + 12] = 0.30                 # and the robot's wrist passes over another
    pin = pose_observer.pinned(fit, pixels, keypoints, depth, NAMES, INTRINSICS, PARENTS)
    assert [NAMES[i] for i in np.flatnonzero(pin['visible'])] == [NAMES[i] for i in (2, 3, 4, 6)]
    assert np.allclose(pin['joints_camera'][[1, 5, 7]], fit['joints_camera'][[1, 5, 7]])
    assert np.allclose(pin['pixels'][[1, 5, 7]], pixels[[1, 5, 7]])


def arm_state(points, wall_ns=1_000_000_000, frame='world'):
    """A `tatbot.arm-state/1` envelope whose links stand at `points`, each the child of the one before."""
    links = []
    for index, point in enumerate(points):
        pose = np.eye(4)
        pose[:3, 3] = point
        links.append({'frame': f'xarm/link{index}', 'parent': f'xarm/link{index - 1}' if index else 'world',
                      'pose': pose.tolist()})
    return {'schema': 'tatbot.arm-state/1', 'stamp': {'mono_ns': 0, 'wall_ns': wall_ns, 'basis': 'ros-clock'},
            'payload': {'arm': 'xarm', 'frame': frame, 'links': links}}


def test_a_keypoint_on_the_arms_link_chain_is_the_arm():
    """The detector guesses a hidden limb onto what covers it: here the robot's wrist lies along the hand."""
    depth, truth, predicted, pixels = scene()
    fit = pose_observer.anchored(predicted, pixels, depth, NAMES)
    chain = arm_state([truth[5] + [0, 0.3, 0], truth[5]])     # a link that ends on a finger joint
    segments = pose_observer.arm_segments([chain], np.eye(4), 1_000_000_000)
    assert len(segments) == 1
    pin = pose_observer.pinned(fit, pixels, keypoints_of(truth), depth, NAMES, INTRINSICS, PARENTS, segments)
    # the joint under the link's end and its two neighbours 43 mm away are the arm; the finger joint beyond them
    # has no bone left and goes with them
    assert pin['on_arm'] == 3 and [NAMES[i] for i in np.flatnonzero(pin['visible'])] == NAMES[1:4]
    assert pose_observer.pinned(fit, pixels, keypoints_of(truth), depth, NAMES, INTRINSICS, PARENTS)['on_arm'] == 0


def test_a_stale_arm_state_or_one_outside_the_world_masks_nothing():
    chain = [[0, 0, 0.5], [0.1, 0, 0.5]]
    late = arm_state(chain, wall_ns=1_000_000_000 + int(2e9))
    assert pose_observer.arm_segments([late], np.eye(4), 1_000_000_000) == []
    assert pose_observer.arm_segments([arm_state(chain, frame='xarm/base_link')], np.eye(4), 1_000_000_000) == []
    assert pose_observer.arm_segments(None, np.eye(4), 1_000_000_000) == []
    moved = np.eye(4)
    moved[:3, 3] = [0, 0, 1.0]
    [(start, end)] = pose_observer.arm_segments([arm_state(chain)], moved, 1_000_000_000)
    assert np.allclose(start, [0.1, 0, 1.5]) and np.allclose(end, [0, 0, 1.5])
    assert pose_observer.on_arm([[0.05, 0.07, 1.5], [0.05, 0.09, 1.5], [np.nan] * 3], [(start, end)]).tolist() == [
        True, False, False]


def test_arm_states_come_from_the_file_the_supervisor_wrote(tmp_path):
    path = tmp_path/'arm-state.json'
    path.write_text(json.dumps([arm_state([[0, 0, 0.5]])]))
    assert pose_observer.read_arm_states(str(path))[0]['payload']['arm'] == 'xarm'
    path.write_text('{"not": "a list"}')
    assert pose_observer.read_arm_states(str(path)) == [] and pose_observer.read_arm_states(None) == []
    assert pose_observer.read_arm_states(str(tmp_path/'absent.json')) == []


def test_a_lone_keypoint_or_a_hand_collapsed_to_a_point_is_no_joint():
    depth, truth, predicted, pixels = scene()
    fit = pose_observer.anchored(predicted, pixels, depth, NAMES)
    keypoints = keypoints_of(truth)
    keypoints[[1, 2, 4, 5, 7], 2] = 0.1                        # only the wrist and one finger joint are sure,
    keypoints[6, :2] = keypoints[3, :2] + 1                    # and the detector put them on one spot
    assert not pose_observer.pinned(fit, pixels, keypoints, depth, NAMES, INTRINSICS, PARENTS)['visible'].any()
    keypoints[6, 2] = 0.1                                      # the wrist alone
    assert not pose_observer.pinned(fit, pixels, keypoints, depth, NAMES, INTRINSICS, PARENTS)['visible'].any()


def test_the_smoother_moves_a_joint_seen_twice_and_starts_a_new_one_where_it_is():
    smooth = pose_observer.Smoother()
    first = smooth(np.zeros((2, 3)), np.array([True, False]))
    second = smooth(np.ones((2, 3)), np.array([True, True]))
    assert first.tolist() == np.zeros((2, 3)).tolist()
    assert second[0].tolist() == [pose_observer.SMOOTHING] * 3 and second[1].tolist() == [1., 1., 1.]


class FakeModel:
    names, parents = NAMES, PARENTS

    def __init__(self, answer):
        self.answer = answer

    def predict(self, image, intrinsics):
        assert np.asarray(intrinsics).tolist() == [[FX, 0, CX], [0, FY, CY], [0, 0, 1]]
        return self.answer


def turn(monkeypatch, answer, depth, root_from_camera=None):
    """One observer turn over a synthetic overhead RGB-D view."""
    frame = {'image': np.zeros((720, 1280, 3), np.uint8), 'depth_m': depth, 'timestamp_ns': 1_000_000_000,
             'camera_model': {'fx': FX, 'fy': FY, 'ppx': CX, 'ppy': CY}}
    monkeypatch.setattr(pose_observer, 'rgbd_frame', lambda f: ({'depth_m': f['depth_m']}, []))
    worker = pose_observer.LiveBody({'calibration': CALIBRATION, 'robot_world': ROBOT, 'observer_epoch': 'test-1'},
                                    model=FakeModel(answer))
    matrix = np.eye(4) if root_from_camera is None else root_from_camera
    worker.capture_reader = lambda path, calibration, robot: {'overhead_depth_color': (frame, matrix)}
    return worker.request({'captures': {'overhead-depth': 'capture'}, 'errors': {}})


def test_a_turn_publishes_the_body_in_the_root_frame(monkeypatch):
    depth, truth, predicted, pixels = scene()
    root_from_camera = np.eye(4)
    root_from_camera[:3, 3] = [0.1, 0.4, 0.6]
    reply = turn(monkeypatch, (predicted, pixels, None, [None] * len(NAMES)), depth, root_from_camera)
    body = reply['body']
    assert reply['schema'] == pose_observer.SCHEMA and reply['motion_authority'] is False
    assert reply['frame'] == 'root' and reply['camera'] == 'overhead_depth_color' and reply['skeleton'] == 'soma77'
    assert reply['joint_names'] == NAMES and len(reply['parents']) == len(NAMES)
    assert body['source'] == 'measured' and body['visible_count'] == 7 and body['capture_ns'] == 1_000_000_000
    assert np.abs(np.asarray(body['joints_m'])[1:8] - (truth[1:8] + [0.1, 0.4, 0.6])).max() < 1e-3
    assert body['residual_m'][0] is None and reply['observer_epoch'] == 'test-1'
    json.dumps(reply, allow_nan=False)


def test_a_turn_with_the_keypoint_detector_publishes_the_pinned_joints_and_pixels(monkeypatch):
    depth, truth, predicted, _ = scene()
    predicted[3:8, 0] += 0.03
    body = turn(monkeypatch, (predicted, project(predicted), keypoints_of(truth), [None] * len(NAMES)), depth)['body']
    assert body['visible_count'] == 7
    assert np.abs(np.asarray(body['joints_m'])[1:8] - truth[1:8]).max() < 1e-3
    assert np.abs(np.asarray(body['pixels'])[1:8] - project(truth)[1:8]).max() < 0.06


def test_a_body_with_no_confirmed_joint_is_lost(monkeypatch):
    """An empty chair the detector took for a person (the camera node, 2026-11-23): the body model answered and
    the depth settled a scale, but the keypoint detector was sure of nothing."""
    depth, truth, predicted, pixels = scene()
    body = turn(monkeypatch, (predicted, pixels, keypoints_of(truth, confidence=0.1), [None] * len(NAMES)), depth)['body']
    assert body == {'source': 'lost', 'reason': 'no joint confirmed'}


def test_no_person_and_no_scale_are_lost_with_the_reason(monkeypatch):
    depth, _, predicted, pixels = scene()
    assert turn(monkeypatch, None, depth)['body'] == {'source': 'lost', 'reason': 'no person detected'}
    body = turn(monkeypatch, (predicted, pixels, None, [None] * len(NAMES)), np.zeros_like(depth))['body']
    assert body['source'] == 'lost' and 'settle the scale' in body['reason']


def test_a_capture_that_fails_to_load_is_lost_not_fatal(monkeypatch):
    worker = pose_observer.LiveBody({'calibration': CALIBRATION, 'robot_world': ROBOT}, model=FakeModel(None))

    def refuse(path, calibration, robot):
        raise ValueError('depth exposure outside display window')

    worker.capture_reader = refuse
    reply = worker.request({'captures': {'overhead-depth': 'capture'}})
    assert reply['body'] == {'source': 'lost', 'reason': 'depth exposure outside display window'}
    assert reply['errors'] == {'overhead-depth': 'depth exposure outside display window'}


@pytest.mark.parametrize('gap', ['empty_captures', 'capture_error', 'rgbd_warning'])
def test_a_lost_turn_resets_the_smoother_before_the_next_measurement(monkeypatch, gap):
    """A lost turn from an empty capture, a failed capture read or an RGB-D warning must reset the smoother just as
    a lost detection does, so a person who moved during the gap is not averaged back toward their old position."""
    depth, truth, predicted, pixels = scene()
    frame = {'image': np.zeros((720, 1280, 3), np.uint8), 'depth_m': depth, 'timestamp_ns': 1_000_000_000,
             'camera_model': {'fx': FX, 'fy': FY, 'ppx': CX, 'ppy': CY}}
    warnings = []
    monkeypatch.setattr(pose_observer, 'rgbd_frame', lambda f: ({'depth_m': f['depth_m']}, list(warnings)))
    model = FakeModel((predicted, pixels, None, [None] * len(NAMES)))
    worker = pose_observer.LiveBody({'calibration': CALIBRATION, 'robot_world': ROBOT}, model=model)

    def good_reader(path, calibration, robot):
        return {'overhead_depth_color': (frame, np.eye(4))}

    worker.capture_reader = good_reader
    assert worker.request({'captures': {'overhead-depth': 'capture'}})['body']['source'] == 'measured'

    if gap == 'empty_captures':
        lost_turn = worker.request({'captures': {}, 'errors': {'overhead-depth': 'no fresh set'}})['body']
    elif gap == 'capture_error':
        def refuse(path, calibration, robot):
            raise ValueError('depth exposure outside display window')

        worker.capture_reader = refuse
        lost_turn = worker.request({'captures': {'overhead-depth': 'capture'}})['body']
        worker.capture_reader = good_reader
    else:
        warnings.append('aligned_color_depth_intrinsics_disagree')
        lost_turn = worker.request({'captures': {'overhead-depth': 'capture'}})['body']
        warnings.clear()
    assert lost_turn['source'] == 'lost'

    shifted_truth = truth.copy()
    shifted_truth[1:8, 0] += 0.12
    shifted_pred = shifted_truth * 1.07
    depth_moved = depth.copy()
    depth_moved[250:330, 300:1100] = ARM_SKIN_M
    frame['depth_m'] = depth_moved
    model.answer = (shifted_pred, project(shifted_pred), None, [None] * len(NAMES))

    resumed = worker.request({'captures': {'overhead-depth': 'capture'}})['body']
    assert resumed['source'] == 'measured'
    assert np.abs(np.asarray(resumed['joints_m'])[1:8] - shifted_truth[1:8]).max() < 1e-3


def test_arm_state_without_links_contributes_no_segments():
    for payload in ({'arm': 'xarm', 'frame': 'world'}, {'arm': 'xarm', 'frame': 'world', 'links': None}):
        state = {'schema': 'tatbot.arm-state/1', 'stamp': {'wall_ns': 1_000_000_000}, 'payload': payload}
        assert pose_observer.arm_segments([state], np.eye(4), 1_000_000_000) == []


def test_the_pinned_model_is_checked_by_size_before_it_is_loaded(tmp_path):
    spec = json.loads(pose_observer.MODEL_SPEC.read_text())
    assert set(spec['entries']) == {'body_pose', 'detector', 'keypoints', 'soma_assets'}
    assert all(len(entry['sha256']) == 64 and entry['source'] in spec['sources'] for entry in spec['files'])
    small = {'entries': {'body_pose': 'weights/a.ckpt'}, 'files': [{'path': 'weights/a.ckpt', 'size': 3}]}
    with pytest.raises(ValueError, match='missing or not its pinned size'):
        pose_observer.checked_model(small, tmp_path)
    (tmp_path/'weights').mkdir()
    (tmp_path/'weights/a.ckpt').write_bytes(b'abc')
    assert pose_observer.checked_model(small, tmp_path) == {'body_pose': tmp_path/'weights/a.ckpt'}


def test_the_surest_detection_is_the_person_not_the_largest_box():
    """What the overhead detector returned with a person seated beside the arm (2026-11-23): the person, and a
    weaker, larger box over the person and the robot. The larger one fitted the skeleton to the robot arm."""
    boxes = [[345, 2, 1263, 537], [343, 1, 820, 253]]
    assert pose_observer.surest_person(boxes, [0.51, 0.89]).tolist() == [343, 1, 820, 253]
    assert pose_observer.surest_person([], []) is None


def test_a_detector_that_cannot_run_on_the_gpu_falls_back_to_the_cpu(monkeypatch, capsys):
    class Detector:
        def __init__(self, path, device):
            self.device = device

        def detect(self, image):
            if self.device != 'cpu':
                raise NotImplementedError('cuDNN is unavailable')
            return [], []

    monkeypatch.setitem(sys.modules, 'onnxruntime', type(sys)('onnxruntime'))
    assert pose_observer.person_detector(Detector, 'model.onnx', 'cuda').device == 'cpu'
    assert 'person detector on the CPU: cuDNN is unavailable' in capsys.readouterr().err
    assert pose_observer.person_detector(Detector, 'model.onnx', 'cpu').device == 'cpu'
    assert capsys.readouterr().err == ''


def test_only_replies_reach_the_supervisor_whatever_a_library_prints(tmp_path):
    """A model library that prints to stdout mid-turn (Warp compiling at the first prediction) put a non-JSON line
    where posed read a reply, and posed restarted its estimator every time a person appeared."""
    script = tmp_path/'worker.py'
    script.write_text(
        'import os, sys\n'
        f'sys.path[:0] = [{str(REPO/"scripts/vision")!r}, {str(REPO/"scripts/lib")!r}]\n'
        'import pose_observer\n'
        'replies = pose_observer.protocol_stream()\n'
        'print("Module compiled")\n'
        'os.write(1, b"native line\\n")\n'
        'print(\'{"ready": true}\', file=replies, flush=True)\n')
    worker = subprocess.run([sys.executable, str(script)], text=True, timeout=60, capture_output=True, check=True)
    assert worker.stdout == '{"ready": true}\n'
    assert 'Module compiled' in worker.stderr and 'native line' in worker.stderr


def test_the_audit_hashes_every_pinned_file(tmp_path):
    (tmp_path/'weights').mkdir()
    (tmp_path/'weights/a.ckpt').write_bytes(b'abc')
    abc = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
    spec = {'files': [{'path': 'weights/a.ckpt', 'sha256': abc}, {'path': 'weights/b.onnx', 'sha256': abc}]}
    assert pose_observer.audit_model(spec, tmp_path) == {'weights/a.ckpt': 'ok', 'weights/b.onnx': 'missing'}
    (tmp_path/'weights/b.onnx').write_bytes(b'abd')
    assert pose_observer.audit_model(spec, tmp_path)['weights/b.onnx'] == 'sha256 differs from the pin'
    audit = subprocess.run([sys.executable, str(OBSERVER), '--audit', str(tmp_path)], text=True, timeout=60,
                           capture_output=True)
    assert audit.returncode == 3 and json.loads(audit.stdout)['weights/body_s240000.ckpt'] == 'missing'


def test_the_worker_refuses_to_start_without_its_model(tmp_path):
    binding = tmp_path / 'binding.json'
    binding.write_text(json.dumps({'calibration': CALIBRATION, 'robot_world': ROBOT, 'model_dir': str(tmp_path)}))
    worker = subprocess.run([sys.executable, str(OBSERVER), str(binding)], text=True, timeout=60, input='',
                            capture_output=True)
    assert worker.returncode != 0 and worker.stdout == '' and 'missing or not its pinned size' in worker.stderr


def test_one_measured_turn_keeps_model_rotations_in_camera_axes(monkeypatch):
    depth, _, predicted, pixels = scene()
    root = np.eye(4)
    root[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    rotations = [None, *([[1., 0., 0., 0.]] * (len(NAMES) - 1))]
    body = turn(monkeypatch, (predicted, pixels, None, rotations), depth, root)['body']
    assert body['joint_rotations_camera_xyzw'] == rotations
    np.testing.assert_allclose(body['world_from_camera_xyzw'], [0, 0, 2**-.5, 2**-.5])


def test_unavailable_or_improper_fk_stays_absent_in_joint_order():
    matrices = np.stack([np.eye(3), np.full((3, 3), np.nan), -np.eye(3), np.zeros((3, 3)), np.diag([-1, -1, 1])])
    assert pose_observer.quaternions_or_null(matrices) == [[0, 0, 0, 1], None, None, None, [0, 0, 1, 0]]

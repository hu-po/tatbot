"""The body observer: a monocular skeleton placed by the overhead depth, guessed joints never called visible, and
the worker protocol posed speaks."""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO/'scripts'), str(REPO/'scripts/lib'), str(REPO/'scripts/vision')]
import pose_observer  # noqa: E402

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


PARENTS = [-1, -1, 1, 2, 3, 4, 3, 6, -1, 8, 9]


def keypoints_of(truth, confidence=0.9):
    """What the 2D detector says of the scene: sure of the arm and hand it sees, unsure of the rest."""
    keypoints = np.column_stack((project(truth), np.full(len(truth), confidence)))
    keypoints[8:, 2] = min(confidence, 0.1)
    return keypoints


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

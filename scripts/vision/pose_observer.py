"""The body observer: each turn, the person in the fixed overhead RGB-D view as a 77-joint SOMA skeleton, with
only the joints the depth confirms marked visible.

The fleet service (`posed`) runs this on the overhead camera's node. A monocular body model (GEM-X Body Pose,
`config/pose-models/gem-x-v1.json`) always answers with a whole body, also for a person the view shows an arm of,
and it knows the body's distance only up to scale. The aligned depth settles both: the skeleton is scaled about the
camera centre (which leaves every joint on its pixel) to the scale most joints' measured depths agree on, and a
joint is `visible` only when it projects inside the image and lies where the depth says skin is. The others are the
model's guess and are published as such. This process opens no device and holds no motion authority: a skeleton is a
number for a consumer to compare, never a permission.
"""

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO/'scripts/lib'), str(REPO/'scripts')]
import rgbd_observer  # noqa: E402
from rgbd_geometry import rgbd_frame  # noqa: E402

ARM_RADIUS_M = rgbd_observer.ARM_RADIUS_M
ARM_STATE_AGE_S = rgbd_observer.ARM_STATE_AGE_S
SMOOTHING = rgbd_observer.SMOOTHING
WINDOW_PX = rgbd_observer.WINDOW_PX
Smoother = rgbd_observer.PointSmoother
arm_segments = rgbd_observer.arm_segments
audit_model = rgbd_observer.audit_model
checked_model = rgbd_observer.checked_model
lift_pixels_to_3d = rgbd_observer.lift_pixels_to_3d
on_arm = rgbd_observer.on_arm
protocol_stream = rgbd_observer.protocol_stream
read_arm_states = rgbd_observer.read_arm_states
skin_depth_m = rgbd_observer.sample_depth_median

SCHEMA = 'tatbot.body-observer-turn/2'
MODEL_SPEC = REPO/'config/pose-models/gem-x-v1.json'
# A joint centre lies under the skin the depth camera measures, by about the limb's radius there (first match). A
# SOMA joint is named for the bone it starts: `Hand` is the wrist, `ForeArm` the elbow, `Arm` the shoulder joint.
DEPTH_BELOW_SKIN_M = (('HandThumb', .008), ('HandIndex', .008), ('HandMiddle', .008), ('HandRing', .008),
                      ('HandPinky', .008), ('Hand', .02), ('ForeArm', .045), ('Arm', .06), ('Shoulder', .05),
                      ('Toe', .02), ('Foot', .035), ('Shin', .05), ('Leg', .075), ('Eye', .02), ('Jaw', .03),
                      ('Head', .09), ('Neck', .06), ('', .10))
AGREE_M = 0.04      # a joint whose scaled depth is this close to the skin under its pixel is seen
MIN_AGREEING = 4    # fewer agreeing joints than this is no measurement of scale
SCALE_RANGE = (0.6, 1.4)
KEYPOINT_CONFIDENCE = 0.5   # a 2D keypoint the detector is at least this sure of is where the joint is in the image
BONE_RANGE = (0.5, 1.5)    # a bone between two lifted keypoints is this many times the body model's bone, or it is
BONE_SLACK_M = 0.015       # not one (the slack is the depth's and the keypoint's noise on a finger's short bones)


def below_skin_m(names):
    """Each joint's centre depth under the skin, from DEPTH_BELOW_SKIN_M."""
    return np.array([next(depth for part, depth in DEPTH_BELOW_SKIN_M if part in name) for name in names])


def depth_scale(predicted_z, measured_z):
    """(the scale about the camera centre most joints agree on, how many agree) or (None, count): each joint with
    a measurement proposes measured/predicted, and the proposal the most joints land within AGREE_M of wins, refined
    to the median of those. A guessed limb lying across the table proposes too, but alone."""
    usable = np.isfinite(measured_z) & (predicted_z > 0.05)
    ratios = measured_z[usable] / predicted_z[usable]
    ratios = ratios[(ratios >= SCALE_RANGE[0]) & (ratios <= SCALE_RANGE[1])]
    if not ratios.size:
        return None, 0
    agree = np.abs(ratios[:, None] * predicted_z[usable] - measured_z[usable]) < AGREE_M
    best = agree[int(np.argmax(agree.sum(axis=1)))]
    count = int(best.sum())
    if count < MIN_AGREEING:
        return None, count
    return float(np.median(measured_z[usable][best] / predicted_z[usable][best])), count


def anchored(joints_camera, pixels, depth_m, names):
    """The model's camera-frame joints placed by the depth: {'scale', 'joints_camera', 'visible',
    'residual_m', 'agreeing'}; scale None and nothing visible when the depth does not settle one."""
    joints = np.asarray(joints_camera, float)
    centre_z = skin_depth_m(depth_m, pixels) + below_skin_m(names)
    scale, agreeing = depth_scale(joints[:, 2], centre_z)
    if scale is None:
        return {'scale': None, 'joints_camera': joints, 'visible': np.zeros(len(joints), bool),
                'residual_m': np.full(len(joints), np.nan), 'agreeing': agreeing}
    placed = joints * scale
    residual = placed[:, 2] - centre_z
    return {'scale': scale, 'joints_camera': placed, 'visible': np.abs(residual) < AGREE_M,
            'residual_m': residual, 'agreeing': agreeing}


def plausible_bones(lifted, reference, candidates, parents):
    """The candidates joined to a neighbouring candidate by a bone of plausible length: the distance between the
    two lifted keypoints against the body model's own bone between those joints (BONE_RANGE, BONE_SLACK_M)."""
    keep = np.zeros(len(candidates), bool)
    for joint in np.flatnonzero(candidates):
        parent = parents[joint]
        if parent < 0 or not candidates[parent]:
            continue
        bone = np.linalg.norm(reference[joint] - reference[parent])
        length = np.linalg.norm(lifted[joint] - lifted[parent])
        if BONE_RANGE[0] * bone <= length <= BONE_RANGE[1] * bone + BONE_SLACK_M:
            keep[joint] = keep[parent] = True
    return keep


def pinned(fit, pixels, keypoints, depth_m, names, intrinsics, parents, arm=(), *, rays=None):
    """`anchored`'s fit with each joint the 2D detector found put where it found it: a confident keypoint lifted
    along its ray to the skin's depth under it, and that joint's centre under the skin, is the joint, at the
    keypoint's pixel. The body model regresses a whole body from the crop, and from the overhead its limbs sit
    centimetres to tens of centimetres off; the 2D detector reads each joint's pixel directly. What the body
    model is right about is the person's proportions, so that is the check: a lifted keypoint stays only when a
    bone to a neighbouring lifted keypoint has a plausible length (`plausible_bones`). One the detector put on
    the table or the robot alone, or a hand it collapsed to a point, has none. With the arm's link chain at the
    capture (`arm`, arm_segments) a keypoint lifted onto the arm is no candidate at all: the detector guesses a
    hidden limb onto whatever covers it. Only pinned joints are visible; every other joint stays the body model's
    guess."""
    keypoints = np.asarray(keypoints, float)
    lifted, centre_z = lift_pixels_to_3d(
        keypoints[:, :2], depth_m, rays=rays, intrinsics=intrinsics, depth_offset_m=below_skin_m(names),
    )
    candidates = (keypoints[:, 2] > KEYPOINT_CONFIDENCE) & np.isfinite(centre_z)
    robot = candidates & on_arm(lifted, arm)
    seen = plausible_bones(lifted, fit['joints_camera'] / fit['scale'], candidates & ~robot, parents)
    return {**fit, 'visible': seen, 'on_arm': int(robot.sum()), 'joints_camera': np.where(seen[:, None], lifted, fit['joints_camera']),
            'pixels': np.where(seen[:, None], keypoints[:, :2], pixels)}


def surest_person(boxes, scores):
    """The detection with the highest score, [x0, y0, x1, y1], or None. Never the largest: beside the person the
    detector also offers a weaker box that spans the person and the robot arm, and a body fitted in that crop
    lands on the arm, whose surface the depth then confirms joint by joint."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    if not len(boxes):
        return None
    return boxes[int(np.argmax(np.asarray(scores, float)))]


def person_detector(detector_type, path, device):
    """The person detector on `device`, proved by one detection; on the CPU, with a line saying why, when the
    ONNX Runtime has no working CUDA provider (seconds a detection there, not tens of milliseconds). PyTorch's
    own CUDA libraries are offered to the runtime first: it does not find them in a venv by itself."""
    import onnxruntime

    try:
        if hasattr(onnxruntime, 'preload_dlls'):
            onnxruntime.preload_dlls()
        detector = detector_type(path, device=device)
        detector.detect(np.zeros((64, 64, 3), np.uint8))
        return detector
    except Exception as error:   # the runtime raises its own types for a provider it cannot run
        print(f'person detector on the CPU: {str(error)[:300]}', file=sys.stderr, flush=True)
        return detector_type(path, device='cpu')


def quaternions_or_null(matrices):
    """One camera-frame xyzw quaternion per valid rotation, in joint_names order."""
    finite = np.flatnonzero(np.isfinite(matrices).all(axis=(1, 2)))
    candidates = matrices[finite]
    gram = candidates.transpose(0, 2, 1) @ candidates
    orthogonal = np.isclose(gram, np.eye(3), atol=1e-4).all(axis=(1, 2))
    valid = finite[orthogonal & (np.linalg.det(candidates) > 0)]
    rows = [None] * len(matrices)
    if valid.size:
        for i, q in zip(valid, Rotation.from_matrix(matrices[valid]).as_quat(), strict=True):
            rows[i] = q.tolist()
    return rows


class JointRotations:
    """Recover the public joints' absolute rest-to-camera rotations from this prediction's SOMA FK."""

    def __init__(self, adapter, names):
        self.names = names
        self.rest_from_catalogue = None
        self.posed = None
        # The pinned predictor returns only joints and vertices from this adapter.
        adapter.register_forward_hook(self.capture)

    def capture(self, adapter, inputs, output):
        import torch

        transforms = output.get('transforms')
        if transforms is None:
            self.posed = None
            return
        self.posed = transforms[0, :, :3, :3].detach()
        if self.rest_from_catalogue is None:
            runtime = adapter.runtime
            public_names = list(runtime.public_joint_names)  # includes the virtual root
            self.indices = [public_names.index(n) for n in self.names]
            # The pin uses absolute local orientations for public FK. Identity and bone
            # scales change its translations, so the neutral rotation blocks are constant.
            # Catalogue vectors are (x, -z, y) in terms of the native SOMA coordinates.
            catalogue_from_native = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
            with torch.inference_mode(), torch.autocast(self.posed.device.type, enabled=False):
                neutral = runtime.pose(self.posed.new_zeros((1, 77, 3), dtype=torch.float32), fk_only=True).transforms
            rest = neutral[0, :, :3, :3].detach().float().cpu().numpy()
            self.rest_from_catalogue = rest.transpose(0, 2, 1) @ catalogue_from_native.T

    def take(self):
        if self.posed is None:
            return [None] * len(self.names)
        matrices = (self.posed.float().cpu().numpy() @ self.rest_from_catalogue)[self.indices]
        self.posed = None
        return quaternions_or_null(matrices)


class GemBody:
    """GEM-X Body Pose on one RGB frame. The person box comes from the model's own detector, refreshed every
    `detect_every` turns: a person at the station moves little, and the detector is the slow part."""

    def __init__(self, files, device='cuda', detect_every=10, keypoints_release_id=None):
        import torch
        from gem.common.detectors import YOLOXONNX
        from gem.inference.pose import load_predictor
        from gem.motion.frontend.joint_sets import SOMA77_NATIVE, soma_observation_profile

        torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))

        profile = soma_observation_profile(SOMA77_NATIVE)
        self.names = list(profile['joint_names'])
        self.parents = [parents[0] if parents else -1 for parents in profile['visibility_parents']]
        self.torch, self.device, self.detect_every = torch, device, detect_every
        self.detector = person_detector(YOLOXONNX, str(files['detector']), device)
        self.predictor, release = load_predictor(str(files['body_pose']), task='body', release='body',
                                                 soma_assets=str(files['soma_assets']), device=device)
        self.rotations = JointRotations(self.predictor.geometry.body_model, self.names)
        self.release_id = release.get('pose_release_id')
        self.keypoints = None
        if 'keypoints' in files:
            from gem.common.pose2d.native77 import load_native77_detector

            self.keypoints = load_native77_detector(str(files['keypoints']), release_id=keypoints_release_id,
                                                    device=device, batch_size=1)
        self.box, self.turn = None, 0

    def person_box(self, bgr):
        """The surest detected person as the model's square crop [cx, cy, size], kept between detections."""
        from gem.common.detectors.tracks import square_crops

        if self.box is None or self.turn % self.detect_every == 0:
            person = surest_person(*self.detector.detect(bgr))
            self.box = None if person is None else np.asarray(square_crops(person[None], 1.2), np.float32).reshape(3)
        self.turn += 1
        return self.box

    def predict(self, bgr, intrinsics):
        """(joints in the camera frame in metres, their pixels, the 2D detector's [x, y, confidence] per joint or
        None without one, rest-to-camera xyzw rotations) or None when no person is detected."""
        box = self.person_box(bgr)
        if box is None:
            return None
        self.rotations.posed = None
        torch = self.torch
        with torch.no_grad(), torch.autocast(self.device.split(':')[0], dtype=torch.float16,
                                             enabled=self.device != 'cpu'):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            out = self.predictor.predict(rgb, torch.as_tensor(box[None]),
                                         torch.as_tensor(intrinsics, dtype=torch.float32))
        keypoints = None
        if self.keypoints is not None:   # its own precision inside: the released detector is not run in fp16
            keypoints = self.keypoints.predict([rgb], torch.as_tensor(box[None]))[0].float().cpu().numpy()
        return (out.joints_camera[0].float().cpu().numpy(), out.keypoints_2d[0].float().cpu().numpy(),
                keypoints, self.rotations.take())


def lost(reason):
    return {'source': 'lost', 'reason': reason}


class LiveBody:
    """The observer one posed service runs: its binding (calibration bundle, identity world, model) and, per
    request, the overhead capture in, the body out."""

    def __init__(self, binding, model=None):
        self.calibration, self.robot = binding['calibration'], binding['robot_world']
        self.provenance = {key: binding.get(key) for key in ('observer_epoch', 'evidence_kind')}
        self.provenance['calibration_id'] = self.calibration.get('bundle_id')
        if model is None:
            spec = json.loads(MODEL_SPEC.read_text())
            model = GemBody(checked_model(spec, binding['model_dir']), binding.get('device', 'cuda'),
                            keypoints_release_id=spec.get('keypoints_release_id'))
            self.provenance['model'] = spec['name']
        self.model, self.smooth, self.sequence, self.arm_states = model, Smoother(), 0, []
        from live_inputs import capture

        self.capture_reader = capture

    def body(self, frame, root_from_camera):
        """One view's body, in the root frame."""
        rgbd, warnings = rgbd_frame(frame)
        if warnings:
            self.smooth.reset()
            return lost('; '.join(warnings))
        model = frame['camera_model']
        intrinsics = [[model['fx'], 0, model['ppx']], [0, model['fy'], model['ppy']], [0, 0, 1]]
        predicted = self.model.predict(frame['image'], intrinsics)
        if predicted is None:
            self.smooth.reset()
            return lost('no person detected')
        joints, pixels, keypoints, rotations = predicted
        fit = anchored(joints, pixels, rgbd['depth_m'], self.model.names)
        if fit['scale'] is None:
            self.smooth.reset()
            return lost(f"depth agrees with {fit['agreeing']} joints, {MIN_AGREEING} settle the scale")
        if keypoints is not None:
            arm = arm_segments(self.arm_states, np.linalg.inv(root_from_camera), frame['timestamp_ns'])
            fit = pinned(fit, pixels, keypoints, rgbd['depth_m'], self.model.names, intrinsics,
                         self.model.parents, arm, rays=rgbd.get('rays'))
            pixels = fit['pixels']
        if not fit['visible'].any():   # a chair or the arm taken for a person: a body nothing confirmed is no body
            self.smooth.reset()
            return lost('no joint confirmed')
        points = self.smooth(fit['joints_camera'], fit['visible'])
        root = points @ root_from_camera[:3, :3].T + root_from_camera[:3, 3]
        return {'source': 'measured', 'capture_ns': int(frame['timestamp_ns']), 'scale': round(fit['scale'], 4),
                'joint_rotations_camera_xyzw': rotations,
                'world_from_camera_xyzw': Rotation.from_matrix(root_from_camera[:3, :3]).as_quat().tolist(),
                'joints_m': np.round(root, 4).tolist(), 'pixels': np.round(pixels, 1).tolist(),
                'visible': fit['visible'].tolist(), 'visible_count': int(fit['visible'].sum()),
                'on_arm_count': fit.get('on_arm', 0),
                'residual_m': [None if not np.isfinite(r) else round(float(r), 4) for r in fit['residual_m']]}

    def request(self, request):
        started = time.perf_counter()
        errors = dict(request.get('errors') or {})
        body, camera = lost('no overhead capture'), None
        self.arm_states = read_arm_states(request.get('arm_state'))
        for source, path in request['captures'].items():
            try:
                views = self.capture_reader(path, self.calibration, self.robot)
                camera, (frame, matrix) = next((name, view) for name, view in views.items() if 'depth_m' in view[0])
                body = self.body(frame, matrix)
            except (OSError, ValueError, KeyError, TypeError, StopIteration, cv2.error) as error:
                errors[source] = str(error) or type(error).__name__
                body = lost(errors[source])
        if body['source'] != 'measured':
            self.smooth.reset()
        self.sequence += 1
        return {'schema': SCHEMA, 'frame': 'root', 'motion_authority': False, 'camera': camera,
                'skeleton': 'soma77', 'joint_names': self.model.names, 'parents': self.model.parents, 'body': body,
                'errors': errors, 'observation_sequence': self.sequence,
                'timings_ms': {'request_total': (time.perf_counter() - started) * 1000}, **self.provenance}


def main():
    from view_assets import read

    cv2.setNumThreads(int(os.environ.get('TATBOT_CV_THREADS', '1')))
    if sys.argv[1] == '--audit':
        report = audit_model(json.loads(MODEL_SPEC.read_text()), sys.argv[2])
        print(json.dumps(report, indent=1))
        raise SystemExit(0 if set(report.values()) == {'ok'} else 3)
    binding = Path(sys.argv[1])
    replies = protocol_stream()
    worker = LiveBody(json.loads(read(binding, 8*1024*1024)))
    print(json.dumps({'ready': True}), file=replies, flush=True)
    while line := sys.stdin.buffer.readline(16*1024+1):
        if len(line) > 16*1024:
            raise ValueError('body observer request exceeds size limit')
        try:
            response = worker.request(json.loads(line))
        except (OSError, ValueError, KeyError, TypeError) as error:
            worker.smooth.reset()
            response = {'schema': SCHEMA, 'frame': 'root', 'motion_authority': False, 'body': lost(str(error)),
                        'error': str(error)}
        print(json.dumps(response, allow_nan=False, separators=(',', ':')), file=replies, flush=True)


if __name__ == '__main__':
    main()

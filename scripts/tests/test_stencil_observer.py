"""The stencil observer: a fiducial-tile print placed by its markers in a fixed RGB-D view, other references refused
by name, and the worker protocol stencild speaks."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO/'scripts'), str(REPO/'scripts/lib'), str(REPO/'scripts/vision')]
import stencil_generate  # noqa: E402
import stencil_observer  # noqa: E402
import stencil_reference  # noqa: E402
from test_fiducial_stencil import forearm_pose, overhead_view  # noqa: E402

OBSERVER = REPO/'scripts/vision/stencil_observer.py'
CALIBRATION = {'bundle_id': 'b' * 64}
ROBOT = {'calibration_id': 'b' * 64, 'frame': 'world', 'world_from_base': np.eye(4).tolist()}


@pytest.fixture
def tile_reference(tmp_path, capsys):
    """The silicone tile's seed 0, generated: its tracking.json."""
    assert stencil_generate.main(['--preset', 'silicone', '--seed', '0', '--output', str(tmp_path / 'tile')]) == 0
    capsys.readouterr()
    return tmp_path / 'tile' / 'tracking.json'


def observed(monkeypatch, tile_reference, camera_from_target, root_from_camera):
    """One observer turn over a synthetic overhead RGB-D view of the tile."""
    image, depth, rays, _ = overhead_view('silicone', camera_from_target)
    frame = {'image': image, 'depth_m': depth, 'timestamp_ns': 1_000_000_000}
    monkeypatch.setattr(stencil_observer, 'rgbd_frame', lambda f: ({'depth_m': f['depth_m'], 'rays': rays}, []))
    surface = stencil_observer.LiveSurface({'references': [str(tile_reference)], 'calibration': CALIBRATION,
                                            'robot_world': ROBOT, 'observer_epoch': 'test-1'})
    surface.capture_reader = lambda path, calibration, robot: {'overhead_depth_color': (frame, root_from_camera)}
    return surface.request({'captures': {'overhead-depth': 'capture'}, 'errors': {}})


def test_a_tile_is_placed_by_its_markers(monkeypatch, tile_reference):
    camera_from_target = np.eye(4)
    camera_from_target[:3, :3] = cv2.Rodrigues(np.array([0.1, -0.05, 0.3]))[0]
    camera_from_target[:3, 3] = [0.02, -0.01, 0.75]
    root_from_camera = np.eye(4)
    root_from_camera[:3, 3] = [0.1, 0.4, 0.6]
    reply = observed(monkeypatch, tile_reference, camera_from_target, root_from_camera)
    [target] = reply['targets']
    assert target['source'] == 'measured' and target['support']['method'] == 'fiducial_markers'
    assert target['support']['markers']['read'] >= 20
    pose = np.asarray(target['world_from_target'])
    truth = root_from_camera @ camera_from_target
    assert np.linalg.norm(pose[:3, 3] - truth[:3, 3]) < 0.0015
    assert target['translation_sigma_m'] >= stencil_observer.TRANSLATION_SIGMA_M
    assert reply['observer_epoch'] == 'test-1'
    manifest = json.loads(tile_reference.read_text())
    assert reply['inventory_sha256'] == hashlib.sha256(json.dumps([manifest['reference_id']]).encode()).hexdigest()


def test_a_small_marker_tile_is_read_in_a_window_about_its_last_placement(monkeypatch, tmp_path, capsys):
    """The forearm tile, read upsampled: after a placement the next turn reads the window about it, and a print
    moved out of that window is found again in the whole frame. The silicone tile keeps no window."""
    assert stencil_generate.main(['--preset', 'forearm', '--seed', '0', '--output', str(tmp_path / 'tile')]) == 0
    capsys.readouterr()
    surface = stencil_observer.LiveSurface({'references': [str(tmp_path / 'tile' / 'tracking.json')],
                                            'calibration': CALIBRATION, 'robot_world': ROBOT})
    [pattern] = surface.windows
    windows, real = [], stencil_observer.tile_stencil.rgbd_pose
    monkeypatch.setattr(stencil_observer.tile_stencil, 'rgbd_pose',
                        lambda *args, **kwargs: windows.append(kwargs.get('roi_xyxy')) or real(*args, **kwargs))
    moved = forearm_pose(0, z=0.5)
    moved[:3, 3] += [0.2, 0.0, 0.0]
    for pose in (forearm_pose(0, z=0.5), forearm_pose(0, z=0.5), moved):
        image, depth, rays, _ = overhead_view('forearm', pose, look='transfer')
        frame = {'image': image, 'depth_m': depth, 'timestamp_ns': 1_000_000_000}
        monkeypatch.setattr(stencil_observer, 'rgbd_frame', lambda f, rays=rays: ({'depth_m': f['depth_m'],
                                                                                  'rays': rays}, []))
        surface.capture_reader = lambda path, calibration, robot, frame=frame: {
            'overhead_depth_color': (frame, np.eye(4))}
        [target] = surface.request({'captures': {'overhead-depth': 'capture'}, 'errors': {}})['targets']
        assert target['source'] == 'measured'
        assert np.linalg.norm(np.asarray(target['world_from_target'])[:3, 3] - pose[:3, 3]) < 0.001
    first, second = windows[1], windows[2]
    assert windows[0] is None and first == second and windows[3] is None   # read in the window, then the frame
    assert (first[2] - first[0]) * (first[3] - first[1]) < 0.1 * 1280 * 720
    assert surface.windows[pattern]['overhead_depth_color'] != first


def pose_at(x, y=0.0, z=0.75):
    pose = np.eye(4)
    pose[:3, 3] = [x, y, z]
    return pose


def sheets_in_view(layout, poses, **view):
    """One overhead view of a sheet at each of `poses` along x: each column of the frame is its nearest sheet's."""
    views = [overhead_view(layout, pose, **view) for pose in poses]
    rays = views[0][2]
    along = np.array([pose[0, 3] for pose in poses])
    nearest = np.argmin(np.abs(rays[0, :, 0] * poses[0][2, 3] - along[:, None]), axis=0)
    columns = np.arange(rays.shape[1])
    image = np.stack([v[0] for v in views])[nearest, :, columns].transpose(1, 0, 2)
    depth = np.stack([v[1] for v in views])[nearest, :, columns].T
    return image, depth, rays


def observed_sheets(monkeypatch, surface, image, depth, rays):
    frame = {'image': image, 'depth_m': depth, 'timestamp_ns': 1_000_000_000}
    monkeypatch.setattr(stencil_observer, 'rgbd_frame', lambda f: ({'depth_m': f['depth_m'], 'rays': rays}, []))
    surface.capture_reader = lambda path, calibration, robot: {'overhead_depth_color': (frame, np.eye(4))}
    return surface.request({'captures': {'overhead-depth': 'capture'}, 'errors': {}})


def test_every_sheet_of_the_print_in_view_is_placed(monkeypatch, tile_reference):
    """Two sheets read the same codes: the target is the one that reads the most, and the other rides in its support
    with a pose and marker corners of its own, whole enough to stand in for it."""
    left, right = pose_at(-0.25), pose_at(0.25)
    image, depth, rays = sheets_in_view('silicone', [left, right])
    image[:, 800:845] = 128                          # the arm over part of the right-hand sheet: the left reads more
    surface = stencil_observer.LiveSurface({'references': [str(tile_reference)], 'calibration': CALIBRATION,
                                            'robot_world': ROBOT})
    [target] = observed_sheets(monkeypatch, surface, image, depth, rays)['targets']
    assert np.linalg.norm(np.asarray(target['world_from_target'])[:3, 3] - left[:3, 3]) < 0.002
    [copy] = target['support']['copies']
    assert np.linalg.norm(np.asarray(copy['world_from_target'])[:3, 3] - right[:3, 3]) < 0.002
    support = copy['support']
    assert 2 <= support['markers']['read'] < target['support']['markers']['read']
    assert len(support['anchor_points_m']) == 4 * support['markers']['read'] == len(support['anchor_pixels'])
    assert copy['translation_sigma_m'] >= stencil_observer.TRANSLATION_SIGMA_M and copy['rotation_sigma_rad'] > 0
    json.dumps(target, allow_nan=False)


def test_a_lone_sheet_has_no_copies(monkeypatch, tile_reference):
    reply = observed(monkeypatch, tile_reference, pose_at(0.0), np.eye(4))
    assert reply['targets'][0]['support']['copies'] == []


def test_a_turn_that_reads_copies_keeps_no_window(monkeypatch, tmp_path, capsys):
    """A window about one sheet would hide the others, so the small-marker tile goes on reading the whole frame."""
    assert stencil_generate.main(['--preset', 'forearm', '--seed', '0', '--output', str(tmp_path / 'tile')]) == 0
    capsys.readouterr()
    surface = stencil_observer.LiveSurface({'references': [str(tmp_path / 'tile' / 'tracking.json')],
                                            'calibration': CALIBRATION, 'robot_world': ROBOT})
    [pattern] = surface.windows
    left, right = forearm_pose(0, z=0.5), forearm_pose(0, z=0.5)
    left[0, 3], right[0, 3] = -0.15, 0.15
    image, depth, rays = sheets_in_view('forearm', [left, right], look='transfer')
    [target] = observed_sheets(monkeypatch, surface, image, depth, rays)['targets']
    assert target['source'] == 'measured' and len(target['support']['copies']) == 1
    assert surface.windows[pattern] == {}


def test_no_view_is_a_lost_target_with_the_reason(tile_reference):
    surface = stencil_observer.LiveSurface({'references': [str(tile_reference)], 'calibration': CALIBRATION,
                                            'robot_world': ROBOT})
    assert surface.windows == {}   # the silicone tile's 18 mm markers: the whole frame, plain reading
    reply = surface.request({'captures': {}, 'errors': {'overhead-depth': 'no fresh set'}})
    [target] = reply['targets']
    assert target['source'] == 'lost' and target['world_from_target'] is None
    assert target['support']['reason'] == 'markers: no fixed RGB-D view; overhead-depth: no fresh set'


def test_a_reference_that_is_not_a_tile_is_refused_by_name(tmp_path, tile_reference):
    manifest = json.loads(tile_reference.read_text())
    manifest.pop('tile')
    manifest['generator'] = {'generator_version': 'coded-fol-1', 'svg_sha256': '0' * 64}
    manifest['pattern_id'] = 'stencil-' + hashlib.sha256(json.dumps(manifest['generator'], sort_keys=True)
                                                         .encode()).hexdigest()
    manifest['reference_id'] = stencil_reference.reference_digest(manifest)
    (tile_reference.parent / 'tracking.json').write_text(json.dumps(manifest))
    surface = stencil_observer.LiveSurface({'references': [str(tile_reference)], 'calibration': CALIBRATION,
                                            'robot_world': ROBOT})
    [target] = surface.request({'captures': {}, 'errors': {}})['targets']
    assert target['pattern_id'] == manifest['pattern_id'] and target['source'] == 'lost'
    assert 'not a fiducial-tile print' in target['support']['reason']

    # A bound refusal describes the identity at the path on this turn, including disappearance and replacement.
    tile_reference.unlink()
    assert surface.targets({}, {}) == []
    manifest['reference_id'] = 'c' * 64
    tile_reference.write_text(json.dumps(manifest))
    [replaced] = surface.targets({}, {})
    assert replaced['reference_id'] == manifest['reference_id'] and replaced['source'] == 'lost'


def test_the_worker_answers_stencild(tmp_path):
    binding = tmp_path / 'binding.json'
    binding.write_text(json.dumps({'references': [], 'calibration': CALIBRATION, 'robot_world': ROBOT,
                                   'observer_epoch': 'e', 'evidence_kind': 'live-rgbd'}))
    worker = subprocess.run([sys.executable, str(OBSERVER), str(binding), str(tmp_path)], text=True, timeout=60,
                            input=json.dumps({'captures': {}, 'errors': {}}) + '\n'
                            + json.dumps({'kind': 'support'}) + '\n', capture_output=True, check=True)
    ready, reply, refused = (json.loads(line) for line in worker.stdout.splitlines())
    assert ready == {'ready': True}
    assert reply['targets'] == [] and reply['motion_authority'] is False and 'timings_ms' in reply
    assert 'not an observer product' in refused['error']


def test_each_marker_id_names_its_four_anchor_points_at_their_own_depth(monkeypatch, tile_reference):
    """The drawing session judges a moved sheet by the same markers' corners as the overhead sees them
    (tatbot_session.geometry.page_marks): support.markers.ids[k] names anchor_points_m[4k:4k+4], in the layout's
    corner order, each on its corner's camera ray (the world is the overhead's colour optical frame) at the depth
    about its own pixel. No plane is published."""
    camera_from_target = np.eye(4)
    camera_from_target[:3, :3] = cv2.Rodrigues(np.array([0.65, -0.05, 0.3]))[0]
    camera_from_target[:3, 3] = [0.02, -0.01, 0.67]
    [target] = observed(monkeypatch, tile_reference, camera_from_target, np.eye(4))['targets']
    tile = stencil_observer.tile_stencil.load(tile_reference.parent)
    ids = target['support']['markers']['ids']
    points = np.asarray(target['support']['anchor_points_m']).reshape(-1, 4, 3)
    assert len(points) == len(ids) == len(set(ids)) >= 2 and 'plane' not in target['support']
    normal, origin = camera_from_target[:3, 2], camera_from_target[:3, 3]
    for i, seen in zip(ids, points, strict=True):
        truth = stencil_observer.tile_stencil.target_corners(tile, i) @ camera_from_target[:3, :3].T + origin
        assert np.abs(seen[:, :2] / seen[:, 2:] - truth[:, :2] / truth[:, 2:]).max() < 1.5e-3   # ~1 px at 645 px
        depth = (normal @ origin) / (seen / seen[:, 2:] @ normal)   # the skin's depth along each corner's ray
        assert np.abs(seen[:, 2] - depth).max() < 1e-4


def test_each_marker_names_where_it_was_read_in_the_overhead_image(monkeypatch, tile_reference):
    """The viewer draws the print's kept markers on the overhead's colour image: support.anchor_pixels[4k:4k+4] are
    marker markers.ids[k]'s corners where the anchor camera read them (pixel centres at integers), each within a
    pixel of the print's corner projected; a lost print reads none."""
    camera_from_target = np.eye(4)
    camera_from_target[:3, :3] = cv2.Rodrigues(np.array([0.3, -0.05, 0.3]))[0]
    camera_from_target[:3, 3] = [0.02, -0.01, 0.7]
    [target] = observed(monkeypatch, tile_reference, camera_from_target, np.eye(4))['targets']
    tile = stencil_observer.tile_stencil.load(tile_reference.parent)
    ids, support = target['support']['markers']['ids'], target['support']
    pixels = np.asarray(support['anchor_pixels']).reshape(-1, 4, 2)
    assert support['anchor_camera'] == 'overhead_depth_color' and len(pixels) == len(ids) >= 10
    k = np.array([[645.0, 0, 639.5], [0, 645.0, 359.5], [0, 0, 1]])   # overhead_view's
    for i, read in zip(ids, pixels, strict=True):
        corners = stencil_observer.tile_stencil.target_corners(tile, i) @ camera_from_target[:3, :3].T
        projected = (corners + camera_from_target[:3, 3]) @ k.T
        assert np.abs(read - projected[:, :2] / projected[:, 2:]).max() < 1.0
    lost = stencil_observer.target('p', {'reference_id': 'r', 'seed': 0}, None, 'no view', 'b')
    assert lost['support']['anchor_pixels'] == []


def test_tiles_sharing_family_and_scale_run_one_full_frame_detection_per_turn(monkeypatch, tmp_path, capsys):
    """One scan for cold tiles, but a placed sheet still wins inside its window when a distant copy appears."""
    from fiducials.detector import FiducialDetector

    refs = []
    for preset in ('silicone-ring', 'forearm-36h11', 'mini-36h11'):
        assert stencil_generate.main(['--preset', preset, '--seed', '0', '--output', str(tmp_path / preset)]) == 0
        refs.append(str(tmp_path / preset / 'tracking.json'))
    capsys.readouterr()
    surface = stencil_observer.LiveSurface({'references': refs, 'calibration': CALIBRATION, 'robot_world': ROBOT})
    pattern = json.loads(Path(refs[-1]).read_text())['pattern_id']
    left, right = pose_at(-0.24, z=0.56), pose_at(0.24, z=0.56)
    first, depth, rays, _ = overhead_view('mini-36h11', left)
    pair, pair_depth, _ = sheets_in_view('mini-36h11', [left, right])
    last, last_depth, _, _ = overhead_view('mini-36h11', right)
    stamps, scans = [], []
    detect = FiducialDetector.detect

    def counted_detect(self, camera, frame, stamp, roi_xyxy=None, **kw):
        scans.append(roi_xyxy)
        return detect(self, camera, frame, stamp, roi_xyxy, **kw)

    def rgbd(frame):
        stamps.append(frame['timestamp_ns'])
        return {'depth_m': frame['depth_m'], 'rays': rays}, []

    monkeypatch.setattr(FiducialDetector, 'detect', counted_detect)
    monkeypatch.setattr(stencil_observer, 'rgbd_frame', rgbd)
    for stamp, (image, z, truth) in enumerate(((first, depth, left), (pair, pair_depth, left),
                                               (last, last_depth, right)), 1):
        scans.clear()
        previous_window = surface.windows[pattern].get('overhead')
        views = {'overhead': ({'image': image, 'depth_m': z, 'timestamp_ns': stamp}, np.eye(4))}
        targets = surface.targets(views, {})
        [sheet] = [t for t in targets if t['source'] == 'measured']
        assert sheet['pattern_id'] == pattern and sheet['support']['copies'] == []
        assert np.linalg.norm(np.asarray(sheet['world_from_target'])[:3, 3] - truth[:3, 3]) < 0.002
        assert all(t['support']['reason'] == 'markers: overhead: no marker of the print read'
                   for t in targets if t['pattern_id'] != pattern)
        assert stamps.count(stamp) == 1
        assert scans.count(None) == 1
        assert [roi for roi in scans if roi is not None] == ([previous_window] if stamp > 1 else [])

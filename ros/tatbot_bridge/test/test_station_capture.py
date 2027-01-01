"""Owner/freshness/alignment checks use the actual frame-set decoder and synthetic bus replies."""
from __future__ import annotations

import copy
import json
import time
from types import SimpleNamespace

import numpy as np
from tatbot_bridge import capture

LENS = {'schema': 'tatbot.camera-intrinsics/1', 'width': 4, 'height': 3, 'fx': 4., 'fy': 4., 'ppx': 1.5, 'ppy': 1.,
        'distortion_model': 'None', 'distortion_coefficients': [0.]*5}
TURN = np.array([[.8, 0., .6], [0., 1., 0.], [-.6, 0., .8]])   # the depth lens in the colour lens's frame
LAID = {'schema': 'tatbot.realsense-native-alignment/1', 'transform': 'color_from_native_depth',
        'rotation_layout': 'column_major', 'translation_units': 'metres', 'aligned_depth_value_axis': 'native_depth_z',
        'color': LENS, 'rotation': TURN.ravel(order='F').tolist(), 'translation': [.01, 0., 0.]}


def wall(z_m):
    """A wall `z_m` before the colour lens as visiond sends it: on the colour's pixels, along the depth lens's axis."""
    v, u = np.mgrid[:3, :4]
    points = z_m*np.stack([(u-1.5)/4, (v-1.)/4, np.ones((3, 4))], -1)
    return np.round((points-LAID['translation']) @ TURN[:, 2]/.0001).astype('<u2')


def packet(*, owner='synthetic-owner', stamp=None, color=True, aligned=True):
    frames, bodies = [], []
    metadata = {'profile': {'width': 4, 'height': 3, 'format': 'bgr8'},
                'timestamps': {'normalized_unix_ns': time.time_ns() if stamp is None else stamp},
                'attributes': {}}
    if color:
        frames.append({'metadata': {**metadata, 'sensor_name': capture.COLOR},
                       'payload': {'color': {'bytes': 36, 'format': 'bgr8'}}})
        bodies.append(np.full((3, 4, 3), 100, np.uint8).tobytes())
    depth = copy.deepcopy(metadata)
    depth.update(sensor_name=capture.DEPTH, profile={'width': 4, 'height': 3, 'format': 'z16'},
                 attributes={'aligned_to': capture.COLOR if aligned else 'other', 'depth_units_m': .0001,
                             'intrinsics': json.dumps(LENS), 'alignment_calibration': json.dumps(LAID)})
    frames.append({'metadata': depth, 'payload': {'depth': {'bytes': 24, 'format': 'z16'}}})
    bodies.append(wall(.1).tobytes())
    header = json.dumps({'magic': 'tatbot-vision-frame-set', 'version': 1,
                         'envelope': {'producer': {'node': owner}}, 'frames': frames}).encode()
    return len(header).to_bytes(4, 'big')+header+b''.join(bodies)


def camera(packets):
    calls = []
    packets = iter(packets)

    def get(topic, **kwargs):
        calls.append((topic, kwargs))
        raw = next(packets)
        return [SimpleNamespace(err=None, ok=SimpleNamespace(payload=SimpleNamespace(to_bytes=lambda: raw)))]

    obj = capture.Camera.__new__(capture.Camera)
    obj.owner = 'synthetic-owner'
    obj.session = SimpleNamespace(get=get)
    return obj, calls


def test_capture_decodes_the_identified_new_aligned_pair():
    after = time.time_ns()-1_000_000_000
    c, calls = camera([packet()])
    value = c.capture(after)
    assert value['stamp_ns'] >= after and value['image'].shape == (3, 4, 3)
    np.testing.assert_allclose(value['depth_m'], .1, atol=1e-4)               # a point's place: the colour lens's axis
    np.testing.assert_allclose(value['depth_sent_m'], wall(.1)*.0001, atol=1e-7)   # a saved file's: as it came
    assert calls[0][0] == capture.OVERHEAD_TOPIC
    assert json.loads(calls[0][1]['payload'])['after_ns'] == after


def test_old_exposure_is_skipped_until_the_owner_supplies_a_new_pair():
    after = time.time_ns()-1_000_000_000
    c, calls = camera([packet(stamp=after-1), packet(stamp=after+1)])
    assert c.capture(after)['stamp_ns'] == after+1 and len(calls) == 2

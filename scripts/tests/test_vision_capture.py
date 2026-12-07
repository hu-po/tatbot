"""Direct wrist capture against SDK frames with a device-specific depth scale."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import vision_capture as capture


@pytest.fixture
def sdk(monkeypatch):
    rs = Mock()
    monkeypatch.setitem(sys.modules, 'pyrealsense2', rs)
    monkeypatch.setattr(capture, 'registry_cameras', lambda: {'wrist_1': 'camera-a', 'wrist_2': 'camera-b'})
    monkeypatch.setattr(capture.wrist_claim, 'Claim', rs.claim)
    return rs


def pipeline(units):
    pipe = Mock()
    profile = pipe.start.return_value
    profile.get_device.return_value.first_depth_sensor.return_value.get_depth_scale.return_value = units
    optics = profile.get_stream.return_value.as_video_stream_profile.return_value
    optics.get_intrinsics.return_value = SimpleNamespace(fx=385., fy=386., ppx=1., ppy=0., width=3, height=1)
    frames = pipe.wait_for_frames.return_value
    frames.get_color_frame.return_value.get_data.return_value = np.full((1, 3, 3), [12, 34, 56], np.uint8)
    frames.get_depth_frame.return_value.get_data.side_effect = (
        np.array([[1500 + k, 0, 65535]], np.uint16) for k in range(capture.MIN_FRAMES))
    return pipe


def test_direct_capture_archives_native_z16_rgb_and_active_profiles(sdk, tmp_path):
    units = [.0001, .00025]
    pipes = [pipeline(unit) for unit in units]
    sdk.pipeline.side_effect = pipes
    assert capture.main(['once', str(tmp_path)]) == 0
    assert sdk.mock_calls[0] == call.claim()
    assert sdk.config.return_value.enable_device.call_args_list == [call('camera-a'), call('camera-b')]
    assert sdk.config.return_value.enable_stream.call_args_list == [
        call(sdk.stream.depth, 640, 480, sdk.format.z16, 30),
        call(sdk.stream.color, 640, 480, sdk.format.rgb8, 30)] * 2
    assert (tmp_path / 'capture-1.done').exists()
    with np.load(tmp_path / 'capture-1.npz') as arrays:
        assert arrays['joints'].shape == (7,)
        for role, unit, pipe in zip(('wrist_1', 'wrist_2'), units, pipes, strict=True):
            pipe.start.return_value.get_stream.assert_called_once_with(sdk.stream.depth)
            assert pipe.wait_for_frames.call_count == capture.DEPTH_FPS + capture.MIN_FRAMES
            pipe.stop.assert_called_once_with()
            assert arrays[f'units_m_{role}'] == unit
            assert arrays[f'intrinsics_{role}'].tolist() == [385., 386., 1., 0., 3., 1.]
            raw = arrays[f'raw_depth_{role}']
            assert raw.dtype == np.uint16 and raw[:, 0, 0].tolist() == list(range(1500, 1508))
            assert arrays[f'depth_{role}'].tolist() == [[1504, 0, 0]]
            assert arrays[f'valid_{role}'].tolist() == [[8, 0, 0]]
            assert arrays[f'temporal_mad_m_{role}'][0, 0] == pytest.approx(2 * unit)
            color = arrays[f'color_{role}']
            assert color.dtype == np.uint8 and color.tolist() == [[[12, 34, 56]] * 3]
    assert sdk.mock_calls[-1] == call.claim().release()


def test_unreadable_scale_closes_both_devices_and_releases_claim(sdk, tmp_path):
    first, second = pipeline(.0001), pipeline(.00025)
    sdk.pipeline.side_effect = [first, second]
    sensor = second.start.return_value.get_device.return_value.first_depth_sensor.return_value
    sensor.get_depth_scale.side_effect = RuntimeError('device disconnected')
    with pytest.raises(RuntimeError, match='device disconnected'):
        capture.main(['once', str(tmp_path)])
    first.stop.assert_called_once_with()
    second.stop.assert_called_once_with()
    assert sdk.mock_calls[-1] == call.claim().release()
    assert not list(tmp_path.iterdir())


def test_capture_refuses_burst_that_wraps_valid_counts(tmp_path):
    cam = SimpleNamespace(role='wrist_1', units_m=.0001, intrinsics=[385., 385., 0., 0., 1, 1],
                          read_depth=lambda: np.array([[1500]], dtype=np.uint16), read_color=lambda: None)

    with pytest.raises(ValueError, match='255'):
        capture.capture([cam], tmp_path, 1, [0.] * 7, 0., frames=256)
    assert not list(tmp_path.iterdir())
    path = capture.capture([cam], tmp_path, 1, [0.] * 7, 0., frames=255)
    with np.load(path) as arrays:
        assert arrays['depth_wrist_1'].item() == 1500
        assert arrays['valid_wrist_1'].item() == 255


def test_cli_refuses_oversized_burst_before_claiming_cameras(sdk, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        capture.main(['once', str(tmp_path), '--frames', '256'])
    assert exc.value.code == 2
    assert '255' in capsys.readouterr().err
    sdk.claim.assert_not_called()


class OwnerList(list):
    def begin_capture(self, frames):
        pass


def make_cam(role, timestamps):
    return SimpleNamespace(
        role=role, units_m=.0001, intrinsics=[385., 385., 0., 0., 1, 1],
        read_depth=lambda: np.array([[1500]], dtype=np.uint16), read_color=lambda: None,
        records=[{'metadata': {'timestamps': {'normalized_unix_ns': t}}} for t in timestamps],
    )


def test_non_overlapping_owner_window_keeps_the_previous_capture(tmp_path):
    existing = tmp_path / 'capture-1.npz'
    existing.write_bytes(b'previous')
    done = tmp_path / 'capture-1.done'
    done.touch()
    disjoint = OwnerList([
        make_cam('wrist_1', [100 + i for i in range(capture.MIN_FRAMES)]),
        make_cam('wrist_2', [500 + i for i in range(capture.MIN_FRAMES)]),
    ])
    with pytest.raises(ValueError, match='do not overlap'):
        capture.capture(disjoint, tmp_path, 1, [0.] * 7, 0., frames=capture.MIN_FRAMES)
    assert existing.read_bytes() == b'previous'
    assert done.exists()


def test_direct_capture_removes_the_window_of_the_owner_capture_it_replaces(tmp_path):
    cam = make_cam('wrist_1', range(1, capture.MIN_FRAMES + 1))
    capture.capture(OwnerList([cam]), tmp_path, 1, [0.] * 7, 1.)
    window = tmp_path / 'capture-1.window.json'
    assert json.loads(window.read_text()) == {'after_ns': 1, 'before_ns': capture.MIN_FRAMES}
    capture.capture([cam], tmp_path, 1, [0.] * 7, 2.)
    assert (tmp_path / 'capture-1.done').exists()
    assert not window.exists()


def test_failed_replacement_leaves_no_done_marker(tmp_path, monkeypatch):
    cam = make_cam('wrist_1', range(1, capture.MIN_FRAMES + 1))
    capture.capture([cam], tmp_path, 1, [0.] * 7, 1.)
    monkeypatch.setattr(capture.os, 'replace', Mock(side_effect=OSError('disk')))
    with pytest.raises(OSError, match='disk'):
        capture.capture([cam], tmp_path, 1, [0.] * 7, 2.)
    assert not (tmp_path / 'capture-1.done').exists()

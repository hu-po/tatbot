"""The pen's end in a wrist camera's own frames (tatbot_calib.seen): found where it holds still over backgrounds that
move, and the fitted mount pinned to it. 2026-11-11: the hand-eye's fit put the tcp 1.7 mm off the pen its frames
showed, and a 3RL's ink landed 4.5-5 mm off its markers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pen_frames import CONE, END, K, color_frames, depth_shots
from tatbot_calib import seen, swap, wristcam

cv2 = pytest.importorskip("cv2")

DIST = np.array([-0.0527, 0.0588, 0.0, 0.0004, -0.0192])
DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("clear", [False, True])
def test_the_pens_end_is_found_where_the_fit_is_off(clear):
    """The fit's tcp 14 px (3.4 mm) off the pen: the end is read from the frames within two pixels, half a millimetre."""
    frames = color_frames(24, clear=clear)
    end = seen.tip(frames, END + [9.0, -11.0], CONE + [9.0, -11.0])
    assert end is not None and np.linalg.norm(end - END) < 2.0


def test_too_few_frames_read_no_end():
    assert seen.tip(color_frames(6), END, CONE) is None


@pytest.mark.parametrize("off", [np.array([-seen.WINDOW_PX - 10.0, END[1]]),
                                 np.array([END[0], -seen.WINDOW_PX - 10.0])])
def test_tip_past_negative_window_margin_returns_none_not_a_negative_slice(off):
    """A predicted tip past -WINDOW_PX must yield an empty window and return None, not negatively slice the image."""
    frames = color_frames(seen.MIN_FRAMES)
    assert seen.tip(frames, off, off - [38.0, -14.0]) is None


def test_a_clear_tubes_end_holds_in_each_half_of_its_frames_read_within_their_whole_outline():
    """A fresh clear 3RL in wrist_2's view, a calib cartridge wrist pass of 2026-11-20 (its 24 frames about the
    end): against the palette's white and grey its end shows in some frames only, and the pass's
    holds look at the palette from much the same places, so a background edge stood by the end in most of the even
    frames, joined the outline and put that half's end 6.5 px off. Read within the whole's outline each half stands
    1.1 px from the whole's end, which is seen.tip's, the pixel wrist_2 read the 7RL's at over four runs."""
    path = next(DATA.glob("wrist2-clear3rl-24frames-*.jpg"))
    origin = np.array([int(v) for v in path.stem.split("-")[-2:]], float)
    mosaic = cv2.imread(str(path))
    n = mosaic.shape[0] // 4
    frames = [mosaic[r * n:(r + 1) * n, c * n:(c + 1) * n] for r in range(4) for c in range(6)]
    tip_px, cone_px = np.array([679.39, 356.72]) - origin, np.array([666.85, 360.32]) - origin
    end, halves = seen.read(frames, tip_px, cone_px)
    assert np.allclose(end, seen.tip(frames, tip_px, cone_px)) and np.linalg.norm(end + origin - [679.65, 358.41]) < 0.05
    assert max(np.linalg.norm(half - end) for half in halves) < swap.SEEN_APART_PX
    assert max(np.linalg.norm(seen.tip(frames[i::2], tip_px, cone_px) - end) for i in (0, 1)) > 5.0


def test_a_half_whose_frames_do_not_show_the_end_still_reads_it_short():
    """What the whole's outline holds and a half lacks still counts against the end: the pen stands 8 px short in 10
    of the even frames, 14 of the 24 show its end, and that half reads it short by as much."""
    frames = color_frames(24, short=tuple(range(0, 20, 2)))
    end, halves = seen.read(frames, END, CONE)
    assert np.linalg.norm(end - END) < 2.0
    assert np.linalg.norm(halves[0] - end) > 5.0 > np.linalg.norm(halves[1] - end)


def test_pinned_images_the_tcp_at_the_pixel_and_keeps_its_depth():
    mount = wristcam._pose(np.array([[0.69, 0.23, -0.68], [0.0, 0.95, 0.32], [0.72, -0.22, 0.66]]),
                           [0.103, -0.052, -0.035])
    mount[:3, :3] = np.linalg.qr(mount[:3, :3])[0]
    tip_mount = np.array([0.0026, -0.0029, 0.0733])
    before = np.linalg.inv(mount)[:3, :3] @ tip_mount + np.linalg.inv(mount)[:3, 3]
    pixel = seen.image([before], K, DIST)[0] + [-7.0, 6.0]
    moved = seen.pinned(mount, tip_mount, pixel, K, DIST)
    after = np.linalg.inv(moved)[:3, :3] @ tip_mount + np.linalg.inv(moved)[:3, 3]
    assert np.allclose(seen.image([after], K, DIST)[0], pixel, atol=1e-3)
    assert after[2] == pytest.approx(before[2])
    assert np.allclose(moved[:3, :3], mount[:3, :3])


def test_the_pens_depth_is_read_at_its_end_and_not_off_the_background():
    """The pen's near side carried to its end, 157.0 mm, with the fit's tip 2.2 mm nearer; a pen pointed 40 deg off
    reads the background beside it, which is no pen's depth."""
    assert seen.depth(depth_shots(12), END, CONE, 0.1548) == pytest.approx(0.157, abs=3e-4)
    turned = END + np.array([[0.77, -0.64], [0.64, 0.77]]) @ (CONE - END)
    assert seen.depth(depth_shots(12), END, turned, 0.1548) is None
    assert seen.depth(depth_shots(4), END, CONE, 0.1548) is None


def test_pinned_takes_the_depth_it_is_given():
    mount = np.eye(4)
    mount[:3, 3] = [0.01, 0.0, -0.08]
    tip_mount = np.array([0.0, 0.0, 0.0733])
    moved = seen.pinned(mount, tip_mount, [660.0, 350.0], K, DIST, 0.157)
    after = np.linalg.inv(moved)[:3, :3] @ tip_mount + np.linalg.inv(moved)[:3, 3]
    assert after[2] == pytest.approx(0.157) and np.allclose(seen.image([after], K, DIST)[0], [660.0, 350.0], atol=1e-3)


def test_pin_moves_the_fits_mount_and_keeps_it_beside():
    """wristcam.pin: the result's mount images the tcp at the pen's end; frames that show no pen keep the fit's."""
    tip_mount = np.array([0.0, 0.0, 0.0733])
    mount = np.eye(4)
    mount[:3, 3] = [0.0, 0.0, -0.08]   # the camera behind the mount, looking along the pen
    record = wristcam.gauge_record(mount, tip_mount, "", "")
    at, cone = seen.image([record["tip_cam_m"], record["cone_end_cam_m"]], K, DIST)
    result = {"mount_from_camera": mount.tolist()}
    line = wristcam.pin(result, color_frames(4), [], tip_mount, K, DIST)
    assert "not made out" in line and np.allclose(result["mount_from_camera"], mount)
    assert np.linalg.norm(at - cone) < 1.0   # the pen points at the camera here: no direction, no end, the fit kept
    assert "not made out" in wristcam.pin(result, color_frames(24), [], tip_mount, K, DIST)


@pytest.mark.parametrize(("count", "readable_halves"), [(12, 0), (23, 1), (24, 2)])
def test_pin_reports_spread_only_when_both_halves_see_the_tip(count, readable_halves):
    frame = np.full((96, 96, 3), 200, np.uint8)
    cv2.line(frame, (12, 48), (48, 48), (25, 25, 25), 3)
    k = np.array([[500., 0., 48.], [0., 500., 48.], [0., 0., 1.]])
    camera_from_mount = wristcam._pose([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], [0, 0, 0.15])
    result = {"mount_from_camera": np.linalg.inv(camera_from_mount).tolist()}
    line = wristcam.pin(result, [frame] * count, [], np.zeros(3), k, np.zeros(5))
    candidate = json.loads(json.dumps(result, allow_nan=False))
    assert candidate["tip_seen_px"] is not None
    if readable_halves == 2:
        assert candidate["tip_seen_apart_px"] == pytest.approx(0.0)
    else:
        assert candidate["tip_seen_apart_px"] is None
        assert f"{readable_halves} of 2 halves" in line


@pytest.mark.parametrize("apart", [6.1, None])
def test_pin_keeps_the_fitted_mount_for_an_unreliable_tip_pixel(monkeypatch, apart):
    tip = np.array([0.0, 0.0, 0.15144])
    mount = np.eye(4)
    result = wristcam.gauge_record(mount, tip, "xarm", "pen")
    halves = [END, None if apart is None else END + [apart, 0.0]]
    monkeypatch.setattr(seen, "read", lambda *args: (END, halves))
    monkeypatch.setattr(seen, "depth", lambda *args: None)

    line = wristcam.pin(result, [], [], tip, K, DIST)

    assert np.array_equal(result["mount_from_camera"], mount)
    assert np.array_equal(result["tip_cam_m"], tip)
    if apart is None:
        assert result["tip_seen_apart_px"] is None
    else:
        assert result["tip_seen_apart_px"] == pytest.approx(apart)
    assert "fit" in line and ("6.1 px" if apart else "1 of 2 halves") in line

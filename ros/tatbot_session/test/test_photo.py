"""The picture of a drawing for the person who asked: the pen off it, on the page where the skin is now."""
import numpy as np
import pytest
from tatbot_session import inspect as ins
from tatbot_session import photo
from tatbot_session.limb_constellation import RefusedError

PROGRAM = {"ops": [{"op": "stroke", "id": "s0", "points_m": [[0.014, 0.015], [0.027, 0.027]]}, {"op": "dip"}]}
K = np.array([[650.0, 0.0, 640.0], [0.0, 650.0, 360.0], [0.0, 0.0, 1.0]])


def _square(x, y, z=0.05, half=0.006):
    return [[x - half, y + half, z], [x + half, y + half, z], [x + half, y - half, z], [x - half, y - half, z]]


STICKERS = {421: _square(0.38, 0.08), 422: _square(0.40, 0.02), 423: _square(0.33, 0.05)}
PAGE = {"constellation": {"reference": {"corners_base": {str(m): c for m, c in STICKERS.items()}}}}


def test_a_view_aside_sees_the_design_the_pen_covered():
    page = np.eye(4)
    covered = np.zeros((720, 1280), bool)
    covered[360:, 600:680] = True                     # the pen, from the frame's foot to its middle
    see = photo.seen_by(PROGRAM, page, K, np.zeros(5), covered)
    centre = np.mean(photo.design_box(PROGRAM), axis=0)

    def view(aside):
        return see(ins.look_at(page, centre + aside, tilt_rad=0.0, azimuth_rad=0.0, distance_m=0.2))
    seen = [view(np.array(a)) for a in photo.around()]
    assert seen[0] < 81 and max(seen) == 81           # straight at it the pen hides some; some view aside, none


def test_the_page_follows_the_stickers_since_the_set_up_or_refuses():
    used = np.eye(4)
    used[:3, 3] = [0.36, 0.02, 0.07]
    turn = np.radians(5.0)
    moved = np.eye(4)
    moved[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    moved[:3, 3] = [0.01, -0.02, 0.003]
    now = {m: (np.asarray(c) @ moved[:3, :3].T + moved[:3, 3]).tolist() for m, c in STICKERS.items()}
    assert np.allclose(photo.page_now(PAGE, used, [now, now]), moved @ used, atol=1e-9)
    assert np.allclose(photo.page_now({}, used, []), used)           # a page no stickers placed stands where it was
    with pytest.raises(RefusedError, match="sees 1 of the drawing's 3 stickers"):
        photo.page_now(PAGE, used, [{421: STICKERS[421]}])
    apart = {**STICKERS, 422: _square(0.43, 0.02)}
    with pytest.raises(RefusedError, match="no longer stand"):
        photo.page_now(PAGE, used, [apart])


def test_the_picture_is_cut_to_the_design():
    extent, scale = ins.page_extent((0.10, 0.10), more_m=0.0), 10.0
    image = np.zeros((1000, 1000, 3), np.uint8)
    u, v = ins.to_image_px([[0.0205, 0.021]], extent, scale)[0].astype(int)
    image[v, u] = 255
    cut = photo.crop(image, PROGRAM, extent, scale)
    assert cut.shape[:2] == pytest.approx((400, 400), abs=2)          # 40 mm, the least
    assert np.argwhere(cut[:, :, 0]).mean(axis=0) == pytest.approx([200, 200], abs=2)
    with pytest.raises(ValueError, match="no strokes"):
        photo.crop(image, {"ops": []}, extent, scale)

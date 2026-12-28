"""A design goes on bare skin near a head's crown, clear of its stickers and of what is drawn there."""
import numpy as np
import pytest
from tatbot_session import head_patch

R, CENTRE = 0.0865, np.array([0.38, 0.03, -0.015])


def dome(ink=None):
    """A head as the overhead sees it: its points, their colours shading smoothly over it, `ink(xy)` where it is drawn on."""
    g = np.arange(-0.08, 0.08, 0.0007)
    xy = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    xy = xy[np.hypot(*xy.T) < 0.08]
    points = CENTRE + np.c_[xy, np.sqrt(R**2 - (xy**2).sum(1))]
    lab = np.c_[215 - 300 * np.hypot(*xy.T), 130 + 60 * xy[:, 0], 134 - 150 * xy[:, 1]]
    if ink is not None:
        lab[ink(xy)] = (120, 135, 90)
    return points, lab


def sticker(x, y, side=0.012):
    c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * side / 2 + [x, y]
    return CENTRE + np.c_[c, np.sqrt(R**2 - (c**2).sum(1))]


STICKERS = {m: sticker(0.05, y) for m, y in ((421, 0.03), (422, 0.0), (423, -0.03))}


def in_base(found):
    return (np.asarray(found["frame"]) @ [*(np.asarray(found["at_mm"]) / 1e3), 0, 1])[:2] - CENTRE[:2]


def test_a_blank_head_takes_the_design_at_its_crown_standing_away_from_the_stickers():
    found = head_patch.place(*dome(), STICKERS, (0.018, 0.018))
    assert np.hypot(*in_base(found)) < 0.003 and found["tilt_deg"] < 3
    frame = np.asarray(found["frame"])
    assert np.allclose(frame[:3, 3], CENTRE + [0, 0, R], atol=1e-3) and np.allclose(frame[:3, 2], [0, 0, 1])
    assert np.allclose(frame[:3, 1], [-1, 0, 0], atol=0.02) and np.isclose(np.linalg.det(frame[:3, :3]), 1)


def test_a_drawn_crown_moves_the_design_to_bare_skin_clear_of_the_stickers():
    found = head_patch.place(*dome(lambda xy: np.hypot(*xy.T) < 0.018), STICKERS, (0.012, 0.012))
    at = in_base(found)
    assert np.hypot(*at) > 0.018 + 0.006
    assert all(np.hypot(*(at - (c.mean(0)[:2] - CENTRE[:2]))) > 0.0155 for c in STICKERS.values())


def test_of_two_bare_flanks_the_one_away_from_the_stickers_is_taken():
    """The nearer flank beside a sticker has it under the arm while it draws; the other keeps it in view."""
    grid, cell = 0.06, head_patch.CELL_M
    x = (np.arange(int(2 * grid / cell)) + 0.5) * cell - grid
    bare = np.zeros((len(x), len(x)), bool)
    bare[np.ix_(np.abs(x) < 0.012, (np.abs(x - 0.025) < 0.012) | (np.abs(x + 0.030) < 0.012))] = True
    half = np.array([0.006, 0.006])
    sticker_at = [(np.array([0.055, 0.0]), np.array([0.010, 0.010]))]
    assert head_patch._nearest_clear(bare, grid, grid, sticker_at, half)[0] < -0.015
    assert head_patch._nearest_clear(bare, grid, grid, [(np.array([0.0, 0.2]), np.zeros(2))], half)[0] > 0.015


def test_no_room_names_the_size_that_fits_and_a_stray_or_a_table_is_no_head():
    with pytest.raises(head_patch.NoPlaceError, match="mm this design would fit"):
        head_patch.place(*dome(lambda xy: np.hypot(*xy.T) < 0.035), STICKERS, (0.05, 0.05))
    with pytest.raises(head_patch.NoPlaceError, match="fewer than two"):
        head_patch.place(*dome(), {421: STICKERS[421], 420: STICKERS[421] - [0, 0, 0.2]}, (0.018, 0.018))
    points, lab = dome()
    points[:, 2] = 0.0
    with pytest.raises(head_patch.NoPlaceError, match="not shaped like a head"):
        head_patch.place(points, lab, STICKERS, (0.018, 0.018))

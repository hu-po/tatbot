"""The rinse holder's geometry (tatbot_motion.rinse): its frames, its keep-outs and its place against the palette."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tatbot_description.transforms import rpy_matrix
from tatbot_motion import rinse
from tatbot_motion.dip import read_cap, station_of
from tatbot_motion.station import StaleStationError, StationFix, inkcap_rims, palette_files

REPO = Path(__file__).resolve().parents[3]
URDF = REPO / rinse.URDF
pytestmark = pytest.mark.usefixtures("use_capped_palette")


def test_the_cup_is_a_slot_on_the_holder_and_no_cap_of_the_palette(capped_repo):
    urdf, palette = palette_files(capped_repo)
    assert station_of(palette, rinse.SLOT) == "rinse" and station_of(palette, "inkcap_large_1") == "palette"
    assert rinse.SLOT not in [name for name, _, _ in inkcap_rims(urdf, palette)]
    holder = rpy_matrix([0.3, 0.2, 0.01], [0, 0, 0.5])
    cap = read_cap(capped_repo, rinse.SLOT, holder)
    np.testing.assert_allclose(cap.base_from_cap, holder @ rinse.frame(URDF, rinse.SLOT))
    # the cup on the pocket's floor, 4 mm up; its bore the bottom's inside, its rim the cup's height
    assert cap.base_from_cap[2, 3] == pytest.approx(0.014)
    assert (cap.rim_m, cap.bore_radius_m) == pytest.approx((0.0381, 0.0371))


def test_the_holder_moves_as_the_touch_moved_the_palette():
    fixed, touched = rpy_matrix([0.2, 0.3, 0.03], [0, 0, 0.2]), rpy_matrix([0.203, 0.298, 0.025], [0, 0, 0.2])
    holder = rpy_matrix([0.35, 0.1, 0.02], [0, 0, -1.0])
    fix = StationFix("xarm", fixed, fixed[:3, 3], "2026-11-14T00:00:00Z", "overhead_tag", {}, holder)
    carried = rinse.carried(fix, touched)
    np.testing.assert_allclose(carried[:3, 3] - holder[:3, 3], [0.003, -0.002, -0.005])
    np.testing.assert_allclose(carried[:3, :3], holder[:3, :3])
    np.testing.assert_allclose(fix.rinse, holder)                              # the fix itself is left as measured
    posed = fix.posed(touched, touched[:3, 3])                                 # a calibration's fix on the touch
    np.testing.assert_allclose(posed.rinse, carried)
    bare = StationFix("xarm", fixed, fixed[:3, 3], "2026-11-14T00:00:00Z", "overhead_tag", {})
    assert bare.posed(touched, touched[:3, 3]).rinse is None
    with pytest.raises(StaleStationError, match="no rinse holder"):
        rinse.carried(bare, touched)


def test_the_cup_and_the_tags_deck_are_posts_to_keep_clear_of():
    holder = rpy_matrix([0.3, 0.2, 0.01], [0, 0, np.pi / 2])
    cup, deck = rinse.parts(REPO, holder)
    assert rinse.parts(REPO, None) == []                                       # no fix placed the holder
    assert cup[0] == rinse.SLOT and cup[3] and deck[3]
    np.testing.assert_allclose(cup[1], [0.3, 0.2, 0.01 + 0.004 + 0.0381])   # a post up to the rim
    assert cup[2] == pytest.approx(0.0381 + 0.010)                            # out to the rim's flare
    np.testing.assert_allclose(deck[1], [0.3, 0.284, 0.042], atol=1e-9)       # the tag, +X of the holder turned to +y

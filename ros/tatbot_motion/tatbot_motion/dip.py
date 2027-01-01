"""Where a cap is: its support frame from the fitted palette's URDF, placed by its station's pose in the arm's base, and
its bore from config/palette.yaml (ros/README.md section 6)."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
from tatbot_description.transforms import rpy_matrix

# A cap filled nearly to its rim is dipped with the tool's end this far under the rim, closer to the ink than
# above_ink_m: the shallow dip that stopped the 3RL's drips (2026-10-08). Refusing it stopped a draw at its first
# dip over caps declared 8.5 mm deep in 9.5 (2026-10-13; operator: a full cap must not prevent drawing).
RIM_UNDER_M = 0.0005


def _pose(value):
    value = np.array(value, float)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError('cap/tool pose must be a finite rigid transform')
    r = value[:3, :3]
    if not (np.allclose(value[3], [0, 0, 0, 1], atol=1e-10, rtol=0) and
            np.allclose(r.T @ r, np.eye(3), atol=1e-9, rtol=0) and np.linalg.det(r) > 0):
        raise ValueError('cap/tool pose must be a proper rigid transform')
    return value


def _positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError('cap dimensions must be finite positive metres')
    return float(value)


@dataclass(frozen=True)
class Cap:
    slot: str
    base_from_cap: np.ndarray  # cap support floor, +z out of the cap
    inner_floor_m: float       # the bore's floor over the support
    rim_m: float               # the rim over the support
    bore_radius_m: float

    def __post_init__(self):
        pose = _pose(self.base_from_cap)
        pose.flags.writeable = False
        object.__setattr__(self, 'base_from_cap', pose)
        for value in (self.inner_floor_m, self.rim_m, self.bore_radius_m):
            _positive(value)
        if self.inner_floor_m >= self.rim_m:
            raise ValueError('cap floor must be below its rim')

    @property
    def axis(self):
        return self.base_from_cap[:3, 2]


# What a slot stands on (config/palette.yaml `station:`, the palette unless said): that URDF's root. The palette's
# URDF is the fitted palette's (station.palette_files), the rinse holder's its own.
STATIONS = {'palette': 'palette_root', 'rinse': 'rinse_root'}
RINSE_URDF = 'urdf/rinse.urdf'


def station_of(palette: dict, slot: str) -> str:
    """The station a configured slot stands on: 'palette', or 'rinse' for the cup in the rinse holder."""
    item = palette['slots'].get(slot)
    if not isinstance(item, dict) or item.get('station', 'palette') not in STATIONS:
        raise ValueError('dip requires a canonical cap slot')
    return item.get('station', 'palette')


def read_cap(repo, slot, base_from_station, revision: str | None = None) -> Cap:
    """A configured slot: its URDF support frame placed by its station's pose in the arm base (the palette's, or the
    rinse holder's for a slot that stands there), its bore from its outside dimensions less the wall
    (config/palette.yaml), the whole cap raised by its size's `seat_m`: how far its bottom stands over its pocket's
    floor when it does not seat fully."""
    from tatbot_motion.station import palette_files

    palette_urdf, palette = palette_files(repo, revision)   # the fitted palette, or the one `revision` names
    station = station_of(palette, slot)
    urdf, root = (palette_urdf if station == 'palette' else repo / RINSE_URDF), STATIONS[station]
    size = palette['sizes'][palette['slots'][slot]['size']]
    diameter, height, wall = (_positive(size[key]) for key in ('diameter_m', 'height_m', 'wall_m'))
    if height <= wall or diameter <= 2 * wall:
        raise ValueError('cap wall/base thickness leaves no usable bore')
    joints = [joint for joint in ET.fromstring(urdf.read_bytes()).iter('joint')
              if joint.find('child') is not None and joint.find('child').get('link') == slot]
    seat = float(size.get('seat_m', 0.0))
    if not math.isfinite(seat) or seat < 0:
        raise ValueError('a cap size\'s seat_m is how far the cap stands over its pocket floor, metres, not negative')
    return Cap(slot, _pose(base_from_station) @ cap_support_frame(joints, root), wall + seat, height + seat,
               diameter / 2 - wall)


def cap_support_frame(joints, root='palette_root'):
    """One fixed support directly on its station's root, shared by bore and obstacle geometry."""
    if len(joints) != 1:
        raise ValueError('cap requires exactly one URDF support joint')
    joint = joints[0]
    parent, origin = joint.find('parent'), joint.find('origin')
    if joint.get('type') != 'fixed' or parent is None or parent.get('link') != root or origin is None:
        raise ValueError(f'cap support must be fixed directly to {root}')
    return _pose(rpy_matrix([float(v) for v in origin.get('xyz', '0 0 0').split()],
                            [float(v) for v in origin.get('rpy', '0 0 0').split()]))



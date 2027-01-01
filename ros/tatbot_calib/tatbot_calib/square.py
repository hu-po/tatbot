"""A calibration runs square to the palette, however the palette stands.

The palette's tag gives its whole pose, its lean included. So a run works in a frame of its own: the arm's base leaned
with the palette about the probe's ball (station.square_to). There the palette is level, the stylus stands
along z, and every touch, view, keep-out and height reads as over a level table, at any lean the arm reaches
(station.MAX_LEAN_RAD).

The arm knows nothing of that frame. What it is sent and what it answers are in its base (program.Rig.goal), and so is
what only the real vertical decides: the way it takes to a goal (reach.planned_path, reach.route: up, across, down), the
posts that stand on the floor, and everything written for another program to read (load_touch and write_touch,
convex_reference).

A run's kinematics carry the frame, so that whatever takes them takes it too. Plain kinematics are in the base, and
every function here then leaves what it is given as it is.
"""
from __future__ import annotations

import numpy as np
from tatbot_description import names
from tatbot_motion.clik import Kinematics

from tatbot_calib import station

FRAME = "palette_square"


class SquareKinematics(Kinematics):
    """The arm's kinematics in the frame `base_from_here`: `real` are those in its base."""

    def __init__(self, real: Kinematics, base_from_here: np.ndarray):
        from scipy.spatial.transform import Rotation

        frame = f"{real.arm}/{FRAME}"
        xyz = " ".join(repr(float(v)) for v in base_from_here[:3, 3])
        rpy = " ".join(repr(float(v)) for v in Rotation.from_matrix(base_from_here[:3, :3]).as_euler("xyz"))
        link = (f'<link name="{frame}"/><joint name="{frame}_joint" type="fixed"><parent link="'
                f'{names.base_frame(real.arm)}"/><child link="{frame}"/><origin xyz="{xyz}" rpy="{rpy}"/></joint>')
        head, tail = real.urdf_xml.rsplit("</robot>", 1)
        super().__init__(f"{head}{link}</robot>{tail}", real.arm, base=frame)
        self.real, self.base_from_here = real, np.asarray(base_from_here, float)


def to_palette(kin, fix) -> tuple:
    """(kinematics, fix) square to the fix's palette, for a run to work in."""
    base_from_here = station.square_to(fix)
    if base_from_here is None:
        return kin, fix
    return SquareKinematics(kin, base_from_here), fix.turned(np.linalg.inv(base_from_here))


def base_from(kin) -> np.ndarray | None:
    """<arm>/base_link <- the frame `kin` works in, or None for the base itself."""
    return getattr(kin, "base_from_here", None)


def real(kin):
    """The same arm's kinematics in its base."""
    return getattr(kin, "real", kin)


def in_base(kin, pose) -> np.ndarray:
    """A pose of `kin`'s frame in the arm's base."""
    turn = base_from(kin)
    return pose if turn is None else turn @ pose


def from_base(kin, pose) -> np.ndarray:
    """A pose of the arm's base in `kin`'s frame."""
    turn = base_from(kin)
    return pose if turn is None else np.linalg.inv(turn) @ pose


def world_from(kin, world_from_base: np.ndarray) -> np.ndarray:
    """The world <- `kin`'s frame, from the arm's registration."""
    turn = base_from(kin)
    return world_from_base if turn is None else world_from_base @ turn


def record_in_base(kin, record):
    """A station fix or touch of `kin`'s frame as other programs read it."""
    turn = base_from(kin)
    return record if turn is None else record.turned(turn)


def record_from_base(kin, record):
    """A station fix or touch that another program wrote, in `kin`'s frame."""
    turn = base_from(kin)
    return record if turn is None else record.turned(np.linalg.inv(turn))


def load_touch(cal, path=None) -> station.StationTouch:
    """The newest station touch of `cal`'s arm, in the run's frame."""
    touch = station.load_touch(cal.arm) if path is None else station.load_touch(cal.arm, path)
    return record_from_base(getattr(cal, "kin", None), touch)


def write_touch(cal, touch: station.StationTouch, path=None):
    """Write a touch of the run's frame in the arm's base, where every dip reads it."""
    touch = record_in_base(getattr(cal, "kin", None), touch)
    return touch.write() if path is None else touch.write(path)


def upward(kin) -> np.ndarray:
    """The real vertical in `kin`'s frame."""
    turn = base_from(kin)
    return np.array([0.0, 0.0, 1.0]) if turn is None else turn[2, :3].copy()

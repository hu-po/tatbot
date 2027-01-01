"""The tool's tip and the ball, fitted from opposed side contacts on the station probe (tatbot_calib.program).

Every contact is a row of joints latched at the probe's edge. Through forward kinematics to the tool mount, the
tip `a` and its axis `u` (both in the tool mount) land in the base, where the ball's centre `c` sits: the distance
from c to the axis line is the contact's side radius (the wall's radius + the ball's, less the arm's give before
the probe trips). Because compliance differs with push direction, each attitude's pair axis (d, p) takes its own side
radius. A pair's midpoint, where both pushes give alike, carries the tip; its half-span, the give.

Side contacts say nothing along the axis, and with upright attitudes only, the axis's tilt trades off with the tip
across it: the caller holds the tip's length and axis tilt with priors (joint offsets are not modelled here).
Validation refits without each attitude group
and predicts that group's contacts. Pure numpy and scipy; the forward kinematics is a callable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

SIGMA_CONTACT_M = 0.0001        # one contact's scatter (the probe's repeatability plus the joints')


@dataclass
class Contact:
    kind: str                   # side
    q: np.ndarray               # joints at the probe's edge (7)
    group: str = ""             # the attitude it was taken at
    axis: str = ""              # its pair axis: d | p


@dataclass
class Fit:
    tip: np.ndarray             # in the tool mount, m
    axis: np.ndarray            # unit, tool mount, out of the nose
    ball: np.ndarray            # the ball's centre in the base, m
    side_radius: float          # the side radii's mean
    rms_m: dict                 # per kind
    sigma: dict                 # 1-sigma of tip, axis angle, ball, from the Jacobian
    residuals_m: np.ndarray
    side_radii: dict = field(default_factory=dict)   # {(group, axis) or None: radius}

    def as_dict(self) -> dict:
        return {"tip_m": self.tip.tolist(), "axis": self.axis.tolist(), "ball_m": self.ball.tolist(),
                "side_radius_m": self.side_radius, "rms_m": self.rms_m, "sigma": self.sigma,
                "side_radii_m": {("/".join(key) if key else "all"): r for key, r in self.side_radii.items()}}


def _basis(u0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = np.array([1.0, 0.0, 0.0]) if abs(u0[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u0, helper)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u0, e1)


def side_keys(contacts, per_axis: bool) -> tuple:
    """The side radii's keys: one radius (None), or one per (attitude, pair axis)."""
    if not per_axis:
        return (None,)
    return tuple(sorted({(c.group, c.axis) for c in contacts}))


def _key(contact: Contact, keys) -> tuple | None:
    return None if keys == (None,) else (contact.group, contact.axis)


class Model:
    """Packs and unpacks the parameters: tip (3), axis tilt (2), ball (3), the side radii (one per key)."""

    def __init__(self, tip0, axis0, keys=(None,)):
        self.tip0, self.u0 = np.asarray(tip0, float), np.asarray(axis0, float) / np.linalg.norm(axis0)
        self.e1, self.e2 = _basis(self.u0)
        self.keys = tuple(keys)

    def unpack(self, x):
        u = self.u0 + x[3] * self.e1 + x[4] * self.e2
        return x[0:3], u / np.linalg.norm(u), x[5:8], dict(zip(self.keys, x[8:], strict=True))

    def x0(self, ball0, side0):
        sides = [side0.get(key, np.mean(list(side0.values()))) for key in self.keys] if isinstance(side0, dict) \
            else [side0] * len(self.keys)
        return np.concatenate([self.tip0, [0.0, 0.0], ball0, sides])


def _mounts(contacts, frame_at) -> np.ndarray:
    return np.array([frame_at(np.asarray(c.q, float)) for c in contacts])


def _distances(tip, axis, ball, mounts) -> np.ndarray:
    """Each contact's distance from the ball's centre to the axis line."""
    return np.linalg.norm(np.cross(ball - (mounts[:, :3, :3] @ tip + mounts[:, :3, 3]), mounts[:, :3, :3] @ axis), axis=1)


def fit(contacts, frame_at, *, tip0, axis0, ball0, side0, sigma_tip=0.010, sigma_axis=0.1, sigma_ball=0.010,
        per_axis=False) -> Fit:
    """Least squares over every contact, with priors about their starting values on the tip (sigma_tip, a scalar or
    one per mount axis), the axis tilt (sigma_axis, rad) and the ball (sigma_ball): with the axis upright, no side
    contact sees the ball's height, which without one ran off 40 km and took the tip with it. `per_axis`: a side
    radius per attitude and pair axis."""
    model = Model(tip0, axis0, side_keys(contacts, per_axis))
    b0, mounts = np.asarray(ball0, float), _mounts(contacts, frame_at)
    side = [8 + model.keys.index(_key(c, model.keys)) for c in contacts]

    def misses(x):   # metres: each contact's distance to the axis less its side radius
        tip, axis, ball, _ = model.unpack(x)
        return _distances(tip, axis, ball, mounts) - x[side]

    def residuals(x):
        return np.concatenate([misses(x) / SIGMA_CONTACT_M, (x[:3] - model.tip0) / sigma_tip, x[3:5] / sigma_axis,
                               (x[5:8] - b0) / sigma_ball])

    result = least_squares(residuals, model.x0(ball0, side0), x_scale="jac")
    tip, axis, ball, sides = model.unpack(result.x)
    miss = misses(result.x)
    sides = {key: float(r) for key, r in sides.items()}
    return Fit(tip, axis, ball, float(np.mean(list(sides.values()))), {"side": float(np.sqrt(np.mean(miss ** 2)))},
               _sigma(result, len(contacts)), miss, sides)


def _sigma(result, n_contacts: int) -> dict:
    """1-sigma of the tip (3), the axis tilt (rad) and the ball (3) from the Jacobian, scaled by the fit's
    residual scatter when it exceeds the assumed contact sigma."""
    dof = max(1, n_contacts - len(result.x))
    scale = max(1.0, float(np.sum(result.fun[:n_contacts] ** 2)) / dof)
    s = np.sqrt(np.clip(np.diag(np.linalg.pinv(result.jac.T @ result.jac)) * scale, 0.0, None))
    return {"tip_m": s[0:3].tolist(), "axis_rad": float(np.hypot(s[3], s[4])), "ball_m": s[5:8].tolist()}


def _pair_residuals(contacts, distances) -> np.ndarray:
    """Centre the distances for each pair axis within one held-out attitude."""
    by_axis = {}
    for contact, distance in zip(contacts, distances, strict=True):
        by_axis.setdefault(contact.axis, []).append(distance)

    radii = {axis: np.mean(values) for axis, values in by_axis.items() if len(values) >= 2}
    return np.array([distance - radii[c.axis] for c, distance in zip(contacts, distances, strict=True)
                     if c.axis in radii])


def leave_one_group_out(contacts, frame_at, **kwargs) -> dict:
    """For each attitude group: refit without it and predict its contacts. {group: rms miss in metres}. With
    `per_axis` a held-out pair axis's own side radius is its contacts' mean distance to the predicted axis (the give
    at that attitude, which no other attitude measures), so what is predicted is where its pairs centre."""
    out = {}
    for group in sorted({c.group for c in contacts if c.group}):
        kept = [c for c in contacts if c.group != group]
        held = [c for c in contacts if c.group == group]
        if len(kept) < 8:
            continue
        fitted = fit(kept, frame_at, **kwargs)
        distances = _distances(fitted.tip, fitted.axis, fitted.ball, _mounts(held, frame_at))
        miss = _pair_residuals(held, distances) if kwargs.get("per_axis") else distances - fitted.side_radius
        if len(miss):
            out[group] = float(np.sqrt(np.mean(miss ** 2)))
    return out

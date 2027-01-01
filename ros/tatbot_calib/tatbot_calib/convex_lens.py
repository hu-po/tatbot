"""Curved convex ultrasound lens contact model and apex solver for the station probe.

Unlike a needle cartridge (`halo.Halo`, an axisymmetric tube end touched laterally), a convex ultrasound probe
(`calibration.face_kind: convex_lens`) ends in a smooth curved acoustic lens: a circular arc of radius
`lens_radius_x_m` across the scan plane (mount +x) and a narrower elevation profile across mount +y.

Because the acoustic lens face is solid, the station's 2 mm ruby ball can be touched vertically from above
(`direction = (0, 0, -1)` in base frame, `GUARD_PROBE`):

- At each lateral offset `dx` along the scan plane (and `dy` along elevation), a vertical descent onto the
  station ball centre `c` trips when the ball touches the curved lens surface:

      z_local(x, y) = z_apex - (R_x - sqrt(R_x^2 - (x - x_apex)^2))
                             - (R_y - sqrt(R_y^2 - (y - y_apex)^2))

  with effective radii `R_x_eff = R_x + r_ball` and `R_y_eff = R_y + r_ball` (for small slopes near the apex,
  the ball centre lies `r_ball` below the lens surface along the surface normal).
- Across a 5-point scan-plane arc and 3-point elevation cross at two or more wrist yaws, least squares
  separates the lens apex `(x_apex, y_apex, z_apex)` in the tool mount frame from the station ball's XY
  position and verify `R_x`. Upright contacts constrain only the sum of apex length and ball height.
  Independent length measurement requires inclination changes (convex_tilt).

Pure numpy and scipy; shares `halo.TouchPlan`, `halo.BALL_RADIUS_M`, and `halo.meets` for keep-out checks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from tatbot_calib import halo

SIGMA_APEX_CONTACT_M = 0.00015   # vertical touch repeatability on a compliant acoustic lens
DEFAULT_ELEV_RADIUS_M = 0.025    # conservative default elevation crown radius when unmeasured
DEFAULT_SIDE_HEIGHT_M = 0.012    # how far up the nose a halo's side touch would meet the ball (program.search_below)


@dataclass(frozen=True)
class ConvexLens(halo.Enveloped):
    """A curved convex ultrasound lens: its scan-plane arc and elevation width, in metres."""
    lens_radius_x_m: float     # calibration.lens_radius_x_m: scan-plane radius of curvature (e.g. 0.045 for R45)
    lens_chord_x_m: float      # calibration.lens_chord_x_m: full scan-plane arc chord (e.g. 0.038)
    lens_width_y_m: float      # calibration.lens_width_y_m: elevation thickness across mount y (e.g. 0.014)
    lens_radius_y_m: float     # calibration.lens_radius_y_m: elevation crown radius (optional, defaults to 0.025)
    apex_clearance_m: float    # calibration.apex_clearance_m: vertical standoff above the expected ball contact
    envelope: tuple = ()       # ((h, r), ...): outside radius r, h up the axis from the apex
    side_height_m: float = DEFAULT_SIDE_HEIGHT_M

    @classmethod
    def from_datasheet(cls, calibration: dict, profile=()) -> ConvexLens:
        """Build a ConvexLens from a datasheet's `calibration:` block and body `profile`."""
        if calibration.get("face_kind") != "convex_lens":
            raise ValueError(f"calibration.face_kind is {calibration.get('face_kind')!r}, not convex_lens")
        required = ("lens_radius_x_m", "lens_chord_x_m", "lens_width_y_m")
        missing = [name for name in required if calibration.get(name) is None]
        if missing:
            raise ValueError("the convex lens lacks " + ", ".join(f"calibration.{name}" for name in missing))
        rx = float(calibration["lens_radius_x_m"])
        chord_x = float(calibration["lens_chord_x_m"])
        width_y = float(calibration["lens_width_y_m"])
        ry = float(calibration.get("lens_radius_y_m", DEFAULT_ELEV_RADIUS_M))
        clearance = float(calibration.get("apex_clearance_m", 0.015))
        side_h = float(calibration.get("side_touch_height_m", DEFAULT_SIDE_HEIGHT_M))
        if not (rx > 0.0 and 0.0 < chord_x < 2.0 * rx and width_y > 0.0 and ry > 0.0
                and clearance > 0.0 and side_h > 0.0):
            raise ValueError(f"convex lens dimensions out of range: R_x={rx}, chord_x={chord_x}, "
                             f"width_y={width_y}, R_y={ry}, clearance={clearance}, side_h={side_h}")
        end = float(profile[-1][0]) if profile else 0.0
        envelope = tuple(sorted((end - float(z), float(r)) for z, r in profile))
        return cls(rx, chord_x, width_y, ry, clearance, envelope, side_h)

    @property
    def hole_takes_ball(self) -> bool:
        """A solid acoustic lens has no bore the station ball can enter (compatibility with `program.touch`)."""
        return False

    @property
    def wall_radius_m(self) -> float:
        """Keep-out compatibility with `halo.meets`: nominal lens half-width."""
        return max(0.5 * self.lens_chord_x_m, 0.5 * self.lens_width_y_m)

    def sag_m(self, dx_m: float, dy_m: float = 0.0, *, ball_radius_m: float = halo.BALL_RADIUS_M) -> float:
        """Expected axial retreat (positive, metres) of the curved lens surface at (dx, dy) from its apex."""
        rx = self.lens_radius_x_m + ball_radius_m
        ry = self.lens_radius_y_m + ball_radius_m
        return (rx - math.sqrt(max(1e-12, rx * rx - dx_m * dx_m))) + (ry - math.sqrt(max(1e-12, ry * ry - dy_m * dy_m)))


@dataclass
class ApexContact:
    """One vertical station-ball touch recorded with the convex lens."""
    kind: str            # apex_arc | apex_elev | apex_center
    q: np.ndarray        # joint positions at the probe trigger edge (7,)
    group: str = ""      # attitude group label (e.g. "yaw +0")
    label: str = ""      # touch label (e.g. "x+6")


@dataclass
class ApexFit:
    """Solved convex lens apex and effective scan-plane curvature."""
    tip: np.ndarray              # apex (x, y, z) in tool mount frame, m
    axis: np.ndarray             # unit beam axis in tool mount frame (held [0, 0, 1])
    ball: np.ndarray             # ball centre in arm base frame, m
    lens_radius_x_m: float       # solved effective scan-plane radius of curvature (excluding ball radius)
    rms_m: dict                  # {"apex": float}
    sigma: dict                  # 1-sigma uncertainties from the Jacobian
    residuals_m: np.ndarray
    side_radius: float = 0.0     # compatibility with probe-tip-candidate/2 reporting
    side_radii: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "tip_m": self.tip.tolist(),
            "axis": self.axis.tolist(),
            "ball_m": self.ball.tolist(),
            "lens_radius_x_m": float(self.lens_radius_x_m),
            "length_measured": False,
            "side_radius_m": float(self.side_radius),
            "rms_m": self.rms_m,
            "sigma": self.sigma,
            "side_radii_m": {},
        }


def default_offsets(lens: ConvexLens) -> tuple[list[float], list[float]]:
    """Safe scan-plane (x) and elevation (y) touch offsets staying well inside the lens footprint."""
    max_x = min(0.012, 0.34 * lens.lens_chord_x_m)
    max_y = min(0.004, 0.30 * lens.lens_width_y_m)
    xs = [-max_x, -0.5 * max_x, 0.0, 0.5 * max_x, max_x]
    ys = [-max_y, 0.0, max_y]
    return xs, ys


def vertical_touches(ball: np.ndarray, rotation: np.ndarray, lens: ConvexLens,
                     offsets_xy_m: list[tuple[float, float]], *, standoff_m: float | None = None,
                     kind: str = "apex_arc", tip_delta_m=(0., 0., 0.)) -> list[halo.TouchPlan]:
    """Build vertical downward TouchPlans (`direction = (0, 0, -1)`) placing each lens point `(dx, dy)` over `ball`.

    A positive `dx` in the mount frame moves the TCP by `-dx * rotation[:, 0]` so that point `+dx` on the lens
    lands directly over `ball`. Rotate the whole offset, including the sag and the estimated displacement
    of the apex from the installed TCP. The approach itself stays vertical even for an inclined lens.
    """
    ball = np.asarray(ball, float)
    rot = np.asarray(rotation, float)
    stand = lens.apex_clearance_m if standoff_m is None else float(standoff_m)
    down = np.array([0.0, 0.0, -1.0])
    plans: list[halo.TouchPlan] = []
    for dx, dy in offsets_xy_m:
        sag = lens.sag_m(dx, dy)
        contact_tcp = ball - rot @ (np.asarray(tip_delta_m) + [dx, dy, halo.BALL_RADIUS_M - sag])
        start_tcp = contact_tcp + np.array([0.0, 0.0, stand])
        start = np.eye(4)
        start[:3, :3], start[:3, 3] = rot, start_tcp
        label = f"x{dx * 1000:+.0f}_y{dy * 1000:+.0f}"
        plans.append(halo.TouchPlan(kind, label, start, down, stand))
    return plans


def surface_misses(tip, ball, rx_m: float, ry_m: float, mounts) -> np.ndarray:
    """Each mount's signed axial miss (metres) between the ball and the curved convex lens surface."""
    off = np.einsum("nji,nj->ni", mounts[:, :3, :3], ball - mounts[:, :3, 3]) - tip   # the ball from the tip, in the mount
    miss = off[:, 2] - halo.BALL_RADIUS_M   # the ball's centre lies its radius past the apex, less the sag
    for d, r in ((off[:, 0], max(0.010, rx_m + halo.BALL_RADIUS_M)), (off[:, 1], max(0.005, ry_m + halo.BALL_RADIUS_M))):
        miss += r - np.sqrt(r * r - np.clip(d, -0.95 * r, 0.95 * r) ** 2)   # inside the radius while the fit moves
    return miss


def fit_convex_apex(contacts: list[ApexContact], frame_at, *, tip0, ball0, lens_radius_x0: float,
                    lens_radius_y: float = DEFAULT_ELEV_RADIUS_M, sigma_tip=(0.025, 0.025, 0.030),
                    sigma_ball=(0.002, 0.002, 0.0005), sigma_radius_x: float = 0.010,
                    contacts_only: bool = False) -> ApexFit:
    """Fit `(x_apex, y_apex, z_apex)` in the tool mount, `ball` in base and `lens_radius_x_m` by least squares.

    `sigma_ball` defaults to tight Z (0.5 mm, from the station fix / prior station touch) and looser XY (2 mm).
    With contacts_only the seeds only initialize the solver. No prior can hide a missing dimension.
    """
    x0 = np.r_[np.asarray(tip0, float), np.asarray(ball0, float), float(lens_radius_x0)]
    mounts = np.array([frame_at(np.asarray(c.q, float)) for c in contacts])

    def misses(x):   # metres
        return surface_misses(x[:3], x[3:6], x[6], lens_radius_y, mounts)  # arm-model: not joints

    def residuals(x):
        data = misses(x) / SIGMA_APEX_CONTACT_M
        off = x - x0
        return data if contacts_only else np.r_[data, off[:3] / sigma_tip, off[3:6] / sigma_ball, off[6] / sigma_radius_x]  # arm-model: not joints

    result = least_squares(residuals, x0, x_scale="jac", bounds=([-np.inf] * 6 + [0.015], [np.inf] * 6 + [0.150]))
    if contacts_only:
        if not result.success or np.any(result.active_mask):
            raise ValueError("convex contact fit did not converge inside the dimension bounds")
        if np.linalg.matrix_rank(result.jac) < len(x0):
            raise ValueError("convex contacts do not independently determine the tip and ball")
    miss = misses(result.x)
    return ApexFit(
        tip=result.x[:3], axis=np.array([0.0, 0.0, 1.0]), ball=result.x[3:6], lens_radius_x_m=float(result.x[6]),  # arm-model: not joints
        rms_m={"apex": float(np.sqrt(np.mean(miss ** 2)))}, sigma=_apex_sigma(result, len(contacts)), residuals_m=miss,
    )


def _apex_sigma(result, n_contacts: int) -> dict:
    """1-sigma uncertainties from the Gauss-Newton Jacobian."""
    dof = max(1, n_contacts - len(result.x))
    scale = max(1.0, float(np.sum(result.fun[:n_contacts] ** 2)) / dof)
    inverse = np.linalg.pinv(result.jac)
    s = np.sqrt(np.sum(inverse ** 2, axis=1) * scale)
    return {"tip_m": s[0:3].tolist(), "axis_rad": 0.0, "ball_m": s[3:6].tolist(), "lens_radius_x_m": float(s[6])}  # arm-model: not joints

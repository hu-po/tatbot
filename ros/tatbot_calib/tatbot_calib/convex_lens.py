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
SIGMA_SIDE_CONTACT_M = 0.00015   # lateral side-touch repeatability on the probe housing/lens flank
DEFAULT_ELEV_RADIUS_M = 0.025    # conservative default elevation crown radius when unmeasured
DEFAULT_SIDE_HEIGHT_M = 0.012    # default height up the probe nose from the apex for opposed side touches


@dataclass(frozen=True)
class ConvexLens:
    """A curved convex ultrasound lens: its scan-plane arc and elevation width, in metres."""
    lens_radius_x_m: float     # calibration.lens_radius_x_m: scan-plane radius of curvature (e.g. 0.045 for R45)
    lens_chord_x_m: float      # calibration.lens_chord_x_m: full scan-plane arc chord (e.g. 0.038)
    lens_width_y_m: float      # calibration.lens_width_y_m: elevation thickness across mount y (e.g. 0.014)
    lens_radius_y_m: float     # calibration.lens_radius_y_m: elevation crown radius (optional, defaults to 0.025)
    apex_clearance_m: float    # calibration.apex_clearance_m: vertical standoff above the expected ball contact
    envelope: tuple = ()       # ((h, r), ...): outside radius r, h up the axis from the apex
    side_height_m: float = DEFAULT_SIDE_HEIGHT_M   # height up the nose from apex for +-x, +-y side touches
    housing_width_x_m: float | None = None         # outer probe housing width along mount x at side_height_m
    housing_width_y_m: float | None = None         # outer probe housing thickness along mount y at side_height_m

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
        hw_x = float(calibration["housing_width_x_m"]) if calibration.get("housing_width_x_m") is not None else None
        hw_y = float(calibration["housing_width_y_m"]) if calibration.get("housing_width_y_m") is not None else None
        if not (rx > 0.0 and 0.0 < chord_x < 2.0 * rx and width_y > 0.0 and ry > 0.0
                and clearance > 0.0 and side_h > 0.0
                and (hw_x is None or hw_x > 0.0) and (hw_y is None or hw_y > 0.0)):
            raise ValueError(f"convex lens dimensions out of range: R_x={rx}, chord_x={chord_x}, "
                             f"width_y={width_y}, R_y={ry}, clearance={clearance}, side_h={side_h}, "
                             f"housing_x={hw_x}, housing_y={hw_y}")
        end = float(profile[-1][0]) if profile else 0.0
        envelope = tuple(sorted((end - float(z), float(r)) for z, r in profile))
        return cls(rx, chord_x, width_y, ry, clearance, envelope, side_h, hw_x, hw_y)

    @property
    def side_width_x_m(self) -> float:
        """Outer probe width along mount x at `side_height_m` (housing width if specified, else lens chord)."""
        return self.housing_width_x_m if self.housing_width_x_m is not None else self.lens_chord_x_m

    @property
    def side_width_y_m(self) -> float:
        """Outer probe thickness along mount y at `side_height_m` (housing thickness if specified, else lens width)."""
        return self.housing_width_y_m if self.housing_width_y_m is not None else self.lens_width_y_m

    @property
    def hole_takes_ball(self) -> bool:
        """A solid acoustic lens has no bore the station ball can enter (compatibility with `program.touch`)."""
        return False

    @property
    def wall_radius_m(self) -> float:
        """Keep-out compatibility with `halo.meets`: nominal lens half-width."""
        return max(0.5 * self.lens_chord_x_m, 0.5 * self.lens_width_y_m)

    def radius_at(self, h: float) -> float:
        """Outside radius h up the axis from the apex (compatible with `halo.meets`)."""
        if not self.envelope:
            return self.wall_radius_m
        heights, radii = zip(*self.envelope, strict=True)
        return float(np.interp(h, heights, radii))

    def widest_m(self, up_to_m: float) -> float:
        """Widest outside radius from the apex up to up_to_m."""
        return max(self.radius_at(h) for h in np.linspace(0.0, up_to_m, int(up_to_m / 0.0005) + 2))

    def sag_m(self, dx_m: float, dy_m: float = 0.0, *, ball_radius_m: float = halo.BALL_RADIUS_M) -> float:
        """Expected axial retreat (positive, metres) of the curved lens surface at (dx, dy) from its apex."""
        rx = self.lens_radius_x_m + ball_radius_m
        ry = self.lens_radius_y_m + ball_radius_m
        sx = rx - math.sqrt(max(1e-12, rx * rx - dx_m * dx_m))
        sy = ry - math.sqrt(max(1e-12, ry * ry - dy_m * dy_m))
        return sx + sy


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
    rms_m: dict                  # {"apex": float} and optionally {"side": float}
    sigma: dict                  # 1-sigma uncertainties from the Jacobian
    residuals_m: np.ndarray
    side_radius: float = 0.0     # compatibility with probe-tip-candidate/2 reporting
    side_radii: dict = field(default_factory=dict)
    half_width_x_m: float | None = None   # measured probe half-width along mount x (excluding ball radius)
    half_width_y_m: float | None = None   # measured probe half-thickness along mount y (excluding ball radius)

    def as_dict(self) -> dict:
        out = {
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
        if self.half_width_x_m is not None:
            out["probe_width_x_m"] = round(2.0 * float(self.half_width_x_m), 6)
        if self.half_width_y_m is not None:
            out["probe_width_y_m"] = round(2.0 * float(self.half_width_y_m), 6)
        return out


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


def side_touches(ball: np.ndarray, rotation: np.ndarray, lens: ConvexLens, *,
                 standoff_m: float = 0.012, height_m: float | None = None,
                 search: bool = False) -> list[halo.TouchPlan]:
    """Four opposed lateral side touches (+x, -x, +y, -y) with the ball `height_m` up the probe nose from the apex.

    Each touch starts `standoff_m` clear of the nominal probe flank and moves inward toward `ball`. Opposed pairs
    cancel housing width and trigger compliance, directly pinning `x_apex` and `y_apex` and measuring the real
    probe width and thickness at `height_m`. With `search=True`, plans carry kind='search' (faster search speed).
    """
    ball = np.asarray(ball, float)
    rot = np.asarray(rotation, float)
    axis = rot[:, 2]
    h = lens.side_height_m if height_m is None else float(height_m)
    hx = 0.5 * lens.side_width_x_m + halo.BALL_RADIUS_M
    hy = 0.5 * lens.side_width_y_m + halo.BALL_RADIUS_M
    plans: list[halo.TouchPlan] = []
    for kind, label, u, half in (
        ("search" if search else "side_x", "+x", rot[:, 0], hx),
        ("search" if search else "side_x", "-x", -rot[:, 0], hx),
        ("search" if search else "side_y", "+y", rot[:, 1], hy),
        ("search" if search else "side_y", "-y", -rot[:, 1], hy),
    ):
        tcp = ball + h * axis - (half + standoff_m) * u
        start = np.eye(4)
        start[:3, :3], start[:3, 3] = rot, tcp
        plans.append(halo.TouchPlan(kind, label, start, u, standoff_m))
    return plans


def center_from_opposed(ball: np.ndarray, rotation: np.ndarray,
                        hits: dict[str, np.ndarray], lens: ConvexLens | None = None) -> np.ndarray:
    """Update `ball` XY from lateral search contact TCP positions (`hits` keyed by '+x', '-x', '+y', '-y').

    When both opposed pushes trip, their midpoint projected onto the axis equals the true ball centre (cancelling
    probe width and compliance). When only one side trips and `lens` is provided, shift from that contact by the
    nominal flank half-width + ball radius so the opposite side and subsequent vertical passes can acquire the ball.
    """
    out = np.asarray(ball, float).copy()
    rot = np.asarray(rotation, float)
    hx = (0.5 * lens.side_width_x_m + halo.BALL_RADIUS_M) if lens is not None else None
    hy = (0.5 * lens.side_width_y_m + halo.BALL_RADIUS_M) if lens is not None else None
    for pos_key, neg_key, u, half in (("+x", "-x", rot[:, 0], hx), ("+y", "-y", rot[:, 1], hy)):
        if pos_key in hits and neg_key in hits:
            mid = 0.5 * (np.asarray(hits[pos_key], float) + np.asarray(hits[neg_key], float))
            out = out + float((mid - out) @ u) * u
        elif pos_key in hits and half is not None:
            est = np.asarray(hits[pos_key], float) + half * u
            out = out + float((est - out) @ u) * u
        elif neg_key in hits and half is not None:
            est = np.asarray(hits[neg_key], float) - half * u
            out = out + float((est - out) @ u) * u
    return out


def _surface_residual(tip: np.ndarray, ball: np.ndarray, rx_m: float, ry_m: float,
                      mount: np.ndarray) -> float:
    """Signed axial miss (metres) between the ball centre and the curved convex lens surface in mount frame."""
    # Express the ball centre in the tool mount frame.
    p_m = mount[:3, :3].T @ (ball - mount[:3, 3])
    dx = p_m[0] - tip[0]
    dy = p_m[1] - tip[1]
    rx_eff = max(0.010, rx_m + halo.BALL_RADIUS_M)
    ry_eff = max(0.005, ry_m + halo.BALL_RADIUS_M)
    # Clamp dx/dy strictly inside the effective sphere/cylinder radii so sqrt stays real during TRF steps.
    dx_c = np.clip(dx, -0.95 * rx_eff, 0.95 * rx_eff)
    dy_c = np.clip(dy, -0.95 * ry_eff, 0.95 * ry_eff)
    sag_x = rx_eff - math.sqrt(rx_eff * rx_eff - float(dx_c * dx_c))
    sag_y = ry_eff - math.sqrt(ry_eff * ry_eff - float(dy_c * dy_c))
    # Ball centre lies +BALL_RADIUS_M past the apex along mount +z (toward skin/ball), retreated by sag.
    z_expected = tip[2] + halo.BALL_RADIUS_M - sag_x - sag_y
    return float(p_m[2] - z_expected)


def _side_residual(contact: ApexContact, tip: np.ndarray, ball: np.ndarray,
                   hx_eff: float, hy_eff: float, mount: np.ndarray) -> float:
    """Signed lateral miss (metres) for a +x/-x/+y/-y side contact against the probe flanks."""
    p_m = mount[:3, :3].T @ (ball - mount[:3, 3])
    sign = 1.0 if contact.label.startswith("+") else -1.0
    if contact.kind == "side_x":
        return float(sign * (p_m[0] - tip[0]) - hx_eff)
    return float(sign * (p_m[1] - tip[1]) - hy_eff)


def fit_convex_apex(contacts: list[ApexContact], frame_at, *, tip0, ball0, lens_radius_x0: float,
                    lens_radius_y: float = DEFAULT_ELEV_RADIUS_M, sigma_tip=(0.025, 0.025, 0.030),
                    sigma_ball=(0.002, 0.002, 0.0005), sigma_radius_x: float = 0.010,
                    half_width_x0: float = 0.020, half_width_y0: float = 0.008,
                    contacts_only: bool = False) -> ApexFit:
    """Fit `(x_apex, y_apex, z_apex)` in the tool mount, `ball` in base, `lens_radius_x_m`, and (when side
    contacts are present) the probe's effective half-widths `(hx_eff, hy_eff)` by least squares.

    `sigma_ball` defaults to tight Z (0.5 mm, from the station fix / prior station touch) and looser XY (2 mm).
    With contacts_only the seeds only initialize the solver. No prior can hide a missing dimension.
    """
    t0 = np.asarray(tip0, float)
    b0 = np.asarray(ball0, float)
    st = np.broadcast_to(np.asarray(sigma_tip, float), (3,))
    sb = np.broadcast_to(np.asarray(sigma_ball, float), (3,))
    mounts = [frame_at(np.asarray(c.q, float)) for c in contacts]
    has_side = any(c.kind in ("side_x", "side_y") for c in contacts)
    hx0 = float(half_width_x0) + halo.BALL_RADIUS_M
    hy0 = float(half_width_y0) + halo.BALL_RADIUS_M

    def _one_miss(c: ApexContact, m: np.ndarray, tip, ball, rx: float, hx: float, hy: float) -> float:
        if c.kind in ("side_x", "side_y"):
            return _side_residual(c, tip, ball, hx, hy, m)
        return _surface_residual(tip, ball, rx, lens_radius_y, m)

    def residuals(x: np.ndarray) -> np.ndarray:
        tip, ball, rx = x[0:3], x[3:6], float(x[6])  # arm-model: not joints
        hx = float(x[7]) if has_side else hx0
        hy = float(x[8]) if has_side else hy0
        data = [
            _one_miss(c, m, tip, ball, rx, hx, hy)
            / (SIGMA_SIDE_CONTACT_M if c.kind in ("side_x", "side_y") else SIGMA_APEX_CONTACT_M)
            for c, m in zip(contacts, mounts, strict=True)
        ]
        if contacts_only:
            return np.asarray(data, float)
        prior = [*((tip - t0) / st), *((ball - b0) / sb), (rx - lens_radius_x0) / sigma_radius_x]
        if has_side:
            prior += [(hx - hx0) / 0.015, (hy - hy0) / 0.010]
        return np.asarray(data + prior, float)

    x0 = np.concatenate([t0, b0, [float(lens_radius_x0)], *([[hx0, hy0]] if has_side else [])])
    lo = np.array([-np.inf] * 6 + [0.015] + ([0.005, 0.003] if has_side else []))
    hi = np.array([np.inf] * 6 + [0.150] + ([0.050, 0.030] if has_side else []))
    result = least_squares(residuals, x0, bounds=(lo, hi), x_scale="jac", method="trf")
    if contacts_only:
        if not result.success or np.any(result.active_mask):
            raise ValueError("convex contact fit did not converge inside the dimension bounds")
        if np.linalg.matrix_rank(result.jac) < len(x0):
            raise ValueError("convex contacts do not independently determine the tip and ball")
    tip, ball, rx = result.x[0:3], result.x[3:6], float(result.x[6])  # arm-model: not joints
    hx = float(result.x[7]) if has_side else hx0
    hy = float(result.x[8]) if has_side else hy0
    miss = np.asarray([_one_miss(c, m, tip, ball, rx, hx, hy) for c, m in zip(contacts, mounts, strict=True)], float)
    apex_m = [m for c, m in zip(contacts, miss, strict=True) if c.kind not in ("side_x", "side_y")]
    side_m = [m for c, m in zip(contacts, miss, strict=True) if c.kind in ("side_x", "side_y")]
    rms = {"apex": float(np.sqrt(np.mean(np.square(apex_m)))) if apex_m else 0.0}
    if side_m:
        rms["side"] = float(np.sqrt(np.mean(np.square(side_m))))
    sigma = _apex_sigma(result, len(contacts), len(result.x))
    return ApexFit(
        tip=tip, axis=np.array([0.0, 0.0, 1.0]), ball=ball, lens_radius_x_m=rx,
        rms_m=rms, sigma=sigma, residuals_m=miss,
        half_width_x_m=(hx - halo.BALL_RADIUS_M) if has_side else None,
        half_width_y_m=(hy - halo.BALL_RADIUS_M) if has_side else None,
    )


def _apex_sigma(result, n_contacts: int, n_params: int) -> dict:
    """1-sigma uncertainties from the Gauss-Newton Jacobian."""
    j = result.jac
    dof = max(1, n_contacts - n_params)
    scale = max(1.0, float(np.sum(result.fun[:n_contacts] ** 2)) / dof)
    try:
        inverse = np.linalg.pinv(j)
        cov = inverse @ inverse.T * scale
    except np.linalg.LinAlgError:
        return {}
    s = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return {"tip_m": s[0:3].tolist(), "axis_rad": 0.0, "ball_m": s[3:6].tolist(), "lens_radius_x_m": float(s[6])}  # arm-model: not joints

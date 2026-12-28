"""Evidence shared by the convex lens contact solver and the cartridge owner."""
from __future__ import annotations

import math

LENGTH_SOURCE = "convex-inclinations/3"
ARC_SOURCE = "convex-inclinations/2"
PREVIOUS_SOURCE = "convex-inclinations/1"
# Shared with the guarded motion search and its first-contact height screen.
FIX_HEIGHT_M = 0.004
BALL_RADIUS_M = 0.001
MAX_SIGMA_M = 0.001
MAX_MISS_M = 0.0006
MAX_SHIFT_M = 0.0015

# Approach each inclination from upright at the same yaw. The verification
# inclination never contributes to the fit or the leave-one-pose-out trials.
HEADINGS = ((0., 22.), (-30., -22.), (30., 22.), (60., -22.))
VERIFY_TILT_DEG = -11.


def group_name(yaw: float, tilt: float) -> str:
    return f"convex {yaw:+g}/{tilt:+g}"


def _within(value, limit: float) -> bool:
    return type(value) in (float, int) and 0 <= value <= limit and math.isfinite(value)


def _check_sigma(sigma) -> None:
    for key in ("tip_m", "ball_m"):
        xyz = sigma.get(key) if isinstance(sigma, dict) else None
        if not isinstance(xyz, list) or len(xyz) != 3 or not all(_within(v, MAX_SIGMA_M) for v in xyz):
            raise ValueError(f"missing or excessive convex {key} uncertainty")


def _vector(value, size):
    return isinstance(value, list) and len(value) == size and all(
        type(x) in (float, int) and math.isfinite(x) for x in value)


def station_offsets(replay, tip, ball):
    """Replay upright centre triggers through the TCP as rounded by cartridge adoption.

    Only the Z row of each base-from-mount transform is needed. The camera
    measures the ball centre, while a trigger measures its top.
    """
    if not isinstance(replay, dict) or not _vector(tip, 3) or not _vector(ball, 3):
        raise ValueError("missing or invalid convex station replay")
    prior = replay.get("overhead_ball_z_m")
    rows = replay.get("mount_z_rows")
    if (not _vector([prior], 1) or not isinstance(rows, dict)
            or set(rows) != {group_name(y, 0.) for y, _ in HEADINGS}):
        raise ValueError("incomplete convex station replay")
    tcp = [round(x, 6) for x in tip] + [1.]
    offsets = {"fitted ball": ball[2] - prior}
    for name, row in rows.items():
        if (not _vector(row, 4) or row[2] > -.999
                or not math.isclose(math.hypot(*row[:3]), 1., abs_tol=1e-6)):
            raise ValueError(f"invalid upright trigger for {name}")
        offsets[name] = sum(a*b for a, b in zip(row, tcp, strict=True)) - BALL_RADIUS_M - prior
    return offsets


def check_station(offsets):
    name = max(offsets, key=lambda k: abs(offsets[k]))
    worst = offsets[name]
    if not _within(abs(worst), FIX_HEIGHT_M):
        raise ValueError(f"convex station replay failed at {name} ({worst*1000:+.2f} mm from overhead, "
                         f"limit {FIX_HEIGHT_M*1000:g} mm). Check registration and wand seating.")


def _check_poses(fit, source, held, moved):
    # Previously issued candidates used the same tilt sign at every yaw.
    current = {group_name(y, t) for y, inclination in HEADINGS for t in (0., inclination)}
    previous = {group_name(y, t) for y, _ in HEADINGS for t in (0., -22.)}
    expected = previous if source == PREVIOUS_SOURCE else current
    if source != PREVIOUS_SOURCE and not _within(fit.get("arc_shift_m"), MAX_SHIFT_M):
        raise ValueError("invalid convex tip change under pose bias")
    if not isinstance(moved, dict) or set(moved) != expected or set(held) != expected | {"verification"}:
        raise ValueError("incomplete convex pose holdouts")
    if not all(_within(v, MAX_MISS_M) for v in held.values()):
        raise ValueError("invalid convex pose prediction error")
    if not all(_within(v, MAX_SHIFT_M) for v in moved.values()):
        raise ValueError("invalid convex tip change under pose omission")


def check_evidence(fit: dict, held, moved, contacts, *, across_only=False) -> None:
    """Reject a partial or out-of-budget length measurement before writing or applying it."""
    source = fit.get("length_source")
    if source not in (LENGTH_SOURCE, ARC_SOURCE, PREVIOUS_SOURCE) or fit.get("length_measured") is not True:
        raise ValueError("invalid convex length source")
    if not _within(fit.get("lens_radius_x_m"), .150) or fit["lens_radius_x_m"] < .015:
        raise ValueError("invalid convex scan radius")
    if contacts != len(HEADINGS) * (7 + 5):
        raise ValueError("incomplete convex contact count")
    rms = fit.get("rms_m")
    if not isinstance(rms, dict) or set(rms) != {"apex"} or not _within(rms["apex"], MAX_MISS_M):
        raise ValueError("missing or excessive convex contact residual")
    _check_sigma(fit.get("sigma"))
    if not isinstance(held, dict) or not _within(held.get("verification"), MAX_MISS_M):
        raise ValueError("missing or failed independent convex verification")
    _check_poses(fit, source, held, moved)
    if source == LENGTH_SOURCE:
        check_station(station_offsets(fit.get("station_replay"), fit.get("tip_m"), fit.get("ball_m")))
    elif not across_only:
        raise ValueError("legacy convex length lacks station replay. Measure again with --convex-tilts.")

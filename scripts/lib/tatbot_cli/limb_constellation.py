"""A limb's fiducial constellation, kept per site for the person in the chair (`tatbot ros constellation`).

A limb carries its stickers in a patch at each end of the drawing. `enroll` watches the overhead while the person
moves the limb and keeps the stickers that move with it: their sizes, which patch each belongs to, the largest at each
end; stickers that stay put (another sheet on the table) are strays, kept out, and on an arm or a leg it refuses
until it has read a patch at each end moving together. `measure` watches the still limb, with the arm at rest out of
the overhead's view, and keeps a prior in the limb frame (`limb_frame`, origin midway between the patches, up from the
skin's upward-facing crown on curved limbs or the symmetric band on flat surfaces): each sticker's corners in
it, and the skin's height field in it from the overhead's depth, with how far each sticker sits from that skin. It
keeps no pose of the limb: wherever the limb lies later, the stickers in view place the prior there. A draw on that
site sets its page up from the enrolled stickers only, waits until each end patch is in view, and centres the page
between the patches' live positions: a limb bends (a page fitted from one end of a forearm was 63 to 106 mm off from
both, 2026-12-13), so the stored corners are never stretched from one end.

NumPy and SciPy; `tatbot_cli.ros_constellation` reads the overhead and keeps the store, the drawing session reads it at a
set-up. Stored in ~/tatbot-ros/calib/constellations/<site>.json, which deploy never
touches.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter, deque
from itertools import combinations
from pathlib import Path

import numpy as np
from tatbot_contracts.sheet_pose import rigid_fit

SCHEMA = "tatbot.limb-constellation/1"
STORE = Path("~/tatbot-ros/calib/constellations")
PATCH_GAP_M = 0.06            # stickers this close, centre to centre, in one overhead frame belong to one patch
MIN_SEEN_FRACTION = 0.1       # a sticker read in fewer of the enrolment's frames is noise
LIMB_SPAN_M = (0.08, 0.32)    # how far apart a limb's two end patches sit
RIGID_SPREAD_M = 0.02         # a limb's patches keep their distance as it moves; a stray's from them changes
MIN_TRAVEL_M = 0.005          # enroll: a patch whose stickers ranged less stayed put (a still sticker reads ~1 mm);
                              # an elbow patch near the pivot of a sweeping forearm still ranges more
LEVEL_M = 0.03                # a still limb's two end patches lie this close in height; a sheet beside it lies lower
SHADOW_M = 0.005              # a sticker read this near another's centre is that one misread (274 read as 356)
STILL_SPREAD_M = 0.003        # measure: no sticker's centre wanders further from its median than this
QUIET_SCALE, MARGIN_M = 1.25, 0.002   # the stroke guard's sticker boxes (it keeps the strokes clear of them)
SPREAD_M = 0.015              # sticker centres spread less than this across their long way say nothing of the skin's tilt
PRIOR_STEP_M = 0.002          # measure: the skin height field's grid
PRIOR_MARGIN_M = 0.02         # past the outermost stickers along the limb
PRIOR_HALF_WIDTH_M = 0.045    # across the limb, each side of its axis
PRIOR_Z_M = (-0.025, 0.02)    # skin within this of the limb frame's plane: the table and the limb's flanks lie below
PRIOR_MIN_POINTS = 3          # overhead depth points in a cell for it to hold a height
NARROW_DROP_M = 0.012         # narrow_end: a limb's width is where its skin is within this of the crown there
NARROW_RATIO = 0.88           # ... and one end is the narrower when it is under this much of the other's width
PRIOR_BAND_M = 0.015          # coverage is of the cells this close to the limb's axis, and the skin normal's band
SKIN_PLANE_MIN_POINTS = 100   # overhead points on the skin between the patches to take its normal from
CROSS_BIN_M = 0.003           # lateral bin width for tracing the continuous cross-section between patches
CROSS_HALF_WIDTH_M = 0.10     # maximum lateral reach along the connected skin cross-section from the midpoint
CROSS_STEP_M = 0.010          # maximum bin-to-bin height jump along a continuous skin cross-section
CROSS_CURVATURE_MIN = 8.0     # minimum convex curvature (1/m, R <= 125 mm) to fit z on the crown
CROSS_PEAK_MARGIN_M = 0.008   # interior crown peak must sit at least this far inside both ends of the cross-section
CROSS_LINE_MIN_RMS_M = 0.0015 # minimum deviation from a straight line to treat a cross-section as curved
CROSS_RMS_RATIO = 0.65        # convex circle fit must cut cross-section RMS below this share of a straight-line fit
CROSS_MAX_RMS_M = 0.004       # maximum geometric RMS residual for a valid convex cross-section circle fit
PRIOR_FIT_MAX_RMS_M = 0.004   # a set-up places the page from the prior when the stickers in view fit it this well


class RefusedError(Exception):
    """A measurement that cannot be kept, saying what to do about it."""


def store_path(site: str, store: Path | None = None) -> Path:
    """Where `site`'s record lives: in `store`, else STORE, read when called (a test points STORE elsewhere; a default
    argument would bind the real one for good: a test that did so forgot the owner's forearm, 2026-12-16)."""
    slug = re.sub(r"[^a-z0-9]+", "-", site.strip().lower()).strip("-")
    if not slug:
        raise ValueError("a constellation needs a site")
    return Path(STORE if store is None else store).expanduser() / f"{slug}.json"


def load(site: str, store: Path | None = None) -> dict | None:
    path = store_path(site, store)
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and record.get("schema") == SCHEMA else None


def save(record: dict, store: Path | None = None) -> Path:
    path = store_path(record["site"], store)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)
    return path


def forget(site: str, store: Path | None = None) -> bool:
    path = store_path(site, store)
    if not path.exists():
        return False
    path.unlink()
    return True


def _center(corners) -> np.ndarray:
    return np.asarray(corners, float).reshape(4, 3).mean(axis=0)


def _side(corners) -> float:
    c = np.asarray(corners, float).reshape(4, 3)
    return float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))


def _snap(side: float, edge_sizes_m) -> float:
    return float(min(edge_sizes_m, key=lambda e: abs(e - side))) if edge_sizes_m else side


def _distances(frames, a: int, b: int) -> list[float]:
    return [float(np.linalg.norm(_center(f[a]) - _center(f[b]))) for f in frames if a in f and b in f]


def _patches(frames, stickers: set[int]) -> list[list[int]]:
    """Stickers joined when their median distance, over the frames that read both, is within PATCH_GAP_M."""
    parent = {m: m for m in stickers}

    def root(m):
        while parent[m] != m:
            parent[m] = parent[parent[m]]
            m = parent[m]
        return m

    for a, b in combinations(sorted(stickers), 2):
        ds = _distances(frames, a, b)
        if ds and float(np.median(ds)) <= PATCH_GAP_M:
            parent[root(a)] = root(b)
    groups: dict[int, list[int]] = {}
    for m in sorted(stickers):
        groups.setdefault(root(m), []).append(m)
    return sorted(groups.values(), key=lambda g: (-len(g), g))


def _patch_gap(frames, p: list[int], q: list[int]) -> tuple[float, float] | None:
    """(median, spread) of the distance between two patches, from their stickers read together: each pair's median
    distance and 10-90th percentile spread over the frames reading both, the patches' the medians of those. Per
    sticker, as the centroid of the stickers in view jumps when one drops out (a patch held still read 9 mm of spread
    that way, its stickers' pairs 0.4 mm). None when no pair was read together in 3 frames."""
    medians, spreads = [], []
    for a in p:
        for b in q:
            ds = _distances(frames, a, b)
            if len(ds) >= 3:
                medians.append(float(np.median(ds)))
                spreads.append(float(np.percentile(ds, 90) - np.percentile(ds, 10)))
    if not medians:
        return None
    return float(np.median(medians)), float(np.median(spreads))


def _sticker_travel(frames, m: int) -> float:
    """How far a sticker's centre ranged over the frames reading it: the diagonal of its 10-90th percentile box."""
    at = [_center(f[m]) for f in frames if m in f]
    if len(at) < 2:
        return 0.0
    return float(np.linalg.norm(np.percentile(at, 90, axis=0) - np.percentile(at, 10, axis=0)))


def _limb_patches(frames, patches: list[list[int]], *, level: bool = False
                  ) -> tuple[list[list[int]], tuple[float, float] | None]:
    """The limb's patches and the gap between them: the two that kept their distance over the frames and sit a limb's
    span apart, at about one height when `level` (patches that did not move tell no more), the most stickers, then
    the steadiest; else the largest, alone, and no gap."""
    pairs = []
    for p, q in combinations(patches, 2):
        gap = _patch_gap(frames, p, q)
        if (gap and LIMB_SPAN_M[0] <= gap[0] <= LIMB_SPAN_M[1] and gap[1] <= RIGID_SPREAD_M
                and (not level or abs(_height(frames, p) - _height(frames, q)) <= LEVEL_M)):
            pairs.append((len(p) + len(q), -gap[1], p, q, gap))
    if not pairs:
        return patches[:1], None
    _, _, p, q, gap = max(pairs, key=lambda x: x[:2])
    return [p, q], gap


def _shadows(frames, kept: set[int], seen: Counter) -> set[int]:
    """Stickers read within SHADOW_M of another's centre, the other read more often: one sticker read under two ids,
    as the overhead now and then read the owner's 274 as 356 (2026-12-16). Never two stickers: they cannot overlap."""
    centres = {m: np.median([_center(f[m]) for f in frames if m in f], axis=0) for m in kept}
    shadows = set()
    for a, b in combinations(sorted(kept), 2):
        if float(np.linalg.norm(centres[a] - centres[b])) <= SHADOW_M:
            shadows.add(min((a, b), key=lambda m: (seen[m], -m)))   # the one read less often
    return shadows


def _height(frames, patch: list[int]) -> float:
    """A patch's height in the arm base: the median over the frames of its stickers' centres' mean height."""
    return float(np.median([np.mean([_center(f[m])[2] for m in patch if m in f])
                            for f in frames if any(m in f for m in patch)]))


def enroll(site: str, frames: list[dict[int, list]], edge_sizes_m, *, drop=(), limb: bool = False,
           min_seen: int | None = None) -> dict:
    """The limb's constellation from overhead frames (sticker id -> four corners in the arm base) taken while the
    person moved it: its stickers with their sizes, its patches, the largest sticker at each end, and the strays.
    `limb` (an arm or a leg) needs a patch at each end; elsewhere one patch that moved will do."""
    frames = [{int(m): c for m, c in f.items()} for f in frames if f]
    if not frames:
        raise RefusedError("the overhead read no stickers: put the limb under it, stickers up")
    dropped = {int(m) for m in drop}
    seen = Counter(m for f in frames for m in f)
    floor = max(2, MIN_SEEN_FRACTION * len(frames)) if min_seen is None else min_seen
    kept = {m for m, n in seen.items() if n >= floor and m not in dropped}
    kept -= (shadows := _shadows(frames, kept, seen))
    noise = sorted(m for m in seen if m not in kept and m not in dropped and m not in shadows)
    if not kept:
        raise RefusedError(f"no sticker held in view: the overhead read {sorted(seen)} only in passing")
    # A limb that moved shows which stickers ride with it: those that stayed put (a sheet on the table, however near)
    # are strays. One that held still, or moved one end only, is told by where its stickers lie instead: two patches
    # a limb's span apart at about one height. Motion helps; it is never asked for.
    moving = {m for m in kept if _sticker_travel(frames, m) >= MIN_TRAVEL_M}
    own, gap = _limb_patches(frames, _patches(frames, moving)) if moving else ([], None)
    if gap is None:
        still_own, still_gap = _limb_patches(frames, _patches(frames, kept), level=True)
        if still_gap is not None or not own:
            own, gap = still_own, still_gap
    if limb and gap is None:
        found = " | ".join(", ".join(map(str, p)) for p in _patches(frames, kept))
        raise RefusedError(f"the overhead has not read a sticker patch at each end of the limb (it reads {found}): "
                           "both patches need to face it")
    sizes = {m: _snap(float(np.median([_side(f[m]) for f in frames if m in f])), edge_sizes_m) for m in kept}
    ends = [max(p, key=lambda m: (sizes[m], seen[m], -m)) for p in own] if gap else []
    return {"schema": SCHEMA, "site": site, "enrolled_utc": _utc(), "frames": len(frames),
            "stickers": {str(m): {"edge_m": sizes[m], "seen": seen[m]} for p in own for m in p},
            "patches": own, "ends": ends, "span_mm": round(gap[0] * 1000.0, 1) if gap else None,
            "strays": sorted(m for m in kept if not any(m in p for p in own)), "noise": noise,
            "shadows": sorted(shadows), "dropped": sorted(dropped)}


def measure(record: dict, frames: list[dict[int, list]], *, points_base=None, min_frames: int = 5) -> dict:
    """The enrolled limb held still: each of its stickers in view (corners, the median over the frames), how far each
    centre wandered, the clear skin between the end patches' sticker boxes, and the limb's prior (`prior`) from those
    corners and the overhead's skin points (`points_base`, in the arm base). A sticker turned from the overhead in
    this pose is listed unseen, as a set-up needs one of each patch only; a patch none of whose stickers it sees is
    refused, as a draw's set-up would wait for it."""
    enrolled = {int(m) for m in record["stickers"]}
    frames = [{int(m): c for m, c in f.items() if int(m) in enrolled} for f in frames]
    frames = [f for f in frames if f]
    if len(frames) < min_frames:
        raise RefusedError(f"the overhead read the limb in {len(frames)} frames, not {min_frames}: put it under the overhead")
    seen = {m for f in frames for m in f}
    patches = [[int(m) for m in p] for p in record.get("patches") or ()] or [sorted(enrolled)]
    blind = [p for p in patches if not seen.intersection(p)]
    if blind:
        raise RefusedError(f"the overhead never saw a sticker of the patch {'; '.join(', '.join(map(str, p)) for p in blind)}"
                           ": turn the limb so that patch faces it and measure again")
    corners, spread = {}, {}
    for m in sorted(seen):
        stack = np.stack([np.asarray(f[m], float).reshape(4, 3) for f in frames if m in f])
        corners[m] = np.median(stack, axis=0)
        spread[m] = float(np.max(np.linalg.norm(stack.mean(axis=1) - corners[m].mean(axis=0), axis=1)))
    moving = sorted(m for m, s in spread.items() if s > STILL_SPREAD_M)
    if moving:
        raise RefusedError(f"stickers {', '.join(map(str, moving))} moved up to {max(spread.values()) * 1000:.1f} mm while "
                      "measuring: keep the limb still and measure again")
    out = {"measured_utc": _utc(), "frames": len(frames),
           "spread_mm": {str(m): round(s * 1000.0, 2) for m, s in spread.items()},
           "unseen": sorted(enrolled - seen)}
    if record.get("ends") and len(patches) == 2:
        out["clear_mm"] = _clear_mm(record, patches, corners)
        out["prior"] = prior(patches, corners, points_base)
    return {**record, "measured": out}


def _clear_mm(record: dict, patches: list[list[int]], corners: dict[int, np.ndarray]) -> float:
    """The clear skin along the limb between the end patches' stickers' boxes, mm."""
    a, b = (np.mean([corners[m].mean(axis=0) for m in p if m in corners], axis=0) for p in patches)
    axis = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
    reach = [max(float(np.dot(c.mean(axis=0) - a, axis)) + _box_half(c, record, m)
                 for m, c in corners.items() if m in patches[0]),
             min(float(np.dot(c.mean(axis=0) - a, axis)) - _box_half(c, record, m)
                 for m, c in corners.items() if m in patches[1])]
    return round(max(reach[1] - reach[0], 0.0) * 1000.0, 1)


def _normal(c: np.ndarray) -> np.ndarray:
    """A sticker's face normal from its four corners, turned up toward the overhead (+z of the arm base)."""
    n = np.cross(c[1] - c[0], c[3] - c[0]) + np.cross(c[3] - c[2], c[1] - c[2])
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    return n if n[2] >= 0.0 else -n


def limb_frame(patches: list[list[int]], corners: dict[int, np.ndarray], points_base=None) -> np.ndarray:
    """base_from_limb, the frame a limb's prior is kept in: its origin always stays midway between the two patches'
    centres (`(a + b) / 2`), preserving page placement compatibility and flank cliff margins. Its up (`z`) comes from
    the overhead skin points over the middle half between the patches: on a convex curved limb with an interior upward
    crown, `z` is fitted over a symmetric +-PRIOR_BAND_M band centred on that crown so adding or dropping a flank
    sticker does not tilt the page; on a flat or weakly curved surface, `z` is fitted over the symmetric band about
    the midpoint; without enough skin points, `z` falls back to the stickers' mean face normal. `x` is the patch span
    `b - a` projected onto `z`'s plane (oriented with `b - a`), and `y = z x x`.

    Trade-off: when stickers sit only on a steep flank, `z` (the crown normal) can differ from the local skin normal
    directly under the origin; pressed strokes track every local skin normal (`max_deg=0.0`) and ride/hover strokes
    lean within `page.surface.pen_lean_deg` to accommodate that curvature."""
    a, b = (np.mean([corners[m].mean(axis=0) for m in p if m in corners], axis=0) for p in patches)
    mid, span = 0.5 * (a + b), b - a
    n = np.mean([_normal(c) for c in corners.values()], axis=0)
    if points_base is not None:
        pts = np.asarray(points_base, float).reshape(-1, 3)
        detected = _skin_crown(pts, a, b)
        if detected is not None:
            anchor_cand, ridge_dir, _is_crown = detected
            fitted = _skin_plane_normal(pts, a, b, anchor_cand, ridge_dir)
            if fitted is not None:
                n = fitted
    z = n / max(float(np.linalg.norm(n)), 1e-9)
    if z[2] < 0.0:
        z = -z
    x = span - float(span @ z) * z
    if float(np.linalg.norm(x)) < 1e-9:
        ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = ref - float(ref @ z) * z
    x /= max(float(np.linalg.norm(x)), 1e-9)
    if float(x @ span) < 0.0:
        x = -x
    out = np.eye(4)
    out[:3, 0], out[:3, 1], out[:3, 2], out[:3, 3] = x, np.cross(z, x), z, mid
    return out


def _trace_side(across: np.ndarray, rise: np.ndarray, y_seed: float, z0: float, side: int) -> list[tuple[float, float]]:
    """The skin's (y, z) bin by bin outward from `y_seed` (`side` -1 or 1), one empty bin allowed, until the height
    jumps: the table beside the limb, or a hand over it."""
    out, z_last, missed = [], z0, False
    for step in range(1, round(CROSS_HALF_WIDTH_M / CROSS_BIN_M) + 1):
        near = ((np.abs(across - y_seed - side * step * CROSS_BIN_M) <= 0.5 * CROSS_BIN_M)
                & (np.abs(rise - z_last) <= CROSS_STEP_M * (1.5 if missed else 1.0)))
        if np.count_nonzero(near) >= 3:
            z_last, missed = float(np.median(rise[near])), False
            out.append((float(np.median(across[near])), z_last))
        elif missed:
            break
        else:
            missed = True
    return out


def _connected_profile(across: np.ndarray, rise: np.ndarray,
                       y_seed: float = 0.0) -> tuple[np.ndarray, np.ndarray] | None:
    """The skin's profile (y, z) across the limb, followed outward from `y_seed` while its height is continuous, so the
    table and whatever hangs beside the limb stay out. None with too few points or too short a profile."""
    near = np.abs(across - y_seed) <= 2.0 * CROSS_BIN_M
    for lowest, highest in ((-0.015, 0.020), (-0.030, 0.060)):
        seed = near & (rise >= lowest) & (rise <= highest)
        if np.count_nonzero(seed) >= 5:
            break
    else:
        return None
    z0 = float(np.median(rise[seed]))
    steady = rise[seed][np.abs(rise[seed] - z0) <= CROSS_STEP_M]
    z0 = float(np.median(steady)) if len(steady) >= 5 else z0
    profile = (_trace_side(across, rise, y_seed, z0, -1)[::-1] + [(float(np.median(across[seed])), z0)]
               + _trace_side(across, rise, y_seed, z0, 1))
    return tuple(np.array(profile).T) if len(profile) >= 7 else None


def _fit_circle(ys: np.ndarray, zs: np.ndarray) -> tuple[float, float, float, float] | None:
    """The circle (yc, zc, r, rms) through a cross-section's points, each point's distance from it the residual."""
    from scipy.optimize import least_squares

    (yc, zc, d), *_ = np.linalg.lstsq(np.c_[2.0 * ys, 2.0 * zs, np.ones_like(ys)], ys * ys + zs * zs, rcond=None)
    if (r2 := yc * yc + zc * zc + d) <= 1e-8:
        return None
    fit = least_squares(lambda c: np.hypot(ys - c[0], zs - c[1]) - c[2], [yc, zc, np.sqrt(r2)], method="lm")
    yc, zc, r = map(float, fit.x)
    return None if r <= 1e-4 else (yc, zc, r, float(np.sqrt(np.mean(fit.fun ** 2))))


def _convex_crown_peak(ys: np.ndarray, zs: np.ndarray) -> tuple[float, float] | None:
    """Return (y_crown, z_crown) when the lateral profile shows an interior convex upward limb crown, else None."""
    line_coef = np.polyfit(ys, zs, 1)
    rms_line = float(np.sqrt(np.mean((zs - np.polyval(line_coef, ys)) ** 2)))
    if rms_line < CROSS_LINE_MIN_RMS_M:
        return None
    circ = _fit_circle(ys, zs)
    if circ is None:
        return None
    yc, zc, r, rms_circ = circ
    if zc >= float(np.median(zs)) or (1.0 / r) < CROSS_CURVATURE_MIN:
        return None
    if not (ys[0] + CROSS_PEAK_MARGIN_M <= yc <= ys[-1] - CROSS_PEAK_MARGIN_M):
        return None
    if rms_circ >= CROSS_RMS_RATIO * rms_line or rms_circ >= CROSS_MAX_RMS_M:
        return None
    return yc, zc + r


def _slice_crown(ac: np.ndarray, ri: np.ndarray, *, y_seed: float = 0.0,
                 min_curv: float = 4.0) -> tuple[float, float] | None:
    """Return (y_crown, z_crown) of one longitudinal slice, or None when flat or invalid."""
    prof = _connected_profile(ac, ri, y_seed=y_seed)
    if prof is None:
        return None
    py, pz = prof
    rms_line = float(np.sqrt(np.mean((pz - np.polyval(np.polyfit(py, pz, 1), py)) ** 2)))
    circ = None if rms_line < CROSS_LINE_MIN_RMS_M else _fit_circle(py, pz)
    if circ is None or circ[1] >= float(np.median(pz)) or (1.0 / circ[2]) < min_curv:
        return None
    if not (py[0] + CROSS_PEAK_MARGIN_M <= circ[0] <= py[-1] - CROSS_PEAK_MARGIN_M):
        return None
    if circ[3] >= CROSS_MAX_RMS_M:
        return None
    return circ[0], circ[1] + circ[2]


def _initial_corridor_trend(points: np.ndarray, mid: np.ndarray, xh: np.ndarray,
                            half_len: float) -> tuple[float, float]:
    """Estimate initial (slope_x, dy_dx) from narrow longitudinal slices of the skin corridor so flank-sticker height
    bias in `(b[2] - a[2])` never corrupts longitudinal detrending or oblique-chord alignment."""
    base_up = np.array([0.0, 0.0, 1.0])
    yh = np.cross(base_up, xh)
    rel = points - mid
    along, across, rise = rel @ xh, rel @ yh, rel @ base_up
    in_box = ((np.abs(along) < half_len) & (np.abs(across) <= CROSS_HALF_WIDTH_M)
              & (rise >= -0.060) & (rise <= 0.080))
    if int(np.sum(in_box)) < SKIN_PLANE_MIN_POINTS:
        return 0.0, 0.0
    al, ac, ri = along[in_box], across[in_box], rise[in_box]
    edges = np.linspace(-half_len, half_len, 4)
    xs, ys_pk, zs_pk = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (al >= lo) & (al < hi)
        if int(np.sum(m)) < 30:
            continue
        peak = _slice_crown(ac[m], ri[m])
        if peak is not None:
            xs.append(float(np.median(al[m])))
            ys_pk.append(peak[0])
            zs_pk.append(peak[1])
    if len(xs) < 2 or (max(xs) - min(xs)) <= 1e-3:
        return 0.0, 0.0
    xs_arr = np.asarray(xs)
    dz_dx = float(np.polyfit(xs_arr, zs_pk, 1)[0])
    dy_dx = float(np.polyfit(xs_arr, ys_pk, 1)[0])
    return (dz_dx if abs(dz_dx) < 0.8 else 0.0), (dy_dx if abs(dy_dx) < 1.2 else 0.0)


def _ridge_trend(al: np.ndarray, ac: np.ndarray, ri: np.ndarray,
                 yc: float, y_seed: float) -> tuple[float, float] | None:
    """Estimate (dy_crown/d_along, dz_crown/d_along) from front vs back halves of the middle corridor."""
    halves = []
    for sign in (-1.0, 1.0):
        mask = (sign * al) > 0.0
        if int(np.sum(mask)) < 40:
            continue
        peak = _slice_crown(ac[mask], ri[mask], y_seed=y_seed, min_curv=0.0)
        if peak is not None and abs(peak[0] - yc) < 0.025:
            halves.append((float(np.median(al[mask])), peak[0], peak[1]))
    if len(halves) != 2 or abs(halves[1][0] - halves[0][0]) <= 1e-3:
        return None
    dx = halves[1][0] - halves[0][0]
    return (halves[1][1] - halves[0][1]) / dx, (halves[1][2] - halves[0][2]) / dx


def _rotate_axis_h(axis_h: np.ndarray, yh: np.ndarray, xh: np.ndarray, dy_dx: float) -> np.ndarray:
    """Rotate horizontal axis `axis_h` toward lateral drift `dy_dx * yh`, oriented along `xh`."""
    rotated = axis_h + dy_dx * yh
    rotated /= float(np.linalg.norm(rotated))
    return rotated if float(rotated @ xh) >= 0.0 else -rotated


def _skin_crown(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool] | None:
    """Locate a curved limb's upward-facing crown and horizontal ridge axis over the middle half between `a` and `b`.
    Returns (anchor, axis_horizontal, is_crown), or None when degenerate or too sparse."""
    mid, span = 0.5 * (a + b), b - a
    xh = np.array([span[0], span[1], 0.0])
    xh_norm = float(np.linalg.norm(xh))
    if xh_norm < 1e-3 or float(np.linalg.norm(span)) < 4e-3:
        return None
    base_up = np.array([0.0, 0.0, 1.0])
    xh /= xh_norm
    half_len = 0.25 * xh_norm
    slope_x, init_dy = _initial_corridor_trend(points, mid, xh, half_len)
    axis_h = _rotate_axis_h(xh, np.cross(base_up, xh), xh, init_dy)
    slope_x *= float(axis_h @ xh)
    anchor, is_crown = mid.copy(), False
    for pass_idx in range(2):
        yh = np.cross(base_up, axis_h)
        rel = points - anchor
        along, across = rel @ axis_h, rel @ yh
        rise = rel @ base_up - slope_x * along
        in_corridor = ((np.abs(along) < half_len) & (np.abs(across) <= CROSS_HALF_WIDTH_M)
                       & (rise >= -0.045) & (rise <= 0.060))
        if int(np.sum(in_corridor)) < SKIN_PLANE_MIN_POINTS:
            return None
        al_c, ac_c, ri_c = along[in_corridor], across[in_corridor], rise[in_corridor]
        prof = _connected_profile(ac_c, ri_c)
        crown = None if prof is None else _convex_crown_peak(*prof)
        if crown is None:
            return mid, xh, False
        yc, z_top = crown
        is_crown = True
        trend = _ridge_trend(al_c, ac_c, ri_c, yc, yc if pass_idx > 0 else 0.0)
        anchor = anchor + yc * yh + z_top * base_up
        anchor = anchor - float((anchor - mid) @ axis_h) * axis_h
        if trend is not None:
            dy_dx, dz_dx = trend
            if abs(dy_dx) < 0.5:
                axis_h = _rotate_axis_h(axis_h, yh, xh, dy_dx)
            if abs(dz_dx) < 0.5:
                slope_x += dz_dx
    return anchor, axis_h, is_crown


def _skin_plane_normal(points: np.ndarray, a: np.ndarray, b: np.ndarray,
                       anchor: np.ndarray, axis_hint: np.ndarray) -> np.ndarray | None:
    """The skin's normal about `anchor`: a plane through the points of the band PRIOR_BAND_M each side of the limb's
    axis over the middle half between the patches, fitted again to those within 5 mm of it, the band turned with the
    plane twice. None with too few points."""
    def plane(band):
        centre = band.mean(axis=0)
        normal = np.linalg.svd(band - centre, full_matrices=False)[2][2]
        return centre, normal if normal[2] >= 0.0 else -normal

    half_len, n = 0.25 * float(np.linalg.norm(b - a)), np.array([0.0, 0.0, 1.0])
    for _ in range(3):
        x = axis_hint - float(axis_hint @ n) * n
        if (length := float(np.linalg.norm(x))) < 1e-6:
            return None
        along, across, rise = ((points - anchor) @ np.c_[x / length, np.cross(n, x / length), n]).T
        strip = (np.abs(along) < half_len) & (np.abs(across) <= PRIOR_BAND_M) & (np.abs(rise) <= 0.060)
        if np.count_nonzero(strip) < SKIN_PLANE_MIN_POINTS:
            return None
        band = points[strip & (np.abs(rise - np.median(rise[strip])) <= 0.025)]
        if len(band) < SKIN_PLANE_MIN_POINTS:
            return None
        centre, normal = plane(band)
        band = band[np.abs((band - centre) @ normal) <= 0.005]
        if len(band) < SKIN_PLANE_MIN_POINTS:
            return None
        n = plane(band)[1]
    return n


def _moved(m: np.ndarray, pts) -> np.ndarray:
    return np.asarray(pts, float) @ m[:3, :3].T + m[:3, 3]


def skin_surface(points_limb, x_range: tuple[float, float]) -> dict:
    """The skin's height over the limb frame's x-y grid, PRIOR_STEP_M cells across +-PRIOR_HALF_WIDTH_M: per cell,
    the median height of the overhead's points in it, null where it read fewer than PRIOR_MIN_POINTS. Points outside
    PRIOR_Z_M (the table, the limb's flanks, a hand over it) are left out."""
    x0, y0, step = float(x_range[0]), -PRIOR_HALF_WIDTH_M, PRIOR_STEP_M
    nx, ny = int(np.ceil((x_range[1] - x0) / step)), int(round(2 * PRIOR_HALF_WIDTH_M / step))
    from scipy.stats import binned_statistic_2d

    x, y, z = np.asarray(points_limb, float).reshape(-1, 3).T
    skin = (z >= PRIOR_Z_M[0]) & (z <= PRIOR_Z_M[1])
    if not skin.any():
        rows = np.full((ny, nx), np.nan)
    else:
        edges = [y0 + step * np.arange(ny + 1), x0 + step * np.arange(nx + 1)]
        rows, *_ = binned_statistic_2d(y[skin], x[skin], z[skin],
                                       lambda v: np.median(v) if len(v) >= PRIOR_MIN_POINTS else np.nan, bins=edges)
    return {"x0": round(x0, 5), "y0": round(y0, 5), "step": step, "nx": nx, "ny": ny,
            "z_mm": [[round(float(v) * 1000.0, 2) if np.isfinite(v) else None for v in row] for row in rows]}


def surface_at(surface: dict, x: float, y: float) -> float | None:
    """The height field's height (m) at limb-frame (x, y): its cell's; None outside the grid or where it read none."""
    i, j = int(np.floor((x - surface["x0"]) / surface["step"])), int(np.floor((y - surface["y0"]) / surface["step"]))
    if not (0 <= i < surface["nx"] and 0 <= j < surface["ny"]):
        return None
    height = surface["z_mm"][j][i]
    return None if height is None else height / 1000.0


def prior(patches: list[list[int]], corners: dict[int, np.ndarray], points_base=None) -> dict:
    """A still limb's prior, in its limb frame: each sticker's corners, and from the overhead's skin points the skin's
    height field, how much of the band along the limb's axis it covers, and how far each sticker's centre sits above
    the skin under it (a sticker is a tenth of a millimetre thick)."""
    base_from_limb = limb_frame(patches, corners, points_base)
    limb_from_base = np.linalg.inv(base_from_limb)
    stickers = {m: _moved(limb_from_base, c) for m, c in sorted(corners.items())}
    out = {"stickers": {str(m): np.round(c, 5).tolist() for m, c in stickers.items()}}
    points = None if points_base is None else np.asarray(points_base, float).reshape(-1, 3)
    if points is None or not len(points):
        return out
    xs = [float(c[:, 0].min()) for c in stickers.values()] + [float(c[:, 0].max()) for c in stickers.values()]
    surface = skin_surface(_moved(limb_from_base, points), (min(xs) - PRIOR_MARGIN_M, max(xs) + PRIOR_MARGIN_M))
    rise = _rise_mm(stickers, surface)
    # The stickers lie on the skin. Their corners come through the bus's colour-frame depth and the skin from the raw
    # aligned depth the set-up lifts with, which on the owner's forearm read it 2 to 3 mm above all four stickers:
    # the skin is moved by their median, which is kept, and what is left per sticker is the check.
    shift = float(np.median(list(rise.values()))) if len(rise) >= 2 else 0.0
    surface["z_mm"] = [[None if v is None else round(v + shift, 2) for v in row] for row in surface["z_mm"]]
    band = [v for j, row in enumerate(surface["z_mm"]) for v in row
            if abs(surface["y0"] + (j + 0.5) * surface["step"]) <= PRIOR_BAND_M]
    out.update(surface=surface, surface_shift_mm=round(shift, 2), sticker_rise_mm=_rise_mm(stickers, surface),
               coverage=round(sum(v is not None for v in band) / max(len(band), 1), 3))
    return out


def _rise_mm(stickers: dict[int, np.ndarray], surface: dict) -> dict[str, float]:
    """How far each sticker's centre sits above the skin under it, mm; stickers over no measured cell left out."""
    rise = {}
    for m, c in stickers.items():
        centre = c.mean(axis=0)
        under = surface_at(surface, float(centre[0]), float(centre[1]))
        if under is not None:
            rise[str(m)] = round((float(centre[2]) - under) * 1000.0, 2)
    return rise


def _box_half(c: np.ndarray, record: dict, m: int) -> float:
    edge = float(record["stickers"][str(m)]["edge_m"]) or _side(c)
    return edge * QUIET_SCALE / 2.0 + MARGIN_M


def sheet_frame(corners_base: dict) -> np.ndarray:
    """base_from_page for a sheet of stickers read in the arm base (id -> corners), as a draw sets its page up: the
    origin amid the corners, z off the skin (through three or more spread stickers' centres, else their mean face
    normal), x the arm base's x laid onto that plane."""
    corners = np.array([np.asarray(c, float).reshape(4, 3) for c in corners_base.values()])
    centres = corners.mean(axis=1)
    z = np.mean([_normal(c) for c in corners], axis=0)
    if len(centres) >= 3:
        _, spread, axes = np.linalg.svd(centres - centres.mean(axis=0))
        if spread[1] > SPREAD_M:
            z = axes[2] if axes[2] @ z >= 0.0 else -axes[2]
    return _on_plane(corners.reshape(-1, 3).mean(axis=0), z)


def _on_plane(origin: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The frame at `origin` with this z and the arm base's x laid onto its plane."""
    z = z / max(float(np.linalg.norm(z)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = ref - float(ref @ z) * z
    x /= max(float(np.linalg.norm(x)), 1e-12)
    out = np.eye(4)
    out[:3, 0], out[:3, 1], out[:3, 2], out[:3, 3] = x, np.cross(z, x), z, origin
    return out


def register(prior: dict, corners_base: dict) -> tuple[np.ndarray, float, list[int]] | None:
    """Where the measured limb lies now: base_from_limb, the prior's stickers fitted rigidly by all their corners to
    the same stickers read now in the arm base, with the fit's rms (m) and the stickers it used; None with fewer than
    two of them in view. Any two will do, from either end: the prior holds the rest."""
    common = sorted(int(m) for m in (prior.get("stickers") or {}) if int(m) in {int(k) for k in corners_base})
    if len(common) < 2:
        return None
    live = {int(k): v for k, v in corners_base.items()}
    src = np.vstack([np.asarray(prior["stickers"][str(m)], float).reshape(4, 3) for m in common])
    dst = np.vstack([np.asarray(live[m], float).reshape(4, 3) for m in common])
    base_from_limb = rigid_fit(src, dst)
    rms = float(np.sqrt(np.mean(np.sum((_moved(base_from_limb, src) - dst) ** 2, axis=1))))
    return base_from_limb, rms, common


def hidden_stickers(prior: dict, base_from_limb: np.ndarray, seen) -> dict[int, np.ndarray]:
    """The prior's stickers not in `seen`, where it puts them in the arm base: a sticker no camera reads now is still
    on the skin, and a stroke must keep off it."""
    seen = {int(m) for m in seen}
    return {int(m): _moved(base_from_limb, np.asarray(c, float).reshape(4, 3))
            for m, c in (prior.get("stickers") or {}).items() if int(m) not in seen}


def spot_xy(prior: dict, spot: dict | None = None) -> tuple[float, float]:
    """Where a page's centre goes in the limb's frame (m): the middle of the clear stretch along the axis between the two
    patches' innermost sticker edges, or a program's `spot` (ros_program.limb_spot), so far from there toward the patch
    it names and to that way's left. ValueError when this limb carries none of the stickers it names. Patches lie
    either side of the limb frame's origin by its making."""
    stickers = {int(m): np.asarray(c, float).reshape(4, 3) for m, c in (prior.get("stickers") or {}).items()}
    near = [c[:, 0].max() for c in stickers.values() if c[:, 0].mean() < 0.0]
    far = [c[:, 0].min() for c in stickers.values() if c[:, 0].mean() > 0.0]
    x_mid = (max(near) + min(far)) / 2.0 if near and far else 0.0
    if spot is None:
        return float(x_mid), 0.0
    named = [stickers[int(m)][:, 0].mean() for m in spot["toward"] if int(m) in stickers]
    if not named:
        raise ValueError(f"the spot is toward stickers {', '.join(map(str, spot['toward']))}, and this limb carries "
                         f"{', '.join(map(str, sorted(stickers)))}: choose the spot again")
    way = 1.0 if float(np.mean(named)) > 0.0 else -1.0
    return float(x_mid + way * float(spot["along_m"])), way * float(spot["across_m"])


def _skin_height(prior: dict, x: float, y: float) -> float:
    """The prior's skin at limb-frame (x, y) (m): its cell's height, or the nearest one that was read."""
    surface = prior.get("surface")
    if not surface:
        return 0.0
    height = surface_at(surface, x, y)
    if height is not None:
        return height
    points = surface_points(prior)
    return float(points[np.argmin(np.hypot(points[:, 0] - x, points[:, 1] - y)), 2]) if len(points) else 0.0


def page_frame(prior: dict, base_from_limb: np.ndarray, spot: dict | None = None) -> np.ndarray:
    """base_from_page on a measured limb: its origin on the skin (the prior's height there) at the middle of the clear
    stretch or at the program's `spot` (spot_xy), z the limb's (the skin's normal between the patches), x the arm
    base's x laid onto that plane as sheet_frame lays it, so that a design keeps its turn to
    the robot as before."""
    x_at, y_at = spot_xy(prior, spot)
    origin = _moved(base_from_limb, np.array([[x_at, y_at, _skin_height(prior, x_at, y_at)]]))[0]
    return _on_plane(origin, base_from_limb[:3, 2])


def lies_deg(prior: dict, corners_base: dict) -> float | None:
    """Which way the limb's frame runs on the page a draw would lay now (page_frame), in the page's degrees: a design
    lies turned the other way by as much on the limb. None while the stickers in view do not place the prior."""
    placed = register(prior, corners_base)
    if placed is None or placed[1] > PRIOR_FIT_MAX_RMS_M:
        return None
    along = page_frame(prior, placed[0])[:3, :3].T @ placed[0][:3, 0]
    return round(float(np.degrees(np.arctan2(along[1], along[0]))), 1)


def narrow_end(prior: dict, patches: list[list[int]]) -> list[int]:
    """The patch at the limb's narrower end, an arm's wrist or a leg's ankle; empty when it tapers too little to tell.
    From the skin between the patches, the third of it next to each."""
    surface, stickers = prior.get("surface"), prior.get("stickers") or {}
    at = [[_center(stickers[str(m)])[0] for m in patch if str(m) in stickers] for patch in patches]
    if not surface or len(at) != 2 or not all(at):
        return []
    ends = [float(np.mean(xs)) for xs in at]
    z = np.array([[np.nan if v is None else v / 1000.0 for v in row] for row in surface["z_mm"]], float)
    x = surface["x0"] + (np.arange(z.shape[1]) + 0.5) * surface["step"]
    widths = []
    for here, there in (ends, ends[::-1]):
        third = z[:, np.abs(x - here - (there - here) / 6.0) <= abs(there - here) / 6.0]
        third = third[:, np.isfinite(third).any(axis=0)]
        if not third.shape[1]:
            return []
        widths.append(float(np.median(np.sum(third > np.nanmax(third, axis=0) - NARROW_DROP_M, axis=0))))
    return list(patches[int(np.argmin(widths))]) if min(widths) < NARROW_RATIO * max(widths) else []


def surface_points(prior: dict) -> np.ndarray:
    """The prior's skin as points in its limb frame, one at each measured cell's centre, (N, 3) metres."""
    surface = prior.get("surface")
    if not surface:
        return np.zeros((0, 3))
    pts = [[surface["x0"] + (i + 0.5) * surface["step"], surface["y0"] + (j + 0.5) * surface["step"], z / 1000.0]
           for j, row in enumerate(surface["z_mm"]) for i, z in enumerate(row) if z is not None]
    return np.asarray(pts, float).reshape(-1, 3)


def setup_view(record: dict, ov_corners: dict) -> tuple[dict, tuple, list[list[int]]]:
    """At a set-up: the overhead's enrolled stickers (strays dropped), the pair to centre the page between (the
    largest in view at each end), and the end patches none of whose stickers are in view."""
    enrolled = {int(m) for m in record.get("stickers") or {}}
    seen = {int(m): c for m, c in ov_corners.items() if int(m) in enrolled}
    patches = [list(map(int, p)) for p in record.get("patches") or ()]
    if len(patches) != 2:
        return seen, (), []
    missing = [p for p in patches if not any(m in seen for m in p)]
    if missing:
        return seen, (), missing
    size = {int(m): float(v["edge_m"]) for m, v in record["stickers"].items()}
    pair = tuple(max((m for m in p if m in seen), key=lambda m: (size.get(m, 0.0), -m)) for p in patches)
    return seen, pair, []


WATCH_FRAMES = 900            # a watch enrolls over the last this many frames (about 5 min at the overhead's 3 Hz)
WATCH_MIN_SEEN = 5            # read this often since the watch began, a sticker is the limb's to consider
SETTLE_S = 2.0                # the limb still this long with the arm at rest is measured
SETTLE_SPREAD_M = 0.002       # still: no enrolled sticker's centre wanders past this over SETTLE_S
FRESH_S = 1.5                 # a frame older than this says nothing of where the limb is now


class LimbWatch:
    """Learns the limb under the overhead with nobody asking (`tatbot ros constellation watch`).

    Fed the overhead's sticker frames and whether the arm is at rest, each `step` enrolls the stickers seen since the
    watch began (motion helps; it is never asked for) and keeps the record while they hold, then measures the limb's
    prior once it has held still SETTLE_S with the arm at rest, out of the overhead's view, and again whenever its
    stickers change. `status` says where it got to: looking, found (stickers, not yet both ends), settling (both
    ends: hold still), measuring, ready (at once for one patch, as on a head: it has no prior to measure)."""

    def __init__(self, site: str, edge_sizes_m, *, limb: bool, store: Path | None = None):
        self.site, self.sizes, self.limb, self.store = site, list(edge_sizes_m), limb, store
        self.frames: deque = deque(maxlen=WATCH_FRAMES)   # (wall s, {id: (4, 3) corners in the arm base})
        self.rest: deque = deque(maxlen=400)              # (wall s, the arm at rest)
        self.record = load(site, store)
        self.changed = time.time() if self.record else 0.0

    def add_frame(self, t: float, corners: dict) -> None:
        self.frames.append((float(t), {int(m): np.asarray(c, float).reshape(4, 3) for m, c in corners.items()}))

    def add_rest(self, t: float, at_rest: bool) -> None:
        self.rest.append((float(t), bool(at_rest)))

    def step(self, t: float, skin, on_measuring=None) -> dict:
        """Enroll again; measure a limb that has settled (`skin()`: the overhead's skin points in the arm base, which
        may raise RefusedError; `on_measuring(status)` first, as a measure takes a few seconds). The status."""
        if not any(f for ft, f in self.frames if ft >= t - FRESH_S):
            return self.status("looking", "no sticker in view")
        try:
            fresh = enroll(self.site, [f for _, f in self.frames if f], self.sizes, limb=self.limb,
                           min_seen=WATCH_MIN_SEEN)
        except RefusedError as refused:
            return self.status("found", str(refused))
        if not self._same_limb(fresh):
            self.record, self.changed = fresh, t
            save(fresh, self.store)
        if not self._has_shape_to_learn() or (self.record.get("measured") or {}).get("prior"):
            return self.status("ready", "")
        recent = [f for ft, f in self.frames if ft >= t - SETTLE_S and f]
        why = self._unsettled(recent, t)
        if why:
            return self.status("settling", why)
        if on_measuring is not None:
            on_measuring(self.status("measuring", ""))
        try:
            self.record = measure(self.record, recent, points_base=skin())
        except RefusedError as refused:
            return self.status("settling", str(refused))
        self.changed = t
        save(self.record, self.store)
        return self.status("ready", "")

    def _has_shape_to_learn(self) -> bool:
        """`measure` finds a prior between two end patches only: a head's one patch is learned once enrolled."""
        return bool(self.record.get("ends")) and len(self.record.get("patches") or ()) == 2

    def _same_limb(self, fresh: dict) -> bool:
        kept = self.record or {}
        return (set(kept.get("stickers") or ()) == set(fresh["stickers"])
                and kept.get("patches") == fresh["patches"])

    def _unsettled(self, recent: list[dict], t: float) -> str:
        """Why the limb cannot be measured now, or "" when it can."""
        rest = [r for rt, r in self.rest if rt >= t - SETTLE_S]
        if not rest:   # first: with the software off no holding still will do
            return "waiting for the robot arm's software, which is off or starting"
        if len(recent) < 5:
            return "hold still a moment"
        enrolled = {int(m) for m in self.record["stickers"]}
        for m in enrolled & {m for f in recent for m in f}:
            centres = np.array([_center(f[m]) for f in recent if m in f])
            if float(np.max(np.linalg.norm(centres - np.median(centres, axis=0), axis=1))) > SETTLE_SPREAD_M:
                return "hold still a moment"
        if any(not {m for f in recent for m in f} & set(p) for p in self.record["patches"]):
            return "turn the limb so both sticker patches face the camera"
        if not all(rest):
            return "waiting for the robot's arm to rest, out of the camera's view"
        return ""

    def status(self, state: str, note: str) -> dict:
        record = self.record or {}
        prior = (record.get("measured") or {}).get("prior") or {}
        latest = self.frames[-1][1] if self.frames else {}
        return {"site": self.site, "state": state, "note": note,
                "stickers": sorted(int(m) for m in record.get("stickers") or ()),
                "patches": record.get("patches") or [], "ends": record.get("ends") or [],
                "narrow_end": narrow_end(prior, record.get("patches") or []),
                "in_view": sorted(int(m) for m in latest), "measured": bool(prior),
                "coverage": prior.get("coverage"), "changed": round(self.changed, 3),
                "lies_deg": lies_deg(prior, latest) if prior else None,
                "layout": prior.get("stickers") or {}}   # the stickers in the limb's frame: a view lays the limb by them


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

"""Close-up ink inspection: the pen held low over the drawing, the wrist D405 photographing the paper about its tip,
each frame put on the page through the wrist gauge, and every planned stroke scored for the ink along it.

The draw's far views (inspect.aim, ~240 mm out at ~50 deg) resolve ~2.5 px/mm, and their CAD camera pose puts views
several millimetres apart: a 0.5 mm line of light ink does not show in them. Held 12 mm over the paper the camera
is ~170 mm from it (~3.9 px/mm), and the gauge pins its pose where it looks: the pen's tip is a fixed point in the
camera's frame (gauge.py), so the CAD pose turned until the paper's measured normal is the page's, then moved until
that point is the arm's tip, is right about the tip, which is where a hold keeps the page (HOLD_RADIUS_M).
"""
from __future__ import annotations

import numpy as np

from tatbot_session import gauge

HOLD_RADIUS_M = 0.025    # page within this of a hold's tip is kept: farther, the paper recedes and a turn error grows
INK_DELTA_E = 25.0       # distance in OpenCV's 8-bit Lab from the paper's local colour that reads as ink
BACKGROUND_MM = 3.0      # the paper's local colour: the median over a square this wide (a 0.5 mm line is not it)
SAMPLE_M = 0.0005        # a stroke is scored at points this far apart


def _turn(a, b) -> np.ndarray:
    """The least rotation taking unit vector a onto unit vector b."""
    a, b = np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


def anchored(base_from_cam, tcp, frame: gauge.Frame, cal: dict, page_normal) -> np.ndarray:
    """The camera's pose with its tilt and its place from the gauge: base_from_cam (CAD) turned the least so that
    the paper's normal measured in `frame` is the page's, then moved so that the gauge's contact point (the fitted
    tip less its offset along the normal) lands on the arm's tip `tcp` (base)."""
    rot = np.asarray(base_from_cam, float)[:3, :3]
    up = np.asarray(page_normal, float)
    if up @ (rot @ frame.n) < 0:   # both toward the camera
        up = -up
    rot = _turn(rot @ frame.n, up) @ rot
    contact = np.asarray(cal["tip_cam_m"], float) - float(cal["offset_m"]) * frame.n
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rot, np.asarray(tcp, float) - rot @ contact
    return out


def on_paper(base_from_page, base_from_cam, frame: gauge.Frame) -> np.ndarray:
    """base_from_page moved along its normal onto the paper this frame's depth measures (through the camera pose
    base_from_cam): the draw's page height is minutes old and the arm's tip height drifts (2 mm over an hour on
    2026-10-03), which at the camera's ~48 deg off the normal moves every rectified point ~2 mm."""
    page = np.asarray(base_from_page, float).copy()
    paper = (base_from_cam @ [*frame.c, 1.0])[:3]
    page[:3, 3] += float((paper - page[:3, 3]) @ page[:3, 2]) * page[:3, 2]
    return page


def on_skin(skin, base_from_cam, frame: gauge.Frame):
    """A curved page's `skin` (PageSurface) moved along its normal onto the skin this frame's depth measures about
    the tip (through base_from_cam), as on_paper moves a flat page: (its base, the moved skin)."""
    from tatbot_session import curved

    cam = np.asarray(base_from_cam, float)
    gap, normal = skin.height_over((cam @ [*frame.c, 1.0])[:3])
    about = gauge.ring(frame)   # the skin about the tip it did see, rather than its point under the pen
    seen = curved.skin_gap(skin, about @ cam[:3, :3].T + cam[:3, 3]) if len(about) else None
    base = np.asarray(skin.base, float).copy()
    base[:3, 3] += (gap if seen is None else seen) * normal
    return base, skin.moved(base)


def in_clear(window, px_per_mm: float, clear_m, margin_m: float = 0.001) -> np.ndarray:
    """The page image pixels inside the print's clear centre (`clear_m`, the print's page) less margin_m:
    outside it the stencil's printed border would read as ink."""
    from tatbot_session import inspect as ins

    hx, hy = (v / 2 - margin_m for v in clear_m)
    gx, gy = ins.page_grid(window, px_per_mm)
    return (np.abs(gx) <= hx) & (np.abs(gy) <= hy)


def _program_samples(program: dict) -> np.ndarray:
    """All 2D stroke (densified at SAMPLE_M) and stipple sample points in the page frame."""
    parts = [pts[:, :2] for _, pts in _samples(program) if len(pts)]
    for op in program.get("ops", []):
        if op.get("op") in ("stipple", "probe_fan") and op.get("points_m"):
            raw = np.asarray(op["points_m"], float)
            parts.append(raw[:, :2] if raw.ndim == 2 else raw.reshape(-1, 2))
    return np.concatenate(parts) if parts else np.zeros((0, 2), float)


def _compact_cross(centre: np.ndarray, step_m: float, limit: int) -> list[np.ndarray]:
    """Five-point cross about `centre` deduplicated by `step_m / 3` and truncated to `limit`."""
    cross = [centre + np.array(d, float)
             for d in ([0.0, 0.0], [step_m, 0.0], [-step_m, 0.0], [0.0, step_m], [0.0, -step_m])]
    kept: list[np.ndarray] = []
    for p in cross:
        if all(np.linalg.norm(p - k) > step_m / 3 for k in kept):
            kept.append(p)
    return kept[:limit]


def _voronoi_refine(pts: np.ndarray, chosen: list[np.ndarray], init_max: float, iters: int = 5) -> list[np.ndarray]:
    """Lloyd Voronoi-centroid refinement keeping the iterate with the lowest max uncovered distance."""
    if len(chosen) <= 1:
        return chosen
    arr = np.asarray(chosen, float)
    best, best_max = arr.copy(), float(init_max)
    for _ in range(iters):
        nearest = np.argmin(np.linalg.norm(pts[:, None, :] - arr[None, :, :], axis=2), axis=1)
        updated = arr.copy()
        for k in range(len(arr)):
            mask = nearest == k
            if mask.any():
                updated[k] = pts[mask].mean(axis=0)
        cand_max = float(np.linalg.norm(pts[:, None, :] - updated[None, :, :], axis=2).min(axis=1).max())
        arr = updated
        if cand_max < best_max:
            best, best_max = arr.copy(), cand_max
    return [row.copy() for row in best]


def holds(program: dict, step_m: float, limit: int = 12) -> list[np.ndarray]:
    """Page points to hold the pen over: on compact drawings (every sample within max(step_m, 14 mm) of the centre),
    the centre and a step to each side along the page axes so the pen never hides the only view; on larger drawings,
    uniform farthest-point coverage over all stroke and stipple samples starting from the centroid until every sample
    lies within max(step_m, 14 mm) of a hold or `limit` holds are placed."""
    if limit <= 0:
        return []
    pts = _program_samples(program)
    if not len(pts):
        return []
    thresh = max(float(step_m), 0.014)
    centre = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
    if float(np.max(np.linalg.norm(pts - centre, axis=1))) <= thresh:
        return _compact_cross(centre, step_m, limit)
    chosen = [pts.mean(axis=0)]
    dists = np.linalg.norm(pts - chosen[0], axis=1)
    while len(chosen) < limit and float(dists.max()) > thresh:
        nxt = pts[int(np.argmax(dists))]
        chosen.append(nxt.copy())
        dists = np.minimum(dists, np.linalg.norm(pts - nxt, axis=1))
    return _voronoi_refine(pts, chosen, float(dists.max()))


def _rotated_heading(used: np.ndarray, yaw_rad: float) -> np.ndarray:
    """4x4 tool-down heading pose whose TCP +X sits at `yaw_rad` from page +X about page +Z."""
    page = np.asarray(used, float)
    z = -page[:3, 2]
    x = np.cos(yaw_rad) * page[:3, 0] + np.sin(yaw_rad) * page[:3, 1]
    x /= np.linalg.norm(x)
    out = np.eye(4, dtype=float)
    out[:3, 0], out[:3, 1], out[:3, 2] = x, np.cross(z, x), z
    return out


def _page_normal(skin, used: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Outward unit surface normal in the page frame at page point `xy`."""
    if hasattr(skin, "normals_page"):
        n = np.asarray(skin.normals_page(np.atleast_2d(xy))[0], float)
    else:
        p_base = (np.asarray(used, float) @ np.array([xy[0], xy[1], 0.0, 1.0]))[:3]
        n = np.asarray(used, float)[:3, :3].T @ np.asarray(skin.foot(p_base)[2], float)
    norm = float(np.linalg.norm(n))
    return n / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0], float)


def _cam_incidence_deg(normal_page: np.ndarray, yaw_rad: float, cam_offset_tcp: np.ndarray,
                       hover_m: float = 0.012) -> float:
    """Viewing incidence angle (deg) from local surface normal to camera origin at tool-down `yaw_rad`."""
    ox, oy, oz = (float(v) for v in cam_offset_tcp)
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    vec = np.array([ox * c + oy * s, ox * s - oy * c, -oz + hover_m], float)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(float(normal_page @ vec) / norm, -1.0, 1.0))))


def _nearest_order(items: list[tuple[np.ndarray, np.ndarray]],
                   anchor: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Greedy nearest-neighbor ordering of `(xy, heading)` holds starting from `anchor`."""
    remaining = list(items)
    ordered: list[tuple[np.ndarray, np.ndarray]] = []
    cur = np.asarray(anchor, float)
    while remaining:
        idx = min(range(len(remaining)), key=lambda i: float(np.linalg.norm(remaining[i][0] - cur)))
        nxt = remaining.pop(idx)
        ordered.append(nxt)
        cur = nxt[0]
    return ordered


def hold_headings(
    holds_xy,
    used: np.ndarray,
    base_heading: np.ndarray,
    skin,
    cam_offset_tcp,
    *,
    inc_thresh_deg: float = 50.0,
    pos_yaw_deg: float = 105.0,
    neg_yaw_deg: float = -90.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Assign each close-up hold a tool-down heading and group holds by yaw band (`0`, `+pos`, `-neg`).

    On flat pages (`skin is None`), returns `[(xy, base_heading) for xy in holds_xy]` unchanged.
    On curved pages, evaluates local surface normal `n(xy)` against the nominal camera view vector at
    `base_heading`; keeps `base_heading` where incidence `< inc_thresh_deg`, otherwise routes to
    `base_yaw + pos_yaw_deg` or `base_yaw + neg_yaw_deg` according to which azimuth reduces incidence on the
    local flank. Holds are grouped by yaw band (`0`, then `+pos_yaw_deg`, then `neg_yaw_deg`) with
    nearest-neighbor ordering within each band so wrist swivel happens at most twice per inspection.
    """
    pts = [np.asarray(xy, float) for xy in holds_xy]
    if not pts or skin is None or cam_offset_tcp is None:
        return [(xy, base_heading) for xy in pts]
    from tatbot_session import ready

    used_arr = np.asarray(used, float)
    cam_off = np.asarray(cam_offset_tcp, float).reshape(3)
    base_yaw = ready.heading_yaw(used_arr, base_heading)
    pos_yaw = base_yaw + float(np.radians(pos_yaw_deg))
    neg_yaw = base_yaw + float(np.radians(neg_yaw_deg))
    pos_heading = _rotated_heading(used_arr, pos_yaw)
    neg_heading = _rotated_heading(used_arr, neg_yaw)

    bands: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {0: [], 1: [], 2: []}
    for xy in pts:
        n = _page_normal(skin, used_arr, xy)
        inc0 = _cam_incidence_deg(n, base_yaw, cam_off)
        if inc0 < inc_thresh_deg:
            bands[0].append((xy, base_heading))
            continue
        inc_pos = _cam_incidence_deg(n, pos_yaw, cam_off)
        inc_neg = _cam_incidence_deg(n, neg_yaw, cam_off)
        if min(inc_pos, inc_neg) >= inc0 - 1e-6:
            bands[0].append((xy, base_heading))
        elif inc_pos <= inc_neg:
            bands[1].append((xy, pos_heading))
        else:
            bands[2].append((xy, neg_heading))

    ordered: list[tuple[np.ndarray, np.ndarray]] = []
    anchor = pts[0]
    for band_id in (0, 1, 2):
        if not bands[band_id]:
            continue
        chunk = _nearest_order(bands[band_id], anchor)
        ordered.extend(chunk)
        anchor = chunk[-1][0]
    return ordered


def extent(program: dict, margin_m: float = HOLD_RADIUS_M) -> tuple[float, float, float, float]:
    """The page window the close-up images cover: the drawing's box and `margin_m` about it."""
    pts = np.array([p for op in program.get("ops", []) if op.get("op") in ("stroke", "stipple", "probe_fan") for p in op["points_m"]], float)
    lo, hi = pts.min(axis=0) - margin_m, pts.max(axis=0) + margin_m
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def ink_score(page_bgr, valid, px_per_mm: float) -> np.ndarray:
    """Each page pixel's Lab distance from the paper's local colour (0 off the views): ink of any colour, and
    the arm's soft shadows drop out with the local median."""
    import cv2

    lab = cv2.cvtColor(np.asarray(page_bgr, np.uint8), cv2.COLOR_BGR2LAB)
    if valid.any():
        lab[~valid] = np.median(lab[valid], axis=0).astype(np.uint8)
    k = int(round(BACKGROUND_MM * px_per_mm)) | 1
    background = cv2.medianBlur(lab, max(5, k))
    score = np.linalg.norm(lab.astype(np.float32) - background.astype(np.float32), axis=2)
    score[~valid] = 0.0
    return score


def _samples(program: dict) -> list[tuple[dict, np.ndarray]]:
    """Each stroke op and its page points every SAMPLE_M along it."""
    out = []
    for op in program.get("ops", []):
        if op.get("op") != "stroke" or not op.get("points_m"):
            continue
        pts = np.asarray(op["points_m"] + ([op["points_m"][0]] if op.get("closed") else []), float)
        parts = [pts[:1]]
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / SAMPLE_M)))
            parts.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
        out.append((op, np.concatenate(parts)))
    return out


def _score(samples, near, valid, extent_m, px_per_mm: float, shift=(0.0, 0.0)):
    """Per stroke (seen, inked) boolean arrays with every sample moved by `shift` (page metres)."""
    from tatbot_session import inspect as ins

    h, w = valid.shape
    out = []
    for _, pts in samples:
        px = np.round(ins.to_image_px(pts + np.asarray(shift, float), extent_m, px_per_mm)).astype(int)
        inside = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        seen = np.zeros(len(px), bool)
        seen[inside] = valid[px[inside, 1], px[inside, 0]]
        inked = seen.copy()
        inked[seen] = near[px[seen, 1], px[seen, 0]] > 0
        out.append((seen, inked))
    return out


def _undistort_norm(px: np.ndarray, k: np.ndarray, dist: np.ndarray, dist_model: str = "") -> np.ndarray:
    """Pixels (N, 2) -> undistorted normalised camera coordinates.

    Under librealsense's `inverse_brown_conrady` (SDK `rsutil.h`, `scripts/lib/rgbd_geometry.py`), the
    five coefficients `(k1, k2, p1, p2, k3)` *project* an undistorted ray to a distorted pixel with
    tangential terms evaluated at the radially scaled point; undistorting inverts that map via ten
    fixed-point iterations instead of evaluating the polynomial forward.
    """
    import cv2

    pts = np.asarray(px, float).reshape(-1, 2)
    coeffs = np.asarray(dist, float).ravel()
    model = str(dist_model).lower()
    if ("inverse_brown_conrady" in model or "brownconradyinverse" in model) and len(coeffs) >= 5:
        xo = (pts[:, 0] - k[0, 2]) / k[0, 0]
        yo = (pts[:, 1] - k[1, 2]) / k[1, 1]
        x, y = xo.copy(), yo.copy()
        k1, k2, p1, p2, k3 = coeffs[:5]
        if np.any(coeffs[:5]):
            for _ in range(10):
                r2 = x * x + y * y
                icdist = 1.0 / (1.0 + ((k3 * r2 + k2) * r2 + k1) * r2)
                xq, yq = x / icdist, y / icdist
                delta_x = 2.0 * p1 * xq * yq + p2 * (r2 + 2.0 * xq * xq)
                delta_y = 2.0 * p2 * xq * yq + p1 * (r2 + 2.0 * yq * yq)
                x, y = (xo - delta_x) * icdist, (yo - delta_y) * icdist
        return np.stack([x, y], axis=1)
    return cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), np.asarray(k, float), coeffs).reshape(-1, 2)


_CORNER_ORDERS = tuple(
    [(i + s) % 4 for i in range(4)] for s in range(4)
) + tuple(
    [(s - i) % 4 for i in range(4)] for s in range(4)
)


def _parse_fiducials(fiducials: dict[int, np.ndarray] | list[dict]) -> dict[int, np.ndarray]:
    if isinstance(fiducials, list):
        return {int(t["id"]): np.asarray(t["corners_m"], float).reshape(4, 3)
                for t in fiducials if "id" in t and "corners_m" in t}
    if isinstance(fiducials, dict):
        return {int(i): np.asarray(c, float).reshape(4, 3) for i, c in fiducials.items()}
    return {}


def _solve_best_pnp(nominal: dict[int, np.ndarray], seen: dict[int, np.ndarray], ordered_ids: list[int],
                    img_norm: np.ndarray, fx: float, max_rms_px: float):
    import cv2

    best = None
    for order in _CORNER_ORDERS:
        obj = np.concatenate([nominal[i][order] for i in ordered_ids]).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img_norm.astype(np.float64), np.eye(3), None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            continue
        ok, rvec, tvec = cv2.solvePnP(obj, img_norm.astype(np.float64), np.eye(3), None, rvec, tvec, True,
                                      cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        rot_cand, _ = cv2.Rodrigues(rvec)
        if (-(rot_cand.T @ tvec.ravel()))[2] <= 0.0:
            continue
        proj, _ = cv2.projectPoints(obj, rvec, tvec, np.eye(3), None)
        rms = float(np.sqrt(np.mean((np.linalg.norm(proj.reshape(-1, 2) - img_norm, axis=1) * fx) ** 2)))
        if best is None or rms < best[0]:
            best = (rms, rot_cand, tvec.ravel())
    return None if best is None or best[0] > max_rms_px else best


def _detect_36h11(gray: np.ndarray):
    """Detect AprilTag 36h11 markers across OpenCV 4.6 (`detectMarkers`) and 4.7+/5 (`ArucoDetector`)."""
    import cv2

    aruco = cv2.aruco
    dictionary = (aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
                  if hasattr(aruco, "getPredefinedDictionary")
                  else aruco.Dictionary_get(aruco.DICT_APRILTAG_36h11))
    # OpenCV 4.6 has both spellings, and a bare DetectorParameters() wraps a null pointer there.
    params = (aruco.DetectorParameters_create() if hasattr(aruco, "DetectorParameters_create")
              else aruco.DetectorParameters())
    if hasattr(aruco, "ArucoDetector"):
        return aruco.ArucoDetector(dictionary, params).detectMarkers(gray)
    return aruco.detectMarkers(gray, dictionary, parameters=params)


def pnp_pose(
    bgr: np.ndarray,
    k: np.ndarray,
    dist: np.ndarray,
    fiducials: dict[int, np.ndarray] | list[dict],
    base_from_page: np.ndarray,
    *,
    dist_model: str = "",
    min_markers: int = 2,
    max_rms_px: float = 5.0,
) -> tuple[np.ndarray, dict] | None:
    """Fallback camera pose (`base_from_cam`, info) from AprilTag 36h11 stickers on the page when wrist depth
    fails to read the pen/skin. `fiducials` maps tag id -> (4, 3) page-frame corners (or a list of dicts with
    `id` and `corners_m`). Returns None if fewer than `min_markers` match or reprojection RMS exceeds `max_rms_px`."""
    import cv2

    nominal = _parse_fiducials(fiducials)
    if len(nominal) < min_markers:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else np.asarray(bgr, np.uint8)
    corners, ids, _ = _detect_36h11(gray)
    if ids is None:
        return None
    seen = {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel(), strict=True) if int(i) in nominal}
    if len(seen) < min_markers:
        return None
    k_arr = np.asarray(k, float)
    ordered_ids = sorted(seen)
    img_norm = _undistort_norm(np.concatenate([seen[i] for i in ordered_ids]), k_arr, dist, dist_model)
    best = _solve_best_pnp(nominal, seen, ordered_ids, img_norm, float(k_arr[0, 0]), max_rms_px)
    if best is None:
        return None
    rms, rot, tvec = best
    cam_from_page = np.eye(4, dtype=float)
    cam_from_page[:3, :3], cam_from_page[:3, 3] = rot, tvec
    base_from_cam = np.asarray(base_from_page, float) @ np.linalg.inv(cam_from_page)
    return base_from_cam, {"stickers": ordered_ids, "rms_px": round(rms, 3), "source": "pnp"}


def _bare_fracs(seen: np.ndarray, inked: np.ndarray) -> list[list[float]]:
    """Contiguous fractional intervals [f0, f1] along a stroke that were seen and had no ink."""
    n = len(seen)
    if n == 0:
        return []
    bare = seen & ~inked
    out, start = [], None
    for i, flag in enumerate(list(bare) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            out.append([round(start / n, 4), round(i / n, 4)])
            start = None
    return out


def coverage(program: dict, score, valid, extent_m, px_per_mm: float, *, tol_m: float = 0.0015,
             threshold: float = INK_DELTA_E, search_m: float = 0.008) -> dict:
    """Per stroke and per resource: the share of its points the views saw (`seen`), the share of seen points with
    ink within tol_m of the plan (`ink`, None unseen), and the share of the whole plan with ink (`ink_of_plan`);
    plus the page shift within search_m that finds the most ink (`best_shift_m`, with the shares there)."""
    import cv2

    ink_px = (score > threshold).astype(np.uint8)
    r = max(1, int(round(tol_m * 1000 * px_per_mm)))
    near = cv2.dilate(ink_px, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    samples = _samples(program)
    # the search scores on the ink itself, not widened by tol_m: widened, every shift within tol_m of the true one
    # ties, and the least of them is taken
    sharp = cv2.dilate(ink_px, np.ones((3, 3), np.uint8))
    steps = np.arange(-search_m, search_m + 1e-9, 0.0005)
    best, best_ink = (0.0, 0.0), -1
    for dx in steps:
        for dy in steps:
            ink = sum(int(i.sum()) for _, i in _score(samples, sharp, valid, extent_m, px_per_mm, (dx, dy)))
            if ink > best_ink or (ink == best_ink and np.hypot(dx, dy) < np.hypot(*best)):
                best, best_ink = (float(dx), float(dy)), ink

    def rows(shift):
        strokes, per = [], {}
        for (op, _), (seen, inked) in zip(samples, _score(samples, near, valid, extent_m, px_per_mm, shift), strict=True):
            n_pts, n_seen, n_ink = int(len(seen)), int(seen.sum()), int(inked.sum())
            row = {"id": op.get("id"), "resource_id": op.get("resource_id"), "points": n_pts,
                   "seen_points": n_seen, "inked_points": n_ink, "seen": float(seen.mean()) if n_pts else 0.0,
                   "ink": float(n_ink / n_seen) if n_seen else None,
                   "ink_of_plan": float(n_ink / n_pts) if n_pts else 0.0,
                   "bare_fracs": _bare_fracs(seen, inked)}
            strokes.append(row)
            agg = per.setdefault(row["resource_id"], [0, 0, 0])
            agg[0], agg[1], agg[2] = agg[0] + n_seen, agg[1] + n_ink, agg[2] + n_pts
        return strokes, {
            k: {"total_points": t, "seen_points": s, "seen": (s / t if t else 0.0),
                "ink": (i / s if s else None), "ink_of_plan": (i / t if t else 0.0)}
            for k, (s, i, t) in per.items()
        }

    strokes, resources = rows((0.0, 0.0))
    shifted, shifted_resources = rows(best)
    # a shift is named only where it finds more ink than the plan does: over a stencil's printed markers the sharp
    # search lands on their edges, and the drawing itself reads worse there than where it was planned
    def inked(per) -> float:
        return sum(r["seen_points"] * (r["ink"] or 0.0) for r in per.values())

    if inked(shifted_resources) <= inked(resources):
        best, shifted, shifted_resources = (0.0, 0.0), strokes, resources
    return {"strokes": strokes, "resources": resources, "threshold": threshold, "tol_m": tol_m,
            "sample_m": SAMPLE_M, "best_shift_m": list(best),
            "at_best_shift": {"strokes": shifted, "resources": shifted_resources}}


def overlay(page_bgr, result: dict, program: dict, extent_m, px_per_mm: float) -> np.ndarray:
    """The close-up page with each planned stroke drawn green where it found ink (over half its seen points),
    red where it did not, grey where it was not seen."""
    import cv2

    from tatbot_session import inspect as ins

    out = np.asarray(page_bgr, np.uint8).copy()
    found = {s["id"]: s for s in result["strokes"]}
    for op in program.get("ops", []):
        if op.get("op") != "stroke" or not op.get("points_m"):
            continue
        s = found.get(op.get("id"), {})
        colour = (128, 128, 128) if s.get("ink") is None else ((0, 200, 0) if s["ink"] > 0.5 else (0, 0, 255))
        pts = op["points_m"] + ([op["points_m"][0]] if op.get("closed") else [])
        px = np.round(ins.to_image_px(pts, extent_m, px_per_mm)).astype(np.int32)
        cv2.polylines(out, [px], False, colour, 1, cv2.LINE_AA)
    return out

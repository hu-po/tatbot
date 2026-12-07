"""Stencil tracking (ros/README.md 4.4): the pen tip on the print, measured with the wrist D405.

With `page.track.mode` log or correct, the wrist D405 stays open through a draw's op loop. Worker processes
measure the tip on the print. trusted_read takes an accepted map fit with at least MAP_MIN_MARKERS codes,
otherwise it tries the markers' own depth (lifted_hold). Both fits use the same full-frame detections.
The mapped fit snaps the gauge ring to the surface and inverts marker corners on the gauge hold's
0.4 mm grid. For a pinhole camera it projects only blocks that could reach a decoded corner.

The tracker processes:
- the goal's own gauge holds when seeding the correction filter or rigid watch;
- with `hover_stop`, a fresh frame at each stroke's hover before it descends, fitted at once (at_hover);
- a fresh frame at the end of each stroke's final lift. With page.track.lift_reading false, the filter's newest
  accepted moving reading with an added or moved verdict supplies the stroke end (off_plan), if one exists;
- with per-stroke correction or a curved page's stencil watch, and positive `stroke_s`, a frame at most every
  stroke_s seconds, grabbed off the executor's thread with the joints the frame arrived at. Moving readings keep no
  skin patch and are no hover's print (printed); under the stencil watch they move nothing, end no stroke for
  off_plan, and only stop a stroke (Tracker._watch_drawn).
Each wrist or overhead observation offered to the page filter is logged in <run>/track-readings.jsonl with its
marker count and observation sigma. Each processed wrist reading gets a row in <run>/track.jsonl. A stopped reading
emits a page event. Moving readings emit
individual page events for held or moved verdicts and a summary after the lift. A frame whose gauge
reads no surface by the tip is read by its own depth instead (print_read), against the goal's gauge holds read so, so
a hover can tell a gauge that missed from a sheet that left (ArmExecutor._print_stays).

An accepted reading gives a residual: where the pen inks (the gauge's tip point carried onto the print) less where
the stack believes the TCP is (FK in the run's page frame). With mode correct the executor moves each stroke's
points by the residual the filter predicts at them (page_filter.PageFilter, with the overhead's marker moves).
Tracker.off_plan checks whether recent stroke ends have a consistent error. Before an eligible lifted stroke, the
executor tries to follow the overhead markers for this error. Without a usable follow the correction field remains
in use. A persistent larger error triggers reacquisition without an operator decision.
"""
from __future__ import annotations

import contextlib
import functools
import itertools
import json
import logging
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tatbot_session import curved, gauge, geometry, timing, watch
from tatbot_session import inspect as ins
from tatbot_session.constellation import (
    CameraIntrinsics,
    ConstellationReference,
    ConstellationTracker,
    WristObservation,
    fit_constellation_frame,
)
from tatbot_session.page_filter import PageFilter
from tatbot_session.ports import Event, Phase
from tatbot_session.reading_log import ReadingLog, _page_context

_TILE = None
FIT_GRID_PX_PER_MM = 2.5   # inspect.tile_fit's 0.4 mm grid
FIT_REACH_PX = 12.0
_ORIG_HOLD_TIP = ins.hold_tip
_ORIG_SKIN_TILT = curved.skin_tilt
_ORIG_SKIN_GAP = curved.skin_gap
_WRIST_DETECTOR_CACHE: dict[tuple[str, frozenset[int]], object] = {}


def consistently_off(offs, limit_m: float, count: int) -> np.ndarray | None:
    """The mean of the last `count` stroke ends' offsets from the plan when each of them and their mean lie past
    limit_m: the strokes landing off the plan one way, which a misread or the readings' scatter does not do. None
    otherwise, or with fewer than `count`."""
    offs = np.asarray(offs[-count:], float).reshape(-1, 2) if count > 0 else np.zeros((0, 2))
    if count < 1 or len(offs) < count:
        return None
    mean = offs.mean(axis=0)
    return mean if (np.linalg.norm(offs, axis=1) > limit_m).all() and np.linalg.norm(mean) > limit_m else None


# A tip read while its stroke drew is measured from the plan's line: the plan's point at the arc the tick asked for runs
# ~0.4 mm ahead of the pen (2026-10-24).
def off_line(points, xy) -> float:
    """How far xy lies from the polyline through `points` (N, 2)."""
    a, b = np.asarray(points, float)[:-1], np.asarray(points, float)[1:]
    t = np.clip(np.einsum("ij,ij->i", xy - a, b - a) / np.maximum(np.einsum("ij,ij->i", b - a, b - a), 1e-18), 0.0, 1.0)
    return float(np.min(np.linalg.norm(a + t[:, None] * (b - a) - xy, axis=1)))


def point_at(op: dict, arc_m: float) -> np.ndarray:
    """The plan's point `arc_m` along a stroke (page metres)."""
    p = geometry.stroke_points(op)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.array([np.interp(arc_m, s, p[:, 0]), np.interp(arc_m, s, p[:, 1])])


def _frame_reference(end, captured_at):
    """Resolve the design reference kept with this grab. Flying references also identify its capture phase."""
    if callable(end):
        phase, xy = end(captured_at)
        return xy, {"plan_end_m": xy.tolist(), "phase": phase}
    return end, {"plan_end_m": None if end is None else end.tolist()}


def _tip(row: dict) -> np.ndarray | None:
    """A fit's tip (`tip_m`) when it is three finite numbers, else None: one that is missing, text, or of another
    length is no tip, and a single number is not one to take both of x and y from."""
    try:
        tip = np.asarray(row.get("tip_m"), float)
    except (TypeError, ValueError):
        return None
    return tip if tip.shape == (3,) and np.isfinite(tip).all() else None


def _init(repo: str, pattern_id: str) -> None:
    global _TILE
    from tatbot_bridge import capture

    capture._lib(Path(repo))
    _TILE = ins.print_artwork(pattern_id)


def _measure(job: dict) -> dict:
    """In the worker: keep the frame under track/ (unless it is kept already), read it, return the log row. A
    reading the run's page cannot take is tried again from the overhead's page when it has seen the sheet move:
    the markers are read through the page's map, which reaches only a centimetre past the page believed."""
    started = time.monotonic()
    with ThreadPoolExecutor(1) as beside:   # the frame is kept while it is read: packing it took 140 ms before each fit
        kept = beside.submit(_keep, job)
        out = _read(job)
        kept.result()
    return timing.pipeline.worker_result(job, out, started)


def _keep(job: dict) -> None:
    if job.get("png"):
        import cv2

        cv2.imwrite(job["png"], job["bgr"])
        np.savez_compressed(job["npz"], depth_raw=job["depth"], q=job["q"], meta=json.dumps(job["meta"]))


def _attach_hover_skin(job: dict, gauged, out: dict) -> None:
    """Attach curved hover skin patches, plus a lifted-marker height fallback when gauge depth dropped out."""
    out["skin_base"], out["skin_wide_base"] = _skin(job, gauged)
    sol = out.get("print_sol") if out.get("skin_base") is None and "print_fit" in out else None
    if sol is not None and sol.get("corners_cam") and out.get("print_markers", 0) >= 3 and job.get("surface") is not None:
        corners = np.asarray(sol["corners_cam"], float)
        pts = _carry_skin(job, corners, np.asarray(job["tcp"], float), len(corners))
        out["print_gap_m"] = round(float(np.median(job["surface"].heights_over(pts))), 6)


DUPLICATE_DIST_PX = 12.0


def _aruco_36h11_detector(min_perimeter: float = 0.008):
    import cv2

    aruco = cv2.aruco
    dictionary = (aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
                  if hasattr(aruco, "getPredefinedDictionary") else aruco.Dictionary_get(aruco.DICT_APRILTAG_36h11))
    # OpenCV 4.6 has both spellings, and there a DetectorParameters() built directly crashes when a field is set.
    params = (aruco.DetectorParameters_create() if hasattr(aruco, "DetectorParameters_create")
              else aruco.DetectorParameters())
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    params.minMarkerPerimeterRate = float(min_perimeter)
    if hasattr(aruco, "ArucoDetector"):
        det = aruco.ArucoDetector(dictionary, params)
        return det.detectMarkers
    return lambda img: aruco.detectMarkers(img, dictionary, parameters=params)


def _detect_constellation_markers(bgr: np.ndarray, allowed_ids: set[int]) -> dict[int, np.ndarray]:
    """Decode unique AprilTag 36h11 constellation stickers (raw + CLAHE), dropping duplicate IDs."""
    import cv2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    detect = _aruco_36h11_detector(min_perimeter=0.008)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    out: dict[int, np.ndarray] = {}
    dups: set[int] = set()
    for img in (gray, clahe.apply(gray)):
        corners, ids, _ = detect(img)
        if ids is None:
            continue
        _merge_constellation_pass(corners, ids.ravel(), allowed_ids, out, dups)
    for mid in dups:
        out.pop(mid, None)
    return out


def _merge_constellation_pass(corners, ids_flat, allowed_ids: set[int], out: dict[int, np.ndarray],
                              dups: set[int]) -> None:
    counts: dict[int, int] = {}
    for mid in ids_flat:
        counts[int(mid)] = counts.get(int(mid), 0) + 1
    for c, mid_raw in zip(corners, ids_flat, strict=True):
        mid = int(mid_raw)
        if counts[mid] > 1:
            dups.add(mid)
            continue
        if mid not in allowed_ids or mid in dups:
            continue
        c_arr = c[0].copy()
        if mid in out:
            if float(np.linalg.norm(c_arr.mean(axis=0) - out[mid].mean(axis=0))) > DUPLICATE_DIST_PX:
                dups.add(mid)
            continue
        out[mid] = c_arr


def _constellation_camera_pose(job: dict) -> np.ndarray | None:
    """Gauge-calibrated base_from_camera anchored to TCP when calibration is present, else URDF pose."""
    cal = job.get("cal")
    tcp = (job.get("tcp") if job.get("tcp") is not None
           else (job.get("move_tcp") if job.get("move_tcp") is not None else job.get("fk_tcp")))
    if isinstance(cal, dict) and tcp is not None and all(k in cal for k in ("mount_from_camera", "tip_mount_m", "tip_cam_m")):
        t_tcp = np.asarray(tcp, dtype=float)
        t_mount = t_tcp.copy()
        t_mount[:3, 3] = t_tcp[:3, 3] - t_tcp[:3, :3] @ np.asarray(cal["tip_mount_m"], dtype=float)
        t_bc = t_mount @ np.asarray(cal["mount_from_camera"], dtype=float)
        tip_cam = np.asarray(cal["tip_cam_m"], dtype=float)
        t_bc[:3, 3] += t_tcp[:3, 3] - (t_bc[:3, :3] @ tip_cam + t_bc[:3, 3])
        return t_bc
    return job.get("base_from_camera")


def _attach_constellation(job: dict, shown: dict, out: dict) -> None:
    if not shown and job.get("constellation_ids") and job.get("bgr") is not None:
        shown.update(_detect_constellation_markers(job["bgr"], set(job["constellation_ids"])))
    cam_pose = _constellation_camera_pose(job)
    if job.get("constellation_ids"):
        fk_tcp = job.get("tcp") if job.get("tcp") is not None else job.get("move_tcp")
        if fk_tcp is None:
            fk_tcp = job.get("fk_tcp")
        if fk_tcp is not None:
            out["_constellation_tcp"] = fk_tcp
        if cam_pose is not None:
            out["_constellation_cam"] = cam_pose
    if shown and cam_pose is not None and job.get("meta") is not None:
        out["_constellation_obs"] = (cam_pose, job["meta"], shown)
        out["constellation_seen"] = sorted(shown)


def _read_stencil(job: dict, gauged: dict, shown: dict) -> dict:
    out = _fit(job, job["used"], gauged, shown)
    read = out.get("surface", True)   # the gauge read a surface by the tip: no prior helps a frame where it did not
    if read and not out.get("accepted") and job.get("overhead") is not None:
        again = _fit(job, job["overhead"], gauged)
        if again.get("fit") and again["margin"] > out.get("margin", -1):
            out = {**again, "prior": "overhead"}
    if job.get("seed") or not read:   # the goal's gauge holds read it too: what a later reading is held to
        pr_job = {**job, "_prefound": shown} if shown and not job.get("frames") else job
        out.update(print_read(pr_job, markers=shown))
    if not read:
        off = np.asarray(out.get("print_off_m", [np.nan] * 2)) * 1e3
        out["error"] += (f"; {out['print_none']}" if "print_none" in out else
                         f"; print {off[0]:+.1f} {off[1]:+.1f} mm off the page by {out['print_markers']} markers")
    if job.get("curved") and job.get("tcp") is not None:
        _attach_hover_skin(job, gauged, out)
    elif (job.get("curved") and job.get("utc") is not None and job.get("surface") is not None
          and job.get("move_tcp") is not None):
        _attach_moving_skin(job, gauged, out)
    return out


def _read(job: dict) -> dict:
    t0, shown = time.perf_counter(), {}   # the fit's own cost, not the session's time; the markers read (shown)
    if _tile(job) is None and job.get("constellation_ids"):   # stickers with no layout of them on the page
        out = {"accepted": False, "surface": True, "fit": False, "error": "constellation mode"}
    else:
        out = _read_stencil(job, _gauged(job), shown)
    _attach_constellation(job, shown, out)
    out["fit_s"], out["shown"] = round(time.perf_counter() - t0, 3), shown
    if job.get("utc") is not None:   # a frame taken while the stroke drew (Tracker.while_drawing), at its own time,
        out.update(moving=True, utc=job["utc"])   # whatever the clock reads: 0.0 is a time
    return out


def near_m(stack: dict) -> float:
    """page.track.near_m: how fast a print's markers weigh less in its fit with their distance from the pen
    (fiducials.stencil.near_weight); 0, or no page.track, weighs them all alike."""
    return float(((stack.get("page") or {}).get("track") or {}).get("near_m", 0.0))


TURN_MARKERS = 3    # a reading's own turn (its markers' layout on the page) is the filter's from this many markers
SKIN_POINTS = 200   # a curved reading's skin about the tip kept for the executor's skin watch
WIDE_POINTS = 4000  # ... and all it saw past the tip's 8 mm, for a stroke's ride along its path (curved.skin_along)
WIDE_KEEP_S = 120.0  # ... kept this long (the executor borrows them for page.surface.rigid.profile_keep_s)


def _gauged(job: dict):
    """The gauge's reading of a job's frame (gauge.measure: the skin under the tip of a curved page), taken at the
    first call and kept: both fits and the skin watch read the one frame, and its 150 ms was each one's again."""
    local = {"curved": True} if job.get("curved") else {}
    return functools.cache(lambda: gauge.measure(job["depth"], job["bgr"], job["meta"], job["cal"], **local))


def _carry_skin(job: dict, points: np.ndarray, tcp: np.ndarray, most: int) -> np.ndarray:
    held = type("Held", (), {"patch": points[np.linspace(0, len(points) - 1, min(most, len(points))).astype(int)]})()
    return curved.untilt(job["used"], curved.hold_patch(held, job["cal"], np.asarray(job["base_from_camera"], float),
                                                        tcp, most=most), tcp[:3, 3], job.get("tilt"))


def _attach_moving_skin(job: dict, gauged, out: dict) -> None:
    """Attach moving-frame skin tilt, fitted plane slope and height gap to `_read`'s output row."""
    if _moving_skin is _ORIG_MOVING_SKIN:
        tilt, gap, slope = _moving_skin_fit(job, gauged)
    else:
        tilt, gap = _moving_skin(job, gauged)
        slope = None
    if tilt is not None:
        out["skin_tilt_rad"] = round(float(tilt), 5)
    if slope is not None:
        out["skin_slope"] = [round(slope[0], 5), round(slope[1], 5)]
    if gap is not None:
        out["skin_gap_m"] = round(float(gap), 6)


def _moving_skin_fit(job: dict, gauged) -> tuple[float | None, float | None, tuple[float, float] | None]:
    """Out-of-plane skin tilt, height gap and plane slope (dh/dx, dh/dy) against job['surface'] from a moving
    curved frame's already-computed gauge ring, sharing one `heights_over` evaluation."""
    frame = gauged()
    ring = np.zeros((0, 3)) if frame is None else gauge.ring(frame)
    if len(ring) < 50:
        return None, None, None
    pts = _carry_skin(job, ring, np.asarray(job["move_tcp"], float), SKIN_POINTS)
    surface = job["surface"]
    if (curved.skin_tilt is not _ORIG_SKIN_TILT or curved.skin_gap is not _ORIG_SKIN_GAP
            or getattr(surface, "base", None) is None
            or (getattr(surface, "extent", None) is None and getattr(surface, "height", None) is None)):
        return curved.skin_tilt(surface, pts), curved.skin_gap(surface, pts), None
    inside, xy = curved._fitted_skin(surface, pts)
    if len(inside) < 50:
        return None, None, None
    h = surface.heights_over(inside)
    gap = float(np.median(h))
    if float(np.min(np.ptp(xy, axis=0))) < geometry.TILT_SPAN_M:
        return None, gap, None
    coef = np.linalg.lstsq(np.column_stack((np.ones(len(xy)), xy)), h, rcond=None)[0]
    slope = (float(coef[1]), float(coef[2]))
    return float(np.arctan(np.hypot(slope[0], slope[1]))), gap, slope


def _moving_skin(job: dict, gauged) -> tuple[float | None, float | None]:
    """Out-of-plane skin tilt and height gap against job['surface'] from a moving curved frame's already-computed
    gauge ring, sharing one `heights_over` evaluation."""
    tilt, gap, _ = _moving_skin_fit(job, gauged)
    return tilt, gap


_ORIG_MOVING_SKIN = _moving_skin


def _watch_skin_job(job: dict) -> tuple[float | None, float | None]:
    """Check moving wrist skin tilt and height gap against `job['surface']` without mutating tracker state."""
    return _moving_skin(job, _gauged(job))


def _skin(job: dict, gauged) -> tuple[list | None, list | None]:
    """A curved page's skin the frame sees 8-20 mm about the tip (gauge.ring), and 8-40 mm (the gauge's support), each
    carried into the base as the gauge holds' patches are (curved.hold_patch: the camera's pose, pinned at the arm's
    tip; turned by the camera tilt the setup's fit took out of them, curved.untilt) and thinned to SKIN_POINTS and
    WIDE_POINTS; None when the gauge reads no skin. The executor reads them against the surface in use
    (ArmExecutor._skin_watch, _ride_over)."""
    frame = gauged()
    if frame is None:
        return None, None
    ring = gauge.ring(frame)
    wide = gauge.ring(frame, outer_m=gauge.SUPPORT_M)
    if len(ring) < 50:
        if len(wide) < 50:
            return None, None
        ring = wide
    tcp = np.asarray(job["tcp"], float)
    return (_carry_skin(job, ring, tcp, SKIN_POINTS).tolist(),
            _carry_skin(job, wide, tcp, WIDE_POINTS).tolist())


def _wrist_detector(tile):
    """Per-process detector with the same threshold windows as the gauge hold."""
    from fiducials import stencil

    key = (tile.family, tile.ids)
    det = _WRIST_DETECTOR_CACHE.get(key)
    if det is None:
        det = stencil.detector(tile)
        _WRIST_DETECTOR_CACHE[key] = det
    return det


class _GridBlocks:
    """Bounding spheres for blocks of the hold's fine surface grid, in page coordinates."""

    def __init__(self, shape, local):
        self.local = local   # identity of inspect's cached geometry, independent of its current pose
        indices = np.arange(len(local)).reshape(shape)
        # Repeat boundary nodes only to measure the bounds of partial blocks.
        side = 16
        padded = np.pad(indices, [(0, -n % side) for n in shape], mode="edge")
        blocks = padded.reshape(padded.shape[0] // side, side, -1, side).transpose(0, 2, 1, 3)
        row = np.arange(shape[0]) // side
        col = np.arange(shape[1]) // side
        self.node_block = (row[:, None] * blocks.shape[1] + col).ravel()
        points = local[blocks.reshape(-1, side**2)]
        self.centres = (points.min(axis=1) + points.max(axis=1)) / 2
        self.radii = np.linalg.norm(points - self.centres[:, None], axis=2).max(axis=1)

    def near(self, corners, pose, k):
        """Every grid node that could project within FIT_REACH_PX of a corner (undistorted pinhole)."""
        from scipy.spatial import cKDTree

        cam = self.centres @ pose[:3, :3].T + pose[:3, 3]
        z = cam[:, 2]
        ahead = z > self.radii
        centre = cam[ahead, :2] / z[ahead, None]
        # For an offset d within the sphere, the change in normalized xy is
        # (d.xy - centre * d.z) / (z + d.z). Bound it before testing the pixel distance.
        radius_px = (max(k[0, 0], k[1, 1]) * self.radii[ahead] * (1 + np.linalg.norm(centre, axis=1))
                     / (z[ahead] - self.radii[ahead]))
        distance, _ = cKDTree(corners).query(centre * k[[0, 1], [0, 1]] + k[:2, 2])
        keep = ~ahead   # a block touching or behind the camera plane needs individual projection
        keep[ahead] = distance <= radius_px + FIT_REACH_PX
        return np.flatnonzero(keep[self.node_block])


_grid_blocks = None


def _corner_grid(extent, pose, k, dist, skin, corners):
    """Project the hold's fine grid. Cull whole blocks only when a pinhole bounds their projection."""
    from tatbot_motion.surface import PageSurface

    if type(skin) is not PageSurface or np.any(dist):
        _, page, uv = ins._grid_to_pixel(extent, FIT_GRID_PX_PER_MM, pose, np.eye(4), k, dist, skin)
    else:
        global _grid_blocks
        shape, page, local, normals = ins._surface_grid_local(skin, extent, FIT_GRID_PX_PER_MM)
        blocks = _grid_blocks
        if blocks is None or blocks.local is not local:
            blocks = _grid_blocks = _GridBlocks(shape, local)
        nodes = blocks.near(corners, pose, k)
        cam = local[nodes] @ pose[:3, :3].T + pose[:3, 3]
        facing = -np.sum((normals[nodes] @ pose[:3, :3].T) * cam, axis=1) / np.linalg.norm(cam, axis=1)
        page, uv = page[nodes], ins._project_cam(cam, k, dist)
        uv[facing < ins.SKIN_FACING] = np.nan
    valid = np.isfinite(uv).all(axis=1)
    return page[valid], uv[valid]


def _invert_page_corners(found, page, uv):
    """The hold's eight-neighbor affine inverse and reach test, over the decoded corners."""
    from scipy.spatial import cKDTree

    if len(uv) < 8:
        return {}
    pixels = np.concatenate(list(found.values()))
    distances, near = cKDTree(uv, balanced_tree=False, compact_nodes=False).query(pixels, k=8)
    good = distances[:, -1].reshape(-1, 4).max(axis=1) <= FIT_REACH_PX
    out = {}
    for idx, (tag_id, keep) in enumerate(zip(found, good, strict=True)):
        if not keep:
            continue
        base = 4 * idx
        out[tag_id] = np.array([
            np.r_[pixels[base + k], 1.0] @ np.linalg.lstsq(
                np.c_[uv[near[base + k]], np.ones(8)], page[near[base + k]], rcond=None
            )[0]
            for k in range(4)
        ])
    return out


def _snap_for_fit(frame, cam_from_page: np.ndarray, surface):
    """Snap `cam_from_page` onto `frame` (plane or curved surface), returning `(snapped, skin)`."""
    if surface is None:
        n = -np.asarray(frame.n, float)
        return ins.snap_to_plane(cam_from_page, n, float(n @ np.asarray(frame.c, float))), None
    placed = surface.moved(cam_from_page)
    gap, normal = placed.height_over(frame.c)
    about_gap = curved.skin_gap(placed, gauge.ring(frame))
    snapped = cam_from_page.copy()
    snapped[:3, 3] += (gap if about_gap is None else about_gap) * normal
    return snapped, surface.moved(snapped)


def _fit_mapped_fast(job: dict, frame, cam_from_page: np.ndarray, tile,
                     markers=None) -> tuple[dict | None, dict[int, np.ndarray]]:
    """Fit one wrist frame with the gauge hold's full-frame markers, ring and fine-grid inverse."""
    from fiducials import stencil

    surface = job.get("surface")
    found = stencil.find(job["bgr"], tile, _wrist_detector(tile))
    if markers is not None:
        markers.update(found)
    if not found or (job.get("curved") and surface is None):
        return None, found
    k, dist = (np.asarray(job["meta"]["color_intrinsics"][key], float) for key in ("k", "coeffs"))
    extent = ins.page_extent(job["page"]["size_m"])
    snapped, skin = _snap_for_fit(frame, cam_from_page, surface)
    axis_cam = (job.get("cal") or {}).get("axis_cam")
    uv = None if skin is None else (skin.foot(job["tip_cam"])[0] if axis_cam is None else skin.along(job["tip_cam"], axis_cam)[0])
    about = ins.tip_on_print(snapped, job["tip_cam"], axis_cam)[:2] if uv is None else np.asarray(uv, float)[:2]
    page, pixels = _corner_grid(extent, snapped, k, dist, skin, np.concatenate(list(found.values())))
    seen = _invert_page_corners(found, page, pixels)
    fit = stencil.fit_points(seen, tile, about=about, near_m=float(job.get("near_m", 0.0)))
    if fit is None:
        return None, found
    corr = ins.correction_matrix(fit["tx_m"], fit["ty_m"], fit["theta_rad"])
    on_print = snapped @ np.linalg.inv(corr)
    tip = ins.tip_on_print(on_print, job["tip_cam"], axis_cam)
    if uv is not None:
        tip[:2] = (corr @ [uv[0], uv[1], 0.0, 1.0])[:2]
    return ({"tip_m": [float(v) for v in tip], "score": fit["score"], "margin": fit["margin"],
             "markers": fit["markers"], "ids": fit["ids"], "rms_m": fit["rms_m"], "accepted": fit["accepted"],
             "cam_from_print": on_print.tolist(), "turn_rad": float(fit["theta_rad"])}, found)


def _tile(job: dict):
    """The print's markers a job is read by: its own (`tile`: a constellation page's stickers,
    constellation.page_layout) or the worker's installed print (_init)."""
    tile = job.get("tile")
    if tile is None:
        return _TILE
    _vision_path()
    return tile


def _vision_path() -> None:
    """scripts/vision (fiducials.stencil) on the path, as inspect.print_artwork puts it for an installed print."""
    import sys

    path = str(ins.repo_root(None) / "scripts/vision")
    if path not in sys.path:
        sys.path.insert(0, path)


def _use_fast_fit(job: dict) -> bool:
    return (ins.hold_tip is _ORIG_HOLD_TIP and isinstance(job.get("bgr"), np.ndarray)
            and hasattr(_tile(job), "ids") and "size_m" in (job.get("page") or {}))


def _fit(job: dict, base_from_page, gauged, markers=None) -> dict:
    """The tip on the print by the print's markers in this frame, on the gauge's surface: inspect.hold_tip, the gauge
    holds' reading. A decoded marker names its place, so a reading needs no gate against band repeats."""
    tile = _tile(job)
    if tile is None:
        return {"fit": None, "error": "no fiducial-tile print installed for the page"}
    frame = gauged()
    if frame is None:   # no pen or no surface by the tip: not a reading of the print (print_read reads it)
        return {"fit": None, "surface": False, "error": "gauge read no surface"}
    axis = (job.get("cal") or {}).get("axis_cam")   # the tip followed down the pen's axis (inspect.tip_on_print)
    cam_from_page = np.linalg.inv(job["base_from_camera"]) @ base_from_page
    prefound = None
    if _use_fast_fit(job):
        read, prefound = _fit_mapped_fast(job, frame, cam_from_page, tile, markers=markers)
    else:
        read = ins.hold_tip([job["bgr"]], [frame], job["meta"], job["tip_cam"], cam_from_page, job["page"], tile,
                            markers=markers, axis_cam=axis, surface=job.get("surface"), curved=bool(job.get("curved")),
                            near_m=float(job.get("near_m", 0.0)))
    read = trusted_read(read, lambda: None if job.get("depth") is None or job.get("bgr") is None else lifted_hold(
        job["bgr"], job["depth"], job["meta"], job["tip_cam"], job["base_from_camera"], base_from_page, tile, read,
        axis_cam=axis, prefound=prefound))   # a job with no frame: the map's alone
    if read is None:
        return {"fit": None, "error": "no marker of the print seen"}
    on_page = np.linalg.inv(job["used"]) @ job["base_from_camera"] @ np.asarray(read["cam_from_print"], float)
    return {"fit": "markers", "tip_m": read["tip_m"], "cam_from_print": read["cam_from_print"],
            "yaw_rad": float(np.arctan2(on_page[1, 0], on_page[0, 0])),   # the print's turn on the page in use
            "inliers": read["markers"], "ids": read["ids"], "score": round(float(read["score"]), 3),
            "margin": round(float(read["margin"]), 3), "rms_m": round(float(read["rms_m"]), 6),
            "accepted": bool(read["accepted"]), **({"lifted": True} if read.get("lifted") else {})}


# A frame's print through the map (inspect.hold_tip: the frame rectified onto the page's skin field) is trusted on
# MAP_MIN_MARKERS markers or more; on fewer, its markers' own depth reads it (lifted_hold, no field), and a thin map
# read neither takes is left out of the filter. A field that one hold extrapolated across a 50 mm triskele stood
# 1.5-1.8 mm under the skin 10-15 mm from it, and the maps rectified on it decoded 2-5 markers of the 9-18 the same
# strokes kept on a better field: their readings spread 3 mm (x -10..+3 mm), the filter took 114 of 115, and its
# corrections ran to 8.5 mm (ros-draw run 1451, 2026-11-19).
MAP_MIN_MARKERS = 5


def trusted_read(mapped: dict | None, lift) -> dict | None:
    """The reading of a frame: the map's (inspect.hold_tip) on MAP_MIN_MARKERS markers or more; else the markers' own
    depth's (`lift()`, lifted_hold, None without one) when it rescues strictly more non-collinear markers than an
    accepted map read (a single collinear column on a curved forearm has no cross-axis roll constraint and shifts the
    projected tip ~1.35 mm off the map's); else the map's (kept accepted when lift was collinear or no richer, left
    unaccepted when lift was absent)."""
    if mapped and mapped.get("accepted") and mapped["markers"] >= MAP_MIN_MARKERS:
        return mapped
    lifted = lift()
    if lifted is not None:
        if (mapped and mapped.get("accepted") and mapped["markers"] >= 2
                and (lifted.get("collinear") or lifted.get("markers", 0) <= mapped["markers"])):
            return mapped
        return lifted
    if mapped and mapped.get("accepted"):
        return {**mapped, "accepted": False, "thin": True}
    return mapped


COLLINEAR_SPREAD_M = 0.004   # RMS perpendicular spread of marker centres below which a 3-D pose cannot constrain roll


def _collinear_markers(ids, tile) -> bool:
    corners = getattr(tile, "corners", None)
    if not corners:
        return False
    centres = np.array([corners[i].mean(axis=0) for i in ids if i in corners], float)
    if len(centres) < 3:
        return True
    s = np.linalg.svd(centres - centres.mean(axis=0), compute_uv=False)
    return float(s[-1] / np.sqrt(len(centres))) < COLLINEAR_SPREAD_M


# A frame's print by its markers' corners lifted by its own depth (print_read), when the map inspect.hold_tip reads
# them through keeps too few (above): the map is rectified over the page believed, and a sheet moved off it leaves the
# map 0-1 of the markers the frame decoded. A mount moved and tilted during the holds left each hold's map 1 marker of
# 9-11, where this kept 5-10 at 0.6-0.9 mm (2026-11-18); a sheet slid 41 mm left every hover's map 1 marker, and both
# strokes drew 40 mm off the print (ros-draw run c265, 2026-11-19). Fitted camera-relative (the gauge's tip through the
# markers' own pose, as hold_tip's: FK aside, which puts the print 1-3 mm off), it put the tip within 0.1-0.5 mm
# (median) and 1.3 mm (most) of the map's on 24 undisturbed holds, its turn within 0.7 deg.
def lifted_hold(bgr, depth, meta, tip_cam, base, used, tile, mapped: dict | None = None,
                axis_cam=None, prefound: dict | None = None) -> dict | None:
    """The tip on the print in inspect.hold_tip's keys, by the frame's markers lifted by `depth` and fitted in the
    camera (print_read, on `used`); None unless two or more of them agree. `mapped`: the map's own read, its markers
    kept as map_markers. `axis_cam`: the pen's axis in the camera, the tip followed down it (inspect.tip_on_print).
    `prefound`: already-decoded markers from the same frame to avoid running `stencil.find` a second time."""
    job = {"bgr": bgr, "depth": depth, "meta": meta, "used": used, "base_from_camera": base}
    if prefound is not None:
        job["_prefound"] = prefound
    read = print_read(job, tile)
    fit = read.get("print_sol") if "print_fit" in read else None
    if fit is None:
        return None
    tip = ins.tip_on_print(np.asarray(fit["cam_from_print"], float), tip_cam, axis_cam)
    return {"tip_m": [float(v) for v in tip], "score": fit["score"], "margin": fit["margin"], "markers": fit["markers"],
            "ids": fit["ids"], "rms_m": fit["rms_m"], "accepted": fit["accepted"],
            "cam_from_print": fit["cam_from_print"], "turn_rad": float(fit["theta_rad"]), "lifted": True,
            "collinear": _collinear_markers(fit["ids"], tile),
            "fit_radius_m": fit.get("fit_radius_m"),
            "map_markers": int((mapped or {}).get("markers", 0))}


CORNER_PX = 4   # a marker corner's depth: the median over the depth pixels this near it


def _aligned_identity_depth(meta: dict, depth_shape: tuple[int, int], color_shape: tuple[int, int]) -> bool:
    if not meta.get("aligned_to_color") or depth_shape != color_shape:
        return False
    ex, di, ck = meta.get("color_from_depth"), meta.get("intrinsics"), (meta.get("color_intrinsics") or {}).get("k")
    if ex is None or di is None or ck is None:
        return True
    rot = np.asarray(ex["rotation"], float).reshape(3, 3, order="F")
    trans = np.asarray(ex["translation_m"], float)
    k = np.asarray(ck, float)
    return bool(
        np.allclose(rot, np.eye(3), atol=1e-7) and np.allclose(trans, 0.0, atol=1e-7)
        and np.isclose(di["fx"], k[0, 0]) and np.isclose(di["fy"], k[1, 1])
        and np.isclose(di["ppx"], k[0, 2]) and np.isclose(di["ppy"], k[1, 2])
    )


def _corner_depths(job: dict, rays: np.ndarray, k: np.ndarray) -> list[float]:
    if job.get("depth") is None or job.get("meta") is None or len(rays) == 0:
        return [np.nan] * len(rays)
    r = CORNER_PX
    h, w = job["bgr"].shape[:2]
    uv = np.round(rays * k[[0, 1], [0, 1]] + k[:2, 2]).astype(int)
    raw = np.asarray(job["depth"])
    units = 1.0 if np.issubdtype(raw.dtype, np.floating) else float(job["meta"]["depth_units_m"])
    if _aligned_identity_depth(job["meta"], raw.shape[:2], (h, w)):
        out = []
        for u, v in uv:
            near = raw[max(v - r, 0):min(v + r + 1, h), max(u - r, 0):min(u + r + 1, w)]
            vals = (near[near > 0].astype(np.float32) * units).astype(np.float64)
            vals = vals[(vals > 0.04) & (vals < 0.40)]
            out.append(float(np.median(vals)) if len(vals) else np.nan)
        return out
    meta = {**job["meta"], "depth_units_m": units}
    pc, uc, vc = gauge._points(raw, meta, (h, w))
    z = np.zeros((h, w))
    z[vc, uc] = pc[:, 2]
    return [float(np.median(near[near > 0])) if (near := z[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1])[near > 0].any()
            else np.nan for u, v in uv]


def lift_constellation_corners(
    bgr: np.ndarray,
    depth,
    meta: dict | None,
    corners_px: dict[int, np.ndarray],
    base_from_cam: np.ndarray,
) -> dict[int, np.ndarray]:
    """Lift detected 2D constellation corners `(4, 2)` to 3D arm-base coordinates `(4, 3)` using depth."""
    if depth is None or meta is None or not corners_px:
        return {}
    ci = (meta or {}).get("color_intrinsics") or {}
    if "k" not in ci:
        return {}
    import cv2

    k = np.asarray(ci["k"], float)
    dist = np.asarray(ci.get("coeffs") or np.zeros(5), float)
    keys = sorted(corners_px)
    pts_px = np.concatenate([np.asarray(corners_px[m], float).reshape(4, 2) for m in keys])
    rays = cv2.undistortPoints(pts_px.reshape(-1, 1, 2), k, dist)[:, 0]
    depths = _corner_depths({"bgr": bgr, "depth": depth, "meta": meta}, rays, k)
    cam = np.c_[rays, np.ones(len(rays))] * np.asarray(depths, float)[:, None]
    t_bc = np.asarray(base_from_cam, float)
    out: dict[int, np.ndarray] = {}
    for n, mid in enumerate(keys):
        d4 = depths[4 * n:4 * n + 4]
        if np.isfinite(d4).all():
            out[int(mid)] = cam[4 * n:4 * n + 4] @ t_bc[:3, :3].T + t_bc[:3, 3]
    return out


def print_read(job: dict, tile=None, markers=None) -> dict:
    """Where a frame's own depth puts the print's markers, the gauge aside: each corner lifted along its ray by the
    median depth about it (CORNER_PX). lifted_fit fits the print layout to those corners in 3-D and reads the
    fitted centre and heading in the page plane. Acceptance needs at least two distinct codes within the side-length
    and inter-marker distance tolerances, with transverse RMS at most LIFTED_RMS_M. The FK pose is a few mm off,
    about alike at every hover, so a reading is held to the goal's gauge holds read the same way (Tracker.print_moved),
    not to the page. {"print_fit": the correction (tx, ty, turn), "print_at": the agreeing markers' printed centre,
    "print_off_m": where the page has that point less it, "print_markers", "print_sol": the fit} or {"print_none":
    why}. `tile`: the print's (the worker's own by default); a curved page's locate views read it so too. `markers` (a
    dict) takes every marker read: id -> corners in the frame's pixels."""
    tile = _tile(job) if tile is None else tile
    if tile is None:
        return {"print_none": "no fiducial-tile print installed for the page"}
    _vision_path()
    import cv2
    from fiducials import stencil  # on the path once the tile is loaded (inspect.print_artwork)

    if "_prefound" in job and not job.get("frames"):
        reads = list(job["_prefound"].items())
    else:
        reads = list(stencil.find(job["bgr"], tile, _wrist_detector(tile)).items())
    if job.get("frames"):   # a locate view's own frames read too: their median blurred a marker 3 of 5 read
        dets = [stencil.detector(tile), stencil.detector(tile, upsample=True)]
        for frame, det in itertools.product(job["frames"], dets):
            reads += list(stencil.find(frame, tile, det).items())
    found = _read_places(reads)   # (id, n) -> corners: one per place a code read at, a false read apart from a true
    if markers is not None:
        markers.update({k[0]: c for k, c in sorted(found.items(), key=lambda kc: -kc[0][1])})
    if not found:
        return {"print_none": "no marker of the print read"}
    k, dist = (np.asarray(job["meta"]["color_intrinsics"][key], float) for key in ("k", "coeffs"))
    keys = sorted(found)
    rays = cv2.undistortPoints(np.concatenate([found[i] for i in keys]).reshape(-1, 1, 2).astype(float), k, dist)[:, 0]
    depth = _corner_depths(job, rays, k)
    cam = np.c_[rays, np.ones(len(rays))] * np.asarray(depth)[:, None]
    seen = {i: cam[4 * n:4 * n + 4] for n, i in enumerate(keys) if np.isfinite(depth[4 * n:4 * n + 4]).all()}
    fit = lifted_fit(seen, tile, np.asarray(job["base_from_camera"], float), np.asarray(job["used"], float))
    if fit is None or fit["markers"] < 2 or not fit["accepted"]:
        why = [f"{len(found)} reads of {len({k[0] for k in found})} of the print's codes"]
        why += [f"{len(found) - len(seen)} with no depth at a corner"] if len(seen) < len(found) else []
        why += [fit["why"]] if fit is not None else []
        return {"print_none": "; ".join(why), "print_sol": fit}
    at = np.mean([tile.corners[i].mean(axis=0) for i in fit["ids"]], axis=0)
    move = [fit["tx_m"], fit["ty_m"], fit["theta_rad"]]
    return {"print_fit": move, "print_at": at.tolist(), "print_off_m": (seen_at(move, at) - at).tolist(),
            "print_markers": fit["markers"], "print_sol": fit}


LIFTED_AGREE_M = 0.0025   # two markers agree when every corner of one stands as far from each of the other as
# printed within this and LIFTED_STRETCH of it (stencil._consensus, the chord of a skin curved to the tile's radius
# allowed), each read within LIFTED_SIZE of its printed side, and the agreeing corners sit within LIFTED_RMS_M of the
# layout laid round the skin (stencil.bent), across each corner's ray: its depth noise lies along it. About the flat
# layout, in its plane, a forearm's curve read as error: over 57 locate views of forearm prints (2026-10-20/21, the
# skin's radius 44 mm median) the flat 1.08 mm median against 0.88 across the rays, at the cap 1.61 and 1.68 against
# 1.13 and 1.53; the silicone tile on its holder (190-220 mm) 0.89 and 0.78. A transfer on a forearm turned since it
# was laid gives with the skin: the faded heart's
# true 15 and 23 lifted 10.4-13.9 mm a side against 12 (-13..+16%), their corners -2.5..+1.9 mm off their printed
# distances (2026-10-21). A misread code stands a pitch (16.5 mm) or more from where it is printed, a false one off
# the print: either far past these. A live forearm (2026-11-18) read 1.60-2.14 mm in 9 of 10 locate views whose
# every marker agreed, and 1.60-1.67 in three of nine holds: refused, they cost 1-2 min of holding still a setup.
LIFTED_SIZE, LIFTED_STRETCH = 0.25, 0.05
LIFTED_RMS_M = 0.0025
PLACE_PX = 12.0   # reads of one code within this of one another (their centres) are one place: its corners' median


def _read_places(reads) -> dict:
    """(id, n) -> (4, 2) corners: each code's reads grouped by place (PLACE_PX), each group's corners' median, the
    places most read first; a false read of a code elsewhere stays apart from the print's own (the consensus decides)."""
    out = {}
    for i in sorted({i for i, _ in reads}):
        groups: list[list] = []
        for c in (np.asarray(c, float) for j, c in reads if j == i):
            near = [g for g in groups if np.linalg.norm(np.mean(g, axis=0).mean(axis=0) - c.mean(axis=0)) < PLACE_PX]
            if near:
                near[0].append(c)
            else:
                groups.append([c])
        for n, g in enumerate(sorted(groups, key=len, reverse=True)):
            out[(i, n)] = np.median(np.stack(g), axis=0)
    return out


def lifted_fit(seen: dict, tile, base_from_camera: np.ndarray, used: np.ndarray) -> dict | None:
    """The print placed by its markers' corners as the frame's depth lifted them ((id, n) or id -> (4, 3) camera
    metres): each read kept at its printed size (LIFTED_SIZE), the most that keep their printed distances to one
    another (stencil._consensus within LIFTED_AGREE_M and LIFTED_STRETCH: a misread code stands a pitch away, a false
    one off the print), the layout fitted to them in 3-D (stencil.kabsch, laid round the skin's curve by
    stencil.bent), then put in `used`'s plane: the print's centre along its normal and its u axis turned into it. The
    page in use supplies neither shape nor tilt: projected onto a stale prior tilted off the skin, the markers' shapes
    and spacing shrank by its cosine and misplaced the print. No plane or field is fitted to the skin for depth. Keys
    as stencil.fit_points' (p_print = R(theta) q + t on the page in use), "cam_from_print" (the fitted print in the
    camera, as inspect.hold_tip's) and "why" (what each check dropped); None with no marker of the print seen."""
    from fiducials import stencil

    seen = {(k if isinstance(k, tuple) else (k, 0)): np.asarray(c, float) for k, c in seen.items()
            if (k[0] if isinstance(k, tuple) else k) in tile.corners}
    if not seen:
        return None

    def side(c):
        return "/".join(f"{v * 1e3:.1f}" for v in np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1))
    sized = {k: c for k, c in seen.items() if stencil._printed_size(c, tile.sides_m[k[0]], LIFTED_SIZE)}
    why = [f"{k[0]} off its printed size ({side(c)} mm)" for k, c in seen.items() if k not in sized]
    keep = stencil._consensus(tile, sized, LIFTED_AGREE_M, stretch=LIFTED_STRETCH) if sized else []
    why += [f"{k[0]} off the others' printed distances" for k in sized if k not in keep]
    if not keep:
        return None
    ids, points = [k[0] for k in keep], np.concatenate([sized[k] for k in keep])
    target = np.concatenate([stencil.target_corners(tile, i) for i in ids])
    flat = stencil.kabsch(target, points)
    pose, radius, rms3, off = stencil.bent(tile, ids, points, flat)
    off -= points * np.sum(off * points, axis=1, keepdims=True) / np.sum(points ** 2, axis=1, keepdims=True)
    rms = float(np.sqrt(np.mean(np.sum(off ** 2, axis=1))))   # across each corner's ray (LIFTED_RMS_M)
    page_from_print = np.linalg.inv(used) @ base_from_camera @ pose @ np.diag([1.0, -1.0, -1.0, 1.0])
    yaw = float(np.arctan2(page_from_print[1, 0], page_from_print[0, 0]))
    c, s = np.cos(-yaw), np.sin(-yaw)
    rot = np.array([[c, -s], [s, c]])
    shift = -rot @ page_from_print[:2, 3]
    lone = len(ids) == 1 and stencil.lone_ok(tile, ids[0], rot, shift)
    accepted = rms <= LIFTED_RMS_M and (len(ids) >= 2 or lone)
    why += [f"{'+'.join(map(str, sorted(ids)))} agree" + (f", {rms * 1e3:.2f} mm rms past {LIFTED_RMS_M * 1e3:.1f}"
                                                         if rms > LIFTED_RMS_M else f", {rms * 1e3:.2f} mm rms")]
    why += [f"one alone, {np.hypot(*shift) * 1e3:.1f} mm from where the page puts it (a misread's reach)"] if (
        len(ids) == 1 and not lone) else []
    p = np.concatenate([tile.corners[i] for i in ids])
    spread = float(np.sqrt(np.mean(np.sum((p - p.mean(axis=0)) ** 2, axis=1))))
    sigma_xy = max(rms, 1e-4) / np.sqrt(len(p))
    return {"tx_m": float(shift[0]), "ty_m": float(shift[1]), "theta_rad": -yaw, "scale": [1.0, 1.0], "rms_m": rms,
            "sigma": [sigma_xy, sigma_xy, float(max(rms, 1e-4) / max(spread, 1e-3) / np.sqrt(len(p)))],
            "points": int(len(p)), "sides": ["markers"], "score": len(ids) / len(seen), "margin": float(accepted),
            "tone": "markers", "markers": len(ids), "seen": len(seen), "ids": sorted(ids), "accepted": accepted,
            "fit_radius_m": float(radius) if np.isfinite(radius) else None, "rms_3d_m": rms3,
            "tilt_deg": float(np.degrees(np.arccos(np.clip(abs(page_from_print[2, 2]), -1.0, 1.0)))),
            "cam_from_print": (pose @ np.diag([1.0, -1.0, -1.0, 1.0])).tolist(),   # the markers' own, FK aside
            "corners_cam": points.tolist(),
            "why": ", ".join(why)}


def seen_at(fit, at) -> np.ndarray:
    """Where a reading puts print point `at` on the page: its correction (p_print = R q + t) undone."""
    tx, ty, turn = fit
    c, s = np.cos(turn), np.sin(turn)
    return np.array([[c, s], [-s, c]]) @ (np.asarray(at, float) - [tx, ty])


def print_offset(held, fit, at) -> float:
    """How far a reading (`fit`) puts the print, at its markers (`at`), from where the gauge holds' readings put it
    there (the median of theirs): the sheet's move under the camera, its slide and turn together."""
    return float(np.linalg.norm(seen_at(fit, at) - np.median([seen_at(h, at) for h in held], axis=0)))


def _fitted_tool_name(ex, repo: Path, arm: str) -> str:
    from tatbot_session import config as session_config

    fitted = getattr(ex, "tool_id", "") or ""
    if fitted:
        return str(fitted)
    try:
        return str(session_config.fitted_tool(repo, arm))
    except Exception:  # noqa: BLE001
        return ""


def _load_role_gauge(ex, path: Path, role: str, fitted: str) -> dict | None:
    if not path.exists():
        return None
    try:
        loaded = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(loaded, dict):
        return None
    measured_with = loaded.get("measured_with")
    if fitted and measured_with and measured_with != fitted:
        if hasattr(ex, "event"):
            ex.event(
                Event.KIND_PAGE,
                f"{role} gauge measured with {measured_with}, expected {fitted}; falling back to URDF pose",
            )
        return None
    return loaded


def views(ex, roles, cal: dict | None) -> list[dict]:
    """The further wrist cameras read beside the session's (vision.toml roles on ex's arm, read through the session
    camera's wrist_tap preview: the filter's page.track.cameras, the set-up's page.locate.cameras), each with its
    serial, colour optical frame and gauge calibration: its own once measured and matching the fitted tool
    (gauge.calibration_path with its role), else the session camera's (`cal`) carried onto it through the URDF, or
    an empty URDF fallback when uncalibrated."""
    if not roles:
        return []
    import wrist_cameras  # scripts/lib, on the path with inspect

    repo, arm = Path(ex.repo), ex.arm
    mounted = {c["role"]: c for c in wrist_cameras.mounted_for_arm(repo, arm)}
    frames, out = wrist_cameras.optical_frames(repo, arm=arm, stream="color"), []
    fitted = _fitted_tool_name(ex, repo, arm)
    if isinstance(cal, dict) and fitted and cal.get("measured_with") and cal.get("measured_with") != fitted:
        cal = None
    for role in (r for r in roles if r in mounted):
        own = _load_role_gauge(ex, gauge.calibration_path(arm, role), role, fitted)
        if own is None:
            own = _carried(ex, cal, frames[role], role)
        tip_cam = np.asarray(own["tip_cam_m"], float) if isinstance(own, dict) and "tip_cam_m" in own else None
        out.append({"role": role, "serial": mounted[role]["serial"], "frame": frames[role], "cal": own,
                    "tip_cam": tip_cam})
    return out


def _carried(ex, cal: dict | None, frame: str, role: str) -> dict:
    """The session camera's gauge calibration in the frame of the camera at `frame`: its points and directions
    carried through the URDF's two fixed frames on the wrist, or a minimal URDF-pose fallback if `cal` is absent."""
    if not isinstance(cal, dict) or not all(k in cal for k in ("tip_cam_m", "cone_end_cam_m")):
        return {"source": f"URDF pose for {role} (no wrist gauge calibration)"}
    q_raw = getattr(ex.io, "q", None)
    q = ex.io.measured() if q_raw is None else np.asarray(q_raw, float).copy()
    view_from_cam = np.linalg.inv(ex.kin.frame(q, frame)) @ ex.kin.frame(q, ins.camera_frame(ex.arm))
    rot, at = view_from_cam[:3, :3], view_from_cam[:3, 3]
    points = {k: (rot @ np.asarray(cal[k], float) + at).tolist() for k in ("tip_cam_m", "cone_end_cam_m")}
    turned = {k: (rot @ np.asarray(cal[k], float)).tolist() for k in ("axis_cam", "normal_cam") if k in cal}
    carried = {**cal, **points, **turned, "source": f"the session camera's, carried onto {role} by the URDF"}
    if "mount_from_camera" in cal:
        carried["mount_from_camera"] = (
            np.asarray(cal["mount_from_camera"], float) @ np.linalg.inv(view_from_cam)
        ).tolist()
    return carried


def view_camera(cam, view: dict):
    """A further view's camera as the session camera `cam`'s preview has it open (wrist_tap.preview), or None until
    it has."""
    preview = getattr(cam, "preview", None)
    return next((c for c in list(preview.cameras) if c.serial == view["serial"]), None) if preview else None


class StrokeReading(NamedTuple):
    """A moving frame. `accepted` records the vision fit's verdict before PageFilter.add.
    `found` records any fit with a tip position on the print, including a fit that failed acceptance.
    `print_moved_m` records how far a gauge-less frame's depth-lifted print read (print_read) puts the
    print from the goal's gauge holds, or None when print_read did not place the print."""
    captured_at: float
    accepted: bool
    tip_xy: np.ndarray
    found: bool = False
    print_moved_m: float | None = None
    on_line: bool = True   # flying approaches still watch the print, but measure no drawn line


class Tracker:
    """One draw goal's wrist-camera tracking. `start` returns None when tracking is off or cannot run."""

    readings: ReadingLog | None = None
    skin: np.ndarray | None = None
    hover_print_gap: tuple[str, float] | None = None
    hover_frames = 1
    lift_reading = True   # page.track.lift_reading: a fresh frame at each stroke's lifted end (after_lift)
    _drawn_end: dict | None = None   # without it, each stroke's last reading while it drew: {op id: offset}
    drawn_far: tuple[float, float, str] | None = None
    views: tuple | list = ()   # the filter's further wrist cameras (page.track.cameras, _views)
    FALLBACK_MIN_PAIRS = 2          # minimum distinct paired accepted holds (session + fallback) to activate watch-only fallback
    FALLBACK_MAX_SPREAD_M = 0.001   # max XY distance from median offset (m) across paired holds
    _draw_views: tuple | list = ()   # further wrist cameras polled as fallback in while_drawing
    _fallback_req: tuple[str, int] | None = None
    _fallback_announced: dict | None = None
    _grab_meta: dict | None = None
    _pending_meta: dict | None = None
    _grabber, _grabs, drawing, drawing_tilt, drawing_gap = None, (), None, None, None   # frames while a stroke draws (page.track.stroke_s)
    drawing_tilt_step, _tilt_prev = None, None
    _port = None   # a wrist camera that is not the rig's (ports.WristPort)
    _viewing = False   # at_hover is logging the views it took: the frames whose print is a hover's (_keep_print)
    tracker_modes = {"wrist_tags": "fused", "overhead_tags": "fused", "constellation": "shadow"}
    constellation: ConstellationTracker | None = None
    _constellation_t0: float = 0.0
    _last_warp = None

    def __init__(self, ex, cam, pool, cal, cfg, centre=(0.0, 0.0)):
        self.ex, self.cam, self.pool, self.cal = ex, cam, pool, cal
        self.tip_cam = np.asarray(cal["tip_cam_m"], float)
        surface = curved.config(ex.stack) if ex._curved() else None
        correct = cfg.get("mode") == "correct"
        resolved = self._resolve_modes(ex, cfg)
        self.context, self.resolved_rule, self.tracker_modes = resolved
        for name, mode in self.tracker_modes.items():
            if mode not in ("off", "shadow", "fused"):
                raise ValueError(f"page.track.trackers.{name}: invalid mode {mode!r}")
        self.correcting = correct
        self.hover_frames = int(surface["rigid"]["hover_frames"]) if surface is not None else 1
        self.skin = None        # the newest accepted reading's skin about the tip (base, N x 3; a curved page's)
        self.wide: list = []    # strokes' readings' skin 8-40 mm about the tip: [(clock, op id, base N x 3)]
        self.views = self._views(cfg.get("cameras") or [])
        self._draw_views = self._fallback_views(ex, cfg)
        self._fallback_req = None
        self._fallback_announced = {}
        self._grab_meta, self._pending_meta = {}, {}
        self.field = PageFilter(centre, cameras=1 + len(self.views), stroke_stop_m=float(cfg.get("stop_m", 0.0)),
                                **{k: float(v) for k, v in (cfg.get("filter") or {}).items()})
        self._fed = ex.overhead_at   # the overhead's readings fed to the filter up to this
        self.stroke_s = float(cfg.get("stroke_s", 0.0)) if self.correcting else 0.0
        self.lift_reading, self._drawn_end = bool(cfg.get("lift_reading", True)), {}
        port = self._port = getattr(ex, "wrist_port", None)   # a wrist camera that is not the rig's (ports.WristPort)
        self._grabber = (ThreadPoolExecutor(1) if port is None else port.grabber()) if self.stroke_s > 0 else None
        self._grabs, self._grabbed, self._count = [], -np.inf, itertools.count(1)
        self._approach_grab = self._approach_skin = None
        self._approach_at = -np.inf
        self.drawing, self.drawing_tilt, self.drawing_gap = {}, {}, {}
        self.drawing_tilt_step, self._tilt_prev = {}, {}
        self.ends = []          # the stroke ends' offsets from the plan, newest last (off_plan)
        self.off_m, self.off_count = float(cfg.get("off_plan_m", 0.0015)), int(cfg.get("off_plan_count", 2))
        self.pending = []
        self._timing_applied = {}
        self.print_held, self.printed = [], []   # print_read of the gauge holds, and of the newest op's unread ones
        self._stroke_print = {}                  # per-stroke print_fit baseline when print_held was cleared by a follow
        self.constellation: ConstellationTracker | None = None
        self._constellation_t0 = ex.overhead_at
        if cfg.get("constellation_ref"):
            ref = ConstellationReference.from_dict(cfg["constellation_ref"])
            self.set_constellation(ref, profile=cfg.get("constellation_profile", "scalp_rigid"))
        elif getattr(ex, "_constellation_ref", None) is not None:
            self.set_constellation(ex._constellation_ref, profile=getattr(ex, "_constellation_profile", "scalp_rigid"))
        (ex.run_dir / "track").mkdir(exist_ok=True)

    def _views(self, roles) -> list[dict]:   # the filter's (page.track.cameras)
        return views(self.ex, roles, self.cal)

    def _fallback_views(self, ex, cfg: dict) -> list[tuple[int, dict, bool]]:
        """Further wrist cameras polled as fallback in while_drawing when the session camera yields no accepted pose.
        Cameras in page.track.cameras use their PageFilter offset state (watch_only=False); additional cameras listed
        in page.track.fallback_cameras stay observable-only (watch_only=True) with no PageFilter.add and activate on a
        page only when distinct paired accepted holds satisfy FALLBACK_MIN_PAIRS and FALLBACK_MAX_SPREAD_M."""
        out = [(k, view, False) for k, view in enumerate(self.views, 1)]
        seen = {view["role"] for view in self.views}
        extra = list(dict.fromkeys(role for role in (cfg.get("fallback_cameras") or []) if role not in seen))
        if extra and all(hasattr(ex, attr) for attr in ("repo", "arm", "kin", "io")):
            out += [(0, view, True) for view in self._views(extra)]
        return out

    def _fallback_alignment(self, role: str) -> tuple[np.ndarray | None, float, int, float | None, str | None]:
        """Paired-hold alignment for a watch-only fallback camera on the current page.
        Deduplicates stepped-down retries by touch index (taking the final reading per touch, matching executor.py),
        and requires >= FALLBACK_MIN_PAIRS distinct used gauge holds where both the session camera and `role` have
        accepted print reads, with max XY distance to the median offset (max_dist_to_median) <= FALLBACK_MAX_SPREAD_M.
        Returns (xy_offset_m, yaw_offset_rad, n_pairs, spread_m, inactive_reason)."""
        record = getattr(self.ex, "page_record", None) or {}
        last = {hold.get("touch", -1 - k): hold for k, hold in enumerate(record.get("gauge") or ())}
        diffs, yaws = [], []
        for hold in last.values():
            if hold.get("unused"):
                continue
            cams, sup = hold.get("print_cameras") or (), hold.get("print_support") or ()
            if len(cams) < 2 or len(cams) != len(sup) or not (cams[0] and cams[0].get("accepted")):
                continue
            t0 = _tip(cams[0])
            if t0 is None:
                continue
            y0 = cams[0].get("turn_rad")
            for info, out in zip(sup[1:], cams[1:], strict=True):
                if info.get("role") == role and out and out.get("accepted") and (t1 := _tip(out)) is not None:
                    diffs.append(t1[:2] - t0[:2])
                    y1 = out.get("turn_rad")
                    if y0 is not None and y1 is not None and np.isfinite(y0) and np.isfinite(y1):
                        # hold_tip / lifted_hold report turn_rad = -yaw_rad (track._fit), so yaw_role - yaw_primary = turn_primary - turn_role.
                        yaws.append(float((float(y0) - float(y1) + np.pi) % (2 * np.pi) - np.pi))
        n = len(diffs)
        if n < self.FALLBACK_MIN_PAIRS:
            unit = "hold" if n == 1 else "holds"
            return None, 0.0, n, None, f"{n} paired {unit}; need >= {self.FALLBACK_MIN_PAIRS}"
        arr = np.asarray(diffs, float)
        xy = np.median(arr, axis=0)
        spread = float(np.max(np.linalg.norm(arr - xy, axis=1)))
        if spread > self.FALLBACK_MAX_SPREAD_M:
            return (None, 0.0, n, spread,
                    f"paired-hold XY max_dist_to_median {spread * 1e3:.2f} mm > "
                    f"{self.FALLBACK_MAX_SPREAD_M * 1e3:.2f} mm across {n} holds")
        return xy, (float(np.median(yaws)) if yaws else 0.0), n, spread, None

    def _fallback_offset(self, role: str) -> tuple[np.ndarray, float] | None:
        """(xy_offset_m, yaw_offset_rad) for a watch-only fallback camera when paired holds meet the activation gate,
        else None."""
        xy, yaw, _, _, _ = self._fallback_alignment(role)
        return None if xy is None else (xy, yaw)

    def _announce_fallback(self, role: str, xy, yaw: float, n: int, spread: float | None, reason: str | None) -> None:
        """Log once per page/state transition whether a watch-only draw-time fallback camera is active."""
        setup_id = (getattr(self.ex, "page_record", None) or {}).get("setup_index")
        sig = (setup_id, reason is None, reason)
        if self._fallback_announced is None:
            self._fallback_announced = {}
        if self._fallback_announced.get(role) == sig:
            return
        self._fallback_announced[role] = sig
        if reason is None:
            self.ex.event(Event.KIND_PAGE, f"track: {role} draw-time fallback active ({n} paired holds, "
                          f"offset ({xy[0] * 1e3:+.2f}, {xy[1] * 1e3:+.2f}) mm, yaw {np.degrees(yaw):+.2f} deg, "
                          f"spread {spread * 1e3:.2f} mm)")
        else:
            self.ex.event(Event.KIND_PAGE, f"track: {role} draw-time fallback inactive ({reason})")

    def _announce_fallbacks(self) -> None:
        for _, view, watch_only in self._draw_views:
            if watch_only:
                self._announce_fallback(view["role"], *self._fallback_alignment(view["role"]))

    def _fallback_ready(self, role: str) -> bool:
        xy, yaw, n, spread, reason = self._fallback_alignment(role)
        self._announce_fallback(role, xy, yaw, n, spread, reason)
        return xy is not None

    @staticmethod
    def _constellation_page_active(ex) -> bool:
        if bool(getattr(getattr(ex, "node", None), "page_pose_live", False)):
            return False
        if hasattr(ex, "_is_constellation_active"):
            return bool(ex._is_constellation_active())
        page = (getattr(ex, "stack", None) or {}).get("page") or {}
        rec = getattr(ex, "page_record", None) or {}
        return page.get("source") == "constellation" or rec.get("source") == "constellation"

    @staticmethod
    def _apply_constellation_mode(resolved: dict[str, str], ex, explicit: dict) -> dict[str, str]:
        if Tracker._constellation_page_active(ex) and "constellation" not in explicit:
            resolved["constellation"] = "fused"
        return resolved

    @staticmethod
    def _resolve_modes(ex, cfg: dict) -> tuple[dict | None, str, dict[str, str]]:
        """Resolve tracker modes from config/tracking-profiles.yaml for the run's context, with page.track.trackers overrides."""
        explicit = dict(cfg.get("trackers") or {})
        base_modes = {"wrist_tags": "fused", "overhead_tags": "fused", "constellation": "shadow"}
        if not hasattr(ex, "repo"):
            resolved = {name: explicit.get(name, default) for name, default in base_modes.items()}
            return None, "default", Tracker._apply_constellation_mode(resolved, ex, explicit)
        try:
            from tatbot_bridge import capture
            capture._lib(Path(ex.repo))
            import tracker_catalogue as catalogue

            from tatbot_session import config as session_config

            surface, site = _page_context(ex.run_dir)
            contact = "hover" if getattr(getattr(ex, "pen", None), "mode", None) == "hover" else "ink"
            try:
                stencil = ex._print_tile().record.get("layout") or None
            except Exception:
                stencil = None
            tool_id = getattr(ex, "tool_id", None)
            tool = None
            if tool_id:
                try:
                    tool = session_config.tool_datasheet(Path(ex.repo), tool_id).kind or None
                except Exception:
                    tool = None
            context = catalogue.Context(surface=surface, site=site, contact=contact, stencil=stencil, tool=tool)
            modes, rule = catalogue.load_profiles(simulator=getattr(ex.sensing, "wrist", None) == "sim").resolve(context)
            resolved = {name: explicit.get(name, modes.get(name, base_modes[name])) for name in base_modes}
            return ({"surface": surface, "site": site, "contact": contact, "stencil": stencil, "tool": tool},
                    rule.name, Tracker._apply_constellation_mode(resolved, ex, explicit))
        except Exception as error:
            ex.event(Event.KIND_PAGE, f"track: context profile fallback to default ({error})")
            resolved = {name: explicit.get(name, default) for name, default in base_modes.items()}
            return None, "default", Tracker._apply_constellation_mode(resolved, ex, explicit)

    @classmethod
    def start(cls, ex, since: float = 0.0, centre=(0.0, 0.0)) -> Tracker | None:
        """Open the camera and the worker; with mode correct, also fit the goal's gauge holds (written after
        `since`, the clock's utc) and wait for them, so the first stroke has a field. `centre`: the drawing's (page
        metres), which the filter's turn and the arm's gradient are about."""
        cfg = ex.stack["page"].get("track") or {}
        port, path = getattr(ex, "wrist_port", None), gauge.calibration_path(ex.arm)
        if cfg.get("mode", "off") not in ("log", "correct") or ex.run_dir is None or (
                ex.sensing.wrist != "real" and port is None):
            return None
        cal = port.calibration(ex.arm) if port is not None else json.loads(path.read_text()) if path.exists() else None
        if cal is None:
            ex.event(Event.KIND_ERROR, "track: no wrist gauge calibration; not tracking")
            return None
        ex._settle()   # the holds' frames written: the seed reads them
        try:   # the setup's own camera, open already (ArmExecutor.setup_camera): ~2 s to open one
            cam = ex.take_camera() or ex.wrist_camera("")   # stack.yaml's (ins.configured_serial)
        except RuntimeError as error:
            ex.event(Event.KIND_ERROR, f"track: wrist camera: {error}; not tracking")
            return None
        # three workers read the seed's 9-11 holds at once (one took 6 s, 2026-10-20); drain logs them in order
        pool = port.readers(ex) if port is not None else ProcessPoolExecutor(
            3, mp_context=multiprocessing.get_context("spawn"), initializer=_init,
            initargs=(str(ex.repo), ex.stack["page"].get("pattern_id")))
        tracker = None
        try:
            tracker = cls(ex, cam, pool, cal, cfg, centre)
            tracker.readings = ReadingLog.start(ex, path, tracker.views)
            ex.event(Event.KIND_PAGE, "track: the pen tip on the print after every lift" +
                     (", each stroke corrected by it" if tracker.correcting else " (logged, no correction)"))
            for view in tracker.views:
                ex.event(Event.KIND_PAGE, f"track: {view['role']} read beside it, for the filter "
                         f"({view['cal'].get('source', 'its own calibration')})")
            if tracker.correcting:
                tracker._seed(since)
            if not ex._curved() or (getattr(ex, "page_record", None) or {}).get("gauge"):
                tracker._announce_fallbacks()
        except BaseException:   # the D405 and the worker freed now, for the next goal, not by the garbage collector
            cam.close()
            pool.shutdown(wait=False, cancel_futures=True)
            if tracker is not None:
                tracker._close_readings(wait=False)
            raise
        return tracker

    def seed(self, since: float, alone=()) -> None:
        """The gauge holds made after `since` (utc) read into the filter as the set-up's are (_seed): a stroke's own
        hold (ArmExecutor._stroke_hold). Not those named in `alone`, whose print reading stood apart from every other
        (ArmExecutor._read_moved)."""
        self._seed(since, alone)
        if (getattr(self.ex, "page_record", None) or {}).get("gauge"):
            self._announce_fallbacks()

    def _seed(self, since: float, alone=()) -> None:
        import cv2

        submitted = False
        for npz in sorted((self.ex.run_dir / "touches").glob("gauge-*.npz")):
            if npz.stat().st_mtime < since:
                continue
            submitted = True
            z = np.load(npz, allow_pickle=True)
            self._submit(npz.stem, None, cv2.imread(str(npz.with_suffix(".png"))), z["depth_raw"],
                         json.loads(str(z["meta"])), np.asarray(z["q"], float), keep=False)
        if not submitted and self.constellation is not None and self.tracker_modes.get("constellation") == "fused":
            self._seed_constellation()
        self.seed_apart = self._seeds_apart() | set(alone)
        self.drain(wait=True)

    def _seed_constellation(self) -> None:
        """Seed PageFilter ARM covariance from nominal constellation anchors when setup has no gauge holds."""
        if self.constellation is None or self.field.samples:
            return
        t_ref = self._constellation_ref_frame()
        centers = self.constellation.reference.centers()
        pts = ((centers - t_ref[:3, 3]) @ t_ref[:3, :3])[:, :2] if len(centers) else np.zeros((0, 2))
        if len(pts) < 6:
            c = np.asarray(self.field.c, float).reshape(2)
            box = np.array([[-0.03, -0.03], [0.03, -0.03], [0.03, 0.03], [-0.03, 0.03]])
            pts = np.vstack([pts, c + box]) if len(pts) else c + box
        follow = self.ex._followed() if hasattr(self.ex, "_followed") else None
        t_seed = self._constellation_t0
        n_markers = max(len(self.constellation.active_marker_ids()), 1)
        for u in pts:
            self.field.add(t_seed, u, np.zeros(2), check=False, rms=0.0005, markers=n_markers, follow=follow)

    def _seed_apart(self, name: str, end, row: dict, resid) -> bool:
        """True, its row marked, when a gauge hold's accepted reading is one read apart from the set-up's others
        (_seeds_apart), which the filter does not take."""
        if name not in self.seed_apart:
            return False
        row.update(residual_m=resid.tolist(), field="apart")
        return True

    def _seeds_apart(self) -> set[str]:
        """The gauge holds waiting to be logged whose reading of the print stands past page.track.stop_m from the
        median of them all: read on a sheet that moved since the others, or misread. A hold's reading goes into the
        filter unchecked, as the page's own, so one such bends the arm's part of it: a skin pushed before a set-up's
        last check hold (2026-11-14) left that hold 34 mm off the rest, the next hover's reading of the same push was
        judged against what the filter then predicted there, and the page followed 64.6 mm for a 35 mm move."""
        stop = float((self.ex.stack["page"].get("track") or {}).get("stop_m", 0.0))
        read = {}
        for name, _, _, tcp, *_, future in self.pending:
            row = future.result()
            if row.get("fit") and row.get("accepted"):
                read[name] = np.asarray(row["tip_m"][:2], float) - np.asarray(tcp, float)
        if not stop or len(read) < 3:
            return set()
        middle = np.median(list(read.values()), axis=0)
        return {name for name, off in read.items() if np.linalg.norm(off - middle) > stop}

    def restart(self) -> None:
        """The stroke ends' history cleared once the page itself has followed the sheet (executor._follow_unread): the
        ends read before it stood on the page before the follow. The filter carries the page's follows in its model."""
        self.drain(wait=True)
        self.ends = []
        self._clear_watch()

    def _clear_watch(self) -> None:
        """Drop any far reading from the page before it followed the sheet."""
        self._retire_far()

    def _retire_far(self, ended: str = "was of the page before this one") -> None:
        """A far reading nothing acted on (drawn_far) dropped with the page it was read on, and said: it measured
        the print from that page's holds, and stops no stroke on the page that replaces it. `ended`: how its page
        ended (close: one first logged as tracking closed, which nothing was left to act on)."""
        far, self.drawn_far = self.drawn_far, None
        if far is not None:
            self.ex.event(Event.KIND_PAGE, f"track: the reading while {far[2]} drew that put the print "
                          f"{far[1] * 1e3:.1f} mm from where the holds read it {ended}: dropped with it", far[2])

    def drop_skin(self) -> None:
        """Finish old exposures against their original page before retiring its depth, tilt and far-reading
        evidence."""
        self._fallback_req = None
        self._take(wait=True)
        self.drain(wait=True)
        self._fallback_req = None
        self._fallback_announced = {}
        self.skin, self.wide, self.drawing_tilt, self.hover_print_gap = None, [], {}, None
        self.drawing_tilt_step, self._tilt_prev = {}, {}
        self.drawing, self._drawn_end = {}, {}
        self.ends, self.print_held, self.printed, self._stroke_print = [], [], [], {}
        self._retire_far()

    def followed(self) -> None:
        """The page followed the sheet where the filter has it (ArmExecutor._follow_filter), a move a stroke stops
        for: what was read in the arm base before (the skin about the tip and along the strokes, the holds' print,
        the stroke ends, the stencil watch's) stood on the sheet's old place. The filter keeps its sheet: the page's
        follows are in its model."""
        self.drain(wait=True)
        self._fallback_req = None
        self.skin, self.wide, self.ends, self.print_held, self.printed, self._stroke_print = None, [], [], [], [], {}
        self.drawing_tilt_step, self._tilt_prev = {}, {}
        self.hover_print_gap = None
        self._clear_watch()

    def rebased(self) -> None:
        """The overhead's watch starts again from the sheet as it reads it now (ArmExecutor._rebase, before it
        clears the page's follows): the filter keeps what it predicts on the page in use, the sheet's part reset."""
        self.drain(wait=True)
        self._fallback_req = None
        self.field.rebased(self.ex._followed())
        self._fed = self.ex.clock.now()

    def retracked(self, sheet_m: float, sheet_rad: float) -> None:
        """The page carried onto the moved sheet (ArmExecutor._retrack, its readings drained before): the filter's sheet
        starts again within the carry's error, its arm and cameras standing; what was read in the arm base before (the
        skin about the tip and along the strokes, the holds' print, the stroke ends, the stencil watch's) stood on the
        sheet's old place."""
        self.field.retracked(sheet_m, sheet_rad)
        self._fallback_req = None
        self.skin, self.wide, self.ends, self.print_held, self.printed, self._stroke_print = None, [], [], [], [], {}
        self.drawing_tilt_step, self._tilt_prev = {}, {}
        self.hover_print_gap = None
        self._clear_watch()
        self._fed = self.ex.clock.now()

    def start_stroke(self, op_id: str) -> None:
        """Reset the previous moving-frame tilt baseline at the start of a stroke attempt."""
        if self._tilt_prev is not None:
            self._tilt_prev.pop(op_id, None)

    def _submit(self, name, end, bgr, depth, meta, q, keep=True, op_id="", stamp_ns=None, camera: int = 0,
                shown=None, at=None, capture=None, fallback=None) -> None:
        """A frame into the workers: by the session camera, or by the further view `camera` (1, ...: self.views), whose
        open camera `shown` publishes the markers read in it, as self.cam does the session camera's; `at`, a frame
        taken while the stroke drew: (its clock time, its utc), its skin not read."""
        used = self.ex.used()
        view = fallback[0] if fallback is not None else (self.views[camera - 1] if camera else None)
        page, moving = self.ex.stack["page"], at is not None
        fk_q = self.ex.kin.fk(q)
        job = {"bgr": bgr, "depth": depth, "meta": meta, "q": q, "used": used,
               "tip_cam": view["tip_cam"] if view else self.tip_cam, "cal": view["cal"] if view else self.cal,
               "page": {"size_m": page["size_m"], "clear_m": page["clear_m"]},
               "curved": self.ex._curved(), "surface": self.ex.surface(),   # a curved page's skin, read in print mm
               "overhead": self._overhead(used), "seed": end is None, "near_m": near_m(self.ex.stack),
               "base_from_camera": self._camera(q) if view is None else self.ex.kin.frame(q, view["frame"]),
               "tcp": None if moving else fk_q,
               "move_tcp": fk_q if moving and view is None else None,
               "fk_tcp": fk_q,
               "tilt": self.ex.skin_tilt(), "utc": at[1] if moving else None,
               "png": str(self.ex.run_dir / "track" / f"{name}.png") if keep else None,
               "npz": str(self.ex.run_dir / "track" / f"{name}.npz")}
        if view is not None:
            job["camera_role"] = view["role"]
        if self.constellation is not None:
            job["constellation_ids"] = set(self.constellation.active_marker_ids())
        live_page = bool(getattr(getattr(self.ex, "node", None), "page_pose_live", False))
        rec = getattr(self.ex, "page_record", None) or {}
        is_const_page = (page.get("source") == "constellation"
                         or rec.get("source") == "constellation"
                         or rec.get("page_source") == "constellation")
        if (is_const_page
                and getattr(self.ex, "_constellation_layout", None) is not None
                and (live_page or self.tracker_modes.get("constellation") != "fused")):
            job["tile"] = self.ex._constellation_layout   # the stickers are the print's markers (_tile)
        tcp = self.tcp_on_print(used, fk_q, job["surface"])   # print mm, as the tip's
        follow = self.ex._followed()   # the page the frame was taken on
        job['pose_observed_t_s'] = at[0] if moving else None
        timing.measurement(self, job, capture, camera, name, op_id)
        future = self.pool.submit(_measure, job)
        if fallback is not None:
            if self._pending_meta is None:
                self._pending_meta = {}
            self._pending_meta[future] = fallback
        if stamp_ns is not None:   # a frame the tap published: its markers onto the viewer's wrist pane once read
            reading = name.removesuffix(f"-{view['role']}") if view else name   # the pane names the camera
            future.add_done_callback(ins.wrist_tap.when_read(shown or self.cam, stamp_ns, bgr.shape, reading))
        self.pending.append((name, op_id, end, tcp, at[0] if moving else self.ex.clock.now(), follow, camera, future))

    @staticmethod
    def tcp_on_print(used: np.ndarray, tcp: np.ndarray, surface=None) -> np.ndarray:
        """Where the stack believes the TCP is on the print: where the pen's axis (the TCP's z) meets the page, on a
        curved one its skin (surface.PageSurface.along), as the reading puts the tip (inspect.tip_on_print, its axis
        the gauge calibration's). Taken down each estimate's own normal (the field's here, the print's markers' there)
        the two feet of one 10 mm hover stood 2.2 mm rms apart over 25 holds on the curved mount, down the pen's axis
        0.9 mm (2026-11-19): a few degrees between the normals is 10 mm x their tangent aside."""
        tcp = np.asarray(tcp, float)
        if surface is not None:
            return surface.along(tcp[:3, 3], tcp[:3, 2])[0]
        local = np.linalg.inv(used) @ tcp
        p, d = local[:3, 3], local[:3, 2]
        return p[:2] - d[:2] * (p[2] / d[2]) if abs(d[2]) >= ins.AXIS_MIN_COS else p[:2]

    def _camera(self, q) -> np.ndarray:
        """The wrist camera's pose at q: its CAD pose, on a curved page turned by its calibration (curved.camera_pose),
        as the page's skin was measured through it (a further view's is its CAD pose alone)."""
        from tatbot_session import curved

        pose = self.ex.kin.frame(q, ins.camera_frame(self.ex.arm))
        turn = curved.load_turn(self.ex.arm) if self._port is None else self._port.turn
        return curved.camera_pose(pose, self.tip_cam, turn) if self.ex._curved() else pose

    def _overhead(self, used: np.ndarray) -> np.ndarray | None:
        """The run's page moved in its own plane as the overhead reads the sheet moved since setup and the page has not
        followed (ArmExecutor.sheet_slide: by the print's markers when kept), never the overhead pose's tilt or height,
        which over a curved skin are a plane's (13.7 deg on a still forearm, 2026-10-19); None without a reading or
        when it moved under 2 mm and 1 deg (the same prior, near enough)."""
        if hasattr(self.ex, "_is_constellation_active") and self.ex._is_constellation_active():
            return None
        slide = self.ex.sheet_slide()
        page = None if slide is None else slide @ np.linalg.inv(self.ex.slid) @ used
        return page if page is not None and geometry.page_moved(used, page, 0.002, 0.0175) else None

    def after_lift(self, op: dict, *, lift_xy=None) -> None:
        """A fresh frame now (the arm at the stroke's lifted end), fitted in the worker; the readings taken while the
        stroke drew logged first, and said in one line. A flying end supplies its projected lift_xy."""
        self._fallback_req = None
        self._take(wait=True)
        self.drain(wait=self._grabber is not None)
        self._fallback_req = None
        reading = (self.drawing_tilt or {}).get(op["id"])
        if reading is not None and reading[1] <= self.ex.SKIN_TILT_RAD:
            self.drawing_tilt.pop(op["id"], None)
        if self._tilt_prev is not None:
            self._tilt_prev.pop(op["id"], None)
        if self.drawing and (reads := self.drawing.pop(op["id"], [])):
            reads = [read for read in reads if read.on_line]
            line = geometry.stroke_points(op)
            off = [off_line(line, read.tip_xy) for read in reads if read.accepted]
            self.ex.event(Event.KIND_PAGE, f"track {op['id']}: {len(reads)} readings while it drew, {len(off)} taken"
                          + (f", the tip {np.median(off) * 1e3:.2f} mm off the plan's line (median)" if off else ""),
                          op["id"])
        if not self.lift_reading:   # its last reading while it drew stands for its end, and the arm goes on
            if (off := (self._drawn_end or {}).pop(op["id"], None)) is not None:
                self.ends = [*self.ends[-8:], (op["id"], off)]
            return
        if lift_xy is None:
            lift_xy = op["points_m"][-1 if not op.get("closed") else 0]
        self._grab(op["id"], op["id"], np.asarray(lift_xy, float))

    def while_drawing(self, op: dict, arc_m: float, *, plan_at=None) -> bool:
        """The executor's tick while a stroke draws, `arc_m` along it. For a flying goal plan_at resolves the
        reference and phase on the capture clock. A frame every stroke_s, grabbed off its thread
        with the joints as the frame arrived (inspect's observe), read without retaining a skin patch; one grab
        at a time, none while the workers are behind. When the session camera yields no accepted moving pose and a
        further wrist camera is configured and active (page.track.cameras / page.track.fallback_cameras), that camera
        is polled as a fallback without adding latency to frames where the session camera succeeds. A failure ends the frames, never the
        stroke: what was taken before it is still asked for at each tick, none waited for. Left where the failure
        found them, two fits still with their workers were asked for no more, and one finished 31 mm from the holds
        stopped nothing. Return whether to check the correction now: any finished fit read a move, or tracking failed
        this tick and a move may already have been logged."""
        if not self.stroke_s > 0:
            return False
        grabbing = self._grabber is not None
        try:
            self._take()
            moved = self.drain(best=True) == "moved"
            now = self.ex.clock.now()
            if not grabbing or self._grabs or len(self.pending) >= 3:
                return moved
            if self._fallback_req is not None:
                req_op, view_idx = self._fallback_req
                self._fallback_req = None
                if req_op == op["id"] and self._submit_fallback_grab(op, arc_m, view_idx, plan_at):
                    return moved
            if now - self._grabbed < self.stroke_s:
                return moved
            plan = plan_at or point_at(op, arc_m)   # resolve a flying frame at capture, even if its worker is late
            self._grabbed = now
            self._grabs.append((f"{op['id']}-draw-{next(self._count)}", op["id"], plan,
                                self._grabber.submit(self._grab_moving)))
            return moved
        except Exception as error:  # noqa: BLE001 - tracking is a log: the stops' readings go on
            self._frames_failed(error)
            return True

    def _submit_fallback_grab(self, op: dict, arc_m: float, view_idx: int, plan_at=None) -> bool:
        """Poll the next eligible open further wrist camera when the session camera yielded no accepted moving pose."""
        for idx in range(view_idx, len(self._draw_views)):
            cam_idx, view, watch_only = self._draw_views[idx]
            if watch_only and not self._fallback_ready(view["role"]):
                continue
            try:
                other = self._view_camera(view)
                if other is None:
                    continue
                plan = plan_at or point_at(op, arc_m)
                name = f"{op['id']}-draw-{next(self._count)}-{view['role']}"
                future = self._grabber.submit(self._grab_moving_from, other)
            except Exception as error:  # noqa: BLE001 - a failing fallback camera never ends the session camera's frames
                self.ex.event(Event.KIND_ERROR, f"track {op['id']}-{view['role']}: fallback grab failed: {error}",
                              op["id"])
                continue
            if self._grab_meta is None:
                self._grab_meta = {}
            self._grab_meta[future] = (cam_idx, view, watch_only, idx, other)
            self._grabs.append((name, op["id"], plan, future))
            return True
        return False

    def _frames_failed(self, error: Exception) -> None:
        """A failure met while a stroke draws is said; the first ends the stroke's frames, and says that too."""
        self.ex.event(Event.KIND_ERROR, f"track: while drawing: {error}"
                      + ("; read at the stops alone from here" if self._grabber is not None else ""))
        self._grabber = None

    def _grab_moving(self) -> tuple:
        return self._grab_moving_from(self.cam)

    def _grab_moving_from(self, cam) -> tuple:
        clock, io = self.ex.clock, self.ex.io
        colors, _ = cam.grab_both(1, observe=lambda: (io.q.copy(), clock.now(), clock.utc()), fresh=True)
        q, t, utc = cam.capture_timestamps[-1]["joints"]
        return (colors[-1], cam.raw_depth[0], cam.depth_metadata, q, (t, utc),
                getattr(cam, "stamp_ns", None), list(cam.capture_timestamps))

    def _take(self, wait: bool = False) -> None:
        """The frames grabbed while a stroke drew into the workers, from the executor's thread (all of them with wait)."""
        while self._grabs and (wait or self._grabs[0][-1].done()):
            name, op_id, plan, future = self._grabs.pop(0)
            meta_info = (self._grab_meta or {}).pop(future, None)
            try:
                payload = future.result()
                bgr, depth, meta, q, at, stamp = payload[:6]  # arm-model: not joints
                capture = payload[-1] if len(payload) > 6 else None
            except Exception as error:  # noqa: BLE001 - one frame lost, the stroke and its stops' readings go on
                self.ex.event(Event.KIND_ERROR, f"track {name}: {error}", op_id)
                continue
            if meta_info is None:
                self._submit(name, plan, bgr, depth, meta, q, keep=False, op_id=op_id, stamp_ns=stamp, at=at,
                             capture=capture)
            else:
                cam_idx, view, watch_only, view_idx, other = meta_info
                self._submit(name, plan, bgr, depth, meta, q, keep=False, op_id=op_id, stamp_ns=stamp,
                             camera=cam_idx, shown=other, at=at, capture=capture,
                             fallback=(view, watch_only, view_idx))

    def at_hover(self, name: str, op_id: str, plan_xy) -> str | None:
        """A fresh frame now (the arm at rest over plan_xy, about to descend), fitted and logged before returning:
        the filter's verdict on it ('added', 'held' or 'moved'; with further views, the best of theirs), None when the
        print was not found or refused."""
        self._fallback_req = None
        self._take(wait=True)
        self.drain(wait=True)   # what was taken before this view, logged before it: none of it is this hover's print
        self._fallback_req = None
        self._grab(name, op_id, np.asarray(plan_xy, float))
        self._viewing = True
        try:
            return self.drain(wait=True, best=True)
        finally:
            self._viewing = False

    def hover_begins(self) -> None:
        """A hover's first view comes next (ArmExecutor._measure_over): the prints its unread views find (printed,
        print_moved) start again. What an earlier hover over the same stroke found is of a sheet that may have left
        since: a stroke stopped and gone on, or back from a dip, hovers again under its own id."""
        self.printed = []

    def finish_watch(self) -> None:
        """Wait for any in-flight approach skin watch grab or fit so the camera is free before a gauge hold."""
        for attr in ("_approach_grab", "_approach_skin"):
            future = getattr(self, attr, None)
            setattr(self, attr, None)
            if future is not None:
                with contextlib.suppress(Exception):
                    future.result()
        self._approach_at = -np.inf

    def watch_skin(self, surface, period_s: float = 0.25) -> tuple[float | None, float | None] | None:
        """Non-blocking wrist skin tilt and height gap against `surface` while approaching an existing page's gauge
        stand. Reuses the grabber and worker pool without mutating the tracker filter or log."""
        if self._grabber is None or surface is None:
            return None
        try:
            now = self.ex.clock.now()
            if self._approach_grab is None and self._approach_skin is None and now - self._approach_at >= period_s:
                self._approach_at = now
                self._approach_grab = self._grabber.submit(self._grab_moving)
            if self._approach_grab is not None and self._approach_grab.done():
                future, self._approach_grab = self._approach_grab, None
                bgr, depth, meta, q = future.result()[:4]
                job = {"bgr": bgr, "depth": depth, "meta": meta, "cal": self.cal, "curved": True,
                       "used": self.ex.used(), "surface": surface, "move_tcp": self.ex.kin.fk(q),
                       "base_from_camera": self._camera(q), "tilt": self.ex.skin_tilt()}
                self._approach_skin = self.pool.submit(_watch_skin_job, job)
            if self._approach_skin is not None and self._approach_skin.done():
                future, self._approach_skin = self._approach_skin, None
                return future.result()
        except Exception as error:  # noqa: BLE001 - a dropped watch frame never stalls the move
            self._approach_grab = self._approach_skin = None
            self.ex.event(Event.KIND_ERROR, f"track: approach skin watch: {error}")
        return None

    def finish(self) -> None:
        """Every frame taken so far read and logged, each waited for, as before a page is retired (drop_skin) or
        tracking closes (close): after a reading failed (ArmExecutor._read_and_stop), while the page those frames
        were taken on is still the executor's to set up afresh."""
        self.finish_watch()
        self._take(wait=True)
        self.drain(wait=True)

    def log_ready(self) -> None:
        """The frames and fits that have finished logged now, none waited for: before a stroke's approach
        (ArmExecutor._over_start), where a stroke a dip or a latch ended had no lift to log them (after_lift)."""
        self._fallback_req = None
        self._take()
        self.drain()
        self._fallback_req = None

    def drop_unread(self) -> int:
        """The frames still with the grabber or the workers dropped unread, none waited for, and their count said, as
        the arm retracts from a stopped stroke to wait for the sheet to be still (ArmExecutor._drop_reads): they were
        taken on the page before the stop, which nothing set up after the wait keeps. Left for close, a stroke's frame
        taken as a move stopped it was logged after the ~9.5 s wait, its tip on a print the arm had left (sim2,
        2026-12-05). What finished before the stop was logged at the stroke's ticks."""
        unread = [*self._grabs, *self.pending]
        self._grabs, self.pending, self._grab_meta, self._pending_meta = [], [], {}, {}
        self._fallback_req = None
        for *_, future in unread:
            cancel = getattr(future, "cancel", None)
            if cancel is not None:
                cancel()   # one already running finishes on its own, its result never read
        if unread:
            self.ex.event(Event.KIND_PAGE, f"track: {len(unread)} frame(s) taken before the stop dropped unread")
        return len(unread)

    def _grab(self, name: str, op_id: str, end: np.ndarray) -> None:
        colors, _ = self.cam.grab_both(self.hover_frames, fresh=True)   # taken where the arm is now
        # a curved page's frames pooled (gauge.pool): its skin under the tip is read as well as its print (skin watch)
        depth = self.cam.raw_depth[0] if len(self.cam.raw_depth) == 1 else gauge.pool(self.cam.raw_depth)
        self._submit(name, end, colors[-1], depth, self.cam.depth_metadata, self.ex.io.q.copy(), op_id=op_id,
                     stamp_ns=getattr(self.cam, "stamp_ns", None), capture=getattr(self.cam, "capture_timestamps", []))
        for k, view in enumerate(self.views, 1):   # where the arm stands still: the views read the same place
            cam = self._view_camera(view)
            if cam is not None:
                colors, _ = cam.grab_both(1, fresh=True)
                self._submit(f"{name}-{view['role']}", end, colors[-1], cam.raw_depth[0], cam.depth_metadata,
                             self.ex.io.q.copy(), op_id=op_id, stamp_ns=getattr(cam, "stamp_ns", None), camera=k,
                             shown=cam, capture=getattr(cam, "capture_timestamps", []))

    def skin_here(self) -> np.ndarray | None:
        """A curved page's skin about the tip where the arm stands now (base, N x 3; _skin), from fresh frames read here
        and now, not by the workers nor into the filter: the look over a stroke's start (ArmExecutor._look_over), whose
        print would read off its plan by its height along the pen's lean. None when the gauge reads no skin."""
        colors, _ = self.cam.grab_both(self.hover_frames, fresh=True)
        depth = self.cam.raw_depth[0] if len(self.cam.raw_depth) == 1 else gauge.pool(self.cam.raw_depth)
        q = self.ex.io.q.copy()
        job = {"bgr": colors[-1], "depth": depth, "meta": self.cam.depth_metadata, "cal": self.cal, "curved": True,
               "used": self.ex.used(), "tcp": self.ex.kin.fk(q), "base_from_camera": self._camera(q),
               "tilt": self.ex.skin_tilt()}
        self._look_job = job
        skin, _ = _skin(job, _gauged(job))
        return None if skin is None else np.asarray(skin, float)

    def print_here(self, surface) -> dict | None:
        """Confirm a curved page at the high look from the last skin_here() frame when the gauge ring read no skin
        (e.g. a depth dropout over freshly inked silicone): lift agreeing stencil markers with their own depth and
        measure their height over `surface` and lateral offset from the page. None without >= 2 agreeing markers."""
        job = getattr(self, "_look_job", None)
        tile = self.ex._print_tile() if hasattr(self.ex, "_print_tile") else None
        if job is None or tile is None or surface is None:
            return None
        read = print_read(job, tile)
        sol = read.get("print_sol") if "print_fit" in read else None
        if sol is None or not sol.get("corners_cam"):
            return None
        corners = np.asarray(sol["corners_cam"], float)
        pts = _carry_skin(job, corners, np.asarray(job["tcp"], float), len(corners))
        off_m = (print_offset(self.print_held, read["print_fit"], read["print_at"])
                 if self.print_held else float(np.hypot(*read["print_off_m"])))
        return {"markers": int(read["print_markers"]), "gap_m": float(np.median(surface.heights_over(pts))),
                "off_m": float(off_m)}

    def _view_camera(self, view: dict):
        return view_camera(self.cam, view)

    def snapshot(self) -> PageFilter:
        self.drain()
        return self._snapshot()

    def snapshot_drawing(self) -> PageFilter:
        """snapshot at a tick of a drawing stroke (ArmExecutor._moved_under), which asks the workers a second time
        after the tick's own asking (while_drawing). A fit that failed between the two was raised from here out of
        the tick, unsaid, and the arm cancels a goal whose tick raises: it is said and ends the frames as one
        while_drawing met, never the stroke, and what was logged behind it is in the snapshot."""
        try:
            self.drain()
        except Exception as error:  # noqa: BLE001 - tracking is a log: the stops' readings go on
            self._frames_failed(error)
        return self._snapshot()

    def _snapshot(self) -> PageFilter:
        self._feed(self.ex.clock.now())
        return timing.snapshot(self, self.field.snapshot(self.ex._followed()))

    def _feed(self, until: float) -> None:
        """The overhead's readings of the print's markers (ArmExecutor._timed_moves: the sheet's move since setup, by
        the markers it shares with the setup's reference) since the last fed up to `until`, into the filter."""
        mode = self.tracker_modes["overhead_tags"]
        for t, move in self.ex._timed_moves(self._fed):
            if t <= until:
                if mode == "fused":
                    self.field.overhead(t, move[2], move[5])
                self._fed = t
                if mode != "off" and move[5] >= 2:   # PageFilter.overhead ignores single-marker moves
                    self._record(ReadingLog.overhead, t, move[2], move[5], mode)

    def _record(self, write, *args, **kwargs):
        if self.readings is None or self.readings.failed:
            return
        try:
            write(self.readings, self.field, *args, **kwargs)
        except Exception as error:   # malformed telemetry cannot erase earlier observations queued for the writer
            logging.getLogger(__name__).warning("track-readings.jsonl skipped a reading: %s", error)

    def set_constellation(self, reference: ConstellationReference, profile="scalp_rigid", *, t0: float | None = None,
                          excluded=None):
        """Attach a 3D fiducial constellation reference for shadow or fused tracking."""
        self.constellation = ConstellationTracker(reference, profile=profile)
        ex = getattr(self, "ex", None)
        to_exclude = {int(m) for m in (excluded or ())}
        if ex is not None:
            ctrk = getattr(ex, "_constellation_tracker", None)
            if ctrk is not None and getattr(ctrk, "_excluded", None):
                to_exclude.update(int(m) for m in ctrk._excluded)
            rec = getattr(ex, "page_record", None)
            if isinstance(rec, dict) and rec.get("excluded_markers"):
                to_exclude.update(int(m) for m in rec["excluded_markers"])
        if to_exclude:
            self.constellation.exclude_markers(to_exclude)
        if t0 is not None:
            self._constellation_t0 = float(t0)

    def shadow_constellation(self, t: float, *, wrist=None, overhead=None, priors=None):
        """Run the 3D constellation tracker and log a `tatbot.track-reading/1` row without altering PageFilter."""
        if self.constellation is None:
            return None
        mode = self.tracker_modes.get("constellation") or "shadow"
        if mode == "off":
            return None
        warp = self.constellation.update(wrist=wrist, overhead=overhead, priors=priors)
        if not warp.locked:
            return warp
        seen = {m for obs in (wrist or ()) for m in obs.corners_px}
        if overhead is not None:
            seen.update(overhead.corners_base.keys())
        self._record(ReadingLog.constellation, t, warp, len(seen), t0=self._constellation_t0, mode=mode)
        return warp

    def _maybe_shadow_constellation(self, t: float, row: dict, role: str | None) -> None:
        obs_tuple = row.pop("_constellation_obs", None)
        row.pop("_constellation_tcp", None)
        row.pop("_constellation_cam", None)
        if obs_tuple is None or self.constellation is None:
            return
        mode = self.tracker_modes.get("constellation") or "shadow"
        if mode == "off":
            return
        try:
            base_from_cam, meta, shown = obs_tuple
            ci = (meta or {}).get("color_intrinsics") or {}
            if "k" not in ci:
                return
            intr = CameraIntrinsics(np.asarray(ci["k"], float), np.asarray(ci.get("coeffs") or np.zeros(5), float))
            corners = {int(m): np.asarray(pts, float) for m, pts in shown.items()}
            self.shadow_constellation(t, wrist=[WristObservation(role or "wrist_1", base_from_cam, intr, corners)])
        except Exception as error:
            logging.getLogger(__name__).warning("constellation shadow skipped: %s", error)

    @staticmethod
    def _constellation_wrist_obs(obs_tuple, role: str | None) -> list[WristObservation]:
        if obs_tuple is None:
            return []
        base_from_cam, meta, shown = obs_tuple
        ci = (meta or {}).get("color_intrinsics") or {}
        if "k" not in ci or not shown:
            return []
        intr = CameraIntrinsics(np.asarray(ci["k"], float), np.asarray(ci.get("coeffs") or np.zeros(5), float))
        corners = {int(m): np.asarray(pts, float) for m, pts in shown.items()}
        return [WristObservation(role or "wrist_1", np.asarray(base_from_cam, float), intr, corners)]

    def _constellation_ref_frame(self) -> np.ndarray:
        if hasattr(self.ex, "used") and getattr(self.ex, "camera", None) is not None:
            slid = np.asarray(getattr(self.ex, "slid", np.eye(4, dtype=float)), float)
            return np.linalg.inv(slid) @ np.asarray(self.ex.used(), float)
        base_ref = getattr(self.ex, "overhead", None)
        if base_ref is None:
            base_ref = getattr(self.ex, "camera", None)
        if base_ref is None:
            base_ref = fit_constellation_frame(self.constellation.reference.corners_base)
        page_cfg = (getattr(self.ex, "stack", None) or {}).get("page") or {}
        arm = getattr(self.ex, "arm", "xarm")
        trim = (page_cfg.get("trim") or {}).get(arm, [0.0, 0.0])
        correction = np.asarray(getattr(self.ex, "correction", np.eye(4, dtype=float)), float)
        return geometry.page_used(np.asarray(base_ref, float), correction, trim)

    def _constellation_tcp_3d(self, tcp_pose, tcp_2d, t_ref_page: np.ndarray) -> np.ndarray:
        if tcp_pose is not None:
            return np.asarray(tcp_pose, float)
        used = self.ex.used() if hasattr(self.ex, "used") else t_ref_page
        tcp_xy = np.asarray(tcp_2d, float)
        out = np.asarray(used, float).copy()
        out[:3, 3] = out[:3, :3] @ np.array([tcp_xy[0], tcp_xy[1], 0.0]) + out[:3, 3]
        out[:3, 2] = -out[:3, 2]
        return out

    def _constellation_seen_ids(self, wrist_obs: list[WristObservation], overhead_obs, warp) -> list[int]:
        active = set(self.constellation.active_marker_ids())
        seen = {int(m) for o in wrist_obs for m in o.corners_px if int(m) in active}
        if overhead_obs is not None:
            seen.update(
                int(m) for m in overhead_obs.corners_base
                if int(m) in active and m in self.constellation.reference.overhead_bias
            )
        seen -= set(warp.peel_flags.keys())
        return sorted(seen)

    def _constellation_project_row(
        self, t: float, warp, wrist_obs: list[WristObservation], overhead_obs, priors: list,
        row: dict, base_from_cam, tcp_pose, tcp_2d, peel_stop: bool,
    ) -> None:
        t_ref_page = self._constellation_ref_frame()
        t_print_base = warp.se3 @ t_ref_page
        used = self.ex.used() if hasattr(self.ex, "used") else t_ref_page
        tcp_3d = self._constellation_tcp_3d(tcp_pose, tcp_2d, t_ref_page)
        surf = self.ex.surface() if hasattr(self.ex, "surface") else None
        live_surface = None if surf is None else surf.moved(t_print_base)
        tip_2d = self.tcp_on_print(t_print_base, tcp_3d, surface=live_surface)
        on_page = np.linalg.inv(used) @ t_print_base
        yaw_rad = float(np.arctan2(on_page[1, 0], on_page[0, 0]))
        cam_from_print = (np.linalg.inv(np.asarray(base_from_cam, float)) @ t_print_base
                          if base_from_cam is not None else np.eye(4, dtype=float))
        seen_ids = self._constellation_seen_ids(wrist_obs, overhead_obs, warp)
        if wrist_obs and warp.reproj_rms_px is not None and base_from_cam is not None:
            cam_dist = float(np.linalg.norm(t_print_base[:3, 3] - np.asarray(base_from_cam, float)[:3, 3]))
            fx = float(wrist_obs[0].intrinsics.k[0, 0])
            rms_m = float(np.clip(warp.reproj_rms_px * max(cam_dist, 0.05) / max(fx, 1.0), 1e-4, 0.01))
        else:
            rms_m = 0.0012
        max_rms_px = float((((getattr(self.ex, "stack", None) or {}).get("page") or {}).get("constellation") or {})
                           .get("max_rms_px", 5.0))
        rms_ok = warp.reproj_rms_px is None or warp.reproj_rms_px <= max_rms_px
        has_support = len(seen_ids) >= 2 or bool(overhead_obs or priors)
        overhead_fresh = (
            overhead_obs is not None
            and overhead_obs.captured_at is not None
            and (t - float(overhead_obs.captured_at)) <= 1.5
        )
        accepted = bool(
            warp.locked and not peel_stop and rms_ok
            and (has_support if wrist_obs else ((len(seen_ids) >= 2 and overhead_fresh) or bool(priors)))
        )
        row.pop("surface", None)
        row.update(
            fit="constellation",
            tip_m=[float(tip_2d[0]), float(tip_2d[1]), 0.0],
            cam_from_print=cam_from_print.tolist(),
            yaw_rad=yaw_rad,
            inliers=len(seen_ids),
            ids=seen_ids,
            score=1.0,
            margin=1.0,
            rms_m=round(rms_m, 6),
            accepted=accepted,
        )
        self._record(ReadingLog.constellation, t, warp, len(seen_ids), t0=self._constellation_t0, mode="fused")

    def _solve_constellation_for_log(self, t: float, row: dict, role: str | None, tcp_2d) -> None:
        obs_tuple = row.pop("_constellation_obs", None)
        tcp_pose = row.pop("_constellation_tcp", None)
        cam_pose = row.pop("_constellation_cam", None)
        base_from_cam = obs_tuple[0] if obs_tuple is not None else cam_pose
        wrist_obs = self._constellation_wrist_obs(obs_tuple, role)
        node = getattr(self.ex, "node", None)
        max_age = float(((getattr(self.ex, "stack", None) or {}).get("page") or {}).get("max_lost_s", 5.0))
        ov_age = max_age if wrist_obs else min(max_age, 1.5)
        overhead_obs = (node.constellation_overhead(self.ex.arm, max_age_s=ov_age)
                        if node is not None and hasattr(node, "constellation_overhead") else None)
        priors = self.ex._relock_constellation_priors() if hasattr(self.ex, "_relock_constellation_priors") else []
        warp = self.constellation.update(wrist=wrist_obs, overhead=overhead_obs, priors=priors)
        peel_stop = False
        if warp.locked and warp.peel_flags and hasattr(self.ex, "_evaluate_constellation_peel"):
            clean_warp, peel_why = self.ex._evaluate_constellation_peel(
                self.constellation, warp, wrist=wrist_obs, overhead=overhead_obs, priors=priors,
                op_id=row.get("op_id", ""),
            )
            if clean_warp is not None:
                warp = clean_warp
            elif peel_why:
                self.ex._peel_reacquire_why = peel_why
                peel_stop = True
        if not warp.locked:
            return
        if not peel_stop:
            self._last_warp = warp
            if hasattr(self.ex, "_set_constellation_warp"):
                self.ex._set_constellation_warp(warp)
            else:
                self.ex._constellation_warp = warp
        self._constellation_project_row(t, warp, wrist_obs, overhead_obs, priors, row, base_from_cam,
                                        tcp_pose, tcp_2d, peel_stop)

    VERDICTS = (None, "apart", "held", "added", "moved")   # a stop's views: the best of theirs is its verdict
    seed_apart: frozenset | set = frozenset()   # the gauge holds read apart from the set-up's others (_seeds_apart)

    def drain(self, wait: bool = False, best: bool = False) -> str | None:
        """Log the finished measurements in the order taken (all of them with wait); the filter's verdict on the last,
        or with `best` the best of theirs (a stop's views). One whose worker or whose logging failed is lost alone:
        those taken after it are logged, then the first failure raised. Raised at once, a failed fit left the finished
        one behind it, the print 31 mm from the holds, unlogged in a tracker its failure then closed."""
        verdict, failure = None, None
        while self.pending and (wait or self.pending[0][-1].done()):   # in the order taken, whichever worker read it
            item = self.pending.pop(0)
            fb = (self._pending_meta or {}).pop(item[-1], None)
            try:
                logged = (
                    self._log(
                        *item[:5], item[-1].result(), follow=item[5],
                        camera=item[6],  # arm-model: not joints
                    ) if fb is None else self._log(
                        *item[:5], item[-1].result(), follow=item[5],
                        camera=item[6], fallback=fb,  # arm-model: not joints
                    )
                )
            except Exception as error:   # raised below, once the readings taken after it are logged
                failure = failure or error
                continue
            verdict = max(verdict, logged, key=self.VERDICTS.index) if best else logged
        if failure is not None:
            raise failure
        return verdict

    def _queue_fallback(self, row: dict, op_id: str, camera: int, fallback) -> None:
        """Schedule the next eligible fallback wrist camera when a moving frame yielded no accepted pose."""
        if not (row.get("moving") and not row.get("accepted") and self._draw_views):
            return
        start = 0 if fallback is None and not camera else (fallback[2] + 1 if fallback is not None else len(self._draw_views))
        for idx in range(start, len(self._draw_views)):
            _, view, watch_only = self._draw_views[idx]
            if not watch_only or self._fallback_ready(view["role"]):
                self._fallback_req = (op_id, idx)
                return

    def _watch_fallback(self, row: dict, op_id: str, t: float, tcp, resid, follow,
                        role: str) -> tuple[np.ndarray | None, str]:
        """Observable-only move check for a fallback moving wrist camera (not in page.track.cameras): compares
        its paired-hold-aligned residual and yaw against the filter (or holds under RigidWatch) with no
        PageFilter.add. Returns (xy_offset_m or None, log note)."""
        align = self._fallback_offset(role)
        if align is None:
            row.update(residual_m=resid.tolist(), field=None)
            return None, " (no paired-hold offset: ignored)"
        xy_off, yaw_off = align
        aligned = resid - xy_off
        self._feed(t)
        base = self.field.predict([tcp], follow)[0][0] if self.field.samples else np.zeros(2)
        moved = aligned - base
        far = float(np.linalg.norm(moved))
        stop = float((self.ex.stack["page"].get("track") or {}).get("stop_m", 0.0))
        past = bool(stop) and far > stop
        turned = False
        if (not past and row.get("yaw_rad") is not None
                and row.get("inliers", 0) >= TURN_MARKERS):
            followed = 0.0 if follow is None else float(np.arctan2(follow[1, 0], follow[0, 0]))
            aligned_yaw = float(row["yaw_rad"]) - yaw_off
            off = abs((aligned_yaw + followed - float(self.field.x[2]) + np.pi) % (2 * np.pi) - np.pi)
            turned = off > self.field.turn_gate
        if past or turned:
            self.field.loose = (t, moved if past else np.array([max(stop, 0.005) + 1e-3, 0.0]))
        row.update(residual_m=resid.tolist(), moved_m=moved.tolist(), field="held" if (past or turned) else "added")
        note = {"added": "", "held": " (far while its stroke draws: the stroke stops)"}[row["field"]]
        return xy_off, f"{note}; {np.linalg.norm(row['moved_m']) * 1e3:.2f} mm from where the page has it"

    def _log(self, name: str, op_id: str, end, tcp, t: float, row: dict, follow=None, camera: int = 0,
             fallback=None) -> str | None:
        """Log a measurement. An accepted one is the filter's reading: its residual on the page it was taken on
        (`follow`, ArmExecutor._followed). A further view's (`camera`) is the filter's alone: the stroke ends, the
        print's reads and the skin are the session camera's."""
        role = fallback[0]["role"] if fallback is not None else (self.views[camera - 1]["role"] if camera else None)
        watch_only = bool(fallback is not None and fallback[1])
        end, reference = _frame_reference(end, t)
        row = {"op": name, "op_id": op_id, **reference,
               "tcp_page_m": tcp.tolist(), **row, **({"camera": role} if role else {}),
               **({"fallback": True} if fallback is not None else {})}
        aligned_tip = None
        self._keep_print(row, op_id, end)
        if self.constellation is not None and self.tracker_modes.get("constellation") == "fused":
            self._solve_constellation_for_log(t, row, role, tcp)
        if row.get("surface") is False:
            text = f"track {name}: {row['error']}"
        elif not row.get("fit"):
            text = f"track {name}: the print was not found ({row.get('error', 'no marker of the print seen')})"
        else:
            tip = np.asarray(row["tip_m"][:2])   # read on the gauge's surface, as the holds were
            text = f"track {name}: tip on print ({tip[0] * 1e3:+.2f}, {tip[1] * 1e3:+.2f}) mm"
            if end is not None:
                off = tip - end
                row["off_plan_m"] = off.tolist()
                text += f", {off[0] * 1e3:+.2f} {off[1] * 1e3:+.2f} mm from the plan"
            text += f"; {row['inliers']} markers, rms {row['rms_m'] * 1e3:.2f} mm"
            text += " (from the overhead's page)" if row.get("prior") == "overhead" else ""
            if row["accepted"]:
                resid = tip - tcp
                text += f"; ink {resid[0] * 1e3:+.2f} {resid[1] * 1e3:+.2f} mm from the TCP"
                if self._seed_apart(name, end, row, resid):
                    text += " (apart from the set-up's other holds: left out of the filter)"
                elif watch_only:
                    xy_off, note = self._watch_fallback(row, op_id, t, tcp, resid, follow, role)
                    aligned_tip = None if xy_off is None else tip - xy_off
                    text += note
                else:
                    row.update(residual_m=resid.tolist(),
                               field=self._sample(t, tcp, resid, row, follow, end is not None, camera))
                    mode_name = (self.tracker_modes.get("constellation", "shadow")
                                 if row.get("fit") == "constellation" else self.tracker_modes["wrist_tags"])
                    text += {"added": "", "held": " (held: far from the field, a second must agree)",
                             "moved": " (the wrist's readings agree: the sheet moved, the filter opens to it)",
                             None: f" ({mode_name})"}[row["field"]]
                if (end is not None and row["field"] != "held" and not watch_only
                        and row.get("phase", Phase.PHASE_DRAW) == Phase.PHASE_DRAW):
                    self._stroke_end(name, op_id, off)
            else:
                text += " (not accepted)"
        self._queue_fallback(row, op_id, camera, fallback)
        timing.applied(self, row, camera, watch_only=watch_only)
        self._keep_skin(row, op_id, t, primary=not camera and fallback is None and not row.get("moving"))
        self._maybe_shadow_constellation(t, row, role)
        self._say(row, text, op_id, t, watch_only=watch_only, aligned_tip=aligned_tip)
        with open(self.ex.run_dir / "track.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        return row.get("field")

    def _keep_print(self, row: dict, op_id: str, end) -> None:
        """A frame's print by its own depth (print_read) kept: a gauge hold's (print_held), or that of a hover's own
        view that read no tip on it (printed, print_moved: the newest op's alone), a frame at_hover took and is
        logging now (_viewing). Never a frame's taken while a stroke drew, nor a lift's, which say where the print
        was then, not whether it is under a later hover: a lift's fit goes by its stroke's id, the id its stroke
        hovers under again, and one its worker finished during the travel to that hover was logged as the hover began."""
        if "print_fit" not in row:
            return
        if end is None:
            self.print_held.append(row["print_fit"])
        elif self._viewing and not row.get("fit") and not row.get("moving"):
            self.printed = [p for p in self.printed if p[0] == op_id] + [
                (op_id, row["print_fit"], row["print_at"], row.get("print_off_m"))]

    def _stroke_end(self, name: str, op_id: str, off) -> None:
        """A taken reading's offset from the plan, where it is a stroke's end: its lift reading (after_lift), or
        without one (lift_reading false) its newest reading while it drew, which after_lift then counts."""
        if name == op_id:
            self.ends = [*self.ends[-8:], (op_id, off)]
        elif not self.lift_reading and name.startswith(f"{op_id}-draw-"):
            self._drawn_end = {**(self._drawn_end or {}), op_id: off}

    STROKE_PRINT_MAX_OFF_M = 0.015   # max raw print_off_m to seed a per-stroke print_fit baseline after a follow
    STROKE_PRINT_MIN_MARKERS = 3

    def _moving_print_moved(self, row: dict, op_id: str) -> float | None:
        """How far a gauge-less moving frame's print_read puts the print from its baseline: print_held when populated,
        else a per-stroke print_fit baseline seeded on >= STROKE_PRINT_MIN_MARKERS within STROKE_PRINT_MAX_OFF_M (so
        overhead follows clearing print_held do not falsely abort strokes on FK offset while real mid-stroke moves
        still trip stop_m), else raw print_off_m."""
        held = getattr(self, "print_held", None)
        if held and "print_fit" in row and "print_at" in row:
            return print_offset(held, row["print_fit"], row["print_at"])
        if "print_fit" in row and "print_at" in row:
            base = getattr(self, "_stroke_print", None)
            if base is not None:
                if op_id in base:
                    return print_offset(base[op_id], row["print_fit"], row["print_at"])
                if (row.get("print_markers", 0) >= Tracker.STROKE_PRINT_MIN_MARKERS and "print_off_m" in row
                        and float(np.linalg.norm(row["print_off_m"])) <= Tracker.STROKE_PRINT_MAX_OFF_M):
                    base[op_id] = [row["print_fit"]]
                    return 0.0
        if "print_off_m" in row:
            return float(np.linalg.norm(row["print_off_m"]))
        return None

    def _say(self, row: dict, text: str, op_id: str, t: float, *, watch_only: bool = False, aligned_tip=None) -> None:
        """A reading's page event; one taken while its stroke drew is counted for after_lift's line instead, unless it
        held or moved the sheet."""
        if row.get("moving"):
            accepted = bool(row.get("accepted"))
            on_line = row.get("phase", Phase.PHASE_DRAW) == Phase.PHASE_DRAW
            if row.get("fallback"):
                # Watch-only and further-camera fallback frames count as print present only after an accepted, aligned
                # fit; unaccepted/gauge-less fallback frames never self-seed _stroke_print or reset UNREAD_STOP.
                if accepted and (not watch_only or row.get("field") is not None):
                    tip = np.asarray(row.get("tip_m", [0, 0]) if aligned_tip is None else aligned_tip, float)[:2]
                    self.drawing.setdefault(op_id, []).append(StrokeReading(t, True, tip, True, None, on_line))
            else:
                tip = np.asarray(row.get("tip_m", [0, 0]))[:2]
                moved = Tracker._moving_print_moved(self, row, op_id)
                found = bool(row.get("fit")) and "tip_m" in row
                self.drawing.setdefault(op_id, []).append(StrokeReading(t, accepted, tip, found, moved, on_line))
            if row.get("skin_tilt_rad") is not None and self.drawing_tilt is not None:
                tilt = float(row["skin_tilt_rad"])
                raw_slope = row.get("skin_slope")
                slope = None if raw_slope is None else (float(raw_slope[0]), float(raw_slope[1]))
                # Several fits can drain before the next move check, including on a retry of this stroke.
                previous = self.drawing_tilt.get(op_id)
                hard_tilt = previous is not None and previous[1] > self.ex.SKIN_TILT_RAD
                if not hard_tilt:
                    self.drawing_tilt[op_id] = (t, tilt)
                if not row.get("fallback"):
                    Tracker._record_tilt_step(self, op_id, t, tilt, slope)
            if row.get("skin_gap_m") is not None and self.drawing_gap is not None:
                self.drawing_gap.setdefault(op_id, []).append(float(row["skin_gap_m"]))
        if not row.get("moving") or row.get("field") in ("held", "moved"):
            self.ex.event(Event.KIND_PAGE, text, op_id)

    def _record_tilt_step(self, op_id: str, t: float, tilt: float, slope: tuple[float, float] | None) -> None:
        """Record the first single-step moving-frame skin-tilt jump past SKIN_TILT_STEP_RAD within one stroke."""
        steps = getattr(self, "drawing_tilt_step", None)
        prevs = getattr(self, "_tilt_prev", None)
        if steps is None or prevs is None:
            return
        prev = prevs.get(op_id)
        max_dt = max(1.25, 2.5 * float(getattr(self, "stroke_s", 0.5) or 0.5))
        if prev is not None and 0.0 <= t - prev[0] <= max_dt and op_id not in steps:
            step = watch.tilt_step_rad((prev[1], prev[2]), (tilt, slope))
            limit = float(getattr(getattr(self, "ex", None), "SKIN_TILT_STEP_RAD", np.radians(4.0)))
            if step > limit:
                steps[op_id] = (t, step, prev[1], tilt)
        prevs[op_id] = (t, tilt, slope)

    def _keep_skin(self, row: dict, op_id: str, t: float, primary: bool) -> None:
        """The depth's skin a reading carries, read whether or not the print, out of its row: the newest about the tip,
        and a stroke's wider views kept for its ride; the session camera's alone (`primary`)."""
        skin, wide, _ = row.pop("skin_base", None), row.pop("skin_wide_base", None), row.pop("shown", None)
        if not primary:
            return
        self.skin = None if skin is None else np.asarray(skin, float)
        pgap = row.get("print_gap_m")
        self.hover_print_gap = (op_id, float(pgap)) if skin is None and pgap is not None and op_id else None
        if wide is not None and op_id:
            self.wide = [w for w in self.wide if t - w[0] <= WIDE_KEEP_S] + [(t, op_id, wide)]

    def _sample(self, t: float, tcp, resid, row: dict, follow, check: bool, camera: int = 0) -> str | None:
        """An accepted reading into the filter by `camera`, after the overhead's readings up to it."""
        is_constellation = row.get("fit") == "constellation"
        mode = (self.tracker_modes.get("constellation", "shadow")
                if is_constellation else self.tracker_modes["wrist_tags"])
        self._feed(t)
        has_turn = row.get("yaw_rad") is not None and row["inliers"] >= TURN_MARKERS
        moving = bool(row.get("moving"))
        if mode == "fused":
            if has_turn and self.field.turn(t, row["yaw_rad"], follow):
                row["turned"] = True
            verdict = self.field.add(t, tcp, resid, check, rms=row["rms_m"], markers=row["inliers"], follow=follow,
                                     camera=camera, moving=moving)
        else:
            verdict = None
        if mode != "off" and not is_constellation:
            self._record(ReadingLog.wrist, t, row, check, moving, has_turn, camera, mode)
        return verdict

    def off_plan(self, limit_m: float | None = None, count: int | None = None) -> tuple[np.ndarray, list] | None:
        """(their mean offset, [(op id, offset)]) when the last off_plan_count (`count`) strokes all ended past
        off_plan_m (`limit_m`) from the plan one way (consistently_off), else None. A stroke's end reads where it
        inked, after its own correction was taken at its hover; a hover's reading still carries the travel's
        pre-planned, older correction."""
        self.drain(wait=True)
        count = self.off_count if count is None else count
        ends = self.ends[-count:]
        mean = consistently_off([off for _, off in ends], self.off_m if limit_m is None else limit_m, count)
        return None if mean is None else (mean, ends)

    def print_moved(self, op_id: str) -> list[float]:
        """How far each of op_id's readings whose gauge read no surface puts the print from where the goal's gauge
        holds put it (print_read, print_offset: the FK pose's few mm cancel); when print_held was cleared by a follow
        or never populated, falls back to the frame's raw print_off_m so _print_stays still avoids pointless rehovers."""
        if self.print_held:
            return [print_offset(self.print_held, entry[1], entry[2]) for entry in self.printed if entry[0] == op_id]
        return [float(np.hypot(*entry[3])) for entry in self.printed
                if entry[0] == op_id and len(entry) >= 4 and entry[3] is not None]

    def _close_readings(self, *, wait: bool = True):
        if self.readings is not None:
            try:
                self.readings.close() if wait else self.readings.close(wait=False)
            except Exception as error:
                logging.getLogger(__name__).warning("track-readings.jsonl shutdown: %s", error)

    def close(self) -> None:
        try:
            try:
                self.finish_watch()
                self._take(wait=True)
                self.drain(wait=True)
            finally:   # nothing is left to act on a far reading first logged here: said, as one retired with its page
                self._retire_far("was acted on by nothing before tracking closed")
        finally:
            if self._grabber is not None:
                self._grabber.shutdown(wait=True)
            self.pool.shutdown(wait=True)
            self.cam.close()
            self._close_readings()

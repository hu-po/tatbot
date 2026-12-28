"""Constellation wrist and skin tracking (ros/README.md): the pen tip and skin measured with the wrist D405.

With `page.track.mode` log or correct, the wrist D405 stays open through a draw's op loop. Worker processes
read skin geometry and detect AprilTag 36h11 constellation stickers for `ConstellationTracker`.
"""
from __future__ import annotations

import atexit
import contextlib
import dataclasses
import itertools
import json
import logging
import math
import multiprocessing
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
from tatbot_contracts.ros_program import cartridge

from tatbot_session import (
    constellation_record,
    curved,
    depth_evidence,
    frame_slots,
    gauge,
    geometry,
    timing,
    watch,
)
from tatbot_session import inspect as ins
from tatbot_session.constellation import (
    CameraIntrinsics,
    ConstellationReference,
    ConstellationTracker,
    WristObservation,
    fit_constellation_frame,
    fused_priors,
    overhead_held,
)
from tatbot_session.page_filter import PageFilter
from tatbot_session.ports import Event, Phase
from tatbot_session.reading_log import ReadingLog, _page_context

_ORIG_SKIN_TILT = curved.skin_tilt
_ORIG_SKIN_GAP = curved.skin_gap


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
def _left_out(reads) -> str:
    """How many of a stroke's readings the overhead did not vouch for (Tracker._vouched), for its line; empty for none."""
    n = sum(not read.vouched for read in reads)
    return (f"; {n} left out of the filter, the overhead holding fewer than {Tracker.OVERHEAD_VOUCH_MARKERS} of the "
            "stickers") if n else ""


def off_line(points, xy) -> float:
    """How far xy lies from the polyline through `points` (N, 2)."""
    pts = np.asarray(points, float).reshape(-1, 2)
    if len(pts) <= 1:
        return float(np.linalg.norm(pts[0] - xy))
    a, b = pts[:-1], pts[1:]
    t = np.clip(np.einsum("ij,ij->i", xy - a, b - a) / np.maximum(np.einsum("ij,ij->i", b - a, b - a), 1e-18), 0.0, 1.0)
    return float(np.min(np.linalg.norm(a + t[:, None] * (b - a) - xy, axis=1)))


def point_at(op: dict, arc_m: float) -> np.ndarray:
    """The plan's point `arc_m` along a stroke (page metres)."""
    p = geometry.stroke_points(op)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.array([np.interp(arc_m, s, p[:, 0]), np.interp(arc_m, s, p[:, 1])])


def _ride_lift(ride) -> float:
    """The minimum upward lift of the chain, shared by every stroke that joins it pen-down."""
    return max(0.0, ride[1]) if ride else 0.0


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


def _measure(job: dict) -> dict:
    """In the worker: keep the frame under track/ (unless it is kept already), read it, return the log row. A
    reading the run's page cannot take is tried again from the overhead's page when it has seen the sheet move:
    the markers are read through the page's map, which reaches only a centimetre past the page believed."""
    started = time.monotonic()
    if job.get("png"):
        with ThreadPoolExecutor(1) as beside:   # the frame is kept while it is read: packing it took 140 ms before each fit
            kept = beside.submit(_keep, job)
            out = _read(job)
            kept.result()
    else:
        out = _read(job)
    return timing.pipeline.worker_result(job, out, started)


def _keep(job: dict) -> None:
    if job.get("png"):
        import cv2

        cv2.imwrite(job["png"], job["bgr"])
        np.savez_compressed(job["npz"], depth_raw=job["depth"], q=job["q"], meta=json.dumps(job["meta"]))


def _attach_hover_skin(job: dict, gauged, out: dict) -> None:
    """Attach curved hover skin patches and skin_gap_m, plus a lifted-marker height fallback when gauge depth dropped out."""
    out["skin_base"], out["skin_wide_base"] = _skin(job, gauged)
    surface = job.get("surface")
    if out["skin_base"] is not None and surface is not None and (
            curved.skin_gap is not _ORIG_SKIN_GAP
            or (getattr(surface, "base", None) is not None and getattr(surface, "height", None) is not None)):
        gap = curved.skin_gap(surface, np.asarray(out["skin_base"], float))
        if gap is not None:
            out["skin_gap_m"] = round(float(gap), 6)
    sol = out.get("print_sol") if out.get("skin_base") is None and "print_fit" in out else None
    if sol is not None and sol.get("corners_cam") and out.get("print_markers", 0) >= 3 and surface is not None:
        corners = np.asarray(sol["corners_cam"], float)
        pts = _carry_skin(job, corners, np.asarray(job["tcp"], float), len(corners))
        out["print_gap_m"] = round(float(np.median(surface.heights_over(pts))), 6)


DUPLICATE_DIST_PX = 12.0
EDGE_PX = 3.0   # an accepted marker's corners lie at least this far inside the image it was read from


def _inside_image(corners, ids, shape, edge: float = EDGE_PX):
    """The markers `(corners, ids)` none of whose corners lies within `edge` px of the image border: a corner `c`
    must hold `edge <= c.x <= w - 1 - edge` and `edge <= c.y <= h - 1 - edge`. OpenCV's `minDistanceToBorder` rule
    at its default, put on the accepted markers' refined corners, not on the candidate contours; `ids` is None
    when none is left, as detectMarkers returns it."""
    if ids is None or not len(ids):
        return corners, ids
    h, w = shape[:2]
    keep = []
    for k, c in enumerate(corners):
        xy = np.asarray(c, float).reshape(-1, 2)
        if (xy >= edge).all() and (xy[:, 0] <= w - 1 - edge).all() and (xy[:, 1] <= h - 1 - edge).all():
            keep.append(k)
    if len(keep) == len(corners):
        return corners, ids
    return tuple(corners[k] for k in keep), (np.asarray(ids).reshape(-1, 1)[keep] if keep else None)


_ARUCO_CACHE: dict[tuple[float, bool, tuple[int, ...] | None], tuple[object, Callable]] = {}
_ARUCO_CACHE_MAX = 16


def _aruco_36h11_detector(min_perimeter: float = 0.008, *, apriltag_quad: bool = False, ids=None):
    """detectMarkers over AprilTag 36h11: `img -> (corners, ids, rejected)`. With `ids`, the dictionary is cut to those
    ids and the ids found are the family's own again. 36h11 codes lie at least 11 bits apart and a match tolerates at
    most 5 (OpenCV 4.6: none), so a candidate matches the same id or none either way, and the search is shorter: it
    was over half of a 1280x720 wrist frame's read (two passes, ~90 of ~165 ms, 2026-12-09). Under OpenCV 5 a cut
    dictionary can also keep an allowed marker that a foreign id's decode suppressed during contour grouping.

    The frame-edge rule is kept on the accepted markers' own corners (`_inside_image`, 3 px), not on the candidate
    contours (`minDistanceToBorder` 0). Under OpenCV 5 a sticker's white margin forms a second quad about its tag,
    the two are grouped and the largest kept, and with the margin within 3 px of the edge the whole group was
    dropped: the tag with it, whole and ~9 px inside (a rendered 1280x720 wrist frame, 2026-12-09). The rule is the
    image's own: a crop's markers keep 3 px inside the crop, so at least 3 px inside the frame, and one clipped by
    a crop's inner side is dropped as one clipped by the frame's."""
    import cv2

    aruco = cv2.aruco
    key = (float(min_perimeter), bool(apriltag_quad),
           None if ids is None else tuple(sorted({int(i) for i in ids})))
    cached = _ARUCO_CACHE.get(key)
    if cached is not None and cached[0] is aruco:
        return cached[1]
    # A fresh copy in OpenCV 4.6 and 5 alike, so cutting its bytesList leaves the next one whole; 4.6 crashes
    # building a Dictionary from bytes.
    dictionary = (aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
                  if hasattr(aruco, "getPredefinedDictionary") else aruco.Dictionary_get(aruco.DICT_APRILTAG_36h11))
    lut = None
    if ids is not None:
        lut = np.asarray(sorted({int(i) for i in ids if 0 <= int(i) < len(dictionary.bytesList)}), np.int32)
        if not len(lut):
            return lambda img: ((), None, ())
        dictionary.bytesList = dictionary.bytesList[lut].copy()
    # OpenCV 4.6 has both spellings, and there a DetectorParameters() built directly crashes when a field is set.
    params = (aruco.DetectorParameters_create() if hasattr(aruco, "DetectorParameters_create")
              else aruco.DetectorParameters())
    params.cornerRefinementMethod = (
        aruco.CORNER_REFINE_APRILTAG
        if apriltag_quad and hasattr(aruco, "CORNER_REFINE_APRILTAG")
        else aruco.CORNER_REFINE_SUBPIX
    )
    params.minMarkerPerimeterRate = float(min_perimeter)
    params.minDistanceToBorder = 0
    if hasattr(aruco, "ArucoDetector"):
        read = aruco.ArucoDetector(dictionary, params).detectMarkers
    else:
        def read(img):
            return aruco.detectMarkers(img, dictionary, parameters=params)

    def detect(img):
        corners, found, rejected = read(img)
        corners, found = _inside_image(corners, found, img.shape)
        if lut is not None and found is not None:
            found = lut[np.asarray(found, dtype=np.intp).ravel()].reshape(-1, 1)
        return corners, found, rejected
    if len(_ARUCO_CACHE) >= _ARUCO_CACHE_MAX:
        _ARUCO_CACHE.clear()
    _ARUCO_CACHE[key] = (aruco, detect)
    return detect


_GAMMA2_LUT = np.array([int(round(((i / 255.0) ** 2.0) * 255.0)) for i in range(256)], dtype=np.uint8)
_NATIVE_AT = None  # None: unchecked, False: unavailable, else pupil_apriltags.Detector
_AT_TO_OCV_ORDER = (1, 0, 3, 2)  # AprilTag C [TR, TL, BL, BR] -> OpenCV ArUco [TL, TR, BR, BL]


def _cleanup_detectors() -> None:
    """Release cached native/OpenCV detector handles before interpreter shutdown avoids C++ destructor races."""
    global _NATIVE_AT
    _ARUCO_CACHE.clear()
    # pupil-apriltags 1.0.4.post11 frees families before destroying the detector,
    # whose destructor still visits those families. Detach while both are alive.
    detector = _NATIVE_AT
    if detector and detector.tag_detector_ptr:
        clear = detector.libc.apriltag_detector_clear_families
        clear.argtypes = [type(detector.tag_detector_ptr)]
        clear.restype = None
        clear(detector.tag_detector_ptr)
    _NATIVE_AT = False


atexit.register(_cleanup_detectors)


def _native_apriltag_detector():
    """Return a cached native AprilTag 3 detector (`pupil_apriltags`) when installed, else None."""
    global _NATIVE_AT
    if _NATIVE_AT is None:
        try:
            from pupil_apriltags import Detector

            _NATIVE_AT = Detector(
                families="tag36h11", nthreads=2, quad_decimate=1.0,
                quad_sigma=0.0, refine_edges=1, decode_sharpening=0.25,
            )
        except Exception:
            _NATIVE_AT = False
    return _NATIVE_AT or None


def _native_apriltag_pass(det, img: np.ndarray, allowed_ids: set[int],
                          out: dict[int, np.ndarray], dups: set[int]) -> None:
    """Run one native AprilTag 3 pass and merge border-safe detections in OpenCV corner order."""
    hits = [d for d in det.detect(img) if int(d.hamming) <= 1 and int(d.tag_id) in allowed_ids]
    if not hits:
        return
    corners = tuple(np.asarray(d.corners, np.float32)[list(_AT_TO_OCV_ORDER)][None, :, :] for d in hits)
    ids = np.asarray([[int(d.tag_id)] for d in hits], np.int32)
    corners, ids = _inside_image(corners, ids, img.shape)
    if ids is not None and len(ids):
        _merge_constellation_pass(corners, ids.ravel(), allowed_ids, out, dups)


def _try_native_apriltag(gray: np.ndarray, clahe25, allowed_ids: set[int], out: dict[int, np.ndarray],
                         dups: set[int], need: int, target: int) -> tuple[bool, bool, np.ndarray | None]:
    """Run native AprilTag 3 (raw, then CLAHE if < need). Returns `(ran_native, satisfied, clahe_gray)`."""
    det = _native_apriltag_detector()
    if det is None:
        return False, False, None
    _native_apriltag_pass(det, gray, allowed_ids, out, dups)
    clahe_gray = None
    if len(out.keys() - dups) < need:
        clahe_gray = clahe25.apply(gray)
        _native_apriltag_pass(det, clahe_gray, allowed_ids, out, dups)
    return True, len(out.keys() - dups) >= target, clahe_gray


def _detect_opencv_aruco(gray: np.ndarray, clahe25, clahe_gray: np.ndarray | None, min_perimeter: float,
                         allowed_ids: set[int], out: dict[int, np.ndarray], dups: set[int],
                         need: int, full_frame_below: int, stats: dict | None) -> None:
    """OpenCV ArUco plain (raw + CLAHE) + AprilTag2 quad-refinement fallback."""
    detect = _aruco_36h11_detector(min_perimeter=min_perimeter, ids=allowed_ids)
    clahe_gray = clahe25.apply(gray) if clahe_gray is None else clahe_gray
    candidates = []
    for img in (gray, clahe_gray):
        corners, ids, rejected = detect(img)
        candidates += rejected
        if ids is not None and len(ids):
            _merge_constellation_pass(corners, ids.ravel(), allowed_ids, out, dups)
    if stats is not None:
        stats.update(stage="plain", plain_found=len(out.keys() - dups))
    if len(out.keys() - dups) < need:
        _quad_fallback(gray, clahe25, clahe_gray, candidates, allowed_ids, out, dups,
                       full_frame_below=min(need, full_frame_below), stats=stats,
                       min_perimeter=min_perimeter)


def _crop_for_decode(bgr: np.ndarray, roi: tuple[int, int, int, int] | None,
                     stats: dict | None) -> tuple[np.ndarray | None, int, int, float]:
    """Slice `bgr` to `roi=(x0, y0, x1, y1)` when given, scaling `min_perimeter` to keep the pixel floor constant."""
    if roi is None:
        return bgr, 0, 0, 0.008
    full_h, full_w = bgr.shape[:2]
    rx0, ry0 = max(0, min(full_w, int(roi[0]))), max(0, min(full_h, int(roi[1])))
    rx1, ry1 = max(rx0, min(full_w, int(roi[2]))), max(ry0, min(full_h, int(roi[3])))
    if rx1 - rx0 < 16 or ry1 - ry0 < 16:
        return None, 0, 0, 0.008
    if stats is not None:
        stats["roi"] = [rx0, ry0, rx1, ry1]
    min_perimeter = round(min(0.15, 0.008 * max(full_h, full_w) / max(ry1 - ry0, rx1 - rx0)), 3)
    return np.ascontiguousarray(bgr[ry0:ry1, rx0:rx1]), rx0, ry0, min_perimeter


def _detect_constellation_markers(bgr: np.ndarray, allowed_ids: set[int], *, full_frame_below: int = 2,
                                  stats: dict | None = None,
                                  roi: tuple[int, int, int, int] | None = None) -> dict[int, np.ndarray]:
    """Decode unique AprilTag 36h11 constellation stickers, searching `allowed_ids` alone: native AprilTag 3 when
    installed (raw + CLAHE), falling back to OpenCV ArUco plain and AprilTag2 quad refinement only on misses. When
    `roi=(x0, y0, x1, y1)` is given, search only that slice and shift corners back.

    A `stats` dict, when given, is filled with what the decode cost and how far it searched (a log, deciding nothing):
    `decode_ms` its wall time; `stage` the furthest stage that searched pixels: "none" (no allowed id), "native"
    (native AprilTag 3 alone), "plain" (the raw and CLAHE passes alone), "quad_crop" (quad passes on at least one
    crop) or "quad_full" (at least one whole-frame quad pass); `crops` the crops searched, `full_frame` whether a
    whole-frame quad pass ran and `full_passes` how many; `plain_found` the unique stickers the plain passes read and
    `found` those returned."""
    import cv2

    t0 = time.perf_counter()
    if stats is not None:
        stats.update(stage="none", crops=0, full_frame=False, full_passes=0, plain_found=0, found=0)
    cropped, rx0, ry0, min_perimeter = _crop_for_decode(bgr, roi, stats) if allowed_ids else (None, 0, 0, 0.008)
    if cropped is None:
        if stats is not None:
            stats["decode_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        return {}
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY) if cropped.ndim == 3 else cropped
    clahe25 = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    out: dict[int, np.ndarray] = {}
    dups: set[int] = set()
    need = min(2, len(allowed_ids))
    target = max(1, min(need, full_frame_below))
    ran_native, satisfied, clahe_gray = _try_native_apriltag(gray, clahe25, allowed_ids, out, dups, need, target)
    if satisfied:
        if stats is not None:
            stats.update(stage="native", plain_found=len(out.keys() - dups))
    else:
        _detect_opencv_aruco(gray, clahe25, clahe_gray, min_perimeter, allowed_ids, out, dups,
                             need, 0 if ran_native else full_frame_below, stats)
    for mid in dups:
        out.pop(mid, None)
    shift = np.array([rx0, ry0], np.float32)
    out = {mid: corners + shift for mid, corners in out.items()} if (rx0 or ry0) else out
    if stats is not None:
        stats.update(found=len(out), decode_ms=round((time.perf_counter() - t0) * 1e3, 1))
    return out


def _quad_pass_images(img_gray: np.ndarray, img_clahe: np.ndarray, clahe25, clahe15_box: list):
    """Yield the four AprilTag2 quad-refinement inputs lazily so later CLAHE/gamma passes run only on misses."""
    import cv2

    yield img_clahe
    yield img_gray
    yield clahe25.apply(cv2.LUT(img_gray, _GAMMA2_LUT))
    if not clahe15_box:
        clahe15_box.append(cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)))
    yield clahe15_box[0].apply(img_gray)


def _quad_fallback(gray, clahe25, clahe_gray, candidates, allowed_ids: set[int], out: dict[int, np.ndarray],
                   dups: set[int], *, full_frame_below: int, stats: dict | None = None,
                   min_perimeter: float = 0.008) -> None:
    """The AprilTag2 quad refinement over the stock inputs (CLAHE 2.5, raw, gamma 2 + CLAHE 2.5, CLAHE 1.5): on a
    crop about each plain candidate, then over the whole frame while fewer than `full_frame_below` are found. A real
    wrist frame's sticker, oblique and bowed, is mostly a plain candidate whose bits do not read; its crop reads it at
    a tenth of the whole frame's cost (~470 ms for four passes on a 1280x720 frame, Jetson, one thread). `stats`
    (_detect_constellation_markers) counts the crops and whole-frame passes searched."""
    quad_detect = _aruco_36h11_detector(min_perimeter=min_perimeter, apriltag_quad=True, ids=allowed_ids)
    clahe15_box: list = []
    stats = {} if stats is None else stats
    crops = _quad_crops(candidates, out, gray.shape)
    stats["crops"] = len(crops)
    if crops:
        stats["stage"] = "quad_crop"
    for x0, y0, x1, y1 in crops:
        crop_gray = np.ascontiguousarray(gray[y0:y1, x0:x1])
        crop_clahe = np.ascontiguousarray(clahe_gray[y0:y1, x0:x1])
        for img in _quad_pass_images(crop_gray, crop_clahe, clahe25, clahe15_box):
            corners, ids, _ = quad_detect(img)
            if ids is not None and len(ids):   # each corner 3 px inside the crop, so 3 px inside the frame
                shift = np.array([x0, y0], np.float32)
                _merge_constellation_pass([c + shift for c in corners], ids.ravel(), allowed_ids, out, dups)
                break
    for img in (_quad_pass_images(gray, clahe_gray, clahe25, clahe15_box)
                if len(out.keys() - dups) < full_frame_below else ()):
        stats.update(stage="quad_full", full_frame=True, full_passes=stats.get("full_passes", 0) + 1)
        corners, ids, _ = quad_detect(img)
        if ids is not None and len(ids):
            _merge_constellation_pass(corners, ids.ravel(), allowed_ids, out, dups)
        if len(out.keys() - dups) >= full_frame_below:
            break


def decode_stats(decodes: list[dict]) -> dict:
    """What a goal's sticker decodes (_detect_constellation_markers' stats) cost and how far they searched: their
    count `n`, `decode_ms` p50/p90/max, how many ended at each `stage`, and the crops' median and max."""
    ms = np.asarray([float(d.get("decode_ms", 0.0)) for d in decodes], float)
    crops = np.asarray([int(d.get("crops", 0)) for d in decodes], float)
    stages = {s: sum(d.get("stage") == s for d in decodes) for s in ("plain", "quad_crop", "quad_full")}
    if not len(ms):
        return {"n": 0, "stages": stages}
    return {"n": len(ms), "p50_ms": round(float(np.percentile(ms, 50)), 1),
            "p90_ms": round(float(np.percentile(ms, 90)), 1), "max_ms": round(float(ms.max()), 1),
            "stages": stages, "crops_p50": round(float(np.median(crops)), 1), "crops_max": int(crops.max())}


def decode_summary(decodes: list[dict]) -> str | None:
    """A goal's console line of its wrist sticker decodes (decode_stats), or None when it decoded none, e.g.
    `wrist decode (diagnostic): N=41 p50=98.2ms p90=123.4ms max=190.1ms plain=30 crop=9 full=2/41 (4.9%)
    crops_p50=12 crops_max=20`."""
    stats = decode_stats(decodes)
    n = stats["n"]
    if not n:
        return None
    stages = stats["stages"]
    return (f"wrist decode (diagnostic): N={n} p50={stats['p50_ms']:.1f}ms p90={stats['p90_ms']:.1f}ms "
            f"max={stats['max_ms']:.1f}ms plain={stages['plain']} crop={stages['quad_crop']} "
            f"full={stages['quad_full']}/{n} ({100.0 * stages['quad_full'] / n:.1f}%) "
            f"crops_p50={stats['crops_p50']:g} crops_max={stats['crops_max']}")


def _write_jsonl_line(path, line):
    try:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line)
    except OSError as error:
        logging.getLogger(__name__).warning("%s: %s", path.name, error)


def _write_depth_gap(path, row):
    _write_jsonl_line(path, json.dumps(row) + "\n")


def depth_summary(reads: list[dict]) -> str | None:
    """A goal's console line of its depth-only skin reads (Tracker._depth_check), or None when it took none: their
    count, how long from a frame's capture to its gap in the executor's hands, and the gap the most over the field,
    e.g. `wrist depth reads (diagnostic): N=212 capture-to-gap p50=71ms p90=104ms max=180ms; no gap 3; gap max
    +0.4 mm`. The sim bills one drive.DEPTH_READ_S."""
    if not reads:
        return None
    s = np.asarray([r["read_s"] for r in reads], float) * 1e3
    gaps = [r["gap_m"] for r in reads if r["gap_m"] is not None]
    most = f"gap max {max(gaps) * 1e3:+.1f} mm" if gaps else "no gap read"
    return (f"wrist depth reads (diagnostic): N={len(reads)} capture-to-gap p50={np.percentile(s, 50):.0f}ms "
            f"p90={np.percentile(s, 90):.0f}ms max={s.max():.0f}ms; no gap {len(reads) - len(gaps)}; {most}")


QUAD_CROP_GROW, QUAD_CROP_PAD_PX, QUAD_CROP_MIN_SIDE_PX = 1.6, 8, 8.0


def _quad_crops(candidates, found: dict[int, np.ndarray], shape) -> list[tuple[int, int, int, int]]:
    """Crops `(x0, y0, x1, y1)` for the quad refinement: each candidate quad's bounding box grown 1.6x plus 8 px,
    inside the frame, one per place, and none over a marker already decoded."""
    h, w = shape[:2]
    crops, centres = [], []
    for quad in candidates:
        q = np.asarray(quad, float).reshape(4, 2)
        side = float(np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1).mean())
        centre = q.mean(axis=0)
        if side < QUAD_CROP_MIN_SIDE_PX or any(np.linalg.norm(centre - c) < 0.35 * side for c in centres) or any(
                np.linalg.norm(centre - m.mean(axis=0)) < 0.5 * side for m in found.values()):
            continue
        half = 0.5 * float(np.ptp(q, axis=0).max()) * QUAD_CROP_GROW + QUAD_CROP_PAD_PX
        x0, y0 = max(0, min(w, int(centre[0] - half))), max(0, min(h, int(centre[1] - half)))
        x1, y1 = max(0, min(w, int(centre[0] + half + 1))), max(0, min(h, int(centre[1] + half + 1)))
        if x1 <= x0 or y1 <= y0:
            continue
        centres.append(centre)
        crops.append((x0, y0, x1, y1))
    return crops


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


def hand_eye_only_cal(cal: dict | None) -> dict | None:
    """Extract rigid camera extrinsics when independent hand-eye is calibrated, stripping tool-specific tip fields."""
    if not isinstance(cal, dict) or not cal.get("independent_hand_eye"):
        return None
    if curved.mount_from_camera(cal) is None:
        return None
    out = {k: cal[k] for k in ("mount_from_camera", "independent_hand_eye", "tip_mount_m") if k in cal}
    out["source"] = f"{cal.get('source', 'hand-eye')} (without pen tip)"
    return out


def _constellation_camera_pose(job: dict) -> np.ndarray | None:
    """The full hand-eye when available, else the curved session wrist's oriented pose pinned at the tip."""
    pose, cal = job.get("base_from_camera"), job.get("cal")
    if (isinstance(cal, dict) and (mfc := curved.mount_from_camera(cal)) is not None
            and cal.get("independent_hand_eye") and job.get("base_from_mount") is not None):
        return np.asarray(job["base_from_mount"], float) @ mfc
    tcp = next((job[k] for k in ("tcp", "move_tcp", "fk_tcp") if job.get(k) is not None), None)
    if tcp is None or not isinstance(cal, dict) or cal.get("tip_cam_m") is None:
        return pose
    tcp = np.asarray(tcp, float)
    mfc = curved.mount_from_camera(cal)
    if mfc is not None:
        mount = job.get("base_from_mount")
        if cal.get("independent_hand_eye"):
            if mount is not None:
                return np.asarray(mount, float) @ mfc
            return curved.camera_from_tcp(tcp, mfc, cal["tip_mount_m"])
        rot = (np.asarray(mount, float)[:3, :3] if mount is not None else tcp[:3, :3]) @ mfc[:3, :3]
    elif job.get("curved") and not job.get("camera_role") and pose is not None:
        rot = np.asarray(pose, float)[:3, :3]
        if job.get("read_turn_cam") is not None:
            rot = rot @ curved.rotation(job["read_turn_cam"])
    else:
        return pose
    result = np.eye(4)
    result[:3, :3] = rot
    result[:3, 3] = tcp[:3, 3] - rot @ np.asarray(cal["tip_cam_m"], float)
    return result


_WORKER_CONSTELLATION_CACHE: dict[tuple, ConstellationTracker] = {}
_WORKER_CONSTELLATION_CACHE_MAX = 4


def _worker_constellation_tracker(spec: dict) -> ConstellationTracker:
    """Return a cached ConstellationTracker in the worker process, keyed by reference, profile, and excluded set."""
    key = (
        json.dumps(spec["ref"], sort_keys=True),
        spec["profile"],
        tuple(spec["excluded"]),
        float(spec["huber_scale"]),
        int(spec["max_nfev"]),
    )
    ctrk = _WORKER_CONSTELLATION_CACHE.get(key)
    if ctrk is None:
        if len(_WORKER_CONSTELLATION_CACHE) >= _WORKER_CONSTELLATION_CACHE_MAX:
            _WORKER_CONSTELLATION_CACHE.pop(next(iter(_WORKER_CONSTELLATION_CACHE)))
        ref = ConstellationReference.from_dict(spec["ref"])
        ctrk = ConstellationTracker(
            ref,
            profile=spec["profile"],
            huber_scale=float(spec["huber_scale"]),
            max_nfev=int(spec["max_nfev"]),
        )
        if spec["excluded"]:
            ctrk.exclude_markers(spec["excluded"])
        _WORKER_CONSTELLATION_CACHE[key] = ctrk
    ctrk.set_seed_pose(spec["seed_rot"], spec["seed_trans"])
    ctrk._anchor_rot = np.asarray(spec["anchor_rot"], float).copy()
    return ctrk


def _worker_constellation_solve(job: dict, out: dict) -> None:
    """Run ConstellationTracker.update() in the spawned worker process, off the main executor/GIL thread."""
    spec = job.get("constellation_solve")
    if not spec:
        return
    t0 = time.perf_counter()
    wrist_obs = Tracker._constellation_wrist_obs(out.get("_constellation_obs"), spec.get("role"))
    overhead_obs = spec.get("overhead") if wrist_obs else spec.get("overhead_alone")
    priors = spec.get("priors") or []
    if not wrist_obs and overhead_obs is None and not priors:
        return
    ctrk = _worker_constellation_tracker(spec)
    start = constellation_record.seed(ctrk)
    warp = ctrk.update(wrist=wrist_obs, overhead=overhead_obs, priors=priors)
    out["_constellation_presolve"] = {
        "seed": start,
        "excluded": tuple(spec["excluded"]),
        "warp": warp,
        "rot": ctrk._last_rot.copy(),
        "trans": ctrk._last_trans.copy(),
        "anchor_rot": ctrk._anchor_rot.copy(),
        "overhead": overhead_obs,
        "priors": priors,
        "solve_ms": round((time.perf_counter() - t0) * 1e3, 1),
    }


def _attach_constellation(job: dict, shown: dict, out: dict) -> None:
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


_BESIDE_POOL: ThreadPoolExecutor | None = None


def _beside_pool() -> ThreadPoolExecutor:
    """Reusable single-thread pool per worker so `_read` doesn't spawn/join a thread on every frame."""
    global _BESIDE_POOL
    if _BESIDE_POOL is None:
        _BESIDE_POOL = ThreadPoolExecutor(1, thread_name_prefix="track-decode")
        atexit.register(_BESIDE_POOL.shutdown, wait=False)
    return _BESIDE_POOL


FRUSTUM_MARGIN_M = 0.045
FRUSTUM_PAD_PX = 36
FRUSTUM_ROI_MAX_FRAC = 0.65


def _project_constellation_roi(
    corners_base: dict[int, np.ndarray] | None,
    cam_pose: np.ndarray | None,
    meta: dict | None,
    shape: tuple[int, ...],
    *,
    margin_m: float = FRUSTUM_MARGIN_M,
    pad_px: int = FRUSTUM_PAD_PX,
    max_area_frac: float = FRUSTUM_ROI_MAX_FRAC,
) -> tuple[set[int], tuple[int, int, int, int] | None] | None:
    """Project active 3D constellation corners into the wrist image to gate empty frames and bound the decode ROI.

    Returns `None` when camera pose or intrinsics are missing (fall back to full-frame search over all IDs).
    Otherwise returns `(expected_ids, roi_xyxy)`: empty `expected_ids` means no marker can be within `margin_m`
    of the camera frustum; `roi_xyxy` is `None` when the union ROI covers >= `max_area_frac` of the frame.
    """
    if not corners_base or cam_pose is None or not isinstance(meta, dict):
        return None
    k_raw = (meta.get("color_intrinsics") or {}).get("k")
    if k_raw is None:
        return None
    k = np.asarray(k_raw, float)
    if k.shape != (3, 3) or k[0, 0] <= 0 or k[1, 1] <= 0:
        return None
    h, w = int(shape[0]), int(shape[1])
    if h < 16 or w < 16:
        return None
    pose = np.asarray(cam_pose, float)
    rot_cb = pose[:3, :3].T
    t_b = pose[:3, 3]
    fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
    expected: set[int] = set()
    x0_all, y0_all, x1_all, y1_all = w, h, 0, 0
    for mid, pts in corners_base.items():
        pts_cam = (np.asarray(pts, float).reshape(-1, 3) - t_b) @ rot_cb.T
        z = pts_cam[:, 2]
        if float(z.max()) <= 0.015:
            continue
        z_safe = np.maximum(z, 0.03)
        u = fx * (pts_cam[:, 0] / z_safe) + cx
        v = fy * (pts_cam[:, 1] / z_safe) + cy
        z_near = float(np.maximum(z.min(), 0.05))
        rx = max(pad_px, int(np.ceil(fx * margin_m / z_near)))
        ry = max(pad_px, int(np.ceil(fy * margin_m / z_near)))
        bx0 = max(0, min(w, int(np.floor(float(u.min()))) - rx))
        by0 = max(0, min(h, int(np.floor(float(v.min()))) - ry))
        bx1 = max(0, min(w, int(np.ceil(float(u.max()))) + rx))
        by1 = max(0, min(h, int(np.ceil(float(v.max()))) + ry))
        if bx1 - bx0 < 16 or by1 - by0 < 16:
            continue
        expected.add(int(mid))
        x0_all, y0_all = min(x0_all, bx0), min(y0_all, by0)
        x1_all, y1_all = max(x1_all, bx1), max(y1_all, by1)
    if not expected:
        return set(), None
    if (x1_all - x0_all) * (y1_all - y0_all) < max_area_frac * (w * h):
        return expected, (x0_all, y0_all, x1_all, y1_all)
    return expected, None


def _detect_and_solve_constellation(
    job: dict,
    detect_ids: set[int] | None,
    roi: tuple[int, int, int, int] | None,
    decode: dict,
) -> tuple[dict, dict]:
    """Decode wrist stickers and run the worker constellation solve on the beside thread in parallel with skin gauge."""
    if detect_ids:
        kw = {"full_frame_below": 1, "stats": decode}
        if roi is not None:
            kw["roi"] = roi
        found = _detect_constellation_markers(job["bgr"], detect_ids, **kw)
    else:
        found = {}
    c_out: dict = {}
    _attach_constellation(job, found, c_out)
    _worker_constellation_solve(job, c_out)
    return found, c_out


def _attach_moving_meta(job: dict, out: dict) -> None:
    """Attach moving capture timestamp, phase, and depth-hold metadata to `_read`'s output row."""
    if job.get("utc") is None:
        return
    out.update(moving=True, utc=job["utc"])
    if "phase" in job:
        out["phase"] = job["phase"]
    if job.get("depth_holding"):
        out["_depth_holding"] = True
        out["_hold_trim_m"] = job.get("hold_trim_m")
        out["_hold_cartridge"] = job.get("hold_cartridge")
        out["_hold_attempt"] = job.get("hold_attempt")


def _submit_constellation_task(job: dict, decode: dict):
    """Submit wrist sticker decode + worker constellation solve onto `_beside_pool`, or return None."""
    ids = job.get("constellation_ids")
    if ids and job.get("bgr") is not None:
        proj = _project_constellation_roi(
            job.get("constellation_corners_base"),
            _constellation_camera_pose(job),
            job.get("meta"),
            job["bgr"].shape,
        )
        if proj is not None:
            expected_ids, roi = proj
            if not expected_ids:
                decode.update(stage="frustum_skip", crops=0, full_frame=False, full_passes=0,
                              plain_found=0, found=0, decode_ms=0.0)
                if job.get("constellation_solve"):
                    return _beside_pool().submit(_detect_and_solve_constellation, job, None, None, decode)
                return None
            return _beside_pool().submit(_detect_and_solve_constellation, job, expected_ids & set(ids), roi, decode)
        return _beside_pool().submit(_detect_and_solve_constellation, job, set(ids), None, decode)
    if job.get("constellation_solve"):
        return _beside_pool().submit(_detect_and_solve_constellation, job, None, None, decode)
    return None


def _read(job: dict) -> dict:
    t0, shown = time.perf_counter(), {}   # the fit's own cost, not the session's time; the markers read (shown)
    gauged = _gauged(job)
    out = {"accepted": False, "surface": True, "fit": False, "error": "constellation mode"}
    # The stickers are decoded and solved beside the gauge's read of the depth, each mostly outside the GIL:
    # the constellation solve depends only on the detected stickers and job spec, never on the skin gauge result.
    decode: dict = {}   # what the stickers' decode cost and how far it searched, logged with the row
    constellation_fut = _submit_constellation_task(job, decode)
    try:
        if job.get("curved") and job.get("tcp") is not None:
            _attach_hover_skin(job, gauged, out)
        elif (job.get("curved") and job.get("utc") is not None and job.get("surface") is not None
              and job.get("move_tcp") is not None):
            _attach_moving_skin(job, gauged, out)
        if getattr(gauged, "fitted_pen", False):
            out["fitted_pen"] = True
    finally:
        if constellation_fut is not None:
            found, c_out = constellation_fut.result()
            shown.update(found)
            out.update(c_out)
        if decode:
            out["decode"] = decode
    if constellation_fut is None:
        _attach_constellation(job, shown, out)
        _worker_constellation_solve(job, out)
    out["fit_s"], out["shown"] = round(time.perf_counter() - t0, 3), shown
    _attach_moving_meta(job, out)
    return out


def near_m(stack: dict) -> float:
    """page.track.near_m: weighting falloff with distance from the pen."""
    return float(((stack.get("page") or {}).get("track") or {}).get("near_m", 0.0))


TURN_MARKERS = 3    # a reading's own turn (its markers' layout on the page) is the filter's from this many markers
SKIN_POINTS = 200   # a curved reading's skin about the tip kept for the executor's skin watch
WIDE_POINTS = 4000  # ... and all it saw past the tip's 8 mm, for a stroke's ride along its path (curved.skin_along)
WIDE_KEEP_S = 120.0  # ... kept this long (the executor borrows them for page.surface.rigid.profile_keep_s)


def _gauged(job: dict):
    """The gauge's reading of a job's frame (gauge.measure: the skin under the tip of a curved page), taken at the
    first call and kept: both fits and the skin watch read the one frame, and its 150 ms was each one's again.
    When setup holds or WristGauge have already confirmed the pen on its axis (`job['pen_confirmed']`) and the
    native read misses a clear or glared nozzle, falls back once to `fitted_pen=True` (matching WristGauge.gauge)."""
    local = {"curved": True} if job.get("curved") else {}
    cached = {}

    def read():
        if "frame" not in cached:
            cal = job.get("cal")
            if job.get("ungaugeable") or not isinstance(cal, dict) or cal.get("tip_cam_m") is None:
                cached["frame"] = None
            else:
                frame = gauge.measure(job["depth"], job["bgr"], job["meta"], cal, **local)
                if frame is None and job.get("pen_confirmed"):
                    frame = gauge.measure(job["depth"], job["bgr"], job["meta"], cal, **local, fitted_pen=True)
                    read.fitted_pen = frame is not None
                cached["frame"] = frame
        return cached["frame"]

    read.fitted_pen = False
    return read


def _carry_skin(job: dict, points: np.ndarray, tcp: np.ndarray, most: int) -> np.ndarray:
    held = type("Held", (), {"patch": points[np.linspace(0, len(points) - 1, min(most, len(points))).astype(int)]})()
    return curved.untilt(job["used"], curved.hold_patch(held, job["cal"], np.asarray(job["base_from_camera"], float),
                                                        tcp, most=most), tcp[:3, 3], job.get("tilt"))


SKIN_RING_OFFSET_MAX_M = 0.022    # max median ring offset from TCP for TCP-centered plane intercept
SKIN_PLANE_SLOPE_MAX = 1.0        # max fitted residual plane slope (45 deg) for TCP-centered plane intercept
SKIN_TCP_MIN_SIGMA_M = 0.002      # min RMS spread along the narrowest principal axis for TCP plane projection
SKIN_TCP_MAX_LEVERAGE = 4.5       # max |centroid_offset · v_minor| / sigma_minor for TCP plane projection
ADVISORY_DELTA_CLEARANCE_M = 0.0020   # +2.0 mm over depth-hold clearance baseline (advisory floating tip)
ADVISORY_SKIN_GAP_UNDER_M = -0.0025   # -2.5 mm skin under fitted field (advisory under-surface mismatch)
ADVISORY_SKIN_TILT_RAD = float(np.radians(15.0))  # 15 deg residual skin tilt (advisory bad-fit signal; 5 deg below 20 deg hard stop)
ADVISORY_STREAK_FRAMES = 2        # consecutive PHASE_DRAW frames required before emitting advisory


def _restore_gap_sample(
    gap_m: float, attempt: int | None, phase: int | None, supported_gap: float | None,
) -> GapSample:
    return GapSample(gap_m, attempt=attempt, phase=phase, supported_gap=supported_gap)


class GapSample(float):
    """A moving skin-gap reading (m) carrying its originating attempt, capture phase, and optional
    qualified supported-extent median gap for protective hard-stop judgment."""

    __slots__ = ("attempt", "phase", "supported_gap")

    def __new__(
        cls,
        gap_m: float,
        *,
        attempt: int | None = None,
        phase: int | None = None,
        supported_gap: float | None = None,
    ):
        obj = super().__new__(cls, float(gap_m))
        obj.attempt = attempt
        obj.phase = phase
        obj.supported_gap = None if supported_gap is None else float(supported_gap)
        return obj

    def __reduce__(self):
        return (_restore_gap_sample, (float(self), self.attempt, self.phase, self.supported_gap))


def _tip_clearance(frame, cal: dict | None) -> float | None:
    """Wrist gauge tip clearance over the local skin in camera coordinates, or None when unavailable."""
    if frame is None or not isinstance(cal, dict) or not (hasattr(frame, "c") and hasattr(frame, "n")):
        return None
    if "tip_cam_m" not in cal or "offset_m" not in cal:
        return None
    try:
        val = float(gauge.height(frame, cal))
    except (TypeError, ValueError):
        return None
    return val if np.isfinite(val) else None


def _tcp_support_ok(dxy: np.ndarray) -> bool:
    """Require genuine 2D principal-axis support and bounded narrow-axis leverage before projecting to TCP."""
    if len(dxy) < 2 or not np.isfinite(dxy).all():
        return False
    mu = np.mean(dxy, axis=0)
    centered = dxy - mu
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    if vt.shape[0] < 2 or len(s) < 2:
        return False
    minor_span = float(np.ptp(centered @ vt[1]))
    sigma_minor = float(s[1]) / math.sqrt(len(dxy))
    if minor_span < geometry.TILT_SPAN_M or sigma_minor < SKIN_TCP_MIN_SIGMA_M:
        return False
    t_minor = abs(float(mu @ vt[1]))
    return (t_minor / sigma_minor) <= SKIN_TCP_MAX_LEVERAGE


def _tcp_centered_gap(
    h: np.ndarray,
    dxy: np.ndarray,
    slope: tuple[float, float] | None,
    gap_med: float,
    ring_offset: float,
    on_draw: bool,
    used_mask: np.ndarray | None = None,
) -> float:
    """Evaluate fitted residual plane at TCP when the slope's retained inliers are 2D-supported
    and well-conditioned during PHASE_DRAW, else fall back to ring median."""
    if slope is None or not on_draw or float(np.hypot(*slope)) > SKIN_PLANE_SLOPE_MAX:
        return gap_med
    support_dxy = dxy if used_mask is None else dxy[used_mask]
    support_offset = float(np.hypot(*np.median(support_dxy, axis=0))) if len(support_dxy) else float("inf")
    if (ring_offset <= SKIN_RING_OFFSET_MAX_M
            and support_offset <= SKIN_RING_OFFSET_MAX_M
            and _tcp_support_ok(support_dxy)):
        return float(np.median(h - (slope[0] * dxy[:, 0] + slope[1] * dxy[:, 1])))
    return gap_med


def _attach_draw_clearance(job: dict, gauged, out: dict) -> None:
    """Attach `tip_clearance_m` and `delta_clearance_m` on PHASE_DRAW moving frames when gauge height is available."""
    if job.get("phase") != Phase.PHASE_DRAW:
        return
    cal = job.get("cal")
    if not isinstance(cal, dict) or "tip_cam_m" not in cal or "offset_m" not in cal:
        return
    clearance = _tip_clearance(gauged(), cal)
    if clearance is None:
        return
    out["tip_clearance_m"] = round(clearance, 6)
    hold_clr = job.get("hold_tip_clearance_m")
    if hold_clr is not None and np.isfinite(float(hold_clr)):
        out["delta_clearance_m"] = round(clearance - float(hold_clr), 6)


def _attach_moving_skin(job: dict, gauged, out: dict) -> None:
    """Attach moving-frame skin tilt, fitted plane slope, TCP-centered height gap, diagnostics, and
    PHASE_DRAW tip clearance to `_read`'s output row."""
    details: dict = {}
    if _moving_skin is _ORIG_MOVING_SKIN:
        tilt, gap, slope = _moving_skin_fit(job, gauged, details=details)
    else:
        tilt, gap = _moving_skin(job, gauged)
        slope = None
    if tilt is not None:
        out["skin_tilt_rad"] = round(float(tilt), 5)
    if slope is not None:
        out["skin_slope"] = [round(slope[0], 5), round(slope[1], 5)]
    if gap is not None:
        out["skin_gap_m"] = round(float(gap), 6)
        out["ride_m"] = job.get("ride_m", 0.0)
        if "skin_gap_supported_m" in details:
            out["_skin_gap_supported_m"] = float(details["skin_gap_supported_m"])
    if "skin_gap_ring_med_m" in details:
        out["skin_gap_ring_med_m"] = round(float(details["skin_gap_ring_med_m"]), 6)
        out["skin_ring_offset_m"] = round(float(details["skin_ring_offset_m"]), 6)
        out["skin_in_extent_share"] = round(float(details["skin_in_extent_share"]), 4)
    if tilt is not None and "skin_tilt_supported" in details:
        out["_skin_tilt_supported"] = details["skin_tilt_supported"]   # Tracker._say's, never logged
    _attach_draw_clearance(job, gauged, out)


def _select_protective_tilt(
    xy: np.ndarray,
    h: np.ndarray,
    in_mask: np.ndarray,
    full_slope: tuple[float, float] | None,
    details: dict | None = None,
) -> tuple[float | None, tuple[float, float] | None]:
    """Retain the supported-extent tilt vote whenever it qualified (>=50 pts and >=50% in extent)
    so a flat region outside measured extent cannot dilute a protective hard-tilt stop. The qualified
    supported fit is also returned in `details` for the consecutive tilt-step comparison."""
    full_tilt = None if full_slope is None else float(np.arctan(np.hypot(full_slope[0], full_slope[1])))
    n_in = int(np.count_nonzero(in_mask))
    sup_slope = curved._fit_skin_plane(xy[in_mask], h[in_mask]) if n_in >= 50 and n_in >= 0.5 * len(xy) else None
    sup_tilt = None if sup_slope is None else float(np.arctan(np.hypot(sup_slope[0], sup_slope[1])))
    if details is not None and sup_slope is not None:
        details["skin_tilt_supported"] = (sup_tilt, (float(sup_slope[0]), float(sup_slope[1])))
    if sup_tilt is not None and (full_tilt is None or sup_tilt >= full_tilt):
        return sup_tilt, sup_slope
    return full_tilt, full_slope


def _moving_skin_fit(
    job: dict, gauged, *, details: dict | None = None
) -> tuple[float | None, float | None, tuple[float, float] | None]:
    """Out-of-plane skin tilt, TCP-centered height gap and plane slope (dh/dx, dh/dy) against job['surface']
    from a moving curved frame's full carried gauge ring via `heights_over_extrapolated`."""
    frame = gauged()
    ring = np.zeros((0, 3)) if frame is None else gauge.ring(frame)
    if len(ring) < 50:
        return None, None, None
    tcp = np.asarray(job["move_tcp"], float)
    pts = _carry_skin(job, ring, tcp, SKIN_POINTS)
    surface = job["surface"]
    if (curved.skin_tilt is not _ORIG_SKIN_TILT or curved.skin_gap is not _ORIG_SKIN_GAP
            or getattr(surface, "base", None) is None
            or (getattr(surface, "extent", None) is None and getattr(surface, "height", None) is None)):
        return curved.skin_tilt(surface, pts), curved.skin_gap(surface, pts), None
    if len(pts) < 50:
        return None, None, None
    xy = curved._local(surface.base, pts)[:, :2]
    extent = curved._support_extent(surface)
    in_mask = np.all((xy >= extent[:2]) & (xy <= extent[2:]), axis=1)
    eval_ext = getattr(surface, "heights_over_extrapolated", surface.heights_over)
    h = eval_ext(pts)
    gap_med = float(np.median(h))
    n_in = int(np.count_nonzero(in_mask))
    sup_gap = float(np.median(h[in_mask])) if n_in >= 50 else None
    full_fit = curved._fit_skin_plane_inliers(xy, h)
    full_slope, full_used = (None, None) if full_fit is None else full_fit
    tcp_xy = curved._local(surface.base, [tcp[:3, 3]])[0, :2]
    dxy = xy - tcp_xy
    ring_offset = float(np.hypot(*np.median(dxy, axis=0)))
    on_draw = job.get("phase") == Phase.PHASE_DRAW
    gap = _tcp_centered_gap(h, dxy, full_slope, gap_med, ring_offset, on_draw, used_mask=full_used)
    if details is not None:
        details["skin_gap_ring_med_m"] = gap_med
        details["skin_ring_offset_m"] = ring_offset
        details["skin_in_extent_share"] = float(n_in) / float(len(pts))
        if sup_gap is not None:
            details["skin_gap_supported_m"] = sup_gap
    tilt, slope = _select_protective_tilt(xy, h, in_mask, full_slope, details)
    return tilt, gap, slope


def _moving_skin(job: dict, gauged) -> tuple[float | None, float | None]:
    """Out-of-plane skin tilt and height gap against job['surface'] from a moving curved frame's already-computed
    gauge ring, sharing one `heights_over` evaluation."""
    details: dict = {}
    tilt, gap, _ = _moving_skin_fit(job, gauged, details=details)
    if gap is not None and "skin_gap_supported_m" in details:
        gap = GapSample(gap, supported_gap=details["skin_gap_supported_m"])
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
    except Exception:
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


def views(ex, roles, cal: dict | None, *, session_frame=None) -> list[dict]:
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
            own = _carried(ex, cal, frames[role], role, session_frame)
        tip_cam = np.asarray(own["tip_cam_m"], float) if isinstance(own, dict) and "tip_cam_m" in own else None
        out.append({"role": role, "serial": mounted[role]["serial"], "frame": frames[role], "cal": own,
                    "tip_cam": tip_cam})
    return out


def _carried(ex, cal: dict | None, frame: str, role: str, session_frame=None) -> dict:
    """The session camera's gauge calibration in the frame of the camera at `frame`: its points and directions
    carried through the URDF's two fixed frames on the wrist, or a minimal URDF-pose fallback if `cal` is absent."""
    if not isinstance(cal, dict) or not all(k in cal for k in ("tip_cam_m", "cone_end_cam_m")):
        return {"source": f"URDF pose for {role} (no wrist gauge calibration)"}
    q_raw = getattr(ex.io, "q", None)
    q = ex.io.measured() if q_raw is None else np.asarray(q_raw, float).copy()
    view_from_cam = np.linalg.inv(ex.kin.frame(q, frame)) @ ex.kin.frame(q, session_frame or ins.camera_frame(ex.arm))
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
    skin_gap_m: float | None = None   # wrist-gauge height delta from fitted surface (constellation bare-skin presence)
    skin_gap_supported_m: float | None = None   # its qualified in-extent median: both must vouch for bare skin
    vouched: bool = True   # the overhead vouched for it (Tracker._vouched): the filter's


class _LiftDeadline:
    """Remember whether this fit completed in time, even if the next motion poll is after the deadline."""

    def __init__(self, fit, clock, until: float):
        self.until = until
        # Clock-driven readers publish their scheduled completion. A worker future notifies us on completion.
        self.met = getattr(fit, "ready_s", np.inf) <= until
        if notify := getattr(fit, "add_done_callback", None):
            def completed(_):
                self.met = clock.now() <= until
            notify(completed)


class Tracker:
    """One draw goal's wrist-camera tracking. `start` returns None when tracking is off or cannot run."""

    readings: ReadingLog | None = None
    skin: np.ndarray | None = None
    hover_print_gap: tuple[str, float] | None = None
    hover_frames = 1
    lift_reading = True   # page.track.lift_reading: a fresh frame at each stroke's lifted end (after_lift)
    skip_gauge_seed = False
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
    _attempt: int = 0
    _depth_attempt: int | None = None
    _grab_attempt: dict | None = None
    _grab_ctx: dict | None = None
    _pending_attempt: dict | None = None
    _gap_attempts: dict | None = None
    _depth_ctx: dict | None = None
    _depth_read_phase: int | None = None
    _sent_by_start: dict | None = None
    _hold_clearances: list | None = None
    _advisory_streak: dict | None = None
    _advisory_said: set | None = None
    _grabber, _grabs, drawing, drawing_tilt, drawing_gap = None, (), None, None, None   # frames while a stroke draws (page.track.stroke_s)
    drawing_tilt_step, _tilt_prev = None, None
    # One supplemental RGB-D gauge reading at a time, with a separate fit worker and no sticker decode.
    _depth_reader, _depth_grab, _depth_read, _depth_at = None, None, None, -np.inf
    constellation_oop_tilt: tuple[float, float, str] | None = None
    _depth_gaps = None
    _depth_deadline: _LiftDeadline | None = None   # set on the first lift poll
    _depth_owner = None   # stroke attempt and ride that requested the supplemental frame
    _retired_grabber = None   # stopped scheduling after a full-read failure, still joined at close
    _session_role, _camera_frame, _camera_turn = "", None, None
    _viewing = False   # at_hover is logging the views it took: the frames whose print is a hover's (_keep_print)
    last_hover_markers: int | None = None
    tracker_modes = {"wrist_tags": "fused", "overhead_tags": "fused", "constellation": "fused"}
    RELATIVE_TRACKERS = ("skin_dense", "tattoo_ink_dense", "skin_sift")
    constellation: ConstellationTracker | None = None
    _constellation_t0: float = 0.0
    _last_warp = None
    _owns_pool: bool = True
    _owns_depth_reader: bool = True

    def __init__(self, ex, cam, pool, cal, cfg, centre=(0.0, 0.0), *, owns_pool: bool = True):
        self.ex, self.cam, self.pool, self.cal = ex, cam, pool, cal
        self._evidence = depth_evidence.attach(ex)
        self._owns_pool = bool(owns_pool)
        self.ungaugeable = bool(hasattr(ex, "_ungaugeable") and ex._ungaugeable())
        self.tip_cam = (np.asarray(cal["tip_cam_m"], float)
                        if isinstance(cal, dict) and cal.get("tip_cam_m") is not None else None)
        port = getattr(ex, "wrist_port", None)
        surface = curved.config(ex.stack) if ex._curved() else None
        if hasattr(ex, "arm"):
            self._session_role = getattr(port, "session_role", None) or ins.session_role()
            self._camera_frame = ins.camera_frame(ex.arm, role=self._session_role)
            if surface is not None:
                self._camera_turn = curved.load_turn(ex.arm, role=self._session_role) if port is None else port.turn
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
        has_constellation = bool(cfg.get("constellation_ref") or getattr(ex, "_constellation_ref", None))
        pose_active = (self.tracker_modes.get("wrist_tags", "off") != "off"
                       or (has_constellation and self.tracker_modes.get("constellation", "shadow") != "off"))
        self.views = self._views(self._view_roles(ex, cfg, has_constellation)) if pose_active else []
        self._draw_views = self._fallback_views(ex, cfg) if pose_active else []
        self._fallback_req = None
        self._fallback_announced = {}
        self._grab_meta, self._pending_meta = {}, {}
        self._attempt, self._depth_attempt = 0, None
        self._grab_attempt, self._grab_ctx, self._pending_attempt, self._gap_attempts = {}, {}, {}, {}
        self._depth_ctx, self._depth_read_phase = None, None
        self._sent_by_start = {}
        self._hold_clearances = []
        self._advisory_streak, self._advisory_said = {}, set()
        self.field = PageFilter(centre, cameras=1 + len(self.views), stroke_stop_m=float(cfg.get("stop_m", 0.0)),
                                **{k: float(v) for k, v in (cfg.get("filter") or {}).items()})
        self._fed = ex.overhead_at   # the overhead's readings fed to the filter up to this
        self.stroke_s = float(cfg.get("stroke_s", 0.0)) if self.correcting else 0.0
        raw_lift = cfg.get("lift_reading", True)
        if isinstance(raw_lift, str):
            if raw_lift not in ("always", "adaptive", "never"):
                raise ValueError(f"page.track.lift_reading must be bool or always|adaptive|never; got {raw_lift!r}")
            self.lift_reading = raw_lift
        else:
            self.lift_reading = bool(raw_lift)
        self._drawn_end = {}
        self.skip_gauge_seed = bool(cfg.get("skip_gauge_seed", False))
        self._grabber = (ThreadPoolExecutor(1) if port is None else port.grabber()) if self.stroke_s > 0 else None
        if self._grabber is not None and surface and not self.ungaugeable:
            self._depth_reader, self._owns_depth_reader = self._open_depth_reader(port, ex)
        else:
            self._depth_reader, self._owns_depth_reader = None, True
        self._grabs, self._grabbed, self._count = [], -np.inf, itertools.count(1)
        self._approach_grab = self._approach_skin = None
        self._approach_at = -np.inf
        self.drawing, self.drawing_tilt, self.drawing_gap = {}, {}, {}
        self.drawing_tilt_step, self._tilt_prev = {}, {}
        self.constellation_oop_tilt = None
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
            self.set_constellation(
                ex._constellation_ref,
                profile=getattr(ex, "_constellation_profile", None) or "scalp_rigid",
            )
        (ex.run_dir / "track").mkdir(exist_ok=True)
        writes = getattr(ex, "_writes", None)
        self._solve_log = constellation_record.Recorder(ex.run_dir, None if writes is None else writes.submit)

    def _view_roles(self, ex, cfg: dict, has_constellation: bool):
        roles = cfg.get("cameras") or ()
        if roles or not (self.ungaugeable and has_constellation):
            return roles
        return ((getattr(ex, "stack", None) or {}).get("page") or {}).get("locate", {}).get("cameras") or ()

    def _views(self, roles) -> list[dict]:   # the filter's (page.track.cameras)
        return views(self.ex, roles, self.cal, session_frame=self._camera_frame)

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
        page = (getattr(ex, "stack", None) or {}).get("page") or {}
        if page.get("source") == "fixed":
            return False
        if hasattr(ex, "_is_constellation_active"):
            return bool(ex._is_constellation_active())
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
        base_modes = (
            {"constellation": "fused"}
            if Tracker._constellation_page_active(ex)
            else {"wrist_tags": "fused", "overhead_tags": "fused", "constellation": "fused"}
        )
        if not hasattr(ex, "repo"):
            resolved = {**{name: explicit.get(name, default) for name, default in base_modes.items()}, **explicit}
            return None, "default", Tracker._apply_constellation_mode(resolved, ex, explicit)
        try:
            from tatbot_bridge import capture
            capture._lib(Path(ex.repo))
            import tracker_catalogue as catalogue

            from tatbot_session import config as session_config

            surface, site = _page_context(ex.run_dir)
            contact = "hover" if getattr(getattr(ex, "pen", None), "mode", None) == "hover" else "ink"
            tool_id = getattr(ex, "tool_id", None)
            tool = None
            if tool_id:
                try:
                    tool = session_config.tool_datasheet(Path(ex.repo), tool_id).kind or None
                except Exception:
                    tool = None
            context = catalogue.Context(surface=surface, site=site, contact=contact, tool=tool)
            modes, rule = catalogue.load_profiles(simulator=getattr(ex.sensing, "wrist", None) == "sim").resolve(context)
            resolved = {name: explicit.get(name, modes.get(name, base_modes[name])) for name in base_modes}
            for k, v in explicit.items():
                resolved.setdefault(k, v)
            return ({"surface": surface, "site": site, "contact": contact, "tool": tool},
                    rule.name, Tracker._apply_constellation_mode(resolved, ex, explicit))
        except Exception as error:
            ex.event(Event.KIND_PAGE, f"track: context profile fallback to default ({error})")
            resolved = {**{name: explicit.get(name, default) for name, default in base_modes.items()}, **explicit}
            return None, "default", Tracker._apply_constellation_mode(resolved, ex, explicit)

    @staticmethod
    def _acquire_pool(ex, port):
        """Return `(pool, owns_pool)`: borrow `ex.track_pool()` when available so workers stay warm across goals."""
        if port is not None:
            return port.readers(ex), True
        if hasattr(ex, "track_pool"):
            return ex.track_pool(), False
        return frame_slots.FramePool(ProcessPoolExecutor(
            3, mp_context=multiprocessing.get_context("spawn"))), True

    @classmethod
    def _resolve_start_cal(cls, ex, port, path: Path, cfg: dict) -> tuple[dict | None, bool]:
        """Resolve wrist camera calibration, falling back to hand-eye/URDF for ungaugeable tools on constellations."""
        ungaugeable = bool(hasattr(ex, "_ungaugeable") and ex._ungaugeable())
        raw = port.calibration(ex.arm) if port is not None else json.loads(path.read_text()) if path.exists() else None
        if not ungaugeable:
            return raw, False
        constellation_on = (cls._constellation_page_active(ex)
                            and bool(cfg.get("constellation_ref") or getattr(ex, "_constellation_ref", None)))
        if not constellation_on:
            return None, True
        cal = hand_eye_only_cal(raw) or {"source": "URDF pose (peripheral constellation stickers)"}
        return cal, True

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
        cal, ungaugeable = cls._resolve_start_cal(ex, port, path, cfg)
        if cal is None:
            ex.event(Event.KIND_ERROR, "track: no wrist gauge calibration; not tracking")
            return None
        ex._settle()   # the holds' frames written: the seed reads them
        try:
            cam = ins.tracking_camera(ex)
        except RuntimeError as error:
            ex.event(Event.KIND_ERROR, f"track: wrist camera: {error}; not tracking")
            return None
        pool, owns_pool = cls._acquire_pool(ex, port)
        tracker = None
        try:
            tracker = cls(ex, cam, pool, cal, cfg, centre, owns_pool=owns_pool)
            tracker.readings = ReadingLog.start(ex, path, tracker.views)
            subject = "peripheral constellation stickers" if ungaugeable else "the pen tip on the print"
            ex.event(Event.KIND_PAGE, f"track: {subject} after every lift" +
                     (", each stroke corrected by it" if tracker.correcting else " (logged, no correction)"))
            for view in tracker.views:
                ex.event(Event.KIND_PAGE, f"track: {view['role']} read beside it, for the filter "
                         f"({view['cal'].get('source', 'its own calibration')})")
            if tracker.correcting:
                tracker._seed(since)
            if not ungaugeable and (not ex._curved() or (getattr(ex, "page_record", None) or {}).get("gauge")):
                tracker._announce_fallbacks()
        except BaseException:   # the D405 and the worker freed now, for the next goal, not by the garbage collector
            cam.close()
            if owns_pool:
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

    def _constellation_active(self) -> bool:
        """True when a constellation tracker is attached and its mode is not off."""
        return (getattr(self, "constellation", None) is not None
                and (getattr(self, "tracker_modes", None) or {}).get("constellation", "shadow") != "off")

    def _wrist_pose_active(self) -> bool:
        """True when wrist_tags or an attached constellation tracker is active (fused or shadow)."""
        modes = getattr(self, "tracker_modes", None) or {}
        return modes.get("wrist_tags", "off") != "off" or self._constellation_active()

    def _seed(self, since: float, alone=()) -> None:
        if not self._wrist_pose_active():
            return
        import cv2

        skip_gauge = getattr(self, "ungaugeable", False) or (
            self.constellation is not None and bool(self.skip_gauge_seed)
        )
        submitted = False
        if not skip_gauge:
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

    # A constellation reading's solve leans on the overhead's view of the stickers as well as the wrist's. On the
    # silicone scalp (ros-draw run aff2, 2026-12-17), its stickers in a row on one flank, the arm hid all but one or
    # none of them from the overhead over a quarter of the crown, and there the wrist alone read the print 4 to 7 mm
    # off, the same on both loops of a spiral: its error goes with its pose. Readings the overhead held by two or more
    # stickers stood within 2.3 mm of the run's median, those it held by fewer reached 7.4. Four such readings agreed,
    # the filter opened to a move that the overhead's own view of the stickers (still to 0.2 mm) did not show, and the
    # next stroke was planned 7 mm off. A reading the overhead held by fewer than OVERHEAD_VOUCH_MARKERS of the
    # reference's stickers, within OVERHEAD_VOUCH_S of one it held by that many, is left out of the filter; replayed,
    # the run's strokes kept their corrections within 1.2 mm of each other and the forearm's runs of the day moved
    # 0.16 mm at most. A longer gap is the overhead blind (ink, the light), and the wrist alone counts again.
    OVERHEAD_VOUCH_MARKERS, OVERHEAD_VOUCH_S = 2, 10.0
    _overhead_vouched_at: float | None = None   # the newest reading it vouched for

    def _vouched(self, t: float, row: dict) -> bool:
        """Whether the filter takes a reading the overhead held by row["overhead_markers"] of the constellation's
        stickers (none recorded: a reading of the print's own markers, as before)."""
        held = row.get("overhead_markers")
        if held is None:
            return True
        if held >= self.OVERHEAD_VOUCH_MARKERS:
            self._overhead_vouched_at = t
            return True
        return self._overhead_vouched_at is None or t - self._overhead_vouched_at > self.OVERHEAD_VOUCH_S

    def _kept_out(self, name: str, end, row: dict, resid, t: float, watch_only: bool) -> str | None:
        """Why the filter does not take an accepted reading, for its line, its row marked: a set-up's hold read apart
        from the others (_seed_apart), or one the overhead did not vouch for (_vouched); None for one it takes."""
        if self._seed_apart(name, end, row, resid):
            return " (apart from the set-up's other holds: left out of the filter)"
        if watch_only or self._vouched(t, row):
            return None
        row.update(residual_m=resid.tolist(), field="unvouched")
        return f" (the overhead held {row['overhead_markers']} of the stickers: left out of the filter)"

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
        self._attempt = getattr(self, "_attempt", 0) + 1
        Tracker._drop_depth(self)   # stand-in trackers borrow these resets
        self._fallback_req = None
        self._fallback_announced = {}
        self.skin, self.wide, self.drawing_tilt, self.hover_print_gap = None, [], {}, None
        self.last_hover_markers = None
        self.drawing_tilt_step, self._tilt_prev = {}, {}
        self._advisory_streak, self._advisory_said = {}, set()
        self.constellation_oop_tilt = None
        self.drawing, self._drawn_end = {}, {}
        self.ends, self.print_held, self.printed, self._stroke_print = [], [], [], {}
        self._retire_far()

    def followed(self) -> None:
        """The page followed the sheet where the filter has it (ArmExecutor._follow_filter), a move a stroke stops
        for: what was read in the arm base before (the skin about the tip and along the strokes, the holds' print,
        the stroke ends, the stencil watch's) stood on the sheet's old place. The filter keeps its sheet: the page's
        follows are in its model."""
        self.drain(wait=True)
        Tracker._drop_depth(self)   # stand-in trackers borrow these resets
        self._fallback_req = None
        self.skin, self.wide, self.ends, self.print_held, self.printed, self._stroke_print = None, [], [], [], [], {}
        self.drawing_tilt_step, self._tilt_prev = {}, {}
        self._advisory_streak, self._advisory_said = {}, set()
        self.constellation_oop_tilt = None
        self.hover_print_gap = None
        self.last_hover_markers = None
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
        Tracker._drop_depth(self)   # stand-in trackers borrow these resets
        self._fallback_req = None
        self.skin, self.wide, self.ends, self.print_held, self.printed, self._stroke_print = None, [], [], [], [], {}
        self.drawing_tilt_step, self._tilt_prev = {}, {}
        self._advisory_streak, self._advisory_said = {}, set()
        self.constellation_oop_tilt = None
        self.hover_print_gap = None
        self.last_hover_markers = None
        self._clear_watch()
        self._fed = self.ex.clock.now()

    def start_stroke(self, op_id: str) -> None:
        """Begin a new attempt, including a retry of the same operation ID."""
        self._attempt = getattr(self, "_attempt", 0) + 1
        self._drop_depth()
        self._depth_owner = (op_id, getattr(self.ex, "_ride", None))
        self._depth_attempt = self._attempt
        if self._tilt_prev is not None:
            self._tilt_prev.pop(op_id, None)
        if getattr(self.ex, "depth_holding", False):
            self._hold_clearances = []

    def _record_goal_sent(self, start_s: float | None, sent, *, end_s: float | None = None) -> None:
        """Remember the latest trajectory (with its append-only Trim history) and optional effective end
        cutoff (on the originating goal's session clock) for a goal's start_s."""
        if start_s is None or sent is None:
            return
        table = getattr(self, "_sent_by_start", None)
        if table is None:
            table = {}
            self._sent_by_start = table
        ends = getattr(self, "_goal_end_by_start", None)
        if ends is None:
            ends = {}
            self._goal_end_by_start = ends
        key = float(start_s)
        table.pop(key, None)
        table[key] = sent
        if end_s is not None and np.isfinite(float(end_s)):
            prev_end = ends.get(key)
            ends[key] = float(end_s) if prev_end is None else min(prev_end, float(end_s))
        while len(table) > 8:
            old = next(iter(table))
            table.pop(old)
            ends.pop(old, None)

    def _mark_goal_ended(self, start_s: float | None, end_s: float | None) -> None:
        """Record a monotonic earliest effective end cutoff on the session clock for `start_s`."""
        if start_s is None or end_s is None or not np.isfinite(float(end_s)):
            return
        ends = getattr(self, "_goal_end_by_start", None)
        if ends is None:
            ends = {}
            self._goal_end_by_start = ends
        key = float(start_s)
        prev_end = ends.get(key)
        ends[key] = float(end_s) if prev_end is None else min(prev_end, float(end_s))

    def _sync_active_goal(self) -> None:
        io = getattr(self.ex, "io", None)
        cur_start = getattr(io, "active_start_s", None)
        cur_sent = getattr(io, "active", None)
        prev_start = getattr(self, "_last_active_start_s", None)
        if prev_start is not None:
            if cur_start is not None and float(cur_start) != float(prev_start):
                if float(cur_start) >= float(prev_start):
                    self._mark_goal_ended(prev_start, float(cur_start))
            elif cur_start is None or cur_sent is None:
                clock = getattr(self.ex, "clock", None)
                if clock is not None and hasattr(clock, "now"):
                    self._mark_goal_ended(prev_start, float(clock.now()))
        if cur_start is not None and cur_sent is not None:
            self._record_goal_sent(cur_start, cur_sent)
            self._last_active_start_s = float(cur_start)
        else:
            self._last_active_start_s = None

    def _lookup_goal_sent(self, start_s: float | None, fallback):
        self._sync_active_goal()
        if (start_s is not None and (table := getattr(self, "_sent_by_start", None))
                and (found := table.get(float(start_s))) is not None):
            return found
        return fallback

    def _lookup_goal_end(self, start_s: float | None) -> float | None:
        self._sync_active_goal()
        if start_s is None:
            return None
        ends = getattr(self, "_goal_end_by_start", None)
        return None if ends is None else ends.get(float(start_s))

    def _command_delay_s(self) -> float:
        ex = getattr(self, "ex", None)
        safety = ((getattr(ex, "stack", None) or {}).get("safety") or {})
        if safety.get("command_delay_s") is not None:
            return float(safety["command_delay_s"])
        arm_model = getattr(getattr(ex, "kin", None), "arm_model", None)
        return float(getattr(arm_model, "command_delay_s", 0.0) or 0.0)

    def _make_capture_ctx(self, plan_at, *, attempt: int | None = None) -> dict:
        """Bind originating goal timing and depth-hold attribution when queuing a moving capture."""
        self._sync_active_goal()
        io = getattr(self.ex, "io", None)
        holding = bool(getattr(self.ex, "depth_holding", False))
        res = getattr(self.ex, "resource", None) if holding else None
        cart = cartridge(res) if res is not None else None
        att = getattr(self, "_attempt", 0) if attempt is None else attempt
        return {
            "plan_at": plan_at,
            "sent": getattr(io, "active", None),
            "start_s": getattr(io, "active_start_s", None),
            "delay": self._command_delay_s(),
            "depth_holding": holding,
            "hold_cartridge": cart,
            "hold_attempt": att,
        }

    def take_hold_clearance(
        self,
        trim_m: float | None,
        *,
        cartridge_id: str | None,
        attempt: int | None,
    ) -> float | None:
        """Median `tip_clearance_m` from eligible depth-hold frames matching `(cartridge_id, attempt, trim_m)`."""
        if (trim_m is None or not np.isfinite(float(trim_m))
                or cartridge_id is None or attempt is None):
            return None
        samples = list(getattr(self, "_hold_clearances", None) or ())
        if not samples:
            return None
        near = [
            float(clr) for cart, att, tr, clr in samples
            if tr is not None and np.isfinite(float(tr))
            and cart == cartridge_id
            and att == attempt
            and abs(float(tr) - float(trim_m)) <= 0.00015
        ]
        return float(np.median(near)) if near else None

    def end_hold(self, op_id: str, wait: bool = False, judge=None) -> str | None:
        """Poll a dry hold's last readings with power off. Keep its history across the lift so the waited
        judgment sees the entire attempt. Only then retire the readings that could vouch for a later stroke."""
        if wait:
            try:
                self._take(wait=True)
            except Exception as error:
                self.ex.event(Event.KIND_ERROR, f"track: the depth hold at {op_id}: {error}", op_id)
        try:
            self.drain(wait=wait)
        except Exception as error:
            self.ex.event(Event.KIND_ERROR, f"track: the depth hold at {op_id}: {error}", op_id)
        if getattr(self, "_depth_read", None) is not None:
            try:
                self._depth_gap_read(wait=wait)
            except Exception as error:
                self._depth_failed(op_id, error)
        if not wait:
            return judge() if judge is not None else None
        Tracker._cancel_depth(self)
        self._fallback_req = None
        try:
            return judge() if judge is not None else None
        finally:
            tilt = (self.drawing_tilt or {}).get(op_id)
            for kept in (self.drawing, self._drawn_end, self._tilt_prev):
                if kept:
                    kept.pop(op_id, None)
            if tilt is not None and tilt[1] <= self.ex.SKIN_TILT_RAD:
                self.drawing_tilt.pop(op_id, None)

    def _tag_attempt(self, attr: str, future, attempt: int | None = None) -> None:
        table = getattr(self, attr, None)
        if table is None:
            table = {}
            setattr(self, attr, table)
        table[id(future)] = getattr(self, "_attempt", 0) if attempt is None else attempt

    @staticmethod
    def _resolve_goal_phase(
        sent, start_s: float | None, delay: float, captured_at: float, *, end_s: float | None = None,
    ) -> int | None:
        """Resolve trajectory phase at `captured_at` using the arm's command delay; None outside the goal interval
        or after an early cutoff `end_s`."""
        if (sent is None or start_s is None
                or not hasattr(sent, "t") or not hasattr(sent, "phase")
                or not len(sent.t) or len(sent.phase) != len(sent.t)):
            return None
        if end_s is not None and float(captured_at) > float(end_s):
            return None
        elapsed = float(captured_at) - float(start_s) - float(delay)
        if not (float(sent.t[0]) <= elapsed <= float(sent.t[-1])):
            return None
        knot = max(int(np.searchsorted(sent.t, elapsed, side="right")) - 1, 0)
        return int(sent.phase[knot])

    @staticmethod
    def _resolve_goal_trim(
        sent, start_s: float | None, delay: float, captured_at: float, *, end_s: float | None = None,
    ) -> float | None:
        """Sample the applied effective trim (m) on `sent` at `captured_at`; None outside the goal interval
        or after an early cutoff `end_s`."""
        if sent is None or start_s is None or not hasattr(sent, "t") or not len(sent.t):
            return None
        if end_s is not None and float(captured_at) > float(end_s):
            return None
        elapsed = float(captured_at) - float(start_s) - float(delay)
        if not (float(sent.t[0]) <= elapsed <= float(sent.t[-1])):
            return None
        info = getattr(sent, "info", None) or {}
        trim_obj = info.get("trim")
        if trim_obj is None or not hasattr(trim_obj, "value"):
            return None
        val = float(trim_obj.value(elapsed))
        if "preview_base_trim_m" in info:
            val += float(info["preview_base_trim_m"])
        return val if np.isfinite(val) else None

    def _capture_phase(self, end, captured_at: float, ctx: dict | None = None) -> int | None:
        """Resolve trajectory phase at `captured_at` from flying `end` callable or originating goal snapshot."""
        plan_at = ctx["plan_at"] if ctx is not None else end
        io = getattr(self.ex, "io", None)
        start_s = ctx["start_s"] if ctx is not None else getattr(io, "active_start_s", None)
        end_s = self._lookup_goal_end(start_s)
        if end_s is not None and float(captured_at) > float(end_s):
            return None
        if callable(plan_at):
            return plan_at(captured_at)[0]
        if ctx is not None:
            sent = self._lookup_goal_sent(ctx["start_s"], ctx["sent"])
            return self._resolve_goal_phase(sent, ctx["start_s"], ctx["delay"], captured_at, end_s=end_s)
        return self._resolve_goal_phase(
            getattr(io, "active", None), start_s, self._command_delay_s(), captured_at, end_s=end_s,
        )

    def _attach_moving_job_context(self, job: dict, end, q, at, capture, view, op_id: str,
                                   capture_ctx: dict | None = None) -> None:
        """Attach capture phase, depth-hold clearance baseline, bound depth-hold metadata, and evidence recorder."""
        ctx = self._make_capture_ctx(end) if capture_ctx is None else capture_ctx
        job["phase"] = self._capture_phase(end, at[0], ctx)
        hold_clr = getattr(self.ex, "hold_tip_clearance_m", None)
        if hold_clr is not None and np.isfinite(float(hold_clr)):
            job["hold_tip_clearance_m"] = float(hold_clr)
        if ctx["depth_holding"]:
            sent = self._lookup_goal_sent(ctx["start_s"], ctx["sent"])
            end_s = self._lookup_goal_end(ctx["start_s"])
            job["depth_holding"] = True
            job["hold_trim_m"] = self._resolve_goal_trim(sent, ctx["start_s"], ctx["delay"], at[0], end_s=end_s)
            job["hold_cartridge"] = ctx["hold_cartridge"]
            job["hold_attempt"] = ctx["hold_attempt"]
        if recorder := getattr(self, "_evidence", None):
            recorder.observe(job, q, at, capture, view["role"] if view else self._session_role, op_id, "moving")

    def _submit(self, name, end, bgr, depth, meta, q, keep=True, op_id="", stamp_ns=None, camera: int = 0,
                shown=None, at=None, capture=None, fallback=None, ride_m=0.0, attempt: int | None = None,
                capture_ctx: dict | None = None) -> None:
        """A frame into the workers: by the session camera, or by the further view `camera` (1, ...: self.views), whose
        open camera `shown` publishes the markers read in it, as self.cam does the session camera's; `at`, a frame
        taken while the stroke drew: (its clock time, its utc), its skin not read."""
        used = self.ex.used()
        view = fallback[0] if fallback is not None else (self.views[camera - 1] if camera else None)
        page, moving = self.ex.stack["page"], at is not None
        fk_q = self.ex.kin.fk(q)
        surface = (self.ex.setup_surface()
                   if (moving or self.constellation is not None) and hasattr(self.ex, "setup_surface")
                   else self.ex.surface())
        job = {"bgr": bgr, "depth": depth, "meta": meta, "q": q, "used": used,
               "tip_cam": view["tip_cam"] if view else self.tip_cam, "cal": view["cal"] if view else self.cal,
               "page": {"size_m": page["size_m"], "clear_m": page["clear_m"]},
               "curved": self.ex._curved(), "surface": surface, "ride_m": ride_m,
               "overhead": self._overhead(used), "seed": end is None, "near_m": near_m(self.ex.stack),
               "base_from_camera": self._camera(q) if view is None else self.ex.kin.frame(q, view["frame"]),
               "tcp": None if moving else fk_q,
               "move_tcp": fk_q if moving and view is None else None,
               "fk_tcp": fk_q,
               "tilt": self.ex.skin_tilt(), "utc": at[1] if moving else None,
               "pen_confirmed": False if getattr(self, "ungaugeable", False) else gauge.pen_confirmed(self.ex),
               "ungaugeable": getattr(self, "ungaugeable", False),
               "png": str(self.ex.run_dir / "track" / f"{name}.png") if keep else None,
               "npz": str(self.ex.run_dir / "track" / f"{name}.npz")}
        if moving:
            self._attach_moving_job_context(job, end, q, at, capture, view, op_id, capture_ctx=capture_ctx)
        if view is not None:
            job["camera_role"] = view["role"]
        self._attach_mount_pose(job, q)
        if self._constellation_active():
            active_ids = self.constellation.active_marker_ids()
            job["constellation_ids"] = set(active_ids)
            job["read_turn_cam"] = self._fitted_read_turn(job, fk_q)
            ref = getattr(self.constellation, "reference", None)
            if ref is not None and getattr(ref, "corners_base", None):
                rot, trans = self.constellation._last_rot, self.constellation._last_trans
                job["constellation_corners_base"] = {
                    int(m): np.asarray(ref.corners_base[m], float) @ rot.T + trans
                    for m in active_ids if m in ref.corners_base
                }
            if spec := self._constellation_solve_spec(view["role"] if view else self._session_role):
                job["constellation_solve"] = spec
        tcp = self.tcp_on_print(used, fk_q, job["surface"])   # print mm, as the tip's
        follow = self.ex._followed()   # the page the frame was taken on
        job['pose_observed_t_s'] = at[0] if moving else None
        timing.measurement(self, job, capture, camera, name, op_id)
        future = self.pool.submit(_measure, job)
        if fallback is not None:
            if self._pending_meta is None:
                self._pending_meta = {}
            self._pending_meta[future] = fallback
        if moving:
            self._tag_attempt("_pending_attempt", future, attempt)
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

    def _fitted_read_turn(self, job, tcp):
        """Express the surface fit's page-axis tilt in optical axes at a setup hold, then carry it with the wrist."""
        if (self._camera_turn is not None or job.get("camera_role") or not job["curved"]
                or not np.any(job["tilt"]) or curved.mount_from_camera(job["cal"]) is not None):
            return None
        return self.ex.skin_camera_turn(job["tilt"], tcp, job["base_from_camera"])

    def _attach_mount_pose(self, job: dict, q) -> None:
        """Record `base_from_mount` on a job when `cal` carries a valid hand-eye `mount_from_camera`."""
        if curved.mount_from_camera(job["cal"]) is not None:
            mount = curved.tool_mount_pose(self.ex.kin, getattr(self.ex, "arm", ""), q)
            if mount is not None:
                job["base_from_mount"] = mount
                if job["cal"].get("independent_hand_eye") and (
                        job.get("camera_role") or job.get("ungaugeable")):
                    job["base_from_camera"] = mount @ curved.mount_from_camera(job["cal"])

    def _camera(self, q) -> np.ndarray:
        """The wrist camera's pose at q: explicit calibrated `wrist-turn` over CAD when present, else calibrated
        hand-eye `cal['mount_from_camera']` via `<arm>/tool_mount` FK when valid, else the CAD pose."""
        if self._camera_turn is not None and self.tip_cam is not None:
            pose = self.ex.kin.frame(q, self._camera_frame)
            return curved.camera_pose(pose, self.tip_cam, self._camera_turn)
        he_pose = curved.hand_eye_camera_pose(self.ex.kin, getattr(self.ex, "arm", ""), q, self.cal)
        if he_pose is not None:
            return he_pose
        return self.ex.kin.frame(q, self._camera_frame)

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

    def _lift_mode(self) -> str:
        """Normalized lift_reading mode: 'always', 'adaptive', or 'never'."""
        val = self.lift_reading
        if isinstance(val, str):
            return val
        return "always" if val else "never"

    def _drain_with_lift_capture(self):
        """Drain in-stroke worker fits; in 'always' mode overlap fresh lifted-frame capture on _grabber."""
        need_frame = self._wrist_pose_active() or self.ex._curved()
        grab_fut = (self._grabber.submit(self._capture_still)
                    if need_frame and self._lift_mode() == "always" and self._grabber is not None
                    and "_grab" not in self.__dict__
                    else None)
        try:
            self.drain(wait=self._grabber is not None)
        except Exception:
            if grab_fut is not None:
                with contextlib.suppress(Exception):
                    grab_fut.result()
            raise
        return grab_fut

    def _finish_lift_reading(self, op: dict, lift_xy, grab_fut) -> None:
        """Record the stroke end from an in-stroke reading ('never' or 'adaptive' with an accepted reading)
        or capture/submit a fresh stationary frame at the lifted end."""
        mode = self._lift_mode()
        drawn_off = (self._drawn_end or {}).pop(op["id"], None)
        if mode == "never" or (mode == "adaptive" and drawn_off is not None):
            if drawn_off is not None:
                self.ends = [*self.ends[-8:], (op["id"], drawn_off)]
            return
        if not self._wrist_pose_active() and not self.ex._curved():
            return
        if lift_xy is None:
            lift_xy = op["points_m"][-1 if not op.get("closed") else 0]
        if grab_fut is not None:
            self._submit_still(op["id"], op["id"], np.asarray(lift_xy, float), grab_fut.result())
        else:
            self._grab(op["id"], op["id"], np.asarray(lift_xy, float))

    def after_chained_lift(self, op: dict) -> None:
        """Non-blocking wrap-up when a stroke handed off seamlessly into the next stroke via fly-to-fly chaining:
        logs in-stroke readings and records the accepted in-stroke end offset without pausing for a stationary grab."""
        self._fallback_req = None
        if self.drawing_tilt and (reading := self.drawing_tilt.get(op["id"])) is not None and reading[1] <= self.ex.SKIN_TILT_RAD:
            self.drawing_tilt.pop(op["id"], None)
        if self._tilt_prev is not None:
            self._tilt_prev.pop(op["id"], None)
        if self.drawing and (reads := self.drawing.pop(op["id"], [])):
            reads = [read for read in reads if read.on_line]
            line = geometry.stroke_points(op)
            off = [off_line(line, read.tip_xy) for read in reads if read.accepted]
            if off and getattr(self.ex, "_is_constellation_active", lambda: False)():
                self.ex._wrist_led = max(float(getattr(self.ex, "_wrist_led", -np.inf)),
                                         float(self.ex.clock.now()))
            self.ex.event(Event.KIND_PAGE, f"track {op['id']}: {len(reads)} readings while it drew, {len(off)} taken"
                          + (f", the tip {np.median(off) * 1e3:.2f} mm off the plan's line (median)" if off else "")
                          + _left_out(reads), op["id"])
        if (off := (self._drawn_end or {}).pop(op["id"], None)) is not None:
            self.ends = [*self.ends[-8:], (op["id"], off)]

    def after_lift(self, op: dict, *, lift_xy=None) -> None:
        """A fresh frame now (the arm at the stroke's lifted end), fitted in the worker; the readings taken while the
        stroke drew logged first, and said in one line. A flying end supplies its projected lift_xy."""
        Tracker.finish_depth(self)
        self._fallback_req = None
        self._take(wait=True)
        grab_fut = self._drain_with_lift_capture()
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
            if off and getattr(self.ex, "_is_constellation_active", lambda: False)():
                self.ex._wrist_led = max(float(getattr(self.ex, "_wrist_led", -np.inf)),
                                         float(self.ex.clock.now()))
            self.ex.event(Event.KIND_PAGE, f"track {op['id']}: {len(reads)} readings while it drew, {len(off)} taken"
                          + (f", the tip {np.median(off) * 1e3:.2f} mm off the plan's line (median)" if off else "")
                          + _left_out(reads), op["id"])
        self._finish_lift_reading(op, lift_xy, grab_fut)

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
        self._sync_active_goal()
        if self._depth_reader is not None:
            self._depth_read_ready(op["id"])
        full = None
        try:
            self._take()
            moved = self.drain(best=True, max_items=1) == "moved"
            full = self._queue_full_grab(op, arc_m, plan_at)
        except Exception as error:
            self._frames_failed(error)
            moved = True
        if self._depth_reader is not None:
            self._depth_check(op["id"], full, plan_at=plan_at)
        return moved

    def _queue_full_grab(self, op, arc_m, plan_at):
        """Give a due full read first claim. Return a new primary capture for the depth fit to share."""
        if self._grabber is None or self._grabs or len(self.pending) >= 3:
            return None
        if not self._wrist_pose_active() and not self.ex._curved():
            return None
        if self._fallback_req is not None:
            (req_op, view_idx), self._fallback_req = self._fallback_req, None
            if req_op == op["id"] and self._submit_fallback_grab(op, arc_m, view_idx, plan_at):
                return None
        now = self.ex.clock.now()
        # A powered depth hold needs print motion as often as it checks skin depth.
        period = min(self.stroke_s, self.DEPTH_EVERY_S) if getattr(self.ex, "depth_holding", False) else self.stroke_s
        if now - self._grabbed < period:
            return None
        plan = plan_at or point_at(op, arc_m)
        self._grabbed = now
        owner = (op["id"], getattr(self.ex, "_ride", None))
        if self._depth_grab is not None and self._owns_depth(owner) and not self._depth_grab[-1].done():
            # A fresh-frame wait already owns the camera. Use its exposure if it arrives after this request.
            future = self._grabber.submit(self._full_after_depth, self._depth_grab[-1], now, self.ex.clock.utc())
        else:
            future = self._grabber.submit(self._grab_moving)
        self._tag_attempt("_grab_attempt", future)
        self._bind_grab_ctx(future, plan_at)
        self._grabs.append((f"{op['id']}-draw-{next(self._count)}", owner, plan, future))
        return future

    def _bind_grab_ctx(self, future, plan_at) -> None:
        table = getattr(self, "_grab_ctx", None)
        if table is None:
            table = {}
            self._grab_ctx = table
        table[id(future)] = self._make_capture_ctx(plan_at)

    def _full_after_depth(self, grab, due, due_utc):
        try:
            frame = grab.result()
        except Exception:  # the supplemental frame failed: take the full read's own
            return self._grab_moving()
        stamp = frame[-1][-1] if frame[-1] else {}
        if "exposure_start_ns" in stamp:  # the owner stream guarantees fresh by exposure start
            fresh = stamp["exposure_start_ns"] >= round(due_utc * 1e9)
        else:  # the device pipeline drains queued frames and waits for the next receipt
            fresh = stamp.get("received_monotonic_s", frame[4][0]) >= due
        return frame if fresh else self._grab_moving()

    DEPTH_EVERY_S = 0.1   # minimum interval between supplemental RGB-D gauge captures
    DEPTH_READ_S = 0.15   # maximum time to poll an outgoing fit during lift

    @staticmethod
    def _open_depth_reader(port, ex=None):
        """Return `(reader, owns_reader)` for the RGB-masked depth gauge: wrist port, warm process pool, or thread."""
        if port is not None:
            reader = getattr(port, "depth_reader", None)
            return (reader() if reader is not None else None), True
        if ex is not None and hasattr(ex, "depth_pool"):
            return ex.depth_pool(), False
        return ThreadPoolExecutor(1), True

    def _owns_depth(self, owner) -> bool:
        current = self._depth_owner
        return current is not None and current[0] == owner[0] and current[1] is owner[1]

    def _depth_owner_sync(self, op_id: str) -> None:
        owner = (op_id, getattr(self.ex, "_ride", None))
        if not self._owns_depth(owner):
            self._drop_depth()
            self._depth_owner = owner
            self._depth_attempt = getattr(self, "_attempt", 0)

    def _depth_read_ready(self, op_id: str) -> None:
        """Publish any finished depth-gap read (and submit a finished depth grab) before draining full reads."""
        self._depth_owner_sync(op_id)
        try:
            self._depth_gap_read()
            if self._depth_grab is not None and self._depth_grab[-1].done():
                self._depth_submit()
        except Exception as error:
            self._depth_failed(op_id, error)

    def _depth_check(self, op_id: str, full=None, *, plan_at=None) -> None:
        """Service the current attempt's supplemental grab and fit without waiting on the camera or worker."""
        self._depth_owner_sync(op_id)
        try:
            self._depth_gap_read()
            now = self.ex.clock.now()
            due = now - self._depth_at >= self.DEPTH_EVERY_S - 1e-9
            if self._grabber is not None and self._depth_grab is None and self._depth_read is None and due:
                self._start_depth_grab(now, full, plan_at=plan_at)
            if self._depth_grab is not None and self._depth_grab[-1].done():
                self._depth_submit()
        except Exception as error:
            self._depth_failed(op_id, error)

    def _start_depth_grab(self, now, full, *, plan_at=None):
        self._depth_at = now
        surface = self.ex.setup_surface() if hasattr(self.ex, "setup_surface") else self.ex.surface()
        if surface is None:
            return
        job = {"surface": surface, "used": self.ex.used(), "tilt": self.ex.skin_tilt(),
               "cal": self.cal, "curved": True, "pen_confirmed": gauge.pen_confirmed(self.ex)}
        self._depth_ctx = self._make_capture_ctx(plan_at, attempt=self._depth_attempt)
        self._depth_grab = (job, full if full is not None else self._grabber.submit(self._grab_moving))

    def _depth_submit(self) -> None:
        (job, future), self._depth_grab = self._depth_grab, None
        ctx, self._depth_ctx = getattr(self, "_depth_ctx", None), None
        payload = future.result()
        bgr, depth, meta, q, at = payload[:5]
        phase = self._capture_phase(None, at[0], ctx)
        job.update(bgr=bgr, depth=depth, meta=meta, move_tcp=self.ex.kin.fk(q), base_from_camera=self._camera(q),
                   phase=phase)
        if recorder := getattr(self, "_evidence", None):
            recorder.observe(job, q, at, payload[-1] if len(payload) > 6 else None,
                             self._session_role, self._depth_owner[0], "supplemental")
        self._depth_read_phase = phase
        self._depth_read = (self._depth_owner[0], at[0], self._depth_reader.submit(_watch_skin_job, job))

    def _depth_failed(self, op_id, error):
        self._cancel_depth()  # a gap already published this tick still reaches the executor
        if self._depth_reader is not None and getattr(self, "_owns_depth_reader", True):
            self._depth_reader.shutdown(wait=False)
        self._depth_reader = None
        self.ex.event(Event.KIND_ERROR, f"track {op_id}: depth-only skin read failed: {error}; the full reads "
                      "alone read the skin from here", op_id)

    def _depth_gap_read(self, *, wait: bool = False) -> None:
        """Publish the gap before queuing its optional diagnostic on the executor's file writer."""
        if self._depth_read is None or (not wait and not self._depth_read[2].done()):
            return
        (op_id, at, future), self._depth_read = self._depth_read, None
        phase = getattr(self, "_depth_read_phase", None)
        self._depth_read_phase = None
        gap = future.result()[1]
        now = self.ex.clock.now()
        if gap is not None:
            sup_gap = getattr(gap, "supported_gap", None)
            self._depth_gaps.append(
                GapSample(gap, attempt=self._depth_attempt, phase=phase, supported_gap=sup_gap)
            )
        reads = getattr(self.ex, "wrist_depth_reads", None)
        if reads is not None:
            reads.append({"read_s": now - at, "gap_m": None if gap is None else float(gap)})
        row = {"op_id": op_id, "t": round(at, 4), "read_t": round(now, 4), "phase": phase,
               "skin_gap_m": None if gap is None else round(float(gap), 6)}
        with contextlib.suppress(RuntimeError):   # the optional writer may already be closed
            self.ex._writes.submit(_write_depth_gap, self.ex.run_dir / "depth_gap.jsonl", row)

    def take_depth_gaps(self):
        """Consume only this attempt's supplemental readings, with the lift of the ride they measured."""
        if not self._depth_gaps:
            return None
        gaps, self._depth_gaps = self._depth_gaps, []
        op_id, ride = self._depth_owner
        return (op_id, gaps, _ride_lift(ride)) if ride is getattr(self.ex, "_ride", None) else None

    @property
    def depth_pending(self):
        return self._depth_grab is not None or self._depth_read is not None

    def _poll_final_fit(self, lifting: bool) -> bool:
        """True while the lift may poll this fit again. Never wait on the worker in the motion thread."""
        now = self.ex.clock.now()
        deadline = self._depth_deadline
        if lifting and deadline is None:
            self._depth_deadline = deadline = _LiftDeadline(self._depth_read[-1], self.ex.clock, now + self.DEPTH_READ_S)
        if deadline is None or now <= deadline.until or deadline.met:
            self._depth_gap_read()
        return lifting and self._depth_read is not None and now < deadline.until

    def finish_depth(self, *, lifting: bool = False) -> None:
        """Poll only the outgoing fit during lift. A join, interruption or owner change ends the wait immediately."""
        owner = getattr(self, "_depth_owner", None)
        if owner is not None and self._depth_read is not None and owner[1] is getattr(self.ex, "_ride", None):
            try:
                if self._poll_final_fit(lifting):
                    return
            except Exception as error:
                self._depth_failed(owner[0], error)
        Tracker._cancel_depth(self)

    def _drop_depth(self) -> int:
        self._depth_gaps, self._depth_owner, self._depth_attempt = [], None, None
        self._depth_ctx, self._depth_read_phase = None, None
        return Tracker._cancel_depth(self)

    def _cancel_depth(self) -> int:
        """Release supplemental work without cancelling a capture still owned by a full read."""
        dropped = 0
        for work in (getattr(self, "_depth_grab", None), getattr(self, "_depth_read", None)):
            if work is None or any(grab[-1] is work[-1] for grab in self._grabs):
                continue
            dropped += 1
            if cancel := getattr(work[-1], "cancel", None):
                cancel()
        self._depth_grab = self._depth_read = self._depth_deadline = None
        self._depth_at = -np.inf
        return dropped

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
            except Exception as error:
                self.ex.event(Event.KIND_ERROR, f"track {op['id']}-{view['role']}: fallback grab failed: {error}",
                              op["id"])
                continue
            if self._grab_meta is None:
                self._grab_meta = {}
            self._grab_meta[future] = (cam_idx, view, watch_only, idx, other)
            self._tag_attempt("_grab_attempt", future)
            self._bind_grab_ctx(future, plan_at)
            self._grabs.append((name, (op["id"], getattr(self.ex, "_ride", None)), plan, future))
            return True
        return False

    def _frames_failed(self, error: Exception) -> None:
        """A failure met while a stroke draws is said; the first ends the stroke's frames, and says that too."""
        self.ex.event(Event.KIND_ERROR, f"track: while drawing: {error}"
                      + ("; read at the stops alone from here" if self._grabber is not None else ""))
        if self._grabber is not None:
            self._retired_grabber, self._grabber = self._grabber, None

    def _grab_moving(self) -> tuple:
        return self._grab_moving_from(self.cam)

    def _grab_moving_from(self, cam) -> tuple:
        clock, io = self.ex.clock, self.ex.io
        frames = ins.grab_frames(cam, 1, observe=lambda: (io.q.copy(), clock.now(), clock.utc()), fresh=True)
        q, t, utc = frames.timestamps[-1]["joints"]
        lag_s = float(((getattr(self.ex, "stack", None) or {}).get("page", {}).get("track") or {}).get("pose_lag_s", 0.0))
        if lag_s > 0.0 and hasattr(io, "q_at"):
            t_pose = t - lag_s
            q_interp = io.q_at(t_pose)
            if q_interp is not None:
                q, t, utc = q_interp, t_pose, utc - lag_s
        return frames.colors[-1], frames.raw_depth[0], frames.meta, q, (t, utc), frames.stamp_ns, frames.timestamps

    def _take(self, wait: bool = False) -> None:
        """The frames grabbed while a stroke drew into the workers, from the executor's thread (all of them with wait)."""
        self._sync_active_goal()
        while self._grabs and (wait or self._grabs[0][-1].done()):
            name, (op_id, ride), plan, future = self._grabs.pop(0)
            meta_info = (self._grab_meta or {}).pop(future, None)
            attempt = (getattr(self, "_grab_attempt", None) or {}).pop(id(future), None)
            capture_ctx = (getattr(self, "_grab_ctx", None) or {}).pop(id(future), None)
            try:
                payload = future.result()
                bgr, depth, meta, q, at, stamp = payload[:6]  # arm-model: not joints
                capture = payload[-1] if len(payload) > 6 else None
            except Exception as error:
                self.ex.event(Event.KIND_ERROR, f"track {name}: {error}", op_id)
                continue
            extra = {
                **({"attempt": attempt} if attempt is not None else {}),
                **({"capture_ctx": capture_ctx} if capture_ctx is not None else {}),
            }
            if meta_info is None:
                # A pen-down join retains the same ride object. If the grab straddled a new ride, give it no lift.
                lift = _ride_lift(ride) if ride is getattr(self.ex, "_ride", None) else 0.0
                self._submit(name, plan, bgr, depth, meta, q, keep=False, op_id=op_id, stamp_ns=stamp, at=at,
                             capture=capture, ride_m=lift, **extra)
            else:
                cam_idx, view, watch_only, view_idx, other = meta_info
                self._submit(name, plan, bgr, depth, meta, q, keep=False, op_id=op_id, stamp_ns=stamp,
                             camera=cam_idx, shown=other, at=at, capture=capture,
                             fallback=(view, watch_only, view_idx), **extra)

    def at_hover(self, name: str, op_id: str, plan_xy) -> str | None:
        """A fresh frame now (the arm at rest over plan_xy, about to descend), fitted and logged before returning:
        the filter's verdict on it ('added', 'held' or 'moved'; with further views, the best of theirs), None when the
        print was not found or refused."""
        self._fallback_req = None
        self._take(wait=True)
        self.drain(wait=True)   # what was taken before this view, logged before it: none of it is this hover's print
        self._fallback_req = None
        if not self._wrist_pose_active() and not self.ex._curved():
            return None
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
        self.last_hover_markers = None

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
                payload = future.result()
                bgr, depth, meta, q = payload[:4]
                job = {"bgr": bgr, "depth": depth, "meta": meta, "cal": self.cal, "curved": True,
                       "used": self.ex.used(), "surface": surface, "move_tcp": self.ex.kin.fk(q),
                       "base_from_camera": self._camera(q), "tilt": self.ex.skin_tilt(),
                       "pen_confirmed": gauge.pen_confirmed(self.ex), "phase": Phase.PHASE_TRAVEL}
                if recorder := getattr(self, "_evidence", None):
                    recorder.observe(job, q, payload[4], payload[-1] if len(payload) > 6 else None,
                                     self._session_role, "", "approach")
                self._approach_skin = self.pool.submit(_watch_skin_job, job)
            if self._approach_skin is not None and self._approach_skin.done():
                future, self._approach_skin = self._approach_skin, None
                return future.result()
        except Exception as error:
            self._approach_grab = self._approach_skin = None
            self.ex.event(Event.KIND_ERROR, f"track: approach skin watch: {error}")
        return None

    def finish(self) -> None:
        """Every frame taken so far read and logged, each waited for, as before a page is retired (drop_skin) or
        tracking closes (close): after a reading failed (ArmExecutor._read_and_stop), while the page those frames
        were taken on is still the executor's to set up afresh."""
        Tracker.finish_depth(self)
        self.finish_watch()
        self._take(wait=True)
        self.drain(wait=True)

    def log_ready(self) -> None:
        """The frames and fits that have finished logged now, none waited for: before a stroke's approach
        (ArmExecutor._over_start), where a stroke a dip or a latch ended had no lift to log them (after_lift)."""
        Tracker.finish_depth(self)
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
        depth = Tracker._drop_depth(self)
        unread = [*self._grabs, *self.pending]
        self._grabs, self.pending, self._grab_meta, self._pending_meta = [], [], {}, {}
        self._grab_attempt, self._grab_ctx, self._pending_attempt = {}, {}, {}
        self._fallback_req = None
        for *_, future in unread:
            cancel = getattr(future, "cancel", None)
            if cancel is not None:
                cancel()   # one already running finishes on its own, its result never read
        count = len(unread) + depth
        if count:
            self.ex.event(Event.KIND_PAGE, f"track: {count} frame(s) taken before the stop dropped unread")
        return count

    def _capture_still(self):
        frames = ins.grab_frames(self.cam, self.hover_frames, fresh=True)
        depth = frames.raw_depth[0] if len(frames.raw_depth) == 1 else gauge.pool(frames.raw_depth)
        q0 = self.ex.io.q.copy()
        extras = []
        for k, view in enumerate(self.views, 1):
            cam = self._view_camera(view)
            if cam is not None:
                vf = ins.grab_frames(cam, 1, fresh=True)
                extras.append((k, view["role"], vf, self.ex.io.q.copy(), cam))
        return frames, depth, q0, extras

    def _submit_still(self, name: str, op_id: str, end: np.ndarray, captured) -> None:
        frames, depth, q0, extras = captured
        depth_evidence.burst(self, frames, q0, op_id, name)
        self._submit(name, end, frames.colors[-1], depth, frames.meta, q0, op_id=op_id,
                     stamp_ns=frames.stamp_ns, capture=frames.timestamps)
        for k, role, vf, qk, cam in extras:
            if recorder := getattr(self, "_evidence", None):
                job = {"bgr": vf.colors[-1], "depth": vf.raw_depth[0], "meta": vf.meta, "cal": self.views[k-1]["cal"]}
                recorder.observe(job, qk, None, vf.timestamps, role, op_id, name)
            self._submit(f"{name}-{role}", end, vf.colors[-1], vf.raw_depth[0], vf.meta,
                         qk, op_id=op_id, stamp_ns=vf.stamp_ns, camera=k,
                         shown=cam, capture=vf.timestamps)

    def _grab(self, name: str, op_id: str, end: np.ndarray) -> None:
        self._submit_still(name, op_id, end, self._capture_still())

    def skin_here(self) -> np.ndarray | None:
        """A curved page's skin about the tip where the arm stands now (base, N x 3; _skin), from fresh frames read here
        and now, not by the workers nor into the filter: the look over a stroke's start (ArmExecutor._look_over), whose
        print would read off its plan by its height along the pen's lean. None when the gauge reads no skin."""
        frames = ins.grab_frames(self.cam, self.hover_frames, fresh=True)
        depth = frames.raw_depth[0] if len(frames.raw_depth) == 1 else gauge.pool(frames.raw_depth)
        q = self.ex.io.q.copy()
        job = {"bgr": frames.colors[-1], "depth": depth, "meta": frames.meta, "cal": self.cal, "curved": True,
               "used": self.ex.used(), "tcp": self.ex.kin.fk(q), "base_from_camera": self._camera(q),
               "tilt": self.ex.skin_tilt(), "pen_confirmed": gauge.pen_confirmed(self.ex)}
        if self.constellation is not None:
            job["read_turn_cam"] = self._fitted_read_turn(job, job["tcp"])
        depth_evidence.burst(self, frames, q, "", "look")
        self._look_job = job
        gauged = _gauged(job)
        skin, _ = _skin(job, gauged)
        self._look_fitted_pen = bool(getattr(gauged, "fitted_pen", False))
        return None if skin is None else np.asarray(skin, float)

    def _solve_look_constellation(self, job: dict, ctrk: ConstellationTracker, shown: dict[int, np.ndarray],
                                  cam_pose: np.ndarray, intr: CameraIntrinsics):
        from tatbot_session.constellation import kabsch_se3

        scratch = ConstellationTracker(ctrk.reference, profile=ctrk.profile,
                                       huber_scale=ctrk.huber_scale, max_nfev=ctrk.max_nfev)
        if ctrk._excluded:
            scratch.exclude_markers(ctrk._excluded)
        scratch.set_seed_pose(ctrk._last_rot, ctrk._last_trans)
        if job.get("depth") is not None:
            lifted = lift_constellation_corners(job["bgr"], job["depth"], job["meta"], shown, cam_pose)
            shared = sorted(m for m in scratch.active_marker_ids() if m in lifted)
            if len(shared) >= 2:
                src = np.vstack([ctrk.reference.corners_base[m] for m in shared])
                dst = np.vstack([lifted[m] for m in shared])
                scratch.set_seed_pose(*kabsch_se3(src, dst))
        obs = WristObservation(self._session_role or "wrist_1", cam_pose, intr, shown)
        return scratch, scratch.update(wrist=[obs])

    def constellation_here(self, surface) -> dict | None:
        """Confirm a curved constellation page at the high look from the last skin_here() frame when the gauge ring
        read no skin (e.g. a depth dropout over freshly inked silicone): solve the active constellation markers in that
        frame and measure their median height over `surface` and lateral offset from `used`. None without >= 2
        agreeing markers or a locked warp."""
        job = getattr(self, "_look_job", None)
        ctrk = getattr(self, "constellation", None)
        if job is None or ctrk is None or surface is None or job.get("bgr") is None:
            return None
        shown = _detect_constellation_markers(job["bgr"], set(ctrk.active_marker_ids()))
        if len(shown) < 2:
            return None
        cam_pose = _constellation_camera_pose(job)
        ci = (job.get("meta") or {}).get("color_intrinsics") or {}
        if cam_pose is None or "k" not in ci:
            return None
        intr = CameraIntrinsics(np.asarray(ci["k"], float), np.asarray(ci.get("coeffs") or np.zeros(5), float))
        scratch, warp = self._solve_look_constellation(job, ctrk, shown, cam_pose, intr)
        max_rms_px = float((((getattr(getattr(self, "ex", None), "stack", None) or {}).get("page") or {})
                            .get("constellation") or {}).get("max_rms_px", 5.0))
        if not warp.locked or warp.peel_flags or (warp.reproj_rms_px is not None and warp.reproj_rms_px > max_rms_px):
            return None
        seen_ids = sorted(m for m in shown if m in scratch._mid_idx)
        if len(seen_ids) < 2:
            return None
        pts = np.asarray([warp.apply_point(pt) for m in seen_ids for pt in ctrk.reference.corners_base[m]], float)
        gap_m = float(np.median(surface.heights_over(pts)))
        used = np.asarray(job["used"], float)
        t_ref_page = self._constellation_ref_frame() if getattr(self, "ex", None) is not None else used
        delta = np.linalg.inv(used) @ (warp.se3 @ t_ref_page)
        return {"markers": len(seen_ids), "gap_m": gap_m, "off_m": float(np.hypot(delta[0, 3], delta[1, 3]))}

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
        except Exception as error:
            self._frames_failed(error)
        return self._snapshot()

    def _snapshot(self) -> PageFilter:
        self._feed(self.ex.clock.now())
        return timing.snapshot(self, self.field.snapshot(self.ex._followed()))

    def _feed(self, until: float) -> None:
        """Legacy overhead_tags filter feed (no-op unless overhead_tags mode is active)."""
        mode = self.tracker_modes.get("overhead_tags", "off")
        if mode == "off":
            return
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
            if ctrk is not None:
                if getattr(ctrk, "_excluded", None):
                    to_exclude.update(int(m) for m in ctrk._excluded)
                if getattr(ctrk, "reference", None) is reference:
                    rot = getattr(ctrk, "_last_rot", None)
                    trans = getattr(ctrk, "_last_trans", None)
                    if rot is not None and trans is not None:
                        self.constellation.set_seed_pose(rot, trans)
            rec = getattr(ex, "page_record", None)
            if isinstance(rec, dict) and rec.get("excluded_markers"):
                to_exclude.update(int(m) for m in rec["excluded_markers"])
        if to_exclude:
            self.constellation.exclude_markers(to_exclude)
        if t0 is not None:
            self._constellation_t0 = float(t0)
        if getattr(self, "field", None) is not None and hasattr(self.field, "move_markers"):
            self.field.move_markers = max(int(self.field.move_markers), 2)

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
        row.pop("_constellation_presolve", None)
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
        surf = (self.ex.setup_surface() if hasattr(self.ex, "setup_surface")
                else (self.ex.surface() if hasattr(self.ex, "surface") else None))
        live_surface = None if surf is None else surf.moved(t_print_base)
        tip_2d = self.tcp_on_print(t_print_base, tcp_3d, surface=live_surface)
        on_page = np.linalg.inv(used) @ t_print_base
        yaw_rad = float(np.arctan2(on_page[1, 0], on_page[0, 0]))
        cam_from_print = (np.linalg.inv(np.asarray(base_from_cam, float)) @ t_print_base
                          if base_from_cam is not None else np.eye(4, dtype=float))
        seen_ids = self._constellation_seen_ids(wrist_obs, overhead_obs, warp)
        priors = fused_priors(warp, priors)
        if wrist_obs and warp.reproj_rms_px is not None and base_from_cam is not None:
            cam_dist = float(np.linalg.norm(t_print_base[:3, 3] - np.asarray(base_from_cam, float)[:3, 3]))
            fx = float(wrist_obs[0].intrinsics.k[0, 0])
            rms_m = float(np.clip(warp.reproj_rms_px * max(cam_dist, 0.05) / max(fx, 1.0), 1e-4, 0.01))
        elif not seen_ids and priors:
            rms_m = float(max(0.0012, min(float(p.sigma_pos_m) for p in priors)))
        else:
            rms_m = 0.0012
        max_rms_px = float((((getattr(self.ex, "stack", None) or {}).get("page") or {}).get("constellation") or {})
                           .get("max_rms_px", 5.0))
        rms_ok = warp.reproj_rms_px is None or warp.reproj_rms_px <= max_rms_px
        # seen_ids already unions active wrist stickers and bias-calibrated overhead stickers;
        # an uncalibrated overhead_obs (empty overhead_bias) or a coarse body/arm prior
        # (sigma_pos_m > 3 mm) must not let 0- or 1-marker solves bypass the >=2 sticker gate.
        tight_prior = any(float(p.sigma_pos_m) <= 0.003 for p in priors)
        has_support = len(seen_ids) >= 2 or tight_prior
        overhead_fresh = (
            overhead_obs is not None
            and overhead_obs.captured_at is not None
            and (t - float(overhead_obs.captured_at)) <= 1.5
        )
        accepted = bool(
            warp.locked and not peel_stop and rms_ok
            and (has_support if wrist_obs else ((len(seen_ids) >= 2 and overhead_fresh) or tight_prior))
        )
        wrist = {m for o in wrist_obs for m in o.corners_px} & set(seen_ids)
        read_at = t if len(wrist) >= 2 else getattr(overhead_obs, "captured_at", None)
        newest = (getattr(self.ex, "_sticker_warp", None) or (-np.inf,))[0]
        if accepted and len(seen_ids) >= 2 and read_at is not None and read_at >= newest:
            self.ex._sticker_warp = (float(read_at), warp)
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
        self._record_constellation_oop_tilt(t, warp, used, seen_ids, row, accepted)

    def _record_constellation_oop_tilt(
        self, t: float, warp, used: np.ndarray, seen_ids: list[int], row: dict, accepted: bool,
    ) -> None:
        """Record the first accepted post-setup constellation solve whose out-of-plane tilt exceeds MOVED_RAD."""
        if (not accepted or len(seen_ids) < TURN_MARKERS or not row.get("op_id")
                or getattr(self, "constellation_oop_tilt", None) is not None
                or not hasattr(self.ex, "_constellation_oop_frame")
                or getattr(self.ex, "camera", None) is None):
            return
        base_oop = self.ex._constellation_oop_frame(warp, used)
        tilt = float(geometry.rotation_angle(used, base_oop))
        if tilt > float(getattr(self.ex, "MOVED_RAD", np.radians(5.0))):
            self.constellation_oop_tilt = (t, tilt, str(row["op_id"]))

    def _record_peel_rejection(self, peel_why: str) -> bool:
        """Require consecutive peel-gate rejections (`peel_confirm_frames`, default 2) before aborting a stroke."""
        self._peel_streak = getattr(self, "_peel_streak", 0) + 1
        cfg = ((getattr(self.ex, "stack", None) or {}).get("page") or {}).get("constellation") or {}
        confirm = max(1, int(cfg.get("peel_confirm_frames", 2)))
        if self._peel_streak >= confirm:
            self.ex._peel_reacquire_why = peel_why
            return True
        return False

    def _constellation_overhead(self, max_age_s: float):
        """The overhead's newest reading for a solve, the curved-sticker model's part of it at page.track.curved_weight."""
        node = getattr(self.ex, "node", None)
        if node is None or not hasattr(node, "constellation_overhead"):
            return None
        obs = node.constellation_overhead(self.ex.arm, max_age_s=max_age_s)
        track = ((getattr(self.ex, "stack", None) or {}).get("page") or {}).get("track") or {}
        if obs is not None and getattr(obs, "curved_base", None):
            obs = dataclasses.replace(obs, curved_weight=float(track.get("curved_weight", 0.0)))
        return obs

    def _constellation_solve_spec(self, role: str | None) -> dict | None:
        """Build a picklable solver snapshot so `_read()` can run `ConstellationTracker.update()` off the main thread."""
        ctrk = self.constellation
        if ctrk is None or self.tracker_modes.get("constellation") != "fused":
            return None
        ref = getattr(ctrk, "reference", None)
        if ref is None or not hasattr(ref, "to_dict") or not hasattr(ctrk, "_last_rot"):
            return None
        max_age = float(((getattr(self.ex, "stack", None) or {}).get("page") or {}).get("max_lost_s", 5.0))
        overhead = self._constellation_overhead(max_age)
        overhead_alone = self._constellation_overhead(min(max_age, 1.5))
        priors = self.ex._relock_constellation_priors() if hasattr(self.ex, "_relock_constellation_priors") else []
        profile_name = getattr(getattr(ctrk, "profile", None), "name", None) or "scalp_rigid"
        return {
            "ref": ref.to_dict(),
            "profile": profile_name,
            "excluded": sorted(getattr(ctrk, "_excluded", ())),
            "seed_rot": np.asarray(ctrk._last_rot, float).copy(),
            "seed_trans": np.asarray(ctrk._last_trans, float).copy(),
            "anchor_rot": np.asarray(getattr(ctrk, "_anchor_rot", ctrk._last_rot), float).copy(),
            "huber_scale": float(getattr(ctrk, "huber_scale", 1.5)),
            "max_nfev": int(getattr(ctrk, "max_nfev", 30)),
            "overhead": overhead,
            "overhead_alone": overhead_alone,
            "priors": priors,
            "role": role,
        }

    def _log_solve(self, t: float, row: dict, start: dict | None, wrist, overhead, priors, warp, **kw) -> None:
        """Write the solve's inputs and outcome to track/constellation.jsonl (constellation_record), for replay."""
        recorder = getattr(self, "_solve_log", None)
        if recorder is None or start is None:
            return
        try:
            recorder.solve(self.constellation, t, row.get("op_id", ""), start, wrist, overhead, priors, warp, **kw)
        except Exception as error:   # a record never stops a draw
            logging.getLogger(__name__).warning("constellation solve record skipped: %s", error)

    def _solve_constellation_for_log(self, t: float, row: dict, role: str | None, tcp_2d) -> None:
        obs_tuple = row.pop("_constellation_obs", None)
        tcp_pose = row.pop("_constellation_tcp", None)
        cam_pose = row.pop("_constellation_cam", None)
        presolve = row.pop("_constellation_presolve", None)
        base_from_cam = obs_tuple[0] if obs_tuple is not None else cam_pose
        wrist_obs = self._constellation_wrist_obs(obs_tuple, role)
        cur_excluded = tuple(sorted(getattr(self.constellation, "_excluded", ())))
        raw_peels = presolve["warp"].peel_flags if presolve is not None else None
        active_peels = (
            self.ex._active_peel_flags(raw_peels)
            if (raw_peels and hasattr(self.ex, "_active_peel_flags"))
            else raw_peels
        )
        if (presolve is not None and presolve.get("excluded") == cur_excluded
                and presolve["warp"].locked and not active_peels):
            warp = presolve["warp"]
            overhead_obs = presolve["overhead"]
            priors = presolve["priors"]
            self.constellation._prev_rot = self.constellation._last_rot.copy()
            self.constellation._last_rot = presolve["rot"]
            self.constellation._last_trans = presolve["trans"]
            self.constellation._anchor_rot = presolve["anchor_rot"]
            self._peel_streak = 0
            peel_stop = False
            row["constellation_ms"] = presolve["solve_ms"]
            row["constellation_worker"] = True
            self._log_solve(t, row, presolve.get("seed"), wrist_obs, overhead_obs, priors, warp, worker=True)
        else:
            t_solve = time.perf_counter()
            max_age = float(((getattr(self.ex, "stack", None) or {}).get("page") or {}).get("max_lost_s", 5.0))
            overhead_obs = self._constellation_overhead(max_age if wrist_obs else min(max_age, 1.5))
            priors = self.ex._relock_constellation_priors() if hasattr(self.ex, "_relock_constellation_priors") else []
            start = constellation_record.seed(self.constellation)
            warp = solved = self.constellation.update(wrist=wrist_obs, overhead=overhead_obs, priors=priors)
            peel_stop, peel_why = False, ""
            if warp.locked and warp.peel_flags and hasattr(self.ex, "_evaluate_constellation_peel"):
                clean_warp, peel_why = self.ex._evaluate_constellation_peel(
                    self.constellation, warp, wrist=wrist_obs, overhead=overhead_obs, priors=priors,
                    op_id=row.get("op_id", ""),
                )
                if clean_warp is not None:
                    self._peel_streak = 0
                    warp = clean_warp
                elif peel_why:
                    peel_stop = self._record_peel_rejection(peel_why)
            elif warp.locked:
                self._peel_streak = 0
            row["constellation_ms"] = round((time.perf_counter() - t_solve) * 1e3, 1)
            row["constellation_worker"] = False
            self._log_solve(t, row, start, wrist_obs, overhead_obs, priors, solved, peel_why=peel_why)
        row["overhead_markers"] = overhead_held(self.constellation.reference, overhead_obs)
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

    VERDICTS = (None, "apart", "unvouched", "held", "added", "moved")   # a stop's views: the best of theirs is its verdict
    seed_apart: frozenset | set = frozenset()   # the gauge holds read apart from the set-up's others (_seeds_apart)

    def drain(self, wait: bool = False, best: bool = False, max_items: int | None = None) -> str | None:
        """Log the finished measurements in the order taken (all of them with wait); the filter's verdict on the last,
        or with `best` the best of theirs (a stop's views). When `max_items` is given with `wait=False`, at most that
        many completed measurements are logged per call, keeping the rest in FIFO order for subsequent ticks. One
        whose worker or whose logging failed is lost alone: those taken after it are logged, then the first failure
        raised. Raised at once, a failed fit left the finished one behind it, the print 31 mm from the holds, unlogged
        in a tracker its failure then closed."""
        verdict, failure = None, None
        drained = 0
        while self.pending and (wait or self.pending[0][-1].done()):   # in the order taken, whichever worker read it
            if not wait and max_items is not None and drained >= max_items:
                break
            item = self.pending.pop(0)
            fb = (self._pending_meta or {}).pop(item[-1], None)
            attempt = (getattr(self, "_pending_attempt", None) or {}).pop(id(item[-1]), None)
            kw = {"follow": item[5], "camera": item[6],  # arm-model: not joints
                  **({} if fb is None else {"fallback": fb}),
                  **({} if attempt is None else {"attempt": attempt})}
            try:
                logged = self._log(*item[:5], item[-1].result(), **kw)
            except Exception as error:   # raised below, once the readings taken after it are logged
                failure = failure or error
                continue
            drained += 1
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
        its paired-hold-aligned residual and yaw against the filter with no PageFilter.add.
        Returns (xy_offset_m or None, log note)."""
        is_constellation = row.get("fit") == "constellation"
        mode = (self.tracker_modes.get("constellation", "shadow")
                if is_constellation else self.tracker_modes.get("wrist_tags", "off"))
        if mode != "fused":
            row.update(residual_m=resid.tolist(), field=None)
            return None, f" ({mode})"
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
             fallback=None, attempt: int | None = None) -> str | None:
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
            text += " (fitted pen)" if row.get("fitted_pen") else ""
            if row["accepted"]:
                resid = tip - tcp
                text += f"; ink {resid[0] * 1e3:+.2f} {resid[1] * 1e3:+.2f} mm from the TCP"
                if (kept_out := self._kept_out(name, end, row, resid, t, watch_only)) is not None:
                    text += kept_out
                elif watch_only:
                    xy_off, note = self._watch_fallback(row, op_id, t, tcp, resid, follow, role)
                    aligned_tip = None if xy_off is None else tip - xy_off
                    text += note
                else:
                    row.update(residual_m=resid.tolist(),
                               field=self._sample(t, tcp, resid, row, follow, end is not None, camera))
                    mode_name = (self.tracker_modes.get("constellation", "shadow")
                                 if row.get("fit") == "constellation"
                                 else self.tracker_modes.get("wrist_tags", "off"))
                    text += {"added": "", "held": " (held: far from the field, a second must agree)",
                             "moved": " (the wrist's readings agree: the sheet moved, the filter opens to it)",
                             None: f" ({mode_name})"}[row["field"]]
                if (end is not None and row["field"] in ("added", "moved") and not watch_only
                        and row.get("phase", Phase.PHASE_DRAW) == Phase.PHASE_DRAW):
                    self._stroke_end(name, op_id, off)
            else:
                if row.get("fit") == "constellation" and int(row.get("inliers", 0)) < 2:
                    seen = row.get("ids") or row.get("constellation_seen") or []
                    text += f" (not accepted: need >=2 constellation stickers in wrist view, saw {seen})"
                else:
                    text += " (not accepted)"
        self._queue_fallback(row, op_id, camera, fallback)
        timing.applied(self, row, camera, watch_only=watch_only)
        self._keep_skin(row, op_id, t, primary=not camera and fallback is None and not row.get("moving"))
        self._maybe_shadow_constellation(t, row, role)
        self._say(row, text, op_id, t, watch_only=watch_only, aligned_tip=aligned_tip, attempt=attempt)
        self._write_track_row(row)
        self._keep_decode(row)
        return row.get("field")

    def _write_track_row(self, row: dict) -> None:
        path = self.ex.run_dir / "track.jsonl"
        line = json.dumps(row) + "\n"
        writes = getattr(self.ex, "_writes", None)
        if writes is not None:
            try:
                self._last_track_write = writes.submit(_write_jsonl_line, path, line)
                return
            except RuntimeError:
                pass
        _write_jsonl_line(path, line)

    def flush_track_log(self) -> None:
        fut = getattr(self, "_last_track_write", None)
        if fut is not None:
            self._last_track_write = None
            with contextlib.suppress(Exception):
                fut.result()

    def _keep_decode(self, row: dict) -> None:
        """A reading's sticker decode kept on its arm for the goal's tail line (decode_summary)."""
        decodes = getattr(self.ex, "wrist_decodes", None)
        if row.get("decode") is not None and decodes is not None:
            decodes.append(row["decode"])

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
        without an unconditional one (lift_reading false/'adaptive') its newest reading while it drew."""
        if name == op_id:
            self.ends = [*self.ends[-8:], (op_id, off)]
        elif self._lift_mode() != "always" and name.startswith(f"{op_id}-draw-"):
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

    def _record_moving_gap(
        self, row: dict, op_id: str, attempt: int | None, phase: int | None, *, supported_gap: float | None = None,
    ) -> None:
        if row.get("skin_gap_m") is None or self.drawing_gap is None:
            return
        key = (op_id, row.get("ride_m", 0.0))
        self.drawing_gap.setdefault(key, []).append(
            GapSample(row["skin_gap_m"], attempt=attempt, phase=phase, supported_gap=supported_gap)
        )

    @staticmethod
    def _draw_advisory_reasons(row: dict) -> list[str]:
        reasons = []
        delta_clr, skin_gap, skin_tilt = row.get("delta_clearance_m"), row.get("skin_gap_m"), row.get("skin_tilt_rad")
        if delta_clr is not None and float(delta_clr) > ADVISORY_DELTA_CLEARANCE_M:
            reasons.append(f"tip clearance {float(delta_clr) * 1e3:+.1f} mm above depth hold")
        if skin_gap is not None and float(skin_gap) < ADVISORY_SKIN_GAP_UNDER_M:
            reasons.append(f"skin {float(skin_gap) * 1e3:+.1f} mm under field")
        if skin_tilt is not None and float(skin_tilt) > ADVISORY_SKIN_TILT_RAD:
            reasons.append(f"skin tilt {np.degrees(float(skin_tilt)):.1f} deg")
        return reasons

    def _check_draw_advisory(
        self, row: dict, op_id: str, t: float, *, attempt: int | None = None,
        on_draw: bool = False, depth_holding: bool = False,
    ) -> None:
        """Emit a non-blocking advisory warning after 2 consecutive distinct primary PHASE_DRAW frames
        within the same `(op_id, attempt)` with floating tip, under-surface gap, or steep residual tilt."""
        if not on_draw or depth_holding or row.get("fallback"):
            return
        streak = getattr(self, "_advisory_streak", None)
        if streak is None:
            return
        key = (op_id, attempt)
        prev_count, prev_t = streak.get(key, (0, None))
        if prev_t is not None and t == prev_t:
            return
        if all(row.get(k) is None for k in ("delta_clearance_m", "skin_gap_m", "skin_tilt_rad")):
            streak[key] = (0, t)
            return
        reasons = Tracker._draw_advisory_reasons(row)
        if not reasons:
            streak[key] = (0, t)
            return
        count = prev_count + 1
        streak[key] = (count, t)
        said = getattr(self, "_advisory_said", None)
        if count >= ADVISORY_STREAK_FRAMES and (said is None or key not in said):
            if said is not None:
                said.add(key)
            ex = getattr(self, "ex", None)
            if ex is not None and hasattr(ex, "event"):
                ex.event(Event.KIND_PAGE, f"track {op_id} (advisory): possible floating tip or surface "
                         f"mismatch ({'; '.join(reasons)})", op_id)

    def _say(self, row: dict, text: str, op_id: str, t: float, *, watch_only: bool = False, aligned_tip=None,
             attempt: int | None = None) -> None:
        """A reading's page event; one taken while its stroke drew is counted for after_lift's line instead, unless it
        held or moved the sheet."""
        depth_holding = bool(row.pop("_depth_holding", False))
        hold_trim = row.pop("_hold_trim_m", None)
        hold_cart = row.pop("_hold_cartridge", None)
        hold_attempt = row.pop("_hold_attempt", attempt)
        sup_gap = row.pop("_skin_gap_supported_m", None)
        sup_tilt = row.pop("_skin_tilt_supported", None)
        if row.get("moving"):
            accepted = bool(row.get("accepted"))
            phase = row.get("phase")
            on_draw = phase == Phase.PHASE_DRAW
            on_line = row.get("phase", Phase.PHASE_DRAW) == Phase.PHASE_DRAW
            if (depth_holding and on_draw and hold_trim is not None
                    and row.get("tip_clearance_m") is not None):
                hold_clearances = getattr(self, "_hold_clearances", None)
                if hold_clearances is not None:
                    hold_clearances.append((hold_cart, hold_attempt, float(hold_trim), float(row["tip_clearance_m"])))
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
                raw_gap = row.get("skin_gap_m")
                skin_gap = None if raw_gap is None else float(raw_gap)
                self.drawing.setdefault(op_id, []).append(
                    StrokeReading(t, accepted, tip, found, moved, on_line, skin_gap,
                                  None if sup_gap is None else float(sup_gap), row.get("field") != "unvouched")
                )
            if row.get("skin_tilt_rad") is not None and self.drawing_tilt is not None:
                tilt = float(row["skin_tilt_rad"])
                raw_slope = row.get("skin_slope")
                slope = None if raw_slope is None else (float(raw_slope[0]), float(raw_slope[1]))
                # Several fits can drain before the next move check, including on a retry of this stroke.
                previous = self.drawing_tilt.get(op_id)
                hard_tilt = previous is not None and previous[1] > self.ex.SKIN_TILT_RAD
                if not hard_tilt:
                    self.drawing_tilt[op_id] = (t, tilt)
                pen_mode = ((getattr(getattr(self, "ex", None), "motion", None) or {}).get("pen") or {}).get("mode")
                if not row.get("fallback") and pen_mode not in ("press", "hover"):
                    constellation_locked = getattr(self, "constellation", None) is not None
                    Tracker._record_tilt_step(self, op_id, t, tilt, slope, constellation_locked=constellation_locked,
                                              supported=sup_tilt)
            Tracker._record_moving_gap(self, row, op_id, attempt, phase, supported_gap=sup_gap)
            Tracker._check_draw_advisory(self, row, op_id, t, attempt=attempt,
                                         on_draw=on_draw, depth_holding=depth_holding)
        if not row.get("moving") or row.get("field") in ("held", "moved"):
            self.ex.event(Event.KIND_PAGE, text, op_id)

    def _record_tilt_step(
        self,
        op_id: str,
        t: float,
        tilt: float,
        slope: tuple[float, float] | None,
        *,
        constellation_locked: bool = False,
        supported: tuple | None = None,
    ) -> None:
        """Record the first single-step moving-frame skin-tilt jump past SKIN_TILT_STEP_RAD within one stroke: between
        consecutive protective tilts, and between consecutive qualified supported-extent fits (`supported`, (tilt,
        slope)), so a larger full-ring tilt chosen as the absolute vote cannot dilute a step the supported skin took."""
        steps = getattr(self, "drawing_tilt_step", None)
        prevs = getattr(self, "_tilt_prev", None)
        if steps is None or prevs is None:
            return
        prev = prevs.get(op_id)
        max_dt = max(1.25, 2.5 * float(getattr(self, "stroke_s", 0.5) or 0.5))
        if prev is not None and 0.0 <= t - prev[0] <= max_dt and op_id not in steps:
            limit = float(getattr(getattr(self, "ex", None), "SKIN_TILT_STEP_RAD", np.radians(4.0)))
            if constellation_locked:
                limit *= 2.0
            level = float(getattr(getattr(self, "ex", None), "MOVED_RAD", np.radians(5.0))) / 2.0
            pairs = [((prev[1], prev[2]), (tilt, slope))]
            if supported is not None and len(prev) > 3 and prev[3] is not None:
                pairs.append((prev[3], tuple(supported)))
            for before, after in pairs:
                step = watch.tilt_step_rad(before, after)
                settling_level = after[0] < before[0] and after[0] <= level
                if step > limit and not settling_level:
                    steps[op_id] = (t, step, before[0], after[0])
                    break
        prevs[op_id] = (t, tilt, slope, None if supported is None else tuple(supported))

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
                if is_constellation else self.tracker_modes.get("wrist_tags", "off"))
        self._feed(t)
        has_turn = row.get("yaw_rad") is not None and row["inliers"] >= TURN_MARKERS
        moving = bool(row.get("moving"))
        # Moving frames captured during fast travel/descend/lift carry multi-mm camera-to-FK
        # latency and height-over-slope projection shifts; only PHASE_DRAW and stationary frames
        # may feed the PageFilter.
        on_draw = not moving or row.get("phase", Phase.PHASE_DRAW) == Phase.PHASE_DRAW
        if mode == "fused" and on_draw:
            yaw = row["yaw_rad"] if has_turn else None
            verdict = self.field.add(t, tcp, resid, check, rms=row["rms_m"], markers=row["inliers"], follow=follow,
                                     camera=camera, moving=moving, yaw=yaw)
            if self._viewing and verdict in ("added", "moved"):
                n_markers = int(row.get("inliers") or 0)
                self.last_hover_markers = (
                    n_markers if self.last_hover_markers is None else max(self.last_hover_markers, n_markers)
                )
            if getattr(self.field, "last_turned", False):
                row["turned"] = True
            if not moving and verdict in ("added", "moved") and not getattr(self.field, "_anchors", None):
                self.anchor_relative(t)
        elif (mode == "fused" and (check or has_turn) and moving
              and row.get("phase") in (Phase.PHASE_DESCEND, Phase.PHASE_SETTLE)
              and hasattr(self.field, "watch")):
            # Watched, not fused: a slide past the gate and a turn of the print past turn_gate_rad both stop the
            # stroke (executor _jumped and _moved_turn), as they do read on the line.
            verdict = self.field.watch(t, tcp, resid, check, rms=row["rms_m"], markers=row["inliers"],
                                       follow=follow, camera=camera, moving=moving,
                                       yaw=row["yaw_rad"] if has_turn else None)
            turn = getattr(self.field, "loose_turn", None)
            if verdict == "held" and turn is not None and turn[0] == t:
                row["turned"] = True
        else:
            verdict = None
        if mode != "off" and not is_constellation:
            self._record(ReadingLog.wrist, t, row, check, moving, has_turn, camera, mode)
        return verdict

    @staticmethod
    def project_relative_se2(
        cam_motion_3d,
        base_from_cam_0,
        base_from_cam_1,
        setup_page,
    ) -> np.ndarray:
        """Project a 4x4 camera-frame skin motion (t0 -> t1) into a planar 3x3 SE(2) transform in `setup_page`."""
        t_c0 = np.asarray(base_from_cam_0, float)
        t_c1 = np.asarray(base_from_cam_1, float)
        t_m = np.asarray(cam_motion_3d, float)
        t_page = np.asarray(setup_page, float)
        t_base = t_c1 @ t_m @ np.linalg.inv(t_c0)
        in_page = np.linalg.inv(t_page) @ t_base @ t_page
        th = float(np.arctan2(in_page[1, 0], in_page[0, 0]))
        c, s = float(np.cos(th)), float(np.sin(th))
        return np.array([[c, -s, float(in_page[0, 3])],
                         [s, c, float(in_page[1, 3])],
                         [0.0, 0.0, 1.0]], dtype=float)

    def _any_relative_fused(self) -> bool:
        modes = getattr(self, "tracker_modes", None) or {}
        return any(modes.get(name, "off") == "fused" for name in self.RELATIVE_TRACKERS)

    def anchor_relative(self, t: float) -> bool:
        """Pin the filter's sheet state at `t` when any relative tracker is fused. No-op in shadow/off."""
        if not self._any_relative_fused():
            return False
        self._feed(float(t))
        self.field.anchor(float(t))
        return True

    def feed_relative(
        self,
        tracker: str,
        t0: float,
        t1: float,
        move,
        cov,
        *,
        count: int = 0,
        gate: bool = True,
    ) -> str | None:
        """Feed a relative SE(2) sheet motion (`t0` -> `t1`, setup_page metres) from a relative tracker into
        `PageFilter.between()`, honoring `off`/`shadow`/`fused` mode and logging `tatbot.track-reading/1`."""
        mode = (getattr(self, "tracker_modes", None) or {}).get(tracker, "off")
        if mode == "off":
            return None
        move_arr, cov_r = PageFilter._validate_between_inputs(move, cov)
        t0_f, t1_f = float(t0), float(t1)
        sigma_m = float(np.sqrt(0.5 * (float(cov_r[0, 0]) + float(cov_r[1, 1]))))
        sigma_rad = float(np.sqrt(float(cov_r[2, 2])))
        if mode == "fused":
            self._feed(t1_f)
            if t0_f not in self.field._anchors:
                verdict = None
            else:
                accepted = self.field.between(t0_f, t1_f, move_arr, cov_r, gate=gate)
                verdict = "added" if accepted else "held"
        else:
            verdict = None
        self._record(ReadingLog.relative, tracker, t0_f, t1_f, move_arr, sigma_m, sigma_rad, int(count), mode=mode)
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
            if (grabber := self._grabber or self._retired_grabber) is not None:
                grabber.shutdown(wait=True)
            if self._depth_reader is not None and getattr(self, "_owns_depth_reader", True):
                self._depth_reader.shutdown(wait=True)
            if self._owns_pool:
                self.pool.shutdown(wait=True)
            self.cam.close()
            self._close_readings()
            self.flush_track_log()

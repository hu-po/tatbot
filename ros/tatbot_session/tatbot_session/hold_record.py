"""First wrist-gauge exposure and the fitted page it was compared with, for offline replay."""
from __future__ import annotations

import io
import json
import logging
import threading
from pathlib import Path

import numpy as np

from tatbot_session import curved

# At most two first reads can retain clouds on behalf of a slow disk. No joins, including at landing.
_slots = threading.BoundedSemaphore(2)
_publish_lock = threading.Lock()   # writers only
_NO_CHART = object()   # skin_tilt, skin_gap and patch export never use the unfolded chart
MAX_PATCH_BYTES = 1_000_000
RESOLUTION_M = 20e-6


def _finite(value) -> float | None:
    return float(value) if value is not None and np.isfinite(value) else None


def _unsigned(values):
    return values.astype(np.min_scalar_type(int(values.max(initial=0))))


def _save(path, patch, surface, tip, turn, fit, context=None):
    """All compression and support searches run on the writer. Preserve the gauge's point order."""
    from scipy.spatial import cKDTree

    origin = patch.min(axis=0)
    offsets = np.rint((patch - origin) / RESOLUTION_M)
    arrays = {"origin_m": origin, "resolution_m": RESOLUTION_M, "xyz": _unsigned(offsets)}
    if context is not None:
        arrays["read"] = json.dumps(context)
    if surface is not None:
        field = surface.height
        arrays.update(extent_m=field.extent, coeffs=field.coeffs, stiffness=field.stiffness)
        if field.support_extent is not None:
            arrays["support_extent_m"] = field.support_extent
        if turn is not None:
            arrays["camera_tilt_rad"] = np.asarray(turn)
        # Preserve extent membership exactly. One changed sample can move the index of
        # every point in skin_gap's 200-point subsample even at micrometre resolution.
        local = curved._local(surface.base, curved.untilt(surface.base, patch, tip, turn))
        extent = np.asarray(field.measured_extent)
        near = np.any(np.minimum(abs(local[:, :2] - extent[:2]), abs(local[:, :2] - extent[2:])) < RESOLUTION_M, axis=1)
        if near.any():
            arrays.update(edge_index=np.flatnonzero(near), edge_base_m=patch[near])
        if fit is not None:
            base, holds = fit
            previous = [curved._local(base, curved.untilt(base, h["patch"], h["tip"], turn))[:, :2]
                        for h in holds if len(h["patch"])]
            if previous:
                # Every sample's distance to the earlier holds actually fitted (including retries).
                distance = cKDTree(np.concatenate(previous)).query(local[:, :2])[0]
                arrays["support_distance"] = _unsigned(np.ceil(distance / RESOLUTION_M))
    archive = io.BytesIO()
    np.savez_compressed(archive, **arrays)
    with _publish_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            return   # a repeated identifier cannot replace its first exposure
        used = sum(p.stat().st_size for p in path.parent.iterdir() if p.suffix in (".npz", ".tmp"))
        if used + archive.tell() >= MAX_PATCH_BYTES:
            logging.getLogger(__name__).warning("hold patch budget exhausted at %s", path)
            return
        partial = path.with_suffix(".tmp")
        try:
            partial.write_bytes(archive.getbuffer())
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)


def load_patch(path):
    """First-read base points in metres and their nearest prior patch distances (None without support)."""
    with np.load(path, allow_pickle=False) as data:
        points = data["origin_m"] + data["xyz"] * data["resolution_m"]
        if "edge_index" in data:
            points[data["edge_index"]] = data["edge_base_m"]
        distance = data["support_distance"] * data["resolution_m"] if "support_distance" in data else None
    return points, distance


def _write(path, *args):
    try:
        _save(path, *args)
    except Exception as error:  # optional artifact, e.g. ENOSPC
        logging.getLogger(__name__).warning("hold patch %s unavailable: %s", path, error)
    finally:
        _slots.release()


def _submit(directory, read, patch, surface, tip, turn, fit):
    name = Path("hold-patches") / f"s{read['setup_index']}-t{read['touch']}-{read['t']:.9f}.npz"
    keys = ("setup_index", "touch", "side_step", "height_step", "first_attempt", "t", "xy", "tcp", "point", "prior", "by",
            "field_index", "base_from_page", "skin_tilt_rad", "skin_gap_m", "nearest_hold_m")
    context = {k: read[k] for k in keys if k in read}
    if not _slots.acquire(blocking=False):
        return None
    try:
        threading.Thread(target=_write, args=(directory / name, patch, surface, tip, turn, fit, context),
                         name="hold-patch", daemon=True).start()
    except RuntimeError:
        _slots.release()
        raise
    return str(name)


def observe(ex, read, touch, xy, side, step, *, prior=None, defer=False):
    """Freeze the page and patch at exposure. An interrupted hold finishes its calculation after retract."""
    try:
        return _observe(ex, read, touch, xy, side, step, prior, defer)
    except Exception as error:
        logging.getLogger(__name__).warning("touch %s record unavailable: %s", touch, error)
        return None


def _unread(ex, touch, xy, prior, field, field_index, info):
    # The gauge list supplies the fit: only successful gauge reads belong in it.
    missed = dict(touch=touch, t=ex.clock.now(), xy=list(map(float, xy)), **info)
    if prior is not None:
        missed["prior"] = np.asarray(prior).tolist()
    if field is not None:
        missed.update(skin_tilt_rad=None, skin_gap_m=None, nearest_hold_m=None,
                      base_from_page=ex.used().tolist(), field_index=field_index)
    ex.page_record.setdefault("gauge_unread", []).append(missed)


def _earlier_xy(fit, touches, base, turn):
    """Earlier holds in the fitted field's XY plane (falling back to recorded xy without a 3D point)."""
    if fit is not None:
        fit_base, holds = fit
        return [curved._local(fit_base, curved.untilt(fit_base, [h["point"]], h.get("tip"), turn))[0, :2]
                if h.get("point") is not None else np.asarray(h["xy"], float)[:2]
                for h in holds if h.get("point") is not None or "xy" in h]
    return [curved._local(base, [h["contact"]])[0, :2]
            if h.get("contact") is not None else np.asarray(h["xy"], float)[:2]
            for h in touches if h.get("contact") is not None or "xy" in h]


def _observe(ex, read, touch, xy, side, step, prior, defer):
    info = {"setup_index": ex.page_record.get("setup_index", 0), "side_step": side, "height_step": step,
            "first_attempt": side == 0 and step == 0}
    field = ex.surface_field
    field_index = (ex.page_record.get("surface") or {}).get("field_index")
    if read is None:
        _unread(ex, touch, xy, prior, field, field_index, info)
        return None
    read.update(info)
    patch = ex._patches.get(touch)
    if field is None and patch is None:
        return None
    # Each fit replaces these inputs. Never unfold a chart here: hold metrics use base and height alone.
    base = ex.used() if field is not None else None
    fit, turn = ex._hold_fit, ex.skin_tilt()
    touches = () if fit is not None else tuple(ex.page_record.get("touches", ()))
    directory = ex.run_dir
    cached_tilt = "skin_tilt_rad" in read
    if base is not None:
        read["skin_tilt_rad"] = _finite(read.get("skin_tilt_rad")) if cached_tilt else None
        read.update(base_from_page=base.tolist(), field_index=field_index, skin_gap_m=None, nearest_hold_m=None)

    def finish():
        from tatbot_motion.surface import PageSurface

        try:
            surface = PageSurface(base, field, _NO_CHART) if field is not None else None
            tip = np.asarray(read["tcp"])[:3, 3] if "tcp" in read else None
            if surface is not None:
                point = curved.untilt(base, [read["point"]], tip, turn)
                foot = curved._local(base, point)[0, :2]
                distances = [d for at in _earlier_xy(fit, touches, base, turn)
                             if (d := _finite(np.linalg.norm(foot - at))) is not None]
                read["nearest_hold_m"] = min(distances, default=None)
                skin = curved.untilt(base, patch, tip, turn) if patch is not None else np.empty((0, 3))
                if not cached_tilt:
                    read["skin_tilt_rad"] = _finite(curved.skin_tilt(surface, skin))
                read["skin_gap_m"] = _finite(curved.skin_gap(surface, skin))
            if info["first_attempt"] and directory is not None and patch is not None and len(patch):
                read["first_patch"] = _submit(directory, read, patch, surface, tip, turn, fit)
        except Exception as error:  # optional evidence cannot replace a watch or cancellation exception
            logging.getLogger(__name__).warning("touch %s record incomplete: %s", touch, error)

    if defer:
        return finish
    finish()
    return None


def print_support(role, tile, result, decoded):
    """The accepted or rejected fit's printed centres, in stencil.bent's weaker direction."""
    fit = result or {}
    ids = fit.get("ids", [])
    span = None
    if ids and getattr(tile, "corners", None):
        try:
            centres = np.array([np.asarray(tile.corners[i]).mean(axis=0) for i in ids])
            span = _finite(np.sqrt(max(0., np.linalg.eigvalsh(np.cov(centres.T))[0]))) if len(centres) > 1 else 0.
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
            pass   # the fit still supplies its vote when its printed span is unavailable
    return {"role": role, "map_decoded_ids": sorted(int(i) for i in decoded), "ids": ids,
            "marker_span_m": span, "lifted": bool(fit.get("lifted")), "fit_radius_m": _finite(fit.get("fit_radius_m"))}


def aborted(ex, reason, op=None):
    """Capture which page stopped, without delaying its retract for the missing tilt or any I/O."""
    row = {"event": "page_aborted", "arm": ex.arm, "reason": str(reason), "page": ex.page_record,
           "t": round(ex.clock.utc(), 3), "t_clock": round(ex.clock.now(), 6)}
    if op is not None:
        row["op"] = op
    ex._stopped_page = row, getattr(reason, "finish_hold", None)


def after_retract(ex):
    """Finish the stopped read before the wait or any refit, and freeze the page for the ledger."""
    if ex._stopped_page is None:
        return
    (row, pending), ex._stopped_page = ex._stopped_page, None
    if pending is not None:
        pending()
    try:
        ex._aborted_pages.append(json.dumps(row, sort_keys=True) + "\n")
    except (TypeError, ValueError) as error:
        logging.getLogger(__name__).warning("aborted page record unavailable: %s", error)

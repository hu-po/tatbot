"""Register a fixed overhead camera against moving wrist tags and a stationary stereo target.

All coordinates are metres. Fit in the overhead colour frame with fixed optics and FK.
Reserve whole wrist views and a closing observation. A second placement is an optional diagnostic.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from tatbot_calib import register

# The hub stickers share mounting error. Balance the two sets of image observations
# rather than giving the stickers ever more weight as a tour adds views.
METHOD = "corner-rms-stereo-xyz/3"
DEPTH_SIGMA_M = 0.0015
MIN_BASELINE_M = 0.10
MAX_XY_MM = 3.0
MAX_Z_MM = 3.0
MAX_RAY_GAP_M = 0.003


def triangulate(views, *, count=4):
    """Midpoints of the shortest segments between corresponding D405 colour rays."""
    import cv2

    origins, rays = [], []
    for view in views:
        pose = np.asarray(view["base_from_camera"])
        xy = cv2.undistortPoints(np.asarray(view["pixels"], float).reshape(count, 1, 2),
                                 np.asarray(view["k"], float), np.asarray(view["dist"], float))[:, 0]
        origins.append(pose[:3, 3])
        rays.append(np.c_[xy, np.ones(count)] @ pose[:3, :3].T)
    a, b = origins
    points, gaps = [], []
    for u, v in zip(*rays, strict=True):
        (s, t), _, rank, _ = np.linalg.lstsq(np.column_stack([u, -v]), b - a, rcond=None)
        if rank != 2 or min(s, t) <= 0:
            raise ValueError("degenerate or backwards stereo rays")
        left, right = a + s * u, b + t * v
        points.append((left + right) / 2)
        gaps.append(np.linalg.norm(left - right))
    if not np.isfinite(gaps).all() or max(gaps) > MAX_RAY_GAP_M:
        raise ValueError(f"stereo ray gap {max(gaps) * 1000:.2f} mm")
    return np.array(points), float(max(gaps))


def solve(hub, k, dist, initial, site):
    """Fit one rigid pose to the same image and metric quantities used by verification.

    The hub solve already rejects whole outlying sightings. Use mean squared
    corner distance per image group so extra views cannot drown out range.
    Compare the observed D555 center in all three base coordinates against
    stereo. Reserve native D405 depth for the independent acceptance check.
    """
    xyz = np.concatenate([s["points"] for s in hub])
    uv = np.concatenate([s["pixels"] for s in hub])
    corners = np.asarray(site["corners"])
    point = np.asarray(site["optical_center"])
    center = corners.mean(axis=0)

    def transform(x):
        m = np.eye(4)
        m[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
        m[:3, 3] = x[3:]
        return m

    def residuals(x):
        m = transform(x)
        moving = register._project(m, xyz, k, dist) - uv
        fixed = register._project(m, corners, k, dist) - site["pixels"]
        observed = m[:3, :3].T @ (point - m[:3, 3])
        metric = observed - center
        return np.r_[moving.ravel() / np.sqrt(len(moving)), fixed.ravel() / np.sqrt(len(fixed)),
                     metric / DEPTH_SIGMA_M]

    seed = np.r_[Rotation.from_matrix(initial[:3, :3]).as_rotvec(), initial[:3, 3]]
    fit = least_squares(residuals, seed, x_scale="jac")
    if not fit.success or np.linalg.matrix_rank(fit.jac) < 6:
        raise ValueError("joint registration failed to converge or is underconstrained")
    return transform(fit.x)


def score(transform, site, k, dist):
    corners = np.asarray(site["corners"])
    xyz = transform[:3, :3].T @ (site["optical_center"] - transform[:3, 3])
    delta = (xyz - corners.mean(axis=0)) * 1000
    pixels = register._project(transform, corners, k, dist) - site["pixels"]
    # Older drift references replay the original score without a separate native center.
    diagnostic = {}
    if "depth_center" in site:
        shift = transform[:3, :3].T @ (np.asarray(site["depth_center"]) - site["optical_center"])
        diagnostic["overhead_depth_minus_corners_mm"] = (shift * 1000).tolist()
    return {**diagnostic, "delta_mm": delta.tolist(), "xy_mm": float(np.linalg.norm(delta[:2])),
            "depth_mm": float((xyz[2] - site["depth_z"]) * 1000),
            "corner_rms_px": float(np.sqrt(np.mean(np.sum(pixels ** 2, axis=1))))}


def checks(score, width):
    why = []
    if not 0 <= score["xy_mm"] <= MAX_XY_MM:
        why.append(f"palette lateral error {score['xy_mm']:.2f} mm exceeds {MAX_XY_MM:g} mm")
    if not all(abs(z) <= MAX_Z_MM for z in (score["delta_mm"][2], score["depth_mm"])):
        why.append(f"palette stereo or depth height error exceeds {MAX_Z_MM:g} mm")
    if not 0 <= score["corner_rms_px"] <= register.MAX_MEDIAN_PX * register.px_scale(width):
        why.append(f"palette corner RMS {score['corner_rms_px']:.2f} px")
    return why


def metrics(report, site, installed, hub_only, k, dist, kept):
    """Keep the same wrist gates and show whether adding the tabletop fixed its error."""
    fitted = np.asarray(report["camera_from_base"])
    report["joint"] = {"method": METHOD, "site": site, "installed": score(installed, site, k, dist),
                       "hub_camera_from_base": hub_only.tolist(),
                       "hub_only": score(hub_only, site, k, dist), "candidate": score(fitted, site, k, dist),
                       "installed_hub_px": float(np.median(register.residuals(installed, kept, k, dist)))}
    report["refused"].extend(checks(report["joint"]["candidate"], report["fit"]["width_px"]))


def source(run, experiment, *, adopt=True):
    """Bind the frozen candidate to this rig and require a genuinely new location before motion."""
    import json

    from tatbot_motion import station

    report = json.loads((run / "report.json").read_text())
    if report["refused"] or report["adopted"] or "verification" in report or "joint" not in report or register.gates(report):
        raise ValueError("verification needs a passing, uninstalled joint registration run")
    if report["joint"].get("method") != METHOD:
        raise ValueError("repeat training with optical palette corners before verification")
    first = report.get("stationary", report["joint"])["site"]
    if first["binding"] != experiment.binding:
        raise ValueError("registration, optics, palette, tool or joint offsets changed since the fit")
    age = station.parse_utc(experiment.fix.measured_utc) - station.parse_utc(first["measured_utc"])
    if not age > 0:
        raise ValueError("verification needs a newer station measurement")
    if adopt and age > station.MAX_AGE_S:
        raise ValueError("adoption requires verification within the station measurement window")
    initial = np.linalg.inv(experiment.installed) @ np.r_[first["optical_center"], 1.]
    if np.linalg.norm(initial[:2] - experiment.tag[:2, 3]) < MIN_BASELINE_M:
        raise ValueError(f"move the palette tag at least {MIN_BASELINE_M * 1000:g} mm from the training location")
    return report


def verify(report, site, installed, bundle, run_id, *, withheld=None):
    """Score the unchanged candidate. No refit on this observation."""
    k, dist, intr = register._bundle_optics(bundle)
    if bundle["bundle_id"] != report["bundle_id"] or site["binding"]["bundle"] != report["bundle_id"]:
        raise ValueError("camera bundle changed")
    m = np.asarray(report["camera_from_base"])
    candidate, previous = score(m, site, k, dist), score(installed, site, k, dist)
    check = {"training_run": run_id, "site": site, "candidate": candidate, "installed": previous}
    report["verification" if withheld is None else "stationary"] = check
    report["refused"].extend(checks(candidate, intr["width"]))
    if not candidate["xy_mm"] < previous["xy_mm"]:
        report["refused"].append("withheld palette XY did not improve over the installed registration")
    median = report["hold_out"]["median_px"]
    improved = median is not None and median < report["joint"]["installed_hub_px"]
    if withheld is not None:
        check["mode"] = "stationary"
        hub = check["hub"] = hub_check(withheld, m, installed, k, dist)
        scale = register.px_scale(intr["width"])
        if not (hub["median_px"] <= register.MAX_MEDIAN_PX * scale and hub["p95_px"] <= register.MAX_P95_PX * scale):
            report["refused"].append("withheld hub corner residuals exceed registration limits")
        improved = improved and hub["median_px"] < hub["installed_median_px"]
    if not improved:
        report["refused"].append("withheld hub views did not improve over the installed registration")


def hub_check(withheld, candidate, installed, k, dist):
    """Score every reserved corner, including any outliers, on exactly the same observations."""
    errors = register.residuals(candidate, withheld, k, dist)
    xy = np.array([s["tcp"][:2, 3] for s in withheld])
    span = np.linalg.norm(xy[:, None] - xy, axis=2).max()
    return {"holds": sorted({s["hold"] for s in withheld}), "observations": len(withheld),
            "span_mm": float(1000 * span), "median_px": float(np.median(errors)),
            "p95_px": float(np.percentile(errors, 95)), "max_px": float(np.max(errors)),
            "installed_median_px": float(np.median(register.residuals(installed, withheld, k, dist)))}


def split_views(sightings):
    """Reserve the widest pair in XY and sample the rest in tour order, without looking at residuals."""
    views = register.pose_views([s["tcp"] for s in sightings])
    xy = {}
    for s, view in zip(sightings, views, strict=True):
        xy.setdefault(view, s["tcp"][:2, 3])
    count = (len(xy) + 4) // 5
    if count < 3 or len(xy) - count < register.MIN_HOLDS:
        raise ValueError("too few distinct wrist poses after reserving verification views")
    points = np.array(list(xy.values()))
    distances = np.linalg.norm(points[:, None] - points, axis=2)
    if not distances.max() >= MIN_BASELINE_M:
        raise ValueError("need a wider wrist tour for verification (100 mm in XY)")
    reserved = set(np.unravel_index(distances.argmax(), distances.shape))
    rest = [v for v in xy if v not in reserved]
    reserved.update(rest[i] for i in np.linspace(0, len(rest) - 1, count - 2, dtype=int))
    train, withheld = [], []
    for sighting, view in zip(sightings, views, strict=True):
        (withheld if view in reserved else train).append(sighting)
    return train, withheld, count


def stationary(arm, bundle, sightings, target, sites, installed, run_id):
    """Split by whole poses before outlier rejection. A repeated pose cannot vote on both sides."""
    opening, closing = sites
    if opening["binding"] != closing["binding"] or opening["binding"]["bundle"] != bundle["bundle_id"]:
        raise ValueError("registration binding changed during capture")
    train, withheld, count = split_views(sightings)
    report = register.fit(arm, bundle, True, train, target, opening, installed)
    verify(report, closing, installed, bundle, run_id, withheld=withheld)
    report["stationary"]["hub"]["poses"] = count
    if any(not report["per_tag"][str(s["tag"])]["poses"] for s in withheld):
        report["refused"].append("a withheld wrist tag has no training views")
    return report


def validate(ns, run, experiment):
    import json
    import shutil

    training = register.run_path(ns.verify)
    report = source(training, experiment, adopt=ns.adopt)
    bundle = json.loads((training / "calibration.json").read_text())
    try:
        experiment.stereo()
    finally:
        print(f"# landed: {experiment.cal.rig.land()}", flush=True)
    site = experiment.finish()
    verify(report, site, experiment.installed, bundle, training.name)
    shutil.copy2(training / "calibration.json", run.dir / "calibration.json")
    name = f"arm-registration-{ns.arm}.json"
    record = json.loads((training / name).read_text())
    if record["world_from_arm_base"] != report["camera_from_base"] or record["arm"] != ns.arm:
        raise ValueError("registration candidate does not match the training result")
    record["rig"]["verification"] = run.dir.name
    record["joint"]["verification"] = report["verification"]
    (run.dir / name).write_text(json.dumps(record, indent=2) + "\n")
    if ns.adopt and not report["refused"]:
        report["adopted"] = register.adopt(run.dir, ns.arm, True)
    (run.dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    register.summarize(report, run.dir)
    return 3 if report["refused"] else 0

"""Paired hand-eye candidate from a stationary tag. No touch, joint fit or installation."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from tatbot_calib import joint_registration, paired_route, relative_depth, wristcam


class BorderRetry:
    """Retry missed quads with padding, then local illumination correction on real pixels."""

    def __init__(self, detector):
        self.detector = detector
        self.normalized_hits = 0

    def _padded(self, camera, frame, stamp):
        import cv2

        # OpenCV can reject an oblique quad well inside its threshold radius.
        # Give the search a full window, independent of the real-pixel margin.
        pad = self.detector.config.adaptive_window_max
        work = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        return self.detector.detect(camera, work, stamp, crop_offset=(-pad, -pad), full_shape=frame.shape[:2])

    def detect(self, camera, frame, stamp):
        found = self.detector.detect(camera, frame, stamp)
        if found:
            return found
        pad = self.detector.config.adaptive_window_max // 2
        retry = self._padded(camera, frame, stamp)
        limit = np.array(frame.shape[1::-1]) - pad
        if any(np.any(d.corners_px < pad) or np.any(d.corners_px >= limit) for d in retry):
            return []
        if retry:
            return retry
        recovered = self._shadow(camera, frame, stamp, pad)
        self.normalized_hits += len(recovered)
        return recovered

    def _shadow(self, camera, frame, stamp, pad):
        """Use local contrast to propose an ID. Measure all four edges in the original image."""
        import dataclasses

        import cv2
        from fiducials.detector import refine_edges

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        window = self.detector.config.adaptive_window_max
        # Division amplifies sensor noise in a shadow. Smooth only the decoder input.
        smooth = cv2.GaussianBlur(gray, (3, 3), 0)
        background = cv2.blur(smooth, (window, window))
        normalized = cv2.divide(smooth, np.maximum(background, 1), scale=128.0)
        hits = self.detector.detect(camera, normalized, stamp) or self._padded(camera, normalized, stamp)
        if len(hits) != 1:
            return []
        corners = refine_edges(gray, hits[0].corners_px)
        if corners is None or np.any(corners < pad) or np.any(corners >= np.array(gray.shape[::-1]) - pad):
            return []
        side = float(np.mean(np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)))
        if not np.isfinite(corners).all() or side < self.detector.config.min_side_px:
            return []
        return [dataclasses.replace(hits[0], corners_px=corners, side_px=side)]


def _pose(x):
    return wristcam._pose(Rotation.from_rotvec(x[3:]).as_matrix(), x[:3])


def _check_schedule(rows):
    if not rows:
        raise ValueError("missing paired observations")
    first, last = rows[0]["heading_deg"], rows[-1]["heading_deg"]
    expected = [(yaw, h, t, g) for yaw, h, t, g in paired_route.schedule(first, last) if g]
    actual = [(r["heading_deg"], r["height_mm"], r["tilt_deg"], r["group"]) for r in rows]
    if abs(first - last) != 90 or actual != expected:
        raise ValueError("incomplete paired wrist schedule")


class _Observations:
    def __init__(self, rows, roles, with_depth=True):
        self.rows = rows
        self.base = np.array([row["base_from_mount"] for row in rows])
        self.inverse = np.linalg.inv(self.base)
        self.optics = []
        self.pixels = []
        centers, variances = [], []
        for i, role in enumerate(roles):
            views = [row["views"][i] for row in rows]
            k, dist = np.array(views[0]["k"]), np.array(views[0]["dist"])
            if any(
                v["role"] != role or not np.array_equal(k, v["k"]) or not np.array_equal(dist, v["dist"])
                for v in views
            ):
                raise ValueError("changed role or intrinsics during paired calibration")
            self.optics.append((k, dist))
            self.pixels.append([v["pixels"] for v in views])

            if not with_depth:
                continue
            native = [v["native"] for v in views]
            xyz = np.array([d["center_m"] for d in native], float)
            spread = np.array([d["rms_m"] for d in native], float)
            if not (xyz.shape == (len(views), 3) and np.isfinite(xyz).all() and (xyz[:, 2] > 0).all()
                    and np.isfinite(spread).all() and (spread >= 0).all()):
                raise ValueError("invalid native tag measurement")
            centers.append(np.c_[xyz, np.ones(len(views))])
            # Express the independent range measurements in pixel-equivalent
            # units at their measured depths. Downweight noisy patches.
            scatter = np.maximum(1.0, spread / joint_registration.DEPTH_SIGMA_M)
            variances.append((scatter * xyz[:, 2] / k[0, 0]) ** 2)
        self.native = None
        if not with_depth:
            return
        self.native = np.stack(centers)
        self.pair_scale = np.sqrt(np.sum(variances, axis=0))[:, None]

    def depth_delta(self, eyes):
        # Both centers should coincide in the mount. No FK or overhead prior,
        # and no extra votes for a camera with a denser depth image.
        left, right = self.native @ eyes.transpose(0, 2, 1)
        return left[:, :3] - right[:, :3]

    def errors(self, eyes, tag, corners):
        return self.project_errors(eyes, self.inverse @ tag @ corners)

    def project_errors(self, eyes, points):
        import cv2

        residuals = []
        for i, (k, dist) in enumerate(self.optics):
            pc = (np.linalg.inv(eyes[i]) @ points)[:, :3].transpose(0, 2, 1)
            if np.any(pc[:, :, 2] <= 0.0):
                raise ValueError("paired tag behind camera")
            uv = cv2.projectPoints(
                np.ascontiguousarray(pc.reshape(-1, 3)), np.zeros(3), np.zeros(3), k, dist
            )[0]
            residuals.append(uv.reshape(-1, 4, 2) - self.pixels[i])
        return np.array(residuals)

    def score(self, eyes, tag, corners):
        centers, gaps, edges, ranges = [], [], [], []
        camera_from_mount = np.linalg.inv(eyes)
        for base, row in zip(self.base, self.rows, strict=True):
            views = [dict(v, base_from_camera=eye) for eye, v in zip(eyes, row["views"], strict=True)]
            points, gap = joint_registration.triangulate(views)
            # Stereo shape and optical Z depend only on the relative pose.
            mid = np.r_[points.mean(axis=0), 1.0]
            centers.append((base @ mid)[:3])
            ranges.append((camera_from_mount @ mid)[:, 2])
            edges.append(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1))
            gaps.append(gap)
        delta = (np.array(centers) - tag[:3, 3]) * 1000
        errors = self.errors(eyes, tag, corners)
        depth = {}
        if self.native is not None:
            depth = self._depth_scores(eyes, ranges)
        return {
            **depth,
            "count": len(centers),
            "steps": [row["step"] for row in self.rows],
            "stereo_edges_mm": (1000 * np.array(edges)).tolist(),
            "corner_rms_px": np.sqrt(np.mean(np.sum(errors**2, axis=-1), axis=(1, 2))).tolist(),
            "center_rms_mm": float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
            "worst_center_mm": float(np.max(np.linalg.norm(delta, axis=1))),
            "max_ray_gap_mm": float(max(gaps) * 1000),
            "delta_mm": delta.tolist(),
        }

    def _depth_scores(self, eyes, ranges):
        depth_gap = 1000 * np.linalg.norm(self.depth_delta(eyes), axis=1)
        axial = 1000 * (self.native[:, :, 2] - np.asarray(ranges).T)
        return {
            "native_minus_stereo_z_mm": {
                v["role"]: values.tolist() for v, values in zip(self.rows[0]["views"], axial, strict=True)
            },
            "depth_gap_mm": depth_gap.tolist(),
            "depth_gap_rms_mm": float(np.sqrt(np.mean(depth_gap**2))),
        }


def _solve(train, installed, seed, corners, *, mode):
    def unpack(x):
        # Work in local increments so an off-center world origin cannot
        # make the first robust least-squares step cross the camera plane.
        tag = seed @ _pose(x[-6:])
        return (installed if mode == "fixed" else _pose(x[:6]) @ installed), tag  # arm-model: not joints

    def residual(x):
        eyes, tag = unpack(x)
        return train.errors(eyes, tag, corners).ravel()

    blocks = {"fixed": 1, "common": 2}[mode]
    start = np.zeros(6 * blocks)
    scale = np.tile([0.005] * 3 + [0.03] * 3, blocks)
    fit = least_squares(residual, start, loss="soft_l1", f_scale=wristcam.OUTLIER_PX, x_scale=scale, max_nfev=150)
    if not fit.success or not np.isfinite(fit.x).all() or np.linalg.matrix_rank(fit.jac) < len(start):
        raise ValueError("paired wrist fit failed or was underconstrained")
    return unpack(fit.x)


def _checks(scores, roles):
    why = []
    for group, metrics in scores.items():
        old, new = metrics["installed"], metrics["candidate"]
        for role, rms in zip(roles, new["corner_rms_px"], strict=True):
            if not 0 <= rms <= wristcam.OUTLIER_PX:
                why.append(f"{group}: {role} corner RMS {rms:.2f} px")
        if group != "fit" and new["center_rms_mm"] > old["center_rms_mm"]:
            why.append(f"{group}: stereo center RMS worsened")

    return why


def _check_range(view, model):
    """Cross-check native optical Z using only this color image and the inventory edge."""
    import cv2

    k, dist = np.asarray(view["k"], float), np.asarray(view["dist"], float)
    uv = np.asarray(view["pixels"], float)
    try:
        ok, r, t = cv2.solvePnP(model, uv, k, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or not np.isfinite(t).all() or t[2, 0] <= 0:
            return {"why": "invalid single-camera pose"}
        projected = cv2.projectPoints(model, r, t, k, dist)[0].reshape(4, 2)
    except cv2.error as error:
        return {"why": str(error)}
    if not np.isfinite(projected).all():
        return {"why": "invalid single-camera projection"}
    z = float(t[2, 0])
    native = float(view["native"]["center_m"][2])
    return {
        "pnp_z_m": z,
        "native_minus_pnp_z_mm": (native - z) * 1000,
        "native_to_pnp_ratio": native / z,
        "corner_rms_px": float(np.sqrt(np.mean(np.sum((projected - uv) ** 2, axis=1)))),
    }


def _relative(optics, pixels, model):
    """Fit second_from_first with a free square pose per pair. No arm or depth observations."""
    import cv2

    (k1, d1), (k2, d2) = optics
    first, second = np.asarray(pixels, np.float32)
    # With fixed intrinsics OpenCV does not use imageSize to initialize the cameras.
    rms, _, _, _, _, rotation, t, _, _ = cv2.stereoCalibrate(
        [model.astype(np.float32)] * len(first), list(first), list(second),
        k1.copy(), d1.copy(), k2.copy(), d2.copy(), (0, 0), flags=cv2.CALIB_FIX_INTRINSIC,
    )
    second_from_first = wristcam._pose(rotation, t.ravel())
    if not np.isfinite(second_from_first).all() or not np.isfinite(rms) or not np.linalg.norm(t):
        raise ValueError("invalid relative stereo solution")
    return second_from_first, float(rms)


def _optical(train, installed, seed, corners):
    """Freeze stereo before fitting the common transform from the pair to the tool."""
    import cv2

    try:
        relative, rms = _relative(train.optics, train.pixels, corners[:3].T)
    except cv2.error as exc:
        raise ValueError(f"optical stereo unavailable: {exc}") from exc
    initial = np.stack([installed[0], installed[0] @ np.linalg.inv(relative)])
    return _solve(train, initial, seed, corners, mode="common"), relative, rms


def _ranges(rows, model):
    return [
        {
            "group": row["group"], "step": row["step"],
            "measurements": {v["role"]: v["native"] for v in row["views"]},
            "range_check": {v["role"]: _check_range(v, model) for v in row["views"]},
        }
        for row in rows
    ]


def _device_scale(observations, role):
    groups = {}
    for item in observations:
        check = item["range_check"][role]
        if "why" in check:
            return {"why": check["why"]}
        groups.setdefault(item["group"], []).append(
            [check["pnp_z_m"], item["measurements"][role]["center_m"][2]])
    reference, native = np.asarray(groups["fit"]).T
    factor = float(np.median(reference / native))
    errors = {}
    for group, pairs in groups.items():
        reference, native = np.asarray(pairs).T
        errors[group] = {
            "raw_rms_mm": float(1000 * np.sqrt(np.mean((native - reference)**2))),
            "scaled_rms_mm": float(1000 * np.sqrt(np.mean((native * factor - reference)**2))),
        }
    return {"scale": factor, "scores": errors}


def _depth_report(observations, roles, scores):
    """One optical-axis scale per device. Never feed it back into the camera poses or live ranges."""
    why = [f"{g}: native depth disagreement worsened" for g, score in scores.items()
           if g != "fit" and score["candidate"]["depth_gap_rms_mm"] > score["installed"]["depth_gap_rms_mm"]]
    for group, score in scores.items():
        if score["candidate"]["depth_gap_rms_mm"] > joint_registration.MAX_RAY_GAP_M * 1000:
            why.append(f"{group}: depth disagreement exceeds stereo tolerance")
    by_role = {role: _device_scale(observations, role) for role in roles}
    for role, row in by_role.items():
        if "why" in row:
            why.append(f"{role}: {row['why']}")
        for group, error in row.get("scores", {}).items():
            if group != "fit" and error["scaled_rms_mm"] > error["raw_rms_mm"]:
                why.append(f"{role}: scale worsened {group} range")
    return {"diagnostic_only": True, "by_role": by_role, "why": why}


def calibrate(rows, binding, seed):
    """Only the training pairs determine either tag pose. Score the other groups as recorded."""
    from fiducials import tag_model_corners

    _check_schedule(rows)
    roles = list(binding["eyes"])
    installed = np.array([binding["eyes"][role][1] for role in roles])
    if len(roles) != 2 or any(len(row["views"]) != 2 for row in rows):
        raise ValueError("paired calibration needs two wrist cameras")
    refusals = [v["depth_refusal"] for row in rows for v in row["views"] if "depth_refusal" in v]
    if any("native" not in v and "depth_refusal" not in v for row in rows for v in row["views"]):
        raise ValueError("missing native depth measurement")
    model = tag_model_corners(binding["palette"]["edge_m"])
    corners = np.c_[model, np.ones(4)].T
    groups = {
        g: _Observations([r for r in rows if r["group"] == g], roles, not refusals)
        for g in ("fit", "distance", "heading")
    }
    for group in groups.values():
        for a, b in zip(group.optics, groups["fit"].optics, strict=True):
            if not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])):
                raise ValueError("changed intrinsics between paired conditions")
    # Depth correspondence cannot constrain a common shift along an unvaried axis.
    rotations = groups["fit"].base[:, :3, :3]
    if np.linalg.matrix_rank((rotations - rotations[0]).reshape(-1, 3), tol=1e-3) < 3:
        raise ValueError("need independent wrist rotations for paired calibration")
    baseline = _solve(groups["fit"], installed, seed, corners, mode="fixed")
    candidate, relative, rms = _optical(groups["fit"], installed, seed, corners)
    scores = {
        g: {"installed": data.score(*baseline, corners), "candidate": data.score(*candidate, corners)}
        for g, data in groups.items()
    }
    eyes, tag = candidate
    mounts = {role: eye.tolist() for role, eye in zip(roles, eyes, strict=True)}
    why = _checks(scores, roles)
    observations = [] if refusals else _ranges(rows, model)
    unavailable = {"diagnostic_only": True, "why": refusals}
    depth = unavailable if refusals else _depth_report(observations, roles, scores)
    diagnostic = unavailable if refusals else relative_depth.report(groups, installed, corners, relative)
    return {
        "schema": "tatbot.paired-wrist/3",
        "method": "fixed-optical-stereo/1",
        "depth_method": "native-plane-pair/1",
        "depth_observations": observations,
        "depth": depth,
        "binding": binding,
        "adopted": False,
        "mount_from_camera": mounts,
        "base_from_tag": tag.tolist(),
        "installed_base_from_tag": baseline[1].tolist(),
        "scores": scores,
        "staged_stereo": {
            "roles": roles, "second_from_first": relative.tolist(), "reprojection_rms_px": rms,
            "relative_depth": diagnostic,
            "mount_from_camera": mounts, "base_from_tag": tag.tolist(),
            "scores": {g: score["candidate"] for g, score in scores.items()}, "why": why,
        },
        "why": why,
    }

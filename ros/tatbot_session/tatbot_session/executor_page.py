"""Page setup, wrist locate, gauge holds, and surface fitting mixin for ArmExecutor."""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import math
import numbers
import os
import threading
from pathlib import Path

import numpy as np
from tatbot_contracts.ros_program import works_on_person
from tatbot_description import names

from tatbot_session import (
    closeup,
    config,
    curved,
    gauge,
    geometry,
    hold_record,
    limb_constellation,
    ready,
    rules,
    state,
    track,
)
from tatbot_session.executor_common import (
    Cancelled,
    P,
    SheetMoved,
    _HoldPlacement,
    _median_move,
    _median_pose,
    _past,
    _SurfaceFit,
    _yaw,
    publish,
    setup_dir,
)
from tatbot_session.ports import Event


class _PageMixin:
    # --- page ----------------------------------------------------------------------------------
    PAGE_FIRST_WAIT_S = 10.0   # a page message after a stack restart; page.wait_s extends it for a lost print
    LIMB_PATCH_WAIT_S = 60.0   # a person turning a limb until the overhead sees its other sticker patch

    def _wait_page(self, ledger=None, clear: bool = False, last: dict | None = None, *,
                   after_retract: bool = False) -> tuple[np.ndarray, dict] | None:
        """The overhead's fresh pose of the page and its info, waited for; refused (RuntimeError) without one. `clear`
        (a page it places mid-draw): one measured once the arm cleared its view, as at a first setup (over it: 11.5 deg).
        With `last` (_last_page: the wrist can place the page) PAGE_FIRST_WAIT_S more at most, and None without one."""
        max_lost_s = float(self.stack["page"].get("max_lost_s", 5.0))
        wait_s = min(float(self.stack["page"].get("wait_s", self.PAGE_FIRST_WAIT_S)),
                     2 * self.PAGE_FIRST_WAIT_S if last else np.inf)
        clear_view = functools.partial(self.clear_view, after_retract=True) if after_retract else self.clear_view
        if clear:
            clear_view(ledger)
        since = self.clock.now() if clear else None
        camera = self.node.wait_camera_page(self.arm, timeout=min(wait_s, self.PAGE_FIRST_WAIT_S), max_lost_s=max_lost_s,
                                            since=since)
        stale = "no page pose yet" if camera is None else geometry.stale_page(camera[1], max_lost_s)
        if stale and wait_s > self.PAGE_FIRST_WAIT_S:
            self.event(Event.KIND_PAGE, f"{stale}: waiting up to {wait_s - self.PAGE_FIRST_WAIT_S:.0f} s more for "
                       "the cameras to measure it again")
            clear_view(ledger)
            camera = self.node.wait_camera_page(
                self.arm, timeout=wait_s - self.PAGE_FIRST_WAIT_S, max_lost_s=max_lost_s, since=since,
                should_stop=self.stopping)
            if self.stopping():
                raise Cancelled()
        stale = "no page pose" if camera is None else geometry.stale_page(camera[1], max_lost_s)
        if stale and last is not None:
            self.event(Event.KIND_PAGE, f"{stale}: the overhead reads no print, so the wrist and the gauge holds "
                       "place the page from the last one")
            return None
        if camera is None:
            raise RuntimeError(f"no page pose for {self.arm} (page.source {self.stack['page']['source']})")
        if stale:
            raise RuntimeError(f"{stale}; give the overhead cameras a clear view of the page, then draw again")
        return camera

    # A gel pad on the skin (`pad_m`, ros_program.pad_m) puts the lens that much over what the cameras and the stickers
    # place. The page in use is its top, so every standoff, ready pose, touch start and the plan-time depth bound count
    # from there; self.overhead and the stickers stay on the skin. A page measured by touches has its pad in it already.
    def _on_pad(self, skin: np.ndarray) -> np.ndarray:
        """The page on top of the goal's gel pad, from the page on the skin."""
        return skin @ geometry.translation([0.0, 0.0, self.pad_m]) if self.pad_m else skin

    def _pad_record(self) -> dict:
        return {"pad_m": self.pad_m} if self.pad_m else {}

    # A curved page starts on the overhead's pose of it, and its tilt is read from the print's markers: under
    # geometry.TILT_MARKERS that tilt is noise. Round a bottle the overhead read two 12 px markers in one frame of five:
    # one set-up's page 35 deg from the base's z put the first hold's skin 72 deg off it, its first hover 5.1 mm off and
    # the run set up again ("the sheet moved"), where the next, 20 deg the other way, drew (ros-draw, 2026-11-22). Such a
    # page starts level about the markers it read, whose place the tilt does not move; the holds read the skin's slope.
    # The sheet watch's reference (self.overhead) stays the overhead's own pose.
    def _level_start(self, cam: np.ndarray, found, kept) -> np.ndarray:
        """`cam`, the overhead's page (`found`) of a curved sheet not kept, level (geometry.level_page) when its newest
        marker reading holds under geometry.TILT_MARKERS markers (none counts as under), about the centroid of the
        corners read in the base (as _marks_over has them), else its origin; as it is otherwise."""
        count = len(self._marks_seen[-1]) if self._marks_seen else 0
        if not found or kept is not None or not self._curved() or count >= geometry.TILT_MARKERS:
            return cam
        base, pivot = self.node.base_from_world(self.arm), None
        corners = [geometry.corners_3d(c) for reading in self._marks_seen for c in reading.values()]
        if base is not None and corners:
            pts = np.concatenate(corners)
            pivot = (base @ np.c_[pts, np.ones(len(pts))].T)[:3].mean(axis=1)
        self.event(Event.KIND_PAGE, f"the overhead read {count} of the print's markers, under {geometry.TILT_MARKERS}: "
                   f"its page's tilt, {geometry.tilt_deg(cam):.1f} deg from the base's z, not believed; the page starts "
                   f"level about {'the markers it read' if pivot is not None else 'its centre'}")
        return geometry.level_page(cam, pivot)

    def _constellation_cfg(self, program: dict | None) -> dict:
        prog_cfg = ((program or {}).get("page") or {}).get("constellation") or {}
        stack_cfg = (self.stack.get("page") or {}).get("constellation") or {}
        return {**stack_cfg, **prog_cfg}

    def _constellation_fiducial_cfg(self) -> tuple[set[int], list[float], float]:
        """Load constellation AprilTag 36h11 ID pool and edge sizes from config/fiducials.json."""
        from tatbot_description import repo_root

        from tatbot_session.wrist_alignment import fiducial_config

        repo = Path(getattr(self, "repo", None) or repo_root(None))
        return fiducial_config(repo if (repo / "config" / "fiducials.json").is_file() else Path(repo_root(None)))

    @staticmethod
    def _detect_overhead_rgbd(
        shot: dict,
        base_from_world: np.ndarray,
        allowed_ids: set[int],
        edge_sizes_m: list[float],
    ) -> dict[int, np.ndarray]:
        """Fallback 2x-upscaled CLAHE + raw AprilTag 36h11 detection and 3D depth lifting on D555 RGB-D."""
        import cv2
        from tatbot_bridge import capture

        bgr, depth_m, meta = shot.get("image"), shot.get("depth_m"), shot.get("metadata")
        if bgr is None or depth_m is None or meta is None:
            return {}
        k, dist = capture.k_dist(capture.intrinsics_of(meta))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        detect = track._aruco_36h11_detector(min_perimeter=0.015)
        seen: dict[int, np.ndarray] = {}
        dups: set[int] = set()
        for img in (clahe.apply(up), up):
            corners, ids, _ = detect(img)
            if ids is not None:
                scaled = [c * 0.5 for c in corners]
                track._merge_constellation_pass(scaled, ids.ravel(), allowed_ids, seen, dups)
        for mid in dups:
            seen.pop(mid, None)
        return _PageMixin._lift_overhead_markers(seen, depth_m, k, dist, base_from_world, edge_sizes_m)

    @staticmethod
    def _lift_overhead_markers(
        seen_px: dict[int, np.ndarray],
        depth_m: np.ndarray,
        k: np.ndarray,
        dist: np.ndarray,
        base_from_world: np.ndarray,
        edge_sizes_m: list[float],
    ) -> dict[int, np.ndarray]:
        """Lift overhead 2D tag corners to 3D arm-base corners and filter implausible sticker geometry."""
        import cv2

        h, w = depth_m.shape[:2]
        lo_m = max(0.004, min(edge_sizes_m) * 0.45) if edge_sizes_m else 0.004
        hi_m = (max(edge_sizes_m) * 2.0) if edge_sizes_m else 0.045
        out: dict[int, np.ndarray] = {}
        t_bw = np.asarray(base_from_world, float)
        for mid, c_px in seen_px.items():
            zs = []
            for u, v in np.round(c_px).astype(int):
                patch = depth_m[max(v - 2, 0):min(v + 3, h), max(u - 2, 0):min(u + 3, w)]
                vals = patch[np.isfinite(patch) & (patch > 0.2) & (patch < 2.0)]
                zs.append(float(np.median(vals)) if len(vals) else np.nan)
            if not np.isfinite(zs).all():
                continue
            rays = cv2.undistortPoints(c_px.reshape(-1, 1, 2).astype(float), k, dist)[:, 0]
            pts_w = np.c_[rays, np.ones(4)] * np.asarray(zs)[:, None]
            pts_b = pts_w @ t_bw[:3, :3].T + t_bw[:3, 3]
            edges = np.linalg.norm(np.roll(pts_b, -1, axis=0) - pts_b, axis=1)
            min_e, max_e = float(edges.min()), float(edges.max())
            diag_mid_gap = float(np.linalg.norm(0.5 * (pts_b[0] + pts_b[2]) - 0.5 * (pts_b[1] + pts_b[3])))
            if (min_e >= lo_m and max_e <= hi_m
                    and (max_e / max(min_e, 1e-9)) <= 1.8
                    and diag_mid_gap <= 0.35 * max_e):
                out[int(mid)] = pts_b
        return out

    OVERHEAD_MAX_RANGE_M = 1.0

    def _overhead_max_range_m(self) -> float:
        const = ((getattr(self, "stack", None) or {}).get("page") or {}).get("constellation") or {}
        return float(const.get("max_overhead_range_m", self.OVERHEAD_MAX_RANGE_M))

    def _filter_overhead_corners(
        self,
        corners: dict,
        allowed_ids: set[int] | None,
        *,
        enrolled_ids: set[int] | None = None,
        log_drops: bool = True,
    ) -> dict[int, np.ndarray]:
        """Keep overhead markers within allowed/enrolled IDs and the arm workspace range."""
        valid_ids = allowed_ids
        if enrolled_ids:
            valid_ids = (valid_ids & enrolled_ids) if valid_ids else set(enrolled_ids)
        max_range_m = self._overhead_max_range_m()
        kept: dict[int, np.ndarray] = {}
        dropped: list[tuple[int, str]] = []
        for mid, c in corners.items():
            key = int(mid)
            if valid_ids is not None and key not in valid_ids:
                dropped.append((key, "unenrolled" if enrolled_ids else "unallowed"))
                continue
            arr = np.asarray(c, float)
            if arr.shape != (4, 3) or not np.all(np.isfinite(arr)):
                dropped.append((key, "nonfinite"))
                continue
            dist = float(np.linalg.norm(arr.mean(axis=0)))
            if dist > max_range_m:
                dropped.append((key, f"{dist:.2f}m>{max_range_m:.2f}m"))
                continue
            kept[key] = arr
        if dropped and log_drops and hasattr(self, "event"):
            sig = tuple(sorted(dropped))
            if self._overhead_strays_said != sig:
                self._overhead_strays_said = sig
                desc = ", ".join(f"{m} ({why})" for m, why in sig)
                self.event(Event.KIND_PAGE, f"constellation overhead dropped stray marker(s): {desc}")
        return kept

    def _either_reader(self, obs) -> dict[int, np.ndarray]:
        """An overhead reading's stickers as its detector or its curved-sticker model read them, the model at any
        page.track.curved_weight and weighed by it where both did: the detector alone read a still forearm's elbow
        sticker in 1 of 37 messages, and its wrist sticker under a window's reflection in none of 71, the model both in
        all (2026-12-26)."""
        weight = float((self.stack["page"].get("track") or {}).get("curved_weight", 0.0))
        return dataclasses.replace(obs, curved_weight=weight).blended().corners_base

    def _pool_constellation_overhead(
        self,
        node,
        allowed_ids: set[int],
        *,
        since: float | None,
        pool_s: float,
    ) -> dict[int, np.ndarray]:
        """Pool fresh `/tatbot/constellation_overhead` frames over `pool_s` seconds into per-marker medians."""
        poll_since = since if since is not None else self.clock.now() - 5.0
        deadline = self.clock.now() + pool_s
        while True:
            rows = node.measured_constellations(self.arm, poll_since)
            filtered_rows = [
                self._filter_overhead_corners(self._either_reader(row_obs), allowed_ids, log_drops=False)
                for _, row_obs in rows
            ]
            seen_ids = {m for frame in filtered_rows for m in frame}
            if self.clock.now() >= deadline or (len(rows) >= 3 and len(seen_ids) >= 6):
                break
            self.clock.sleep(0.1)
        buckets: dict[int, list[np.ndarray]] = {}
        together: set[tuple[int, int]] = set()
        for _, row_obs in rows:
            kept = self._filter_overhead_corners(self._either_reader(row_obs), allowed_ids)
            together |= {(a, b) for a in kept for b in kept}
            for m, c in kept.items():
                buckets.setdefault(m, []).append(c)
        found = {m: np.median(np.stack(vals, axis=0), axis=0) for m, vals in sorted(buckets.items())}
        for m, (true, apart) in self._misread_ids(found, {k: len(v) for k, v in buckets.items()}, together).items():
            del found[m]
            self.event(Event.KIND_PAGE, f"constellation overhead dropped {m}: it stands {apart * 1e3:.1f} mm from {true}, "
                       "read more often: one sticker misread")
        return found

    @staticmethod
    def _misread_ids(found: dict[int, np.ndarray], reads: dict[int, int],
                     together: set[tuple[int, int]]) -> dict[int, tuple[int, float]]:
        """`{id: (true id, metres apart)}`: ids read on another's sticker, nearer its centre than half its edge, less
        often than it and never in one picture with it (`together`: that is two stickers on skin that moved). Two stickers cannot overlap so; a misread code does (a neck's 210 read as 401, 2026-12-24)."""
        out = {}
        for m, c in found.items():
            for true, at in found.items():
                apart = float(np.linalg.norm(c.mean(axis=0) - at.mean(axis=0)))
                if reads[true] > reads[m] and (m, true) not in together and apart < 0.5 * float(np.linalg.norm(at[1] - at[0])):
                    out[m] = (true, apart)
        return out

    def _capture_constellation_overhead(
        self,
        allowed_ids: set[int],
        edge_sizes_m: list[float],
        *,
        since: float | None = None,
        timeout_s: float = 3.0,
        pool_s: float = 0.0,
    ) -> dict[int, np.ndarray]:
        """Acquire 3D base-frame overhead stickers from `/tatbot/constellation_overhead` or RGB-D fallback."""
        node = getattr(self, "node", None)
        if node is not None and hasattr(node, "wait_constellation_overhead"):
            obs = node.wait_constellation_overhead(self.arm, timeout_s, max_age_s=5.0, since=since)
            if obs is not None:
                if pool_s > 0.0 and hasattr(node, "measured_constellations") and hasattr(self, "clock"):
                    pooled = self._pool_constellation_overhead(node, allowed_ids, since=since, pool_s=pool_s)
                    if pooled:
                        return pooled
                filtered = self._filter_overhead_corners(self._either_reader(obs), allowed_ids)
                if filtered:
                    return filtered
        if not hasattr(self, "repo") or node is None or not hasattr(node, "base_from_world"):
            return {}
        try:
            from tatbot_bridge import capture

            camera = capture.Camera(self.repo)
            try:
                shot = camera.capture(int(self.clock.utc() * 1e9), timeout_s=max(2.0, timeout_s))
            finally:
                camera.close()
        except Exception:
            return {}
        base = node.base_from_world(self.arm)
        raw = {} if base is None else self._detect_overhead_rgbd(shot, base, allowed_ids, edge_sizes_m)
        return self._filter_overhead_corners(raw, allowed_ids) if raw else {}

    def _constellation_wrist_active(self) -> bool:
        """Whether wrist camera capture is available for constellation setup (including peripheral cameras on probes)."""
        if self._cam is not None or getattr(self, "wrist_port", None) is not None:
            return True
        return bool(hasattr(self, "wrist_on") and self.wrist_on())

    def _ensure_constellation_camera(self):
        """Ensure session wrist camera is open and wait briefly for preview cameras (`wrist_2`) to start."""
        cam = self.setup_camera()
        preview = getattr(cam, "preview", None)
        thread = getattr(preview, "thread", None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        return cam

    def _constellation_primary_cal(self) -> dict:
        """Load session camera gauge calibration if present and matching the fitted tool, else `{}`."""
        try:
            path = gauge.calibration_path(self.arm)
        except Exception:
            return {}
        if not path.exists():
            return {}
        try:
            cal = json.loads(path.read_text())
        except (OSError, ValueError):
            return {}
        fitted = self.tool_id or ""
        if not fitted and hasattr(self, "repo"):
            try:
                fitted = config.fitted_tool(self.repo, self.arm)
            except Exception:
                fitted = ""
        if fitted and cal.get("measured_with") and cal.get("measured_with") != fitted:
            return track.hand_eye_only_cal(cal) or {}
        return cal

    @staticmethod
    def _constellation_cam_meta(cam_obj, meta):
        if isinstance(meta, dict) and "k" in (meta.get("color_intrinsics") or {}):
            return meta
        if getattr(cam_obj, "k", None) is not None:
            dist = getattr(cam_obj, "dist", None)
            coeffs = np.zeros(5, dtype=float) if dist is None else np.asarray(dist, float)
            return {
                "color_intrinsics": {
                    "k": np.asarray(cam_obj.k, float).tolist(),
                    "coeffs": coeffs.tolist(),
                }
            }
        return meta

    def _constellation_primary_role(self):
        from tatbot_session import inspect as ins

        return (self.stack["page"].get("locate") or {}).get("camera") or ins.session_role() or "wrist_1"

    def _capture_constellation_camera_set(self, cam_dev, q: np.ndarray, frames_n: int) -> list[tuple]:
        """Grab primary (`wrist_1`) and optional further (`wrist_2`) frames at pose `q`."""
        from tatbot_session import inspect as ins

        entries: list[tuple] = []
        primary_role = self._constellation_primary_role()
        try:
            colors, depths = cam_dev.grab_both(frames_n, fresh=True)
            raw_depth = list(getattr(cam_dev, "raw_depth", []) or [])
            depth = raw_depth[-1] if raw_depth else (depths[-1] if depths else None)
            meta = self._constellation_cam_meta(cam_dev, getattr(cam_dev, "depth_metadata", None))
            entries.append((primary_role, self._constellation_primary_cal(),
                            self.kin.frame(q, ins.camera_frame(self.arm, role=primary_role)), colors[-1], depth, meta))
        except RuntimeError as error:
            self.event(Event.KIND_PAGE, f"constellation {primary_role} capture failed: {error}")
        for view, _other, (colors, depths, meta) in self._further_frames(None, q, frames_n, allow_uncalibrated=True):
            if colors:
                depth = depths[-1] if depths else None
                meta = self._constellation_cam_meta(_other, meta)
                entries.append((view["role"], view["cal"], self.kin.frame(q, view["frame"]),
                                colors[-1], depth, meta))
        return entries

    def _capture_constellation_view(
        self,
        cam_dev,
        q: np.ndarray,
        allowed_ids: set[int],
        frames_n: int,
        *,
        pose_group: int | str | None = None,
    ) -> tuple[list, list[dict[int, np.ndarray]]]:
        """Detect constellation stickers and lift 3D seeds across primary + further wrist cameras at pose `q`."""
        from tatbot_session.constellation import CameraIntrinsics, WristObservation

        tcp = self.kin.fk(q)
        wrist_obs: list[WristObservation] = []
        seeds_3d: list[dict[int, np.ndarray]] = []
        for role, cal, urdf_pose, bgr, depth, meta in self._capture_constellation_camera_set(cam_dev, q, frames_n):
            shown = track._detect_constellation_markers(bgr, allowed_ids)
            if not shown:
                continue
            job = {"tcp": tcp, "cal": cal, "base_from_camera": urdf_pose}
            if curved.mount_from_camera(cal) is not None:
                mount = curved.tool_mount_pose(self.kin, self.arm, q)
                if mount is not None:
                    job["base_from_mount"] = mount
            if (role == self._constellation_primary_role() and cal.get("tip_cam_m") is not None
                    and curved.mount_from_camera(cal) is None and self._curved()):
                # Setup views establish a fresh page, so apply only the mounting calibration turn here,
                # not the surface fit's tilt.
                job.update(curved=True, read_turn_cam=curved.load_turn(self.arm, role=role))
            cam_pose = track._constellation_camera_pose(job)
            ci = (meta or {}).get("color_intrinsics") or {}
            if cam_pose is None or "k" not in ci:
                continue
            intr = CameraIntrinsics(np.asarray(ci["k"], float), np.asarray(ci.get("coeffs") or np.zeros(5), float))
            wrist_obs.append(WristObservation(role, cam_pose, intr, shown, pose_group=pose_group))
            lifted = track.lift_constellation_corners(bgr, depth, meta, shown, cam_pose)
            if lifted:
                seeds_3d.append(lifted)
        return wrist_obs, seeds_3d

    def _constellation_view_ok(self, q_from: np.ndarray, q_t: np.ndarray, cam: np.ndarray, clear: float) -> bool:
        """Check target clearance and `q_from -> q_t` transit clearance over `cam`."""
        from tatbot_session import inspect as ins

        body = ins.wrist_bodies(self.kin)
        if not ins.view_clear(self.kin, q_t, cam, margin_rad=0.0667, clearance_m=clear,
                              body=body, body_clearance_m=ins.BODY_CLEARANCE_M, side=[], max_y=None):
            return False
        prev_camera = self.camera
        prev_surface = self.surface_field
        self.camera, self.surface_field = cam.copy(), None
        try:
            traj = self._transit(q_from, q_t, 0.5 * clear)
        finally:
            self.camera, self.surface_field = prev_camera, prev_surface
        if traj is None:
            return True
        clearance = getattr(getattr(self, "io", None), "clearance", None)
        if clearance is not None and clearance(self.arm, traj.q) is not None:
            return False
        prev_h = float((self.kin.fk(q_from)[:3, 3] - cam[:3, 3]) @ cam[:3, 2])
        low = self.lowest_over_page(traj, page=cam)
        if prev_h >= 0.5 * clear:
            return low >= 0.5 * clear
        return low >= prev_h - 1e-3

    def _constellation_reference_seed(self, cam: np.ndarray, solve_ik, q_seed: np.ndarray) -> np.ndarray | None:
        from tatbot_session import inspect as ins

        ref = ins.pen_down_reference(self.kin, solve_ik, cam, (0.0, 0.0), q_seed)
        if ref is not None:
            return ref
        z = np.asarray(cam, float)[:3, 2]
        plan = np.array(cam, float)
        tilt = min(float(np.arccos(np.clip(z[2], -1.0, 1.0))), np.radians(25.0))
        xy_norm = float(np.hypot(*z[:2]))
        if xy_norm > 1e-12:
            axis_z = [*(z[:2] / xy_norm * np.sin(tilt)), np.cos(tilt)]
            plan[:3, :3] = closeup._turn(z, axis_z) @ cam[:3, :3]
        ref = ins.pen_down_reference(self.kin, solve_ik, plan, (0.0, 0.0), q_seed)
        if ref is not None:
            return ref
        return ins.pen_down_reference(self.kin, solve_ik, plan, (0.0, 0.0), ready.default_seed(self.kin))

    def _constellation_heading_seed(self, cam: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
        if hasattr(self, "_ready_for") and hasattr(self, "motion") and hasattr(self, "clock"):
            return self._ready_for(cam, None)
        q_upright = ready.default_seed(self.kin)
        heading = ready.pen_heading(self.kin, cam, (0.04, 0.04), 0.060, q_upright)
        return heading, q_upright

    def _constellation_non_roll_joints(self, n_joints: int) -> list[int]:
        rev = np.arange(n_joints)[self.kin.revolute]
        wrist = getattr(getattr(self.kin, "arm_model", None), "wrist", ())
        roll = int(wrist[-1]) if wrist else None
        return [int(j) for j in rev if int(j) != roll]

    def _constellation_same_branch(self, q: np.ndarray, q_center: np.ndarray) -> bool:
        joints = self._constellation_non_roll_joints(len(q_center))
        return float(np.max(np.abs(q[joints] - q_center[joints]))) < np.radians(30.0)

    @staticmethod
    def _rotated_heading(heading: np.ndarray, cam: np.ndarray, yaw_deg: float) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        r_yaw = Rotation.from_rotvec(np.radians(yaw_deg) * cam[:3, 2]).as_matrix()
        out = np.array(heading, float)
        out[:3, :3] = r_yaw @ out[:3, :3]
        return out

    def _try_over_centre_heights(
        self,
        cam: np.ndarray,
        heading: np.ndarray | None,
        q_seed: np.ndarray,
        q_prev: np.ndarray,
        solve_ik,
        *,
        frame: str,
        clear: float,
        self_gap,
        heights: tuple[float, ...],
        seed: np.ndarray | None = None,
    ) -> np.ndarray | None:
        from tatbot_session import inspect as ins

        if heading is None:
            return None
        for h in heights:
            aimed = ins.over_centre(self.kin, solve_ik, cam, (0.0, 0.0), q_seed, heading,
                                    frame=frame, clearance_m=clear, height_m=h, self_gap=self_gap, seed=seed)
            if aimed is not None and self._constellation_view_ok(q_prev, aimed[0], cam, clear):
                return aimed[0]
        return None

    def _try_top_down_aim_seed(
        self,
        cam: np.ndarray,
        seed: np.ndarray,
        q_prev: np.ndarray,
        solve_ik,
        *,
        frame: str,
        clear: float,
        self_gap,
        ref: np.ndarray | None,
        dists: tuple[float, ...],
        rolls,
    ) -> np.ndarray | None:
        from tatbot_session import inspect as ins

        aim0 = ins.top_down(self.kin, solve_ik, cam, (0.0, 0.0), seed, frame=frame, clearance_m=clear,
                            self_gap=self_gap, distances_m=(0.19, 0.24), tilts_deg=(0, 10),
                            azimuths=np.radians(range(0, 360, 45)), rolls_deg=rolls)
        if aim0 is not None and self._constellation_view_ok(q_prev, aim0[0], cam, clear):
            return aim0[0]
        aim0 = ins.aim(self.kin, solve_ik, cam, (0.0, 0.0), seed, frame=frame, clearance_m=clear,
                       self_gap=self_gap, tilts_deg=(0, 10, 15, 20), distances_m=dists,
                       azimuths=np.radians(range(0, 360, 45)), rolls_deg=rolls,
                       reference=ref, max_pen_tilt_deg=60.0, tags_up_m=0.0)
        if aim0 is not None and self._constellation_view_ok(q_prev, aim0[0], cam, clear):
            return aim0[0]
        return None

    def _plan_constellation_center_view(
        self,
        cam: np.ndarray,
        q_seed: np.ndarray,
        q_prev: np.ndarray,
        solve_ik,
        *,
        frame: str,
        clear: float,
        self_gap,
        ref: np.ndarray | None,
        dists: tuple[float, ...],
        rolls,
        heading: np.ndarray | None = None,
        q_upright: np.ndarray | None = None,
    ) -> np.ndarray | None:
        if q_upright is not None:
            q_over = self._try_over_centre_heights(
                cam, heading, q_upright, q_prev, solve_ik,
                frame=frame, clear=clear, self_gap=self_gap, heights=(0.08, 0.10, 0.06, 0.12), seed=q_upright,
            )
            if q_over is not None:
                return q_over
        for seed in ((q_seed,) if q_upright is None else (q_upright, q_seed)):
            q_hit = self._try_top_down_aim_seed(
                cam, seed, q_prev, solve_ik,
                frame=frame, clear=clear, self_gap=self_gap, ref=ref, dists=dists, rolls=rolls,
            )
            if q_hit is not None:
                return q_hit
        return None

    def _plan_constellation_same_branch_views(
        self,
        cam: np.ndarray,
        heading: np.ndarray | None,
        q_center: np.ndarray | None,
        q_prev: np.ndarray,
        solve_ik,
        *,
        frame: str,
        clear: float,
        self_gap,
        max_views: int,
    ) -> list[tuple[str, np.ndarray]]:
        views: list[tuple[str, np.ndarray]] = []
        if heading is None or q_center is None:
            return views
        for yaw_deg in (25.0, -25.0):
            if 1 + len(views) >= max_views:
                return views
            q_hit = self._try_over_centre_heights(
                cam, self._rotated_heading(heading, cam, yaw_deg), q_center, q_prev, solve_ik,
                frame=frame, clear=clear, self_gap=self_gap, heights=(0.08, 0.10, 0.06), seed=q_center,
            )
            if q_hit is not None and self._constellation_same_branch(q_hit, q_center):
                views.append((f"yaw{yaw_deg:+.0f}", q_hit))
                q_prev = q_hit
        for az in (0, 180, 90, 270):
            if 1 + len(views) >= max_views:
                return views
            toward = (math.cos(math.radians(az)), math.sin(math.radians(az)))
            lean_cam = ready._leaned(cam, toward, np.radians(12.0))
            q_hit = self._try_over_centre_heights(
                lean_cam, heading, q_center, q_prev, solve_ik,
                frame=frame, clear=clear, self_gap=self_gap, heights=(0.08, 0.10), seed=q_center,
            )
            if q_hit is not None and self._constellation_same_branch(q_hit, q_center):
                views.append((f"lean12-{az}", q_hit))
                q_prev = q_hit
        return views

    def _plan_constellation_view_targets(
        self,
        cam: np.ndarray,
        cfg: dict,
        *,
        max_views: int = 3,
    ) -> list[tuple[str, np.ndarray]]:
        """Plan narrow same-branch `over_centre` + `yaw±25 deg` views, falling back to `ins.aim`."""
        from tatbot_session import inspect as ins

        if not hasattr(self.kin, "model") or not hasattr(self.kin, "frame"):
            return []
        solve_ik = functools.partial(ready.solve_ik, iterations=100)
        clear = float(cfg.get("clearance_m", 0.015))
        guard = getattr(self.node, "guard", None)
        self_gap = None if guard is None else (lambda q: guard.self_gap(self.arm, q))
        frame = ins.camera_frame(self.arm)
        q_seed = self.io.measured()
        heading, q_upright = self._constellation_heading_seed(cam)
        ref = self._constellation_reference_seed(cam, solve_ik, q_seed)
        dists = (0.18, 0.22, 0.26)
        rolls = range(0, 360, 45)
        planned: list[tuple[str, np.ndarray]] = []
        q_prev = self.io.seed()
        q_center = self._plan_constellation_center_view(
            cam, q_seed, q_prev, solve_ik, frame=frame, clear=clear, self_gap=self_gap,
            ref=ref, dists=dists, rolls=rolls, heading=heading, q_upright=q_upright,
        )
        if q_center is not None:
            planned.append(("center", q_center))
            q_prev = q_center
        if max_views <= 1:
            return planned
        for label, q_side in self._plan_constellation_same_branch_views(
            cam, heading, q_center, q_prev, solve_ik,
            frame=frame, clear=clear, self_gap=self_gap, max_views=max_views,
        ):
            planned.append((label, q_side))
            q_prev = q_side
        for az in (0, 180, 90, 270, 45, 225, 135, 315):
            if len(planned) >= max_views:
                break
            aimed = ins.aim(self.kin, solve_ik, cam, (0.0, 0.0), q_prev, frame=frame, clearance_m=clear,
                            self_gap=self_gap, tilts_deg=(25, 30, 35, 40, 45, 50), distances_m=dists,
                            azimuths=np.radians([az]), rolls_deg=rolls,
                            reference=ref, max_pen_tilt_deg=60.0, tags_up_m=0.0)
            if aimed is not None and self._constellation_view_ok(q_prev, aimed[0], cam, clear):
                planned.append((f"tilt-{az}", aimed[0]))
                q_prev = aimed[0]
        return planned

    def _scan_targets(self, cam: np.ndarray, cfg: dict, ov_corners: dict[int, np.ndarray]) -> list[tuple[str, np.ndarray]]:
        """The wrist views a set-up scans the sheet from (_plan_constellation_view_targets); none when no view of it
        can be reached, the overhead's stickers then placing it alone, two at least. A draw's set-up reads the
        overhead again once they are planned, before the arm goes in for them (_stickers_left): they take seconds
        to plan, and the sheet may have left."""
        targets = self._plan_constellation_view_targets(cam, cfg, max_views=3)
        if not targets:
            if len(ov_corners) < 2:
                raise RuntimeError(
                    f"constellation setup: no reachable wrist view targets and only {len(ov_corners)} "
                    f"overhead marker(s) ({sorted(ov_corners)})"
                )
            self.event(Event.KIND_PAGE,
                       "constellation setup: no reachable wrist view targets; falling back to overhead corners")
        elif self._watching and (why := self._stickers_left(ov_corners)):
            raise SheetMoved(why)
        return targets

    def _views_of_this_sheet(self, wrist_obs: list, seeds_3d: list, ov_corners: dict) -> tuple[list, list]:
        """The scan's wrist views and their seeds, or none of them when they share no sticker with the overhead's:
        they read another sheet, and the overhead's stickers place this one alone, two at least. Stickers in a row on
        a scalp's far flank: one view read none of the overhead's five, the next read a sticker of something else on
        the table, and the page was set up on that one alone (2026-12-13)."""
        wrist_ids = {int(m) for o in wrist_obs for m in o.corners_px}
        if not wrist_ids or not wrist_ids.isdisjoint(int(m) for m in ov_corners):
            return wrist_obs, seeds_3d
        if len(ov_corners) < 2:
            raise RuntimeError(f"constellation setup: the wrist views read {sorted(wrist_ids)}, not the overhead's "
                               f"only marker {sorted(ov_corners)}")
        self.event(Event.KIND_PAGE, f"scan: the wrist views read {sorted(wrist_ids)}, none of the overhead's "
                   f"{sorted(ov_corners)}: another sheet's stickers, left out")
        return [], []

    def _missed_by_overhead(self, ref, ov_corners: dict, sizes: dict, wrist_obs: list, page: np.ndarray,
                            enrolled: dict | None) -> dict:
        """On an enrolled limb, the stickers only the wrist read that the overhead would have read and its record does
        not hold (constellation.missed_by_overhead), seen from where the adopted registration puts the overhead. None
        on a page with no limb record, whose stickers no other reading vouches for, or without a registration."""
        from tatbot_description import registration, registration_path

        from tatbot_session.constellation import missed_by_overhead

        path = registration_path(self.stack, self.arm)
        if enrolled is None or not wrist_obs or path is None or not path.is_file():
            return {}
        world_from_base = np.asarray(registration(path), float)
        eye = -world_from_base[:3, :3].T @ world_from_base[:3, 3]
        return missed_by_overhead(ref, ov_corners, sizes, wrist_obs, eye, np.asarray(page, float)[:3, 2],
                                  enrolled.get("stickers") or {})

    def _scan_constellation_views(
        self,
        cam: np.ndarray,
        ov_corners: dict[int, np.ndarray],
        allowed_ids: set[int],
        edge_sizes_m: list[float],
        default_edge_m: float,
        cfg: dict,
        ledger,
        *,
        enrolled: dict | None = None,
    ):
        """Run pole-safe 3-view wrist scan (`wrist_1` + optional `wrist_2`) and triangulate reference. A draw's
        set-up holds the views' stickers against the overhead's (_scan_apart): SheetMoved when they read two sheets.
        Views that read none of the overhead's stickers read another sheet, and the overhead's place this one alone.
        On an enrolled limb (`enrolled`, its record), a sticker the overhead would have read is left out
        (_missed_by_overhead)."""
        from tatbot_session.constellation import (
            extend_reference_with_overhead,
            infer_marker_sizes_m,
            one_view_markers,
            reference_reproj_rms_px,
            triangulate_reference,
            triangulate_reference_aligned,
            without_markers,
        )

        if not self._constellation_wrist_active():
            self._constellation_setup_rms_px = None
            sizes = infer_marker_sizes_m(ov_corners, edge_sizes_m, default_edge_m)
            return triangulate_reference(ov_corners, [], overhead_corners=ov_corners, marker_sizes_m=sizes), sizes
        cam_dev = self._ensure_constellation_camera()
        clear = float(cfg.get("clearance_m", 0.015))
        frames_n = int(cfg.get("frames", 3))
        settle_s = float(cfg.get("settle_s", 0.5))
        wrist_obs, seeds_3d = [], []
        prev_camera = self.camera
        prev_surface = self.surface_field
        self.camera, self.surface_field = cam.copy(), None
        try:
            targets = self._scan_targets(cam, cfg, ov_corners)
            for idx, (label, q_t) in enumerate(targets):
                self.move(lambda q=q_t: self._transit(self.io.seed(), q, 0.5 * clear), P.PHASE_TRAVEL,
                          f"constellation view {idx} ({label})", ledger)
                self.clock.sleep(settle_s)
                obs, s3d = self._capture_constellation_view(cam_dev, self.io.measured(), allowed_ids, frames_n)
                obs = [dataclasses.replace(o, pose_group=idx) if getattr(o, "pose_group", None) is None else o
                       for o in obs]
                seen = {o.camera_id: sorted(o.corners_px) for o in obs}
                self.event(Event.KIND_PAGE, f"scan view {idx} ({label}) wrist markers={seen}")
                wrist_obs.extend(obs)
                seeds_3d.extend(s3d)
            if len(targets) > 1:
                q_ret = targets[0][1]
                if self._constellation_view_ok(self.io.seed(), q_ret, cam, clear):
                    self.move(lambda q=q_ret: self._transit(self.io.seed(), q, 0.5 * clear), P.PHASE_TRAVEL,
                              "constellation view return", ledger)
                elif ledger is not None and hasattr(self, "clear_view"):
                    self.clear_view(ledger)
        finally:
            self.camera, self.surface_field = prev_camera, prev_surface
        wrist_obs, seeds_3d = self._views_of_this_sheet(wrist_obs, seeds_3d, ov_corners)
        wrist_ids = {int(m) for o in wrist_obs for m in o.corners_px}
        sizes = infer_marker_sizes_m([*seeds_3d, ov_corners], edge_sizes_m, default_edge_m)
        ov_seed = {m: c for m, c in ov_corners.items() if not wrist_ids or int(m) in wrist_ids}
        ref, self._constellation_setup_rms_px = triangulate_reference_aligned(
            seeds_3d or ov_seed or ov_corners,
            wrist_obs,
            overhead_corners=ov_corners,
            marker_sizes_m=sizes,
        )
        if missed := self._missed_by_overhead(ref, ov_corners, sizes, wrist_obs, cam, enrolled):
            ref, wrist_ids = without_markers(ref, missed), wrist_ids - set(missed)
            wrist_obs = [dataclasses.replace(o, corners_px={m: px for m, px in o.corners_px.items() if m not in missed})
                         for o in wrist_obs]
            sizes = {m: s for m, s in sizes.items() if m not in missed}
            self.event(Event.KIND_PAGE, "scan: " + "; ".join(
                f"the wrist alone read {m}, {size * 1e3:.0f} mrad to the overhead, which read {low} at "
                f"{floor * 1e3:.0f} and not it" for m, (size, low, floor) in sorted(missed.items()))
                + ": no sticker, left out")
        if self._constellation_setup_rms_px is not None and self._constellation_setup_rms_px > 2.0:
            roles = sorted({o.camera_id for o in wrist_obs})
            parts = [
                f"{r}={rms_r:.2f}px"
                for r in roles
                if (rms_r := reference_reproj_rms_px(ref, [o for o in wrist_obs if o.camera_id == r])) is not None
            ]
            if parts:
                self.event(Event.KIND_PAGE, f"constellation setup rms breakdown: {', '.join(parts)}")
        if self._watching and (why := self._scan_apart(ref)):
            raise SheetMoved(why)
        fitted = sorted(set(ref.corners_base) & wrist_ids)
        ref = extend_reference_with_overhead(ref, ov_corners)
        overhead_only = sorted(set(ref.corners_base) - set(fitted))
        seated = [m for m in one_view_markers(wrist_obs) if m in ov_corners and m in fitted]
        self.event(Event.KIND_PAGE, f"scan wrist-supported={fitted} overhead-only={overhead_only}"
                   + (f" one-view, laid on the overhead's corners={seated}" if seated else ""))
        self._constellation_setup_seen = {m: c for m, c in ov_corners.items() if m in ref.corners_base}
        return ref, sizes

    def _constellation_size(self, program: dict | None, ref, cam: np.ndarray) -> tuple[float, float]:
        """The page's size: the program's page.size_m, else the stickers' extent about the page's origin."""
        size = ((program or {}).get("page") or {}).get("size_m") or (self.stack.get("page") or {}).get("size_m")
        if size is not None:
            return float(size[0]), float(size[1])
        page_from_base = np.linalg.inv(cam)
        pts = np.concatenate([np.asarray(c, float) for c in ref.corners_base.values()])
        xy = np.abs(pts @ page_from_base[:3, :3].T + page_from_base[:3, 3])[:, :2]
        return float(2 * xy[:, 0].max()), float(2 * xy[:, 1].max())

    def _drop_constellation_lock(self) -> None:
        """Forget the constellation lock a set-up before this one held: its warp (which surface() lays over used()),
        the pre-plan's copy of it, and a peel stop read on it. Every set-up starts from fresh tracking."""
        self._constellation_warp = None
        self._preplan_warp = None
        self._peel_reacquire_why = ""

    def _apply_constellation_page(
        self,
        cam: np.ndarray,
        ref,
        profile: str,
        marker_sizes: dict[int, float],
        *,
        again: bool,
        ledger,
        overhead: np.ndarray | None = None,
        align: tuple[np.ndarray, np.ndarray] | None = None,
        program: dict | None = None,
    ) -> None:
        """Persist constellation setup state, page_record, and attach live tracker. `cam` and `overhead` are the page
        where its stickers are, on the skin; the page in use is the top of any pad on it (_on_pad)."""
        from tatbot_session.constellation import ConstellationTracker, page_layout

        base_frame = cam.copy() if overhead is None else np.asarray(overhead, float).copy()
        page = self._on_pad(cam)
        t_align = np.eye(4, dtype=float)
        if align is not None:
            t_align[:3, :3], t_align[:3, 3] = np.asarray(align[0], float), np.asarray(align[1], float)
        self.camera = page.copy()
        self.overhead = base_frame
        self.overhead_at = self.clock.now()
        self.slid = t_align
        self._overhead_held = np.eye(4, dtype=float)   # laid on the overhead's own alignment, or scanned afresh
        self._setup_slid = t_align.copy()
        self.correction = np.eye(4, dtype=float)
        self.prior_correction = np.eye(4, dtype=float)
        self._constellation_ref = ref
        self._constellation_watch_corners = None
        self._constellation_profile = profile
        self._constellation_overhead_bias = dict(ref.overhead_bias)
        self._constellation_tracker = ConstellationTracker(ref, profile=profile)
        self._constellation_layout = page_layout(ref, base_frame, self._constellation_size(program, ref, base_frame))
        self._constellation_seed_sheet = None
        self._printed = None
        self._drop_constellation_lock()
        self._wrist_rots = []
        if align is not None:
            self._constellation_tracker.set_seed_pose(align[0], align[1])
        node = getattr(self, "node", None)
        head = node.head_pose(self.arm, max_age_s=5.0) if node is not None and hasattr(node, "head_pose") else None
        self._constellation_head_ref = None if head is None else (np.linalg.inv(t_align) @ np.asarray(head[0], float))
        self._setup_index = self._setup_index + 1
        self._approach_high = bool((hasattr(self, "_curved") and self._curved()) or again)
        reproj_rms_px = self._constellation_setup_rms_px
        self._constellation_setup_rms_px = None
        seen, self._constellation_setup_seen = self._constellation_setup_seen, None
        self._constellation_watch_corners = (
            {int(m): np.asarray(c, float).reshape(4, 3).copy() for m, c in seen.items()} if seen else None
        )
        node = getattr(self, "node", None)
        ov_rej = node.constellation_rejected_counts() if hasattr(node, "constellation_rejected_counts") else {}
        self.page_record = {
            "setup_index": self._setup_index,
            "source": "constellation",
            "profile": profile,
            "markers": ref.marker_ids(),
            "camera_at_setup": page.tolist(),
            "overhead": base_frame.tolist(),
            **self._pad_record(),
            **({"slid": t_align.tolist()} if align is not None else {}),
            "touches": [],
            "prior_correction": self.prior_correction.tolist(),
            "constellation": {
                "profile": profile,
                "frame": cam.tolist(),
                "overhead": base_frame.tolist(),
                **({"slid": t_align.tolist()} if align is not None else {}),
                "reference": ref.to_dict(),
                "overhead_bias": {str(k): np.asarray(v, float).tolist() for k, v in sorted(ref.overhead_bias.items())},
                "marker_ids": ref.marker_ids(),
                **({"marker_sizes_m": {str(k): float(v) for k, v in sorted(marker_sizes.items())}}
                   if marker_sizes else {}),
                **({"reproj_rms_px": round(float(reproj_rms_px), 4)} if reproj_rms_px is not None else {}),
                **({"overhead_rejected": ov_rej} if ov_rej else {}),
            },
        }
        state.reset(self, state.HOLDS)
        if hasattr(self, "_page_fresh"):
            self._page_fresh()
        else:
            self._skins, self._ride, self._ridden = [], ("", 0.0), None
        cfg_h = (self.stack.get("page") or {}).get("height") or {}
        self._placing = {
            "cam": page,
            "info": {"source": "constellation"},
            "sources": [],
            "cfg": cfg_h,
            "warn_m": float(cfg_h.get("warn_m", 0.003)),
            "prior": page.copy(),
            "kept": None,
            "found": True,
        }
        if self.tracker is not None and hasattr(self.tracker, "set_constellation"):
            self.tracker.set_constellation(ref, profile=profile, t0=self.overhead_at)
            if align is not None and getattr(self.tracker, "constellation", None) is not None:
                self.tracker.constellation.set_seed_pose(align[0], align[1])
        rms_note = "" if reproj_rms_px is None else f", rms={reproj_rms_px:.2f}px"
        self.event(Event.KIND_PAGE, f"constellation page ready ({profile}, markers={ref.marker_ids()}{rms_note})")
        self._refuse_strokes_on_stickers(program, ref, base_frame)
        if ledger is not None and not (not again and self._starts_with_dip(program)):
            self._prewarm_camera()
            if self._watching and seen:   # a draw's set-up: the sheet read once more as the ready move leaves for it
                self.go_ready(ledger, before=self._ready_guard(seen, ref))
            else:
                self.go_ready(ledger)

    def _starts_with_dip(self, program: dict | None) -> bool:
        """True when `program`'s first motion op is a dip (no manual tool swap or rinse before it)."""
        ops = (program or {}).get("ops") or []
        for op in ops:
            kind = op.get("op")
            if kind == "tool_change":
                if op.get("initial") and not (program or {}).get("rinse_first"):
                    continue
                return False
            return kind == "dip"
        return False

    def _refuse_strokes_on_stickers(self, program: dict | None, ref, ref_page: np.ndarray) -> None:
        """Refuse a constellation placement whose planned strokes enter a sticker's quiet zone + margin.

        `ref` holds the stickers as measured on `ref_page`. They ride with the page set up (camera · correction,
        which the tracker carries them by), and the strokes are drawn on used(), that page moved by page.trim in its
        plane: so, relative to the stickers, the strokes land on `ref_page · T(trim)`, whatever the correction."""
        from tatbot_session.constellation import ConstellationReference, check_strokes_clear_of_stickers

        guarded = ref
        if (limb := self._limb_prior) is not None:   # the measured limb's stickers no camera read
            hidden = limb_constellation.hidden_stickers(limb[0], np.asarray(ref_page, float) @ limb[1], ref.corners_base)
            guarded = ConstellationReference({**hidden, **dict(ref.corners_base)}) if hidden else ref
        drawn_on = np.asarray(ref_page, dtype=float) @ geometry.translation(self._page_trim())
        if (overlap := check_strokes_clear_of_stickers(program, guarded, drawn_on)) is not None:
            self.event(Event.KIND_PAGE, f"constellation placement refused: {overlap}")
            raise RuntimeError(f"constellation placement refused: {overlap}")

    def _page_trim(self) -> list[float]:
        """page.trim for this arm: the design's offset in the page's plane that used() draws at, [x, y] metres."""
        trim = (((getattr(self, "stack", None) or {}).get("page") or {}).get("trim") or {}).get(
            getattr(self, "arm", "xarm"), [0.0, 0.0],
        )
        return [float(trim[0]), float(trim[1])]

    def _constellation_head_anchor(self) -> np.ndarray | None:
        node = getattr(self, "node", None)
        if node is None or not hasattr(node, "head_pose"):
            return None
        res = node.head_pose(self.arm, max_age_s=5.0)
        return None if res is None else np.asarray(res[0], float)[:3, 3]

    @staticmethod
    def _ref_align_settled(prev: tuple[np.ndarray, np.ndarray], cur: tuple[np.ndarray, np.ndarray]) -> bool:
        """True when two consecutive reference-overhead alignments agree within 8 mm and 5 deg."""
        if float(np.linalg.norm(cur[1] - prev[1])) > 0.008:
            return False
        trace = float(np.trace(prev[0].T @ cur[0]))
        angle = float(np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0)))
        return angle <= np.radians(5.0)

    def _wait_reference_overhead_lock(
        self,
        ref,
        allowed_ids: set[int],
        edge_sizes_m: list[float],
        wait_s: float,
        *,
        since: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Lock `ref` from overhead, optionally waiting with `waiting_sheet=True` (blinking the EE light)
        until the fiducials enter the scene, lie still (_try_reference_overhead_lock) and settle for two
        consecutive reads."""
        aligned = self._try_reference_overhead_lock(ref, allowed_ids, edge_sizes_m, since=since)
        if aligned is not None or wait_s <= 0.0:
            return aligned
        self.waiting_sheet = True
        try:
            self.event(
                Event.KIND_PAGE,
                f"searching for fiducials {ref.marker_ids()}: waiting up to {wait_s:.0f} s for limb to enter the scene",
            )
            t0 = self.clock.now()
            said = t0
            prev = None
            while not self.stopping() and (self.clock.now() - t0) < wait_s:
                aligned = self._try_reference_overhead_lock(ref, allowed_ids, edge_sizes_m, since=since)
                if aligned is not None:
                    if prev is not None and self._ref_align_settled(prev, aligned):
                        return aligned
                    prev = aligned
                else:
                    prev = None
                now = self.clock.now()
                if now - said >= 15.0:
                    said = now
                    self.event(Event.KIND_PAGE, f"still waiting for fiducials {ref.marker_ids()} ({now - t0:.0f} s)"
                               + self._overhead_reads_now(ref))
                self.clock.sleep(0.25)
            return None
        finally:
            self.waiting_sheet = False

    # A page is placed from the overhead alone on a still sheet read by two of its stickers, as a move's wait reads
    # one (_settled_moves), never on the newest exposure whatever it shows. The newest exposure of a limb coming into
    # view showed one sticker, 28 mm over and 47 mm from where it came to rest: the page was laid on that sticker's
    # four corners, the arm went to its ready pose there, and the watch then read the sheet 62.8 mm and 10.2 deg off
    # (2026-12-10; that day's other first set-ups 21.7 and 24.0 mm). A limb taken out of the work showed one sticker
    # a quarter metre from the page in eleven exposures running.
    def _try_reference_overhead_lock(
        self,
        ref,
        allowed_ids: set[int],
        edge_sizes_m: list[float],
        *,
        since: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """`ref` laid on the overhead's stickers (rot, trans), or None: on two of its reference stickers at least,
        read still where the node keeps its exposures (_still_constellation_overhead), else on the port's one reading.
        The still read is by two of the stickers whose overhead bias `ref` holds (constellation.overhead_markers),
        its other stickers coming with them, and by one of them only while none of its pair is in view."""
        from tatbot_session.constellation import align_reference_to_overhead, overhead_markers

        wanted = set(ref.corners_base)
        need = min(2, len(wanted))
        if hasattr(getattr(self, "node", None), "measured_constellations") and hasattr(self, "clock"):
            ov_corners = self._still_constellation_overhead(wanted, since, need=need,
                                                            calibrated=set(overhead_markers(ref)))
        else:
            ov_corners = self._capture_constellation_overhead(allowed_ids, edge_sizes_m, since=since)
        aligned = align_reference_to_overhead(ref, ov_corners, min_markers=need, transfer_bias=True) if ov_corners else None
        if aligned is not None:
            self._constellation_setup_seen = {m: ov_corners[m] for m in sorted(wanted) if m in ov_corners}
        return aligned

    STILL_LOCK_S = 3.0   # how long one look for a still sheet lasts (_still_constellation_overhead)

    def _still_constellation_overhead(self, wanted: set[int], since: float | None, *, need: int = 2,
                                      timeout_s: float | None = None,
                                      calibrated: set[int] | None = None) -> dict[int, np.ndarray]:
        """The `wanted` stickers where the overhead reads a still sheet since `since` (the last 5 s without one):
        constellation.still_overhead_corners over its exposures, by what a move's wait asks of one (RETRACK_POSES of
        them showing `need` of the `calibrated` stickers, all `wanted` when None, none RETRACK_STILL_M off its
        median); {} when `timeout_s` (STILL_LOCK_S) passes without it."""
        from tatbot_session.constellation import still_overhead_corners
        from tatbot_session.executor_track import _TrackMixin

        began = self.clock.now()
        since = began - 5.0 if since is None else since
        patience = self.STILL_LOCK_S if timeout_s is None else timeout_s
        while True:
            corners = still_overhead_corners(self._fresh_constellation_obs(since), wanted, need=need,
                                             reads=_TrackMixin.RETRACK_POSES, tol_m=_TrackMixin.RETRACK_STILL_M,
                                             calibrated=calibrated)
            if corners or self.clock.now() - began >= patience or self.stopping():
                return corners
            self.clock.sleep(0.1)

    def _overhead_reads_now(self, ref) -> str:
        """What the overhead shows of `ref`'s stickers in its last second, for a wait's console line; "" on a port
        that keeps no exposures."""
        if not hasattr(getattr(self, "node", None), "measured_constellations"):
            return ""
        from tatbot_session.constellation import overhead_markers

        wanted = set(ref.corners_base)
        ids = sorted({int(m) for _, obs in self._fresh_constellation_obs(self.clock.now() - 1.0)
                      for m in obs.corners_base if int(m) in wanted})
        by = f", at least one of them calibrated ({overhead_markers(ref)})" if ref.overhead_bias else ""
        return (f": the overhead reads {ids or 'none of them'}, and the page is placed on "
                f"{'two' if len(wanted) > 1 else 'one'} lying still{by}")

    def _filter_resetup_constellation_corners(
        self,
        ov_corners: dict[int, np.ndarray],
        again: bool,
        afresh: bool,
    ) -> dict[int, np.ndarray]:
        """On mid-run re-setup, keep only markers overlapping the prior constellation to reject stray table tags."""
        prior_ref = self._constellation_ref
        if not (again or afresh) or prior_ref is None:
            return ov_corners
        prior_ids = {int(m) for m in prior_ref.marker_ids()}
        if not prior_ids:
            return ov_corners
        overlap = {m: c for m, c in ov_corners.items() if int(m) in prior_ids}
        if not overlap:
            raise RuntimeError(
                f"constellation re-setup: overhead saw only unrelated markers {sorted(ov_corners)} "
                f"(expected overlap with {sorted(prior_ids)})"
            )
        return overlap

    def _sync_live_constellation_ref(self, cam: np.ndarray, ref, profile: str, program: dict | None):
        """After a live overhead re-setup moves the page from the configured frame `cam`, carry the reference with it.

        The stickers ride with the page set up (camera · correction), not with page.trim, the design's offset that
        used() adds: so the carry is used() · T(-trim) against `cam`, the trim applied once, by used(), to the
        strokes, as the set-up's sticker guard checked them (`_refuse_strokes_on_stickers`). Every shift is carried,
        however small (the tracker would otherwise read it again on top of used()); only a 1 pm residue, binary64
        roundoff of an unmoved page, keeps the configured reference."""
        from tatbot_session.constellation import ConstellationTracker, page_layout

        if self.camera is None or not hasattr(self, "used"):
            return ref
        trim_x, trim_y = self._page_trim()
        new_cam = np.asarray(self.used(), dtype=float).reshape(4, 4) @ geometry.translation([-trim_x, -trim_y])
        delta = new_cam @ np.linalg.inv(cam)
        if np.allclose(delta, np.eye(4), rtol=0.0, atol=1e-12):
            return ref
        shifted = ref.transformed(delta[:3, :3], delta[:3, 3])
        self._constellation_ref = shifted
        self._constellation_tracker = ConstellationTracker(shifted, profile=profile)
        self._drop_constellation_lock()
        self._constellation_layout = page_layout(shifted, new_cam, self._constellation_size(program, shifted, new_cam))
        self._printed = None
        return shifted

    def _setup_live_constellation_page(self, program: dict | None, cfg: dict, profile: str, touch: bool, ledger,
                                       *, again: bool) -> None:
        """Set up a constellation page whose pose the overhead follows: the configured frame and reference place
        the stickers, and the page itself is set up as a stencil's is (`_setup_fixed_page`)."""
        from tatbot_session.constellation import ConstellationReference, ConstellationTracker, page_layout

        if "frame" not in cfg or "reference" not in cfg:
            raise RuntimeError("page.source constellation requires page.constellation.frame (4x4) and reference")
        cam = np.asarray(cfg["frame"], dtype=float).reshape(4, 4)
        ref = ConstellationReference.from_dict(cfg["reference"])
        if not again:   # the configured frame and reference place the stickers: refuse before the page's moves
            self._refuse_strokes_on_stickers(program, ref, cam)
        self._constellation_ref = ref
        self._constellation_watch_corners = None
        self._constellation_profile = profile
        self._constellation_tracker = ConstellationTracker(ref, profile=profile)
        self._constellation_layout = page_layout(ref, cam, self._constellation_size(program, ref, cam))
        self._printed = None   # _layout(): the stickers, read again from this set-up's layout
        self._setup_fixed_page(program, touch, ledger)
        ref = self._sync_live_constellation_ref(cam, ref, profile, program)
        self.page_record.update(page_source="constellation", profile=profile, markers=ref.marker_ids())
        if self.tracker is not None:
            self.tracker.set_constellation(ref, profile=profile, t0=self.overhead_at)
        self.event(Event.KIND_PAGE, f"constellation page ready ({profile}, markers={ref.marker_ids()})")

    def _clear_overhead_for_setup(self, ledger) -> None:
        if ledger is not None and hasattr(self, "io") and hasattr(self, "kin"):
            self.clear_view(ledger)

    def _reanchor_setup_ref(self, ref):
        """Re-anchor `ref.overhead_bias` against the still setup markers when a stored reference locked from overhead."""
        from tatbot_session.constellation import reanchor_reference_bias

        seen = self._constellation_setup_seen
        return reanchor_reference_bias(ref, seen) if seen else ref

    def _setup_constellation_page(self, program: dict | None, touch: bool = False, ledger=None) -> None:
        """Set up a sticker-only curved or compliant page from a 3D fiducial constellation."""
        from tatbot_session.constellation import (
            ConstellationReference,
            fit_constellation_frame,
            infer_marker_sizes_m,
        )

        again = bool(self._again)
        afresh = bool(self._afresh)
        self._again, self._afresh = False, False
        self._constellation_setup_rms_px = self._constellation_setup_seen = None
        self._drop_constellation_lock()   # before its holds and wrist views: surface() lays it over the new page
        cfg = self._constellation_cfg(program)
        profile = str(cfg.get("profile", "scalp_rigid"))
        live = bool(getattr(getattr(self, "node", None), "page_pose_live", False))
        if live:
            self._setup_live_constellation_page(program, cfg, profile, touch, ledger, again=again)
            return

        has_live_overhead = (
            getattr(self, "node", None) is not None
            and hasattr(self.node, "wait_constellation_overhead")
        )
        wait_s = float(((self.stack.get("page") or {}).get("constellation") or {}).get("wait_for_entry_s", 0.0))
        if "frame" in cfg and "reference" in cfg and ((not again and not afresh) or (has_live_overhead and wait_s > 0.0)):
            base_frame = np.asarray(cfg["frame"], dtype=float).reshape(4, 4)
            ref = ConstellationReference.from_dict(cfg["reference"])
            sizes = {int(k): float(v) for k, v in (cfg.get("marker_sizes_m") or {}).items()}
            if has_live_overhead:
                if again or afresh:
                    self._clear_overhead_for_setup(ledger)
                allowed_ids, edge_sizes_m, _ = self._constellation_fiducial_cfg()
                since = self.clock.now() if (again or afresh) and hasattr(self, "clock") else None
                aligned = self._wait_reference_overhead_lock(ref, allowed_ids, edge_sizes_m, wait_s, since=since)
                if aligned is None:
                    self.event(
                        Event.KIND_PAGE,
                        f"constellation setup refused: overhead could not lock reference markers {ref.marker_ids()}; "
                        "not moving to a stale frame",
                    )
                    raise RuntimeError(
                        f"constellation setup: overhead could not lock configured reference markers "
                        f"{ref.marker_ids()}; refusing to move to a stale pose"
                    )
                rot, trans = aligned
                ref = self._reanchor_setup_ref(ref)
                ref_frame = (
                    np.asarray(cfg["overhead"], dtype=float).reshape(4, 4)
                    if "overhead" in cfg
                    else base_frame
                )
                t_align = np.eye(4, dtype=float)
                t_align[:3, :3], t_align[:3, 3] = rot, trans
                cam = t_align @ ref_frame
                self._apply_constellation_page(
                    cam, ref, profile, sizes, again=again, ledger=ledger,
                    overhead=ref_frame, align=(rot, trans), program=program,
                )
                return
            overhead = np.asarray(cfg["overhead"], dtype=float).reshape(4, 4) if "overhead" in cfg else None
            align = None
            if overhead is not None:
                t_align = (np.asarray(cfg["slid"], dtype=float).reshape(4, 4) if "slid" in cfg
                           else base_frame @ np.linalg.inv(overhead))
                align = (t_align[:3, :3], t_align[:3, 3])
            self._apply_constellation_page(base_frame, ref, profile, sizes, again=False, ledger=ledger,
                                           overhead=overhead, align=align, program=program)
            return

        allowed_ids, edge_sizes_m, default_edge_m = self._constellation_fiducial_cfg()
        if not afresh and "reference" in cfg and (not again or "frame" not in cfg):
            ref = ConstellationReference.from_dict(cfg["reference"])
            if (aligned := self._try_reference_overhead_lock(ref, allowed_ids, edge_sizes_m)) is not None:
                rot, trans = aligned
                ref = self._reanchor_setup_ref(ref)
                base_frame = fit_constellation_frame(ref.corners_base)
                t_align = np.eye(4, dtype=float)
                t_align[:3, :3], t_align[:3, 3] = rot, trans
                cam = t_align @ base_frame
                sizes = infer_marker_sizes_m(ref.corners_base, edge_sizes_m, default_edge_m)
                self._apply_constellation_page(
                    cam, ref, profile, sizes, again=again, ledger=ledger, overhead=base_frame, align=(rot, trans),
                    program=program,
                )
                return

        self._scan_constellation_page(program, cfg, profile, again, afresh, ledger)

    @staticmethod
    def _program_site(program: dict | None) -> str | None:
        """The body site a program is drawn on (placement.site, else its site or its page's), or None."""
        if not isinstance(program, dict):
            return None
        page = program.get("page") or {}
        for site in ((program.get("placement") or {}).get("site"), program.get("site"), page.get("site"),
                     (page.get("constellation") or {}).get("site")):
            if isinstance(site, str) and site.strip():
                return site.strip()
        return None

    def _site_is_limb(self, program: dict | None) -> bool | None:
        """Whether the program's body site is a limb (tatbot_contracts.body_sites.is_limb), None when it names none."""
        site = self._program_site(program)
        if site is None:
            return None
        from tatbot_contracts import body_sites

        try:
            return body_sites.is_limb(site, getattr(self, "repo", None))
        except (OSError, ValueError):
            return None

    def _enrolled_constellation(self, program: dict | None) -> dict | None:
        """The program's site's constellation as `tatbot ros constellation enroll` kept it, or None."""
        site = self._program_site(program)
        return limb_constellation.load(site) if site else None

    def _enrolled_patches(self, record: dict, cfg: dict, allowed_ids, edge_sizes_m, ov_corners, *,
                          resetup: bool = False) -> tuple[dict, tuple]:
        """`(clustered, pair)` from an enrolled limb: its stickers in view, strays left out, and the largest in view at
        each end to centre the page between. Waits (LIMB_PATCH_WAIT_S, cancellable) until each end patch shows; a
        limb bends, so the page is never placed from one end. A re-setup (`resetup`) carries the page it had, so any
        two of the limb's stickers do."""
        from tatbot_session import limb_constellation

        def enough() -> bool:
            return not missing or (resetup and len(seen) >= 2)

        seen, pair, missing = limb_constellation.setup_view(record, ov_corners)
        if enough():
            return seen, pair
        wait_s = float(cfg.get("limb_patch_wait_s", self.LIMB_PATCH_WAIT_S))
        absent = "; ".join(", ".join(map(str, p)) for p in missing)
        self.event(Event.KIND_PAGE, f"waiting for the limb's other sticker patch: the overhead sees "
                   f"{', '.join(map(str, sorted(seen))) or 'none of its stickers'} but none of {absent}; turn the limb "
                   f"so the overhead sees a patch at each end (up to {wait_s:.0f} s)")
        deadline = self.clock.now() + wait_s
        others: set[int] = set()
        while self.clock.now() < deadline:
            if self.stopping():
                raise Cancelled()
            fresh = self._capture_constellation_overhead(allowed_ids, edge_sizes_m, since=self.clock.now(),
                                                         pool_s=1.2)
            seen, pair, missing = limb_constellation.setup_view(record, fresh)
            others |= {int(m) for m in fresh} - {int(m) for m in record["stickers"]}
            if enough():
                self.event(Event.KIND_PAGE, f"sticker patches in view: {', '.join(map(str, sorted(seen)))}"
                           + (f", the page between {pair[0]} and {pair[1]}" if pair else ""))
                return seen, pair
        hint = (f"; the overhead reads {', '.join(map(str, sorted(others)))}, which {record['site']}'s record does not "
                "hold: is this another person's limb? (tatbot ros constellation enroll)" if others and not seen else "")
        raise RuntimeError(f"constellation setup: the overhead saw none of the limb's patch {absent} for {wait_s:.0f} s: "
                           f"turn the limb so the overhead sees a patch at each end, then draw again{hint}")

    def _wait_for_limb_patches(self, program, cfg, profile, size, edge_sizes_m, anchor, allowed_ids, ov_corners,
                               clustered):
        """`(ov_corners, clustered, pair)` once the overhead sees a limb's stickers so that the design can be placed.

        A limb carries a sticker patch at each end of the drawing. With one in view the page is centred on it, and the
        stroke guard refuses a design that covers one of its stickers, after the scan. Wait instead, for the other
        patch or a view whose centred design is clear (page.constellation.limb_patch_wait_s, LIMB_PATCH_WAIT_S by
        default), saying what to turn; refuse saying so when it never shows (2026-12-16: a forearm turned so its
        elbow-side patch faced away, and the sun was centred on the wrist-side one)."""
        from tatbot_session.constellation import (
            ConstellationReference,
            check_strokes_clear_of_stickers,
            fit_constellation_frame,
            scan_cluster,
        )

        def covers(stickers) -> str | None:
            if not program or not stickers:
                return None
            return check_strokes_clear_of_stickers(program, ConstellationReference(dict(stickers)),
                                                   fit_constellation_frame(stickers))

        if covers(clustered) is None:
            return ov_corners, clustered, ()
        wait_s = float(cfg.get("limb_patch_wait_s", self.LIMB_PATCH_WAIT_S))
        seen = ", ".join(str(m) for m in sorted(clustered))
        self.event(Event.KIND_PAGE, f"waiting for the limb's other sticker patch: the overhead sees one ({seen}) and "
                   f"the design centred on it would cover a sticker; turn the limb so the overhead sees a patch at "
                   f"each end (up to {wait_s:.0f} s)")
        deadline = self.clock.now() + wait_s
        while self.clock.now() < deadline:
            if self.stopping():
                raise Cancelled()
            fresh = self._capture_constellation_overhead(allowed_ids, edge_sizes_m, since=self.clock.now(),
                                                         pool_s=1.2)
            if not fresh:
                continue
            found, pair = scan_cluster(fresh, profile, size, edge_sizes_m, anchor, limb=True)
            if pair or covers(found) is None:
                self.event(Event.KIND_PAGE, f"sticker patches in view: {', '.join(str(m) for m in sorted(found))}"
                           + (f", the page between {pair[0]} and {pair[1]}" if pair else ""))
                return fresh, found, pair
        raise RuntimeError(f"constellation setup: the overhead saw one sticker patch of the limb ({seen}) for "
                           f"{wait_s:.0f} s and the design centred on it would cover a sticker: turn the limb so the "
                           "overhead sees a patch at each end, then draw again")

    def _prior_constellation_anchor(
        self,
        cfg: dict,
        again: bool,
        afresh: bool,
    ) -> tuple[object | None, np.ndarray | None]:
        """Prior established `(ref, frame)` to carry across re-setup when `"reference"` is not configured."""
        if not (again or afresh) or "reference" in cfg or self._constellation_ref is None:
            return None, None
        anchor = self._constellation_anchor
        if anchor is not None:
            a_ref, a_frame = anchor
            filtered = self._filter_active_constellation_ref(a_ref)
            if filtered is not None and a_frame is not None:
                return filtered, np.asarray(a_frame, dtype=float).copy()
        prior_ref = self._active_constellation_ref()
        if prior_ref is None:
            return None, None
        frame = self.overhead if self.overhead is not None else self.camera
        return (None, None) if frame is None else (prior_ref, np.asarray(frame, dtype=float).copy())

    def _enrolled_setup_scan(self, program: dict | None, allowed_ids: set[int]) -> tuple[dict | None, set[int]]:
        """Return `(enrolled_record, narrowed_allowed_ids)` when an enrolled site applies to `program`."""
        enrolled = self._enrolled_constellation(program)
        if enrolled and enrolled.get("stickers"):
            enrolled_ids = {int(m) for m in enrolled["stickers"]}
            allowed_ids = (allowed_ids & enrolled_ids) if allowed_ids else enrolled_ids
        return enrolled, allowed_ids

    def _scan_constellation_page(self, program: dict | None, cfg: dict, profile: str, again: bool, afresh: bool,
                                 ledger) -> None:
        """A constellation page with no usable stored reference: the overhead's stickers selected, the wrist's views
        of them triangulated into its reference (_scan_constellation_views), and the page applied: fitted to the
        stickers, carried from the configured or prior reference on re-setup, or kept where the program places it
        (_placed_page_frame)."""
        from tatbot_session.constellation import scan_cluster

        allowed_ids, edge_sizes_m, default_edge_m = self._constellation_fiducial_cfg()
        enrolled, allowed_ids = self._enrolled_setup_scan(program, allowed_ids)
        self._clear_overhead_for_setup(ledger)
        setup_since = self.clock.now() if hasattr(self, "clock") else None
        try:
            ov_corners = self._capture_constellation_overhead(allowed_ids, edge_sizes_m, since=setup_since, pool_s=1.2)
            if not ov_corners:
                raise RuntimeError("constellation setup: no overhead constellation stickers detected")
            ov_corners = self._filter_resetup_constellation_corners(ov_corners, again, afresh)
            anchor = self._constellation_head_anchor()
            size = ((program or {}).get("page") or {}).get("size_m")
            limb = self._site_is_limb(program)
            placed = None if again or afresh else self._placed_page_frame(cfg)
            first = placed is None and not (again or afresh)
            record = enrolled if first else None
            if enrolled is not None and placed is None:
                # the person's limb, enrolled: its stickers only, a patch at each end in view. After a move too: the
                # nearest cluster is one end of a limb whose two ends carry stickers of different sizes, and one
                # sticker sets no page up (2026-12-26: five set-ups refused after a bump, both ends in view)
                clustered, pair = self._enrolled_patches(enrolled, cfg, allowed_ids, edge_sizes_m, ov_corners,
                                                         resetup=not first)
            else:
                clustered, pair = scan_cluster(ov_corners, profile, size, edge_sizes_m, anchor, limb=limb)
                on_limb = profile == "forearm_medium" if limb is None else limb
                if on_limb and not pair and first:
                    ov_corners, clustered, pair = self._wait_for_limb_patches(
                        program, cfg, profile, size, edge_sizes_m, anchor, allowed_ids, ov_corners, clustered)
            measured = self._measured_limb(record, clustered, resetup=again or afresh)
            prior_ref, prior_frame = self._prior_constellation_anchor(cfg, again, afresh)
            pre_carried = (
                self._pre_scan_constellation_frame(cfg, clustered, prior_ref=prior_ref, prior_frame=prior_frame)
                if placed is None
                else None
            )
            cam = (
                placed
                if placed is not None
                else (
                    pre_carried
                    if pre_carried is not None
                    else self._first_page_frame(measured, clustered, pair)
                )
            )
            note = (
                "; the page where the program places it, the views from over it"
                if placed is not None
                else (
                    "; pre-scan views anchored from configured reference"
                    if pre_carried is not None and "reference" in cfg
                    else ("; pre-scan views anchored from prior frame" if pre_carried is not None else "")
                )
            )
            self.event(Event.KIND_PAGE, f"scan overhead={sorted(ov_corners)} selected={sorted(clustered)} anchors={pair}{note}")
            ref, sizes = self._scan_constellation_views(self._on_pad(cam), clustered, allowed_ids, edge_sizes_m,
                                                        default_edge_m, cfg, ledger, enrolled=enrolled)
        except Exception:
            if not (again or afresh):
                self._constellation_ref = None
                self._constellation_anchor = None
            raise
        if placed is None:
            cam = self._carry_configured_constellation_frame(
                cfg, ref, anchor, pair,
                overhead_only=(self._constellation_setup_rms_px is None),
                prior_ref=prior_ref,
                prior_frame=prior_frame,
                limb=measured,
            )
        self._limb_prior = self._limb_on_page(measured, ref, cam)
        prev_tracker = self._constellation_tracker
        prev_watch_corners = self._constellation_watch_corners
        try:
            self._apply_constellation_page(cam, ref, profile, sizes, again=again, ledger=ledger, program=program)
        except SheetMoved:
            if prior_ref is not None and prior_frame is not None:
                self._constellation_ref = prior_ref
                self.overhead = prior_frame
                self._constellation_tracker = prev_tracker
                self._constellation_watch_corners = prev_watch_corners
                self._constellation_anchor = (prior_ref, prior_frame)
            raise
        if "reference" not in cfg:
            self._update_constellation_anchor(ref, again=again, afresh=afresh, prior_ref=prior_ref, prior_frame=prior_frame)

    def _update_constellation_anchor(
        self,
        ref,
        *,
        again: bool,
        afresh: bool,
        prior_ref,
        prior_frame: np.ndarray | None,
    ) -> None:
        """Keep the goal's initial wrist-triangulated `(ref, frame)` anchor across unconfigured-reference re-setups,
        never downgrading it to an intermediate overhead-only detour while keeping peeled markers excluded."""
        has_wrist = bool(set(ref.corners_base) - set(getattr(ref, "overhead_only", ())))
        prev_anchor = self._constellation_anchor
        prev_has_wrist = (
            prev_anchor is not None
            and bool(set(prev_anchor[0].corners_base) - set(getattr(prev_anchor[0], "overhead_only", ())))
        )
        if not (again or afresh) or prev_anchor is None or (has_wrist and not prev_has_wrist):
            self._constellation_anchor = (ref, np.asarray(self.overhead, dtype=float).copy())
        elif prior_ref is not None and prior_frame is not None:
            self._constellation_anchor = (prior_ref, prior_frame)

    @staticmethod
    def _placed_page_frame(cfg: dict) -> np.ndarray | None:
        """A program's page.constellation.frame given with no reference: where the page is, in the arm's base, as the
        program's author measured it. The scan then reads the stickers from over that page and keeps it, instead of
        fitting the page to the stickers. Stickers in a row on a scalp's flank lie beside the drawing area, not in it:
        the page fitted to them faced the camera mast, its views were refused and its ready pose had no IK
        (2026-12-13). Good for a first set-up alone: a sheet that moves is followed by its stickers."""
        if "frame" in cfg and "reference" not in cfg:
            return np.asarray(cfg["frame"], dtype=float).reshape(4, 4)
        return None

    @staticmethod
    def _is_raw_overhead_reference(ref) -> bool:
        """True when `ref` came from a raw overhead fallback (no wrist triangulation): non-empty all-zero bias."""
        return bool(ref.overhead_bias) and all(
            np.allclose(np.asarray(b, float), 0.0, rtol=0.0, atol=1e-12) for b in ref.overhead_bias.values()
        )

    @staticmethod
    def _carry_constellation_frame_from_ref(
        src_ref,
        src_frame: np.ndarray | None,
        dst_corners: dict[int, np.ndarray],
        *,
        raw_overhead: bool,
        dst_ref=None,
    ) -> np.ndarray | None:
        """Carry `src_frame` rigidly onto `dst_corners` via `src_ref` within the 0.25 m sanity radius."""
        from tatbot_session.constellation import (
            align_reference_to_overhead,
            align_wrist_references,
            fit_constellation_frame,
        )

        if src_ref is None or src_frame is None or not src_ref.corners_base or not dst_corners:
            return None
        frame = np.asarray(src_frame, dtype=float).reshape(4, 4)
        if not np.all(np.isfinite(frame)):
            return None
        ref_centroid = fit_constellation_frame(src_ref.corners_base)[:3, 3]
        if float(np.linalg.norm(frame[:3, 3] - ref_centroid)) > 0.25:
            return None
        aligned = (
            align_reference_to_overhead(src_ref, dst_corners, transfer_bias=True)
            if raw_overhead
            else align_wrist_references(src_ref, dst_ref if dst_ref is not None else dst_corners)
        )
        if aligned is None:
            return None
        rot, trans = aligned
        t_align = np.eye(4, dtype=float)
        t_align[:3, :3], t_align[:3, 3] = rot, trans
        return t_align @ frame

    @staticmethod
    def _anchor_source_for_constellation_carry(
        cfg: dict,
        *,
        prior_ref=None,
        prior_frame: np.ndarray | None = None,
    ) -> tuple[object | None, np.ndarray | None]:
        """Return `(src_ref, src_frame)` for carrying design-to-sticker geometry onto freshly seen stickers.

        Configured `"frame"` + `"reference"` is authoritative when present; otherwise use the prior established
        `(prior_ref, prior_frame)` when `"reference"` is not configured."""
        from tatbot_session.constellation import ConstellationReference

        if "frame" in cfg and "reference" in cfg:
            cfg_ref = ConstellationReference.from_dict(cfg["reference"])
            cfg_frame = np.asarray(
                cfg["overhead"] if "overhead" in cfg else cfg["frame"], dtype=float
            ).reshape(4, 4)
            return cfg_ref, cfg_frame
        if "reference" not in cfg and prior_ref is not None and prior_frame is not None:
            return prior_ref, np.asarray(prior_frame, dtype=float).reshape(4, 4)
        return None, None

    @staticmethod
    def _pre_scan_constellation_frame(
        cfg: dict,
        ov_corners: dict[int, np.ndarray],
        *,
        prior_ref=None,
        prior_frame: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Anchor pre-scan view planning onto raw overhead corners via configured or prior reference, else None."""
        src_ref, src_frame = _PageMixin._anchor_source_for_constellation_carry(
            cfg, prior_ref=prior_ref, prior_frame=prior_frame,
        )
        return _PageMixin._carry_constellation_frame_from_ref(
            src_ref, src_frame, ov_corners, raw_overhead=True,
        )

    @staticmethod
    def _carry_configured_constellation_frame(
        cfg: dict,
        ref,
        anchor,
        pair=(),
        *,
        overhead_only: bool | None = None,
        prior_ref=None,
        prior_frame: np.ndarray | None = None,
        limb=None,
    ) -> np.ndarray:
        """Carry a configured or prior established frame offset onto freshly scanned stickers when they match; else
        the measured limb's page (`limb`, `_measured_limb`) placed by the stickers the scan read; else a frame fitted
        to the stickers around the end pair.

        When `ref` was wrist-triangulated (`overhead_only=False`), the source reference's overhead bias is stripped so
        unbiased wrist corners align directly to unbiased wrist corners. When the scan fell back to raw overhead D555
        corners (`overhead_only=True`, or inferred from a non-empty all-zero `ref.overhead_bias`), calibrated overhead
        bias is preserved via `transfer_bias=True`."""
        from tatbot_session.constellation import (
            cluster_constellation_corners,
            fit_constellation_frame,
        )

        src_ref, src_frame = _PageMixin._anchor_source_for_constellation_carry(
            cfg, prior_ref=prior_ref, prior_frame=prior_frame,
        )
        raw_overhead = _PageMixin._is_raw_overhead_reference(ref) if overhead_only is None else bool(overhead_only)
        carried = _PageMixin._carry_constellation_frame_from_ref(
            src_ref, src_frame, ref.corners_base, raw_overhead=raw_overhead, dst_ref=ref,
        )
        if carried is not None:
            return carried
        if limb is not None:
            return limb_constellation.page_frame(limb[0], _PageMixin._limb_now(limb, ref))
        if pair and all(m in ref.corners_base for m in pair):
            anchor = np.mean([ref.corners_base[m] for m in pair], axis=(0, 1))
        return fit_constellation_frame(cluster_constellation_corners(ref.corners_base, anchor_point=anchor))

    @staticmethod
    def _limb_now(limb, ref) -> np.ndarray:
        """base_from_limb from the stickers the scan read (`ref`), where they place the prior; else the overhead's."""
        placed = limb_constellation.register(limb[0], ref.corners_base)
        fits = placed is not None and placed[1] <= limb_constellation.PRIOR_FIT_MAX_RMS_M
        return placed[0] if fits else limb[1]

    def _measured_limb(self, record: dict | None, corners: dict, *, resetup: bool) -> tuple[dict, np.ndarray] | None:
        """`(prior, base_from_limb)` when the person's limb was measured (`tatbot ros constellation measure`) and the
        stickers in view place its prior (limb_constellation.register, within PRIOR_FIT_MAX_RMS_M): the enrolled
        record's at a first set-up, the one the first set-up placed at a re-setup. None otherwise, saying why when
        there was a prior it could not place."""
        kept = self._limb_prior
        prior = ((record.get("measured") or {}).get("prior") if record is not None
                 else (kept[0] if resetup and kept else None))
        if not prior:
            return None
        placed = limb_constellation.register(prior, corners)
        if placed is None or placed[1] > limb_constellation.PRIOR_FIT_MAX_RMS_M:
            why = ("fewer than two of its stickers are in view" if placed is None else
                   f"the stickers in view fit it to {placed[1] * 1000:.1f} mm rms: re-stuck, or another limb")
            self.event(Event.KIND_PAGE, f"the limb's measured prior is left out ({why}); the page is fitted to the "
                       "stickers in view")
            return None
        base_from_limb, rms, used = placed
        hidden = sorted(int(m) for m in prior["stickers"] if int(m) not in {int(k) for k in corners})
        self.event(Event.KIND_PAGE, f"the limb's measured prior places the page: stickers {', '.join(map(str, used))} "
                   f"fit it to {rms * 1000:.1f} mm rms"
                   + (f"; {', '.join(map(str, hidden))} out of view, kept clear where it puts them" if hidden else ""))
        return prior, base_from_limb

    @staticmethod
    def _first_page_frame(measured, clustered: dict, pair) -> np.ndarray:
        """The page the scan reads the stickers from: the measured limb's (limb_constellation.page_frame), else one
        fitted to the end pair, else to all the stickers in view."""
        from tatbot_session.constellation import fit_constellation_frame

        if measured is not None:
            return limb_constellation.page_frame(*measured)
        return fit_constellation_frame({m: clustered[m] for m in pair} or clustered)

    @staticmethod
    def _limb_on_page(measured, ref, cam: np.ndarray) -> tuple[dict, np.ndarray] | None:
        """`(prior, page_from_limb)` for the page set up: where the measured limb lies on it, from the stickers the
        scan read where they place it. Fixed from here: the tracker carries the page with the limb, so the stroke
        guard's hidden stickers and the curved fit's prior skin ride with it."""
        if measured is None:
            return None
        return measured[0], np.linalg.inv(np.asarray(cam, float)) @ _PageMixin._limb_now(measured, ref)

    def _relock_constellation_priors(self) -> list:
        node = getattr(self, "node", None)
        head_ref = self._constellation_head_ref
        if node is None or not hasattr(node, "head_prior") or head_ref is None:
            return []
        # A probe scans a neck, which moves without the face: beside its stickers the face put the page 4-47 mm off
        # (2026-12-24). And over a silicone part the face seen is a bystander's.
        if getattr(self.tracker, "ungaugeable", False) or not self._on_person:
            return []
        max_age = float(((getattr(self, "stack", None) or {}).get("page") or {}).get("max_lost_s", 5.0))
        prior = node.head_prior(self.arm, head_ref, max_age_s=max_age)
        return [prior] if prior.valid else []

    def _sync_constellation_exclude(self, marker_ids) -> None:
        for trk in (self._constellation_tracker,
                    getattr(self.tracker, "constellation", None)):
            if trk is not None and hasattr(trk, "exclude_markers"):
                trk.exclude_markers(marker_ids)
        anchor = self._constellation_anchor
        if anchor is not None:
            a_ref, a_frame = anchor
            filtered = self._filter_active_constellation_ref(a_ref, extra_excluded=marker_ids)
            self._constellation_anchor = None if filtered is None else (filtered, a_frame)

    def _take_peel_stop(self) -> str | None:
        why = self._peel_reacquire_why
        if not why:
            return None
        self._peel_reacquire_why = ""
        return why

    @staticmethod
    def _constellation_clean_obs_ids(tracker, wrist, overhead, active: set[int], peel_flags: dict) -> list[int]:
        obs_ids = {int(m) for o in (wrist or ()) for m in o.corners_px if int(m) in active}
        if overhead is not None:
            obs_ids.update(int(m) for m in overhead.corners_base
                           if int(m) in active and m in tracker.reference.overhead_bias)
        pool = obs_ids if obs_ids else active
        return sorted(pool - set(peel_flags))

    @staticmethod
    def _two_marker_tilt_why(tracker, clean_warp, clean_ref: list[int], pre_rot, full_rot, sigma_w: float) -> str:
        if pre_rot is None:
            return ""
        from tatbot_session.constellation import fit_constellation_frame

        m_a, m_b = clean_ref
        c_a = tracker.reference.corners_base[m_a].mean(axis=0)
        c_b = tracker.reference.corners_base[m_b].mean(axis=0)
        n_ref = fit_constellation_frame(tracker.reference.corners_base)[:3, 2]
        n_clean = clean_warp.rot @ n_ref
        oop_rad = math.acos(float(np.clip(np.dot(n_clean, pre_rot @ n_ref), -1.0, 1.0)))
        baseline = max(float(np.linalg.norm(c_a - c_b)), 1e-3)
        tilt_tol = max(0.055, 1.25 * sigma_w / baseline)
        if oop_rad <= tilt_tol:
            return ""
        if full_rot is not None:
            oop_full = math.acos(float(np.clip(np.dot(n_clean, full_rot @ n_ref), -1.0, 1.0)))
            if oop_full <= max(tilt_tol, 0.105):
                return ""
        return (f"remaining 2-marker out-of-plane tilt {math.degrees(oop_rad):.2f}deg > "
                f"{math.degrees(tilt_tol):.2f}deg (likely multi-marker outward peel)")

    @staticmethod
    def _excluded_marker_inward_why(tracker, clean_warp, peeled_id: int,
                                    *, wrist=None, overhead=None) -> str:
        """Reject single-marker exclusion when the excluded marker sits inward of the remaining subset."""
        if not hasattr(tracker, "marker_normal_offset_for_warp"):
            return ""
        sigma_w = float(getattr(tracker.profile, "sigma_warp_m", 0.0))
        noff = tracker.marker_normal_offset_for_warp(peeled_id, clean_warp, wrist or [], overhead)
        inward_tol = max(1.5 * sigma_w, 0.0020)
        if noff is not None and noff < -inward_tol:
            return f"excluded marker {peeled_id} sits {noff * 1e3:+.2f}mm inward (likely multi-marker outward peel)"
        return ""

    @staticmethod
    def _verify_two_marker_clean_subset(tracker, clean_warp, clean_ref: list[int], peeled_id: int,
                                        *, wrist=None, overhead=None, pre_rot=None, full_rot=None) -> str:
        """Verify remaining 2 markers against reference + outward peel normal before allowing n=3 exclusion."""
        if wrist and clean_warp.reproj_rms_px is not None:
            max_rms = max(5.5 * max((float(o.sigma_px) for o in wrist), default=0.8), 5.5)
            if clean_warp.reproj_rms_px > max_rms:
                return f"remaining 2-marker reprojection RMS {clean_warp.reproj_rms_px:.2f}px > {max_rms:.2f}px"
        sigma_w = float(getattr(tracker.profile, "sigma_warp_m", 0.0))
        if sigma_w > 1e-6 and clean_warp.warps_m:
            max_w = max(float(np.linalg.norm(v)) for v in clean_warp.warps_m.values())
            w_tol = max(2.5 * sigma_w, 0.0020)
            if max_w > w_tol:
                return f"remaining 2-marker warp {max_w * 1e3:.2f}mm > {w_tol * 1e3:.2f}mm"
        m_a, m_b = clean_ref
        bias = getattr(tracker.reference, "overhead_bias", {})
        if overhead is not None and m_a in overhead.corners_base and m_b in overhead.corners_base and m_a in bias and m_b in bias:
            p_a = np.asarray(overhead.corners_base[m_a], float).mean(axis=0) - np.asarray(bias[m_a], float).mean(axis=0)
            p_b = np.asarray(overhead.corners_base[m_b], float).mean(axis=0) - np.asarray(bias[m_b], float).mean(axis=0)
            d_obs = float(np.linalg.norm(p_a - p_b))
            d_ref = float(np.linalg.norm(
                tracker.reference.corners_base[m_a].mean(axis=0) - tracker.reference.corners_base[m_b].mean(axis=0)
            ))
            dist_tol = max(3.5 * float(getattr(overhead, "sigma_m", 0.0012)), 2.5 * sigma_w, 0.0030)
            if abs(d_obs - d_ref) > dist_tol:
                return f"remaining 2-marker spacing mismatch {abs(d_obs - d_ref) * 1e3:.2f}mm > {dist_tol * 1e3:.2f}mm"
        inward_why = _PageMixin._excluded_marker_inward_why(
            tracker, clean_warp, peeled_id, wrist=wrist, overhead=overhead,
        )
        if inward_why:
            return inward_why
        return _PageMixin._two_marker_tilt_why(tracker, clean_warp, clean_ref, pre_rot, full_rot, sigma_w)

    @staticmethod
    def _verify_peel_clean_subset(tracker, clean_warp, clean_obs_ids: list[int], peeled_id: int,
                                  *, wrist=None, overhead=None, pre_rot=None, full_rot=None) -> str:
        if not clean_warp.locked or clean_warp.peel_flags:
            return f"locked={clean_warp.locked}, peel_flags={clean_warp.peel_flags}"
        if len(clean_obs_ids) == 2:
            return _PageMixin._verify_two_marker_clean_subset(
                tracker, clean_warp, clean_obs_ids, peeled_id, wrist=wrist, overhead=overhead,
                pre_rot=pre_rot, full_rot=full_rot,
            )
        return _PageMixin._excluded_marker_inward_why(
            tracker, clean_warp, peeled_id, wrist=wrist, overhead=overhead,
        )

    def _active_peel_flags(self, raw_flags: dict) -> dict:
        stack = getattr(self, "stack", None) or {}
        min_gate = float(((stack.get("page") or {}).get("constellation") or {}).get("peel_sigma_gate", 0.0))
        return {m: z for m, z in raw_flags.items() if float(z) > min_gate} if min_gate > 0.0 else raw_flags

    def _evaluate_constellation_peel(self, tracker, warp, *, wrist=None, overhead=None, priors=None, op_id: str = "",
                                     commit: bool = True):
        """Isolate a single peeled sticker when >= 2 clean reference & observed markers remain under extreme gate."""
        from tatbot_session.constellation import fused_priors

        peel_flags = self._active_peel_flags(warp.peel_flags) if warp.peel_flags else {}
        if not peel_flags:
            return warp, ""
        max_z = max(float(v) for v in peel_flags.values())
        extreme_gate = float(getattr(tracker.profile, "peel_extreme_sigma_gate",
                                     6.0 * tracker.profile.peel_sigma_gate))
        active = set(tracker.active_marker_ids() if hasattr(tracker, "active_marker_ids")
                     else tracker.reference.marker_ids())
        clean_ref = sorted(active - set(peel_flags))
        clean_obs_ids = self._constellation_clean_obs_ids(tracker, wrist, overhead, active, peel_flags)
        clean_obs = len(clean_obs_ids)
        if len(peel_flags) != 1 or len(clean_ref) < 2 or clean_obs < 2 or max_z > extreme_gate:
            return None, (f"constellation sticker peel gate ({dict(peel_flags)}, "
                          f"clean_ref={len(clean_ref)}, clean_obs={clean_obs}, max_z={max_z:.2f}/{extreme_gate:.1f})")
        peeled_id = next(iter(peel_flags))
        prev_excluded = set(getattr(tracker, "_excluded", ()))
        prev_rot = tracker._last_rot.copy() if hasattr(tracker, "_last_rot") else None
        prev_trans = tracker._last_trans.copy() if hasattr(tracker, "_last_trans") else None
        pre_update_rot = tracker._prev_rot.copy() if hasattr(tracker, "_prev_rot") else None
        # The smaller subset may leave a tilt free that the full frame could check.
        priors = fused_priors(warp, priors)
        prior_rot = next((p.rot for p in priors
                          if getattr(p, "valid", False) and getattr(p, "sigma_rot_rad", 0.0) > 0), None)
        tracker.exclude_markers([peeled_id])
        clean_warp = tracker.update(wrist=wrist, overhead=overhead, priors=priors)
        detail = self._verify_peel_clean_subset(
            tracker, clean_warp, clean_obs_ids, peeled_id, wrist=wrist, overhead=overhead,
            pre_rot=(prior_rot if prior_rot is not None else pre_update_rot), full_rot=warp.rot,
        )
        if detail:
            if hasattr(tracker, "_excluded"):
                tracker._excluded = prev_excluded
                tracker._rebuild_marker_index()
            if prev_rot is not None:
                tracker._last_rot = prev_rot
            if prev_trans is not None:
                tracker._last_trans = prev_trans
            if pre_update_rot is not None:
                tracker._prev_rot = pre_update_rot
            return None, f"constellation peel re-solve failed after excluding {peeled_id} ({detail})"
        if commit:
            self._sync_constellation_exclude([peeled_id])
            if isinstance(self.page_record, dict):
                self.page_record["excluded_markers"] = sorted(
                    set(self.page_record.get("excluded_markers") or ()) | {peeled_id}
                )
            self.event(Event.KIND_PAGE, f"constellation sticker peel: excluded marker {peeled_id} (z={max_z:.2f}); "
                       f"{len(clean_ref)} clean markers remain", op_id)
        return clean_warp, ""

    def update_constellation(self, t: float, *, wrist=None, overhead=None, priors=None,
                             program=None, ledger=None, op_id: str = ""):
        """Update live constellation pose and enforce the peel-gate safety policy."""
        tracker = self._constellation_tracker
        if tracker is None:
            return None
        warp = tracker.update(wrist=wrist, overhead=overhead, priors=priors)
        if not warp.locked:
            return warp
        if not hasattr(self, "_evaluate_constellation_peel"):
            if warp.peel_flags:
                self.event(Event.KIND_PAGE, f"constellation sticker peel alert: {warp.peel_flags}")
            t_warp = warp.se3
            self.slid = t_warp
            self.camera = t_warp @ self.overhead
            return warp
        if warp.peel_flags:
            clean_warp, peel_why = self._evaluate_constellation_peel(
                tracker, warp, wrist=wrist, overhead=overhead, priors=priors, op_id=op_id,
            )
            if clean_warp is None:
                self._peel_reacquire_why = peel_why
                self.event(Event.KIND_PAGE, f"constellation peel stop: {peel_why}", op_id)
                if program is not None and ledger is not None:
                    self._afresh = True
                    self._reacquire_move(program, ledger, peel_why, op_id)
                return warp
            warp = clean_warp
        self._constellation_warp = warp
        trk = self.tracker
        fused = trk is not None and (getattr(trk, "tracker_modes", None) or {}).get("constellation") == "fused"
        if not fused:
            t_warp = warp.se3
            self.slid = t_warp
            self.camera = self._on_pad(t_warp @ self.overhead)
        return warp

    def _take_heading(self, program: dict | None) -> None:
        """The direction a program asks the tool to face on the page, if any, and how far it may turn from it."""
        page = (program or {}).get("page", {})
        self._heading_deg = page.get("heading_deg")
        self._heading_tolerance_deg = float(page.get("heading_tolerance_deg", 0.0))
        self._worked_m = ready.worked_m(program)
        self._on_person = works_on_person(program)

    def setup_page(self, program: dict | None, touch: bool, ledger=None) -> None:
        self._take_heading(program)
        self.snag_guard(False)
        state.reset(self, state.SETUP)
        source = self.stack["page"]["source"]
        if source == "constellation":
            self._setup_constellation_page(program, touch, ledger)
            return
        if source == "fixed":
            self._constellation_layout = None
            self._drop_constellation_lock()
            self._setup_fixed_page(program, touch, ledger)
            return
        raise RuntimeError(f"unsupported page.source {source!r} (expected 'constellation' or 'fixed')")

    def _setup_fixed_page(self, program: dict | None, touch: bool, ledger=None) -> None:
        (again, self._again), (afresh, self._afresh) = (self._again, False), (self._afresh, False)
        afresh = afresh or self._curved()   # a curved page: every page from fresh tracking (_goal_page)
        self._page_fresh()
        kept = self._kept_page() if again and not afresh else None   # after a move in a set-up, none (_set_up)
        if afresh:   # no page an earlier set-up or run placed: holds that read nothing leave this one's (_placed_moved)
            self.placed = None
        fixed = self.stack["page"]["source"] == "fixed"   # afresh: only the overhead's fresh page places it
        last = None if kept is not None or fixed or afresh else self._last_page(again)
        self._approach_high = afresh
        try:
            found = self._wait_page(ledger, clear=again and kept is None and not fixed, last=last,
                                    after_retract=again and afresh)
        except RuntimeError as blind:
            if not afresh or fixed:
                raise
            raise RuntimeError(f"{blind}: a page set up afresh (after a move, or any curved page) is "
                               "placed by the overhead's fresh page alone, never an older page the skin may have "
                               "left: the run stops; give the overhead a clear view of the print, then draw again"
                               ) from blind
        cam, info = found or self._blind_prior(last, again)
        self.camera, self.overhead = cam, cam if found else np.asarray(last.get("overhead") or last["camera_at_setup"])
        self._marks_seen = [] if kept is not None else [
            m for _, m in getattr(self.node, "measured_marks", lambda *a: [])(
                self.clock.now() - float(self.stack["page"].get("max_lost_s", 5.0)))]
        cam = self._level_start(cam, found, kept)
        cam = self.camera = self._on_pad(cam) if found else cam   # an older page's height has its pad in it
        self.overhead_at, self.slid, self._overhead_held = self.clock.now(), np.eye(4), np.eye(4)
        self._setup_slid = np.eye(4)
        self._watch_from(program)
        if found is None:   # the last page, raised, is the prior: no correction from an overhead pose
            self.correction = self.prior_correction = np.eye(4)
        if kept is not None:   # the holds stand on it: its height and normal are the last holds', and from here on
            # it is the page in use, the old field on it: the locate's clearance and its corners are judged on it
            self.camera, self.correction, self.prior_correction = kept, np.eye(4), np.eye(4)
            cam = kept
        elif self._curved():   # placed afresh: the last setup's height, tilt and field are another skin's
            self._level_prior()
        cfg = self.stack["page"].get("height") or {}
        warn_m = float(cfg.get("warn_m", 0.002))
        sources = [("overhead", 0.0, float(cfg.get("overhead_sigma_m", 0.002)))]
        depth = (info.get("locate") or {}).get("depth")
        if depth is not None and not self.pad_m:   # a depth camera sees through clear gel, or into it
            sources.append(("wrist depth", float(depth["offset_m"]), float(depth["sigma_m"])))
        carried = self._page_prior(cam, info, sources, warn_m, carry=not again)
        if kept is not None:
            self.prior_correction = np.eye(4)
        self.correction = self.prior_correction
        self._setup_index += 1
        self.page_record = {"setup_index": self._setup_index, "camera_at_setup": cam.tolist(),
                            "overhead": self.overhead.tolist(), **self._pad_record(), **info, "touches": [], "prior_correction": self.prior_correction.tolist(), "carried": carried}
        state.reset(self, state.HOLDS)
        self.go_ready(ledger)
        self._turn_carried()
        contacts, prior = [], cam @ self.prior_correction   # the page the gauge holds are made on
        if touch and not self._curved():   # a curved page's holds are its strokes' own (_stroke_hold)
            contacts = self.page_touches(self._touch_layout(program), ledger,
                                         known=(carried or {}).get("offset_m") is not None or kept is not None)
            self._setup_watch()
        self._placing = {"cam": cam, "info": info, "sources": sources, "cfg": cfg, "warn_m": warn_m, "prior": prior,
                         "kept": kept, "found": found}
        self._place_by_holds(program, ledger, contacts)

    def _place_by_holds(self, program: dict | None, ledger, contacts: list) -> None:
        """The page placed on the gauge holds made so far (the set-up's, or each stroke's own: _stroke_hold) and on the
        set-up's overhead page and locate (_placing): its plane through them, its place on the print by them
        (_hold_page), its field fitted to their skin, and the watch's reference where they read the sheet."""
        a = self._placing
        cam, kept, found = a["cam"], a["kept"], a["found"]
        overhead = self._steady_overhead()
        measured = {}
        n, o = cam[:3, 2], cam[:3, 3]
        # No colour of a scan has to land on another's page. The plane through the stickers round an ankle stood 57 deg
        # off the skin over its tendon, and from square to that plane no turn of the wrist reached it (2026-12-27).
        normal, d = self._page_plane(contacts, cam, a["sources"], a["cfg"], a["warn_m"], measured,
                                     to_skin=ready.worked_m(program) is not None)
        self._compare_planes(contacts, n, o, measured)
        placement = self._hold_page(geometry.touched_page(cam, normal, d), a["prior"], keep_prior=kept is not None)
        placed_at = self.clock.now()
        if found is None and not (placement.votes or {}).get("used"):
            raise RuntimeError(f"the overhead reads no print and the gauge holds did not place the page on it "
                               f"({self._holds_read(placement.votes)}): not drawn; give the cameras a print they can "
                               "read (a darker transfer, more light, the overhead's view clear), then draw again")
        correction = np.linalg.inv(cam) @ placement.page
        base = self.used(correction)
        fit = self._fit_surface(program, base)
        if self.surface_field is None and fit is not None:
            self._check_setup_surface_agreement(fit, base)
        # The watch measures rise, marker reach and followed motion in the proposed frame.
        try:
            self._setup_watch(page=base)
        except SheetMoved as moved:
            self.page_record["refused_surface"] = {"reason": str(moved), "base_from_page": base.tolist(),
                                                   "holds": placement.votes, "report": fit.report if fit else None}
            self.placed = None
            raise
        if fit is not None and self.run_dir is not None:
            fit.save_patches(self.run_dir, setup_dir(self.run_dir, self.page_record))
        self.page_record.pop("refused_surface", None)
        if overhead is not None:
            self.overhead = overhead
            measured["overhead"] = overhead.tolist()
        self.page_record.update(measured)
        placement.install(self)
        self.correction = self.prior_correction = correction
        self.page_record.update(plane=[*normal.tolist(), d], touched=placement.page.tolist(),
                                correction=correction.tolist(), used=base.tolist())
        self._install_surface(fit)
        self._mark_reference(self.overhead_at, self._placed_at(placed_at))   # the sheet the holds placed it on
        if kept is None and found:   # a kept page's height is the holds', not the overhead's: the next run's start stays
            self._carry_paper(cam, a["info"])   # the first's; a page the wrist placed has no overhead pose to carry it by

    # A curved page's set-up makes no gauge holds (the owner, 2026-11-19: "no holds in the set-up, one hold at each
    # stroke's start just before it descends"; the set-up's holds were deleted 2026-11-19): a stroke whose start lies
    # past HOLD_SHARE_M of every hold made since the last move gets one there (_gauge_point: stand high, step to the
    # skin, its frames' agreement), before its hover; the page and its field are placed again on the holds so far
    # (_place_by_holds), and the hold read into the tracker. A stroke whose start no hold reads goes down nowhere: the
    # goal ends. A move read while it holds stops it (_reacquire: the page set up afresh where the sheet lies once it is
    # still), and it holds there on the new page; a hover after any set-up holds first (_rehover).
    # Every set-up failure of 2026-11-18 came from the set-up's holds and a move during them; each stroke's hover read
    # the skin within ~0.3 mm of their field.
    # On an unplaced page, _far_hold scans every XY vertex from the current stroke op onward. If the farthest is
    # more than FAR_HOLD_M from the (possibly resumed) start, it is held first. The start gets its own hold. One hold's
    # skin cannot tell the wrist camera's tilt from the skin's own slope (curved.fit fits it from two or more): every
    # field of two or more holds on the medium print found it at 10-35 mrad, and a one-hold field stood 1.5-1.8 mm under
    # the skin 10-15 mm away, its readings' maps decoded 2-5 markers and the strokes on it drew 1.2-2.6 mm off (ros-draw
    # run 1451); that run's and run 1656's pages of two and three holds drew 0.1-0.4 mm. A later stroke can share
    # the far hold if its start is within HOLD_SHARE_M. Round a 33 mm bottle the mini triskele's starts lay under 20 mm apart while its strokes ran 41 mm, one hold's field turned 50 deg 12 mm out and
    # s0003 stopped 44.6 mm along it on a 5.4 deg tilt off the field; the next set-up's read 28 deg (ros-draw 94a5,
    # 2026-11-22).
    HOLD_SHARE_M = 0.020
    FAR_HOLD_M = 0.008
    DOME_RIM_FIRST_M = 0.050       # wide dome rim radius past which a crown-side start is held first
    DOME_START_INNER_M = 0.015     # how much closer to the page origin start must lie to precede wide rim warmups
    SETUP_HOLD_AGREE_BASE_M = 0.005  # pairwise initial-hold height allowance at zero lateral separation (5 mm)
    SETUP_HOLD_AGREE_SLOPE = 1.25    # max pairwise |dz| / d_xy chord slope (~51.3 deg; catches gross height outliers)
    SETUP_HOLD_LOO_BASE_M = 0.008    # max leave-one-out hold residual at zero neighbor gap (8 mm)
    SETUP_HOLD_LOO_SLOPE = 0.35      # additional LOO allowance per metre to the nearest other gauged hold

    @staticmethod
    def _setup_hold_quorum(planned_count: int) -> int:
        """Minimum valid gauge holds required to accept an initial curved-page set-up.

        - 1 planned hold (design within FAR_HOLD_M): 1/1.
        - 2 planned holds ([far, start]): 2/2 — never silently collapse to a single-hold fit that
          cannot separate camera tilt from skin slope.
        - 3 planned holds: 2/3 — tolerates one missed flank/edge hold while refusing a 1-hold fit.
        - 4+ planned holds: max(3, ceil(0.6 * planned_count)) (3/4, 3/5, 4/6, ...), requiring both
          strict majority (>50%) of planned holds and the 3-hold minimum for a 2D surface + both tilt axes.
        """
        if planned_count <= 2:
            return max(0, planned_count)
        if planned_count == 3:
            return 2
        return max(3, math.ceil(0.6 * planned_count))

    @staticmethod
    def _xy_spans(xy: list[np.ndarray] | np.ndarray) -> tuple[float, float]:
        """Principal (major_m, minor_m) point-to-point spans of 2D page points (m)."""
        pts = np.asarray(xy, float).reshape(-1, 2)
        if len(pts) < 2:
            return 0.0, 0.0
        centered = pts - pts.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        return float(np.ptp(centered @ vt[0])), float(np.ptp(centered @ vt[1]))

    @classmethod
    def _order_initial_holds(cls, extras: list[np.ndarray], start: np.ndarray) -> tuple[list[np.ndarray], int]:
        """Order initial curved-page holds from the crown (nearest the page origin) outward by nearest-neighbor
        chaining so flank/rim holds are seeded by closer holds instead of starting unseeded 30-60 mm above a dome.
        Keeps `start` last so the arm finishes over the stroke start unless every warmup hold sits on a wide dome
        rim (> DOME_RIM_FIRST_M) and `start` lies at least DOME_START_INNER_M closer to the origin."""
        start_xy = np.asarray(start, float)[:2]
        if not extras:
            return [start_xy], 0
        remaining = [np.asarray(p, float)[:2] for p in extras]
        min_extra_r = min(float(np.linalg.norm(p)) for p in remaining)
        start_r = float(np.linalg.norm(start_xy))
        start_first = min_extra_r > cls.DOME_RIM_FIRST_M and (start_r + cls.DOME_START_INNER_M) < min_extra_r
        ordered: list[np.ndarray] = []
        if start_first:
            ordered.append(start_xy)
        else:
            first_i = min(range(len(remaining)), key=lambda k: (float(np.linalg.norm(remaining[k])), k))
            ordered.append(remaining.pop(first_i))
        while remaining:
            next_i = min(
                range(len(remaining)),
                key=lambda k: (
                    min(float(np.linalg.norm(remaining[k] - prev)) for prev in ordered),
                    float(np.linalg.norm(remaining[k])),
                    k,
                ),
            )
            ordered.append(remaining.pop(next_i))
        if start_first:
            return ordered, 0
        ordered.append(start_xy)
        return ordered, len(ordered) - 1

    def _refuse_under_gauged_setup(self, op_id: str, reason: str, planned_xy: list[np.ndarray],
                                   valid_xy: list[np.ndarray], required: int, *,
                                   extra: dict | None = None) -> None:
        self.placed = None
        self.page_record["touches"] = []
        self._patches.clear()
        self.page_record["refused_surface"] = {
            "reason": reason,
            "planned_holds": len(planned_xy),
            "valid_holds": len(valid_xy),
            "quorum": required,
            "planned_xy_m": [p.tolist() for p in planned_xy],
            "valid_xy_m": [p.tolist() for p in valid_xy],
            **(extra or {}),
        }
        self.event(Event.KIND_PAGE, reason, op_id)
        raise RuntimeError(reason)

    def _check_setup_hold_agreement(self, op_id: str, planned_xy: list[np.ndarray], touches: list[dict],
                                    required: int) -> None:
        """Refuse initial curved-page holds whose measured heights contradict each other past physical surface slope."""
        if len(touches) < 2 or self.camera is None:
            return
        prior = np.asarray(self.camera, float) @ np.asarray(self.prior_correction, float)
        inv = np.linalg.inv(prior)
        pts_local: list[tuple[int, np.ndarray]] = []
        for idx, t in enumerate(touches):
            contact = t.get("contact")
            if contact is None or len(contact) < 3:
                continue
            arr = np.asarray(contact, float)[:3]
            if not np.all(np.isfinite(arr)):
                continue
            pts_local.append((idx, (inv @ np.r_[arr, 1.0])[:3]))
        if len(pts_local) < 2:
            return
        worst: tuple[float, int, int, float, float, float] | None = None
        for a in range(len(pts_local)):
            i, pi = pts_local[a]
            for b in range(a + 1, len(pts_local)):
                j, pj = pts_local[b]
                dxy = float(np.hypot(pi[0] - pj[0], pi[1] - pj[1]))
                dz = abs(float(pi[2] - pj[2]))
                lim = self.SETUP_HOLD_AGREE_BASE_M + self.SETUP_HOLD_AGREE_SLOPE * dxy
                excess = dz - lim
                if excess > 0.0 and (worst is None or excess > worst[0]):
                    worst = (excess, i, j, dz, dxy, lim)
        if worst is None:
            return
        _, i, j, dz, dxy, lim = worst
        valid_xy = [np.asarray(t["xy"], float)[:2] for t in touches]
        reason = (
            f"{op_id}: under-gauged set-up refused — holds {i} and {j} disagree in height by "
            f"{dz * 1e3:.1f} mm over {dxy * 1e3:.1f} mm lateral separation (limit {lim * 1e3:.1f} mm): "
            "not drawn; check lighting/exposure or give the wrist camera a clear view of the skin, then draw again"
        )
        self._refuse_under_gauged_setup(
            op_id, reason, planned_xy, valid_xy, required,
            extra={"disagreement_m": round(dz, 5), "separation_m": round(dxy, 5), "limit_m": round(lim, 5)},
        )

    def _check_setup_surface_agreement(self, fit: _SurfaceFit, base: np.ndarray) -> None:
        """Fail closed when an initial multi-hold surface fit reveals a severe single-hold LOO height outlier."""
        loos = (fit.report or {}).get("loo_m") or ()
        if len(loos) < 3 or len(fit.holds) < 3:
            return
        inv = np.linalg.inv(np.asarray(base, float))
        gauged: list[tuple[int, np.ndarray, float]] = []
        for k, (hold, loo) in enumerate(zip(fit.holds, loos, strict=True)):
            pt = hold.get("point")
            if pt is None or loo is None or not math.isfinite(float(loo)):
                continue
            loc = (inv @ np.r_[np.asarray(pt, float)[:3], 1.0])[:3]
            gauged.append((k, loc[:2], float(loo)))
        if len(gauged) < 3:
            return
        worst: tuple[float, int, float, float, float] | None = None
        for k, xy_k, loo in gauged:
            d_near = min(float(np.linalg.norm(xy_k - xy_j)) for j, xy_j, _ in gauged if j != k)
            lim = self.SETUP_HOLD_LOO_BASE_M + self.SETUP_HOLD_LOO_SLOPE * d_near
            excess = abs(loo) - lim
            if excess > 0.0 and (worst is None or excess > worst[0]):
                worst = (excess, k, loo, d_near, lim)
        if worst is None:
            return
        _, k, loo, d_near, lim = worst
        reason = (
            f"under-gauged set-up refused — hold {k} disagrees with the remaining holds by "
            f"{loo * 1e3:+.1f} mm leave-one-out (nearest neighbor {d_near * 1e3:.1f} mm, limit {lim * 1e3:.1f} mm): "
            "not drawn; check lighting/exposure or give the wrist camera a clear view of the skin, then draw again"
        )
        self.placed = None
        self.page_record["touches"] = []
        self._patches.clear()
        self.page_record["refused_surface"] = {
            "reason": reason,
            "outlier_hold": k,
            "loo_m": round(loo, 5),
            "nearest_neighbor_m": round(d_near, 5),
            "limit_m": round(lim, 5),
            "report": fit.report,
        }
        self.event(Event.KIND_PAGE, reason)
        raise RuntimeError(reason)

    def _check_setup_quorum(self, op_id: str, planned: list[np.ndarray], touches: list[dict]) -> None:
        """Fail closed when an initial multi-hold curved-page set-up reads too few holds, loses 2D spread,
        or contains holds whose measured heights contradict each other."""
        n_planned, n_valid = len(planned), len(touches)
        if n_planned <= 1:
            return
        planned_xy = [np.asarray(p, float)[:2] for p in planned]
        valid_xy = [np.asarray(t["xy"], float)[:2] for t in touches]
        required = self._setup_hold_quorum(n_planned)
        why = f" ({self._gauge_why})" if self._gauge_why else ""
        if n_valid < required:
            reason = (
                f"{op_id}: under-gauged set-up refused — read only {n_valid} of {n_planned} planned holds "
                f"(need at least {required}){why}: not drawn; check lighting/exposure or give the wrist "
                "camera a clear view of the skin, then draw again"
            )
            self._refuse_under_gauged_setup(op_id, reason, planned_xy, valid_xy, required)
        _, planned_minor = self._xy_spans(planned_xy)
        if n_valid < n_planned and n_valid >= 3 and planned_minor >= self.FLANK_HOLD_M:
            _, valid_minor = self._xy_spans(valid_xy)
            min_minor = min(curved.TILT_SPREAD_M, 0.5 * planned_minor)
            if valid_minor < min_minor:
                reason = (
                    f"{op_id}: under-gauged set-up refused — {n_valid} of {n_planned} holds collapsed to "
                    f"{valid_minor * 1e3:.1f} mm lateral spread (planned {planned_minor * 1e3:.1f} mm, "
                    f"need >= {min_minor * 1e3:.1f} mm){why}: not drawn; check lighting/exposure or give the "
                    "wrist camera a clear view of the skin, then draw again"
                )
                self._refuse_under_gauged_setup(op_id, reason, planned_xy, valid_xy, required)
        self._check_setup_hold_agreement(op_id, planned_xy, touches, required)

    def _stroke_hold(self, program: dict, op: dict, from_arc: float, ledger) -> None:
        """One hold at op's start before it descends (above), unless one since the last move stands within
        HOLD_SHARE_M of it or op goes on pen-down from its chain; on a page no hold has placed since the last move, one
        across the design first (_far_hold)."""
        from tatbot_motion import timelaw

        if not self._hold_due(op, from_arc) or (self._probe_hovering and self.page_record.get("touches")):
            return
        start = timelaw.trim_polyline(geometry.stroke_points(op), from_arc)[0]
        self.stop_preplan()
        self.machine_off()
        start_last = True
        for _ in range(self.SETUP_MOVES):
            since, extras = self.clock.utc(), self._initial_holds(program, op, start)   # afresh after a move's set-up
            initial = not self.page_record.get("touches")
            planned, start_idx = self._order_initial_holds(extras, start)
            start_last = start_idx == len(planned) - 1
            try:
                reads = [self._hold_once(self._next_touch(), xy, ledger) for xy in planned]
                touches = self.page_record.get("touches") or []
                if not reads[start_idx] and not ((self.stack.get("page") or {}).get("allow_surface_extrapolation")
                                                 and len(touches) >= 3):
                    raise RuntimeError(f"{op['id']}'s hold read no skin at its start: not drawn there; "
                                       + (f"{self._gauge_why}; " if self._gauge_why else "")
                                       + "give the wrist camera a clear view of the skin, then draw again")
                if initial:
                    self._check_setup_quorum(op["id"], planned, touches)
                if not reads[start_idx]:
                    self.event(Event.KIND_PAGE, f"{op['id']}'s start hold read no skin; placing on "
                               f"{len(touches)} measured holds", op["id"])
                if self._force_probe_hold and self._ungaugeable():
                    self.page_record["touches"] = touches = self._carried_touches(touches, len(planned))
                self._force_probe_hold, self._probe_peak_lines = False, {}
                self._place_by_holds(program, ledger, [np.asarray(t["contact"], float) for t in touches])
                break
            except SheetMoved as moved:
                hold_record.aborted(self, moved, op["id"])
                self._reacquire(program, ledger, f"the sheet moved at {op['id']}'s hold: {moved}", op["id"])
        else:
            raise RuntimeError(f"the sheet moved at each of {self.SETUP_MOVES} holds at {op['id']}'s start: not drawn")
        self._held_for = op["id"] if start_last else ""   # its hover reads where the hold stands (_measure_over)
        if self.tracker is not None:
            self.tracker.seed(since, self._lone_holds)
            if (self._is_constellation_active()
                    and self._constellation_seed_sheet is None
                    and getattr(self.tracker, "field", None) is not None):
                self._constellation_seed_sheet = curved.in_plane(self.tracker.field.sheet())
        ledger.append("page", self.arm, op["id"], page=self.page_record, workspace=self.workspace())
        across = self._describe_initial_holds(extras)
        self.event(Event.KIND_PAGE, f"{op['id']}: its hold at its start (none within {self.HOLD_SHARE_M * 1e3:.0f} mm "
                   f"since the last move){across}; the page placed on {len(self.page_record['touches'])} holds", op["id"])

    def _carried_touches(self, touches: list[dict], new: int) -> list[dict]:
        """A probe's older touches met skin that has moved since the last `new` were made: moved along the page's normal
        by as much as those stand off the older ones nearest them, so the page keeps the skin's relief and skin that
        stayed keeps its page. One made again at its spot is replaced."""
        page, older, fresh = self.used(), touches[:-new], touches[-new:]
        if not older:
            return fresh
        def apart(t, f):
            return float(np.linalg.norm(np.subtract(t["xy"], f["xy"])))
        off = float(np.median([np.subtract(f["contact"], min(older, key=lambda t: apart(t, f))["contact"]) @ page[:3, 2]
                               for f in fresh]))
        kept = [t for t in older if all(apart(t, f) > 0.003 for f in fresh)]
        return [{**t, "contact": (np.asarray(t["contact"], float) + off * page[:3, 2]).tolist()} for t in kept] + fresh

    def _hold_due(self, op: dict, from_arc: float) -> bool:
        """Whether op gets a hold of its own before it goes down (_stroke_hold): a curved page's stroke that lowers
        the pen, its start past HOLD_SHARE_M of every hold made since the last move."""
        from tatbot_motion import timelaw

        if not self._curved() or self._joins(op, from_arc):
            return False
        if self._force_probe_hold:
            return True
        start = timelaw.trim_polyline(geometry.stroke_points(op), from_arc)[0]
        return not any(np.linalg.norm(start - np.asarray(t["xy"], float)) <= self.HOLD_SHARE_M
                       for t in self.page_record.get("touches", []))

    def _next_touch(self) -> int:
        return 1 + max((r["touch"] for r in self.page_record.get("gauge", [])), default=-1)

    def _far_hold(self, program: dict, op: dict, start) -> np.ndarray | None:
        """On a page no hold has placed since the last move, the point of a stroke from op on farthest from `start`, when
        past FAR_HOLD_M of it (held first, above); None on a placed page or with no such stroke."""
        points = self._remaining_stroke_points(program, op)
        if points is None:
            return None
        far = points[int(np.argmax(np.linalg.norm(points - start, axis=1)))]
        return far if np.linalg.norm(far - start) > self.FAR_HOLD_M else None

    @staticmethod
    def _stroke_points(ops: list[dict]) -> np.ndarray | None:
        points = []
        for o in ops:
            if o.get("op") not in ("stroke", "stipple", "probe_fan"):
                continue
            raw = o.get("points_m")
            if raw is None or len(raw) == 0:
                continue
            pts = np.asarray(raw, float)
            if pts.ndim == 2 and pts.shape[1] >= 2:
                points.append(pts[:, :2])
        return np.concatenate(points) if points else None

    def _remaining_stroke_points(self, program: dict, op: dict) -> np.ndarray | None:
        if self.page_record.get("touches"):
            return None
        ops = program.get("ops", [])
        if self._preparing_depth_series:
            resource_id = op.get("resource_id")
            if resource_id:
                points = self._stroke_points([o for o in ops if o.get("resource_id") == resource_id])
                if points is not None:
                    return points
            return self._program_stroke_points(program)
        at = next((k for k, o in enumerate(ops) if o.get("id") == op["id"]), len(ops))
        return self._stroke_points(ops[at:])

    def _program_stroke_points(self, program: dict) -> np.ndarray | None:
        return self._stroke_points(program.get("ops", []))

    FLANK_HOLD_M = 0.005          # minimum perpendicular reach from start->far to sample both curved flanks
    FLANK_SEP_M = 0.008           # minimum separation between flank warmup holds on narrow designs
    COLLINEAR_HOLD_M = 0.0015     # perpendicular spread below which remaining strokes lack 2D spread
    FLANK_CLEAR_MARGIN_M = 0.005  # inset from page clear_m edges for off-line wide-body flanking holds

    @staticmethod
    def _fill_uncovered_holds(points: np.ndarray, start: np.ndarray, extras: list[np.ndarray],
                              limit: int, threshold_m: float) -> None:
        """Append farthest uncovered stroke points exceeding `threshold_m` from all chosen holds up to `limit`."""
        while len(extras) < limit:
            nearest = np.min([np.linalg.norm(points - p, axis=1) for p in (start, *extras)], axis=0)
            idx = int(np.argmax(nearest))
            if float(nearest[idx]) <= threshold_m:
                break
            extras.append(points[idx])

    def _select_initial_holds(self, points: np.ndarray, start: np.ndarray,
                              limit: int) -> tuple[list[np.ndarray], float, float]:
        far = points[int(np.argmax(np.linalg.norm(points - start, axis=1)))]
        span = float(np.linalg.norm(far - start))
        if span <= self.FAR_HOLD_M:
            return [], span, 0.0
        extras = [far]
        axis = (far - start) / span
        perp = np.array([-axis[1], axis[0]])
        signed = (points - start) @ perp
        perp_spread = float(np.max(np.abs(signed)))
        if limit <= 1:
            return extras, span, perp_spread
        for sign in (1.0, -1.0):
            if len(extras) >= limit:
                break
            idx = int(np.argmax(sign * signed))
            if float(sign * signed[idx]) > self.FLANK_HOLD_M:
                cand = points[idx]
                if all(float(np.linalg.norm(cand - p)) > self.FLANK_SEP_M for p in (start, *extras)):
                    extras.append(cand)
        if len(extras) < limit and perp_spread >= self.COLLINEAR_HOLD_M:   # a 1-D stroke's centre is on its line
            # Prioritize uncovered vertices past the gauge's spatial support radius (gauge.SUPPORT_M = 40 mm).
            self._fill_uncovered_holds(points, start, extras, limit, gauge.SUPPORT_M)
            if len(extras) < limit:
                centre = points.mean(axis=0)
                cand = points[int(np.argmin(np.linalg.norm(points - centre, axis=1)))]
                if all(float(np.linalg.norm(cand - p)) > self.FLANK_SEP_M for p in (start, *extras)):
                    extras.append(cand)
            self._fill_uncovered_holds(points, start, extras, limit, self.HOLD_SHARE_M)
        return extras, span, perp_spread

    @staticmethod
    def _finite_real(raw) -> float | None:
        """Convert a non-boolean real numeric scalar to a finite float, or None if invalid or overflowing."""
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, numbers.Real):
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        return val if math.isfinite(val) else None

    def _wide_end_radius(self) -> float:
        """Finite positive wide-end tool radius (m) from the real wrist gauge calibration when gauge is in use."""
        if self._gauge_mode() != "use":
            return 0.0
        sensing = self.sensing
        if getattr(sensing, "wrist", None) != "real":
            return 0.0
        cal = getattr(sensing, "cal", None)
        if cal is None and sensing.ready(self.arm):
            cal = getattr(sensing, "cal", None)
        if not isinstance(cal, dict) or self._finite_real(cal.get("end_radius_m", 0.0)) is None:
            return 0.0
        try:
            radius = gauge.end_radius_m(cal)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        return radius if math.isfinite(radius) and radius > 0.0 else 0.0

    @classmethod
    def _valid_clear_m(cls, raw) -> np.ndarray | None:
        """Finite positive 2-element (x, y) clear extents in metres, or None if missing or malformed."""
        if isinstance(raw, np.ndarray):
            if raw.shape != (2,):
                return None
            items = (raw[0], raw[1])
        elif isinstance(raw, (list, tuple)) and len(raw) == 2:
            items = (raw[0], raw[1])
        else:
            return None
        vals = [cls._finite_real(v) for v in items]
        if any(v is None or v <= 0.0 for v in vals):
            return None
        return np.array(vals, dtype=float)

    @classmethod
    def _valid_inset_m(cls, raw) -> float | None:
        """Finite non-negative hold inset in metres (defaulting to geometry.HOLD_INSET_M when omitted)."""
        if raw is None:
            return geometry.HOLD_INSET_M
        inset = cls._finite_real(raw)
        return inset if inset is not None and inset >= 0.0 else None

    def _flank_clear_half(self, program: dict) -> np.ndarray | None:
        """Usable half-extents (m) inside both installed and program clear_m after applying the hold inset
        (covering FLANK_CLEAR_MARGIN_M, page.inset_m, and _gauge_point's X retry steps)."""
        page_cfg = self.stack.get("page")
        inst_clear = self._valid_clear_m(page_cfg.get("clear_m")) if isinstance(page_cfg, dict) else None
        inset = self._valid_inset_m(page_cfg.get("inset_m")) if isinstance(page_cfg, dict) else None
        if inst_clear is None or inset is None:
            return None
        prog_page = program.get("page")
        if prog_page is not None and not isinstance(prog_page, dict):
            return None
        if isinstance(prog_page, dict) and "clear_m" in prog_page:
            prog_clear = self._valid_clear_m(prog_page["clear_m"])
            if prog_clear is None:
                return None
            # Constellation programs carry their own physical mount clear_m; paper-print stack.yaml clear_m does not apply.
            clear = prog_clear if prog_page.get("source") == "constellation" else np.minimum(inst_clear, prog_clear)
        else:
            clear = inst_clear
        retry_x = max((abs(float(step)) for step in self.GAUGE_STEPS_M), default=0.0)
        inset_y = max(self.FLANK_CLEAR_MARGIN_M, inset)
        half = clear * 0.5 - np.array([max(inset_y, retry_x), inset_y])
        return half if bool(np.all(half > 0.0)) else None

    @staticmethod
    def _box_ray_reach(origin: np.ndarray, direction: np.ndarray, half: np.ndarray) -> float:
        """Maximum non-negative distance from `origin` along `direction` staying inside `[-half, +half]`."""
        t_max = float("inf")
        for k in (0, 1):
            dk = float(direction[k])
            if abs(dk) > 1e-12:
                lim = float(half[k]) if dk > 0.0 else -float(half[k])
                t_max = min(t_max, (lim - float(origin[k])) / dk)
            elif abs(float(origin[k])) > float(half[k]):
                return -1.0
        return t_max

    def _wide_body_flank_hold(self, program: dict, start_xy: np.ndarray, far_xy: np.ndarray) -> np.ndarray | None:
        """Off-line flanking hold inside clear_m for a genuinely 1D wide-body program, placing the shadowed stroke
        midpoint strictly beyond CORE_M + end_radius_m in the wide gauge's nominal sampling annulus (targeting
        +WIDE_BAND_M / 2). Actual depth coverage still depends on the returned wrist patch."""
        end_r = self._wide_end_radius()
        half = self._flank_clear_half(program) if end_r > 0.0 else None
        span = float(np.linalg.norm(far_xy - start_xy))
        if half is None or span <= self.FAR_HOLD_M:
            return None
        axis = (far_xy - start_xy) / span
        perp, mid = np.array([-axis[1], axis[0]]), 0.5 * (start_xy + far_xy)
        core = gauge.CORE_M + end_r
        reach = core + 0.5 * gauge.WIDE_BAND_M
        min_reach = max(self.FLANK_HOLD_M, core)
        best = None
        for sign in (1.0, -1.0):
            t = min(reach, self._box_ray_reach(mid, sign * perp, half))
            cand = mid + t * (sign * perp)
            if t <= min_reach + 1e-9 or not np.all(np.abs(cand) <= half + 1e-9):
                continue
            if min(float(np.linalg.norm(cand - start_xy)), float(np.linalg.norm(cand - far_xy))) <= self.FLANK_SEP_M:
                continue
            key = (round(t, 6), -float(np.linalg.norm(cand)))
            if best is None or key > best[0]:
                best = (key, cand)
        return None if best is None else best[1]

    def _widen_depth_series_holds(self, program: dict, points: np.ndarray, full: np.ndarray, start_xy: np.ndarray,
                                  extras: list[np.ndarray], span: float, limit: int) -> list[np.ndarray]:
        """Cover the active depth series along its chord and reserve one slot for an available flank."""
        axis = (extras[0] - start_xy) / span
        perp = np.array([-axis[1], axis[0]])
        signed = (full - start_xy) @ perp
        collinear = np.max(np.abs(signed)) < self.COLLINEAR_HOLD_M
        flank = self._wide_body_flank_hold(program, start_xy, extras[0]) if collinear else None
        merged = list(extras)
        active_limit = limit if collinear and flank is None else limit - 1
        self._fill_uncovered_holds(points, start_xy, merged, active_limit, gauge.SUPPORT_M)
        self._fill_uncovered_holds(points, start_xy, merged, active_limit, self.HOLD_SHARE_M)
        if collinear:
            if flank is not None:
                merged.append(flank)
            return merged
        sides = (1.0, -1.0) if float(np.max(signed)) >= float(np.max(-signed)) else (-1.0, 1.0)
        for sign in sides:
            if len(merged) >= limit:
                break
            idx = int(np.argmax(sign * signed))
            if float(sign * signed[idx]) > self.FLANK_HOLD_M:
                cand = full[idx]
                if all(float(np.linalg.norm(cand - p)) > self.FLANK_SEP_M for p in (start_xy, *merged)):
                    merged.append(cand)
        if len(merged) < limit and max(abs(float((p - start_xy) @ perp)) for p in merged) < self.COLLINEAR_HOLD_M:
            order = np.argsort(-np.abs(signed))
            chosen = next(
                (full[int(i)] for i in order
                 if abs(float(signed[int(i)])) >= self.COLLINEAR_HOLD_M
                 and all(float(np.linalg.norm(full[int(i)] - p)) > self.FLANK_SEP_M for p in (start_xy, *merged))),
                full[int(order[0])],
            )
            merged.append(chosen)
        self._fill_uncovered_holds(full, start_xy, merged, limit, gauge.SUPPORT_M)
        if len(merged) < limit:
            centre = full.mean(axis=0)
            cand = full[int(np.argmin(np.linalg.norm(full - centre, axis=1)))]
            if all(float(np.linalg.norm(cand - p)) > self.FLANK_SEP_M for p in (start_xy, *merged)):
                merged.append(cand)
        self._fill_uncovered_holds(full, start_xy, merged, limit, self.HOLD_SHARE_M)
        return merged

    def _initial_holds(self, program: dict, op: dict, start) -> list[np.ndarray]:
        """Extra warmup holds before `start` on an unplaced curved page. With page.surface.warmup_holds <= 2 (default
        when omitted), returns [far] as before. With warmup_holds > 2, also adds up to two perpendicular flank points
        past FLANK_HOLD_M of the start->far axis so PageSurface and PageFilter's 2x2 spatial gradient are seeded across
        both left and right flanks even on narrow (~24 mm) designs. With holds still to spare on non-collinear designs,
        first covers any stroke vertex past the gauge's spatial support radius (gauge.SUPPORT_M = 40 mm) of all chosen
        holds (actual patch extent and ring coverage still depend on the accepted wrist patches), then adds the vertex
        nearest the design's centroid (its crest) past FLANK_SEP_M of the rest, and fills any remaining slot with the
        farthest vertex past HOLD_SHARE_M. During multi-point depth-hold preparation (which visits strokes out of op
        order before drawing with the active resource), selection scopes to the active resource's strokes (falling back
        to all program strokes if untagged or lacking stroke points; if collinear, preserves active-resource coverage
        while incorporating off-axis program points for 2D spread). When remaining strokes from `op` onward (or the
        active resource during depth-series preparation) lack 2D spread (span <= FAR_HOLD_M or max perpendicular
        distance from start->far < COLLINEAR_HOLD_M, e.g. a mid-stroke re-setup on a collinear lane or short tail),
        widens selection to all stroke points in `program` so the surface fit does not collapse to a 1-hold or
        collinear 2-hold setup while leaving genuinely curved remaining arcs unchanged. When even the full program is
        genuinely 1D and the fitted real wrist gauge in use has a wide body (finite end_radius_m > 0), appends one
        off-line flanking hold inside both installed and program clear_m so the shadowed midpoint lies strictly beyond
        CORE_M + end_radius_m in the nominal sampling annulus."""
        points = self._remaining_stroke_points(program, op)
        if points is None:
            return []
        start_xy = np.asarray(start, float)[:2]
        limit = int((self.stack["page"].get("surface") or {}).get("warmup_holds", 2)) - 1
        extras, span, perp_spread = self._select_initial_holds(points, start_xy, limit)
        if limit > 1 and (span <= self.FAR_HOLD_M or perp_spread < self.COLLINEAR_HOLD_M):
            eligible_perp = perp_spread
            full = self._program_stroke_points(program)
            if full is not None and len(full) > len(points):
                if self._preparing_depth_series and extras:
                    return self._widen_depth_series_holds(program, points, full, start_xy, extras, span, limit)
                wide, _, wide_perp = self._select_initial_holds(full, start_xy, limit)
                eligible_perp = max(eligible_perp, wide_perp)
                if len(wide) > len(extras):
                    extras = wide
            if len(extras) == 1 and eligible_perp < self.COLLINEAR_HOLD_M:
                flank = self._wide_body_flank_hold(program, start_xy, extras[0])
                if flank is not None:
                    return [*extras, flank]
        return extras

    @staticmethod
    def _describe_initial_holds(extras: list[np.ndarray]) -> str:
        if not extras:
            return ""
        if len(extras) == 1:
            far = extras[0]
            return f" and one across the design at ({far[0] * 1e3:+.1f}, {far[1] * 1e3:+.1f}) mm"
        pts = ", ".join(f"({p[0] * 1e3:+.1f}, {p[1] * 1e3:+.1f})" for p in extras)
        return f" and {len(extras)} across the design at {pts} mm"

    def _hold_once(self, touch: int, xy, ledger) -> list:
        """One gauge hold at page point `xy` (_gauge_point) under the move watch, the tracker's camera lent to it; its
        contacts ([] with no steady reading). For a tool the gauge cannot pin (_ungaugeable) the hold is a guarded
        touch there with the tool itself (page_touches), its contact a point of the page's plane and no skin patch; with
        touches off, a hover's is read off the measured limb (_limb_hold)."""
        if self._ungaugeable():
            return [self._limb_hold(touch, xy)] if self._untouched_hover() else self.page_touches([xy], ledger, first=touch)
        self._watching, lent = True, self._cam is None and self.tracker is not None
        if lent:
            self._cam = self.tracker.cam
        try:
            read = self._gauge_point(touch, np.asarray(xy, float), {"known": False, "level": 0.0},
                                     float(self.motion["touch"].get("start_above_m", 0.010)), self.tcp(), ledger)
            return read or []   # no lift: the stroke's hover reads where the hold left the arm (_measure_over)
        finally:
            self._watching = False
            if lent:
                self._cam = None

    def _untouched_hover(self) -> bool:
        """Whether a tool the gauge cannot pin is held over the skin in a run whose touches are off (touch.enabled false,
        `tatbot ros up --no-touch`): its page stands on the measured limb's skin, and nothing meets the limb."""
        return (not (self.stack.get("touch") or {}).get("enabled", True) and self._draw_goal
                and self.motion["pen"]["mode"] == "hover" and self._ungaugeable())

    def _limb_hold(self, touch: int, xy) -> np.ndarray:
        """A hold read off the measured limb's skin where its stickers place it, the arm staying where it is. Over a
        silicone forearm that skin stood within 0.4 mm of the wrist gauge's in the median, 4 mm at its flanks
        (2026-12-26): enough to hover over, never to press by."""
        xy, site = np.asarray(xy, float)[:2], self._measured_site_prior()
        x0, y0, x1, y1 = (0.0,) * 4 if site is None else site.field.measured_extent
        if not (x0 < xy[0] < x1 and y0 < xy[1] < y1):
            raise RuntimeError(f"touch {touch}: touches are off and no measured limb gives the skin at ({xy[0] * 1e3:+.1f} "
                               f"{xy[1] * 1e3:+.1f}) mm: not hovered; measure the limb (`tatbot ros constellation measure`) "
                               "or bring the stack up with touches on")
        point = (self.used() @ np.r_[xy, float(site.field(xy[None])[0]), 1.0])[:3]
        pose = self.tcp().copy()
        pose[:3, 3] = point
        self.page_record["touches"].append({"xy": xy.tolist(), "tcp": pose.tolist(), "q": self.io.measured().tolist(),
                                            "contact": point.tolist(), "method": "measured limb"})
        self.event(Event.KIND_TOUCH, "touch {} at ({:.4f} {:.4f} {:.4f}) m read off the measured limb: touches are off, "
                   "nothing met the skin".format(touch, *point))
        return point

    # A set-up the overhead places no page for (an inked print it no longer reads: 2026-10-20, a forearm's tattoo ended
    # waiting for it while the wrist read 4-7 of its markers at every hold) starts from the last page, raised this far
    # along its normal: the overhead's page stood 4.7-9.3 mm over the gauge's skin, so its first hold and locate views
    # stand as high over its skin, unmoved, as they would on the overhead's page. The wrist's locate alone places it on
    # the print, the gauge holds then must (else not drawn). A
    # goal's first set-up starts from a page an earlier goal measured, the limb perhaps put back since: BLIND_RESUME_LIFT_M,
    # from which the first hold (25 mm over that page) still steps down to an unmoved skin in its three 5 mm steps.
    BLIND_LIFT_M, BLIND_RESUME_LIFT_M = 0.008, 0.015

    # The page record such a set-up starts from: mid-draw the page in use's, on a goal's first set-up the retained one
    # restore_page did not keep (_resumed); None without the gauge holds to place it on the print (page.locate.holds,
    # the gauge in use). _blind_prior: it raised, its info (source 'wrist'), never its ready pose: fresh holds measure
    # the page at the heading a new page takes (pen_heading, the dips' first), not the one an old page searched.
    def _last_page(self, again: bool) -> dict | None:
        record = self.page_record if again else self._resumed
        ok = record and "correction" in record and self._gauge_ready()   # a seed for the locate
        return record if ok and (self.stack["page"].get("locate") or {}).get("holds") else None

    def _blind_prior(self, record: dict, again: bool) -> tuple[np.ndarray, dict]:
        page = np.asarray(record["camera_at_setup"], float) @ np.asarray(record["correction"], float)
        info = {k: record[k] for k in ("pattern_id", "print_id") if k in record}
        lift = self.BLIND_LIFT_M if again else self.BLIND_RESUME_LIFT_M
        return page @ geometry.translation([0.0, 0.0, lift]), {**info, "source": "wrist"}

    # The holds' offset a set-up carries from the last page (_level_prior) is mostly the gauge tip's ~7 mm
    # across the pen axis, fixed to the tool: the pages of five runs read it 85-103 deg from their ready heading at
    # headings -15 to -106 deg (2026-10-20). Carried unturned onto holds made at another heading (a new page takes the
    # dips', 488e27913) it stood them ~8.7 mm off. Turned here, about the page's normal, once go_ready chose the heading.
    HELD_OFF_MAX_M = 0.010   # the holds' offset a set-up carries at most: the gauge tip's ~7 mm and the holds' shift

    def _offset_carries(self, off: float, page: dict) -> bool:
        """Whether a set-up carries the last page's holds' offset (`off`, m in the page's plane): only from a page its
        holds placed (holds used), and up to HELD_OFF_MAX_M. A fake skin's page the overhead moved after its holds read
        nothing carried 33.8 mm into the next run's holds, which aimed that far off (2026-11-18)."""
        placed = bool((page.get("holds") or {}).get("used"))
        if off <= 1e-4 or (placed and off <= self.HELD_OFF_MAX_M):
            return True
        self.event(Event.KIND_PAGE, f"the last page's holds' offset ({off * 1e3:.1f} mm) not carried: " + (
            f"past {self.HELD_OFF_MAX_M * 1e3:.0f} mm" if placed else "its holds did not place that page"))
        return False

    def _turn_carried(self) -> None:
        was, self._carried_yaw = self._carried_yaw, None
        heading = (self.page_record.get("ready") or {}).get("heading")
        if was is None or heading is None:
            return
        turn = float(np.angle(np.exp(1j * (ready.heading_yaw(self.camera, np.asarray(heading, float)) - was))))
        c = self.prior_correction.copy()
        c[:2, 3] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]] @ c[:2, 3]
        self.correction = self.prior_correction = c
        if abs(turn) > 1e-3:
            self.event(Event.KIND_PAGE, f"the holds' offset carried from the last page ({np.hypot(*c[:2, 3]) * 1e3:.1f} mm) "
                       f"turned {np.degrees(turn):+.0f} deg with the pen's heading")

    RISE_M = 0.004   # a sheet the markers read risen or sunk farther along the page's normal is not kept (_kept_page)
    WATCH_RISE_M = 0.004   # ... and between strokes is set up again at once (_watch_marks; under it a move waits, the
    # pen lifted, until it lasts page.track.watch hold_s). Depth, so not doubled with the stops (2026-10-20): a hover
    # whose gauge reads no skin has no other bound, the 3RL then had 4 mm of reach at a nominal tube height of 5 mm

    def _kept_page(self) -> np.ndarray | None:
        """Where a page set up again mid-draw is held (_reacquire): the page in use moved in its own plane as the
        overhead's readings of the print's markers within page.max_lost_s put the sheet (_mark_moves), its height and
        normal the last gauge holds'. Never the overhead's pose: one of ten re-setups on 2026-10-19 took it with the
        arm over the sheet tilted 11.5 deg and raised 3.8 mm, and its holds stood that far off the skin. None without
        such a reading, or when they read the sheet risen or sunk past RISE_M along the page's normal (a lifted limb:
        its holds would stand that far into the skin, and the lift reads ~0.7 of itself as a slide across the rays), or
        moved past page.replan_* (a big move, the limb or sheet put down elsewhere: the last holds' height and normal
        are another place's): the overhead places the sheet, as at a first setup."""
        page = self.stack["page"]
        moves = [] if self.camera is None else self._mark_moves(since=self.clock.now() - float(page.get("max_lost_s", 5.0)))
        moved = _median_move(moves)
        if moved is None:
            return None
        tilt = geometry.tilt_rad(geometry.median_slope(moves)) if len(moves) >= 2 else 0.0
        if abs(moved[3]) > self.RISE_M or tilt > self.MOVED_RAD or _past(
                moved, page["replan_translation_m"], page["replan_rotation_rad"]):
            tilted = f", tilted {np.degrees(tilt):.1f} deg" if tilt > self.MOVED_RAD else ""
            self.event(Event.KIND_PAGE, f"the print's markers read the sheet {moved[0] * 1e3:.1f} mm, {np.degrees(abs(moved[1])):.1f} "
                       f"deg, {moved[3] * 1e3:+.1f} mm along the page's normal{tilted} (past {self.RISE_M * 1e3:.0f} mm along it "
                       "or page.replan_*): the overhead places the page, as at a first setup")
            return None
        frame = np.linalg.inv(self.slid) @ self.camera @ self.correction   # the page set up, without the trim
        kept = _median_pose(frame, [frame @ curved.in_plane(m[2]) for m in moves])
        d = np.linalg.inv(self.camera @ self.correction) @ kept
        self.event(Event.KIND_PAGE, f"the page set up again on the last holds' height and normal, moved "
                   f"{d[0, 3] * 1e3:+.1f} {d[1, 3] * 1e3:+.1f} mm {np.degrees(_yaw(d)):+.1f} deg in its plane as "
                   f"{len(moves)} readings of the print's markers put the sheet; the overhead's pose not read")
        return kept

    def _steady_overhead(self) -> np.ndarray | None:
        """On a curved page the overhead's pose the sheet watch measures from is the median of those it measured while
        the page was set up (the page's centre and its turn, as sheet_slide takes them), not the one it started from."""
        if not self._curved() or self.overhead is None:
            return
        poses = getattr(self.node, "measured_pages", lambda *a: [])(self.arm, self.overhead_at)
        if len(poses) < 3:
            return
        overhead = _median_pose(self.overhead, poses)
        local = np.linalg.inv(self.overhead) @ overhead
        self.event(Event.KIND_PAGE, f"the overhead's page: the median of its {len(poses)} poses during the setup, "
                   f"{local[0, 3] * 1e3:+.1f} {local[1, 3] * 1e3:+.1f} mm, {np.degrees(_yaw(local)):+.1f} deg from its "
                   "first")
        return overhead

    def _mark_reference(self, since: float, until: float | None = None) -> None:
        """Where the overhead read the print's markers as the holds placed the page: each corner's median over the
        newest page.track.watch follow_s of its readings since `since` up to `until` (none by then: up to now; none at
        all: its newest three), the watch reading from there (a mount slid 65 mm under a curved page's check holds was
        a reference taken at the set-up's end, 2026-10-24), with the markers the arm hid that the readings since
        `since` saw where it reads the sheet (geometry.marks_extended, within the watch's follow_m, follow_rad and
        rise_m); kept for a resume. None (refresh_page judges the overhead's pose) without marker readings (a mock's)
        or a marker layout; {} for a page the wrist placed (_blind_prior) with no reading since `since`."""
        since = max(since, self._still_from)
        cfg, readings = self._watch(), self._marks(since)
        held = [] if until is None else [r for r in readings if r[0] <= until]
        recent = geometry.window(held or readings, cfg["follow_s"], 1)
        due = not recent and self.page_record.get("source") == "wrist"   # never the readings from before it went blind
        marks = {} if due else geometry.marks_median(recent or [m for _, m in self._marks(max(0.0, self._still_from))[-3:]])
        if marks and self._layout():
            marks = geometry.marks_extended(marks, [m for _, m in self._marks(since)], self._printed,
                                            self._overhead_up(), cfg["follow_m"], cfg["follow_rad"], cfg["rise_m"])
        self.marked_at = until if held else self.clock.now()
        self.marks = marks if (marks or due) and self._layout() else None
        self.page_record["overhead_marks"] = None if self.marks is None else {
            str(i): c.tolist() for i, c in self.marks.items()}
        if self.marks is None and self.stack["page"]["source"] != "fixed":
            self.event(Event.KIND_PAGE, "the overhead's pages carry no marker readings of the print: a moved sheet is "
                       "judged by its pose")

    # The watch's reference is the overhead's reading of the sheet where the holds read it as they placed the page,
    # not when they were done: a sheet slid 41 mm during the last of five holds, which read no print, was placed by the
    # four before it, and the reference taken after the slide read the slid sheet as the page's; the overhead measured
    # the whole move, the watch saw none, and both strokes drew 40 mm off the print (ros-draw run c265, 2026-11-19).
    def _latest_gauge_reads(self) -> list[dict]:
        """Latest gauge reading per touch (preserving unnumbered entries), excluding reads marked unused."""
        last = {r.get("touch", -1 - k): r for k, r in enumerate((self.page_record or {}).get("gauge") or ())}
        return [r for r in last.values() if not r.get("unused")]

    def _placed_at(self, done: float) -> float:
        """When the sheet stood where the holds placed the page: the newest of the holds whose reading of the print
        placed it (_hold_page used them), else `done`."""
        if not (self.page_record.get("holds") or {}).get("used"):
            return done
        return max((r["t"] for r in self._latest_gauge_reads() if "t" in r
                    and (r.get("print") or {}).get("accepted")), default=done)

    def _layout(self) -> dict:
        """The active constellation or port sticker corners, loaded once; {} without one."""
        if self._printed is None:
            tile = getattr(self.wrist_port, "tile", None) or self._constellation_layout
            self._printed = {} if tile is None else tile.corners
        return self._printed

    def _timed_moves(self, since=None, marks=None, *, page=None) -> list:
        """(when, geometry.marks_moved from `marks`, setup's) of the overhead's readings since setup (`since`) that move."""
        marks = self.marks if marks is None else marks
        if not marks or not self._layout():
            return []
        up = self._overhead_up(page)
        key = None if up is None else np.round(up, 6).tobytes()   # each reading's move once per reference (~1 ms each)
        if not (self._moved[0] is marks and self._moved[1] == key) or len(self._moved[2]) > 500:
            self._moved = (marks, key, {})
        readings, cache = self._marks(self.overhead_at if since is None else since, page), self._moved[2]
        cache.update({id(r): (r, geometry.marks_moved(marks, r, self._printed, up)) for _, r in readings
                      if id(r) not in cache})   # the reading kept with its move: its id stays its own
        return [(t, m) for t, r in readings if (m := cache[id(r)][1]) is not None]

    def _overhead_up(self, page=None) -> np.ndarray | None:
        """The page in use's normal in the overhead's frame (marks_moved's rise); None before a page or the transform."""
        base = self.node.base_from_world(self.arm)
        if base is None or self.camera is None:
            return None
        page = self.camera @ self.correction if page is None else page
        return base[:3, :3].T @ page[:3, 2]

    # The overhead's readings of the print's markers since `since` (node.measured_marks) that read every marker within
    # its print's reach of the page in use's centre (the farthest printed corner and MARKS_REACH_M): on a silicone run
    # (2026-10-20) it read a second copy of the print 8 times in 304, a marker of each 0.33-0.79 m from the centre, one
    # went into the watch's reference, and the page was set up again twice for 154 and 271 mm "moves" the wrist never
    # saw. A limb's own move reads up to MARKS_REACH_M: the forearm tattoo's readings put a marker up to 85 mm from it,
    # and 50 mm past the print (page.replan_translation_m) left a 59-69 mm slide unread. All of them before the page or
    # the overhead's transform is known.
    MARKS_REACH_M = 0.2

    def _marks(self, since: float, page=None) -> list:
        readings, base = getattr(self.node, "measured_marks", lambda *a: [])(since), self.node.base_from_world(self.arm)
        if base is None or self.camera is None or not self._layout():
            return readings
        page = self.used() if page is None else page
        centre = (np.linalg.inv(base) @ page[:, 3])[:3]
        reach = max(float(np.linalg.norm(c, axis=1).max()) for c in self._printed.values()) + self.MARKS_REACH_M
        return [(t, r) for t, r in readings if all(
            np.linalg.norm(geometry.corners_3d(c).mean(axis=0) - centre) <= reach for c in r.values())]

    def _mark_moves(self, marks=None, since=None) -> list:
        """The newest WATCH_POSES of _timed_moves' moves."""
        return [m for _, m in self._timed_moves(since, marks)][-self.WATCH_POSES:]

    def _watch(self) -> dict:
        """The overhead's watch of the sheet by its markers: geometry.WATCH, page.track.watch over it."""
        return {**geometry.WATCH, **((self.stack["page"].get("track") or {}).get("watch") or {})}

    def _overhead_now(self, newest: np.ndarray) -> np.ndarray:
        """The overhead's pose of the sheet now: `newest`, its newest pose; on a curved page the median of its newest
        WATCH_POSES."""
        poses = getattr(self.node, "measured_pages", lambda *a: [])(self.arm, 0.0)[-self.WATCH_POSES:] if self._curved() else []
        return _median_pose(newest, poses) if len(poses) >= 3 else newest

    def _fit_surface(self, program, base) -> _SurfaceFit | None:
        """page.surface.mode fitted: the height field over the page from the gauge holds the strokes made so far
        (_stroke_hold, curved.fit); none before the first. A stroke point far from every hold is drawn on the field's
        extrapolation, and each stroke's hover reads the skin under its start and rides it. A flat page plans as the
        plane."""
        if not self._curved():
            return
        reads = {r["touch"]: r for r in self.page_record.get("gauge", [])}
        holds = [self._surface_hold(r) for _, r in sorted(reads.items())]
        if any(h["point"] is not None for h in holds):
            return self._surface_fit(holds, program, base)
        return None

    def _constellation_corners_base(self) -> dict[int, np.ndarray] | None:
        """Known constellation sticker corners in the arm's base frame (tag id -> (4, 3) m), or None."""
        tracker = self._constellation_tracker
        ref = None if tracker is None else getattr(tracker, "reference", None)
        corners = None if ref is None else getattr(ref, "corners_base", None)
        if not corners or len(corners) < 2:
            return None
        return {int(m): np.asarray(c, float) for m, c in corners.items()}

    def _surface_hold(self, read: dict) -> dict:
        """A gauge reading as a hold of curved.fit. Too few frames or disagreement past gauge_spread_m gives no
        point, as on the plane, but its skin: on the forearm's far side from the camera (2026-10-07) such holds read the
        skin under the tip 1-3 mm off, while their patches were the field's only long baseline across the arm."""
        return {"xy": read["xy"], "point": read["point"] if not read.get("unused") and self._gauge_held(read) else None,
                "patch": self._patches.get(read["touch"], np.zeros((0, 3))),
                "tip": np.asarray(read["tcp"], float)[:3, 3] if "tcp" in read else None,
                "pnp_turned": bool(read.get("pnp_turn")),
                "hand_eye_turned": bool(read.get("hand_eye_turned")),
                "spread_m": float(read.get("spread_m", 0.0) or 0.0)}

    def _site_prior_name(self, program: dict | None) -> str | None:
        """Site name for the anatomical surface prior (page.surface.site_prior, else program's site), or None."""
        cfg_site = curved.config(self.stack).get("site_prior")
        if cfg_site is not None:
            return str(cfg_site) if cfg_site else None
        if not isinstance(program, dict):
            return None
        for cand in (program.get("site"), (program.get("page") or {}).get("site"),
                     ((program.get("page") or {}).get("constellation") or {}).get("site")):
            if isinstance(cand, dict):
                cand = cand.get("id") or cand.get("site_id")
            if isinstance(cand, str) and cand.strip():
                return cand.strip()
        return None

    def _measured_site_prior(self):
        """The measured limb's skin (its prior's height field) as a SitePrior in the page's frame, which the curved fit
        aligns to the holds and fits only the residual over; None without a measured limb placed."""
        limb = self._limb_prior
        if limb is None:
            return None
        kept = self._limb_site_prior
        if kept is not None and kept[0] is limb:
            return kept[1]
        from tatbot_motion.site_prior import SitePrior
        from tatbot_motion.surface import fit_height

        points = limb_constellation.surface_points(limb[0])
        site = None
        if len(points) >= 30:
            on_page = points @ limb[1][:3, :3].T + limb[1][:3, 3]
            try:
                site = SitePrior(site_id="measured-limb", principal_curvatures_m_inv=(0.0, 0.0), anchor_face=-1,
                                 field=fit_height(on_page, stiffness=1.0, min_points=30, reject_m=0.003, rounds=2),
                                 source="tatbot ros constellation measure")
            except ValueError:
                site = None
        self._limb_site_prior = (limb, site)
        return site

    def _surface_fit(self, holds: list, program: dict | None, base: np.ndarray) -> _SurfaceFit:
        """Fit in the proposed page frame, before the move watch accepts the placement."""
        size, drawing = self.stack["page"]["size_m"], self._stroke_uv(program) if program else np.zeros((0, 2))
        surface_cfg = curved.config(self.stack)
        patched = [h for h in holds if len(h.get("patch", ()))]
        has_hand_eye = (self.sensing.wrist == "real"
                        and curved.mount_from_camera(getattr(self.sensing, "cal", None)) is not None)
        holds_turned = bool(patched) and all(
            h.get("hand_eye_turned") or h.get("pnp_turned") or (has_hand_eye and "hand_eye_turned" not in h)
            for h in patched
        )
        turned = self.sensing.wrist == "real" and (
            curved.load_turn(self.arm) is not None or holds_turned or (not patched and has_hand_eye)
        )
        field, report = curved.fit(base, holds, bounds=(size[0] / 2 - 0.002, size[1] / 2 - 0.002),
                                   turned=turned,
                                   drawing=drawing if len(drawing) else None,
                                   min_stiffness=surface_cfg.get("min_stiffness"),
                                   site_prior=self._measured_site_prior() or self._site_prior_name(program),
                                   dome_fit=bool(surface_cfg.get("dome", True)))
        return _SurfaceFit(base, holds, field, report)

    def _install_surface(self, fit: _SurfaceFit | None) -> None:
        if fit is None:
            if self._curved():
                self.surface_field, self._surface_chart, self._hold_fit = None, None, None
                self.page_record.pop("surface", None)
            return
        base, holds, field, report = fit.base, fit.holds, fit.field, fit.report
        self._hold_fit = (base, holds)
        self.surface_field, self._surface_chart = field, None
        field_index = (self.page_record.get("surface") or {}).get("field_index", -1) + 1
        self.page_record["surface"] = {"field": field.as_dict(), "report": report, "field_index": field_index,
                                       "base_from_page": base.tolist()}
        relief = (f"{report['relief_m'] * 1e3:.2f} mm of relief along the strokes, " if report["drawing_m"] else "") + (
            f"{report['relief_extent_m'] * 1e3:.2f} mm over all the skin fitted")
        tilts = report.get("stroke_tilt_deg")
        n_errs = report.get("hold_normal_err_deg") or ()
        dropped = report.get("dropped_noisy_patches") or ()
        dome_info = report.get("dome")
        dome_note = ""
        if isinstance(dome_info, dict) and dome_info.get("radii_m"):
            radii_mm = "/".join(f"{float(r) * 1e3:.1f}" for r in dome_info["radii_m"])
            dome_note = f"; {dome_info.get('model', 'dome')} R={radii_mm} mm (rms {float(dome_info.get('rms_m', 0.0)) * 1e3:.2f} mm)"
        normal_note = (
            f"; stroke tilts med/p90/max {tilts[0]:.1f}/{tilts[1]:.1f}/{tilts[2]:.1f} deg"
            if tilts else ""
        ) + (
            f"; hold normal err {', '.join(f'{v:.1f}' if v is not None else 'unread' for v in n_errs)} deg"
            if n_errs else ""
        ) + (f"; dropped noisy patches {list(dropped)}" if dropped else "") + dome_note
        self.event(Event.KIND_PAGE, "surface: a field (stiffness {:g}) over {} points from {} gauge holds ({} under the tip), "
                   "{}; the wrist camera's turn {}, {:+.1f} {:+.1f} mrad {} about "
                   "their tips; each hold's skin off it {} mm (rms); without a hold the rest put its point {} mm "
                   "off{}".format(field.stiffness, report["points"], len(holds), report["gauged"], relief,
                       report["turn"], *(v * 1e3 for v in report["camera_tilt_rad"]),
                       "left in the patches" if report["turn"] == "calibrated" else "taken out of the patches",
                       ", ".join(f"{v * 1e3:.2f}" if v is not None else "unread" for v in report["patch_rms_m"]),
                       ", ".join(f"{v * 1e3:+.2f}" if v is not None else "unread" for v in report["loo_m"]),
                       normal_note))

    def skin_tilt(self):
        """The camera tilt the surface's fit took out of its holds' skin (curved.fit, its turn fitted per setup): the
        skin every later hover reads is turned by it alike (curved.untilt). None otherwise."""
        report = (self.page_record.get("surface") or {}).get("report") or {}
        return report.get("camera_tilt_rad") if report.get("turn") == "fitted" else None

    def skin_camera_turn(self, tilt, tcp, camera):
        """Carry the fitted page rotation through a primary gauge hold's TCP into the rigid wrist camera."""
        if self.sensing.wrist != "real":   # a truth gauge's patches did not come through the camera
            return None
        hold = next((r for r in self._latest_gauge_reads()
                     if not r.get("by") and r.get("tcp") is not None), None)
        if hold is None:
            return None
        page = np.asarray(self.page_record["surface"]["base_from_page"], float)
        turn_tcp = np.asarray(hold["tcp"], float)[:3, :3].T @ page[:3, :2] @ tilt
        return camera[:3, :3].T @ tcp[:3, :3] @ turn_tcp

    def _pen_height(self) -> None:
        """The pen's path over the field, its resource's (tatbot_motion.pen_down), rebuilt with the pen (a resource
        change) or a resumed page."""
        if self.pen is not None:
            cfg = self.motion["pen"][self.pen.mode]
            if self.pen.mode == "ride":
                base = float(cfg["fraction"]) * self.pen.stroke_m
                if self.pen.reach_m is not None and self.pen.height_m < base:
                    base = self.pen.height_m
            else:
                base = cfg.get("height_m", cfg.get("lift_m"))
            self.pen = dataclasses.replace(self.pen, height_m=float(base))

    def _gauge_ready(self) -> bool:
        return self._gauge_mode() == "use" and self.sensing.ready(self.arm)

    def _touch_layout(self, program) -> np.ndarray:
        """Where the page is measured. Touches stay under a small drawing (geometry.touch_layout: a touch leaves
        a dot). The wrist gauge leaves none (geometry.gauge_layout): about a ladder 8 mm wide the touches' triangle
        was 8 mm across, too short a base for the page's tilt, and five points name a bad one (_gauge_plane)."""
        spread = float(self.stack.get("touch", {}).get("spread_m", 0.012))
        if not self._gauge_ready():
            return geometry.touch_layout(program, spread)
        return geometry.gauge_layout(program, spread, self.stack["page"]["clear_m"], self.stack["page"].get("inset_m"))

    def _page_plane(self, contacts, cam, sources, cfg, warn_m, measured, *, to_skin=False) -> tuple[np.ndarray, float]:
        """The page's plane (normal, d): through the wrist gauge's points when they made it (_gauge_plane); the
        touches' plane with touch.fit_tilt; else the cameras' tilt at the fused height of every source. `to_skin`: a
        constellation's page takes the skin's normal under its holds (_skin_normal) as every other page does."""
        from tatbot_session import inspect as ins

        n, o = cam[:3, 2], cam[:3, 3]
        # On a curved constellation page, keep the 2D (x, y) projection frame locked to the
        # constellation's rigid normal `n` (pure Z height offset; the surface field models the
        # limb's 3D curvature and local pen normals). Re-tilting the page frame to each color's
        # first gauge holds shears/shifts multi-color passes differently across a curved limb.
        constellation_curved = self._constellation_ref is not None and self._curved()
        gauged = [t for t in self.page_record["touches"] if t.get("method") == "wrist gauge"]
        plane = (None if constellation_curved
                 else (self._gauge_plane(contacts, n, cfg, measured) if len(gauged) == len(contacts) >= 3 else None))
        if plane is not None:
            return plane
        if contacts and not constellation_curved and self.stack.get("touch", {}).get("fit_tilt", False):
            return geometry.fit_plane(contacts, n)
        if to_skin or not constellation_curved:
            n = self._skin_normal(n)
        height_sources = self._height_sources(sources, contacts, n, o, cfg)
        fused = ins.fuse_heights(height_sources, warn_m=warn_m)
        if self._curved():
            height_msg, warns = self._curved_height_diagnostics(height_sources, fused, warn_m)
            fused = {**fused, "warn": warns}
        else:
            summary = ", ".join(f"{x['name']} {x['offset_m'] * 1e3:+.1f}" for x in fused["sources"])
            height_msg = "page height {:+.1f} mm over the overhead page (sigma {:.1f} mm) from {}".format(
                fused["offset_m"] * 1e3, fused["sigma_m"] * 1e3, summary)
        measured["height"] = fused
        self.event(Event.KIND_PAGE, height_msg)
        if fused["warn"]:
            self.event(Event.KIND_PAGE, "page height sources disagree: " + ", ".join(fused["warn"]))
        return n, -(float(n @ o) + fused["offset_m"])

    @staticmethod
    def _curved_height_diagnostics(
        height_sources: list[tuple[str, float, float]],
        fused: dict,
        warn_m: float,
    ) -> tuple[str, list[str]]:
        """Format curved-page height log and non-hold-vs-holds warnings without altering fused height."""
        from tatbot_session import inspect as ins

        non_touch = [s for s in height_sources if not s[0].startswith("touch ")]
        touches = [s for s in height_sources if s[0].startswith("touch ")]
        summary = ", ".join(f"{x['name']} {x['offset_m'] * 1e3:+.1f}" for x in fused["sources"])
        if not touches:
            msg = "page height {:+.1f} mm over the overhead page (sigma {:.1f} mm) from {}".format(
                fused["offset_m"] * 1e3, fused["sigma_m"] * 1e3, summary)
            return msg, list(fused["warn"])
        holds_fused = ins.fuse_heights(touches, warn_m=warn_m)
        lo_mm = min(v for _, v, _ in touches) * 1e3
        hi_mm = max(v for _, v, _ in touches) * 1e3
        warns = (
            ins.fuse_heights([*non_touch, ("curved holds", holds_fused["offset_m"], holds_fused["sigma_m"])],
                             warn_m=warn_m)["warn"]
            if non_touch else []
        )
        if not non_touch:
            msg = (
                "page height — curved holds stand {:+.1f} mm mean ({:+.1f}..{:+.1f} mm relief) "
                "against the overhead page (sigma {:.1f} mm) from {}"
            ).format(fused["offset_m"] * 1e3, lo_mm, hi_mm, fused["sigma_m"] * 1e3, summary)
        else:
            msg = (
                "page height {:+.1f} mm against the overhead page "
                "(curved holds {:+.1f} mm mean, {:+.1f}..{:+.1f} mm relief; sigma {:.1f} mm) from {}"
            ).format(fused["offset_m"] * 1e3, holds_fused["offset_m"] * 1e3, lo_mm, hi_mm,
                     fused["sigma_m"] * 1e3, summary)
        return msg, warns

    # A curved page placed by fewer holds than a plane needs kept the tilt it started with: the overhead's (35 deg off a
    # bottle's skin from two markers) or level (_level_start; 25-30 deg off it, the skin under the print facing that far
    # from the base's z). On that page one hold read the skin turning 50 deg at 12 mm, its field 6 mm of relief, and a
    # stroke stopped on the skin tilted off the field after every set-up (ros-draw 68f5, 2026-11-23). Each hold already
    # measures the skin's own normal under the tip (gauge._curved: a quadric over the depth about it, any shape); one
    # hold's patch put it within 0.1-3.2 deg of the bottle's whole surface fitted across three runs. The page takes the
    # mean of the holds' normals, where their frames agree within SKIN_NORMAL_SPREAD_RAD; its height and turn as before.
    SKIN_NORMAL_SPREAD_RAD = np.radians(5.0)

    def _skin_normal(self, hint: np.ndarray) -> np.ndarray:
        """A curved page's normal under fewer than three gauge holds: the mean of the skin normals its holds measured
        (gauge.WristGauge.gauge), oriented like `hint`, from the holds whose frames' normals agree within
        SKIN_NORMAL_SPREAD_RAD; `hint` (the tilt the page started with) on a flat page or with no such hold."""
        if not self._curved():
            return hint
        # A stepped hold reads again at the same touch. Unnumbered reads each have their own vote.
        reads = [r for r in self._latest_gauge_reads() if r.get("normal") is not None]
        good = [np.asarray(r["normal"], float) for r in reads
                if np.radians(r.get("normal_spread_deg", 0.0)) <= self.SKIN_NORMAL_SPREAD_RAD]
        if not good:
            if reads:
                self.event(Event.KIND_PAGE, f"page tilt: the holds' skin normals spread past "
                           f"{np.degrees(self.SKIN_NORMAL_SPREAD_RAD):.0f} deg over their frames: the page keeps its tilt")
            return hint
        n = np.mean(good, axis=0)
        n = n / np.linalg.norm(n) * (1.0 if float(n @ hint) >= 0.0 else -1.0)
        self.event(Event.KIND_PAGE, f"page tilt: the skin's normal under {len(good)} hold(s), "
                   f"{np.degrees(np.arccos(np.clip(n @ hint, -1.0, 1.0))):.1f} deg from the page's start, "
                   f"{np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0))):.1f} deg from the base's z")
        return n

    CURVED_PLANE_MIN_WIDTH_M = 0.005
    CURVED_PLANE_MIN_ASPECT = 0.15
    CURVED_PLANE_MAX_SKIN_TILT_DEG = 15.0

    @classmethod
    def _curved_plane_narrow(cls, pts: np.ndarray) -> tuple[float, float] | None:
        _, singular, _ = np.linalg.svd(pts - pts.mean(axis=0))
        spread = singular / np.sqrt(len(pts))
        if spread[1] < cls.CURVED_PLANE_MIN_WIDTH_M or spread[1] < cls.CURVED_PLANE_MIN_ASPECT * spread[0]:
            return float(spread[0]), float(spread[1])
        return None

    def _curved_plane_off_skin(self, normal: np.ndarray, hint: np.ndarray) -> float | None:
        """Angle (deg) by which a curved-page 3-point plane disagrees with the holds' own measured skin normals,
        when past CURVED_PLANE_MAX_SKIN_TILT_DEG (e.g. two flank holds and one crest hold chording a cylinder)."""
        good = [np.asarray(r["normal"], float) for r in self._latest_gauge_reads()
                if r.get("normal") is not None
                and np.radians(r.get("normal_spread_deg", 0.0)) <= self.SKIN_NORMAL_SPREAD_RAD]
        if not good:
            return None
        skin = np.mean(good, axis=0)
        skin = skin / np.linalg.norm(skin) * (1.0 if float(skin @ hint) >= 0.0 else -1.0)
        deg = float(np.degrees(np.arccos(np.clip(abs(float(normal @ skin)), 0.0, 1.0))))
        return deg if deg > self.CURVED_PLANE_MAX_SKIN_TILT_DEG else None

    def _gauge_plane(self, points, hint, cfg, measured=None) -> tuple[np.ndarray, float] | None:
        """The plane through the wrist gauge's points under a fitted surface (residuals are the skin's curve, taken
        by _fit_surface). Returns None, keeping the holds' skin normal, when the points are too narrow across or their
        plane tilts past CURVED_PLANE_MAX_SKIN_TILT_DEG off the holds' measured skin normals."""
        measured = self.page_record if measured is None else measured
        pts = np.asarray(points, float)
        normal, d = geometry.fit_plane(pts, hint)
        if (narrow := self._curved_plane_narrow(pts)) is not None:
            self.event(Event.KIND_PAGE, "page plane: the {} wrist gauge points are too narrow across "
                       "({:.1f} x {:.1f} mm) to fix a curved page's tilt: skin normal kept".format(
                           len(pts), narrow[0] * 1e3, narrow[1] * 1e3))
            return None
        if (off_deg := self._curved_plane_off_skin(normal, hint)) is not None:
            self.event(Event.KIND_PAGE, "page plane: the {} wrist gauge points' plane tilts {:.1f} deg off "
                       "the holds' measured skin normals: skin normal kept".format(len(pts), off_deg))
            return None
        residual = pts @ normal + d
        measured["height"] = {"method": "wrist gauge plane under a curved page",
                              "residuals_m": residual.tolist()}
        self.event(Event.KIND_PAGE, "page plane through {} wrist gauge points under a curved page (their curve "
                   "{:.2f} mm from it at most)".format(len(pts), float(np.max(np.abs(residual))) * 1e3))
        return normal, d

    def _page_prior(self, cam, info, sources, warn_m, carry: bool = True) -> dict | None:
        """Where the touches start: the paper the last accepted touches on this page found (returned), else the cameras'
        fused height. The cameras are no witness of the paper's height: on 2026-10-03 the overhead depth plane stood
        8-10 mm and the wrist depth up to 15 mm over the paper the arm touched (1-3 mm over its base, as the 2026-09-29
        touch found it), so a search from them is long and meets the guard's trips in the air first. A mid-draw set-up
        (`carry` False) carries only its ready pose (_page_ready)."""
        from tatbot_session import inspect as ins

        # a set-up the overhead places mid-draw is a sheet that moved, rose or went unread: on a limb lifted 12 mm the
        # paper this run's first setup touched put the ready pose and the first hold in the skin (review, 2026-10-19)
        carried = self._carried_paper(cam, info, height=carry and not self._curved())   # curved: _level_prior
        if (paper := "offset_m" in (carried or {})) or len(sources) > 1 and not self._curved():
            offset = carried["offset_m"] if paper else ins.fuse_heights(sources, warn_m=warn_m)["offset_m"]
            self.prior_correction = geometry.translation([0.0, 0.0, offset])
        if paper:
            self.event(Event.KIND_PAGE, f"the paper as run {carried['run']} touched it, {carried['offset_m'] * 1e3:+.1f} mm "
                       f"over the overhead page, {carried['age_s'] / 60:.0f} min ago")
        return carried

    # A curved page placed afresh (not kept) starts on the overhead's own page, as a stack's first setup does: the last
    # correction keeps only its XY offset in that page's plane (the gauge tip's offset from the TCP is ~7.9 mm of a fresh
    # set-up's shift), never its height or tilt, nor a carried paper's height, and the last field goes. The locate's
    # views, the ready move and the first hold are judged on it. The overhead reads each skin 4.7-9.3 mm over the gauge's,
    # its own way: a silicone's -7.0 mm, carried, stood a live forearm's first hold 7.6 mm over it (2026-10-20), and a
    # later one's would have left the ready move's floor 0.4-4.1 mm over the next. On the overhead's page the ready pose
    # and the first hold stand 14.5-18 mm up, and the hold steps down 5 mm at a time on frames that agree (_step).
    def _level_prior(self) -> None:
        c = self.prior_correction
        if abs(c[2, 3]) > 1e-4 or c[2, 2] < 1.0 - 1e-6:
            self.event(Event.KIND_PAGE, "a curved page set up afresh: its holds start on the overhead's page, not "
                       f"{c[2, 3] * 1e3:+.1f} mm, {np.degrees(np.arccos(min(c[2, 2], 1.0))):.1f} deg off it as the last's")
        if not self._offset_carries(float(np.hypot(c[0, 3], c[1, 3])), self.page_record):
            c = np.eye(4)
        self.correction = self.prior_correction = geometry.translation(c[:2, 3])
        self.surface_field, self._surface_chart = None, None
        last, heading = self.page_record.get("camera_at_setup"), (self.page_record.get("ready") or {}).get("heading")
        if np.hypot(c[0, 3], c[1, 3]) > 0.0 and last is not None and heading is not None:   # turned with the pen's
            self._carried_yaw = ready.heading_yaw(np.asarray(last, float), np.asarray(heading, float))   # heading

    def _carry_path(self):

        return None if self.run_dir is None else Path(self.run_dir).parents[1] / f"page-touched-{self.arm}.json"

    def _carried(self) -> dict:   # where the last accepted touches found the paper (_carry_paper), else {}
        path = self._carry_path()
        return self.carried or (json.loads(path.read_text()) if path is not None and path.exists() else {})

    def _carried_paper(self, cam, info, height: bool = True) -> dict | None:
        """The paper the last accepted touches found, while it is the same page: the same print, the cameras' page
        within page.carry_move_m of where it was then, no older than page.carry_max_s; None otherwise. Its ready pose,
        and with `height`, within RISE_M of it along its normal, an offset along the camera page's normal (offset_m)."""
        page, record = self.stack["page"], self._carried()
        if not record or record.get("arm") != self.arm or record.get("pattern_id") != info.get("pattern_id"):
            return None
        then, age = np.asarray(record["camera"], float), self.clock.utc() - float(record["utc_s"])
        if float(record.get("pad_m", 0.0)) != self.pad_m:   # another pad's top, or the bare skin
            return None
        carry_max_s = float(page.get("carry_max_s", 43200.0))   # 0: never (a simulator's runs share one clock)
        if carry_max_s <= 0.0 or age > carry_max_s or \
                np.linalg.norm(then[:3, 3] - cam[:3, 3]) > float(page.get("carry_move_m", 0.015)):
            return None
        out = {"run": record.get("run", ""), "age_s": age, "ready": record.get("ready")}   # the page's IK branch, heading
        if not height or record.get("plane") is None:   # a curved page's run carries no plane for its skin
            return out
        n, d = np.asarray(record["plane"][:3], float), float(record["plane"][3])
        if abs(rise := float((cam[:3, 3] - then[:3, 3]) @ n)) > self.RISE_M:   # a limb lifted under 15 mm
            self.event(Event.KIND_PAGE, f"the cameras' page stands {rise * 1e3:+.1f} mm along its normal from where "
                       f"run {out['run']} touched the paper: its height not carried")
        else:
            out["offset_m"] = -(float(n @ cam[:3, 3]) + d) / float(n @ cam[:3, 2])
        return out

    def _carry_paper(self, cam, info) -> None:
        """Keeps where this run's accepted touches tripped (the trips' own heights, not the first-contact
        estimates: the next run judges trips against it) for the next run on the same page, with the ready pose
        they were measured from: the next run takes the same IK branch, so the height it starts from is its own. A
        curved page's trips carry no plane: their mean over a curved skin is no paper's height, and a later run on the
        same print with page.surface.mode plane would start from it (_carried_paper)."""
        n = cam[:3, 2]
        trips = [float(np.asarray(t["tcp"])[:3, 3] @ n) for t in self.page_record["touches"]]
        if not trips:   # no touches this run: the paper is where it was
            return
        locate = self.page_record.get("locate") or {}
        first = next((v["azimuth_deg"] for v in locate.get("views") or () if "azimuth_deg" in v), None)
        self.carried = {"arm": self.arm, "pattern_id": info.get("pattern_id"), "camera": cam.tolist(), **self._pad_record(),
                        "plane": None if self._curved() else [*n.tolist(), -float(np.mean(trips))],
                        "utc_s": self.clock.utc(),
                        "run": self.run_dir.name if self.run_dir is not None else "",
                        "ready": self.page_record.get("ready"),
                        "view_deg": self._carried().get("view_deg") if first is None else first,
                        "view_base_deg": self._carried_view() if first is None else
                        float(first + np.degrees(_yaw(np.asarray(locate["overhead"])))) % 360.0}
        path = self._carry_path()
        if path is not None:
            path.write_text(json.dumps(self.carried, indent=1) + "\n")

    def _carried_view(self) -> float | None:
        """The carried first view's azimuth about the base's z from its x; a file from before it was carried so, its
        page azimuth (view_deg) turned by the page it was carried with."""
        carried = self._carried()
        if carried.get("view_base_deg") is not None:
            return float(carried["view_base_deg"])
        if carried.get("view_deg") is None or carried.get("camera") is None:
            return None
        return float(carried["view_deg"] + np.degrees(_yaw(np.asarray(carried["camera"])))) % 360.0

    @staticmethod
    def _height_sources(sources, contacts, n, o, cfg) -> list:
        """Every sensor is a height along the page normal at the page centre: the overhead page, the wrist depth
        plane, each touch's first contact. Inverse-variance fused; one far from the rest is named in a warning,
        never dropped (bench 2026-09-26). The wrist camera sees the page, not the tip, so once the tip has
        touched, the wrist plane starts the touches and checks them but no longer votes."""
        touches = [(f"touch {i}", float((np.asarray(c) - o) @ n), float(cfg.get("touch_sigma_m", 0.002)))
                   for i, c in enumerate(contacts)]
        return [s for s in sources if not touches or s[0] != "wrist depth"] + touches

    def _compare_planes(self, contacts, n, o, measured) -> None:
        """Every flat run measures the wrist depth plane against the touches, and the three planes' tilts against each
        other, so the wrist bias in stack.yaml and the choice of tilt rest on numbers (page_record["planes"]). Not on a
        curved page, where planes' angles are the skin's curve."""
        if self._curved():
            return

        def angle(a, b):
            return float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a, b))), -1.0, 1.0))))

        nd = None
        views = [v["depth"] for v in (self.page_record.get("locate") or {}).get("views", []) if v.get("depth")]
        out, words = {}, []
        if views and contacts:
            nd = np.mean([v["normal"] for v in views], axis=0)
            nd /= np.linalg.norm(nd)
            p0 = o + float(np.median([v["offset_m"] for v in views])) * n
            over = [float((p0 - np.asarray(c)) @ nd / (n @ nd)) for c in contacts]
            bias = float(self.stack["page"]["height"].get("wrist_depth_bias_m", 0.0))
            out.update(wrist_over_touches_m=over, wrist_tilt_deg=angle(nd, n))
            words.append(f"wrist depth {np.mean(over) * 1e3:+.2f} mm over the touches (spread "
                         f"{np.ptp(over) * 1e3:.2f}, usually {bias * 1e3:+.1f}), {angle(nd, n):.2f} deg from the overhead")
            if abs(np.mean(over) - bias) > 0.002:
                words.append(f"the tip sits {(np.mean(over) - bias) * 1e3:+.1f} mm from where the wrist camera "
                             "expects it: a touch that tripped in the air, or the tool moved in its holder")
        if len(contacts) >= 3:
            nt, _ = geometry.fit_plane(contacts, n)
            out["touch_tilt_deg"] = angle(nt, n)
            words.append(f"touches {angle(nt, n):.2f} deg from the overhead"
                         + (f", {angle(nt, nd):.2f} deg from the wrist depth" if views and contacts and nd is not None else ""))
        if words:
            measured["planes"] = out
            self.event(Event.KIND_PAGE, "planes: " + "; ".join(words))

    def _constellation_active_ids(self) -> set[int]:
        for trk in (self._constellation_tracker,
                    getattr(self.tracker, "constellation", None)):
            if trk is not None and hasattr(trk, "active_marker_ids"):
                return set(trk.active_marker_ids())
        ref = self._constellation_ref
        if ref is None:
            return set()
        excluded = set((self.page_record or {}).get("excluded_markers") or ())
        ids = ref.marker_ids() if hasattr(ref, "marker_ids") else (getattr(ref, "corners_base", None) or {}).keys()
        return set(ids) - excluded

    def _filter_active_constellation_ref(self, ref, *, extra_excluded=()):
        from tatbot_session.constellation import without_markers

        if ref is None:
            return None
        excluded = set((self.page_record or {}).get("excluded_markers") or ()) | {int(m) for m in extra_excluded}
        corners = getattr(ref, "corners_base", None) or {}
        if not excluded:
            return ref
        active = sorted(m for m in corners if m not in excluded)
        if not active:
            return ref if not extra_excluded else None
        if len(active) == len(corners):
            return ref
        return without_markers(ref, excluded)

    def _active_constellation_ref(self):
        return self._filter_active_constellation_ref(self._constellation_ref)

    def _fresh_constellation_obs(self, since: float) -> list:
        node = getattr(self, "node", None)
        if node is None or not hasattr(node, "measured_constellations"):
            return []
        rows = node.measured_constellations(self.arm, since)
        if not rows:
            return []
        if rows[-1][0] > self.clock.now():
            return []
        cutoff_fn = getattr(node, "first_constellation_after_retirement", None)
        if callable(cutoff_fn):
            first = cutoff_fn()
            rows = [(t, obs) for t, obs in rows if t >= first]
        sanitized = []
        for t, obs in rows:
            clean = self._filter_overhead_corners(obs.corners_base, None, log_drops=False)
            if clean or not obs.corners_base:
                updated = (dataclasses.replace(obs, corners_base=clean)
                           if len(clean) != len(obs.corners_base) else obs)
                sanitized.append((t, updated))
        return sanitized

    def _constellation_watch_refs(self, ref, *, min_markers: int = 2) -> list[tuple[object, np.ndarray | None]]:
        """Ordered `(align_ref, base_slide)` candidates for per-exposure overhead alignment.

        Prefer bias-free physical setup-seen corners paired with their calibrated `overhead_bias` when setup
        recorded them (preserving stationary-subset stability AND exact calibrated rotation without identity-slide
        discontinuities), falling back per exposure to the full active calibrated reference so markers occluded at
        setup remain active in the move watch."""
        from tatbot_session.constellation import ConstellationReference, overhead_markers

        cal_ids = set(overhead_markers(ref))
        candidates: list[tuple[object, np.ndarray | None]] = []
        watch_corners = self._constellation_watch_corners
        if watch_corners:
            watch_ids = [m for m in sorted(watch_corners) if m in cal_ids]
            if len(watch_ids) >= min_markers:
                if ref.overhead_bias:
                    phys_watch = {
                        m: np.asarray(watch_corners[m], float).reshape(4, 3)
                        - np.asarray(ref.overhead_bias[m], float).reshape(4, 3)
                        for m in watch_ids
                    }
                    watch_bias = {m: np.asarray(ref.overhead_bias[m], float).reshape(4, 3) for m in watch_ids}
                else:
                    phys_watch = {m: np.asarray(watch_corners[m], float).reshape(4, 3) for m in watch_ids}
                    watch_bias = {}
                setup_slid = np.asarray(self._setup_slid, float).reshape(4, 4)
                candidates.append((ConstellationReference(corners_base=phys_watch, overhead_bias=watch_bias), setup_slid))
        slid = self._slid_overhead() if hasattr(self, "_slid_overhead") else np.eye(4, dtype=float)
        if np.allclose(slid, np.eye(4), rtol=0.0, atol=1e-12):
            candidates.append((ref, None))
        else:
            candidates.append((
                ConstellationReference(
                    corners_base={m: c @ slid[:3, :3].T + slid[:3, 3] for m, c in ref.corners_base.items()},
                    overhead_bias=ref.overhead_bias,
                ),
                slid,
            ))
        return candidates

    @staticmethod
    def _align_constellation_exposure(
        watch_refs: list[tuple[object, np.ndarray | None]],
        obs,
        plane_normal: np.ndarray | None,
        *,
        min_markers: int = 2,
    ) -> np.ndarray | None:
        """The exposure `obs` laid by the watch candidates that place it by the most of its calibrated stickers.

        A smaller candidate never shadows a larger one: two setup stickers cannot speak for a sheet whose other
        calibrated stickers, on this same exposure, show it rolled about their baseline. Among candidates using
        equally many, the first in order (the setup-seen corners) decides; a refused alignment of those leaves the
        exposure unplaced rather than falling back to fewer stickers."""
        from tatbot_session.constellation import align_reference_to_overhead, overhead_markers

        sharing = []
        for align_ref, base_slide in watch_refs:
            shared = {m: obs.corners_base[m] for m in overhead_markers(align_ref) if m in obs.corners_base}
            if len(shared) >= min_markers:
                sharing.append((align_ref, base_slide, shared))
        most = max((len(shared) for *_, shared in sharing), default=0)
        deciding = next(((r, s, shared) for r, s, shared in sharing if len(shared) == most), None)
        if deciding is None:
            return None
        align_ref, base_slide, shared = deciding
        aligned = align_reference_to_overhead(
            align_ref, shared, plane_normal=plane_normal, min_markers=min_markers,
        )
        if aligned is None:
            return None
        t_mat = np.eye(4, dtype=float)
        t_mat[:3, :3], t_mat[:3, 3] = aligned
        return (t_mat @ base_slide) if base_slide is not None else t_mat

    def _constellation_overhead_poses(self, since: float, *, min_markers: int = 2) -> list[tuple[float, np.ndarray]]:
        rows = self._fresh_constellation_obs(since)
        return [(t, p) for t, p in self._constellation_exposure_poses(rows, min_markers=min_markers) if p is not None]

    def _constellation_exposure_poses(self, rows: list, *, min_markers: int = 2) -> list[tuple[float, np.ndarray | None]]:
        """Each exposure of `rows` laid on the active reference, None where it cannot be: one read of the history
        decides, so an exposure arriving meanwhile is never paired with an older one's pose."""
        ref = self._active_constellation_ref()
        if ref is None:
            return [(t, None) for t, _ in rows]
        watch_refs = self._constellation_watch_refs(ref, min_markers=min_markers)
        plane_normal = self.used()[:3, 2] if self.camera is not None else None
        return [(t, self._align_constellation_exposure(watch_refs, obs, plane_normal, min_markers=min_markers))
                for t, obs in rows]

    @staticmethod
    def _median_se3(poses: list[np.ndarray]) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        base_rot = poses[0][:3, :3]
        rotvecs = np.array([Rotation.from_matrix(base_rot.T @ p[:3, :3]).as_rotvec() for p in poses])
        out = np.eye(4, dtype=float)
        out[:3, :3] = base_rot @ Rotation.from_rotvec(np.median(rotvecs, axis=0)).as_matrix()
        out[:3, 3] = np.median([p[:3, 3] for p in poses], axis=0)
        return out

    def _constellation_delta(self, t_now: np.ndarray, points: np.ndarray) -> tuple[float, float, float]:
        used = self.used()
        slid = self._slid_overhead()   # the overhead's alignment now against its own as the page was set
        step = t_now @ np.linalg.inv(slid)
        pts = np.atleast_2d(np.asarray(points, float))[:, :2]
        at = used @ np.c_[pts, np.zeros(len(pts)), np.ones(len(pts))].T
        diff = (step @ at - at)[:3]
        shift = float(np.max(np.linalg.norm(diff, axis=0)))
        rise = float(np.max(np.abs(used[:3, 2] @ diff)))
        turn = float(geometry.rotation_angle(slid, t_now))
        return shift, rise, turn

    def _moved_by_constellation(self, points: np.ndarray) -> str:
        since = max(self.overhead_at, self._wrist_led,
                    self._still_from)
        poses = self._constellation_overhead_poses(since)
        if not poses:
            return ""
        t_now = self._median_se3([p for _, p in poses[-self.WATCH_POSES:]])
        shift, rise, turn = self._constellation_delta(t_now, points)
        page = self.stack["page"]
        stop = self._track_stop_m()
        shift_lim = stop or float(page.get("replan_translation_m", 0.050))
        rot_lim = self.MOVED_RAD if stop else float(page.get("replan_rotation_rad", self.MOVED_RAD))
        if shift <= shift_lim and turn <= rot_lim and rise <= self.WATCH_RISE_M:
            return ""
        return (f"constellation overhead reads the sheet {shift * 1e3:.1f} mm, "
                f"{rise * 1e3:+.1f} mm normal, {np.degrees(turn):.1f} deg from the page")

    def refresh_page(self, program: dict, ledger, op_id: str = "") -> None:
        """Set the page up again (_reacquire, then _kept_page) when the sheet moved since this run set it up: first in
        every stroke's loop, before the watch or a hover moves the arm over it. With the print's markers kept, by them
        (_watch_marks), never the overhead's pose, whose tilt and height are a plane's over a curved skin: a still
        forearm's read 5.4 mm, 13.8 deg (2026-10-19). A page without them (a mock's) is judged by its pose, past
        page.replan_*."""
        page = self.stack["page"]
        if page["source"] == "fixed" or self.camera is None or self._static():
            return
        if peel_why := self._take_peel_stop():
            self._afresh = True
            self._reacquire_move(program, ledger, peel_why, op_id)
            return
        if self._is_constellation_active(program):
            if why := self._moved_by_constellation(self._drawing(program)):
                self._reacquire_move(program, ledger, why, op_id)
            return
        if self.marks is not None:
            return self._watch_marks(program, ledger, op_id)
        if why := self._moved_by_pose():
            self._reacquire_move(program, ledger, why, op_id)

    def _moved_by_pose(self) -> str:
        """What the overhead's newest pose of the sheet says of a move from where the page was set up, past
        page.replan_* (a page without the print's markers kept), or ""."""
        page, newest = self.stack["page"], self.node.camera_page(self.arm)
        if newest is None:
            return ""
        cam, now = self.page_overhead(), self._overhead_now(newest[0])
        shift, turn = float(np.linalg.norm(now[:3, 3] - cam[:3, 3])), geometry.rotation_angle(cam, now)
        if shift <= page["replan_translation_m"] and turn <= page["replan_rotation_rad"]:
            return ""
        return (f"the overhead reads the sheet {shift * 1e3:.1f} mm, {np.degrees(turn):.1f} deg (by its pose) from "
                "where the page was set up, past page.replan_*")

    def _risen_or_tilted(self) -> str:
        """Immediate normal rise (past WATCH_RISE_M) or out-of-plane tilt (past MOVED_RAD, two readings at least) by
        the overhead's newest marker moves, or ""."""
        moves = self._mark_moves()
        moved = _median_move(moves)
        if moved is not None and abs(moved[3]) > self.WATCH_RISE_M:
            return (f"the print's markers read the sheet {moved[3] * 1e3:+.1f} mm along its normal, past "
                    f"{self.WATCH_RISE_M * 1e3:.0f} mm")
        if len(moves) >= 2 and (tilt := geometry.tilt_rad(geometry.median_slope(moves))) > self.MOVED_RAD:
            return (f"the print's markers read the sheet tilted {np.degrees(tilt):.1f} deg, past "
                    f"{np.degrees(self.MOVED_RAD):.0f} deg")
        return ""

    def _moved_by_marks(self, points: np.ndarray) -> str:
        """What the overhead's readings of the print's markers say of the sheet as _watch_marks judges it, without
        acting on it: a rise past WATCH_RISE_M, a tilt past MOVED_RAD, or a move the watch has fired or not yet held at
        `points` (the drawing's box); "" for neither, or with no markers kept."""
        if not self.marks:
            return ""
        if why := self._risen_or_tilted():
            return why
        verdict, why = self._sheet_watch_at(points)
        return "" if verdict is None else f"the print's markers read the sheet {why}"

    def moved_off_work(self) -> str:
        """What the overhead read of the sheet moving while the arm stood off the work, at the palette (cap.Cycle.back,
        before a dip's return to the page standoff), judged as refresh_page judges it at the next stroke: by the print's
        markers at the drawing the set-up watched, else by the overhead's pose; "" when it read no move, or watches
        none (a fixed page, a page set up from nothing the overhead measured)."""
        page = self.stack["page"]
        if page["source"] == "fixed" or self.camera is None or self._static():
            return ""
        if peel_why := self._peel_reacquire_why:
            return peel_why
        if self._is_constellation_active():
            pts = self._watch_pts if self._watch_pts is not None else np.zeros((1, 2))
            return self._moved_by_constellation(pts)
        if self.marks is not None:
            return "" if self._watch_pts is None else self._moved_by_marks(self._watch_pts)
        return self._moved_by_pose()

    WAIT_S, CLEAR_S = 15, 3   # a move not yet held page.track.watch hold_s waits this long; with no reading of the
    # markers in CLEAR_S of it the arm clears the overhead's view (it hides the print)

    def _watch_marks(self, program: dict, ledger, op_id: str) -> None:
        """Set up again for a rise past WATCH_RISE_M, a tilt past MOVED_RAD, or a move _waited reads. A drift is
        _follow_marks'. A page the wrist placed blind takes its reference once three readings come in follow_s."""
        if self.marks == {}:
            if geometry.window(self._marks(self.marked_at), self._watch()["follow_s"]):
                self._rebase(ledger, "the overhead reads the print again", op_id)
            return
        if why := self._risen_or_tilted():
            return self._reacquire_move(program, ledger, why, op_id)
        verdict, why = self._waited(program, ledger, op_id)
        if verdict is not None and not self.stopping():
            self._reacquire_move(program, ledger, f"the print's markers read the sheet {why}", op_id)

    HOVER_WATCH_S = 10   # a hover stop this long (a view cleared for the overhead, a rehover): the watch judges again

    def _moved_meanwhile(self, program: dict, began: float, op_id: str) -> bool:
        """After a hover stop since `began` that lasted HOVER_WATCH_S, whether the overhead's readings read the sheet
        moved as _watch_marks judges it (a rise past WATCH_RISE_M, a move fired or not yet held): the stroke's loop then
        goes round again from refresh_page before it goes down, not on the judgement from before the hover. On
        2026-10-24 a forearm moved 45 mm under the pen: its hover cleared the view and waited 41 s, the readings that
        came in meanwhile read the move, and the stroke went down 18 mm off it (the mid-stroke stop lifted it)."""
        if not self.marks or self.clock.now() - began < self.HOVER_WATCH_S:
            return False
        if not self._moved_by_marks(self._drawing(program)):
            return False
        self.event(Event.KIND_PAGE, "track: the overhead read the sheet move during the hover: judged again before the "
                   "stroke goes down", op_id)
        return True

    # _sheet_watch, a move not yet held waited out up to WAIT_S, the pen lifted and the machine off (MARKS_S more from a
    # cleared view: a lifted pen hid the right forearm's print before every stroke, 2026-10-20), back to ready from there
    # unless it lasts. Still pending at the end is a move.
    def _waited(self, program: dict | None, ledger, op_id: str = "") -> tuple[str | None, str]:
        verdict, why = self._sheet_watch(program)
        if verdict != "pending":
            return verdict, why
        self.machine_off()
        self.lift_off("lift while the overhead reads the sheet", ledger)
        self.event(Event.KIND_PAGE, f"the print's markers read the sheet {why}: waiting up to {self.WAIT_S} s for it to "
                   "stay there or come back", op_id)
        at, cleared, until = self.clock.now(), False, self.clock.now() + self.WAIT_S
        while verdict == "pending" and self.clock.now() < until and not self.stopping():
            if not cleared and self.clock.now() >= at + self.CLEAR_S and not self._timed_moves(at):
                self.clear_view(ledger)
                cleared, until = True, max(until, self.clock.now() + self.MARKS_S)
            self.clock.sleep(1.0)
            verdict, why = self._sheet_watch(program)
        if cleared and verdict is None and not self.stopping():
            self.go_ready(ledger)
        return verdict, why

    def _sheet_watch(self, program: dict | None) -> tuple[str | None, str]:
        """geometry.sheet_watch at the drawing from the page (_followed); its total page.track.watch's on a curved
        page, page.replan_* on a flat one."""
        return self._sheet_watch_at(self._drawing(program))

    def _sheet_watch_at(self, points: np.ndarray) -> tuple[str | None, str]:
        """_sheet_watch at `points`, page metres (the drawing's box)."""
        page, cfg = self.stack["page"], self._watch()
        total = ((cfg["total_m"], cfg["total_rad"]) if self._curved() else
                 (page["replan_translation_m"], page["replan_rotation_rad"]))
        return geometry.sheet_watch(self._timed_moves(max(self.marked_at, self._wrist_led)), points,
                                    self._followed(), total, cfg)

    # The move the page has followed since setup (slid), 3 x 3 in its plane: the markers' moves' frame.
    def _followed(self, page=None) -> np.ndarray:
        page = self.used() if page is None else page
        setup_slid = np.asarray(self._setup_slid, float)
        slid_rel = self.slid @ np.linalg.inv(setup_slid)
        return (np.linalg.inv(page) @ slid_rel @ page)[np.ix_([0, 1, 3], [0, 1, 3])]

    def _drawing(self, program: dict | None) -> np.ndarray:
        """The drawing's box's corners and centre (page metres), where a move of the sheet is measured."""
        centre, half = geometry.program_box(program) or (np.zeros(2), np.zeros(2))
        return centre + half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, 0]])

    # The overhead's watch starts again from the sheet as it reads it now, the page in use standing for it: its markers
    # (_mark_reference) and poses over the newest page.track.watch follow_s, no slide followed since; a page row keeps
    # it.
    def _rebase(self, ledger, why: str, op_id: str = "") -> None:
        since = (now := self.clock.now()) - self._watch()["follow_s"]
        poses = getattr(self.node, "measured_pages", lambda *a: [])(self.arm, since)
        self.overhead = _median_pose(self.page_overhead(), poses) if poses else self.page_overhead()
        if self.tracker is not None:
            self.tracker.rebased()
        self.slid, self.overhead_at = np.eye(4), now
        self._mark_reference(since)
        self.placed = self.placed and self._place(self.camera @ self.correction, self.marks)
        self.page_record.update(overhead=self.overhead.tolist(), slid=self.slid.tolist())
        ledger.append("page", self.arm, page=self.page_record, workspace=self.workspace())
        self.event(Event.KIND_PAGE, f"track: {why}: its watch starts from the sheet as it reads it now", op_id)

    def guarded(self, traj, guard: int = names.GUARD_TIP_LAG, should_stop=None, *, on_cancel=None) -> tuple[str, str, np.ndarray | None]:
        """Run a touch plan under a driver guard; returns (status, text, trip joints when it tripped). The
        tip-lag guard is armed at the first TOUCH knot, after the fast leg's own lag has decayed. The probe
        has no such false trips: its guard is armed at rest before the plan starts, so a probe that is silent
        or already triggered stops nothing but the start (status "refused"). The guard's own latch is
        unlatched here; self.touch_stop is the last knot reached."""
        probe = guard == names.GUARD_PROBE
        ours = names.LATCH_GUARD_PROBE if probe else names.LATCH_GUARD_TIP_LAG
        rows = np.flatnonzero(np.asarray(traj.phase) == P.PHASE_TOUCH)
        t_arm = float(traj.t[rows[0]]) if len(rows) and not probe else 0.0
        armed = {"done": probe}
        self.touch_stop = 0

        def tick(i: int) -> None:
            if not armed["done"] and traj.t[i] >= t_arm:
                armed["done"] = True
                self.io.write(guard_mode=guard)
            self.touch_stop = i
            self.feedback(phase=int(traj.phase[i]))

        try:
            if probe:
                self.io.write(guard_mode=guard)
                self.io.wait(lambda: self.io.latched or self.io.safety.get("guard_mode") == guard, 1.0)
            status, _, text = (("latched", 0, self.io.latch_text()) if self.io.latched
                               else self.io.execute(traj, should_stop=should_stop or self.stopping, on_tick=tick))
            if on_cancel is not None and status == "cancelled" and not self.stopping() and not self.io.latched:
                status, text = self._stationary_comparison(on_cancel)
        finally:
            stopped = self.io.latched and self.io.latch_reason == ours
            tripped = stopped and (not probe or self.io.flag("guard_tripped"))
            q_trip = self.io.trip_joints() if tripped else None
            refusal = self.probe_refusal() if stopped and not tripped else ""
            self.io.write(guard_mode=names.GUARD_NONE)
            self._snag = names.GUARD_NONE
        if stopped:
            ok, why = self.io.unlatch()
            if not ok:
                raise RuntimeError(f"unlatch after the touch {'trip' if tripped else 'guard'}: {why}")
        if tripped:
            return "tripped", text, self.io.measured() if q_trip is None else q_trip
        return ("refused", refusal, None) if stopped else (status, text, None)

    def _stationary_comparison(self, hold):
        if not self.io.cancel_confirmed:
            return "failed", "trajectory cancellation was not confirmed"
        try:
            hold()
        except Exception as error:
            if self.io.latched:
                return "latched", self.io.latch_text()
            return "incomplete", str(error)
        return "held", "comparison recorded"

    def probe_refusal(self) -> str:
        """Why the probe guard held without a touch (the driver's log line has it too)."""
        if self.io.flag("probe_triggered"):
            return "the probe guard held: the probe read triggered when armed (still touching, or a broken wire)"
        return "the probe guard held: no fresh probe frame (is the probe relay up, and the stack up with --probe?)"

    def refine_contact(self, samples, normal) -> dict | None:
        """First contact from a touch's recordings, three ways: the tip height along the page normal by FK
        (encoders; right until the arm and mount start to give), the tip force along the tool from the
        joint torques (its ramp extrapolated to zero, geometry.first_contact), and the overhead EE
        fiducial against FK of the same frame (the gap opens when the EE stops and the encoders do not,
        geometry.fiducial_contact_time). Returns the fused offset of first contact over the trip with
        each estimate, or None when neither found one."""
        from tatbot_description import names as dnames

        samples = samples[::4]   # 400 Hz joint states; 100 Hz is plenty for a 0.2 mm/s descent
        if len(samples) < 20:
            return None
        heights = np.array([float(self.kin.fk(q)[:3, 3] @ normal) for q, _, _ in samples])
        forces = [geometry.tip_force_along_tool(self.kin, q, tau) for q, tau, _ in samples]
        estimates = []
        force = geometry.first_contact(heights, forces, nominal_n_m=float(self.motion["touch"].get("give_n_m", 1500.0)))
        if force is not None:
            estimates.append(("force", force["offset_m"], 0.0006 if force["method"] == "fit" else 0.001))
        fid = None
        ee = getattr(self.io, "ee_samples", [])
        if len(ee) >= 16:
            ts = np.array([s[2] for s in samples])
            frame = dnames.EE_TRACKING_FRAME.format(arm=self.arm)
            et = np.array([e[0] for e in ee])
            inside = (et >= ts[0]) & (et <= ts[-1])
            if inside.sum() >= 16:
                idx = np.clip(np.searchsorted(ts, et[inside]), 0, len(ts) - 1)
                gap = [float((ee_p - self.kin.frame(samples[i][0], frame)[:3, 3]) @ normal)
                       for (_, ee_p, _), i in zip([e for e, k in zip(ee, inside, strict=True) if k], idx, strict=True)]
                fid = geometry.fiducial_contact_time(et[inside], gap)
                if fid is not None:
                    h_c = float(np.interp(fid["t_c"], ts, heights))
                    sigma = max(0.0003, float(np.std(gap)) / np.sqrt(fid["after"]))
                    estimates.append(("fiducial", h_c - heights[-1], sigma))
        top = float(self.motion["touch"].get("first_contact_max_m", 0.005))
        estimates = [e for e in estimates if -0.001 <= e[1] <= top]   # further from the trip is no contact estimate
        if not estimates:
            return None
        w = np.array([1.0 / s ** 2 for _, _, s in estimates])
        offset = float(np.sum(w * np.array([o for _, o, _ in estimates])) / w.sum())
        return {"offset_m": offset, "sigma_m": float(1.0 / np.sqrt(w.sum())),
                "estimates": [{"name": n, "offset_m": o, "sigma_m": s} for n, o, s in estimates],
                "force": force, "fiducial": fid, "method": "+".join(n for n, _, _ in estimates),
                "stiffness_n_m": (force or {}).get("stiffness_n_m", 0.0), "rise_n": (force or {}).get("rise_n", 0.0)}

    def page_touches(self, points_xy, ledger=None, known: bool = False, first: int = 0) -> list[np.ndarray]:
        """A guarded descent at each point; a trip counts once another meets it. The guard's contact force,
        read from the joint torques, also trips with nothing under the pen (a joint's stiction winding up
        at 0.2 mm/s ramps it like the paper does: two of three touches, 13 mm over the page, 2026-10-03).
        So each trip is followed by a descent from touch.confirm_back_m over the lowest trip so far: the
        page stops it again within confirm_tol_m, while a trip in the air leaves room and the next goes lower.
        A trip the arm's own cables cause repeats at the same pose (three at one touch, 2026-10-03), so each
        confirming descent turns the tool confirm_turn_deg about its axis, alternating sides: every joint and
        the cables' pull change, the page does not. Once the paper is known (`known`: the prior is where the
        last accepted touches tripped; or this run's first accepted touch), a descent starts known_above_m over
        it and a trip more than known_band_m over it is in the air and not counted. An ultrasound probe's own picture
        says which trips met skin (_picture_skin): one it shows in the air is not counted, and two it shows on the skin
        are enough, or the spot's first alone (_one_is_enough). A flat page's: a curved page's holds
        are its strokes' own (_stroke_hold)."""
        from tatbot_motion import plan_touch

        if self.camera is None:
            raise RuntimeError("no page pose known")
        cam = self.camera
        touch = self.motion["touch"]
        above = float(touch.get("start_above_m", 0.010))
        face = self._ungaugeable()
        slow = touch.get("face_slow_m_s") if face else None   # None: touch.slow_m_s
        recorded = ((self.page_record or {}).get("ready") or {}).get("heading")
        heading = self.tcp() if recorded is None else np.asarray(recorded, float)
        contacts, self._hop_from = [], None   # every touch's heading: the turns never add up across holds either
        paper = {"known": known, "level": 0.0}   # the paper's trip height over the prior page, once known
        points = [np.asarray(p, float) for p in points_xy]
        for i, xy in enumerate(points, start=first):
            trips, seen = [], []   # the trips that count, and every trip, as tip heights over the prior page (m)
            shown = {True: [], False: []}   # the trips the probe's picture shows on the skin, and in the air
            gauged = self._gauge_point(i, xy, paper, above, heading, ledger)
            if gauged is not None:   # page.height.gauge use: the gauge is the touch ([]: no steady reading there)
                contacts += gauged
                if i == first + len(points) - 1:   # the holds before it lift on the way to the next (_hold_travel)
                    self.lift(f"touch {i} lift", ledger)
                continue
            while True:
                prior = cam @ self.prior_correction
                paper["start"] = self._face_start(prior) if face else None
                start_above, start = self._touch_start(prior, xy, trips + shown[False], len(seen), paper, heading)
                traj = self.knots(plan_touch(q_seed=self.io.seed(), start_base_from_tcp=start,
                                             direction=-prior[:3, 2], max_travel_m=self._touch_travel(start_above),
                                             kin=self.kin, motion=self.motion, prior_distance_m=start_above,
                                             speed_m_s=slow))
                status, text, q_trip, samples, skin = self._descend(traj, i, len(seen) + 1, ledger)
                if status == "tripped":
                    q_arr = self.io.measured() if q_trip is None else q_trip
                    contact = self.kin.fk(q_arr)
                    seen.append(float((contact[:3, 3] - prior[:3, 3]) @ prior[:3, 2]))
                    if skin is not None:
                        shown[skin].append(seen[-1])
                    if not self._spot_met(i, trips, seen, paper, shown, prior):
                        self.lift(f"touch {i} lift", ledger)   # never plan the next descent from a loaded trip
                        continue
                    contacts.append(self._record_touch(i, xy, q_arr, contact, samples, prior[:3, 2], trips,
                                                       paper["level"] - seen[-1]))
                    self._face_skin.append(contact[:3, 3].copy())
                    self.lift(f"touch {i} lift", ledger)
                    break
                self._touch_held(i, status, text, ledger)
        return contacts

    def _descend(self, traj, i: int, n: int, ledger) -> tuple:
        """Touch i's descent n: guarded's answer, its recorded samples, and whether the probe's picture showed skin at the
        trip (_picture_skin), once a trip has its pictures (_await_picture, _trip_snapshot). A scan whose pictures stopped by then lifts off and ends the run; it does not start without."""
        self._touch_pictures(ledger, i)
        skin = None
        self.io.record(True)
        try:
            status, text, q_trip = self.guarded(traj, should_stop=self._touch_blind)
        finally:
            samples = self.io.record(False)
        if status == "tripped":
            self._await_picture()
            skin = self._picture_skin()
            if not self._pictures_stopped():
                self._trip_snapshot(f"{i}-{n}", self.io.measured() if q_trip is None else q_trip)
        if status != "latched":
            self._touch_pictures(ledger, i, down=True)
        return status, text, q_trip, samples, skin

    def _face_start(self, prior) -> float:
        """Where a probe's descent at a new spot starts, over the prior page: touch.face_next_above_m over the highest
        skin this page's holds have met, never over the first hold's touch.face_start_above_m. A touch made because the
        skin may have moved comes down from the hover's height: risen skin may stand near the old page's 5 mm."""
        if self._force_probe_hold:
            return float(self.motion["approach"]["standoff_m"])
        touch = self.motion["touch"]
        first = float(touch.get("face_start_above_m", touch.get("start_above_m", 0.010)))
        met = [float((p - prior[:3, 3]) @ prior[:3, 2]) for p in self._face_skin]
        return min([first, *([max(met) + float(touch["face_next_above_m"])] if met else [])])

    # The overhead reads skin 3.5-9.3 mm high, and a pad on it as high again: the pad's top lies that far under the page
    # and the bare skin a pad's thickness lower. A touch stops half way between them, and does not take one for the other.
    OVERHEAD_HIGH_M = 0.0064

    def _touch_travel(self, above: float) -> float:
        """How far a descent from `above` over the prior page goes at most: touch.max_travel_m, less over a gel pad."""
        most = float(self.motion["touch"]["max_travel_m"])
        return min(most, above + self.OVERHEAD_HIGH_M + 0.5 * self.pad_m) if self.pad_m else most

    def _spot_met(self, i: int, trips: list, seen: list, paper: dict, shown: dict, prior) -> bool:
        """_trip_met, or a probe's first trip alone (_one_is_enough)."""
        if not self._one_is_enough(seen, shown, prior):
            return self._trip_met(i, trips, seen, paper, shown)
        trips.append(seen[-1])
        paper["known"], paper["level"] = True, seen[-1]
        return True

    def _one_is_enough(self, seen: list, shown: dict, prior) -> bool:
        """Whether a spot's first trip is its skin with no second: the picture shows skin, and it stands within
        touch.known_band_m of every other hold's on this page. After a trip in the air it takes two: a forearm's first on
        the skin after three in the air read 2.4 mm under the next two (2026-12-22)."""
        band = float(self.motion["touch"].get("known_band_m", 0.003))
        met = [float((p - prior[:3, 3]) @ prior[:3, 2]) for p in self._face_skin]
        return len(seen) == 1 and seen[0] in shown[True] and all(abs(seen[0] - h) <= band for h in met)

    def _touch_held(self, i: int, status: str, text: str, ledger=None) -> None:
        """A descent that ended without a trip: none within max_travel_m is an error, a cancel stops the run, a
        latch waits for the operator's decision (a LAND lands); the descent is then tried again."""
        if status == "ok" and self.pad_m:
            raise RuntimeError(f"touch {i} did not meet the {self.pad_m * 1e3:g} mm gel pad where its top should be: lay it "
                               "on the skin under the probe, or prepare the scan again with the pad that is there")
        if status == "ok":
            raise RuntimeError(f"touch {i} did not trip within {self.motion['touch']['max_travel_m'] * 1000:.0f} mm")
        if status == "cancelled" and not self.land_requested:
            raise Cancelled()
        if status != "cancelled":
            self.event(Event.KIND_LATCHED if status == "latched" else Event.KIND_ERROR, f"touch {i}: {text}")
        if self.wait_decision("latched", ledger=ledger) == rules.LAND:
            self.land()

    def _touch_pose_in_limits(self, prior, xy, above: float, heading, yaw_rad: float, max_travel_m: float) -> bool:
        """Check whether a confirming touch descent at `yaw_rad` stays clear of revolute guarded limits."""
        kin = getattr(self, "kin", None)
        if kin is None or not (hasattr(kin, "evaluate") or hasattr(kin, "jacobian")):
            return True
        margin = max(float((self.motion.get("clik") or {}).get("joint_limit_margin_rad", 0.0)) + 0.03, ready.MARGIN_RAD)
        r = kin.revolute
        lower, upper = np.asarray(kin.lower, float)[r], np.asarray(kin.upper, float)[r]
        q_seed = np.asarray(self.io.seed(), float)
        turn = geometry.rpy_matrix([0.0, 0.0, 0.0], [0.0, 0.0, yaw_rad])
        for h in (above, above - max_travel_m):
            pose = geometry.tool_down_pose(prior, xy, h, heading) @ turn
            try:
                q = ready.solve_ik_seeded(kin, pose, q_seed)
            except ValueError:
                return False
            if float(np.min(np.minimum(q[r] - lower, upper - q[r]))) < margin:
                return False
            q_seed = q
        return True

    def _touch_start(self, prior, xy, trips: list, tries: int, paper: dict, heading) -> tuple[float, np.ndarray]:
        """Where a descent starts, over the prior page: confirm_back_m over the lowest trip that counts, else
        known_above_m over the known paper, else start_above_m; turned confirm_turn_deg about the tool's axis,
        alternating sides, from the second descent on. If the nominal confirming turn would crowd a guarded joint
        limit during the descent, pick a distinct turn toward the open side instead."""
        touch = self.motion["touch"]
        if trips:
            above = min(trips) + float(touch.get("confirm_back_m", 0.003))
        elif paper["known"]:
            above = paper["level"] + float(touch.get("known_above_m", 0.004))
        elif paper.get("start") is not None:
            above = paper["start"]
        else:
            above = float(touch.get("start_above_m", 0.010))
        turn_rad = np.radians(float(touch.get("confirm_turn_deg", 20.0)))
        if not tries or turn_rad == 0.0:
            yaw_rad = 0.0
        else:
            side = 1.0 if tries % 2 else -1.0
            max_travel = float(touch.get("max_travel_m", 0.025))
            candidates = (
                side * turn_rad,
                -side * 1.5 * turn_rad,
                -side * 0.5 * turn_rad,
                side * 0.5 * turn_rad,
                -side * 2.0 * turn_rad,
                -side * turn_rad,
                0.0,
            )
            yaw_rad = next(
                (a for a in candidates if self._touch_pose_in_limits(prior, xy, above, heading, a, max_travel)),
                candidates[0],
            )
        turn = geometry.rpy_matrix([0.0, 0.0, 0.0], [0.0, 0.0, yaw_rad])
        return above, geometry.tool_down_pose(prior, xy, above, heading) @ turn

    PICTURE_S = 2.5          # the ultrasound status is 1 Hz: older than this it says nothing of the trip
    PICTURE_SKIN = 8         # coupled lines at least, for a trip the probe's picture shows on the skin

    PICTURE_LAG_S = 0.25     # a status this long after the trip counts lines the probe acquired after it

    def _await_picture(self) -> None:
        """Holds at the trip until the streaming probe's status is newer than it. The status is 1 Hz, and a descent at
        touch.face_slow_m_s covers a millimetre between two: an older one shows the air over the skin it met
        (2026-12-23). Returns at once with no live picture to wait for."""
        def newest() -> float:
            return (getattr(self, "ultrasound_status", None) or (0.0, {}))[0]

        tripped = self.clock.now()
        if self._picture_skin() is None and tripped - newest() > self.PICTURE_S:
            return
        while (newest() < tripped + self.PICTURE_LAG_S and self.clock.now() - tripped < self.PICTURE_S
               and not self._touch_blind()):
            self.clock.sleep(0.05)

    def _picture_skin(self) -> bool | None:
        """Whether the ultrasound probe's own picture shows its face on something at this trip: True on it, False in
        the air (no line coupled), None when it cannot say (no real probe streaming, no air reference, or a few lines
        only). The descent is slow: a face on the skin reads so seconds before the guard trips. It judges trips
        only; the guard stops the arm as ever."""
        at, status = getattr(self, "ultrasound_status", None) or (0.0, {})
        contact, link = status.get("contact") or {}, status.get("link") or {}
        frame_s = link.get("frame_s_ago")
        if (self._pad_up or status.get("source") != "probe" or not status.get("fitted") or status.get("head_mismatch")
                or self.clock.now() - at > self.PICTURE_S or frame_s is None or frame_s > 1.0
                or not contact.get("reference") or contact.get("coupled_lines") is None):
            return None
        lines = int(contact["coupled_lines"])
        return True if lines >= self.PICTURE_SKIN else (False if lines == 0 else None)

    REPEATS = 4              # trips the picture shows in the air that stand this close are a surface all the same: on a
    REPEAT_TOL_M = 0.001     # calf's flank six stood within 0.9 mm with no line coupled (2026-12-23). Wrong, it is too
                             # high: the lens then stays off the skin

    def _trip_met(self, i: int, trips: list, seen: list, paper: dict, shown: dict | None = None) -> bool:
        """Judges the newest trip (seen[-1]); True once enough trips lie within touch.confirm_tol_m of the
        lowest that counts: two when the paper is known, three otherwise (two trips in the air met within
        1.3 mm, 2026-10-03), or two the probe's picture shows on the skin (`shown`, _picture_skin). One it shows in the
        air does not count. Refuses the touch after touch.confirm_trips."""
        touch = self.motion["touch"]
        tol, band = float(touch.get("confirm_tol_m", 0.0025)), float(touch.get("known_band_m", 0.003))
        over = seen[-1] - paper["level"]
        if paper["known"] and over < -band:
            paper["known"] = False
            self.event(Event.KIND_PAGE, f"touch {i}: a trip {over * 1e3:+.2f} mm under the known paper: it is not "
                       "where the last touches found it; searching for it")
        shown = shown or {True: [], False: []}
        in_air = seen[-1] in shown[False]
        counted = not in_air and (not paper["known"] or over <= band)
        if counted:
            trips.append(seen[-1])
        near = [h for h in trips if h - min(trips) <= tol] if trips else []
        if len(near) >= (2 if paper["known"] or sum(h in shown[True] for h in near) >= 2 else 3):
            paper["known"], paper["level"] = True, float(np.mean(near))
            return True
        unseen = [h for h in shown[False] if h - min(shown[False]) <= self.REPEAT_TOL_M]
        if in_air and len(unseen) >= self.REPEATS:
            trips[:] = unseen
            paper["known"], paper["level"] = True, float(np.mean(unseen))
            self.event(Event.KIND_TOUCH, f"touch {i}: {len(unseen)} trips within {self.REPEAT_TOL_M * 1e3:.0f} mm and no "
                       "line of the picture coupled: something solid the lens does not face (its housing on a slope); taken")
            return True
        heights = ", ".join(f"{h * 1e3:+.2f}" for h in seen)
        if len(seen) >= int(touch.get("confirm_trips", 6)):
            raise RuntimeError(f"touch {i}: no paper in {len(seen)} trips ({heights} mm over the page prior"
                               + (f", the known paper at {paper['level'] * 1e3:+.2f}" if paper["known"] else "")
                               + "): the guard is tripping in the air")
        self.event(Event.KIND_TOUCH, f"touch {i}: trips at {heights} mm over the page prior"
                   + ("" if counted else " (the last with the probe's picture showing no skin: in the air, not counted)"
                      if in_air else f" (the last {over * 1e3:+.2f} over the known paper {paper['level'] * 1e3:+.2f}: in "
                      "the air, not counted)") + "; again")
        return False

    def _trip_snapshot(self, name: str, q) -> None:
        """The wrist D405's colour and raw depth at a trip, with the joints (touches/<name>.png and .npz): the
        witness of whether the pen met the paper, which the guard's force cannot tell (2026-10-03). Real
        hardware with the wrist camera only; a failed capture is reported and the touches go on."""
        self._wrist_frames(name, q, 1)

    def wrist_camera(self, serial: str, *, profile: str = "precision"):
        """The wrist D405 with depth; stack.yaml wrist_tap republishes each grab_both's last frames on the tatbot bus
        for the demo viewer, and opens its preview cameras while this one is open (scripts/lib/wrist_tap.py: display
        only, off at its first error)."""
        if self.wrist_port is not None:
            return self.wrist_port.open(self)
        from tatbot_bridge import stack

        from tatbot_session import inspect as ins

        shared = {"repo": self.repo, "arm": self.arm, "open_bus": lambda: stack.open_bus(stack.bus_endpoint()),
                  "run_id": getattr(self.run_dir, "name", "")}
        tap = ins.wrist_tap.factory(self.stack.get("wrist_tap"), frames=(ins.camera_frame(self.arm),
                                    ins.camera_frame(self.arm, "depth")), **shared)
        opener = functools.partial(ins.open_wrist_camera, stack=self.stack, depth=True, profile=profile)
        secondary = functools.partial(ins.open_wrist_camera, stack=self.stack, depth=True, profile="live")
        preview = ins.wrist_tap.previews(self.stack.get("wrist_tap"), **shared, open_camera=secondary)
        return opener(serial, tap=tap, preview=preview)

    def idle_feed(self):
        """Both wrist D405s on the demo viewer between readings (stack.yaml wrist_tap.idle, wrist_claim.IdleFeed):
        opened as previews once no reading has claimed them for `quiet_s` and the rig is awake, closed at the next
        claim. None off real hardware, when the tap or the feed is off, with none of its cameras on this arm, or
        with an owner streaming the cameras (wrist_source.mode owner: nothing here opens a device to let go of)."""
        import wrist_cameras
        from tatbot_bridge import stack
        from tatbot_cli import rig

        from tatbot_session import inspect as ins

        tap = self.stack.get("wrist_tap") or {}
        idle = tap.get("idle") or {}
        source = ins.wrist_source(self.stack)
        if self.stack["hardware"] != "real" or not tap.get("enabled") or not idle.get("enabled") or source["mode"] == "owner":
            return None
        mounted = {camera["role"] for camera in wrist_cameras.mounted_for_arm(self.repo, self.arm)}
        cameras = [role for role in idle.get("cameras") or () if role in mounted]
        if not cameras:
            return None
        start = ins.wrist_tap.previews(
            {"enabled": True, "preview": {**(tap.get("preview") or {}), "cameras": cameras}},
            repo=self.repo, arm=self.arm, open_bus=lambda: stack.open_bus(stack.bus_endpoint()),
            open_camera=functools.partial(ins.open_wrist_camera, stack=self.stack, profile="live",
                                          depth=True, claim=False, exposure=source.get("exposure")))
        return ins.wrist_claim.IdleFeed(start, quiet_s=float(idle.get("quiet_s", ins.wrist_claim.QUIET_S)),
                                        asleep=lambda: rig.asleep() is not None)

    # A setup's wrist D405 opens once, at its first reading, and stays open to the goal's end or the tracker
    # (track.Tracker.start). Opened at each one it cost ~2 s (the pipeline and 30 frames of auto exposure) at each of a
    # setup's 14-23 readings, and writing a reading's 50 files 1.0-1.3 s more (2026-10-20).
    def setup_camera(self):
        with self._cam_lock:
            self._finish_camera_prewarm()
            if self._cam is None:
                self._cam = self.wrist_camera("")   # stack.yaml's (ins.configured_serial)
            return self._cam

    def _prewarm_camera(self) -> None:
        """Open and warm up the wrist D405 in the background while go_ready flies (~2 s saved)."""
        if not hasattr(self, "_sensing"):
            return
        if self._sensing is None and not (hasattr(self, "stack") and hasattr(self, "arm")):
            return

        def _open():
            with contextlib.suppress(OSError, RuntimeError):  # an unavailable camera is retried at its first reading
                self._cam = self.wrist_camera("")

        with self._cam_lock:
            if self._cam is None and self._cam_prewarm is None and getattr(self.sensing, "wrist", None) == "real":
                worker = threading.Thread(target=_open, name="prewarm-d405", daemon=True)
                worker.start()
                self._cam_prewarm = worker

    def _finish_camera_prewarm(self) -> None:
        """Called under the camera lock. Only the scheduled worker can open the camera until it finishes."""
        if self._cam_prewarm is not None:
            self._cam_prewarm.join()
            self._cam_prewarm = None

    def take_camera(self):
        with self._cam_lock:
            self._finish_camera_prewarm()
            cam, self._cam = self._cam, None
            return cam

    def _close_camera(self) -> None:
        if (cam := self.take_camera()) is not None:
            cam.close()

    def track_pool(self):
        """Return a node-scoped warm FramePool(ProcessPoolExecutor(3)) reused across goals."""
        with self._cam_lock:
            if self._track_pool is None or getattr(self._track_pool, "_closed", False):
                import multiprocessing
                from concurrent.futures import ProcessPoolExecutor

                from tatbot_session import frame_slots

                self._track_pool = frame_slots.FramePool(
                    ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn"))
                )
            return self._track_pool

    def depth_pool(self):
        """Return a node-scoped warm FramePool(ProcessPoolExecutor(1)) for supplemental depth-gap reads."""
        with self._cam_lock:
            if self._depth_pool is None or getattr(self._depth_pool, "_closed", False):
                import multiprocessing
                from concurrent.futures import ProcessPoolExecutor

                from tatbot_session import frame_slots

                self._depth_pool = frame_slots.FramePool(
                    ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")),
                    slots=2,
                    prefix="tatbot-depth",
                )
            return self._depth_pool

    def plan_pool(self):
        """Return a node-scoped warm ProcessPoolExecutor(1) for off-GIL stroke planning."""
        with self._cam_lock:
            if self._plan_pool is None:
                import multiprocessing
                from concurrent.futures import ProcessPoolExecutor

                self._plan_pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
            return self._plan_pool

    def _close_track_pool(self) -> None:
        """Shut down the node-scoped warm tracking, depth, and planning pools when the session node exits."""
        with self._cam_lock:
            pool, self._track_pool = self._track_pool, None
            dpool, self._depth_pool = self._depth_pool, None
            ppool, self._plan_pool = self._plan_pool, None
        if pool is not None:
            pool.shutdown(wait=True)
        if dpool is not None:
            dpool.shutdown(wait=True)
        if ppool is not None:
            ppool.shutdown(wait=True)

    # The setup's work in the background (frames written, _wrist_frames; readings' prints, _hold_tip), waited for and
    # each print put into its reading before the holds place the page, the tracker reads their frames, or the goal ends.
    def _settle(self) -> None:
        later, self._later = self._later, []
        for read, futures in later:
            if any(future.cancelled() for future in futures):   # a touch's reading a later one superseded
                continue
            results = [future.result() for future in futures]
            if read is None or read.get("unused"):
                continue
            outs = [out for out, _, _ in results]   # each camera's (_hold_tip), the session camera's first
            read["print_seen"] = sorted({int(i) for _, marks, _ in results for i in marks})   # said when no placement
            read["print_support"] = [support for _, _, support in results]
            if len(outs) > 1:
                read["print_cameras"] = outs
            read["print"] = result = self._one_vote(self._voters(read, results))
            if (result or {}).get("lifted") and result.get("accepted"):
                self.event(Event.KIND_PAGE, f"touch {read['touch']}: the page's map kept {result['map_markers']} of "
                           f"the print's markers; their own depth places it by {result['markers']} "
                           f"({result['rms_m'] * 1e3:.2f} mm rms)")
            if not (result or {}).get("accepted"):
                seen = read.pop("print_seen")
                self.event(Event.KIND_PAGE, f"touch {read['touch']}: its frames place no print: " + (
                    f"decoded {seen}" if seen else "no marker of it decoded") + ("" if result is None else
                    f", {result['markers']} kept their shape ({result['ids']}, {result['rms_m'] * 1e3:.2f} mm rms)"
                    + (", one alone farther from the page than a misread reaches" if result["markers"] == 1 else "")))

    def _wrist_frames(self, name: str, q, count: int, every: bool = False) -> tuple[list, list, dict] | None:
        """`count` colour and raw depth frames from the wrist D405 taken from now, the first written behind as
        touches/<name>.png and .npz with the joints q (with `every`, each further frame too, as
        touches/<name>/<k>.jpg and touches/<name>/<k>.npz), the .npz kept in the set-up's own directory too
        (executor_common.SETUPS); None without the real wrist (sensing.wrist), without the wrist camera, or when the
        capture fails (reported: the camera opens afresh at the next reading)."""
        if not self.wrist_on():
            return None
        try:
            cam = self.setup_camera()
            from tatbot_session import inspect as ins

            frames = ins.grab_frames(cam, count, fresh=True)
            colors = frames.colors
        except RuntimeError as error:
            self._close_camera()
            self.event(Event.KIND_ERROR, f"wrist frames {name}: {error}")
            return None
        depths, meta = list(frames.raw_depth), frames.meta
        if (sample := ins.exposure_sample(meta, frames.timestamps)) is not None:
            self.wrist_exposure.append(sample)
        kept = setup_dir(self.run_dir, self.page_record)
        self._later.append((None, [self._writes.submit(self._write_frames, self.run_dir / "touches", name, colors,
                                                       depths, np.asarray(q, float), meta, every, self.clock.utc(),
                                                       kept, frames.timestamps)]))
        return colors, depths, meta

    def wrist_on(self) -> bool:
        """Whether the setup reads the real wrist D405 (page.locate.wrist, a run directory to keep its frames)."""
        return (self.run_dir is not None and self.sensing.wrist == "real"
                and bool((self.stack["page"].get("locate") or {}).get("wrist")))

    @staticmethod
    def _tag_view_exposure(sample: dict, view: dict) -> None:
        view_role = str(view["role"]).strip() if view.get("role") else ""
        view_serial = str(view["serial"]).strip() if view.get("serial") else ""
        targets = sample["epochs"] if isinstance(sample.get("epochs"), list) else [sample]
        for entry in targets:
            if view_role:
                if entry.get("role") and entry["role"] != view_role:
                    entry["owner_role"] = entry["role"]
                entry["role"] = view_role
            if view_serial and not entry.get("serial"):
                entry["serial"] = view_serial

    def _further_frames(self, name: str | None, q, count: int, every: bool = False, *,
                        allow_uncalibrated: bool = False) -> list:
        """(view, its open camera, (colours, raw depths, meta)) of each further wrist camera page.locate.cameras
        names (track.views) that the session camera's preview has open (track.view_camera): `count` frames taken from
        now, with `name` written behind as touches/<role>/<name>.png and .npz (the tracker's seed reads the session
        camera's, touches/gauge-*.npz). A camera that fails a grab is said and left out; the session camera's goes on."""
        roles = (self.stack["page"].get("locate") or {}).get("cameras") or []
        path = gauge.calibration_path(self.arm)
        if self._cam is None or not roles or (not allow_uncalibrated and not path.exists()):
            return []
        cal = self._constellation_primary_cal() if allow_uncalibrated else json.loads(path.read_text())
        out = []
        for view in track.views(self, roles, cal):
            if (other := track.view_camera(self._cam, view)) is None:
                continue
            try:
                from tatbot_session import inspect as ins

                frames = ins.grab_frames(other, count, fresh=True)
                colors = frames.colors
            except RuntimeError as error:
                self.event(Event.KIND_PAGE, f"{view['role']} frames {name or ''}: {error}; the session camera's alone")
                continue
            depths, meta = list(frames.raw_depth), frames.meta
            if (sample := ins.exposure_sample(meta, frames.timestamps)) is not None:
                self._tag_view_exposure(sample, view)
                self.wrist_exposure.append(sample)
            if name is not None and self.run_dir is not None:
                self._later.append((None, [self._writes.submit(
                    self._write_frames, self.run_dir / "touches" / view["role"], name, colors, depths,
                    np.asarray(q, float), meta, every, self.clock.utc(), stamps=frames.timestamps)]))
            out.append((view, other, (colors, depths, meta)))
        return out

    @staticmethod
    def _write_frames(out, name: str, colors, depths, q, meta, every: bool, utc: float | None = None,
                      kept: Path | None = None, stamps=()) -> None:
        """The frames as _wrist_frames says; the .npz renamed into place whole (stamped `utc` first), written in
        `kept`, the set-up's own directory, when given and published from there as out/<name>.npz."""
        import cv2

        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / f"{name}.png"), colors[0])
        npz = (kept or out) / f"{name}.npz"
        npz.parent.mkdir(parents=True, exist_ok=True)
        staged = npz.with_name(f".{npz.name}.tmp")
        with open(staged, "wb") as file:
            np.savez_compressed(file, depth_raw=depths[0], q=q, meta=json.dumps(meta),
                                stamps=json.dumps(stamps), bgr=colors[0])
        if utc is not None:
            os.utime(staged, (utc, utc))
        staged.replace(npz)
        if kept is not None:
            publish(npz, out / npz.name)
        if every:   # the rest of the series, to read each frame again offline: touches/<name>/<k>.npz and .jpg
            (out / name).mkdir(exist_ok=True)
            for k in range(1, len(colors)):
                cv2.imwrite(str(out / name / f"{k}.jpg"), colors[k], [cv2.IMWRITE_JPEG_QUALITY, 92])
                np.savez_compressed(out / name / f"{k}.npz", depth_raw=depths[k], q=q, meta=json.dumps(meta),
                                    stamps=json.dumps(stamps[k:k+1]))

    def _ungaugeable(self) -> bool:
        """Whether the fitted tool's datasheet says the wrist gauge cannot pin it (`wrist_gauge: false`: a probe's lens
        has no tip on an axis for the cameras to see, and its body hides the skin under it)."""
        from tatbot_session import config

        if not hasattr(self, "repo") or not hasattr(self, "arm"):
            return False
        fitted = config.fitted_tool(self.repo, self.arm)
        datasheet = Path(self.repo) / "config" / "tools" / f"{fitted}.yaml"   # a test's made-up tool has none
        return datasheet.is_file() and (config.tool_datasheet(self.repo, fitted, self.arm).raw or {}).get(
            "wrist_gauge") is False

    def _gauge_mode(self) -> str:
        """stack.yaml page.height.gauge, or off for a tool the gauge cannot pin (_ungaugeable): its page and its
        strokes' holds come from touches."""
        if self._ungaugeable():
            return "off"
        return str((self.stack["page"].get("height") or {}).get("gauge", "off"))

    def _gauge_limit(self) -> float:   # page.height.gauge_spread_m: a reading whose frames disagree past it is no point
        return float((self.stack["page"].get("height") or {}).get("gauge_spread_m", 0.0005))

    # A reading in one frame has no spread to judge: a hold read the skin 26.59 mm under the tip in one frame where the
    # rest read 10.3-11.7 mm in three to six, sat 23.36 mm rms off the field it bent 2.76 mm (2026-11-18).
    GAUGE_MIN_FRAMES = 2

    def _gauge_held(self, read: dict) -> bool:
        """A gauge reading a hold takes: GAUGE_MIN_FRAMES frames or more read the skin (a record without its count is
        not refused for it), agreeing within the limit."""
        return (read.get("frames", self.GAUGE_MIN_FRAMES) >= self.GAUGE_MIN_FRAMES
                and curved.disagree(read) <= self._gauge_limit())

    GAUGE_STEPS_M = (0.0, 0.004, -0.004)   # a hold's places across the page: its own, then to either side

    def _gauge_point(self, i: int, xy, paper: dict, above: float, heading, ledger=None) -> list | None:
        """page.height.gauge check or use, with the wrist gauge fitted for the fitted tool (gauge.py): the pen held
        where touch i starts, the paper's point under it by the wrist camera, recorded in page_record["gauge"]; for
        use also as the touch itself, returned in a list ([] when no reading held still). A reading whose frames
        disagree by more than page.height.gauge_spread_m (one put the paper 4 mm high, its frames 1.6 mm apart,
        2026-10-03) is taken again 4 mm to either side. None for check, or without the gauge (sensing.ready, which
        refuses a gauge measured with another tool)."""
        if self._gauge_mode() == "off" or not self.sensing.ready(self.arm):
            return None
        prior = self.camera @ self.prior_correction
        hover = paper["level"] + float(self.motion["touch"].get("known_above_m", 0.004)) if paper["known"] else above
        first_read = len(self.page_record.get("gauge", []))
        margin = 0.0
        if self._curved():   # a known paper's plane is ~2 mm off a forearm's crest: every hold at the full height
            if not first_read:   # the setup's first hold
                self._seed_hold(prior, xy)
                margin = self._overhead_height_margin()
            hover = self._hold_start(prior, xy, above, bool(first_read), i) + margin
            self._hold_seed = None
        for side, step in enumerate(self.GAUGE_STEPS_M):
            at = np.asarray(xy, float) + [step, 0.0]
            read, hover = self._gauge_try(i, at, hover, above, prior, heading, ledger,
                                          margin=margin if step == 0.0 else 0.0, side=side)
            if read is not None and self._gauge_held(read):
                if self._curved() and self._provisional is None:
                    self._provisional = self._first_skin(prior, read)
                    foot = np.linalg.inv(prior) @ np.r_[read["point"], 1.0]
                    over, self._marks_seen = self._marks_over(prior, foot[:2]), []
                    if over is not None:   # how the overhead reads this skin (_seed_hold)
                        self.anchor_offset = float(foot[2] - over)
                        self.event(Event.KIND_PAGE, f"touch {i}: the overhead's markers read the skin "
                                   f"{-self.anchor_offset * 1e3:.1f} mm over where the gauge put it")
                break
            if read is not None:
                read["unused"] = True   # nor its print reading (_hold_page, _settle): the sheet may be moving
                self.event(Event.KIND_PAGE, f"touch {i}: the wrist gauge " + (
                    f"read the skin in {read['frames']} frame, under {self.GAUGE_MIN_FRAMES}"
                    if read.get("frames", self.GAUGE_MIN_FRAMES) < self.GAUGE_MIN_FRAMES else
                    f"'s frames disagree by {curved.disagree(read) * 1e3:.2f} mm")
                    + f" at ({at[0] * 1e3:+.1f} {at[1] * 1e3:+.1f}) mm: not used")
        else:
            self._reject_gauge_touch(first_read)
            return [] if self._gauge_mode() == "use" else None
        if self._gauge_mode() != "use":
            return None
        pose = np.asarray(read["tcp"], float).copy()
        pose[:3, 3] = read["point"]
        self.page_record["touches"].append({"xy": at.tolist(), "tcp": pose.tolist(), "q": read["q"],
                                            "contact": read["point"], "method": "wrist gauge"})
        return [np.asarray(read["point"], float)]

    def _reject_gauge_touch(self, first_read: int) -> None:
        """Mark every reading from this failed touch, including one before a step that saw no skin."""
        for read in self.page_record.get("gauge", [])[first_read:]:
            read["unused"] = True

    SEED_R_M = 0.012   # the overhead's marker corners this near a hold's foot give the skin's height there

    def _marks_over(self, prior: np.ndarray, xy) -> float | None:
        """The median height over `prior` of the overhead's marker corners within SEED_R_M of page point xy, in 3-D
        (geometry.corners_3d) as it read them when a first setup began; None with under four, or no transform."""
        base = self.node.base_from_world(self.arm)
        if base is None or not self._marks_seen:
            return None
        pts = np.concatenate([geometry.corners_3d(c) for reading in self._marks_seen for c in reading.values()])
        local = np.c_[pts, np.ones(len(pts))] @ (np.linalg.inv(prior) @ base).T
        near = local[np.hypot(*(local[:, :2] - np.asarray(xy, float)[:2]).T) < self.SEED_R_M, 2]
        return float(np.median(near)) if len(near) >= 4 else None

    def _keep_skin(self, view: dict, cam, depths, q) -> None:   # an over-centre view's, for the first curved hold
        if "over_m" in view:
            self._over_skin.append(self._skin_seen(cam, depths, q))

    def _skin_seen(self, cam, depths, q) -> dict:
        """An over-centre locate view's depth as points in the base (ros_depth.base_points), with the wrist gauge's tip
        (its calibration's, less its offset along the pen) and the tcp there in the base: _skin_over's."""
        from tatbot_cli import ros_depth

        from tatbot_session import inspect as ins

        points, _ = ros_depth.base_points(cam, depths, self.kin.frame(q, ins.camera_frame(self.arm, "depth")))
        gauged = gauge.calibration_path(self.arm)
        cal = json.loads(gauged.read_text()) if gauged.exists() else {}
        tcp = self.kin.fk(q)
        tip = None
        if cal.get("tip_cam_m") is not None:
            tip = (self.kin.frame(q, ins.camera_frame(self.arm)) @ np.r_[np.asarray(cal["tip_cam_m"], float), 1.0])[:3]
            tip = tip + float(cal.get("offset_m", 0.0)) * tcp[:3, 2]   # the gauge reads the tip over the skin less it
        return {"points": points.astype(np.float32), "tcp": tcp[:3, 3], "tip": tip}

    OVER_SEED_R_M = 0.005     # the over-centre views' depth points this near a hold's foot give the skin's height there
    OVER_SEED_POINTS = 50     # ... with this many at least (the pen's own points, 10 mm under its tip or more, left out)

    def _skin_over(self, prior: np.ndarray, xy) -> tuple[float, int] | None:
        """(the skin's height over `prior` at page point xy as the wrist gauge would put it, the points it rests on) by
        the setup's over-centre locate views (_skin_seen) in the order taken, the lowest first: the median height of
        their depth points within OVER_SEED_R_M of xy, raised by the tcp's height over the gauge's tip, from which a
        hold reads the skin. None with under OVER_SEED_POINTS."""
        inv = np.linalg.inv(prior)
        for seen in self._over_skin:
            local = seen["points"] @ inv[:3, :3].T + inv[:3, 3]
            tcp = inv[:3, :3] @ seen["tcp"] + inv[:3, 3]
            tip = tcp if seen["tip"] is None else inv[:3, :3] @ seen["tip"] + inv[:3, 3]
            near = local[(np.hypot(*(local[:, :2] - np.asarray(xy, float)[:2]).T) < self.OVER_SEED_R_M)
                         & (local[:, 2] < tip[2] - 0.010), 2]
            if len(near) >= self.OVER_SEED_POINTS:
                return float(np.median(near)) + float(tcp[2] - tip[2]), len(near)
        return None

    CONSTELLATION_SEED_R_M = 0.025       # constellation sticker corners this near a hold seed its dome height
    CONSTELLATION_SEED_MARGIN_M = 0.010  # upward cushion above nearby flank stickers before lowering on a dome
    CONSTELLATION_SEED_INWARD_M = 0.008  # allow lowering from flank stickers only at/outside (r_sticker - 8 mm)
    HOLD_TANGENT_MAX_M = 0.080           # max lateral reach for outward dome-tangent seeding from a firm hold
    HOLD_TANGENT_FRAC = 0.65             # conservative fraction of downward tangent slope applied to outward holds
    HOLD_TANGENT_DROP_MAX_M = 0.025      # max downward tangent shift relative to the nearest firm hold

    def _constellation_skin_seed(self, prior: np.ndarray, xy) -> tuple[float, int] | None:
        """Upper-envelope height (m over `prior`) of active fresh constellation stickers within
        CONSTELLATION_SEED_R_M of `xy`.

        Requires an active constellation page and refuses any seed when `xy` sits radially inward of the nearby
        stickers past CONSTELLATION_SEED_INWARD_M (crown-side holds must not treat flank stickers as measuring the
        crown). A positive seed (`>= 0`) raises the hold while keeping CONSTELLATION_DOME_MARGIN_M intact; a lowering
        seed (`< 0`) keeps CONSTELLATION_SEED_MARGIN_M of upward cushion above the highest nearby sticker corner."""
        if not self._is_constellation_active():
            return None
        ref = self._active_constellation_ref()
        corners_map = getattr(ref, "corners_base", None) if ref is not None else None
        if not corners_map:
            return None
        excluded = set((self.page_record or {}).get("excluded_markers") or ())
        usable = [np.asarray(c, float).reshape(-1, 3) for m, c in corners_map.items() if m not in excluded]
        if not usable:
            return None
        slid = np.asarray(self.slid, float)
        pts_ref = np.concatenate(usable)
        pts_base = pts_ref @ slid[:3, :3].T + slid[:3, 3]
        local = (np.c_[pts_base, np.ones(len(pts_base))] @ np.linalg.inv(prior).T)[:, :3]
        xy_arr = np.asarray(xy, float)[:2]
        near = local[np.hypot(*(local[:, :2] - xy_arr).T) < self.CONSTELLATION_SEED_R_M]
        if len(near) < 4:
            return None
        hold_r = float(np.linalg.norm(xy_arr))
        min_sticker_r = float(np.min(np.linalg.norm(near[:, :2], axis=1)))
        if hold_r < min_sticker_r - self.CONSTELLATION_SEED_INWARD_M:
            return None
        max_z = float(np.max(near[:, 2]))
        if max_z >= 0.0:
            return max_z, len(near)
        lowered = max_z + self.CONSTELLATION_SEED_MARGIN_M
        if lowered >= 0.0:
            return None
        return lowered, len(near)

    def _skin_tangent_seed(self, prior: np.ndarray, xy) -> tuple[float, float, int] | None:
        """Conservative outward dome-tangent height seed (z_page, dist_m, touch) from the nearest firm hold within
        HOLD_TANGENT_MAX_M when moving radially outward down a steady convex flank (`normal_spread_deg <= 5 deg`)."""
        inv = np.linalg.inv(prior)
        xy_arr = np.asarray(xy, float)[:2]
        hold_r = float(np.linalg.norm(xy_arr))
        best: tuple[float, float, int] | None = None
        for read in self._latest_gauge_reads():
            if not self._firm(read) or read.get("normal") is None:
                continue
            if float(read.get("normal_spread_deg", 0.0)) > float(np.degrees(self.SKIN_NORMAL_SPREAD_RAD)):
                continue
            r_xy = np.asarray(read["xy"], float)[:2]
            dist = float(np.hypot(*(xy_arr - r_xy)))
            if dist >= self.HOLD_TANGENT_MAX_M or hold_r <= float(np.linalg.norm(r_xy)) + 0.005:
                continue
            n_page = inv[:3, :3] @ np.asarray(read["normal"], float)
            if float(n_page[2]) < 0.7:
                continue
            pt_page = (inv @ np.r_[np.asarray(read["point"], float), 1.0])[:3]
            dx, dy = float(xy_arr[0] - pt_page[0]), float(xy_arr[1] - pt_page[1])
            dz_tan = -(float(n_page[0]) * dx + float(n_page[1]) * dy) / float(n_page[2])
            if dz_tan >= -0.002:
                continue
            seed_z = float(pt_page[2]) + max(-self.HOLD_TANGENT_DROP_MAX_M, self.HOLD_TANGENT_FRAC * dz_tan)
            if best is None or dist < best[1]:
                best = (seed_z, dist, int(read["touch"]))
        return best

    def _seed_hold(self, prior: np.ndarray, xy) -> None:
        """A first setup's first curved hold stands touch.start_above_m over the higher of `prior` and the skin under
        it: as the locate's over-centre views' depth puts it (_skin_over), the gauge's own camera from 40-90 mm higher
        in the hold's arm configuration; else as nearby fresh constellation stickers put it (_constellation_skin_seed);
        else as the overhead's markers put it (_marks_over), less the offset the last setup's first hold read between
        them and the skin. Over a skin the depth reads more than HOLD_STEP_M under `prior` it starts HOLD_STEP_M over
        where the depth puts the hold, and comes down by its readings: never lowered, a forearm put back 20-30 mm lower
        (2026-11-18) left every hold out of the gauge's reach at all its places."""
        self._hold_seed = None
        if (wrist := self._skin_over(prior, xy)) is not None:
            low = -wrist[0] - self.HOLD_STEP_M   # a skin under the prior: down to HOLD_STEP_M over the depth's hold
            self._hold_low = max(self._hold_low, low) if low > 0 else min(self._hold_low, -wrist[0])
            self.event(Event.KIND_PAGE, f"the wrist's depth from over the page centre puts the skin {wrist[0] * 1e3:+.1f} "
                       f"mm over the page under the first hold ({wrist[1]} points): it stands "
                       + (f"{self._hold_low * 1e3:.1f} mm lower" if self._hold_low > 0 else
                          f"{-self._hold_low * 1e3:.1f} mm higher"))
            return
        if (cseed := self._constellation_skin_seed(prior, xy)) is not None:
            self._hold_seed = (np.asarray(xy, float)[:2].copy(), float(cseed[0]))
            self.event(Event.KIND_PAGE, f"fresh constellation stickers put the flank skin near {cseed[0] * 1e3:+.1f} "
                       f"mm over the page under the first hold ({cseed[1]} corners): it stands "
                       + (f"{-cseed[0] * 1e3:.1f} mm lower" if cseed[0] < 0 else
                          f"{cseed[0] * 1e3:.1f} mm higher"))
            return
        over = self._marks_over(prior, xy)
        if over is None or self.anchor_offset is None:
            return
        skin = over + self.anchor_offset
        self._hold_low = min(self._hold_low, -skin)
        self.event(Event.KIND_PAGE, f"the overhead's markers put the skin {skin * 1e3:+.1f} mm over the page under the "
                   f"first hold (the last setup's read {-self.anchor_offset * 1e3:.1f} mm under them): it stands "
                   f"{-self._hold_low * 1e3:.1f} mm higher")

    # The holds after a curved page's first fly there open-loop and unguarded: inside the patch of the first hold that
    # read firm, each starts touch.start_above_m and HOLD_SKIN_M over that hold's own skin (_first_skin, a quadric
    # through its patch) along its normal there, and steps as any hold (_step); elsewhere HOLD_SKIN_M over the skin the
    # locate's over-centre views' depth puts there (_skin_over), else touch.start_above_m plus up to 5 mm over the
    # last firm hold's skin. Replayed over the last set-up of 63 curved runs (2026-10-13..20) no later hold started under
    # 9.1 mm over its field (by the stand alone 8.1), and 940 readings became 799 (1.0 mm: 766 and 9.0 mm; 2.0 mm:
    # 853). On the silicone tile (2026-10-24) the hold outside the first's patch stood 16.2 mm by the stand and was held
    # again, where the first hold, by that depth, read 9.96 mm.
    HOLD_SKIN_M = 0.0015

    # Before any of those, a later hold starts HOLD_NEAR_SKIN_M over the skin the nearest firm reading of this setup put
    # within HOLD_NEAR_M of it (_skin_near): one grid step. On the bef888 silicone (2026-10-25) the far column stood
    # ~20 mm by the stand and took two steps every row, and a resume's near column stood 4.4-5.6 mm by the first hold's
    # quadric. Replayed over 83 curved set-ups (618 later holds, 2026-10-13..25), 218 holds again became 126, starts
    # under 7 mm 52 became 27, and no hold so placed started under 6.0 mm (those holds before: 1.1 mm).
    HOLD_NEAR_M = 0.028
    HOLD_NEAR_SKIN_M = 0.0005

    def _skin_near(self, prior: np.ndarray, xy) -> tuple[float, float, int] | None:
        """(skin height over `prior`, distance, touch) of this setup's latest non-unused firm reading per touch
        nearest xy within HOLD_NEAR_M, before the hold the pen stands at when one is: as the hop planned ahead from it
        saw (else replanned, ~1.2 s, 10-25)."""
        inv, best, at = np.linalg.inv(prior), {}, self._hop_from[0] if self._hop_from else None
        for read in self._latest_gauge_reads():
            far, own = float(np.hypot(*(np.asarray(read["xy"], float)[:2] - np.asarray(xy, float)[:2]))), read["touch"] == at
            if far < self.HOLD_NEAR_M and far < best.get(own, (0, 1.0))[1] and self._firm(read):
                best[own] = (float((inv @ np.r_[read["point"], 1.0])[2]), far, int(read["touch"]))
        return best.get(False) or best.get(True)

    CONSTELLATION_DOME_MARGIN_M = 0.015  # flank stickers on a curved head/limb sit below the dome crown inside them

    def _overhead_height_margin(self) -> float:
        """Margin (m) added above touch.start_above_m on the first curved hold when the page's height rests on the
        overhead alone (no wrist depth or prior touch yet), or on a constellation page whose flank markers can sit
        below a curved dome crown: keeps the tool clear before the wrist gauge reads the skin. Suppressed on a
        constellation page only when a valid lowering seed (< 0) lowers the hold."""
        margin = 0.0
        height = self.page_record.get("height") or {}
        sources = height.get("sources") or []
        if [s.get("name") for s in sources] == ["overhead"]:
            margin = min(self.HOLD_STEP_M, max(0.0, float(height.get("sigma_m", 0.0))))
        is_constellation = (
            self.page_record.get("source") == "constellation"
            or self.page_record.get("page_source") == "constellation"
            or "constellation" in self.page_record
        )
        lowering_seed = self._hold_low > 0.0 or (self._hold_seed is not None and self._hold_seed[1] < 0.0)
        if is_constellation and not lowering_seed:
            margin = max(margin, self.CONSTELLATION_DOME_MARGIN_M)
        return margin

    def _fallback_hold_low(self, prior: np.ndarray, xy, later: bool) -> float:
        """Fallback skin offset for `_hold_start`, preventing a positive rim `_hold_low` from carrying inward
        toward a higher dome crown."""
        low = self._hold_low
        if not later or low <= 0.0:
            return low
        firm = [r for r in self._latest_gauge_reads() if self._firm(r) and r.get("xy") is not None]
        if not firm:
            return low
        hold_r = float(np.linalg.norm(np.asarray(xy, float)[:2]))
        last_r = float(np.linalg.norm(np.asarray(firm[-1]["xy"], float)[:2]))
        if hold_r >= last_r - 0.005:
            return low
        inv = np.linalg.inv(prior)
        inner_z = [
            float((inv @ np.r_[np.asarray(r["point"], float)[:3], 1.0])[2])
            for r in firm
            if r.get("point") is not None and float(np.linalg.norm(np.asarray(r["xy"], float)[:2])) <= hold_r + 0.015
        ]
        return min(low, max(0.0, -max(inner_z))) if inner_z else 0.0

    def _hold_start(self, prior: np.ndarray, xy, above: float, later: bool, touch: int) -> float:
        if (not later and self._hold_seed is not None
                and np.allclose(self._hold_seed[0], np.asarray(xy, float)[:2], atol=1e-6)):
            return above + self._hold_seed[1]
        if later and (near := self._skin_near(prior, xy)) is not None:
            self.event(Event.KIND_PAGE, f"touch {touch}: starts over the skin touch {near[2]} read "
                       f"{near[1] * 1e3:.1f} mm from it, {near[0] * 1e3:+.1f} mm over the page")
            return above + near[0] + self.HOLD_NEAR_SKIN_M
        if later and self._start is not None and self._start[1].find_simplex(np.asarray(xy, float)[:2]) >= 0:
            return curved.over_field(self._start[0], prior, xy, above + self.HOLD_SKIN_M)
        if later and (wrist := self._skin_over(prior, xy)) is not None:
            return above + wrist[0] + self.HOLD_SKIN_M
        if later and (cseed := self._constellation_skin_seed(prior, xy)) is not None:
            self.event(Event.KIND_PAGE, f"touch {touch}: starts over fresh constellation flank stickers "
                       f"({cseed[1]} corners), {cseed[0] * 1e3:+.1f} mm over the page")
            return above + cseed[0] + (min(self.HOLD_STEP_M, 0.005) if cseed[0] >= 0.0 else 0.0)
        if later and (tan := self._skin_tangent_seed(prior, xy)) is not None:
            self.event(Event.KIND_PAGE, f"touch {touch}: starts along touch {tan[2]}'s outward dome tangent "
                       f"({tan[1] * 1e3:.1f} mm away), {tan[0] * 1e3:+.1f} mm over the page")
            return above + tan[0] + self.HOLD_NEAR_SKIN_M
        return above - self._fallback_hold_low(prior, xy, later) + min(self.HOLD_STEP_M, 0.005) * later   # the next skin's unread

    @staticmethod
    def _hull(prior: np.ndarray, patch):   # the patch's convex hull over `prior`'s plane (scipy Delaunay)
        from scipy.spatial import Delaunay

        return Delaunay((np.c_[patch, np.ones(len(patch))] @ np.linalg.inv(prior).T)[:, :2])

    HOLD_HEIGHT_M = 0.002   # a curved page's hold this far from touch.start_above_m over the skin is held again there,
    HOLD_STEP_M = 0.005     # toward the skin at most this far a step, and a further step only on a reading this near
    HOLD_AIM_M = 0.0015     # where the last aimed (141 agreeing steps' readings landed -0.67 to +1.13 mm off it)
    HOLD_DOWN_STEPS = 3     # firm readings may step toward the skin this many times, plus the first hold's margin

    def _high_noisy_hold(self, obs: dict | None, above: float) -> bool:
        """True when a balanced/fast curved hold stands high (> above + 6 mm) with stereo spread <= 6 mm:
        stepping down to `above` before judging spread avoids false retract loops from far-range D405 noise."""
        if obs is None or not self._curved() or self.MOVED_SPREAD_M < 0.0025:
            return False
        heights = self._strip_phantom_negative(list(obs.get("heights_m") or [obs["height_m"]]), above)
        return len(heights) >= 2 and min(heights) > above + 0.006 and (max(heights) - min(heights)) <= 0.006

    @staticmethod
    def _is_collar_reflection(prev_read: dict | None, read: dict | None, prior: np.ndarray, lift_m: float) -> bool:
        """True when consecutive near-tip gauge reads (<= 5 mm) both track a surface point that rose along the page
        normal by > 40% of `lift_m` — the D405 is tracking the pen's own collar, not stationary skin."""
        if prev_read is None or read is None or lift_m < 0.004:
            return False
        if prev_read.get("height_m", 1.0) > 0.005 or read.get("height_m", 1.0) > 0.005:
            return False
        if "point" not in prev_read or "point" not in read:
            return False
        normal = np.asarray(prior, float)[:3, 2]
        rise = float((np.asarray(read["point"], float) - np.asarray(prev_read["point"], float)) @ normal)
        return rise > 0.4 * lift_m

    def _purge_hold_patch(self, i) -> None:
        """Discard stale depth patches and mark gauge records unused for a failed or collar-reflection hold."""
        if isinstance(self._patches, dict):
            self._patches.pop(i, None)
        for rec in (self.page_record or {}).get("gauge") or ():
            if rec.get("touch") == i:
                rec["unused"] = True

    def _skip_hold_watch(self, height_step: int, obs: dict | None, above: float) -> bool:
        """Skip setup-watch on a curved hold's initial read when it is too close or too high and about to step."""
        if height_step != 0 or obs is None or not self._curved():
            return False
        too_close = min(obs.get("heights_m") or [obs["height_m"]]) < above - self.HOLD_HEIGHT_M
        return too_close or self._high_noisy_hold(obs, above)

    def _gauge_step_budget(self, margin: float) -> list[float]:
        """Downward step caps for _gauge_try, plus a trailing 0.0 slot allowing one final away step."""
        steps = [self.HOLD_STEP_M] * self.HOLD_DOWN_STEPS
        rem = margin
        while rem > 1e-9:
            chunk = min(self.HOLD_STEP_M, rem)
            steps.append(chunk)
            rem -= chunk
        steps.append(0.0)
        return steps

    def _overhead_still_for_hold(self, at) -> bool:
        """True when a balanced/fast constellation run's overhead camera confirms the limb is still at `at`."""
        if not self._is_constellation_active() or self.MOVED_SPREAD_M < 0.0025:
            return False
        since = self.clock.now() - 3.0 if getattr(self, "clock", None) is not None else 0.0
        return self._constellation_overhead_vouches(np.asarray([at], float), since)

    def _gauge_try_hold(self, i, at, stand: float, above: float, prior, heading, ledger, *,
                        side: int, height_step: int, expect, prev=None, lift_m: float = 0.0):
        """Execute one gauge hold inside _gauge_try, running setup watch and rejecting collar reflections."""
        read = self._gauge_hold(i, at, stand, prior, heading, ledger)
        obs = read.get("motion_gauge", read) if read is not None else None
        reflection = self._is_collar_reflection(prev, read, prior, lift_m)
        skip_watch = reflection or self._skip_hold_watch(height_step, obs, above)
        try:
            if not skip_watch:
                self._setup_watch(read, expect)
            if self._watching and side == 0 and height_step == 0 and read is not None and not skip_watch:
                tilt = self._hold_overlap_tilt(read)
                if tilt is not None and tilt > self.HOLD_OVERLAP_TILT_RAD:
                    raise SheetMoved(f"touch {i}: the skin reads tilted {np.degrees(tilt):.1f} deg on the fitted "
                                     f"overlap, past {np.degrees(self.HOLD_OVERLAP_TILT_RAD):g} deg")
        except SheetMoved as moved:
            if "gauge frames" in str(moved) and self._overhead_still_for_hold(at):
                hold_record.observe(self, read, i, at, side, height_step, prior=prior)
                self.event(Event.KIND_PAGE, f"touch {i}: {moved}, but overhead sees the limb still: trying flank instead of retracting")
                return None
            moved.finish_hold = hold_record.observe(self, read, i, at, side, height_step, prior=prior, defer=True)
            raise
        hold_record.observe(self, read, i, at, side, height_step, prior=prior)
        if reflection:
            self._purge_hold_patch(i)
            self.event(Event.KIND_PAGE, f"touch {i}: consecutive near-tip readings rose with the tip after a "
                       f"{lift_m * 1e3:.1f} mm lift: collar reflection ignored")
            return None
        return read

    def _gauge_try(self, i, at, hover: float, above: float, prior, heading, ledger=None, *, margin=0.0, side=0):
        """(one hold's reading at `at`, the hover its next try starts at): `hover` over `prior`; a curved hold held
        again by _step. A firm reading that needs no step sets the fallback skin offset for later holds (_hold_low).
        Its skin is watched (_setup_watch) against where the wrist's readings before put it: a try after a step,
        where the step aimed; a hold's first try, by nothing."""
        stand, aim, down = hover, None, 0
        steps = self._gauge_step_budget(margin)
        read = self._gauge_try_hold(i, at, stand, above, prior, heading, ledger, side=side, height_step=0, expect=None)
        for height_step, _ in enumerate(steps, 1):
            observed = read.get("motion_gauge", read) if read is not None else None
            step = self._step(observed, above, aim, steps[down]) if observed is not None and self._curved() else 0.0
            if not step:
                break
            prev_read = read
            prev_read["unused"] = True
            stand, aim, down = stand - step, (None if step < 0 else observed["height_m"] - step), down + (step > 0)
            read = self._gauge_try_hold(i, at, stand, above, prior, heading, ledger, side=side,
                                        height_step=height_step, expect=aim, prev=prev_read, lift_m=max(0.0, -step))
            if read is None and step < 0:
                if prev_read is not None and prev_read.get("height_m", 1.0) <= 0.005:
                    stand = hover - 0.008   # near-tip reflection -> lift -> no skin/reflection: step below hover once
                    read = self._gauge_try_hold(i, at, stand, above, prior, heading, ledger, side=side,
                                                height_step=height_step, expect=None)
                    if read is None:
                        self._purge_hold_patch(i)
                        return None, hover
                else:
                    stand += 0.5 * step   # stepped too high out of D405 range after a glitch: step halfway back down once
                    read = self._gauge_try_hold(i, at, stand, above, prior, heading, ledger, side=side,
                                                height_step=height_step, expect=None)
        if read is None:
            self._purge_hold_patch(i)
        elif not step and observed is not None and self._firm(observed):
            self._hold_low = observed["height_m"] - stand
        return read, stand

    def _firm(self, read: dict) -> bool:   # frames that agree, three pooled groups at least (one "agrees" with itself)
        return len(read.get("heights_m") or []) >= 3 and curved.disagree(read) <= self._gauge_limit()

    @staticmethod
    def _strip_phantom_negative(heights: list[float], above: float) -> list[float]:
        """Drop a lone negative (<0) or phantom-low reflection outlier when >=2 remaining frames agree tightly
        safely above `above` (preventing false upward steps into collar reflections on a single glitch frame)."""
        if len(heights) < 3:
            return heights
        negs = [v for v in heights if v < 0.0]
        pos = [v for v in heights if v >= 0.0]
        if len(negs) == 1 and len(pos) >= 2:
            med = float(np.median(pos))
            if min(pos) >= above + 0.010 and (max(pos) - min(pos)) <= 0.002 and (med - negs[0]) > 0.020:
                return pos
        ordered = sorted(heights)
        lo, rest = ordered[0], ordered[1:]
        if min(rest) >= above + 0.004 and (max(rest) - min(rest)) <= 0.003 and (min(rest) - lo) >= 0.010:
            return rest
        return heights

    def _step(self, read: dict, above: float, aim, max_down_m: float) -> float:
        """How far a curved hold's tip goes toward the skin (negative: away) to stand `above` over it by `read`: away
        by the nearest frame on any reading, toward by it and HOLD_STEP_M at most on a firm one. On 2026-10-20's
        forearm flank frames 7.9-19.7 mm apart took the tip 8.7 mm down by their median, to 4.8-7.1 mm over the skin."""
        heights = self._strip_phantom_negative(list(read.get("heights_m") or [read["height_m"]]), above)
        near, apart, h = min(heights), curved.disagree(read), read["height_m"]
        firm = len(heights) >= 3 and (max(heights) - min(heights)) <= self._gauge_limit()
        height_cfg = ((getattr(self, "stack", None) or {}).get("page") or {}).get("height") or {}
        high_accept = float(height_cfg.get("hold_high_accept_m") or 0.0)
        if firm and near >= above - self.HOLD_HEIGHT_M and high_accept > 0.0 and h <= high_accept:
            return 0.0
        high_ok = self._high_noisy_hold(read, above)
        toward = (max_down_m > 0 and near > above and h - above > self.HOLD_HEIGHT_M and (firm or high_ok)
                  and (aim is None or abs(h - aim) <= self.HOLD_AIM_M))
        away = max(near - above, -0.006) if (len(heights) == 1 and near < 0.0) else near - above
        step = away if near < above - self.HOLD_HEIGHT_M else min(near - above, max_down_m) * toward
        if step:
            self.event(Event.KIND_PAGE, f"touch {read['touch']}: the tip stood {h * 1e3:.1f} mm over the skin (its "
                       f"frames {apart * 1e3:.2f} mm apart, the nearest {near * 1e3:.1f}); held again "
                       f"{abs(step) * 1e3:.1f} mm {'lower' if step > 0 else 'higher'}")
        return step

    @staticmethod
    def _first_skin_probe_points(skin, read: dict, radius_m: float = 0.012) -> np.ndarray:
        """Four +/-radius_m probe points around `read['xy']`, clamped inside `skin.height.extent` when present."""
        raw_extent = getattr(getattr(skin, "height", None), "extent", None)
        extent = None
        if raw_extent is not None and len(raw_extent) == 4:
            vals = tuple(float(v) for v in raw_extent)
            if all(math.isfinite(v) for v in vals) and vals[0] <= vals[2] and vals[1] <= vals[3]:
                extent = vals
        raw_xy = read.get("xy")
        if raw_xy is not None and len(raw_xy) >= 2 and all(math.isfinite(float(v)) for v in raw_xy[:2]):
            x0, y0 = float(raw_xy[0]), float(raw_xy[1])
        elif extent is not None:
            x0, y0 = 0.5 * (extent[0] + extent[2]), 0.5 * (extent[1] + extent[3])
        else:
            x0, y0 = 0.0, 0.0
        xs, ys = (x0 - radius_m, x0 + radius_m), (y0 - radius_m, y0 + radius_m)
        if extent is not None:
            xmin, ymin, xmax, ymax = extent
            xs = (float(np.clip(xs[0], xmin, xmax)), float(np.clip(xs[1], xmin, xmax)))
            ys = (float(np.clip(ys[0], ymin, ymax)), float(np.clip(ys[1], ymin, ymax)))
        return np.array([[x, y] for x in xs for y in ys], dtype=float)

    def _first_skin(self, prior: np.ndarray, read: dict):
        """A curved page's first hold's skin as a surface over `prior` (tatbot_motion.surface.PageSurface): a quadric
        through its patch and its point, along whose normals the other holds stand (_along_skin),
        and over which, read firm, they start (_hold_start); None when its patch is too small. Held square to one page
        the tool stood up to 13 deg off a forearm's skin at the corners, and 8.6 deg over read the skin ~1.1 mm higher
        (2026-10-07): the arm's error with its pose, which the pen, turned to each normal, meets too. Along the normals
        each hold is made in the pose the pen draws in there, the camera seeing the skin alike from every hold."""
        skin = self._skin_of(prior, self._patches.get(read["touch"]), read["point"])
        if skin is None:
            return None
        self._start = (skin, self._hull(prior, self._patches[read["touch"]])) if self._firm(read) else None
        pts = self._first_skin_probe_points(skin, read)
        tilt = float(np.max(np.degrees(np.arccos(np.clip(skin.normals_page(pts)[:, 2], -1.0, 1.0)))))
        roll_note = " — steep local curvature (>15 deg)" if tilt > 15.0 else ""
        self.event(Event.KIND_PAGE, f"touch {read['touch']}: its skin turns up to {tilt:.1f} deg from the page 12 mm "
                   f"around touch {read['touch']}{roll_note}")
        return skin

    @staticmethod
    def _skin_of(prior: np.ndarray, patch, point):
        """One hold's skin as a field over `prior` (a PageSurface) through its patch and its point, or None."""
        from tatbot_motion.surface import PageSurface, fit_height

        if patch is None or len(patch) < 300:
            return None
        local = np.c_[np.r_[patch, [point]], np.ones(len(patch) + 1)] @ np.linalg.inv(prior).T
        try:
            return PageSurface(prior, fit_height(local[:, :3], np.r_[np.ones(len(patch)), 50.0], reject_m=0.001))
        except ValueError:
            return None

    @staticmethod
    def _left_out(other: dict) -> str:
        """Why a further camera's heights stayed out of a hold (gauge.WristGauge.gauge), in words."""
        off, limit = other.get("off_m"), other.get("limit_m")
        if off is None or limit is None:
            return "outside the gauge's agreement checks"
        if other.get("left_out") == "median":
            return (f"{off * 1e3:+.2f} mm from the session camera's, past page.height.gauge_spread_m "
                    f"{limit * 1e3:.2f} mm")
        return (f"{off * 1e3:+.2f} mm from the session camera's, but its frames would spread the hold's past "
                f"page.height.gauge_spread_m {limit * 1e3:.2f} mm")

    def _record_pnp_turn(self, i: int, read: dict, pnp_turn: dict | None, *, hand_eye_turned: bool = False) -> None:
        if hand_eye_turned:
            read["hand_eye_turned"] = True
        if not pnp_turn:
            return
        read["pnp_turn"] = pnp_turn
        delta = pnp_turn.get("tip_pnp_minus_tcp_m")
        tip_note = (f", tip_pnp-tcp z={delta[2] * 1e3:+.2f} mm" if delta and len(delta) == 3 else "")
        self.event(Event.KIND_PAGE, f"touch {i}: sticker PnP anchored camera turn {pnp_turn['turn_deg']:.2f} deg "
                   f"({len(pnp_turn['stickers'])} stickers, {pnp_turn['rms_px']:.2f} px{tip_note})")

    def _gauge_hold(self, i: int, xy, hover: float, prior, heading, ledger=None, frame=None) -> dict | None:
        """The pen held hover over page point xy, its wrist gauge's heights (sensing.gauge): the paper's point under the
        tip, recorded in page_record["gauge"]; None when the gauge makes out no pen and paper. On a curved page
        (page.surface.mode fitted) the gauge reads the skin under the tip (gauge.measure curved), the point stands
        along that skin's normal, and the skin about it is kept for the height field (_fit_surface)."""
        start = self._hold_pose(prior, xy, hover, heading, frame)
        self._hold_travel(i, start, ledger)
        self.clock.sleep(float(self.motion["touch"].get("settle_s", 0.5)))
        q = self.io.measured()
        local = self._curved()
        count = int(curved.config(self.stack)["frames"] if local else
                    (self.stack["page"].get("height") or {}).get("gauge_frames", 5))
        tcp = self.kin.fk(q)
        sensed = self.sensing.gauge(q, tcp, prior, curved=local, count=count, name=f"gauge-{i}")
        if sensed is None:
            why = getattr(self.sensing, "why", "")
            self._gauge_why = why
            self.event(Event.KIND_PAGE, f"touch {i}: the wrist gauge made out no pen and paper" + (f": {why}" if why else ""))
            return None
        self._gauge_why = ""
        heights, point = list(sensed.heights_m), np.asarray(sensed.point_base, float)
        stats = gauge.height_record(heights, curved=local)
        if local:   # the skin about the tip for the field, and its normal under the tip (_skin_normal)
            self._patches[i] = np.asarray(sensed.patch_base, float)
            stats["normal"] = np.asarray(sensed.normal_base, float).tolist()
            stats["normal_spread_deg"] = float(np.degrees(getattr(sensed, "normal_spread_rad", 0.0)))
            stats["tool_tilt_deg"] = float(np.degrees(np.arccos(np.clip(-tcp[:3, 2] @ prior[:3, 2], -1.0, 1.0))))
        read = {"touch": i, "t": self.clock.now(), "xy": [float(v) for v in xy], "tcp": tcp.tolist(), "q": q.tolist(),
                "point": point.tolist(), **stats,
                **({} if getattr(sensed, "pen_seen", True) else {"pen_seen": False})}
        sat_share = gauge._parse_finite_share(getattr(sensed, "skin_saturated_share", None))
        no_depth_share = gauge._parse_finite_share(getattr(sensed, "skin_no_depth_share", None))
        if sat_share is not None and no_depth_share is not None:
            read["skin_saturated_share"] = round(sat_share, 4)
            read["skin_no_depth_share"] = round(no_depth_share, 4)
            self.wrist_gauge_skin.append({
                "setup_index": self.page_record.get("setup_index", 0), "touch": i,
                "skin_saturated_share": read["skin_saturated_share"],
                "skin_no_depth_share": read["skin_no_depth_share"],
            })
            if sat_share >= 0.35:
                self.event(Event.KIND_PAGE, f"touch {i}: warning: wrist skin patch saturation "
                           f"{100.0 * sat_share:.1f}% (>= 35%) — check room lighting or wrist_source.exposure")
            if no_depth_share >= 0.60:
                self.event(Event.KIND_PAGE, f"touch {i}: warning: wrist skin patch missing depth "
                           f"{100.0 * no_depth_share:.1f}% (>= 60%) — surface fit may be sparse")
        if getattr(sensed, "motion_heights_m", None) is not None:
            read["motion_gauge"] = {"touch": i, **gauge.height_record(sensed.motion_heights_m, curved=local)}
        self._record_pnp_turn(i, read, getattr(sensed, "pnp_turn", None),
                              hand_eye_turned=bool(getattr(sensed, "hand_eye_turned", False)))
        for other in sensed.further:   # the further cameras' heights: in the hold's when they agree with its own
            hs, role = other["heights_m"], other["view"]["role"]
            read.setdefault("cameras", {})[role] = {"height_m": float(np.median(hs)) if hs else None, "used": other["used"]}
            if not other["used"]:
                self.event(Event.KIND_PAGE, f"touch {i}: {role} " + (f"puts the paper {np.median(hs) * 1e3:.2f} mm under "
                           f"the tip, {self._left_out(other)}: its heights left out" if hs else "made out no pen and paper"))
        if (by := getattr(sensed, "by", None)) is not None:
            read["by"] = by[0]
            self.event(Event.KIND_PAGE, f"touch {i}: the session camera's frames stand {by[1] * 1e3:.2f} mm apart and "
                       f"{by[0]}'s agree: a still sheet it sees edge on, read by {by[0]}")
        self._hold_tip(read, sensed.raw, q, prior, local, sensed.further)
        self.page_record.setdefault("gauge", []).append(read)
        self.event(Event.KIND_PAGE, f"touch {i}: the wrist gauge puts the paper {read['height_m'] * 1e3:.2f} mm "
                   "under the tip, at "
                   f"({point[0]:.4f} {point[1]:.4f} {point[2]:.4f}) m ({len(heights)} frames, spread "
                   f"{read['spread_m'] * 1e3:.2f} mm)" + ("" if read.get("pen_seen", True) else
                                                         "; no frame showed the pen: read at its fitted place"))
        return read

    HOP_TURN_RAD = 0.01   # a hold whose pen turns farther from the one the pen stands at is lifted off and travelled to
    # the pen this near the stand its hold's travel commanded stands there still: a settle moves a joint an encoder count
    # (0.38 mrad), up to 0.31 mm at the tip, after 29 of 2026-10-20's 56 holds; a lift moves it touch.lift_m
    HOP_AT_M = 0.002

    def _hold_travel(self, i: int, start: np.ndarray, ledger=None) -> None:
        """The pen to gauge hold i's stand `start`. From another hold's stand (_hop_from, which lift() clears;
        page_touches puts that hold's lift off), in one move up and over onto it, again from where a
        latch stopped it: tatbot_motion.hop_via, rising touch.lift_m out along the page's normal at either end (_up).
        Between the 2026-10-20 tattoo's holds a lift, a ~1 s stop and a travel down took 8.4-11.5 s and three of the
        arm's stick-slip starts and stops; the hop takes 5.0-6.7 s and one. A hop the planner refuses, that would pass
        nearer the page than either end, whose pen turns past HOP_TURN_RAD, or from a pen HOP_AT_M off that stand lifts
        off the hold first and travels as before, and says why. A hold's own steps and tries aside travel straight.
        The first hold on a page set up afresh (_approach_high: after a move, and every curved page) goes up
        and over to its stand, READY_HIGH_M out along the page's normal at either end, and comes down onto it along the
        normal: never across at the page's old height (_reacquire)."""
        from tatbot_motion import PlanError

        held = self._hop_from
        if held is None and self._approach_high:
            self._approach_high = False
            self.move(lambda: self._hop_plan(self.io.seed(), start, True, rise=self.READY_HIGH_M), P.PHASE_TRAVEL,
                      f"touch {i} gauge, up and over from clear of the moved sheet", ledger)
            self._hop_from = (i, start[:3, 3].copy())
            return

        def travel(hop: bool):   # straight, or up and over from where the pen stands
            return self._hop_plan(self.io.seed(), start, hop)

        here, plans, why = self.kin.fk(self.io.seed()), [], ""
        if held is not None and held[0] != i:
            off, turn = float(np.linalg.norm(here[:3, 3] - held[1])), geometry.rotation_angle(here, start)
            why = (f"the pen stands {off * 1e3:.1f} mm off its stand" if off > self.HOP_AT_M else
                   f"its pen turns {turn:.3f} rad" if turn > self.HOP_TURN_RAD else "")
            try:
                plans = [] if why else [travel(True)]
                if plans and (low := self.lowest_over_page(plans[0])) < min(self._over(here[:3, 3]), self._over(start[:3, 3])) - 0.0005:
                    why, plans = f"it passes {low * 1e3:.1f} mm over the page, under its ends", []
            except (PlanError, ValueError) as error:
                why = str(error)
            if why:
                self.event(Event.KIND_REPLAN, f"touch {i}: no hop from touch {held[0]} ({why}): lifted off it first")
                self.lift(f"touch {held[0]} lift", ledger)
        hop = bool(plans)
        try:
            self.move(lambda: plans.pop() if plans else travel(hop), P.PHASE_TRAVEL, f"touch {i} gauge", ledger,
                      should_stop=self._hold_travel_stop())
        finally:
            if self.tracker is not None and hasattr(self.tracker, "finish_watch"):
                self.tracker.finish_watch()
        self._hop_from = (i, start[:3, 3].copy())

    HOLD_WATCH_S = 0.25   # wrist skin watch cadence while approaching an existing page's gauge stand

    def _skin_gap_moved(self, gap: float | None, where: str) -> str:
        """Why a measured skin height `gap` over the fitted field stops the move at `where`, or ""."""
        if gap is None:
            return ""
        cfg = curved.config(self.stack)["rigid"]
        sup = getattr(gap, "supported_gap", None)
        hit = gap if self._gap_stop(gap, cfg) else (sup if sup is not None and self._gap_stop(sup, cfg) else None)
        if hit is None:
            return ""
        key = "skin_stop_m" if hit > 0 else "skin_stop_under_m"
        return (f"the skin {where} reads {abs(hit) * 1e3:.1f} mm {'over' if hit > 0 else 'under'} the field "
                f"(past page.surface.rigid.{key} {float(cfg[key]) * 1e3:.1f} mm)")

    def _hold_wrist_moved(self, surface) -> str:
        """Why a moving wrist skin read on the way to an existing page's gauge stand stops the approach, or ""."""
        seen = self.tracker.watch_skin(surface, self.HOLD_WATCH_S)
        if seen is None:
            return ""
        tilt, gap = seen
        if tilt is not None and tilt > self.SKIN_TILT_RAD:
            return (f"the skin on the way to its hold reads tilted {np.degrees(tilt):.1f} deg off "
                    f"the field (past {np.degrees(self.SKIN_TILT_RAD):.0f} deg)")
        return self._skin_gap_moved(gap, "on the way to its hold")

    def _hold_overhead_moved(self, since: float, check_existing: bool) -> float:
        """Advance the hold approach overhead cursor and raise SheetMoved on rise or confirmed overhead move."""
        fresh = self._timed_moves(since)
        for stamp, move in fresh:
            since = stamp
            if move[3] > self.WATCH_RISE_M:
                raise SheetMoved(f"the overhead read the sheet {move[3] * 1e3:.1f} mm higher on the way to its hold")
        if (fresh or check_existing) and (why := self._overhead_moved()):
            raise SheetMoved(why)
        return since

    def _hold_travel_stop(self):
        """Cancel a watched approach to an existing page's gauge stand as soon as overhead marker depth or the wrist
        camera shows the sheet moved."""
        watched = bool(self._watching and self.page_record.get("touches"))
        overhead = bool(watched and self._watched and self.marks)
        surface = (self.setup_surface() or self.surface()) if watched else None
        wrist = surface is not None and self.tracker is not None and hasattr(self.tracker, "watch_skin")
        if not (overhead or wrist):
            return self.stopping
        since = max(self.marked_at, self.clock.now() - self.WATCH_RECENT_S) if overhead else -np.inf

        def stop(*, check_existing: bool = False):
            nonlocal since
            if self.stopping():
                return True
            if overhead:
                since = self._hold_overhead_moved(since, check_existing)
            if wrist and not check_existing and (why := self._hold_wrist_moved(surface)):
                self._afresh = True
                raise SheetMoved(why)
            return False

        if overhead:
            stop(check_existing=True)   # also check observations already in the watch window
        return stop

    @staticmethod
    def _hold_pose(prior: np.ndarray, xy, stand: float, heading, frame=None) -> np.ndarray:
        """A gauge hold's stand: the pen `stand` over `prior` at page point xy, or along a curved skin's normal
        (`frame`, _along_skin)."""
        return (geometry.tool_down_pose(prior, xy, stand, heading) if frame is None
                else geometry.tool_down_pose(frame, (0.0, 0.0), stand, heading))

    def _hop_plan(self, seed: np.ndarray, start: np.ndarray, hop: bool, rise: float | None = None):
        """A hold's travel from joints `seed` to `start`: up and over (hop_via, `rise` out along the page's normal at
        either end: touch.lift_m) or straight. When an explicit clear `rise` is requested and the pen already stands
        at or above `rise`, descend straight onto `start` so long as the path stays clear of `start`'s height."""
        from tatbot_motion import PlanError, hop_via, plan_travel

        p = self.kin.fk(seed)[:3, 3]
        explicit = rise is not None
        rise = float(self.motion["touch"]["lift_m"] if rise is None else rise)
        if hop and explicit and self._over(p) >= rise - 0.005:
            try:
                traj = self.knots(plan_travel(q_seed=seed, base_from_tcp=start, kin=self.kin, motion=self.motion, via=None))
                if self.lowest_over_page(traj) >= self._over(start[:3, 3]) - 0.0005:
                    return traj
            except (PlanError, ValueError):
                pass   # try the up-and-over path from the same seed
        way = hop_via(p, self._up(p), start[:3, 3], self._up(start[:3, 3]), rise) if hop else None
        return self.knots(plan_travel(q_seed=seed, base_from_tcp=start, kin=self.kin, motion=self.motion, via=way))

    # Read behind the hold's step, which never waited for it (1-2 s a reading, 2026-10-20), into read["print"] (_settle).
    # A hold's frames are written on one worker and each camera's print read on another (READ_WORKERS): on one worker
    # both cameras' 25 frames written (0.95 s a camera on x86) and read (1.6 s a camera there, 19 markers a frame on the
    # silicone tile) took ~13 s a hold on the ros node, its holds 10 s apart, and held the setup 48 s after its holds and
    # 12 s after its checks (2026-10-24). A read is mostly the markers' edge fits in Python, under the GIL: four reads at
    # once took as long as one after another, so one worker a camera, not more, beside the hold's own planning.
    READ_WORKERS = 2

    def _hold_tip(self, read: dict, raw, q, prior, curved_page: bool, further=()) -> None:
        """Record the hold's prior page pose without reading legacy stencil print tiles."""
        del raw, q, curved_page, further
        read["print"], read["prior"] = None, np.asarray(prior, float).tolist()

    SURE_MARKERS = 3   # a hold's camera reading the print by this many markers or more, accepted, is sure of it

    def _voters(self, read: dict, results: list) -> list:
        """Each camera's reading as it enters its hold's vote (_one_vote), the session camera's first: an accepted one
        that holds no pose (_print_pose) is no reading of that camera's (None, as a camera that read nothing), and
        said. The vote averaged its cameras' tips and turns as they came: one camera's NaN tip made the hold's NaN,
        which no limit reads as far, and the other camera's sure reading 31 mm from the holds before stopped nothing;
        one with no tip or turn, or a tip of another length, raised out of the set-up."""
        voters = []
        for k, (out, _, support) in enumerate(results):
            if out and out.get("accepted") and self._print_pose(out) is None:
                role = (support or {}).get("role") or ("the session camera" if k == 0 else f"camera {k + 1}")
                self.event(Event.KIND_ERROR, f"touch {read['touch']}: {role}'s accepted print reading holds no pose "
                           f"(tip_m {out.get('tip_m')!r}, turn_rad {out.get('turn_rad')!r}): it has no vote in the "
                           "hold's print")
                out = None
            voters.append(out)
        return voters

    @classmethod
    def _one_vote(cls, prints: list) -> dict | None:
        """A hold's print from its cameras' hold_tip readings (_voters: an accepted one holds a pose), the session
        camera's first: a hold votes once (_hold_page), its cameras sharing the stop's own error. Every camera sure
        (accepted, SURE_MARKERS or more):
        their tip and turn averaged, its markers the most one read, and each further camera's tip offset from the
        session camera's kept (offsets_m: holds_shift has no state for a mount that moves, so it is watched); else
        the session camera's if sure, else a further one's that is, else the first accepted, else the session
        camera's."""
        sure = [p for p in prints if p and p.get("accepted") and p.get("markers", 0) >= cls.SURE_MARKERS]
        if len(sure) == len(prints) > 1:
            return {**sure[0], "tip_m": np.mean([p["tip_m"] for p in sure], axis=0).tolist(),
                    "turn_rad": float(np.mean([p["turn_rad"] for p in sure])), "markers": max(p["markers"] for p in sure),
                    "cameras": len(sure), "offsets_m": [np.subtract(sure[0]["tip_m"][:2], p["tip_m"][:2]).tolist()
                                                        for p in sure[1:]]}
        return next(iter(sure), None) or next((p for p in prints if p and p.get("accepted")), prints[0])

    HOLD_SHIFT_MAX_M = 0.030   # a larger shift from the holds is not taken: the set-up's page stands
    # A curved page's holds past HOLD_SHIFT_CURVED_M move it only when every kept reading, and every one by two markers
    # or more, stands within HOLD_AGREE_M of the shift, those by two markers or more kept at two places or more (a hold
    # made again is its place again). The limit stood against a coded skin's band aliasing (2026-10-17); a tile print's
    # markers name their places, and ~7.9 mm of a fresh set-up's shift is the tool: the gauge's calibrated tip stands
    # that far across the axis from the drawing TCP (2026-10-20, five set-ups). HOLD_AGREE_M and HOLD_SHIFT_MAX_M are
    # twice what they were before every stop was doubled (2026-10-20); the curved limit 12 mm, not 18 (9 before).
    HOLD_SHIFT_CURVED_M, HOLD_AGREE_M = 0.012, 0.003
    FEW_HOLDS = 3   # inspect.holds_shift's own min_holds: under it a curved page takes its holds' shift alone

    def _holds_read(self, holds) -> str:
        """How a setup's gauge holds read the print, for the refusal when they place no page: a faint bicep transfer
        (2026-10-24) the overhead read nowhere and the holds by one marker at two of five, which the refusal said as
        "give the overhead cameras a clear view" over a clear view."""
        if holds is not None:
            return f"{holds['holds']} holds put it {np.hypot(*holds['shift_m']) * 1e3:.1f} mm off, past the limit: not taken"
        last = {r.get("touch", -1 - k): r for k, r in enumerate((self.page_record or {}).get("gauge") or ())}
        read = [r["print"].get("markers", 0) for r in last.values()
                if not r.get("unused") and (r.get("print") or {}).get("accepted")]
        return (f"{len(read)} of {len(last)} holds read it, {sum(m >= 2 for m in read)} by two markers or more; "
                "three must agree")

    def _hold_page(self, touched: np.ndarray, prior: np.ndarray, *, keep_prior: bool = False,
                   shift: bool = True) -> _HoldPlacement:
        """`touched` (the paper's height and tilt) placed on the print where the gauge holds' wrist frames put the
        tool (inspect.holds_shift): `prior`, the page the holds were made on, moved by where the tip stood on the
        print, so the plan lands on the print whatever the locate's far views made of it. Without that, the last page
        they placed moved as the overhead saw the sheet move (_placed_moved), else `touched` as it is; with
        `keep_prior` (a resume: the retained page's place) prior's place."""
        from tatbot_session import inspect as ins

        self._settle()
        # Each hold's believed point is the gauge's skin point down the pen's axis, as the track takes the TCP's foot
        # and the reading the tip's (gauge.WristGauge.gauge, inspect.tip_on_print): the commanded xy stands 10 mm up
        # along the prior's normal, 0.4-1.2 mm off it over a curved skin (2026-10-19).
        # A hold votes once, by its last reading (the field's, _fit_surface, and the track's seed): a curved hold reads
        # again as it steps (_gauge_try), its first reading 5-10 mm higher, where the print's tip moved 0.14-0.28 mm a
        # mm of stand on a forearm (2026-10-20); counted, one hold read three times moved a page and set its turn, and
        # those readings put agreeing holds past HOLD_AGREE_M.
        back = np.linalg.inv(prior)
        holds = [{"xy": (back @ [*r["point"], 1.0])[:2], "tip_m": place[0], "margin": r["print"].get("margin"),
                  "turn_rad": place[1], "markers": r["print"].get("markers", 0)}
                 for r in self._latest_gauge_reads()
                 if r.get("print") and (place := self._print_place(r, back)) is not None]
        # A curved page's first strokes' holds place it on the print by their shift alone (no turn from so few: one
        # hold's marker turn carries the camera's yaw): with no locate views, the overhead's few mm off the print were
        # the filter's "move since setup", and past page.track.stop_m the first hover would set the page up again,
        # again, on the same overhead page (run 885e's first hover corrected 4.5 mm, 2026-11-19).
        few = self._curved() and len(holds) < self.FEW_HOLDS
        if few:   # by their own print alone: a reading of two markers or more (one is a misread's shape)
            holds = [h for h in holds if h["markers"] >= 2]
        found = ins.holds_shift(holds, turned=self._curved() and not few, min_holds=1 if few else self.FEW_HOLDS)
        if found is None and not keep_prior and self.placed is not None \
                and (moved := self._placed_moved()) is not None:
            prior, keep_prior = moved, True
        if found is not None:
            dx, dy = (v * 1e3 for v in found["shift_m"])
            limit = self.HOLD_SHIFT_CURVED_M if self._curved() else self.HOLD_SHIFT_MAX_M
            past = bool(np.hypot(dx, dy) > limit * 1e3)   # past it on a curved page, holds that agree move the page
            used = shift and (not past or self._curved() and found["off_m"] <= self.HOLD_AGREE_M and found["places"] > 1)
            found = {**found, "used": used}
            self.event(Event.KIND_PAGE, "the gauge holds put the tool {:+.1f} {:+.1f} mm{} off the print ({} holds, "
                       "spread {:.1f} {:.1f} mm, the farthest {:.1f} mm off it, {} places read by two markers or more): "
                       "{}".format(dx, dy, f", {np.degrees(found['turn_rad']):+.2f} deg" if found["turn_rad"] else "",
                                   found["holds"], *(v * 1e3 for v in found["spread_m"]), found["off_m"] * 1e3,
                                   found["places"], f"past {limit * 1e3:.0f} mm, they agree: the page moved onto it"
                                   if used and past else "the page moved onto it"
                                   if used else f"past {limit * 1e3:.0f} mm, not used" if shift else
                                   "a resume keeps its page's place, not used"))
            if used:
                prior, keep_prior = prior @ np.linalg.inv(ins.correction_matrix(*found["move"])), True
        if not keep_prior:
            return _HoldPlacement(touched, found, self.placed)
        d = np.linalg.inv(touched) @ prior
        page = touched @ ins.correction_matrix(d[0, 3], d[1, 3], float(np.arctan2(d[1, 0], d[0, 0])))
        cache = self._place(page) if (found or {}).get("used") or self.placed is not None else None
        return _HoldPlacement(page, found, cache)

    def _print_place(self, read: dict, back: np.ndarray) -> tuple[np.ndarray, float | None] | None:
        """What a hold's print gives the page's place (_hold_page): (its tip on the print, its markers' turn, None
        when it gives no turn), or None, and said, when it holds no tip or a turn that is no finite angle
        (_print_pose). A saved print is read here whether or not a set-up's watch read it first (_read_moved: a flat
        resume's holds place its page unwatched), and one without a tip raised KeyError out of the placement."""
        p = read["print"]
        pose = self._print_pose(p if p.get("turn_rad") is not None else {**p, "turn_rad": 0.0})
        if pose is None:
            self.event(Event.KIND_ERROR, f"touch {read.get('touch')}: its print reading holds no pose (tip_m "
                       f"{p.get('tip_m')!r}, turn_rad {p.get('turn_rad')!r}): not used to place the page")
            return None
        turn = None if p.get("turn_rad") is None else pose[1]
        if turn is not None and read.get("prior") is not None:
            # Later holds read against the already placed page. Express their marker turn in the setup frame.
            turn -= _yaw(back @ read["prior"])
        return pose[0], turn

    def _place(self, page: np.ndarray, marks: dict | None = None) -> dict:
        """What _placed_moved later moves a page by: `page`, the one the gauge holds placed or the page followed to,
        and where the overhead read the print's markers then (`marks`, else the median of its readings over the
        watch's newest follow_s; {} without one)."""
        if marks is None:
            readings = self._marks(self.clock.now() - self._watch()["follow_s"])
            marks = geometry.marks_median([r for _, r in readings]) if readings else {}
        return {"page": np.asarray(page, float), "marks": marks}

    def _placed_moved(self) -> np.ndarray | None:
        """The last page the gauge holds placed, moved in its own plane as the overhead's newest readings of the print's
        markers put the sheet since then (_mark_moves from the markers kept with it, _place): where holds that read
        nothing leave the page. Never the overhead's pose: the change between two of its plane fits over a curved skin
        scatters 3-4 mm and 5 deg pose to pose (_overhead_now), and its own place is several mm off the print (7.7 mm
        on a half-skin, 2026-10-06). None, said, while the overhead reads none of those markers (a mini stencil turned
        49 deg under the arm read "-0.2 deg" by its last pose, 2026-11-18), or when they read the sheet risen past
        RISE_M, tilted past MOVED_RAD or moved past page.replan_*: the last holds' height and normal are another
        place's."""
        page, marks = self.stack["page"], self.placed.get("marks")
        since = self.clock.now() - float(page.get("max_lost_s", 5.0))
        moves = self._mark_moves(marks=marks, since=since) if marks else []
        moved = _median_move(moves)
        if moved is None:
            self.event(Event.KIND_PAGE, "the gauge holds read nothing, and the overhead reads none of the print's "
                       "markers it read when they last placed the page: that page is not moved")
            return None
        tilt = geometry.tilt_rad(geometry.median_slope(moves)) if len(moves) >= 2 else 0.0
        if abs(moved[3]) > self.RISE_M or tilt > self.MOVED_RAD or _past(
                moved, page["replan_translation_m"], page["replan_rotation_rad"]):
            self.event(Event.KIND_PAGE, f"the gauge holds read nothing, and the print's markers read the sheet "
                       f"{moved[0] * 1e3:.1f} mm, {np.degrees(abs(moved[1])):.1f} deg, {moved[3] * 1e3:+.1f} mm along "
                       f"its normal, tilted {np.degrees(tilt):.1f} deg since they last placed the page (past "
                       f"{self.RISE_M * 1e3:.0f} mm, {np.degrees(self.MOVED_RAD):.0f} deg or page.replan_*): that page "
                       "is not moved")
            return None
        placed = self.placed["page"]
        out = _median_pose(placed, [placed @ curved.in_plane(m[2]) for m in moves])
        d = np.linalg.inv(placed) @ out
        self.event(Event.KIND_PAGE, "the gauge holds read nothing: the page is the last one they placed, moved in its "
                   f"plane as {len(moves)} readings of the print's markers put the sheet ({d[0, 3] * 1e3:+.1f} "
                   f"{d[1, 3] * 1e3:+.1f} mm, {np.degrees(_yaw(d)):+.1f} deg); the overhead's pose not read")
        return out

    def _record_touch(self, i: int, xy, q_arr, contact, samples, normal, trips, shift: float = 0.0) -> np.ndarray:
        """The confirmed touch's contact point, recorded: the last trip moved `shift` along the normal to the mean
        of the trips that agreed (the turns' own offsets, +-1 mm, cancel there), then its first contact refined
        from the last trip's recordings. A probe's stands at its trips (_ungaugeable): its presses are measured from
        there, and the approach's friction, read as contact, raised some 3 mm, so the press met only air (2026-12-25)."""
        point = contact[:3, 3] + shift * normal
        refined = None if self._ungaugeable() else self.refine_contact(samples, normal)
        if refined is not None:
            point = point + refined["offset_m"] * normal
        ee = len(getattr(self.io, "ee_samples", []))
        self.page_record["touches"].append({"xy": [float(v) for v in xy], "tcp": contact.tolist(), "q": q_arr.tolist(),
                                            "contact": point.tolist(), "first_contact": refined, "trips_m": trips,
                                            "ee_samples": ee})
        first = "" if refined is None else ", first contact {:+.2f} mm over the trip ({})".format(
            refined["offset_m"] * 1000, ", ".join("{} {:+.2f}".format(x["name"], x["offset_m"] * 1000)
                                                  for x in refined["estimates"]))
        self.event(Event.KIND_TOUCH, "touch {} at ({:.4f} {:.4f} {:.4f}) m, trips at {} mm over the page prior, "
                   "{} EE fiducials{}".format(i, *point, ", ".join(f"{h * 1e3:+.2f}" for h in trips), ee, first))
        return point


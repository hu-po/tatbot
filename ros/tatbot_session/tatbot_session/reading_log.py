"""The session's marker observations, in filter-input order in <run>/track-readings.jsonl."""
from __future__ import annotations

import json
import logging
import math
import threading
from collections import deque
from pathlib import Path
from types import SimpleNamespace

# These producers have fixed semantics. The session tests read their output against the full catalogue.
MARKERS = {"wrist_tags": SimpleNamespace(measures="print_pose", reference="absolute"),
           "overhead_tags": SimpleNamespace(measures="print_motion", reference="since_setup"),
           "constellation": SimpleNamespace(measures="print_motion", reference="since_setup"),
           "skin_dense": SimpleNamespace(measures="skin_motion", reference="between_frames"),
           "tattoo_ink_dense": SimpleNamespace(measures="skin_motion", reference="between_frames"),
           "skin_sift": SimpleNamespace(measures="skin_motion", reference="between_frames")}
QUEUE_LIMIT = 1024
CLOSE_TIMEOUT_S = 2.0


def _camera_role(ex, calibration_path):
    role = getattr(getattr(ex, "wrist_port", None), "session_role", None)
    if role or calibration_path is None:
        return role
    path = Path(calibration_path)
    prefix = f"wrist-gauge-{ex.arm}-"
    stem = path.stem if path.stem.startswith(prefix) else path.resolve().stem
    return stem[len(prefix):] if stem.startswith(prefix) else None


def _page_context(directory):
    try:
        program = json.loads((directory / "program.json").read_text())
        surface = program.get("substrate") or "unknown"
    except (OSError, ValueError, AttributeError):
        return "unknown", "unknown"
    placement = program.get("placement")
    site = placement.get("site") if isinstance(placement, dict) else None
    return surface, site or ("mount" if surface == "silicon_skin" else "unknown")


class ReadingLog:
    @classmethod
    def start(cls, ex, calibration_path, views):
        try:
            return cls(ex, calibration_path, views)
        except Exception as error:   # optional telemetry, including imports and metadata, cannot interrupt tracking
            logging.getLogger(__name__).warning("track-readings.jsonl unavailable: %s", error)
            return None

    def __init__(self, ex, calibration_path, views):
        from tatbot_bridge import capture

        self.ex, self.repo = ex, Path(ex.repo)
        capture._lib(self.repo)
        import track_reading

        self.write = track_reading.write_reading
        self.path = ex.run_dir / "track-readings.jsonl"
        self.roles = [_camera_role(ex, calibration_path), *(view["role"] for view in views)]
        self.kinds = {}
        self.surface, self.site = _page_context(ex.run_dir)
        self.failed = False
        self._closed = False
        self._limit = QUEUE_LIMIT
        self._close_timeout = CLOSE_TIMEOUT_S
        self._pending: deque = deque()
        self._cv = threading.Condition()
        self.worker = threading.Thread(target=self._run, name="track-readings", daemon=True)
        self.worker.start()

    def _run(self):
        while True:
            with self._cv:
                while not self._pending and not self._closed:
                    self._cv.wait()
                if not self._pending:
                    return
                row, tool = self._pending.popleft()
            self._write(row, tool)

    def close(self, *, wait: bool = True, timeout: float | None = None):
        with self._cv:
            self._closed = True
            if not wait:
                self.failed = True
                self._pending.clear()
            self._cv.notify_all()
        if not wait:
            return
        self.worker.join(self._close_timeout if timeout is None else timeout)
        if self.worker.is_alive():
            with self._cv:
                self.failed = True
                self._pending.clear()
            logging.getLogger(__name__).warning("track-readings.jsonl shutdown timed out")

    def _tool_kind(self, tool):
        from tatbot_session import config

        if tool not in self.kinds:
            try:
                self.kinds[tool] = (config.tool_datasheet(self.repo, tool).kind or None) if tool else None
            except Exception:   # the datasheet kind is nullable
                self.kinds[tool] = None
        return self.kinds[tool]

    def _append(self, tracker, t, count, value, sigma_m, sigma_rad, mode="fused"):
        entry = MARKERS[tracker]
        contact = "hover" if getattr(getattr(self.ex, "pen", None), "mode", None) == "hover" else "ink"
        context = {"surface": self.surface, "site": self.site, "contact": contact}
        row = {"tracker": tracker, "measures": entry.measures, "reference": entry.reference, "mode": mode,
               "ran": "session", "t": t, "count": count, "value": value, "sigma_m": sigma_m,
               "sigma_rad": sigma_rad, "context": context}
        tool = getattr(self.ex, "tool_id", None)
        with self._cv:
            if self._closed or self.failed:
                return
            if len(self._pending) >= self._limit:
                logging.getLogger(__name__).warning("track-readings.jsonl queue full; skipped a reading")
                return
            self._pending.append((row, tool))
            self._cv.notify()

    def _write(self, row, tool):
        if self.failed:
            return
        try:
            row["context"]["tool"] = self._tool_kind(tool)
            with self.path.open("a", encoding="utf-8") as stream:
                self.write(stream, row, MARKERS)
        except (TypeError, ValueError) as error:
            logging.getLogger(__name__).warning("track-readings.jsonl skipped a reading: %s", error)
        except Exception as error:
            with self._cv:
                self.failed = True
                self._pending.clear()
            logging.getLogger(__name__).warning("track-readings.jsonl disabled: %s", error)

    def overhead(self, field, t, fit, count, mode="fused"):
        scale = (4.0 / count) ** field.o_p
        value = {"frame": "setup_page", "t0": self.ex.overhead_at, "t1": t, "slide_m": fit[:2, 2].tolist(),
                 "turn_rad": math.atan2(fit[1, 0], fit[0, 0])}
        self._append("overhead_tags", t, count, value, field.o_m * scale, field.o_rad * scale, mode=mode)

    def wrist(self, field, t, row, check, moving, has_turn, camera, mode="fused"):
        count = row["inliers"]
        variance = (field.floor ** 2 + (field.k * row["rms_m"]) ** 2 / max(count, 1)
                    + (0.0 if check else field.hold ** 2) + (field.moving ** 2 if moving else 0.0))
        matrix = row["cam_from_print"]
        copied = matrix.tolist() if hasattr(matrix, "tolist") else [list(axis) for axis in matrix]
        value = {"frame": self.roles[camera], "matrix": copied}
        self._append("wrist_tags", t, count, value, math.sqrt(variance), field.turn_sd if has_turn else None, mode=mode)

    def constellation(self, field, t, warp_field, count, *, t0=0.0, frame="arm_base", mode="shadow"):
        mat = [[float(warp_field.rot[r, c]) for c in range(3)] + [float(warp_field.trans[r])] for r in range(3)]
        mat.append([0.0, 0.0, 0.0, 1.0])
        rms_px = getattr(warp_field, "reproj_rms_px", None)
        sigma_m = max(0.0006, float(rms_px) * 0.0004) if rms_px is not None else 0.0015
        sigma_rad = 0.015 if count >= 2 else 0.05
        value = {"frame": frame, "t0": float(t0), "t1": float(t), "matrix": mat}
        self._append("constellation", t, int(count), value, sigma_m, sigma_rad, mode=mode)

    def relative(self, field, tracker, t0, t1, move, sigma_m, sigma_rad, count, *, frame="setup_page", mode="shadow"):
        value = {
            "frame": frame,
            "t0": float(t0),
            "t1": float(t1),
            "slide_m": [float(move[0, 2]), float(move[1, 2])],
            "turn_rad": math.atan2(float(move[1, 0]), float(move[0, 0])),
        }
        self._append(tracker, float(t1), int(count), value, float(sigma_m), float(sigma_rad), mode=mode)

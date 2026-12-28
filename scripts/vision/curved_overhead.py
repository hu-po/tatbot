"""The curved-sticker model on the overhead picture, beside the tag detector (`constellation_observer`).

A second reading of each sticker, from a network that also reads one bent round a limb or turned away. It takes about a
tenth of a second a sticker on the camera node's processor, more than a turn has to spare, so it runs on a thread of its
own and each turn carries the readings that are ready, every one stamped with the picture it came from.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
MODEL_SPEC = REPO / 'config/pose-models/curved-sticker-v3.json'
EDGE_M = 0.015
STICKERS_A_PASS = 2     # read on one picture before the thread takes a newer one
MAX_AGE_S = 1.5         # a reading is carried this long past its picture
SEARCH_S = 5.0          # a sticker the detector has lost is looked for this long after either reader last saw it


@dataclass(frozen=True)
class View:
    """One overhead picture and how a corner in it is placed in the world: `lift(corners_px, plane_m)` gives the world
    corners, or None and why (no depth, on the arm, not a sticker's shape within `plane_m` of flat)."""

    bgr: np.ndarray
    depth_m: np.ndarray
    intrinsic: tuple[float, float, float, float]
    capture_ns: int
    lift: Callable[[np.ndarray, float], tuple[np.ndarray | None, str]]


@dataclass(frozen=True)
class Reading:
    capture_ns: int
    corners_px: np.ndarray
    corners_world: np.ndarray
    kappa_per_m: tuple[float, float]


def load_reader(model_dir: Path | str):
    """The pinned model from its installed directory (`config/pose-models/curved-sticker-v3.json`)."""
    sys.path.append(str(REPO / 'python/tatbot_fiducials/src'))
    from tatbot_fiducials.live import CurvedStickerReader

    spec = json.loads(MODEL_SPEC.read_text())['files'][0]
    path = Path(model_dir) / spec['path']
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256']:
        raise ValueError(f'{path.name} is not the pinned model')
    return CurvedStickerReader(path)


def _yield_to_the_detector() -> None:
    os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)


class CurvedOverhead:
    def __init__(self, reader):
        self._reader = reader
        self._pool = ThreadPoolExecutor(1, thread_name_prefix='curved', initializer=_yield_to_the_detector)
        self._pass: Future | None = None
        self._newest: dict[int, Reading] = {}
        self._tried_ns: dict[int, int] = {}

    def turn(self, view: View, seen: Mapping[int, tuple[float, float, float, float]],
             lost: Mapping[int, tuple[float, float, float, float]],
             lost_region: Callable[[np.ndarray], tuple[float, float, float, float]]) -> dict[int, Reading]:
        """The readings no older than MAX_AGE_S, and the next pass started on this picture if the last has finished.

        `seen` and `lost` are where to look for the stickers the detector found here and lately lost."""
        if self._pass is not None and self._pass.done():
            finished, self._pass = self._pass, None
            self._newest.update(finished.result())
        age_s = {tid: (view.capture_ns - r.capture_ns) * 1e-9 for tid, r in self._newest.items()}
        if self._pass is None:
            own = {tid: lost_region(self._newest[tid].corners_px) for tid, age in age_s.items() if age <= SEARCH_S}
            where = {**lost, **own, **seen}
            due = sorted(where, key=lambda tid: self._tried_ns.get(tid, 0))[:STICKERS_A_PASS]
            self._tried_ns.update(dict.fromkeys(due, view.capture_ns))
            self._pass = self._pool.submit(self._read, view, {tid: where[tid] for tid in due}) if due else None
        return {tid: self._newest[tid] for tid, age in age_s.items() if age <= MAX_AGE_S}

    def _read(self, view: View, where: Mapping[int, tuple[float, float, float, float]]) -> dict[int, Reading]:
        rgb = cv2.cvtColor(view.bgr, cv2.COLOR_BGR2RGB)
        out = {}
        for tid, region in where.items():
            sticker = self._reader.read(rgb, view.depth_m, view.intrinsic, tid, region, EDGE_M)
            if sticker is None:
                continue
            world, _ = view.lift(sticker.corners_px, sticker.plane_tolerance_m)
            if world is not None:
                out[tid] = Reading(view.capture_ns, sticker.corners_px, world, sticker.kappa_per_m)
        return out


def wire(readings: Mapping[int, Reading]) -> dict:
    """The readings as the observer's reply carries them, each with its own picture's time."""
    return {str(tid): {'capture_ns': r.capture_ns, 'corners_world': np.round(r.corners_world, 6).tolist(),
                       'kappa_per_m': [round(k, 2) for k in r.kappa_per_m]}
            for tid, r in sorted(readings.items())}

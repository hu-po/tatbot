"""The constellation tracker's inputs at every solve a draw logs, so a solve can be replayed offline.

A run's `track/constellation.jsonl` holds a `reference` row whenever the tracker's reference or compliance profile
changes, then one `solve` row per logged solve: the state the solve started from, every wrist reading, overhead
reading and prior it fused, and what it concluded (the pose, the peel flags, and why a peel stopped the stroke, if it
did). `replay` runs a row through a tracker built from its reference and returns the same solve.

A run that stopped on a peel in a depth hold could not be replayed: its wrist corners were never written down."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from tatbot_session.constellation import (
    CameraIntrinsics,
    CoarsePosePrior,
    ComplianceProfile,
    ConstellationReference,
    ConstellationTracker,
    OverheadObservation,
    WarpField,
    WristObservation,
)

FILE = "constellation.jsonl"


def _list(values) -> list:
    return np.asarray(values, float).tolist()


def seed(tracker: ConstellationTracker) -> dict:
    """The state an update starts from: its seed pose, the turn its tilt conditioning holds, the stickers set aside."""
    return {
        "rot": _list(tracker._last_rot),
        "trans": _list(tracker._last_trans),
        "anchor_rot": _list(tracker._anchor_rot),
        "excluded": sorted(int(m) for m in tracker._excluded),
    }


def reference_row(tracker: ConstellationTracker) -> dict:
    ref = tracker.reference
    return {
        "kind": "reference",
        "ref": {**ref.to_dict(), "overhead_only": sorted(int(m) for m in ref.overhead_only)},
        "profile": dataclasses.asdict(tracker.profile),
        "huber_scale": tracker.huber_scale,
        "max_nfev": tracker.max_nfev,
    }


def _wrist(obs: WristObservation) -> dict:
    return {
        "camera_id": obs.camera_id,
        "base_from_cam": _list(obs.base_from_cam),
        "k": _list(obs.intrinsics.k),
        "dist": _list(obs.intrinsics.dist),
        "sigma_px": obs.sigma_px,
        "corners_px": {str(m): _list(px) for m, px in sorted(obs.corners_px.items())},
    }


def _overhead(obs: OverheadObservation | None) -> dict | None:
    if obs is None:
        return None
    return {
        "corners_base": {str(m): _list(p) for m, p in sorted(obs.corners_base.items())},
        "sigma_m": obs.sigma_m,
        "single_tag_scale": obs.single_tag_scale,
        "source": obs.source,
        "captured_at": obs.captured_at,
        "curved_base": {str(m): _list(p) for m, p in sorted(obs.curved_base.items())},
        "curved_weight": obs.curved_weight,
    }


def _prior(prior: CoarsePosePrior) -> dict:
    return {
        "source": prior.source,
        "rot": _list(prior.rot),
        "trans": _list(prior.trans),
        "sigma_pos_m": prior.sigma_pos_m,
        "sigma_rot_rad": prior.sigma_rot_rad,
        "valid": prior.valid,
    }


def solve_row(t: float, op_id: str, start: dict, wrist, overhead, priors, warp: WarpField, *,
              peel_why: str = "", worker: bool = False) -> dict:
    """One logged solve: `start` is `seed()` taken before it, `warp` what the tracker returned."""
    return {
        "kind": "solve",
        "t": round(float(t), 4),
        "op_id": op_id,
        "worker": worker,
        "seed": start,
        "wrist": [_wrist(o) for o in wrist or ()],
        "overhead": _overhead(overhead),
        "priors": [_prior(p) for p in priors or ()],
        "locked": bool(warp.locked),
        "rot": _list(warp.rot),
        "trans": _list(warp.trans),
        "peel_flags": {str(m): float(z) for m, z in sorted(warp.peel_flags.items())},
        "peel_why": peel_why,
    }


class Recorder:
    """Appends a run's solve rows, each after the reference row it was solved against."""

    def __init__(self, run_dir, submit: Callable | None = None):
        self.path = None if run_dir is None else Path(run_dir) / "track" / FILE
        self._submit = submit   # the executor's single writer, so rows land in the order taken
        self._reference_key = None

    def solve(self, tracker: ConstellationTracker, *args, **kwargs) -> None:
        if self.path is None or tracker is None:
            return
        rows = []
        reference = reference_row(tracker)
        key = hashlib.sha1(json.dumps(reference, sort_keys=True).encode()).hexdigest()
        if key != self._reference_key:
            rows.append(reference)
            self._reference_key = key
        rows.append(solve_row(*args, **kwargs))
        text = "".join(json.dumps(row) + "\n" for row in rows)
        if self._submit is not None:
            try:
                self._submit(_append, self.path, text)
                return
            except RuntimeError:   # the writer has shut down: write it here
                pass
        _append(self.path, text)


def _append(path: Path, text: str) -> None:
    with open(path, "a") as f:
        f.write(text)


def load(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def tracker(reference: dict) -> ConstellationTracker:
    """A tracker built from a `reference` row."""
    ref = ConstellationReference.from_dict(reference["ref"])
    ref = dataclasses.replace(ref, overhead_only=frozenset(int(m) for m in reference["ref"].get("overhead_only", ())))
    return ConstellationTracker(ref, ComplianceProfile(**reference["profile"]),
                                huber_scale=reference["huber_scale"], max_nfev=reference["max_nfev"])


def readings(row: dict) -> tuple[list[WristObservation], OverheadObservation | None, list[CoarsePosePrior]]:
    """The wrist readings, the overhead reading and the priors a `solve` row fused."""
    wrist = [
        WristObservation(
            o["camera_id"], np.asarray(o["base_from_cam"], float),
            CameraIntrinsics(np.asarray(o["k"], float), np.asarray(o["dist"], float)),
            {int(m): np.asarray(px, float) for m, px in o["corners_px"].items()}, sigma_px=float(o["sigma_px"]),
        )
        for o in row["wrist"]
    ]
    ov = row["overhead"]
    overhead = None if ov is None else OverheadObservation(
        {int(m): np.asarray(p, float) for m, p in ov["corners_base"].items()}, sigma_m=float(ov["sigma_m"]),
        single_tag_scale=float(ov["single_tag_scale"]), source=ov["source"], captured_at=ov["captured_at"],
        curved_base={int(m): np.asarray(p, float) for m, p in (ov.get("curved_base") or {}).items()},
        curved_weight=float(ov.get("curved_weight", 0.0)),
    )
    priors = [
        CoarsePosePrior(p["source"], np.asarray(p["rot"], float), np.asarray(p["trans"], float),
                        float(p["sigma_pos_m"]), float(p["sigma_rot_rad"]), valid=bool(p["valid"]))
        for p in row["priors"]
    ]
    return wrist, overhead, priors


def replay(reference: dict, row: dict, trk: ConstellationTracker | None = None) -> WarpField:
    """Solve `row` again from the state it started in, on `trk` (a fresh tracker from `reference` by default)."""
    trk = tracker(reference) if trk is None else trk
    start = row["seed"]
    if set(start["excluded"]) != trk._excluded:
        trk._excluded = {int(m) for m in start["excluded"]}
        trk._rebuild_marker_index()
    trk.set_seed_pose(np.asarray(start["rot"], float), np.asarray(start["trans"], float))
    trk._anchor_rot = np.asarray(start["anchor_rot"], float)
    wrist, overhead, priors = readings(row)
    return trk.update(wrist=wrist, overhead=overhead, priors=priors)


def _without(marker: int, wrist, overhead):
    """The readings with one sticker's taken out."""
    def rest(readings):
        return {m: p for m, p in readings.items() if m != marker}
    return ([dataclasses.replace(o, corners_px=rest(o.corners_px)) for o in wrist],
            dataclasses.replace(overhead, corners_base=rest(overhead.corners_base), curved_base=rest(overhead.curved_base)))


def source_misses(rows: list[dict], every: int = 1) -> list[dict]:
    """How far each overhead reader's stickers stood from where everything but that sticker put them.

    Each row is one sticker of one solve, its corners predicted by that solve made without it: `detector` and `curved`
    are the readers' mean miss (x, y, z in metres), None where one did not read it. The two are judged by one
    prediction, so the smaller spread is the better reader."""
    out = []
    for reference, row in list(solves(rows))[::every]:
        wrist, overhead, priors = readings(row)
        if overhead is None:
            continue
        for m in sorted(set(overhead.corners_base) | set(overhead.curved_base)):
            trk = tracker(reference)
            if m not in trk.active_marker_ids() or m not in trk.reference.overhead_bias:
                continue
            trk.set_seed_pose(np.asarray(row["seed"]["rot"], float), np.asarray(row["seed"]["trans"], float))
            trk._anchor_rot = np.asarray(row["seed"]["anchor_rot"], float)
            wrist_rest, overhead_rest = _without(m, wrist, overhead)
            warp = trk.update(wrist=wrist_rest, overhead=overhead_rest, priors=priors)
            if not warp.locked:
                continue
            at = trk.reference.corners_base[m] @ warp.rot.T + warp.trans + warp.warps_m[m] + trk.reference.overhead_bias[m]
            out.append({"t": row["t"], "marker": m, **{
                name: None if m not in read else _list(np.mean(read[m] - at, axis=0))
                for name, read in (("detector", overhead.corners_base), ("curved", overhead.curved_base))}})
    return out


def solves(rows: list[dict]):
    """Each `solve` row with the `reference` row it was solved against."""
    reference = None
    for row in rows:
        if row["kind"] == "reference":
            reference = row
        elif reference is not None:
            yield reference, row

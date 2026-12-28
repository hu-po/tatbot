"""How far each overhead reader's stickers stood from where the rest of the evidence put them, over finished draws.

The overhead reads a sticker twice, by the tag detector and by the curved-sticker model, and a constellation solve
weighs the two by `page.track.curved_weight` (ros/tatbot_bringup/config/stack.yaml). This makes each logged solve again
without one sticker at a time and measures both readings against where that solve puts it. The square of
the detector's spread over the model's is the most weight the model can earn: both read one picture and its depth, so
their errors are partly the same and the second reading is worth less than an independent one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ros/tatbot_session"))

from tatbot_session import constellation_record  # noqa: E402

READERS = ("detector", "curved")


def _spread(misses: list[list[float]]) -> dict:
    """The readings' count, median miss and per-axis spread about their own median (robust, in mm)."""
    if not misses:
        return {"readings": 0}
    mm = 1e3 * np.asarray(misses, float)
    spread = 1.4826 * np.median(np.abs(mm - np.median(mm, axis=0)), axis=0)
    return {"readings": len(mm), "median_mm": round(float(np.median(np.linalg.norm(mm, axis=1))), 2),
            "p95_mm": round(float(np.percentile(np.linalg.norm(mm, axis=1), 95)), 2),
            "sigma_mm": round(float(np.sqrt(np.mean(spread ** 2))), 2)}


def report(misses: list[dict]) -> dict:
    """Both readers on the stickers both read, where they can be compared, and the model on those it alone read."""
    both = [m for m in misses if m["detector"] and m["curved"]]
    out = {"both_read": {name: _spread([m[name] for m in both]) for name in READERS},
           "curved_alone": _spread([m["curved"] for m in misses if m["curved"] and not m["detector"]]),
           "detector_alone": _spread([m["detector"] for m in misses if m["detector"] and not m["curved"]])}
    detector, curved = (out["both_read"][name].get("sigma_mm") for name in READERS)
    if detector and curved:
        out["weight_at_most"] = round((detector / curved) ** 2, 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="ros-draw run copies holding track/constellation.jsonl")
    ap.add_argument("--solves", type=int, default=150, help="the most solves made again, spread over each run")
    ns = ap.parse_args()
    misses = []
    for run in ns.runs:
        rows = constellation_record.load(run / "track" / constellation_record.FILE)
        count = sum(row["kind"] == "solve" for row in rows)
        misses += constellation_record.source_misses(rows, every=max(1, -(-count // ns.solves)))
    print(json.dumps(report(misses), indent=2))


if __name__ == "__main__":
    main()

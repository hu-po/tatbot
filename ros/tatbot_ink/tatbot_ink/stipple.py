"""SMP / stipple follicle generator and per-dot dip scheduler (`tatbot-program` v2 `stipple` ops).

Pure numpy/Python; no ROS import.
"""
from __future__ import annotations

import math

import numpy as np


def poisson_disk_follicles(radius_m: float, spacing_m: float, *, seed: int = 7) -> list[list[float]]:
    """Generate a natural Poisson-disk follicle pattern inside a disk of `radius_m` with minimum `spacing_m`."""
    if radius_m <= 0 or spacing_m <= 0:
        raise ValueError("radius_m and spacing_m must be positive")
    rng = np.random.default_rng(seed)
    cell = spacing_m / math.sqrt(2.0)
    grid: dict[tuple[int, int], tuple[float, float]] = {}
    points: list[tuple[float, float]] = [(0.0, 0.0)]
    active = [0]
    grid[(0, 0)] = (0.0, 0.0)
    r2 = radius_m * radius_m
    s2 = spacing_m * spacing_m
    while active:
        idx = int(rng.integers(len(active)))
        px, py = points[active[idx]]
        found = False
        for _ in range(24):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            dist = float(rng.uniform(spacing_m, 2.0 * spacing_m))
            cx, cy = px + dist * math.cos(ang), py + dist * math.sin(ang)
            if cx * cx + cy * cy > r2:
                continue
            gx, gy = int(math.floor(cx / cell)), int(math.floor(cy / cell))
            if any((cx - qx) ** 2 + (cy - qy) ** 2 < s2
                   for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2)
                   if (qx := grid.get((gx + dx, gy + dy), (None, None))[0]) is not None
                   for qy in (grid[(gx + dx, gy + dy)][1],)):
                continue
            grid[(gx, gy)] = (cx, cy)
            active.append(len(points))
            points.append((cx, cy))
            found = True
            break
        if not found:
            active.pop(idx)
    return [[round(x, 6), round(y, 6)] for x, y in points]


def _order_nearest(dots: list[list[float]]) -> list[list[float]]:
    """Greedy nearest-neighbor ordering to minimize inter-follicle short-hop travel."""
    if len(dots) <= 2:
        return list(dots)
    remaining = [np.asarray(p, float) for p in dots]
    ordered = [remaining.pop(0)]
    while remaining:
        cur = ordered[-1]
        best = min(range(len(remaining)), key=lambda i: float(np.sum((remaining[i] - cur) ** 2)))
        ordered.append(remaining.pop(best))
    return [[round(float(p[0]), 6), round(float(p[1]), 6)] for p in ordered]


def schedule_stipple(
    dots_m: list[list[float]],
    *,
    resource_id: str,
    slot: str | None = None,
    dots_per_dip: int = 40,
    dwell_s: float = 0.06,
    hop_m: float = 0.003,
    generation_width_m: float = 0.0004,
    prefix: str = "smp",
) -> list[dict]:
    """Partition 2D follicle dots into ordered `dip` + batched `stipple` ops (per-dot dip budgeting)."""
    if dots_per_dip < 1:
        raise ValueError("dots_per_dip must be >= 1")
    if not dots_m:
        return []
    ordered = _order_nearest(dots_m)
    ops: list[dict] = []
    for batch_idx, start in enumerate(range(0, len(ordered), dots_per_dip), 1):
        batch = ordered[start:start + dots_per_dip]
        if slot is not None:
            reason = "initial" if batch_idx == 1 else "replenish"
            ops.append({"id": f"{prefix}-dip-{batch_idx:03d}", "op": "dip", "resource_id": resource_id, "slot": slot,
                        "reason": reason})
        ops.append({
            "id": f"{prefix}-stipple-{batch_idx:03d}",
            "op": "stipple",
            "resource_id": resource_id,
            "points_m": batch,
            "dwell_s": float(dwell_s),
            "hop_m": float(hop_m),
            "generation_width_m": float(generation_width_m),
        })
    return ops

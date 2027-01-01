"""The overhead D555 through the wrist D405 (tatbot_calib.overhead): a known registration recovered from simulated
targets and depth through the D555's own optics, from a start turned like the cube's (2.5 deg, 6 mm)."""
from __future__ import annotations

import numpy as np
from tatbot_calib import geometry, overhead

K = np.array([[645.7, 0.0, 647.3], [0.0, 644.8, 363.2], [0.0, 0.0, 1.0]])   # the D555's colour, 2026-10-18
DIST = np.array([-0.0527, 0.0570, -0.0008, -0.0001, -0.0179])
TRUE = np.array([[-0.0764, -0.8133, 0.5769, -0.0044], [-0.9701, -0.0731, -0.2314, 0.2606],
                 [0.2303, -0.5773, -0.7834, 0.6564], [0.0, 0.0, 0.0, 1.0]])   # the installed one, as the truth here
START = TRUE @ geometry.pose(np.r_[np.radians([1.5, -1.2, 1.5]), 0.004, -0.003, 0.003])
SQUARE = np.array([[-1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, -1.0, 0.0]])


def corners(centre, half):
    return np.asarray(centre, float) + half * SQUARE


def scene_and_clouds(world_from_base, rng):
    """The table (z 0.03), the palette's block at the station (to 0.08) and the holder's (to 0.05): the D555's points
    of it and the wrist's, by region."""
    def box(x0, x1, y0, y1, top, step=0.003):
        x, y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
        tops = np.c_[x.ravel(), y.ravel(), np.full(x.size, top)]
        return tops, np.tile([0.0, 0.0, 1.0], (len(tops), 1))

    parts = [box(0.15, 0.45, 0.0, 0.40, 0.03), box(0.26, 0.34, 0.26, 0.36, 0.08), box(0.25, 0.35, 0.05, 0.15, 0.05)]
    points = np.concatenate([p for p, _ in parts])
    normals = np.concatenate([n for _, n in parts])
    # the boxes' walls, so the depth sees across as well as up
    for x0, x1, y0, y1, top in ((0.26, 0.34, 0.26, 0.36, 0.08), (0.25, 0.35, 0.05, 0.15, 0.05)):
        z = np.linspace(0.031, top - 0.001, 12)
        for x in (x0, x1):
            y = np.linspace(y0, y1, 30)
            yy, zz = np.meshgrid(y, z)
            points = np.r_[points, np.c_[np.full(yy.size, x), yy.ravel(), zz.ravel()]]
            normals = np.r_[normals, np.tile([np.sign(x - (x0 + x1) / 2), 0.0, 0.0], (yy.size, 1))]
        for y in (y0, y1):
            x = np.linspace(x0, x1, 30)
            xx, zz = np.meshgrid(x, z)
            points = np.r_[points, np.c_[xx.ravel(), np.full(xx.size, y), zz.ravel()]]
            normals = np.r_[normals, np.tile([0.0, np.sign(y - (y0 + y1) / 2), 0.0], (xx.size, 1))]
    seen = points @ world_from_base[:3, :3].T + world_from_base[:3, 3]
    scene = overhead.Scene(seen, normals @ world_from_base[:3, :3].T, np.ones(len(seen), bool))
    near = {"station": np.linalg.norm(points[:, :2] - [0.30, 0.31], axis=1) < 0.08,
            "holder": np.linalg.norm(points[:, :2] - [0.30, 0.10], axis=1) < 0.08}
    clouds = [(region, points[rng.choice(np.flatnonzero(mask), 1500, replace=False)]
               + rng.normal(0.0, 0.0005, (1500, 3))) for region, mask in near.items()]
    return scene, clouds


def targets(world_from_base, rng, noise_px=0.3):
    """The palette tag at the station, 4 x 3 tile markers on the holder: their corners where the D555 sees them."""
    out = [overhead.Target("station", "palette tag", corners([0.30, 0.31, 0.081], 0.023), None)]
    for i, (x, y) in enumerate((x, y) for x in (0.27, 0.29, 0.31, 0.33) for y in (0.07, 0.10, 0.13)):
        out.append(overhead.Target("holder", f"tile {i}", corners([x, y, 0.051], 0.009), None, 0.8))
    for t in out:
        seen = t.base @ world_from_base[:3, :3].T + world_from_base[:3, 3]
        t.pixels = geometry.project(seen, K, DIST) + rng.normal(0.0, noise_px, (4, 2))
    return out


def turn_and_shift(a, b):
    return geometry.turn_deg(a, b), float(np.linalg.norm(a[:3, 3] - b[:3, 3]))


def test_a_registration_is_recovered_from_both_regions_tags_and_depth():
    rng = np.random.default_rng(0)
    scene, clouds = scene_and_clouds(TRUE, rng)
    fitted = overhead.fit(START, targets(TRUE, rng), clouds, scene, K, DIST)
    turn, shift = turn_and_shift(fitted, TRUE)
    assert turn < 0.05 and shift < 0.0005, (turn, shift)
    assert turn_and_shift(START, TRUE)[0] > 2.0

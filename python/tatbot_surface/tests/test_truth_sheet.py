"""Direct unit tests for tatbot_surface.truth_sheet.TruthSheet."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from tatbot_surface.gltf_surface import MODEL_ID, load_canonical_surface
from tatbot_surface.repo import repo_root
from tatbot_surface.truth_sheet import TruthSheet


def _reference_signed_distance(sheet: TruthSheet, points: np.ndarray) -> np.ndarray:
    """Brute-force exact reference using TruthSheet's own feature formulas across all features."""
    points = np.asarray(points, dtype=float)
    shape = points.shape[:-1]
    flat = (points.reshape(-1, 3) - sheet.origin) @ sheet.axes
    if not len(flat):
        return np.empty(shape, dtype=float)
    n_feat = len(sheet.centres)
    out = np.empty(len(flat), dtype=float)
    # Match cKDTree's distance-to-centre order so exact d2 ties break identically.
    for start in range(0, len(flat), 64):
        q = flat[start : start + 64]
        c_dist = np.linalg.norm(q[:, None, :] - sheet.centres[None, :, :], axis=2)
        order = np.argsort(c_dist, axis=1, kind="mergesort")
        best, sign = sheet._features(q, order[:, :n_feat])
        dist = np.sqrt(best)
        out[start : start + len(q)] = np.where(sign < -1e-12 * dist, -dist, dist)
    return out.reshape(shape)


def _cylinder_mesh(radius_m: float = 0.018, length_m: float = 0.10, sides: int = 48, rings: int = 10):
    theta = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    zs = np.linspace(0.0, length_m, rings + 1)
    verts = np.array([[radius_m * np.cos(t), radius_m * np.sin(t), z] for z in zs for t in theta])
    faces = []
    for r in range(rings):
        row, nxt = r * sides, (r + 1) * sides
        for s in range(sides):
            s1 = (s + 1) % sides
            faces.extend([[row + s, row + s1, nxt + s1], [row + s, nxt + s1, nxt + s]])
    return verts, np.asarray(faces, dtype=np.int64)


def _perturbed_mesh(verts: np.ndarray, faces: np.ndarray, *, amplitude_m: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    out = np.array(verts, dtype=float, copy=True)
    out += vn * rng.uniform(-amplitude_m, amplitude_m, size=(len(verts), 1))
    return out


def _padded_soma_shin(pad_m: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    bodies = repo_root() / "web" / "inkmap" / "public" / "bodies"
    surface = load_canonical_surface(bodies / f"{MODEL_ID}.glb")
    atlas = json.loads((bodies / f"{MODEL_ID}.regions.json").read_bytes())
    site = atlas["regions"]["shin:left"]
    code = 4 * atlas["sites"].index(site["site_id"]) + 1
    labels, eligible = np.asarray(atlas["faces"]), np.asarray(atlas["eligible_faces"])
    site_faces = surface.faces[np.flatnonzero((labels == code) & (eligible == 1))]
    anchors = surface.indexed_vertices[np.unique(site_faces)]
    verts = np.asarray(surface.indexed_vertices, dtype=float)
    near = np.zeros(len(verts), dtype=bool)
    used = np.unique(surface.faces)
    for chunk in np.array_split(used, max(1, len(used) // 4096)):
        d2 = ((verts[chunk, None, :] - anchors[None, :, :]) ** 2).sum(axis=2).min(axis=1)
        near[chunk] = d2 <= (pad_m + 1e-9) ** 2
    keep = np.flatnonzero(near[surface.faces].any(axis=1))
    return verts, surface.faces[keep]


def _query_samples(verts: np.ndarray, faces: np.ndarray, seed: int = 7, n_rand: int = 400) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tri = verts[faces]
    u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    fn = np.cross(u, v)
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    used_v = verts[np.unique(faces)]
    edge_mid = 0.5 * (tri[:, 0] + tri[:, 1])
    face_ctr = tri.mean(axis=1)
    n = min(80, len(face_ctr))
    idx = rng.integers(0, len(face_ctr), size=n_rand)
    return np.vstack([
        used_v[: min(80, len(used_v))],
        edge_mid[:n],
        face_ctr[:n],
        face_ctr[:n] + 0.001 * fn[:n],
        face_ctr[:n] - 0.001 * fn[:n],
        face_ctr[: min(16, len(face_ctr))] + 0.08 * fn[: min(16, len(face_ctr))],
        face_ctr[idx] + rng.normal(0.0, 0.008, size=(n_rand, 3)),
    ])


def test_truth_sheet_single_triangle_unused_vertices_and_empty_query():
    verts = np.array([[100.0, 100.0, 100.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]])
    sheet = TruthSheet(verts, np.array([[1, 2, 3]]))
    pts = np.array([[0.02, 0.02, 0.01], [0.02, 0.02, -0.01], [-0.01, 0.0, 0.0]])
    np.testing.assert_allclose(sheet.signed_distance(pts), [0.01, -0.01, 0.01], atol=1e-12)
    empty = sheet.signed_distance(np.empty((0, 3)))
    assert empty.shape == (0,) and empty.dtype == np.float64


def test_truth_sheet_unequal_facets_and_vanishing_vertex_normal():
    # One 1 m triangle beside a 60-triangle 0.1 mm cluster so k=16 misses the big facet.
    big = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    tiny_v, tiny_f = [], []
    for i in range(60):
        ox, oy = 0.01 + 2e-4 * (i % 10), 0.01 + 2e-4 * (i // 10)
        base = 3 + 3 * i
        tiny_v.extend([[ox, oy, 0.005], [ox + 1e-4, oy, 0.005], [ox, oy + 1e-4, 0.005]])
        tiny_f.append([base, base + 1, base + 2])
    sheet = TruthSheet(np.vstack([big, tiny_v]), np.vstack([[[0, 1, 2]], tiny_f]))
    assert sheet.signed_distance(np.array([[0.011, 0.011, -0.002]]))[0] == pytest.approx(-0.002, abs=1e-12)

    # Opposing normals at a shared vertex vanish; distance stays unsigned (+dist).
    v = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [-0.05, 0.0, 0.0], [0.0, -0.05, 0.0]])
    f = np.array([[0, 1, 2], [0, 3, 4], [0, 3, 2], [0, 1, 4]])
    pinwheel = TruthSheet(v, f)
    np.testing.assert_allclose(pinwheel.signed_distance(np.array([[0.0, 0.0, -0.01], [0.0, 0.0, 0.01]])), [0.01, 0.01])


def test_truth_sheet_degenerate_and_invalid_cell_size_rejected():
    verts = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
    with pytest.raises(ValueError, match="degenerate triangle"):
        TruthSheet(verts, np.array([[0, 1, 2]]))
    good = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]])
    for bad in (0.0, -0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cell_size_m"):
            TruthSheet(good, np.array([[0, 1, 2]]), cell_size_m=bad)


def test_truth_sheet_zero_ulp_parity_across_meshes():
    """Exact 0-ULP parity vs brute-force and k-doubling reference on diverse meshes."""
    shin_v, shin_f = _padded_soma_shin(pad_m=0.03)
    cyl_v, cyl_f = _cylinder_mesh(0.018, 0.10, sides=48, rings=10)
    noisy_v = _perturbed_mesh(cyl_v, cyl_f, amplitude_m=0.0005, seed=7)
    flat_v = np.array([[0.0, 0.0, 0.0], [0.10, 0.0, 0.0], [0.10, 0.06, 0.0], [0.0, 0.06, 0.0]])
    flat_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    big = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    tiny_v, tiny_f = [], []
    for i in range(60):
        ox, oy = 0.01 + 2e-4 * (i % 10), 0.01 + 2e-4 * (i // 10)
        base = 3 + 3 * i
        tiny_v.extend([[ox, oy, 0.005], [ox + 1e-4, oy, 0.005], [ox, oy + 1e-4, 0.005]])
        tiny_f.append([base, base + 1, base + 2])
    unequal_v, unequal_f = np.vstack([big, tiny_v]), np.vstack([[[0, 1, 2]], tiny_f])
    pin_v = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [-0.05, 0.0, 0.0], [0.0, -0.05, 0.0]])
    pin_f = np.array([[0, 1, 2], [0, 3, 4], [0, 3, 2], [0, 1, 4]], dtype=np.int64)

    cases = [
        ("shin_pad", shin_v, shin_f, _query_samples(shin_v, shin_f, seed=7, n_rand=350)),
        ("cyl_18mm", cyl_v, cyl_f, _query_samples(cyl_v, cyl_f, seed=8, n_rand=350)),
        ("noisy_cyl", noisy_v, cyl_f, _query_samples(noisy_v, cyl_f, seed=9, n_rand=350)),
        ("flat_crop", flat_v, flat_f, _query_samples(flat_v, flat_f, seed=10, n_rand=200)),
        ("unequal", unequal_v, unequal_f, _query_samples(unequal_v, unequal_f, seed=11, n_rand=200)),
        (
            "pinwheel",
            pin_v,
            pin_f,
            np.vstack([
                np.array([[0.0, 0.0, -0.01], [0.0, 0.0, 0.01], [0.02, 0.0, -0.01], [0.02, 0.0, 0.01]]),
                _query_samples(pin_v, pin_f, seed=12, n_rand=120),
            ]),
        ),
    ]
    for name, verts, faces, pts in cases:
        sheet = TruthSheet(verts, faces)
        got = sheet.signed_distance(pts)
        flat = (pts - sheet.origin) @ sheet.axes
        ref_kdtree = np.concatenate([sheet._nearest(flat[i : i + 1024]) for i in range(0, len(flat), 1024)])
        assert np.array_equal(got, ref_kdtree), f"{name}: diverged from _nearest reference"
        # Brute-force check on a deterministic slice covering vertices, edges, interiors and random points.
        probe = pts[:160]
        ref_brute = _reference_signed_distance(sheet, probe)
        assert np.array_equal(got[: len(probe)], ref_brute), f"{name}: diverged from brute-force reference"

    # Multi-dimensional shape preservation, rigid shallow-copy transform, and huge-span fallback.
    cyl_sheet = TruthSheet(cyl_v, cyl_f)
    grid_pts = _query_samples(cyl_v, cyl_f, seed=13, n_rand=100)[:48].reshape(4, 3, 4, 3)
    got_grid = cyl_sheet.signed_distance(grid_pts)
    assert got_grid.shape == (4, 3, 4)
    assert np.array_equal(got_grid.ravel(), cyl_sheet.signed_distance(grid_pts.reshape(-1, 3)))

    # Rigid shallow-copy transform pattern used by downstream executors (_transform_truth_sheet).
    ang = 0.7
    rot = np.array([[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    shift = np.array([0.12, -0.08, 0.05])
    moved = copy.copy(cyl_sheet)
    moved.origin = rot @ cyl_sheet.origin + shift
    moved.axes = rot @ cyl_sheet.axes
    moved_pts = grid_pts.reshape(-1, 3) @ rot.T + shift
    np.testing.assert_allclose(moved.signed_distance(moved_pts), got_grid.ravel(), atol=1e-14)

    # Huge-span query falls back safely without integer-key overflow and matches _nearest bit-for-bit.
    far_pts = np.array([[0.0, 0.0, 0.0], [1e5, 0.0, 0.0], [-1e5, 1e5, 0.0]])
    far_flat = (far_pts - cyl_sheet.origin) @ cyl_sheet.axes
    assert np.array_equal(cyl_sheet.signed_distance(far_pts), cyl_sheet._nearest(far_flat))


def test_truth_sheet_uses_aabb_culling_not_global_k_expansion(monkeypatch):
    """Padded shin queries use 1-NN upper bounds + per-feature AABB culling, never k>1 expansion."""
    shin_v, shin_f = _padded_soma_shin(pad_m=0.03)
    sheet = TruthSheet(shin_v, shin_f, cell_size_m=0.025)
    assert np.sqrt(sheet.radius2) > 0.020  # large circumradius variation on padded shin
    pts = _query_samples(shin_v, shin_f, seed=7, n_rand=300)

    ks_requested: list[int] = []
    real_tree = sheet.tree

    class _SpyTree:
        def query(self, x, k=1, *args, **kwargs):
            ks_requested.append(int(k))
            return real_tree.query(x, k, *args, **kwargs)

    monkeypatch.setattr(sheet, "tree", _SpyTree())
    got = sheet.signed_distance(pts)
    assert ks_requested == [1]
    assert np.all(np.isfinite(got))


def test_truth_sheet_subdivided_fine_mesh_mixed_standoff_parity_and_speed():
    """Dense subdivided meshes at mixed hover/lift standoffs stay 0-ULP exact and fast."""
    import time

    verts, faces = _cylinder_mesh(radius_m=0.035, length_m=0.12, sides=160, rings=120)
    assert len(faces) == 38400
    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    ctr = tri.mean(axis=1)
    rng = np.random.default_rng(7)
    idx = rng.integers(0, len(ctr), size=4000)
    standoffs = rng.choice([0.0, 0.001, 0.010, 0.025], size=(4000, 1), p=[0.05, 0.10, 0.70, 0.15])
    pts = ctr[idx] + fn[idx] * standoffs

    t0 = time.perf_counter()
    sheet = TruthSheet(verts, faces)
    got = sheet.signed_distance(pts)
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 5.0, f"38.4k-face TruthSheet build + 4k mixed-standoff query took {elapsed_s:.2f}s"

    flat = (pts[:400] - sheet.origin) @ sheet.axes
    ref = sheet._nearest(flat)
    assert np.array_equal(got[:400], ref)

    # Far-field query exercises leaf-pair batching and remains 0-ULP identical to _nearest.
    far = np.array([[0.0, 0.0, 1.0], [1.0, 0.05, 0.0], [-1.0, -0.05, 0.5]])
    far_flat = (far - sheet.origin) @ sheet.axes
    assert np.array_equal(sheet.signed_distance(far), sheet._nearest(far_flat))

from __future__ import annotations

import numpy as np
from tatbot_surface.smooth import LEVELS, SmoothSkin


def _ball(turns: int = 10, rings: int = 7, radius: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """A closed coarse ball, its edges about as long for its size as a forearm's."""
    polar, turn = np.pi * np.arange(1, rings) / rings, 2 * np.pi * np.arange(turns) / turns
    rows = [np.stack([np.sin(p) * np.cos(turn), np.sin(p) * np.sin(turn), np.full(turns, np.cos(p))], axis=1) for p in polar]
    a = np.arange((rings - 1) * turns).reshape(-1, turns)
    b = np.roll(a, -1, axis=1)
    top, end = a.size, a.size + 1
    faces = np.concatenate([np.stack([a[:-1], a[1:], b[1:]], -1).reshape(-1, 3), np.stack([a[:-1], b[1:], b[:-1]], -1).reshape(-1, 3),
                            np.stack([np.full(turns, top), a[0], b[0]], -1), np.stack([np.full(turns, end), b[-1], a[-1]], -1)])
    return radius * np.vstack([*rows, [0, 0, 1], [0, 0, -1]]), faces


def test_the_smooth_skin_keeps_every_recorded_vertex_and_is_rounder_than_its_triangles():
    verts, faces = _ball()
    skin = SmoothSkin(verts, faces)
    assert len(skin.faces) == len(faces) * 4**LEVELS
    np.testing.assert_allclose(skin.verts[:len(verts)], verts, atol=1e-12)
    middle = lambda v, f: np.linalg.norm(v[f].mean(axis=1), axis=1)  # noqa: E731
    flat, smooth = 0.05 - middle(verts, faces), 0.05 - middle(skin.verts, skin.faces)
    assert np.abs(smooth).max() < flat.max() / 3
    np.testing.assert_allclose(skin.field(verts[:, 2])[:len(verts)], verts[:, 2])


def test_what_lies_on_the_triangles_lies_on_the_smooth_skin_at_its_own_height_without_sliding():
    verts, faces = _ball()
    skin = SmoothSkin(verts, faces)
    rng = np.random.default_rng(3)
    tri = verts[faces[rng.integers(len(faces), size=400)]]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    points = np.einsum("nc,ncj->nj", rng.dirichlet(np.full(3, 5.0), 400), tri) + 2e-5 * normal
    np.testing.assert_allclose(skin.height(points), 2e-5, atol=1e-9)
    laid, up = skin.lay(points, skin.height(points))
    near = skin.verts[skin.faces]
    planes = np.cross(near[:, 1] - near[:, 0], near[:, 2] - near[:, 0])
    planes /= np.linalg.norm(planes, axis=1, keepdims=True)
    feet = laid - 2e-5 * up
    off = np.einsum("fj,nfj->nf", planes, feet[:, None] - near[None, :, 0])
    assert np.abs(off).min(axis=1).max() < 1e-9
    moved = laid - points
    along = np.linalg.norm(moved - np.einsum("nj,nj->n", moved, up)[:, None] * up, axis=1)
    assert np.linalg.norm(moved, axis=1).max() > 1e-3 and along.max() < 4e-4


def test_the_rim_of_an_open_patch_stays_where_it_is():
    grid = np.stack(np.meshgrid(np.arange(4.0), np.arange(4.0), indexing="ij"), -1).reshape(-1, 2)
    verts = np.c_[grid, 0.1 * grid[:, 0] ** 2]
    a = np.arange(16).reshape(4, 4)
    faces = np.concatenate([np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:]], -1).reshape(-1, 3),
                            np.stack([a[:-1, :-1], a[1:, 1:], a[:-1, 1:]], -1).reshape(-1, 3)])
    skin = SmoothSkin(verts, faces)
    rim = np.isclose(skin.verts[:, 0], 0) | np.isclose(skin.verts[:, 0], 3)
    x = skin.verts[rim]
    assert rim.sum() == 2 * (3 * 2**LEVELS + 1)
    np.testing.assert_allclose(x[:, 2], 0.1 * x[:, 0] ** 2, atol=1e-9)

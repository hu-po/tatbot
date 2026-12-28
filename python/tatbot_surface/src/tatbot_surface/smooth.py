"""The curved skin a body's flat triangles stand for.

The canonical mesh has edges of up to 60 mm, so a limb drawn as it is has a polygon's outline and a streak along
every edge. Loop subdivision gives the smooth surface that passes through every vertex, and ``SmoothSkin`` moves what
lies on the flat triangles (ink, stickers) onto it. For drawing only: records and contacts keep the triangles."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, diags, identity, vstack
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

LEVELS = 2   # each halves the edges


def _nearest(tree: cKDTree, verts: np.ndarray, faces: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The triangle of a mesh nearest to each point, and the point's share of its corners. ``tree`` holds the
    triangles' centres."""
    tri = faces[tree.query(points, k=min(8, len(faces)))[1].reshape(len(points), -1)]
    a, b, c = np.moveaxis(verts[tri], 2, 0)
    u, v, w = b - a, c - a, points[:, None] - a
    uu, uv, vv = (np.einsum("nkj,nkj->nk", p, q) for p, q in ((u, u), (u, v), (v, v)))
    wu, wv = (np.einsum("nkj,nkj->nk", w, q) for q in (u, v))
    area = np.maximum(uu * vv - uv * uv, 1e-30)
    s, t = (vv * wu - uv * wv) / area, (uu * wv - uv * wu) / area
    share = np.clip(np.stack([1 - s - t, s, t], axis=-1), 0.0, None)   # onto the triangle where it lies outside
    share /= share.sum(axis=-1, keepdims=True)
    gap = np.linalg.norm(np.einsum("nkc,nkcj->nkj", share, verts[tri]) - points[:, None], axis=-1)
    best = np.arange(len(points)), gap.argmin(axis=1)
    return tri[best], share[best]


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-15)


def _face_normals(verts: np.ndarray, tri: np.ndarray) -> np.ndarray:
    a, b, c = np.moveaxis(verts[tri], 1, 0)
    return _unit(np.cross(b - a, c - a))


def halved(faces: np.ndarray, count: int) -> tuple:
    """Every edge of a mesh of ``count`` vertices cut in two: what each vertex of the finer mesh takes from the old
    ones, and its faces."""
    edges, edge_of = _edges(faces)
    n = np.arange(len(edges))
    ends = coo_matrix((np.full(2 * len(edges), 0.5), (np.r_[n, n], edges.T.ravel())), shape=(len(edges), count))
    ab, bc, ca = (count + edge_of).reshape(3, -1)
    a, b, c = faces.T
    split = np.stack([a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca], axis=1).reshape(-1, 3)
    return vstack([identity(count), ends]).tocsr(), split


def _edges(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges, edge_of = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True)
    return edges, edge_of.reshape(-1)


def _loop(faces: np.ndarray, spread) -> tuple:
    """Loop's rules on a mesh whose edges ``spread`` halves: the smooth place of each finer vertex, and where
    endless steps would take each old one. The rim of an open mesh stays where it is."""
    edges, edge_of = _edges(faces)
    count = spread.shape[1]
    across = coo_matrix((np.ones(len(edge_of)), (edge_of, np.roll(faces, 1, axis=1).T.ravel())),
                        shape=(len(edges), count)).tocsr()
    inside = np.bincount(edge_of) == 2
    middles = diags(np.where(inside, 3 / 4, 1.0)) @ spread[count:] + diags(np.where(inside, 1 / 8, 0.0)) @ across
    ring = coo_matrix((np.ones(2 * len(edges)), (edges.T.ravel(), edges[:, ::-1].T.ravel())), shape=(count, count)).tocsr()
    valence = np.maximum(np.asarray(ring.sum(axis=1)).ravel(), 1)
    beta = (5 / 8 - (3 / 8 + np.cos(2 * np.pi / valence) / 4) ** 2) / valence
    beta[np.unique(edges[~inside])] = 0.0

    def eased(share: np.ndarray):
        return diags(1 - valence * share) + diags(share) @ ring

    return vstack([eased(beta), middles]).tocsr(), eased(beta / (3 / 8 + valence * beta))


class SmoothSkin:
    """A body's ``verts`` and ``faces`` drawn as a curved surface: the finer mesh, and what it does to anything
    given on the recorded one."""

    def __init__(self, verts: np.ndarray, faces: np.ndarray):
        verts, self.faces = np.asarray(verts, float), np.asarray(faces, np.int64)
        self._spread, smooth = identity(len(verts), format="csr"), None
        for _ in range(LEVELS):
            spread, split = halved(self.faces, self._spread.shape[0])
            step, limit = _loop(self.faces, spread)
            if smooth is None:   # the control points whose smooth surface passes through the recorded vertices
                smooth = spsolve(limit.tocsc(), verts)
            smooth, self._spread, self.faces = step @ smooth, spread @ self._spread, split
        self.verts = _loop(self.faces, halved(self.faces, len(smooth))[0])[1] @ smooth
        self._flat = self._spread @ verts
        corners = np.cross(self.verts[self.faces[:, 1]] - self.verts[self.faces[:, 0]],
                           self.verts[self.faces[:, 2]] - self.verts[self.faces[:, 0]])
        self._normals = _unit(np.stack([np.bincount(self.faces.ravel(), np.repeat(corners[:, k], 3), len(self.verts))
                                        for k in range(3)], axis=1))
        self._flat_tree, self._tree = (cKDTree(at[self.faces].mean(axis=1)) for at in (self._flat, self.verts))

    def field(self, values: np.ndarray) -> np.ndarray:
        """Per-vertex ``values`` of the recorded mesh on the finer one."""
        return (self._spread @ values).astype(values.dtype)

    def _foot(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        face, share = _nearest(self._flat_tree, self._flat, self.faces, points)
        return face, share, np.einsum("nc,ncj->nj", share, self._flat[face])

    def height(self, points: np.ndarray) -> np.ndarray:
        """How far ``points`` (in the body's frame) stand off the recorded triangles."""
        face, _, foot = self._foot(points)
        return np.einsum("nj,nj->n", points - foot, _face_normals(self._flat, face))

    def lay(self, points: np.ndarray, height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``points`` by the recorded triangles, moved straight out or in to stand ``height`` off the drawn skin,
        and that skin's normal at each."""
        face, share, foot = self._foot(points)
        out = _unit(np.einsum("nc,ncj->nj", share, self._normals[face]))
        moved = np.einsum("nc,ncj->nj", share, (self.verts - self._flat)[face])
        over = foot + np.einsum("nj,nj->n", moved, out)[:, None] * out
        face, share = _nearest(self._tree, self.verts, self.faces, over)
        normals = _face_normals(self.verts, face)
        return np.einsum("nc,ncj->nj", share, self.verts[face]) + height[:, None] * normals, normals

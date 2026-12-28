"""Signed Euclidean distances to a finite, oriented triangle sheet, in metres."""

import math

import numpy as np
from scipy.spatial import cKDTree

_DEFAULT_CELL_SIZE_M = 0.025
_BVH_LEAF_SIZE = 8
_BVH_BRANCH = 4
_QUERY_CHUNK = 1024
_LEAF_PAIR_BUDGET = 262144


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _split_xyz(arr):
    return (
        np.ascontiguousarray(arr[:, 0]),
        np.ascontiguousarray(arr[:, 1]),
        np.ascontiguousarray(arr[:, 2]),
    )


def _unique_edges(faces, n_vertices):
    """Return sorted unique undirected vertex-index pairs and per-half-edge inverse indices."""
    e0 = faces.ravel()
    e1 = faces[:, [1, 2, 0]].ravel()
    lo = np.minimum(e0, e1)
    hi = np.maximum(e0, e1)
    if n_vertices < (1 << 31):
        stride = int(n_vertices)
        keys = lo.astype(np.int64) * stride + hi.astype(np.int64)
        uniq, inverse = np.unique(keys, return_inverse=True)
        edge_ids = np.column_stack((uniq // stride, uniq % stride))
        return edge_ids, inverse
    pairs = np.column_stack((lo, hi))
    edge_ids, inverse = np.unique(pairs, axis=0, return_inverse=True)
    return edge_ids, inverse.ravel()


def _morton3d(pts):
    """30-bit Z-order Morton codes (10 bits per axis) for spatial face ordering."""
    lo = pts.min(axis=0)
    span = np.maximum(pts.max(axis=0) - lo, 1e-12)
    q = np.clip((pts - lo) / span * 1023.0, 0.0, 1023.0).astype(np.uint32)

    def _expand(v):
        v = (v | (v << 16)) & np.uint32(0x030000FF)
        v = (v | (v << 8)) & np.uint32(0x0300F00F)
        v = (v | (v << 4)) & np.uint32(0x030C30C3)
        v = (v | (v << 2)) & np.uint32(0x09249249)
        return v

    return _expand(q[:, 0]) | (_expand(q[:, 1]) << np.uint32(1)) | (_expand(q[:, 2]) << np.uint32(2))


def _build_bvh_levels(f_lo, f_hi, leaf_size=_BVH_LEAF_SIZE, branch=_BVH_BRANCH):
    """Build a bottom-up k-ary AABB hierarchy over Morton-ordered face leaves."""
    nf = len(f_lo)
    n_leaves = (nf + leaf_size - 1) // leaf_size
    leaf_lo = np.empty((n_leaves, 3), dtype=float)
    leaf_hi = np.empty((n_leaves, 3), dtype=float)
    full = (nf // leaf_size) * leaf_size
    if full > 0:
        n_full = full // leaf_size
        leaf_lo[:n_full] = f_lo[:full].reshape(n_full, leaf_size, 3).min(axis=1)
        leaf_hi[:n_full] = f_hi[:full].reshape(n_full, leaf_size, 3).max(axis=1)
    if full < nf:
        leaf_lo[-1] = f_lo[full:].min(axis=0)
        leaf_hi[-1] = f_hi[full:].max(axis=0)

    levels = [(*_split_xyz(leaf_lo), *_split_xyz(leaf_hi), len(leaf_lo))]
    cur_lo, cur_hi = leaf_lo, leaf_hi
    while len(cur_lo) > branch:
        n_cur = len(cur_lo)
        n_par = (n_cur + branch - 1) // branch
        pad = n_par * branch - n_cur
        if pad:
            cur_lo = np.vstack([cur_lo, np.broadcast_to(cur_lo[-1], (pad, 3))])
            cur_hi = np.vstack([cur_hi, np.broadcast_to(cur_hi[-1], (pad, 3))])
        cur_lo = cur_lo.reshape(n_par, branch, 3).min(axis=1)
        cur_hi = cur_hi.reshape(n_par, branch, 3).max(axis=1)
        levels.append((*_split_xyz(cur_lo), *_split_xyz(cur_hi), len(cur_lo)))
    return tuple(levels[::-1])


def _prune_aabb_1d(q0, q1, q2, qi, ni, lo0, lo1, lo2, hi0, hi1, hi2, lim):
    """Exact axis-by-axis point-to-AABB squared-distance filter without (N, 3) copies."""
    x0 = q0[qi]
    d = np.maximum(0.0, np.maximum(lo0[ni] - x0, x0 - hi0[ni]))
    d2 = d * d
    keep = d2 <= lim[qi]
    if not np.all(keep):
        qi, ni, d2 = qi[keep], ni[keep], d2[keep]
    if not len(qi):
        return qi, ni
    x1 = q1[qi]
    d = np.maximum(0.0, np.maximum(lo1[ni] - x1, x1 - hi1[ni]))
    d2 += d * d
    keep = d2 <= lim[qi]
    if not np.all(keep):
        qi, ni, d2 = qi[keep], ni[keep], d2[keep]
    if not len(qi):
        return qi, ni
    x2 = q2[qi]
    d = np.maximum(0.0, np.maximum(lo2[ni] - x2, x2 - hi2[ni]))
    d2 += d * d
    keep = d2 <= lim[qi]
    return qi[keep], ni[keep]


def _scatter_min(qi, d2, c2, sgn, best_d2, best_c2, best_sign):
    """Update per-query best (d2, c2, sign) breaking exact d2 ties by feature-centre distance c2."""
    if not len(qi):
        return
    if len(qi) == 1 or not np.any(qi[1:] == qi[:-1]):
        wq, wd2, wc2, ws = qi, d2, c2, sgn
    else:
        ord_idx = np.lexsort((c2, d2, qi))
        qi_s = qi[ord_idx]
        first = np.empty(len(qi_s), dtype=bool)
        first[0] = True
        first[1:] = qi_s[1:] != qi_s[:-1]
        win = ord_idx[first]
        wq, wd2, wc2, ws = qi[win], d2[win], c2[win], sgn[win]
    better = (wd2 < best_d2[wq]) | ((wd2 == best_d2[wq]) & (wc2 < best_c2[wq]))
    if np.any(better):
        wq = wq[better]
        best_d2[wq] = wd2[better]
        best_c2[wq] = wc2[better]
        best_sign[wq] = ws[better]


def _sheet_frame(vertices, faces):
    """Drop vertices no face uses, and express the rest in the sheet's principal frame."""
    used, remapped = np.unique(faces, return_inverse=True)
    vertices = np.asarray(vertices, float)[used]
    faces = remapped.reshape(np.shape(faces))
    origin = vertices.mean(axis=0)
    axes = np.linalg.eigh(np.cov(vertices.T))[1]
    return origin, axes, (vertices - origin) @ axes, faces


def _unit_or_zero(vectors):
    """Unit rows. A cancelled sum, from opposing faces on one edge or vertex, stays zero."""
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.where(norm > 0, vectors / np.where(norm > 0, norm, 1.0), 0.0)


def _face_geometry(vertices, faces, axes):
    """Per-face edge vectors, their cross product's length, and the outward unit normal.

    ``det(axes)`` flips that normal when the principal frame is a reflection, which reflects the winding.
    """
    tri = vertices[faces]
    u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    cross = np.cross(u, v)
    area2 = np.linalg.norm(cross, axis=1)
    if np.any(area2 == 0):
        raise ValueError("degenerate triangle in truth skin")
    normal = cross / area2[:, None] * np.linalg.det(axes)
    return tri, u, v, cross, area2, normal


def _edge_and_vertex_normals(vertices, faces, tri, normal):
    """Unit edge normals (mean of the incident faces) and angle-weighted vertex normals."""
    sides = tri[:, [1, 2, 0]] - tri
    edge_ids, inverse = _unique_edges(faces, len(vertices))
    edge_normal = np.zeros((len(edge_ids), 3))
    np.add.at(edge_normal, inverse, np.repeat(normal, 3, axis=0))
    vertex_normal = np.zeros_like(vertices)
    prev = -sides[:, [2, 0, 1]]
    angles = np.arctan2(np.linalg.norm(np.cross(sides, prev), axis=-1), _dot(sides, prev))
    np.add.at(vertex_normal, faces.ravel(), (angles[..., None] * normal[:, None]).reshape(-1, 3))
    return edge_ids, inverse, _unit_or_zero(edge_normal), _unit_or_zero(vertex_normal)


class TruthSheet:
    """Index the interiors, edges and vertices of a truth sheet for exact closest-feature queries.

    Faces are ordered along a 3D Morton curve into a 4-ary AABB hierarchy in the sheet's
    principal frame. Queries take an exact per-point upper bound from 1-NN to ``self.tree``
    (tightened by the 1-NN feature when interior), prune subtrees and candidate faces by
    exact Euclidean point-to-AABB distance, and evaluate surviving face interiors, edges and
    vertices with exact Pythagoras culling, feature formulas and centre-distance tie-breaking.
    """

    def __init__(self, vertices, faces, *, cell_size_m=_DEFAULT_CELL_SIZE_M):
        cell_size = float(cell_size_m)
        if not math.isfinite(cell_size) or cell_size <= 0.0:
            raise ValueError("cell_size_m must be finite and positive")
        self.origin, self.axes, vertices, faces = _sheet_frame(vertices, faces)
        tri, u, v, cross, area2, normal = _face_geometry(vertices, faces, self.axes)
        edge_ids, inverse, edge_normal, vertex_normal = _edge_and_vertex_normals(vertices, faces, tri, normal)
        centres = tri.mean(axis=1)
        edges = vertices[edge_ids]
        self.centres = np.concatenate([vertices, edges.mean(axis=1), centres])
        self.tree = cKDTree(self.centres, leafsize=64)
        self.n_vertices = len(vertices)
        self.face_start = len(vertices) + len(edges)
        self.normals = np.concatenate([vertex_normal, edge_normal, normal])
        self.edge_vec = edges[:, 1] - edges[:, 0]
        self.edge_len2 = _dot(self.edge_vec, self.edge_vec)
        self.corner = tri[:, 0]
        self.du = np.cross(v, cross) / area2[:, None] ** 2
        self.dv = np.cross(cross, u) / area2[:, None] ** 2
        f_r2 = _dot(tri - centres[:, None], tri - centres[:, None]).max(axis=1)
        self.radius2 = max(float(self.edge_len2.max()) / 4.0, float(f_r2.max()))
        self._cell_size_m = cell_size
        self._v_pts = self.centres[: self.n_vertices]
        self._v_nrm = self.normals[: self.n_vertices]
        self._e_ctr = self.centres[self.n_vertices : self.face_start]
        self._e_nrm = self.normals[self.n_vertices : self.face_start]
        self._e_r2 = self.edge_len2 * 0.25
        self._f_ctr = self.centres[self.face_start :]
        self._f_nrm = self.normals[self.face_start :]
        self._init_bvh(faces, inverse.reshape(-1, 3), tri, f_r2)

    def _init_bvh(self, faces, face_edges, tri, f_r2):
        f_lo, f_hi = tri.min(axis=1), tri.max(axis=1)
        order = np.argsort(_morton3d(self._f_ctr), kind="mergesort")
        f_lo_ord = f_lo[order]
        f_hi_ord = f_hi[order]
        self._bvh_nf = len(faces)
        self._bvh_faces = faces[order]
        self._bvh_f_edges = face_edges[order]
        self._bvh_f_lo_xyz = _split_xyz(f_lo_ord)
        self._bvh_f_hi_xyz = _split_xyz(f_hi_ord)
        self._bvh_f_corner = self.corner[order]
        self._bvh_f_du = self.du[order]
        self._bvh_f_dv = self.dv[order]
        self._bvh_f_ctr = self._f_ctr[order]
        self._bvh_f_nrm = self._f_nrm[order]
        self._bvh_f_r2 = f_r2[order]
        self._bvh_f_r = np.sqrt(self._bvh_f_r2)
        self._bvh_levels = _build_bvh_levels(f_lo_ord, f_hi_ord)

    def _features(self, query, index):
        """Squared distances and outward signs. A projection beyond a feature belongs to its boundary."""
        delta = query[:, None] - self.centres[index]
        signed = _dot(delta, self.normals[index])
        dist2 = _dot(delta, delta)
        i, j = np.nonzero((index >= self.n_vertices) & (index < self.face_start))
        edges = index[i, j] - self.n_vertices
        along = _dot(delta[i, j], self.edge_vec[edges]) / self.edge_len2[edges]
        residual = delta[i, j] - along[:, None] * self.edge_vec[edges]
        dist2[i, j] = np.where(abs(along) <= 0.5, _dot(residual, residual), np.inf)
        i, j = np.nonzero(index >= self.face_start)
        faces = index[i, j] - self.face_start
        relative = query[i] - self.corner[faces]
        u = _dot(relative, self.du[faces])
        v = _dot(relative, self.dv[faces])
        dist2[i, j] = np.where((u >= 0) & (v >= 0) & (u + v <= 1), signed[i, j] ** 2, np.inf)
        best = dist2.argmin(axis=1)
        rows = np.arange(len(best))
        return dist2[rows, best], signed[rows, best]

    def _nearest(self, query):
        pending = np.arange(len(query))
        result = np.empty(len(query))
        k = min(16, len(self.centres))
        while len(pending):
            unresolved = []
            # A mesh with very unequal facets can require many neighbours.
            # Bound the feature-pair arrays as the search expands.
            packet = max(1, 16384 // k)
            for start in range(0, len(pending), packet):
                rows = pending[start : start + packet]
                distances, index = self.tree.query(query[rows], k=k)
                best, sign = self._features(query[rows], index)
                # The projection is perpendicular to its winning feature.
                # Pythagoras bounds that feature centre's squared distance by d² + r².
                done = (distances[:, -1] ** 2 > best + self.radius2) | (k == len(self.centres))
                dist = np.sqrt(best[done])
                result[rows[done]] = np.where(sign[done] < -1e-12 * dist, -dist, dist)
                unresolved.append(rows[~done])
            pending = np.concatenate(unresolved)
            k = min(2 * k, len(self.centres))
        return result

    def _tighten_seed(self, flat, c_dist, c_idx):
        """Tighten 1-NN centre distance upper bounds using the 1-NN feature's interior projection."""
        r_ub = np.array(c_dist, dtype=float, copy=True)
        is_f = c_idx >= self.face_start
        if np.any(is_f):
            qi = np.flatnonzero(is_f)
            fi = c_idx[qi] - self.face_start
            rel = flat[qi] - self.corner[fi]
            u = _dot(rel, self.du[fi])
            v = _dot(rel, self.dv[fi])
            ok = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
            if np.any(ok):
                qok, fok = qi[ok], fi[ok]
                d_f = np.abs(_dot(flat[qok] - self._f_ctr[fok], self._f_nrm[fok]))
                r_ub[qok] = np.minimum(r_ub[qok], d_f)
        is_e = (c_idx >= self.n_vertices) & (c_idx < self.face_start)
        if np.any(is_e):
            qi = np.flatnonzero(is_e)
            ei = c_idx[qi] - self.n_vertices
            delta = flat[qi] - self._e_ctr[ei]
            along = _dot(delta, self.edge_vec[ei]) / self.edge_len2[ei]
            ok = np.abs(along) <= 0.5
            if np.any(ok):
                qok, eok = qi[ok], ei[ok]
                res = delta[ok] - along[ok, None] * self.edge_vec[eok]
                r_ub[qok] = np.minimum(r_ub[qok], np.sqrt(_dot(res, res)))
        return r_ub

    def _chunk_entry_level(self, p_lo, p_hi, max_prune_d2):
        """Descend top BVH levels once for the whole chunk box while branching stays pruned."""
        n_lvls = len(self._bvh_levels)
        nodes = np.arange(self._bvh_levels[0][6], dtype=np.int32)
        child_offs = np.arange(_BVH_BRANCH, dtype=np.int32)[None, :]
        best_lvl, best_nodes = 0, nodes
        for lvl, (lo0, lo1, lo2, hi0, hi1, hi2, _) in enumerate(self._bvh_levels):
            d0 = np.maximum(0.0, np.maximum(lo0[nodes] - p_hi[0], p_lo[0] - hi0[nodes]))
            d1 = np.maximum(0.0, np.maximum(lo1[nodes] - p_hi[1], p_lo[1] - hi1[nodes]))
            d2 = np.maximum(0.0, np.maximum(lo2[nodes] - p_hi[2], p_lo[2] - hi2[nodes]))
            nodes = nodes[d0 * d0 + d1 * d1 + d2 * d2 <= max_prune_d2]
            if lvl > 0 and len(nodes) > max(len(best_nodes), _BVH_BRANCH):
                return best_lvl, best_nodes
            best_lvl, best_nodes = lvl, nodes
            if not len(nodes) or lvl + 1 == n_lvls:
                return best_lvl, best_nodes
            n_next = self._bvh_levels[lvl + 1][6]
            children = (nodes[:, None] * _BVH_BRANCH + child_offs).ravel()
            nodes = children[children < n_next]
        return best_lvl, best_nodes

    def _traverse_leaves(self, flat, q0, q1, q2, prune_d2):
        """Traverse the 4-ary AABB BVH and return surviving (query_idx, leaf_idx) pairs."""
        n_q = len(q0)
        start_lvl, start_nodes = self._chunk_entry_level(flat.min(axis=0), flat.max(axis=0), float(prune_d2.max()))
        if not len(start_nodes):
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        q_idx = np.repeat(np.arange(n_q, dtype=np.int32), len(start_nodes))
        n_idx = np.tile(start_nodes, n_q)
        n_lvls = len(self._bvh_levels)
        child_offs = np.arange(_BVH_BRANCH, dtype=np.int32)[None, :]
        for lvl in range(start_lvl, n_lvls):
            lo0, lo1, lo2, hi0, hi1, hi2, _ = self._bvh_levels[lvl]
            q_idx, n_idx = _prune_aabb_1d(q0, q1, q2, q_idx, n_idx, lo0, lo1, lo2, hi0, hi1, hi2, prune_d2)
            if lvl + 1 < n_lvls and len(q_idx):
                n_next = self._bvh_levels[lvl + 1][6]
                base = n_idx[:, None] * _BVH_BRANCH + child_offs
                q_idx = np.repeat(q_idx, _BVH_BRANCH)
                n_idx = base.ravel()
                valid = n_idx < n_next
                q_idx, n_idx = q_idx[valid], n_idx[valid]
        return q_idx, n_idx

    def _eval_face_batch(self, flat, fq, ff, r_ub, prune_d2, scale, best_d2, best_c2, best_sign):
        """Evaluate face interiors, edges and vertices for a batch of surviving (query, face) pairs."""
        if not len(fq):
            return
        diff_f = flat[fq] - self._bvh_f_ctr[ff]
        fc2 = _dot(diff_f, diff_f)
        fp_keep = fc2 <= prune_d2[fq] + self._bvh_f_r2[ff] + 1e-11 * np.maximum(1.0, self._bvh_f_r2[ff])
        if np.any(fp_keep):
            fq_i, ff_i, diff_i, fc2_i = fq[fp_keep], ff[fp_keep], diff_f[fp_keep], fc2[fp_keep]
            rel = flat[fq_i] - self._bvh_f_corner[ff_i]
            u = _dot(rel, self._bvh_f_du[ff_i])
            v = _dot(rel, self._bvh_f_dv[ff_i])
            f_ok = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
            if np.any(f_ok):
                sgn = _dot(diff_i[f_ok], self._bvh_f_nrm[ff_i[f_ok]])
                _scatter_min(fq_i[f_ok], sgn * sgn, fc2_i[f_ok], sgn, best_d2, best_c2, best_sign)

        r_cur = np.minimum(r_ub, np.sqrt(best_d2))
        cur_r = r_cur + 1e-11 * np.maximum(1.0, np.maximum(r_cur, scale))
        cur_ub = cur_r * cur_r
        sph_keep = fc2 <= (cur_r[fq] + self._bvh_f_r[ff]) ** 2
        fq, ff = fq[sph_keep], ff[sph_keep]
        if not len(fq):
            return

        eq = np.repeat(fq, 3)
        ee = self._bvh_f_edges[ff].ravel()
        delta_e = flat[eq] - self._e_ctr[ee]
        ec2 = _dot(delta_e, delta_e)
        ek = ec2 <= cur_ub[eq] + self._e_r2[ee] + 1e-11 * np.maximum(1.0, self._e_r2[ee])
        if np.any(ek):
            eq, ee, delta_e, ec2 = eq[ek], ee[ek], delta_e[ek], ec2[ek]
            evec = self.edge_vec[ee]
            along = _dot(delta_e, evec) / self.edge_len2[ee]
            e_ok = np.abs(along) <= 0.5
            if np.any(e_ok):
                res = delta_e[e_ok] - along[e_ok, None] * evec[e_ok]
                _scatter_min(
                    eq[e_ok], _dot(res, res), ec2[e_ok], _dot(delta_e[e_ok], self._e_nrm[ee[e_ok]]),
                    best_d2, best_c2, best_sign,
                )

        r_cur = np.minimum(r_ub, np.sqrt(best_d2))
        cur_ub = (r_cur + 1e-11 * np.maximum(1.0, np.maximum(r_cur, scale))) ** 2
        vq = np.repeat(fq, 3)
        vv = self._bvh_faces[ff].ravel()
        delta_v = flat[vq] - self._v_pts[vv]
        vd2 = _dot(delta_v, delta_v)
        vk = vd2 <= cur_ub[vq]
        if np.any(vk):
            _scatter_min(
                vq[vk], vd2[vk], vd2[vk], _dot(delta_v[vk], self._v_nrm[vv[vk]]),
                best_d2, best_c2, best_sign,
            )

    def _eval_chunk(self, flat, c_dist, c_idx, scale):
        n_q = len(flat)
        r_ub = self._tighten_seed(flat, c_dist, c_idx)
        eps_r = 1e-11 * np.maximum(1.0, np.maximum(r_ub, scale))
        prune_d2 = (r_ub + eps_r) ** 2

        q0, q1, q2 = _split_xyz(flat)
        q_idx, n_idx = self._traverse_leaves(flat, q0, q1, q2, prune_d2)
        best_d2 = np.full(n_q, np.inf)
        best_c2 = np.full(n_q, np.inf)
        best_sign = np.zeros(n_q)

        lo0, lo1, lo2 = self._bvh_f_lo_xyz
        hi0, hi1, hi2 = self._bvh_f_hi_xyz
        leaf_offs = np.arange(_BVH_LEAF_SIZE, dtype=np.int32)[None, :]
        step = max(1, _LEAF_PAIR_BUDGET // _BVH_LEAF_SIZE)
        for start in range(0, len(q_idx), step):
            ql = q_idx[start : start + step]
            nl = n_idx[start : start + step]
            fq = np.repeat(ql, _BVH_LEAF_SIZE)
            ff = (nl[:, None] * _BVH_LEAF_SIZE + leaf_offs).ravel()
            valid = ff < self._bvh_nf
            fq, ff = fq[valid], ff[valid]
            fq, ff = _prune_aabb_1d(q0, q1, q2, fq, ff, lo0, lo1, lo2, hi0, hi1, hi2, prune_d2)
            self._eval_face_batch(flat, fq, ff, r_ub, prune_d2, scale, best_d2, best_c2, best_sign)

        dist = np.sqrt(best_d2)
        return np.where(best_sign < -1e-12 * dist, -dist, dist)

    def signed_distance(self, points):
        points = np.asarray(points, dtype=float)
        shape = points.shape[:-1]
        flat = (points.reshape(-1, 3) - self.origin) @ self.axes
        if not len(flat):
            return np.empty(shape, dtype=float)
        p_min, p_max = flat.min(axis=0), flat.max(axis=0)
        span = p_max - p_min
        if not np.all(np.isfinite(span)) or float(span.max()) > 1e6 * self._cell_size_m:
            return np.concatenate([self._nearest(flat[i : i + 1024]) for i in range(0, len(flat), 1024)]).reshape(
                shape
            )
        c_dist, c_idx = self.tree.query(flat)
        scale = max(float(np.abs(p_min).max()), float(np.abs(p_max).max()))
        result = np.empty(len(flat), dtype=float)
        for start in range(0, len(flat), _QUERY_CHUNK):
            end = min(len(flat), start + _QUERY_CHUNK)
            result[start:end] = self._eval_chunk(flat[start:end], c_dist[start:end], c_idx[start:end], scale)
        return result.reshape(shape)

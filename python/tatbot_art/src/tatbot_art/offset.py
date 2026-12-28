"""Offset fill: an ink's regions drawn as passes at `pitch_mm` spacing along their edges, made here rather than by DBV3.

DBV3 lays three to four passes over each spot of a band of line art. ECS packs about 4 mm of line per mm² whatever the
pen width, its edge trace goes round both edges of a band out and back, and the edge field breaks its lines into 1-2 mm
dashes. For a chicano lettering piece on the silicone print (2026-11-10), that came to 17 m of line where about 5 m
covers it. This fill is the single-pass baseline for regions, as centreline-trace/1 is for a line drawing's skeleton:

1. **Rings.** The region's edge moved in by `inset_mm` (default half a mark, so the outer pass's mark ends on the
   edge; less overlaps it), then by one `pitch_mm` more each time. Each is one closed pass where what it encloses
   is at least a pitch across.
2. **Middles.** A band the rings leave bare, under two marks wide or a serif, is drawn once along its middle. The
   middle is the whole region's skeleton, so it runs on unbroken where the band narrows under a mark.
3. **Gaps.** Paper still bare past one-pixel fringes, such as the core between two rings or a strip between two
   passes, gets its own skeleton.

A skeleton pixel's branches are counted round it, so a pixel staircase is one line, not a run of junctions. Branches
are joined where they continue straightest, and spurs shorter than a pitch are pruned. Paths are in canvas mm from
the lower left, y up, ordered nearest-first. A magnum lays its row only across a stroke, so the fill takes round marks
only.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy import ndimage as ndi

from .separate import _disk

ADAPTER = "tatbot-art-offset/1"   # an acquired-artwork adapter (tatbot_contracts.artwork.ACQUIRED_ADAPTERS)
NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
SOLID_PITCH_RATIO = 0.74          # default solid-fill pass spacing as a fraction of the physical mark width


@dataclass(frozen=True)
class Offset:
    pitch_mm: float                 # between passes (pipeline default: the mark, or 0.74 mark for solid)
    inset_mm: float | None = None   # the outer pass from the region's edge; None: half a mark
    tol_mm: float = 0.05            # simplification: points within this of the line are dropped
    smooth_mm: float = 0.25         # each pixel path averaged over this either side of a point
    min_mm: float = 1.0             # shorter open paths are dots, which tatbot ros compile drops beside a line
    sliver_mm2: float = 0.3         # an uncovered patch smaller than this is left to the ink's spread
    mark_mm: float | None = None    # physical cartridge mark width (mm); None: pitch_mm
    solid: bool = False             # opt-in solid fill: tighter ring opening, tip-clipped core spines, spiral chaining
    spiral: bool | None = None      # chain nested rings and core spine per component; None: follows solid


def thin(mask: np.ndarray) -> np.ndarray:
    """Guo-Hall thinning: an 8-connected skeleton of `mask`, one pixel across."""
    img = np.pad(mask.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            # P2..P9 clockwise from north, each as the neighbour's value at every pixel
            p = [np.roll(img, (-dy, -dx), (0, 1)) for dy, dx in
                 ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))]
            p2, p3, p4, p5, p6, p7, p8, p9 = p
            components = ((p2 == 0) & ((p3 == 1) | (p4 == 1))).astype(np.uint8)
            components += (p4 == 0) & ((p5 == 1) | (p6 == 1))
            components += (p6 == 0) & ((p7 == 1) | (p8 == 1))
            components += (p8 == 0) & ((p9 == 1) | (p2 == 1))
            n1 = (((p9 == 1) | (p2 == 1)).astype(np.uint8) + ((p3 == 1) | (p4 == 1))
                  + ((p5 == 1) | (p6 == 1)) + ((p7 == 1) | (p8 == 1)))
            n2 = (((p2 == 1) | (p3 == 1)).astype(np.uint8) + ((p4 == 1) | (p5 == 1))
                  + ((p6 == 1) | (p7 == 1)) + ((p8 == 1) | (p9 == 1)))
            neighbours = np.minimum(n1, n2)
            guard = (((p2 == 1) | (p3 == 1) | (p5 == 0)) & (p4 == 1) if step == 0
                     else ((p6 == 1) | (p7 == 1) | (p9 == 0)) & (p8 == 1))
            kill = (img == 1) & (components == 1) & (neighbours >= 2) & (neighbours <= 3) & ~guard
            if kill.any():
                img[kill] = 0
                changed = True
        if not changed:
            return img[1:-1, 1:-1].astype(bool)


def _branches(skel: np.ndarray) -> np.ndarray:
    """How many branches leave each skeleton pixel: the 0-to-1 steps round its eight neighbours. A staircase pixel,
    touching three neighbours of one line, counts 2; an end 1; a junction 3 or more."""
    img = np.pad(skel.astype(np.uint8), 1)
    ring = [np.roll(img, (-dy, -dx), (0, 1)) for dy, dx in NEIGHBOURS]
    steps = sum((ring[k] == 0) & (ring[(k + 1) % 8] == 1) for k in range(8)).astype(np.int8)
    return (steps * img)[1:-1, 1:-1]


# Orthogonal steps first: on a staircase they visit every pixel, where a diagonal would skip the corner one.
STEPS = sorted(NEIGHBOURS, key=lambda d: abs(d[0]) + abs(d[1]))


def _neighbours(p, on: set) -> list[tuple]:
    """Skeleton neighbours of `p` in `STEPS` order, skipping corner-cutting diagonals."""
    r, c = p
    return [q for dy, dx in STEPS if (q := (r + dy, c + dx)) in on
            and not (dy and dx and ((r + dy, c) in on or (r, c + dx) in on))]


def _ahead(cur, prev, on: set, nodes: set, visited: set):
    """The next pixel from `cur`: a node one step away first (it ends the walk), else an unwalked pixel."""
    near = _neighbours(cur, on)
    for q in near:
        if q in nodes and q != prev:
            return q
    return next((q for q in near if q not in visited and q not in nodes), None)


def _walk(start, first, on: set, nodes: set, visited: set) -> list:
    """Pixels from `start` through `first` to the next node, or to where the line ends."""
    path, prev, cur = [start], start, first
    while cur is not None:
        path.append(cur)
        if cur in nodes:
            break
        visited.add(cur)
        prev, cur = cur, _ahead(cur, prev, on, nodes, visited)
    return path


def _segments(skel: np.ndarray, branches: np.ndarray) -> list[np.ndarray]:
    """The skeleton as pixel paths (row, col) between its nodes, an end or a junction, and its loops; each pixel
    other than a node is walked once."""
    on = set(zip(*np.nonzero(skel), strict=True))
    nodes = {p for p in on if branches[p] != 2}
    visited: set[tuple] = set()
    out = [np.array([node]) for node in nodes if branches[node] == 0]
    for node in sorted(nodes):
        for q in _neighbours(node, on):
            if q in nodes:
                if node < q:
                    out.append(np.array([node, q]))
            elif q not in visited:
                out.append(np.array(_walk(node, q, on, nodes, visited)))
    for p in sorted(on - nodes - visited):   # what no walk from a node reached
        if p not in visited:
            out.append(np.array(_unreached(p, on, nodes, visited)))
    return out


def _unreached(p, on: set, nodes: set, visited: set) -> list:
    """The line through `p`, which no walk from a node reached: a loop, closed on its first pixel, or a stretch a
    walk stopped short of at a node beside it, walked both ways from `p` and left open."""
    visited.add(p)
    path = _walk(p, _ahead(p, None, on, nodes, visited), on, nodes, visited)
    if len(path) > 2 and tuple(path[-1]) in _neighbours(p, on):
        return path + [p]
    back = _walk(p, _ahead(p, None, on, nodes, visited), on, nodes, visited)
    return back[:0:-1] + path


def _length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) if len(path) > 1 else 0.0


def _heading(path: np.ndarray, at_start: bool, reach: int = 6) -> np.ndarray:
    """The unit direction a path leaves its end by, looking `reach` pixels in."""
    a, b = (path[0], path[min(reach, len(path) - 1)]) if at_start else (path[-1], path[max(-reach - 1, -len(path))])
    v = (b - a).astype(float)
    n = np.linalg.norm(v)
    return v / n if n else v


def _junction_ends(segs: list[np.ndarray], free) -> dict[tuple, list[tuple[int, int]]]:
    """Group open segment ends `(seg_index, 0|1)` by the junction pixel they meet at."""
    at: dict[tuple, list[tuple[int, int]]] = {}
    for k, s in enumerate(segs):
        if not np.array_equal(s[0], s[-1]):
            for e, p in ((0, s[0]), (1, s[-1])):
                if not free(p):
                    at.setdefault(tuple(p), []).append((k, e))
    return at


def _links(segs: list[np.ndarray], free) -> dict[tuple[int, int], tuple[int, int]]:
    """Each segment end (k, 0 at its start or 1 at its end) at a junction, paired with the end there it continues
    straightest into, where they turn less than 60 degrees."""
    link: dict[tuple[int, int], tuple[int, int]] = {}
    for touching in _junction_ends(segs, free).values():
        pairs = sorted(
            ((-float(_heading(segs[a], ea == 0) @ _heading(segs[b], eb == 0)), (a, ea), (b, eb))
             for (a, ea), (b, eb) in combinations(touching, 2) if a != b),
            reverse=True,
        )
        for straight, x, y in pairs:   # straight: 1 when they continue straight on through the junction
            if straight > 0.5 and x not in link and y not in link:
                link[x], link[y] = y, x
    return link


def _chain(segs: list[np.ndarray], link: dict, k: int, used: set) -> np.ndarray:
    """Segment `k` and those linked on from it, walked from its free end where it has one, as one pixel path."""
    enter = 1 if (k, 0) in link and (k, 1) not in link else 0
    parts, cur = [], (k, enter)
    while cur is not None and cur[0] not in used:
        used.add(cur[0])
        s = segs[cur[0]] if cur[1] == 0 else segs[cur[0]][::-1]
        parts.append(s[1:] if parts else s)
        cur = link.get((cur[0], 1 - cur[1]))
    return np.concatenate(parts)


def _prune_and_join(segments: list[np.ndarray], branches: np.ndarray, spur_px: float) -> list[np.ndarray]:
    """Drop spurs (a free end within `spur_px` of a junction), then join segments through each junction where they
    continue straightest, so a stroke runs on through a crossing instead of lifting at it."""
    def free(p):
        return branches[tuple(p)] <= 1

    segs = [s for s in segments if not ((free(s[0]) != free(s[-1])) and _length(s) < spur_px)]
    link = _links(segs, free)
    used: set[int] = set()
    open_first = [k for k in range(len(segs)) if (k, 0) not in link or (k, 1) not in link]   # then rings of links
    return [_chain(segs, link, k, used) for k in [*open_first, *range(len(segs))] if k not in used]


def _skeleton_paths(mask: np.ndarray, spur_px: float, keep: np.ndarray | None = None) -> list[tuple[np.ndarray, bool]]:
    """`mask`'s skeleton as paths, only where `keep` is set: the middle of a band is taken from the whole band, so it
    runs on unbroken where the band narrows under a mark."""
    skel = thin(mask) if keep is None else thin(mask) & keep
    branches = _branches(skel)
    segs = _prune_and_join(_segments(skel, branches), branches, spur_px)
    return [(s, len(s) > 2 and np.array_equal(s[0], s[-1])) for s in segs]


def _rings(mask: np.ndarray) -> list[tuple[np.ndarray, bool]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return [(c[:, 0, ::-1], True) for c in contours if len(c) > 2]   # (x, y) -> (row, col)


def _simplify(path: np.ndarray, closed: bool, tol_px: float, smooth_px: int) -> np.ndarray:
    """The pixel path averaged over `smooth_px` pixels, which takes out a skeleton's and a contour's one-pixel
    staircase (its ends stay put), then simplified to within `tol_px`."""
    pts = path[:-1] if closed and len(path) > 1 and np.array_equal(path[0], path[-1]) else path
    pts = pts.astype(float)
    if len(pts) > 2 * smooth_px + 1 and smooth_px > 0:
        k = np.ones(2 * smooth_px + 1) / (2 * smooth_px + 1)
        if closed:
            wrap = np.vstack([pts[-smooth_px:], pts, pts[:smooth_px]])
            pts = np.column_stack([np.convolve(wrap[:, i], k, mode="valid") for i in (0, 1)])
        else:
            inner = np.column_stack([np.convolve(pts[:, i], k, mode="valid") for i in (0, 1)])
            pts = np.vstack([pts[:smooth_px], inner, pts[-smooth_px:]])
    if len(pts) < 3:
        return pts
    return cv2.approxPolyDP(pts[:, ::-1].astype(np.float32).reshape(-1, 1, 2), tol_px, closed)[:, 0, ::-1].astype(float)


def coverage(paths: list[dict], shape: tuple[int, int], px_per_mm: float, width_mm: float) -> np.ndarray:
    """Antialiased mark coverage in [0, 1] on `shape` pixels using tatbot_art.raster's swept-disc model."""
    from .raster import add_stroke

    cov = np.zeros(shape, float)
    h = shape[0]
    w_px = width_mm * px_per_mm
    for p in paths:
        pts = np.asarray(p["points_mm"], float)
        if len(pts) == 0:
            continue
        if p["closed"] and len(pts) > 1 and not np.array_equal(pts[0], pts[-1]):
            pts = np.vstack([pts, pts[:1]])
        px = np.column_stack([pts[:, 0] * px_per_mm, h - pts[:, 1] * px_per_mm])
        add_stroke(cov, px, w_px, 1.0)
    return cov


def raster(paths: list[dict], shape: tuple[int, int], px_per_mm: float, width_mm: float) -> np.ndarray:
    """What the paths' marks cover, `width_mm` wide, on a canvas of `shape` pixels (coverage > 0.5)."""
    return coverage(paths, shape, px_per_mm, width_mm) > 0.5


def _entry_distance(path: dict, at: np.ndarray) -> float:
    """Distance from `at` to the nearest entry point of `path` (any vertex if closed, either end if open)."""
    pts = path["points_mm"]
    if path["closed"]:
        return float(np.linalg.norm(pts - at, axis=1).min())
    return min(float(np.linalg.norm(pts[0] - at)), float(np.linalg.norm(pts[-1] - at)))


def _orient_nearest(path: dict, at: np.ndarray) -> np.ndarray:
    """Roll a closed path to start at its vertex nearest `at`, or reverse an open path if its far end is nearer."""
    pts = path["points_mm"]
    if path["closed"]:
        start = int(np.argmin(np.linalg.norm(pts - at, axis=1)))
        ring = pts[:-1] if np.array_equal(pts[0], pts[-1]) else pts
        return np.roll(ring, -start, axis=0)
    if np.linalg.norm(pts[0] - at) <= np.linalg.norm(pts[-1] - at):
        return pts
    return pts[::-1]


def _order(paths: list[dict]) -> list[dict]:
    """Nearest-first from the canvas origin: each path started at its end (or a closed one at its point) nearest the
    last path's end, so travel between them stays short."""
    left, out, at = list(paths), [], np.zeros(2)
    while left:
        k = min(range(len(left)), key=lambda idx: _entry_distance(left[idx], at))
        p = left.pop(k)
        pts = _orient_nearest(p, at)
        out.append({**p, "points_mm": pts})
        at = pts[0] if p["closed"] else pts[-1]
    return out


def _check_positive(name: str, value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"an offset fill needs a finite {name} above 0 mm")
    return value


def _check_nonneg(name: str, value: float) -> float:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"an offset fill needs a finite, nonnegative {name}")
    return value


def _validated_settings(s: Offset) -> tuple[float, float, bool]:
    _check_positive("pitch", s.pitch_mm)
    mark = _check_positive("mark", s.pitch_mm if s.mark_mm is None else s.mark_mm)
    inset = _check_nonneg("inset", mark / 2 if s.inset_mm is None else s.inset_mm)
    for name, value in (("tol_mm", s.tol_mm), ("min_mm", s.min_mm), ("sliver_mm2", s.sliver_mm2)):
        _check_nonneg(name, value)
    return mark, inset, s.solid if s.spiral is None else bool(s.spiral)


def _to_mm(found: list[tuple[np.ndarray, bool]], kind: str, height_px: int,
           px_per_mm: float, s: Offset) -> list[dict]:
    """Smooth, simplify, and convert pixel paths to canvas mm (y up from lower left), dropping degenerate ones."""
    tol_px = s.tol_mm * px_per_mm
    smooth_px = round(s.smooth_mm * px_per_mm)
    out = []
    for pix, closed in found:
        pts = _simplify(pix, closed, tol_px, smooth_px)
        mm = np.column_stack([(pts[:, 1] + 0.5) / px_per_mm, (height_px - pts[:, 0] - 0.5) / px_per_mm])
        # A ring keeps three points or it is no ring: a hole a few pixels across, where two lobes of a level
        # close, smooths to a point or two.
        if len(mm) > 2 if closed else len(mm) > 1 and _length(mm) >= s.min_mm:
            out.append({"points_mm": mm, "closed": bool(closed), "kind": kind})
    return out


def _uncovered(region: np.ndarray, paths: list[dict], px_per_mm: float, s: Offset, mark_mm: float) -> np.ndarray:
    """The region the paths' marks leave bare, past one-pixel fringes along its edge and specks. A strip two
    pixels across stays: the paper left between two passes down a band just over two marks wide shows."""
    bare = ndi.binary_opening(region & ~raster(paths, region.shape, px_per_mm, mark_mm),
                              structure=np.ones((2, 2), bool))
    labels, n = ndi.label(bare)
    if not n:
        return bare
    sizes = ndi.sum(bare, labels, index=np.arange(1, n + 1)) / px_per_mm ** 2
    return np.isin(labels, 1 + np.flatnonzero(sizes >= s.sliver_mm2))


def _uncovered_core(region: np.ndarray, d: np.ndarray, paths: list[dict], px_per_mm: float, mark_mm: float,
                    *, thresh: float, min_d: float, min_area: float) -> np.ndarray:
    """Bare interior pockets (`cov < thresh` and `d >= min_d`) at least `min_area` mm² across."""
    cov = coverage(paths, region.shape, px_per_mm, mark_mm)
    raw = region & (cov < thresh) & (d >= min_d)
    labels, n = ndi.label(raw)
    if not n:
        return np.zeros_like(region)
    sizes = ndi.sum(raw, labels, index=np.arange(1, n + 1)) / px_per_mm ** 2
    return np.isin(labels, 1 + np.flatnonzero(sizes >= min_area))


def _ringless_components(region: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Connected components of `region` that received less than 25% coverage from concentric rings."""
    labels, n = ndi.label(region)
    if not n:
        return np.zeros_like(region)
    idx = np.arange(1, n + 1)
    frac = ndi.sum(cov > 0.5, labels, index=idx) / np.maximum(1.0, ndi.sum(region, labels, index=idx))
    return np.isin(labels, 1 + np.flatnonzero(frac < 0.25))


def _solid_rings(region: np.ndarray, d: np.ndarray, px_per_mm: float, s: Offset, inset: float) -> list[dict]:
    """Concentric inward rings with a tighter opening (0.35 * pitch) so tapered petals keep their inner rings."""
    open_struct = _disk(max(1, round(0.35 * s.pitch_mm * px_per_mm)))
    h = region.shape[0]
    paths, level, lvl_idx = [], inset, 0
    while (inner := region & (d >= level)).any():
        rings = _to_mm(_rings(ndi.binary_opening(inner, structure=open_struct)), "ring", h, px_per_mm, s)
        paths += [{**r, "level": lvl_idx} for r in rings]
        level += s.pitch_mm
        lvl_idx += 1
    return paths


def _solid_core_passes(region: np.ndarray, d: np.ndarray, paths: list[dict], px_per_mm: float,
                       s: Offset, mark: float) -> list[dict]:
    """Tip-clipped medial-axis core spines and residual gap passes closing bare interior cores."""
    h = region.shape[0]
    spur_px = s.pitch_mm * px_per_mm
    cov0 = coverage(paths, region.shape, px_per_mm, mark)
    ringless = _ringless_components(region, cov0)
    bare_core = _uncovered_core(region, d, paths, px_per_mm, mark,
                                thresh=0.88, min_d=0.44 * mark, min_area=min(s.sliver_mm2, 0.062 * mark ** 2))
    clip1 = d >= 0.46 * mark
    keep = np.zeros_like(region)
    if bare_core.any():
        keep |= ndi.binary_dilation(bare_core, structure=_disk(max(2, round(0.95 * mark * px_per_mm)))) & clip1
    if ringless.any():
        keep |= ringless & region & (cov0 < 0.5)
        keep = ndi.binary_dilation(keep, structure=_disk(1)) & (ringless | clip1)
    added = _to_mm(_skeleton_paths(region, spur_px * 0.85, keep=keep), "middle", h, px_per_mm, s) if keep.any() else []
    bare2 = _uncovered_core(region, d, paths + added, px_per_mm, mark,
                            thresh=0.80, min_d=0.52 * mark, min_area=min(s.sliver_mm2, 0.125 * mark ** 2))
    if bare2.any():
        dil2 = ndi.binary_dilation(bare2, structure=_disk(max(2, round(0.75 * mark * px_per_mm)))) & (d >= 0.49 * mark)
        added += _to_mm(_skeleton_paths(dil2, spur_px * 0.6), "gap", h, px_per_mm, s)
    return added


def _segment_inside_mask(a_mm: np.ndarray, b_mm: np.ndarray, mask: np.ndarray, px_per_mm: float) -> bool:
    """Whether the straight connector from `a_mm` to `b_mm` stays inside `mask`."""
    dist = float(np.linalg.norm(b_mm - a_mm))
    n = max(2, int(math.ceil(dist * px_per_mm * 2)) + 1)
    pts = a_mm + np.linspace(0.0, 1.0, n)[:, None] * (b_mm - a_mm)
    h, w = mask.shape
    cols = np.clip(np.floor(pts[:, 0] * px_per_mm).astype(int), 0, w - 1)
    rows = np.clip(np.floor(h - pts[:, 1] * px_per_mm).astype(int), 0, h - 1)
    return bool(mask[rows, cols].all())


def _group_by_component(paths: list[dict], region: np.ndarray,
                        px_per_mm: float) -> tuple[list[dict], dict[int, list[dict]]]:
    """Group paths by the connected component of `region` they mostly lie in."""
    h, w = region.shape
    lbl, _ = ndi.label(region)
    orphans: list[dict] = []
    by_comp: dict[int, list[dict]] = {}
    for p in paths:
        pts = np.asarray(p["points_mm"], float)
        cols = np.clip(np.floor(pts[:, 0] * px_per_mm).astype(int), 0, w - 1)
        rows = np.clip(np.floor(h - pts[:, 1] * px_per_mm).astype(int), 0, h - 1)
        nz = lbl[rows, cols]
        nz = nz[nz > 0]
        if len(nz) == 0:
            orphans.append(p)
        else:
            by_comp.setdefault(int(np.bincount(nz).argmax()), []).append(p)
    return orphans, by_comp


def _closest_pair(cur_pts: np.ndarray, is_ring: bool, target_pts: np.ndarray) -> tuple[float, int, int]:
    """(distance, index on cur_pts, index on target_pts) for stepping from a ring (any vertex) or open path (its end)."""
    if is_ring:
        dmat = np.linalg.norm(cur_pts[:, None, :] - target_pts[None, :, :], axis=2)
        vc, vn = divmod(int(np.argmin(dmat)), len(target_pts))
        return float(dmat[vc, vn]), vc, vn
    dvec = np.linalg.norm(target_pts - cur_pts[-1], axis=1)
    vn = int(np.argmin(dvec))
    return float(dvec[vn]), len(cur_pts) - 1, vn


def _is_better_step(dist: float, max_step_mm: float, best) -> bool:
    return dist <= max_step_mm and (best is None or dist < best[0])


def _nearest_ring_step(cur_pts: np.ndarray, is_ring: bool, rings: list[dict], used_r: list[bool],
                       next_level: int, region: np.ndarray, px_per_mm: float, max_step_mm: float):
    best = None
    for j, rj in enumerate(rings):
        if used_r[j] or rj.get("level", 0) != next_level:
            continue
        rpts = np.asarray(rj["points_mm"], float)
        dist, vc, vn = _closest_pair(cur_pts, is_ring, rpts)
        if _is_better_step(dist, max_step_mm, best) and _segment_inside_mask(cur_pts[vc], rpts[vn], region, px_per_mm):
            best = (dist, "ring", j, vc, vn, False)
    return best


def _nearest_open_step(cur_pts: np.ndarray, is_ring: bool, opens: list[dict], used_o: list[bool],
                       region: np.ndarray, px_per_mm: float, max_step_mm: float):
    best = None
    for j, oj in enumerate(opens):
        if used_o[j]:
            continue
        opts = np.asarray(oj["points_mm"], float)
        for flip in (False, True):
            target = opts[-1:] if flip else opts[:1]
            dist, vc, _ = _closest_pair(cur_pts, is_ring, target)
            if _is_better_step(dist, max_step_mm, best) and _segment_inside_mask(cur_pts[vc], target[0], region, px_per_mm):
                best = (dist, "open", j, vc, 0, flip)
    return best


def _strip_level(path: dict) -> dict:
    return {k: v for k, v in path.items() if k != "level"}


def _append_chain_step(chain_parts: list[np.ndarray] | None, cur_pts: np.ndarray, is_ring: bool,
                       step, rings: list[dict], opens: list[dict], used_r: list[bool], used_o: list[bool]):
    """Append the next ring or spine. A ring already in the chain ends where it started, and the pen is there:
    the following connector leaves from that point, so the ring is not walked a second time to reach another vertex."""
    _, kind, idx, vc, vn, flip = step
    if chain_parts is None:
        if not is_ring:
            raise ValueError("a spiral starts on a ring")
        rolled = np.roll(cur_pts, -vc, axis=0)
        chain_parts = [np.vstack([rolled, rolled[:1]])]
    if kind == "ring":
        used_r[idx] = True
        rolled = np.roll(np.asarray(rings[idx]["points_mm"], float), -vn, axis=0)
        chain_parts.append(np.vstack([rolled, rolled[:1]]))
        return chain_parts, rolled[:1], rings[idx].get("level", 0), False
    used_o[idx] = True
    opts = np.asarray(opens[idx]["points_mm"], float)
    opts = opts[::-1] if flip else opts
    chain_parts.append(opts)
    return chain_parts, opts, -1, False


def _extend_spiral(rings: list[dict], opens: list[dict], used_r: list[bool], used_o: list[bool],
                   start_idx: int, region: np.ndarray, px_per_mm: float, max_step_mm: float) -> dict:
    used_r[start_idx] = True
    cur_pts = np.asarray(rings[start_idx]["points_mm"], float)
    cur_level = rings[start_idx].get("level", 0)
    chain_parts: list[np.ndarray] | None = None
    is_ring = True
    while True:
        step = _nearest_ring_step(cur_pts, is_ring, rings, used_r, cur_level + 1, region, px_per_mm, max_step_mm)
        if step is None:
            step = _nearest_open_step(cur_pts, is_ring, opens, used_o, region, px_per_mm, max_step_mm)
        if step is None:
            break
        chain_parts, cur_pts, cur_level, is_ring = _append_chain_step(
            chain_parts, cur_pts, is_ring, step, rings, opens, used_r, used_o)
    if chain_parts is None:
        return _strip_level(rings[start_idx])
    pts_all = np.vstack(chain_parts)
    keep = np.r_[True, np.linalg.norm(np.diff(pts_all, axis=0), axis=1) > 1e-6]
    return {"points_mm": pts_all[keep], "closed": False, "kind": "spiral"}


def _chain_spiral(paths: list[dict], region: np.ndarray, px_per_mm: float, max_step_mm: float) -> list[dict]:
    """Within each connected component of `region`, chain nested rings (outer -> inner) and core spine into one
    continuous open spiral stroke whenever each step-in connector stays inside `region`. Each ring is traced once;
    the pen steps inward from where that loop ends."""
    orphans, by_comp = _group_by_component(paths, region, px_per_mm)
    out = [_strip_level(p) for p in orphans]
    for group in by_comp.values():
        rings = sorted((p for p in group if p["closed"]), key=lambda p: p.get("level", 0))
        opens = [p for p in group if not p["closed"]]
        used_r, used_o = [False] * len(rings), [False] * len(opens)
        for i in range(len(rings)):
            if not used_r[i]:
                out.append(_extend_spiral(rings, opens, used_r, used_o, i, region, px_per_mm, max_step_mm))
        out.extend(_strip_level(oj) for j, oj in enumerate(opens) if not used_o[j])
    return _order(out)


def _summary(region: np.ndarray, paths: list[dict], px_per_mm: float, s: Offset,
             mark: float, inset: float, use_spiral: bool) -> dict:
    """Measure coverage, line length, and pass counts for the generated offset fill."""
    covered = raster(paths, region.shape, px_per_mm, mark)
    area = float(region.sum()) / px_per_mm ** 2
    line = sum(_length(np.vstack([p["points_mm"], p["points_mm"][:1]]) if p["closed"] else p["points_mm"]) for p in paths)
    kind_names = ("ring", "middle", "gap", "spiral") if any(p["kind"] == "spiral" for p in paths) else ("ring", "middle", "gap")
    kinds = {k: sum(1 for p in paths if p["kind"] == k) for k in kind_names}
    return {**asdict(s), "mark_mm": round(mark, 4), "inset_mm": round(inset, 4), "spiral": use_spiral,
            "paths": len(paths), "by_kind": kinds, "line_mm": round(line, 1), "area_mm2": round(area, 1),
            "line_per_mm2": round(line / area, 3) if area else None,
            "covered": round(float((covered & region).sum() / max(1, region.sum())), 4),
            "outside_mm2": round(float((covered & ~region).sum()) / px_per_mm ** 2, 1)}


def _generate_default(region: np.ndarray, d: np.ndarray, px_per_mm: float, s: Offset,
                      mark: float, inset: float) -> list[dict]:
    h = region.shape[0]
    half = _disk(max(1, round(s.pitch_mm * px_per_mm / 2)))
    spur_px = s.pitch_mm * px_per_mm
    paths, level = [], inset
    while (inner := region & (d >= level)).any():   # each level's ring, where what it encloses is a pitch or more across
        paths += _to_mm(_rings(ndi.binary_opening(inner, structure=half)), "ring", h, px_per_mm, s)
        level += s.pitch_mm
    if (bare := _uncovered(region, paths, px_per_mm, s, mark)).any():   # a band too narrow for a ring: its middle, from the whole region's skeleton
        middle = _skeleton_paths(region, spur_px, keep=ndi.binary_dilation(bare, structure=_disk(1)))
        paths += _to_mm(middle, "middle", h, px_per_mm, s)
    if (bare := _uncovered(region, paths, px_per_mm, s, mark)).any():   # what is left, such as the core between two rings: its own skeleton
        paths += _to_mm(_skeleton_paths(bare, spur_px), "gap", h, px_per_mm, s)
    return _order(paths)


def generate(region: np.ndarray, px_per_mm: float, s: Offset) -> tuple[list[dict], dict]:
    """The passes over `region` (bool, row 0 at the top, `px_per_mm`): paths {points_mm, closed, kind} in canvas mm
    from the lower left, y up, and a summary of how they were made and what they cover."""
    mark, inset, use_spiral = _validated_settings(s)
    region = np.asarray(region, bool)
    d = ndi.distance_transform_edt(np.pad(region, 1))[1:-1, 1:-1] / px_per_mm   # mm to the region's edge
    if s.solid:
        paths = _solid_rings(region, d, px_per_mm, s, inset)
        paths += _solid_core_passes(region, d, paths, px_per_mm, s, mark)
        paths = (_chain_spiral(paths, region, px_per_mm, max_step_mm=mark * 1.6)
                 if use_spiral else _order([_strip_level(p) for p in paths]))
    else:
        paths = _generate_default(region, d, px_per_mm, s, mark, inset)
    return paths, _summary(region, paths, px_per_mm, s, mark, inset, use_spiral)


def artwork(paths: list[dict], size_mm: tuple[float, float], pen_id: str, colour_srgb, info: dict, *, name: str,
            source_sha256: str, identifier: str, width_mm: float | None = None) -> dict:
    """The passes as an acquired artwork `tatbot ros compile` places and draws (tatbot.inkmap-artwork/2): canvas
    metres from its lower left, y up, each path `mark_mm` wide (physical cartridge mark, not inter-pass pitch). Its
    recipe digest binds the settings (generate's `info`) to the region source's bytes (`source_sha256`). `pen_id`
    names the layer's ink as a DBV3 pen would, so a tatbot-inks/3 binding finds it the same way."""
    from .freeze import freeze_paths

    w, h = size_mm
    mark = width_mm if width_mm is not None else info.get("mark_mm")
    if mark is None:
        mark = info["pitch_mm"]

    def canvas(x, y):
        return [round(min(max(float(x), 0.0), w) / 1000.0, 9), round(min(max(float(y), 0.0), h) / 1000.0, 9)]

    width_m = round(float(mark) / 1000.0, 7)
    elements = [{"id": f"offset-{k + 1}", "kind": "path", "closed": p["closed"], "fill": False,
                 "width_m": width_m, "deposition": 1.0,
                 "points_m": [canvas(x, y) for x, y in p["points_mm"]]}
                for k, p in enumerate(paths)]
    rgb = [round(min(max(float(c), 0.0), 1.0), 6) for c in colour_srgb]
    geometry = {"canvas_m": {"width": w / 1000.0, "height": h / 1000.0}, "inks": [{"id": pen_id, "color_srgb": rgb}],
                "layers": [{"id": "offset", "ink_id": pen_id, "elements": elements}], "negative_space_masks": []}
    settings = {k: v for k, v in info.items() if k in Offset.__dataclass_fields__}
    if width_mm is not None:
        settings["mark_mm"] = round(float(width_mm), 4)
    return freeze_paths(geometry, {"offset": settings}, name=name, identifier=identifier, adapter=ADAPTER,
                        source_sha256=source_sha256, tol_mm=info["tol_mm"])


def mark_mm(tool_id: str) -> float:
    """A round cartridge's mark (tatbot_art.cartridge): the default pitch. A magnum lays its row only across a stroke,
    so offset passes, which turn every way, are refused for one."""
    from . import cartridge

    c = cartridge.load(tool_id)
    if c.kind == "magnum":
        raise ValueError(f"{tool_id} is a magnum: offset passes turn every way, and it lays its row only across them")
    return round(c.swath_mm(0.0), 3)


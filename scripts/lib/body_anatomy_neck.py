"""Rule-based neck registration from BodyParts3D 4.0 to ``mhr-soma-v1``, for the under-the-skin clip only.

The packed anatomy field leaves the neck unmapped, and this module does not change that: nothing here is baked.
The recipe is ``body_anatomy_torso.py``'s: levels read off the skin's own midline profile, a piecewise-linear
alignment from those levels, a regularized thin-plate spline over rings of skin landmarks, and residuals on rings
the fit never saw.

BodyParts3D 4.0 has no carotid artery between the common carotid's top and the internal carotid's start, and no
internal jugular vein above mid-neck. ``joined_vessels`` draws those stretches as smooth tubes in the atlas's own
frame. They are authored, not atlas data, and carry their own part names so a report can say so.

A neck bends and turns between the rest and a recorded pose, so tissue follows one smooth map through the skin around
it (``smooth_map``), and each bone the closest rigid motion to that map (``rigid``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from body_anatomy_mesh import TriMesh, slice_plane_pts, slice_z_loops
from body_anatomy_reg import contain_bone_inside_skin
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

NECK_SITES: tuple[str, ...] = ("neck", "throat")
AROUND_NECK: tuple[str, ...] = (*NECK_SITES, "nape", "jaw", "chin", "collarbone", "traps", "behind_ear", "sternum")
"""The skin that says how the neck moved between the rest and a recorded pose."""

NECK_BONE_IDS: dict[str, str] = {
    "c1": "FJ3176", "c2": "FJ3177", "c3": "FJ3161", "c4": "FJ3164", "c5": "FJ3167", "c6": "FJ3170", "c7": "FJ3172",
    "t1": "FJ3158", "hyoid": "FJ2772", "mandible": "FJ3289", "manubrium": "FJ3290",
    "rib1_l": "FJ3228", "rib1_r": "FJ3334", "clavicle_l": "FJ3237", "clavicle_r": "FJ3362",
}

NECK_AIRWAY_IDS: dict[str, str] = {
    "thyroid cartilage": "FJ2808", "cricoid cartilage": "FJ2440", "trachea": "FJ2541", "epiglottis": "FJ2770",
}

# The platysma (FJ1558, FJ1587) is left out: a sheet just under the skin, it would hide everything below it.
NECK_MUSCLE_IDS: dict[str, dict[str, str]] = {
    "left": {"sternocleidomastoid": "FJ1573", "anterior scalene": "FJ1570", "middle scalene": "FJ1571",
             "posterior scalene": "FJ1572", "omohyoid": "FJ1565", "sternohyoid": "FJ1574", "sternothyroid": "FJ1575",
             "thyrohyoid": "FJ1577", "stylohyoid": "FJ1576", "mylohyoid": "FJ1562", "longus colli": "FJ1557",
             "longus capitis": "FJ1561", "levator scapulae": "FJ1532M", "trapezius": "FJ1521M",
             "splenius capitis": "FJ1545M", "semispinalis capitis": "FJ1538M", "longissimus capitis": "FJ1533M"},
    "right": {"sternocleidomastoid": "FJ1595", "anterior scalene": "FJ1592", "middle scalene": "FJ1593",
              "posterior scalene": "FJ1594", "omohyoid": "FJ1586", "sternohyoid": "FJ1596", "sternothyroid": "FJ1597",
              "thyrohyoid": "FJ1599", "stylohyoid": "FJ1598", "mylohyoid": "FJ1583", "longus colli": "FJ1600",
              "longus capitis": "FJ1582", "levator scapulae": "FJ1532", "trapezius": "FJ1521",
              "splenius capitis": "FJ1545", "semispinalis capitis": "FJ1538", "longissimus capitis": "FJ1533"},
}

OVER_THE_VESSELS: tuple[str, ...] = (
    "sternocleidomastoid", "omohyoid", "sternohyoid", "sternothyroid", "thyrohyoid", "stylohyoid",
)
"""The muscles that cover the carotid and the jugular from the front and side; the rest lie behind or beside them."""

NECK_VESSEL_IDS: dict[str, dict[str, str]] = {
    "left": {"common carotid artery": "FJ3483", "internal carotid artery": "FJ1682M", "internal jugular vein": "FJ3485",
             "vertebral artery": "FJ1725M"},
    "right": {"common carotid artery": "FJ3564", "internal carotid artery": "FJ1682", "internal jugular vein": "FJ3585",
              "vertebral artery": "FJ1725"},
}

FIT_RINGS: dict[str, tuple[float, tuple[int, ...]]] = {
    "base": (0.0, (0, 25, -25, 50, -50)),
    "throat": (0.17, (0, 30, -30, 60, -60, 150, -150, 180)),
    "mid_neck": (0.26, (60, -60, 90, -90, 120, -120, 150, -150, 180)),
    "chin": (0.34, (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180)),
    "skull_base": (0.46, (90, -90, 120, -120, 150, -150, 180)),
}
"""Skin landmarks the warp is fitted on: rings at a share of the way from the neck's base to the crown, each at some
azimuths, in degrees from the front midline toward the body's left. Left out are the shoulders' flare low down (the
atlas body's arms hang and the reference body's are raised) and the front where the chin's underside steps forward."""

HELDOUT_RINGS: dict[str, tuple[float, tuple[int, ...]]] = {
    "lower_neck": (0.08, (0, 25, -25)),
    "below_mid": (0.215, (45, -45, 135, -135, 180)),
    "above_mid": (0.30, (75, -75, 105, -105, 135, -135, 180)),
    "jaw": (0.40, (75, -75, 105, -105, 135, -135, 180)),
}
NECK_TPS_SMOOTHING = 60.0


@dataclass(frozen=True)
class NeckRegistration:
    """The warp from atlas millimetres to the reference body's, and how it did on landmarks it never saw."""

    warp: Callable[[np.ndarray], np.ndarray]
    levels: dict[str, float]
    fit_errors_mm: dict[str, float]
    heldout_errors_mm: dict[str, float]


def neck_levels(skin: TriMesh) -> dict[str, float]:
    """Heights of the neck's base and of the crown. The base is where the front midline, followed down from the
    throat's hollow, has come 20 mm forward onto the chest."""
    pts = slice_plane_pts(skin, np.array([1.0, 0.0, 0.0]), 0.0)
    crown = float(skin.vertices[:, 2].max())
    zs = np.arange(crown - 340.0, crown - 205.0, 2.0)
    head = pts[pts[:, 2] > zs[0], 1]
    ahead = pts[pts[:, 1] < 0.5 * (head.min() + head.max())]
    # A coarse mesh leaves gaps between its midline points, so the profile is filled in across them.
    rows = [(z, near.min()) for z in zs if len(near := ahead[np.abs(ahead[:, 2] - z) < 4.0, 1])]
    front = np.interp(zs, *np.array(rows).T)
    throat = int(np.argmax(front))
    forward = np.flatnonzero(front[:throat] < front[throat] - 20.0)
    if not len(forward):
        raise ValueError("the midline profile never leaves the throat for the chest")
    return {"base": float(zs[forward[-1]]), "crown": crown}


def _ring(skin: TriMesh, z: float, azimuths: tuple[int, ...]) -> dict[int, np.ndarray]:
    """Skin points at one height, where rays from the middle of the neck leave its outer contour."""
    loops = [row for row in slice_z_loops(skin, z) if abs(row["cx"]) < 45.0]
    pts = max(loops, key=lambda row: row["perim"])["pts"]
    mid = pts[np.abs(pts[:, 0]) < 8.0, 1]
    centre = np.array([0.0, 0.5 * (mid.min() + mid.max())])
    step = pts[1:, :2] - pts[:-1, :2]
    out = {}
    for azimuth in azimuths:
        ray = np.array([np.sin(np.radians(azimuth)), -np.cos(np.radians(azimuth))])
        det = step[:, 0] * ray[1] - step[:, 1] * ray[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            gap = pts[:-1, :2] - centre
            along = (step[:, 0] * gap[:, 1] - step[:, 1] * gap[:, 0]) / det
            at = (ray[0] * gap[:, 1] - ray[1] * gap[:, 0]) / det
        hits = along[(at >= 0.0) & (at <= 1.0) & (along > 0.0)]
        if not len(hits):
            raise ValueError(f"no skin at {azimuth} degrees around the neck, height {z:.0f} mm")
        out[azimuth] = np.array([*(centre + ray * hits.max()), z])
    return out


def neck_landmarks(skin: TriMesh, levels: Mapping[str, float]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """The fitted and the held-out landmarks, by the same rules on either skin."""
    base, tall = levels["base"], levels["crown"] - levels["base"]
    fit, held = ({f"{name}_{a}": p for name, (share, around) in rings.items()
                  for a, p in _ring(skin, base + share * tall, around).items()} for rings in (FIT_RINGS, HELDOUT_RINGS))
    return fit, held


def register_neck(soma_skin: TriMesh, bp_skin: TriMesh) -> NeckRegistration:
    """Fit the atlas neck to the reference body's: heights, width and front-to-back first, then a spline over the
    fitted rings."""
    soma, atlas = neck_levels(soma_skin), neck_levels(bp_skin)
    soma_fit, soma_held = neck_landmarks(soma_skin, soma)
    atlas_fit, atlas_held = neck_landmarks(bp_skin, atlas)
    tall = (soma["crown"] - soma["base"]) / (atlas["crown"] - atlas["base"])
    width = np.ptp([soma_fit["chin_90"][0], soma_fit["chin_-90"][0]]) / np.ptp(
        [atlas_fit["chin_90"][0], atlas_fit["chin_-90"][0]])
    marks = [["base_0"], ["throat_0", "throat_180"], ["chin_0", "chin_180"]]
    at = np.array([atlas_fit[names[0]][2] for names in marks])
    shift = np.array([np.mean([soma_fit[n][1] - atlas_fit[n][1] for n in names]) for names in marks])

    def align(points):
        x, y, z = points.T
        return np.column_stack((x * width, y + np.interp(z, at, shift), soma["base"] + (z - atlas["base"]) * tall))

    names = sorted(soma_fit)
    start = align(np.array([atlas_fit[n] for n in names]))
    spline = RBFInterpolator(start, np.array([soma_fit[n] for n in names]) - start, kernel="thin_plate_spline",
                             smoothing=NECK_TPS_SMOOTHING)

    def warp(points):
        moved = align(np.asarray(points, float))
        return moved + spline(moved)

    def errors(source, target):
        return {n: round(float(np.linalg.norm(warp(source[n][None])[0] - target[n])), 2) for n in sorted(source)}

    return NeckRegistration(warp, soma, errors(atlas_fit, soma_fit), errors(atlas_held, soma_held))


def _end(mesh: TriMesh, top: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """A vessel's cut end: its centre, the direction it runs there (upward) and its radius."""
    v = mesh.vertices
    z = v[:, 2] if top else -v[:, 2]
    rim, inner = v[z > z.max() - 2.0], v[(z < z.max() - 6.0) & (z > z.max() - 14.0)]
    centre = rim.mean(axis=0)
    run = (centre - inner.mean(axis=0)) * (1.0 if top else -1.0)
    run /= np.linalg.norm(run)
    off = rim - centre
    radius = float(np.linalg.norm(off - np.outer(off @ run, run), axis=1).mean())
    return centre, run, radius


def tube(path: np.ndarray, radius: np.ndarray, sides: int = 20) -> TriMesh:
    """A closed tube along ``path`` with a radius at each point."""
    run = np.gradient(path, axis=0)
    run /= np.linalg.norm(run, axis=1, keepdims=True)
    across = np.cross(run, [0.0, 1.0, 0.0])
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    other = np.cross(run, across)
    turn = np.linspace(0.0, 2 * np.pi, sides, endpoint=False)
    ring = np.cos(turn)[None, :, None] * across[:, None] + np.sin(turn)[None, :, None] * other[:, None]
    verts = (path[:, None] + ring * np.broadcast_to(radius, len(path))[:, None, None]).reshape(-1, 3)
    row = np.arange((len(path) - 1) * sides).reshape(-1, sides)
    a, b = row.ravel(), np.roll(row, -1, axis=1).ravel()
    faces = [np.column_stack((a, b, a + sides)), np.column_stack((b, b + sides, a + sides))]
    for first, flip in ((0, False), ((len(path) - 1) * sides, True)):
        fan = np.column_stack((np.zeros(sides - 2, int), np.arange(2, sides), np.arange(1, sides - 1))) + first
        faces.append(fan[:, ::-1] if flip else fan)
    return TriMesh(verts, np.vstack(faces))


def _curve(p0, d0, p1, d1, n=24) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n)[:, None]
    reach = np.linalg.norm(p1 - p0)
    return ((2 * s**3 - 3 * s**2 + 1) * p0 + (s**3 - 2 * s**2 + s) * reach * d0
            + (3 * s**2 - 2 * s**3) * p1 + (s**3 - s**2) * reach * d1)


def joined_vessels(common: TriMesh, internal: TriMesh, jugular: TriMesh) -> dict[str, TriMesh]:
    """The stretches the atlas lacks: the carotid between its two parts, and the jugular on up beside it to where the
    internal carotid is well under the jaw. In the atlas's frame, before any warp."""
    p0, d0, r0 = _end(common, top=True)
    p1, d1, r1 = _end(internal, top=False)
    carotid = _curve(p0 - 2.0 * d0, d0, p1 + 2.0 * d1, d1)
    j0, dj, rj = _end(jugular, top=True)
    low = internal.vertices[:, 2] < p1[2] + 30.0
    levels = np.arange(p1[2] + 6.0, p1[2] + 28.0, 6.0)
    upper = np.array([internal.vertices[low & (np.abs(internal.vertices[:, 2] - z) < 4.0)].mean(axis=0) for z in levels])
    guide = np.vstack((carotid[carotid[:, 2] > j0[2] + 10.0], upper))
    beside = j0 - carotid[int(np.argmin(np.abs(carotid[:, 2] - j0[2])))]
    beside[2] = 0.0
    outer = np.linalg.norm(beside) * np.array([np.sign(j0[0]), -1.0, 0.0]) / np.sqrt(2)  # to the side and in front
    share = np.clip((guide[:, 2:] - j0[2]) / 30.0, 0.0, 1.0)
    path = np.vstack((j0 - 2.0 * dj, j0, guide + (1.0 - share) * beside + share * outer))
    even = np.linspace(0.0, 1.0, 30)
    arc = np.insert(np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1)), 0, 0.0)
    path = np.column_stack([np.interp(even, arc / arc[-1], path[:, k]) for k in range(3)])
    for _ in range(4):
        path[1:-1] = (path[:-2] + 2 * path[1:-1] + path[2:]) / 4
    return {"carotid artery (authored join)": tube(carotid, np.linspace(r0, r1, len(carotid))),
            "internal jugular vein (authored continuation)": tube(path, np.full(len(path), rj))}


def smooth_map(rest: np.ndarray, posed: np.ndarray, count: int = 900):
    """A thin-plate map through the skin: ``rest`` vertices to where the record has them."""
    pick = np.unique(np.linspace(0, len(rest) - 1, min(count, len(rest))).round().astype(int))
    spline = RBFInterpolator(rest[pick] * 1000, (posed - rest)[pick], kernel="thin_plate_spline", smoothing=1.0)
    return lambda points: points + spline(points * 1000)


def rigid(carry):
    """The rigid motion closest to ``carry`` on the points it is given."""
    def move(points):
        moved = carry(points)
        a, b = points - points.mean(axis=0), moved - moved.mean(axis=0)
        u, _, vt = np.linalg.svd(a.T @ b)
        flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
        return a @ (u @ flip @ vt) + moved.mean(axis=0)

    return move


def heldout_summary(errors: dict[str, float]) -> dict:
    """Held-out errors in front of and beside the neck, where a probe goes, and behind it."""
    split = {"front and sides": [], "back": []}
    for name, error in errors.items():
        split["back" if abs(int(name.rsplit("_", 1)[1])) > 120 else "front and sides"].append(error)
    return {part: {"n_heldout": len(rows), "mean_mm": float(np.mean(rows)), "max_mm": float(np.max(rows))}
            for part, rows in split.items()}


def neck_parts(reader: Any, registration: NeckRegistration, skin_tree: cKDTree, skin_points: np.ndarray,
               skin_normals: np.ndarray):
    """Every drawn part on the reference body, in millimetres: (name, tissue, rigid, mesh)."""
    def placed(mesh):
        warped = mesh.copy_with_vertices(registration.warp(mesh.vertices))
        return contain_bone_inside_skin(warped, skin_tree, skin_points, skin_normals)[0]

    for name, element in NECK_BONE_IDS.items():
        yield name, "bone", True, placed(reader.load_obj(element))
    for name, element in NECK_AIRWAY_IDS.items():
        yield name, "cartilage", name != "trachea", placed(reader.load_obj(element))
    for side in ("left", "right"):
        for name, element in NECK_MUSCLE_IDS[side].items():
            tissue = "muscle" if name in OVER_THE_VESSELS else "deep muscle"
            yield f"{side} {name}", tissue, False, placed(reader.load_obj(element))
        vessels = {name: reader.load_obj(element) for name, element in NECK_VESSEL_IDS[side].items()}
        vessels |= joined_vessels(*(vessels[n] for n in ("common carotid artery", "internal carotid artery",
                                                          "internal jugular vein")))
        for name, mesh in vessels.items():
            yield f"{side} {name}", "vein" if "vein" in name else "artery", False, placed(mesh)

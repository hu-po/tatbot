#!/usr/bin/env python3
"""A study tool for fiducial print layouts: generate candidate prints and score them in synthetic camera views.

Beside the drawing path, never in it: nothing here is read by the session, the compile or the stencil reference
format. A layout is a list of square AprilTag markers (id, side and top-left corner in the print's mm, x right, y
down) on a print of a given size. A view is a pinhole camera (intrinsics, pose) looking at the print laid on a
surface: the flat sheet, or a strip wrapped round a forearm model. The print is rendered as a skin transfer
(the compile's marker model colours), seen through the camera with its optics' blur and sensor noise, and read
by the rig's own detector (scripts/vision/fiducials, FiducialDetector) restricted to the print's ids.

Scores per view: the markers in frame, the markers decoded, false ids, the decoded corners' error, and the error
of the print's placement recovered from the decoded corners alone (a planar pose for a flat sheet; for a curved
strip, a smooth map from print to space fitted to the decoded corners), measured over a patch.

    python3 fiducial_layout_study.py --help
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

_LIB = Path(__file__).resolve().parents[2] / "scripts" / "lib"
if str(_LIB) not in sys.path:
    sys.path.insert(0, str(_LIB))
from tatbot_paths import bootstrap  # noqa: E402

REPO = bootstrap()

from fiducials import stencil  # noqa: E402
from fiducials.config import FAMILY_CAPACITY, load_inventory  # noqa: E402
from fiducials.config import REPO as _CONFIG_REPO  # noqa: E402
from fiducials.detector import tag_dictionary  # noqa: E402
from stencil_tile import DPI, PPM, SHRINK_MM  # noqa: E402

FAMILY = "apriltag_16h5"
CODES = FAMILY_CAPACITY
CODES_16H5 = FAMILY_CAPACITY[FAMILY]
STENCIL_36H11_FROM = 100         # a stencil's 36h11 ids start here: the rig's own tags (cube, palette, cup) sit below
SKIN_RGB = (170, 158, 135)       # ros/tatbot_ink markers.py model: the silicone skin
TRANSFER_RGB = (116, 100, 95)    # and the stencil transfer's black on it
INK_RGB = (0, 0, 0)              # a stroke whose ink names no colour (ros/tatbot_ink markers.py)
SMEAR_MM = 1.0                   # the ink smeared beside a mark (stack.yaml page.markers.model ink_bleed_m)


# ---- layouts -------------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Marker:
    tag_id: int
    side_mm: float
    x_mm: float          # top-left corner of the upright marker
    y_mm: float
    role: str = "marker"
    family: str = ""     # empty: the layout's family (a sheet may mix families, each marker's id unique over it)

    def corners_mm(self) -> np.ndarray:
        x, y, s = self.x_mm, self.y_mm, self.side_mm
        return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], float)


@dataclasses.dataclass(frozen=True)
class Layout:
    name: str
    sheet_mm: tuple[float, float]
    markers: tuple[Marker, ...]
    family: str = FAMILY
    note: str = ""

    @property
    def ids(self) -> frozenset[int]:
        return frozenset(m.tag_id for m in self.markers)

    def family_of(self, m: Marker) -> str:
        return m.family or self.family

    def by_family(self) -> dict[str, "Layout"]:
        """The sheet as one single-family layout per family on it (the rig's reader holds one family a print)."""
        out: dict[str, list[Marker]] = {}
        for m in self.markers:
            out.setdefault(self.family_of(m), []).append(m)
        return {f: Layout(self.name, self.sheet_mm, tuple(dataclasses.replace(m, family="") for m in ms), f, self.note)
                for f, ms in out.items()}

    def check(self) -> None:
        if len(self.ids) != len(self.markers):
            raise ValueError(f"{self.name}: ids repeat on the sheet")
        taken = rig_ids()
        for m in self.markers:
            family = self.family_of(m)
            if family not in CODES:
                raise ValueError(f"{self.name}: unsupported family {family!r}")
            if not 0 <= m.tag_id < CODES[family]:
                raise ValueError(f"{self.name}: {family.removeprefix('apriltag_')} has {CODES[family]} codes")
            if m.tag_id in taken.get(family, {}):
                raise ValueError(f"{self.name}: {family} id {m.tag_id} is the rig's own ({taken[family][m.tag_id]})")
        boxes = [(m.x_mm, m.y_mm, m.x_mm + m.side_mm, m.y_mm + m.side_mm) for m in self.markers]
        w, h = self.sheet_mm
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            if x0 < -1e-6 or y0 < -1e-6 or x1 > w + 1e-6 or y1 > h + 1e-6:
                raise ValueError(f"{self.name}: marker {self.markers[i].tag_id} leaves the sheet")
            for a0, b0, a1, b1 in boxes[i + 1:]:
                if x0 < a1 - 1e-6 and a0 < x1 - 1e-6 and y0 < b1 - 1e-6 and b0 < y1 - 1e-6:
                    raise ValueError(f"{self.name}: markers overlap")

    def as_json(self) -> dict:
        return {"name": self.name, "family": self.family, "sheet_mm": list(self.sheet_mm), "note": self.note,
                "markers": [dataclasses.asdict(m) for m in self.markers]}


def _inventory_path() -> Path:
    stated = os.environ.get("TATBOT_FIDUCIAL_CONFIG")
    if stated:
        return Path(stated)
    private = _CONFIG_REPO / "config" / "fiducials.json"
    return private if private.is_file() else _CONFIG_REPO / "config" / "examples" / "fiducials.json"


def rig_ids() -> dict[str, dict[int, str]]:
    """family -> id -> the target that carries it, for every tag the rig itself wears (config/fiducials.json, or
    TATBOT_FIDUCIAL_CONFIG / config/examples/fiducials.json where no deployment inventory exists: the end-effector
    cubes, the palette, the rinse cup). A stencil must not print one of these: the page observer and the station
    would each take the other's marker for its own."""
    inventory = load_inventory(_inventory_path())
    return {
        family: {tag_id: ", ".join(inventory.owners(tag_id, family)) for tag_id in sorted(ids)}
        for family, ids in inventory.ids_by_family().items()
    }


def from_tile(tile: dict, name: str) -> Layout:
    """A layout from a stencil reference's tile.json (tatbot vision stencil generate --design fiducial-tile)."""
    markers = tuple(Marker(int(m["id"]), float(m["side_mm"]), float(m["corners_mm"][0][0]),
                           float(m["corners_mm"][0][1]), m.get("role", "marker")) for m in tile["markers"])
    return Layout(name, tuple(float(v) for v in tile["tile_mm"]), markers, tile.get("family", FAMILY),
                  tile.get("note", ""))


# ---- rendering -----------------------------------------------------------------------------------------------

def tag_bits(tag_id: int, family: str = FAMILY) -> np.ndarray:
    """The marker's cells, 0 black and 1 white, border included (6 x 6 for 16h5)."""
    dictionary = tag_dictionary(family)
    cells = dictionary.markerSize + 2
    draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    return (draw(dictionary, tag_id, cells) > 127).astype(np.uint8)


@dataclasses.dataclass(frozen=True)
class Transfer:
    """What a thermal stencil and its transfer onto skin do to a print. bleed_mm: the black's edge moved outward
    (negative: a faint transfer, eaten back). round_mm: corners rounded and cells narrower than about twice this
    closed or opened (the sigma of the smoothing the edge is re-cut from). soft_mm: the edge's softness. mottle:
    the black's unevenness, as a share of its contrast (low-passed at 0.5 mm). dropout: the share of the sheet
    where the transfer did not take at all, in blobs 1 to 3 mm across."""
    bleed_mm: float = 0.0
    round_mm: float = 0.0
    soft_mm: float = 0.0
    mottle: float = 0.0
    dropout: float = 0.0
    seed: int = 0

    def cover(self, black: np.ndarray, ppm: float) -> np.ndarray:
        """The transfer's coverage (0..1) from the print's black mask (0 or 1)."""
        rng = np.random.default_rng(self.seed)
        cover = black.astype(np.float32)
        if self.round_mm > 0 or self.bleed_mm:
            sigma = max(self.round_mm, 0.05) * ppm
            smooth = cv2.GaussianBlur(cover, (0, 0), sigma)
            # A straight edge smoothed at sigma crosses level L at a distance sigma * z(L) from where it was.
            level = 0.5 * (1 - math.erf(self.bleed_mm * ppm / (sigma * math.sqrt(2))))
            cover = (smooth > np.clip(level, 0.02, 0.98)).astype(np.float32)
        if self.soft_mm > 0:
            cover = cv2.GaussianBlur(cover, (0, 0), self.soft_mm * ppm)
        if self.mottle > 0:
            field = cv2.GaussianBlur(rng.normal(0, 1, cover.shape).astype(np.float32), (0, 0), 0.5 * ppm)
            cover = cover * np.clip(1 + self.mottle * field / field.std(), 0, 1.3)
        if self.dropout > 0:
            holes = np.zeros(cover.shape, np.uint8)
            mean_area = math.pi * (1.0 * ppm) ** 2
            for _ in range(int(self.dropout * cover.size / mean_area)):
                centre = (int(rng.integers(cover.shape[1])), int(rng.integers(cover.shape[0])))
                cv2.circle(holes, centre, max(1, int(rng.uniform(0.5, 1.5) * ppm)), 1, -1)
            cover = cover * (1 - cv2.GaussianBlur(holes.astype(np.float32), (0, 0), 0.15 * ppm))
        return np.clip(cover, 0, 1)


def albedo(layout: Layout, ppm: float, *, ink: list[tuple[np.ndarray, tuple[int, int, int], float]] | None = None,
           opacity: float = 0.95, transfer: Transfer | None = None) -> np.ndarray:
    """The print as an RGB float image (0..1) at ppm px per mm: skin, the transfer's black (as `transfer` leaves
    it; clean by default), and ink laid over it in order: (polyline in print mm, its ink's RGB, its width in mm),
    at opacity."""
    w, h = layout.sheet_mm
    shape = (int(math.ceil(h * ppm)), int(math.ceil(w * ppm)))
    black = np.zeros(shape, np.uint8)
    for m in layout.markers:
        bits = tag_bits(m.tag_id, layout.family_of(m))
        px = max(1, int(round(m.side_mm * ppm)))
        tag = cv2.resize(1 - bits, (px, px), interpolation=cv2.INTER_NEAREST)
        r, c = int(round(m.y_mm * ppm)), int(round(m.x_mm * ppm))
        region = black[r:r + px, c:c + px]
        region[...] = np.maximum(region, tag[:region.shape[0], :region.shape[1]])
    cover = (transfer.cover(black, ppm) if transfer else black.astype(np.float32))[..., None]
    skin, dark = np.array(SKIN_RGB, np.float32) / 255, np.array(TRANSFER_RGB, np.float32) / 255
    out = skin + cover * (dark - skin)
    for line, rgb, width_mm in ink or ():
        thick = max(1, int(round(width_mm * ppm)))
        mask = np.zeros(shape, np.uint8)
        pts = np.round(np.asarray(line, float) * ppm * 4).astype(np.int32)   # 2 fractional bits
        cv2.polylines(mask, [pts], False, 255, thick, cv2.LINE_AA, shift=2)
        x0, y0 = np.maximum(pts.min(0) // 4 - thick, 0)
        x1, y1 = pts.max(0) // 4 + thick + 1
        cover = (mask[y0:y1, x0:x1].astype(np.float32) / 255 * opacity)[..., None]
        win = out[y0:y1, x0:x1]
        win += cover * (np.array(rgb, np.float32) / 255 - win)
    return out


@dataclasses.dataclass(frozen=True)
class Camera:
    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    blur_px: float = 0.6         # optics + demosaic, Gaussian sigma in output pixels
    noise: float = 0.01          # sensor noise, sigma in 0..1 intensity
    gain: float = 1.0            # exposure: the skin's grey level maps to gain * its albedo

    def k(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], float)


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray | None = None) -> np.ndarray:
    """camera_from_world (4x4, mm) for a camera at eye looking at target, image y away from up (default up -y:
    image x roughly along +x of the sheet)."""
    up = np.array([0.0, -1.0, 0.0]) if up is None else np.asarray(up, float)
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(-up, z) if abs(float(np.dot(up, z))) < 0.99 else np.array([1.0, 0, 0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z])
    t = -r @ eye
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = r, t
    return out


def render_flat(image: np.ndarray, ppm: float, camera: Camera, camera_from_sheet: np.ndarray,
                rng: np.random.Generator, supersample: int = 3) -> np.ndarray:
    """The print (RGB albedo at ppm, lying in its own z = 0 plane, mm) as the camera sees it: an 8-bit BGR frame."""
    k = camera.k().copy()
    k[:2] *= supersample
    k[0, 2] += (supersample - 1) / 2   # pixel centres of the fine grid onto the coarse one
    k[1, 2] += (supersample - 1) / 2
    sheet_from_px = np.diag([1 / ppm, 1 / ppm, 1.0])
    sheet_from_px[:2, 2] = 0.5 / ppm   # albedo pixel centres at (i + 0.5) / ppm mm
    h_cam = k @ camera_from_sheet[:3][:, [0, 1, 3]] @ sheet_from_px
    size = (camera.width * supersample, camera.height * supersample)
    # warpPerspective samples bilinearly: an albedo much finer than the fine grid is low-passed first, to the fine
    # grid's resolution where the print is seen most coarsely, so it is not point-sampled.
    centre = np.array([image.shape[1] / 2, image.shape[0] / 2, 1.0])
    jac = []
    for d in ((1, 0, 0), (0, 1, 0)):
        a, b = h_cam @ centre, h_cam @ (centre + d)
        jac.append(np.linalg.norm(b[:2] / b[2] - a[:2] / a[2]))
    shrink = 1 / max(min(jac), 1e-9)          # albedo px per fine px, along the more compressed axis
    if shrink > 1.5:
        image = cv2.GaussianBlur(image, (0, 0), 0.5 * shrink)
    # The skin runs on past the print (the stencil sits inside a larger skin): its edge markers keep a light margin.
    skin = tuple(float(v) / 255 for v in SKIN_RGB)
    fine = cv2.warpPerspective(np.ascontiguousarray(image[..., ::-1]), h_cam, size, flags=cv2.INTER_AREA,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=skin[::-1])
    return _sensor(fine, camera, rng)


def _sensor(fine: np.ndarray, camera: Camera, rng: np.random.Generator) -> np.ndarray:
    frame = cv2.resize(fine, (camera.width, camera.height), interpolation=cv2.INTER_AREA)
    if camera.blur_px > 0:
        frame = cv2.GaussianBlur(frame, (0, 0), camera.blur_px)
    frame = frame * camera.gain + rng.normal(0, camera.noise, frame.shape)
    return np.clip(frame * 255 + 0.5, 0, 255).astype(np.uint8)


def render_surface(image: np.ndarray, camera: Camera, camera_from_world: np.ndarray, points_world: np.ndarray,
                   normals_world: np.ndarray, rng: np.random.Generator, supersample: int = 2,
                   background: np.ndarray | None = None) -> np.ndarray:
    """A curved print seen by the camera: points_world (H x W x 3, mm) is where each albedo pixel lies, normals
    its outward normal. Forward-splatted at supersample with a z-buffer; back-facing points are dropped. Pixels the
    print does not reach show `background` (RGB 0..1; the skin's colour by default). An 8-bit BGR frame."""
    rgb = image.reshape(-1, 3)
    p = points_world.reshape(-1, 3)
    n = normals_world.reshape(-1, 3)
    r, t = camera_from_world[:3, :3], camera_from_world[:3, 3]
    pc = p @ r.T + t
    keep = (np.einsum("ij,ij->i", n @ r.T, pc) < 0) & (pc[:, 2] > 1.0)
    pc, rgb = pc[keep], rgb[keep]
    w, h = camera.width * supersample, camera.height * supersample
    u = (camera.fx * pc[:, 0] / pc[:, 2] + camera.cx) * supersample + (supersample - 1) / 2
    v = (camera.fy * pc[:, 1] / pc[:, 2] + camera.cy) * supersample + (supersample - 1) / 2
    iu, iv = np.round(u).astype(np.int64), np.round(v).astype(np.int64)
    inside = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
    flat, z, rgb = iv[inside] * w + iu[inside], pc[inside, 2], rgb[inside]
    order = np.lexsort((z, flat))                 # nearest first within each pixel
    flat, z, rgb = flat[order], z[order], rgb[order]
    first = np.ones(flat.size, bool)
    first[1:] = flat[1:] != flat[:-1]
    starts = np.flatnonzero(first)
    zmin = np.repeat(z[first], np.diff(np.append(starts, flat.size)))
    near = z <= zmin + 0.5                        # the front surface's samples only
    count = np.bincount(flat[near], minlength=w * h)
    bg = np.asarray(background if background is not None else np.array(SKIN_RGB) / 255, np.float32)
    fine = np.empty((w * h, 3), np.float32)
    fine[:] = bg
    hit = count > 0
    for c in range(3):
        total = np.bincount(flat[near], rgb[near, c], minlength=w * h)
        fine[hit, c] = total[hit] / count[hit]
    fine = fine.reshape(h, w, 3)
    # Gaps between splats inside the surface (a pixel most of whose neighbours were hit) take their neighbours'
    # mean; past the surface's edge the background stays.
    hit_f = (count.reshape(h, w) > 0).astype(np.float32)
    near_hits = cv2.boxFilter(hit_f, -1, (3, 3), normalize=False)
    gap = (hit_f == 0) & (near_hits >= 5)
    if gap.any():
        total = cv2.boxFilter(fine * hit_f[..., None], -1, (3, 3), normalize=False)
        fine[gap] = total[gap] / near_hits[gap][:, None]
    return _sensor(np.ascontiguousarray(fine[..., ::-1]), camera, rng)


# ---- reading -------------------------------------------------------------------------------------------------

def tile_of(layout: Layout):
    """The layout as the rig's stencil reader holds a print (fiducials.stencil.Tile)."""
    return stencil.tile(tile_record(layout))


def read(layout: Layout, frame_bgr: np.ndarray, camera: str) -> dict[int, np.ndarray]:
    """tag id -> corners (TL, TR, BR, BL of the upright marker, pixels) as the rig reads this print: the overhead
    as the page observer does (fiducials.stencil.overhead_reading: green and CLAHE, min side 6 px, upsampled for
    markers under 15 mm), a wrist camera as the session does (stencil.find: violet then green, min side 10 px)."""
    parts = layout.by_family()
    if list(parts) != [layout.family]:
        return {i: c for part in parts.values() for i, c in read(part, frame_bgr, camera).items()}
    t = tile_of(layout)
    if camera == "overhead":
        how = stencil.overhead_reading(t)
        reads = stencil.find_all(frame_bgr, t, how["det"], contrast=how["contrast"])
        found: dict[int, tuple[np.ndarray, float]] = {}
        for d in reads:
            if d.tag_id not in found or d.side_px > found[d.tag_id][1]:
                found[d.tag_id] = (np.asarray(d.corners_px, float), d.side_px)
        return {i: c for i, (c, _) in found.items()}
    return {i: np.asarray(c, float) for i, c in stencil.find(frame_bgr, t).items()}


def placed(found: dict[int, np.ndarray], truth_px: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """The reads whose centre lies within half a side of where the marker truly projects (a false code elsewhere
    is not a read; ros/tatbot_ink markers.py PLACED)."""
    out = {}
    for i, c in found.items():
        if i in truth_px:
            side = np.mean(np.linalg.norm(truth_px[i] - np.roll(truth_px[i], -1, 0), axis=1))
            if np.linalg.norm(c.mean(0) - truth_px[i].mean(0)) < 0.5 * side:
                out[i] = c
    return out


def consistent(layout: Layout, found: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """The reads of a real frame that lie where their neighbours say: each read marker's own four corners map the
    print to the frame near it, and a read is kept when two of its four nearest read neighbours (one, with only
    one other read) put its centre within three quarters of its side. A real frame has no truth to place a read
    against, and 16h5 turns up false codes in a rig's clutter that the print's own ids do not exclude. Nothing
    here fits the whole print to a plane: the skin may curve."""
    by_id = {m.tag_id: m for m in layout.markers}
    centre = {i: by_id[i].corners_mm().mean(0) for i in found}
    near = {i: cv2.getPerspectiveTransform(by_id[i].corners_mm().astype(np.float32), c.astype(np.float32))
            for i, c in found.items()}
    out = {}
    for i, c in found.items():
        side = np.linalg.norm(c - np.roll(c, -1, 0), axis=1).mean()
        others = sorted((j for j in found if j != i), key=lambda j: np.linalg.norm(centre[j] - centre[i]))[:4]
        votes = 0
        for j in others:
            q = near[j] @ np.array([*centre[i], 1.0])
            votes += bool(np.linalg.norm(q[:2] / q[2] - c.mean(0)) < 0.75 * side)
        if others and votes >= min(2, len(others)):
            out[i] = c
    return out


def project(camera: Camera, camera_from_world: np.ndarray, points: np.ndarray) -> np.ndarray:
    pc = points @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
    return np.stack([camera.fx * pc[:, 0] / pc[:, 2] + camera.cx, camera.fy * pc[:, 1] / pc[:, 2] + camera.cy], 1)


def in_frame(layout: Layout, camera: Camera, camera_from_sheet: np.ndarray, margin_px: float = 2.0) -> list[int]:
    out = []
    for m in layout.markers:
        c = np.c_[m.corners_mm(), np.zeros(4)]
        pc = c @ camera_from_sheet[:3, :3].T + camera_from_sheet[:3, 3]
        if (pc[:, 2] <= 0).any():
            continue
        uv = project(camera, camera_from_sheet, c)
        if ((uv >= margin_px) & (uv <= np.array([camera.width, camera.height]) - 1 - margin_px)).all():
            out.append(m.tag_id)
    return out


def planar_pose_error(layout: Layout, camera: Camera, camera_from_sheet: np.ndarray, found: dict[int, np.ndarray],
                      patch_mm: tuple[float, float, float, float]) -> dict:
    """The sheet's pose from the decoded corners alone (IPPE over all of them, refined), and how far that moves
    the patch (x0, y0, x1, y1 in print mm) from where it truly lies: max and rms over a 5 mm grid, in mm."""
    if not found:
        return {"markers": 0, "max_mm": None, "rms_mm": None}
    by_id = {m.tag_id: m for m in layout.markers}
    obj = np.concatenate([np.c_[by_id[i].corners_mm(), np.zeros(4)] for i in found])
    img = np.concatenate([found[i] for i in found])
    ok, rvec, tvec = cv2.solvePnP(obj, img, camera.k(), None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return {"markers": len(found), "max_mm": None, "rms_mm": None}
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, camera.k(), None, rvec, tvec)
    r, _ = cv2.Rodrigues(rvec)
    x0, y0, x1, y1 = patch_mm
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1e-6, 5.0), np.arange(y0, y1 + 1e-6, 5.0))
    pts = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    est = pts @ r.T + tvec.ravel()
    true = pts @ camera_from_sheet[:3, :3].T + camera_from_sheet[:3, 3]
    err = np.linalg.norm(est - true, axis=1)
    return {"markers": len(found), "max_mm": float(err.max()), "rms_mm": float(np.sqrt((err ** 2).mean()))}


def program_ink(program: dict, layout: Layout, *,
                until: int | None = None) -> list[tuple[np.ndarray, tuple[int, int, int], float]]:
    """A compiled program's strokes as (polyline in the print's mm, its ink's RGB, its width: the stroke's generation
    width and SMEAR_MM, as the compile's marker model lays it), in drawing order. The program's
    page frame is metres about the print's centre, x right and y up (ros/tatbot_ink markers.py Scene.pixels); the
    print's is mm from its top-left, y down. A closed stroke returns to its start."""
    w, h = layout.sheet_mm
    rgb = {r["id"]: tuple(r.get("rgb") or INK_RGB) for r in program.get("resources", [])}
    mark_mm = 0.9   # the 3RL's mark where a stroke states no generation width
    out = []
    strokes = [o for o in program["ops"] if o.get("op") == "stroke"]
    for op in strokes[:until]:
        pts = np.asarray(op["points_m"], float)[:, :2] * 1000.0
        if op.get("closed"):
            pts = np.vstack([pts, pts[:1]])
        width = (op.get("generation_width_m") or mark_mm / 1000) * 1000 + SMEAR_MM
        out.append((np.c_[pts[:, 0] + w / 2, h / 2 - pts[:, 1]], rgb.get(op.get("resource_id"), INK_RGB), width))
    return out


# ---- candidate prints ----------------------------------------------------------------------------------------

def _ids(count: int, family: str = FAMILY) -> list[int]:
    if family == FAMILY and count > CODES_16H5:
        raise ValueError(f"{count} markers: 16h5 has {CODES_16H5} codes, and ids are unique over a sheet")
    first = 0 if family == FAMILY else STENCIL_36H11_FROM
    return list(range(first, first + count))


def grid(name: str, sheet_mm: tuple[float, float], side_mm: float, gap_mm: float, family: str = FAMILY) -> Layout:
    """A uniform grid of side_mm markers gap_mm apart, centred on the sheet, as many as fit."""
    w, h = sheet_mm
    pitch = side_mm + gap_mm
    cols, rows = int((w + gap_mm) // pitch), int((h + gap_mm) // pitch)
    x0, y0 = (w - (cols * pitch - gap_mm)) / 2, (h - (rows * pitch - gap_mm)) / 2
    spots = [(x0 + c * pitch, y0 + r * pitch) for r in range(rows) for c in range(cols)]
    ids = _ids(len(spots), family)
    return Layout(name, sheet_mm, tuple(Marker(i, side_mm, x, y) for i, (x, y) in zip(ids, spots, strict=True)),
                  family, note=f"{family}: grid {cols} x {rows} of {side_mm:g} mm, {gap_mm:g} mm apart")


def border(name: str, sheet_mm: tuple[float, float], side_mm: float, gap_mm: float, *,
           corner_mm: float | None = None, interior: tuple[float, float] | None = None,
           family: str = FAMILY) -> Layout:
    """Markers round the sheet's edge, side_mm with at least gap_mm between them; with corner_mm, a larger marker
    in each corner (for the overhead); with interior=(side, pitch), a sparse grid inside the ring too."""
    w, h = sheet_mm
    c = corner_mm or side_mm
    spots: list[tuple[float, float, float, str]] = [(0, 0, c, "anchor"), (w - c, 0, c, "anchor"),
                                                    (0, h - c, c, "anchor"), (w - c, h - c, c, "anchor")]

    def run(length: float, fixed: float, along_x: bool) -> None:
        free = length - 2 * (c + gap_mm)
        n = max(0, int((free + gap_mm) // (side_mm + gap_mm)))
        if n == 0:
            return
        step = (free - n * side_mm) / (n + 1)
        for k in range(n):
            a = c + gap_mm + step + k * (side_mm + step)
            spots.append((a, fixed, side_mm, "marker") if along_x else (fixed, a, side_mm, "marker"))

    run(w, 0, True)
    run(w, h - side_mm, True)
    run(h, 0, False)
    run(h, w - side_mm, False)
    note = f"border of {side_mm:g} mm" + (f", {c:g} mm corners" if corner_mm else "")
    if interior:
        s, pitch = interior
        inner = (w - 2 * (side_mm + gap_mm), h - 2 * (side_mm + gap_mm))
        cols, rows = max(1, int((inner[0] - s) // pitch) + 1), max(1, int((inner[1] - s) // pitch) + 1)
        x0 = side_mm + gap_mm + (inner[0] - ((cols - 1) * pitch + s)) / 2
        y0 = side_mm + gap_mm + (inner[1] - ((rows - 1) * pitch + s)) / 2
        spots += [(x0 + i * pitch, y0 + j * pitch, s, "marker") for j in range(rows) for i in range(cols)]
        note += f", interior {cols} x {rows} of {s:g} mm at {pitch:g} mm"
    ids = _ids(len(spots), family)
    return Layout(name, sheet_mm, tuple(Marker(i, sd, x, y, role)
                                        for i, (x, y, sd, role) in zip(ids, spots, strict=True)), family,
                  note=f"{family}: {note}")


def two_size(name: str, sheet_mm: tuple[float, float], large_mm: float, small_mm: float, gap_mm: float,
             family: str = FAMILY) -> Layout:
    """Large markers in the sheet's corners and the middle of its long sides (the overhead's), and a grid of
    small ones (the wrist's) filling the rest, gap_mm clear of everything."""
    w, h = sheet_mm
    big = [(0, 0), (w - large_mm, 0), (0, h - large_mm), (w - large_mm, h - large_mm), (0, (h - large_mm) / 2),
           (w - large_mm, (h - large_mm) / 2)]
    boxes = [(x, y, x + large_mm, y + large_mm) for x, y in big]
    pitch = small_mm + gap_mm
    cols, rows = int((w + gap_mm) // pitch), int((h + gap_mm) // pitch)
    x0, y0 = (w - (cols * pitch - gap_mm)) / 2, (h - (rows * pitch - gap_mm)) / 2
    small = []
    for r in range(rows):
        for col in range(cols):
            x, y = x0 + col * pitch, y0 + r * pitch
            if all(x + small_mm + gap_mm <= a or x >= c + gap_mm or y + small_mm + gap_mm <= b or y >= d + gap_mm
                   for a, b, c, d in boxes):
                small.append((x, y))
    spots = [(x, y, large_mm, "anchor") for x, y in big] + [(x, y, small_mm, "marker") for x, y in small]
    ids = _ids(len(spots), family)
    return Layout(name, sheet_mm, tuple(Marker(i, s, x, y, role) for i, (x, y, s, role) in zip(ids, spots, strict=True)),
                  family, note=f"{family}: {len(big)} of {large_mm:g} mm and {len(spots) - len(big)} of {small_mm:g} mm")


# ---- the forearm -----------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Forearm:
    """A forearm as a twisted, tapering elliptic tube along +y from the wrist crease (y = 0) to the elbow, the
    volar (inner) midline facing +z when supinated. A strip printed flat is wrapped round it by arc length:
    print x (mm) runs round the arm from the volar midline (positive toward the thumb side, +x), print y along it.

    Pronation (negative) and supination (positive) turn the skin about the arm's axis by pronation_deg at the
    wrist, falling linearly to none at twist_length_mm (the radius turns round the ulna; the elbow does not).
    Flexion (positive) or extension bends the skin within bend_mm of the crease about the arm's transverse axis,
    the crease's side folding by flex_deg. Sizes: an adult's, wrist 56 x 38 mm, mid-forearm 72 x 58 mm."""

    wrist_mm: tuple[float, float] = (56.0, 38.0)        # full width (x) and depth (z) at the crease
    forearm_mm: tuple[float, float] = (72.0, 58.0)      # at taper_mm from the crease and beyond
    taper_mm: float = 120.0
    twist_length_mm: float = 240.0
    bend_mm: float = 25.0

    def axes(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = np.clip(y / self.taper_mm, 0, 1)
        a = (self.wrist_mm[0] + f * (self.forearm_mm[0] - self.wrist_mm[0])) / 2
        b = (self.wrist_mm[1] + f * (self.forearm_mm[1] - self.wrist_mm[1])) / 2
        return a, b

    def surface(self, s: np.ndarray, t: np.ndarray, pronation_deg: float = 0.0,
                flex_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """(points, normals) in the arm's frame for print coordinates s (round the arm, mm from the volar
        midline) and t (mm along it from the crease)."""
        y = np.asarray(t, float)
        a, b = self.axes(y)
        theta = _arc_to_angle(np.asarray(s, float), a, b)
        x, z = a * np.sin(theta), b * np.cos(theta)
        nx, nz = np.sin(theta) / a, np.cos(theta) / b          # outward normal of the ellipse (unnormalised)
        twist = np.radians(pronation_deg) * np.clip(1 - y / self.twist_length_mm, 0, 1)
        c, sn = np.cos(twist), np.sin(twist)
        x, z = c * x + sn * z, -sn * x + c * z
        nx, nz = c * nx + sn * nz, -sn * nx + c * nz
        pts = np.stack([x, y, z], -1)
        nrm = np.stack([nx, np.zeros_like(nx), nz], -1)
        if flex_deg:
            # The fold: skin within bend_mm of the crease turns about the x axis through (y = bend_mm, z = 0),
            # by flex_deg at the crease, smoothly to none at bend_mm.
            w = np.clip(1 - y / self.bend_mm, 0, 1) ** 2
            ang = np.radians(flex_deg) * w
            ca, sa = np.cos(ang), np.sin(ang)
            yy, zz = pts[..., 1] - self.bend_mm, pts[..., 2]
            pts = np.stack([pts[..., 0], ca * yy - sa * zz + self.bend_mm, sa * yy + ca * zz], -1)
            ny, nz2 = nrm[..., 1], nrm[..., 2]
            nrm = np.stack([nrm[..., 0], ca * ny - sa * nz2, sa * ny + ca * nz2], -1)
        nrm = nrm / np.linalg.norm(nrm, axis=-1, keepdims=True)
        return pts, nrm


def _arc_to_angle(s: np.ndarray, a: np.ndarray, b: np.ndarray, steps: int = 720) -> np.ndarray:
    """The ellipse angle theta (x = a sin theta, z = b cos theta) at arc length s from theta = 0, per point."""
    s, a, b = np.broadcast_arrays(s, a, b)
    out = np.empty(s.shape)
    th = np.linspace(-np.pi, np.pi, 2 * steps + 1)
    # Arc length is a smooth function of (a, b); tabulate per distinct (a, b) pair (rows of a strip share them).
    keys = np.round(np.stack([a.ravel(), b.ravel()], 1), 3)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    flat_s, flat_out = s.ravel(), out.reshape(-1)
    for k, (aa, bb) in enumerate(uniq):
        ds = np.hypot(aa * np.cos(th), bb * np.sin(th))
        arc = np.concatenate([[0], np.cumsum((ds[1:] + ds[:-1]) / 2 * np.diff(th))])
        arc -= np.interp(0.0, th, arc)
        sel = inv.ravel() == k
        flat_out[sel] = np.interp(flat_s[sel], arc, th)
    return out


def fit_surface(uv: np.ndarray, xyz: np.ndarray, degree: tuple[int, int] = (3, 2)) -> callable | None:
    """A smooth map print (u, v) mm -> space: least squares in a polynomial of degree up to degree[0] in u and
    degree[1] in v (total at most the larger), each lowered to what the points' distinct u and v values
    determine; None with too few points. Round the arm (u) the skin curves; along it (v) it barely does."""
    du = min(degree[0], len(np.unique(np.round(uv[:, 0], 1))) - 1)
    dv = min(degree[1], len(np.unique(np.round(uv[:, 1], 1))) - 1)
    if du < 0 or dv < 0:
        return None
    terms = [(i, j) for i in range(du + 1) for j in range(dv + 1) if i + j <= max(du, dv)]
    if len(uv) < len(terms) + 2:
        return None
    centre, scale = uv.mean(0), max(float(np.ptp(uv, 0).max()) / 2, 1.0)

    def design(p):
        q = (np.asarray(p, float) - centre) / scale
        return np.stack([q[:, 0] ** i * q[:, 1] ** j for i, j in terms], 1)

    coef, *_ = np.linalg.lstsq(design(uv), xyz, rcond=None)
    return lambda p: design(p) @ coef


# ---- the rig's cameras and views ------------------------------------------------------------------------------

def rig_cameras(overhead_blur: float = 0.6, wrist_blur: float = 0.8, noise: float = 0.01) -> dict[str, Camera]:
    """The colour streams the rig reads markers in. Overhead: the D555 at 1280 x 720, its live native optics
    (2026-11 calibration). The current session camera is wrist_1 (ros/tatbot_bringup/config/stack.yaml); the
    intrinsics here are from a 2026-11-10 draw's track frames, when wrist_2 was the 1280 x 720 session stream
    and wrist_1 the 640 x 360 preview stream. No lens distortion is modelled (k1 -0.05: a few
    pixels at the frame's edge, so a real frame's corners sit that far off a pinhole fit)."""
    return {
        "overhead": Camera("overhead", 1280, 720, 645.731, 644.750, 647.287, 363.202, overhead_blur, noise),
        "wrist_2": Camera("wrist_2", 1280, 720, 651.076, 650.316, 650.438, 358.052, wrist_blur, noise),
        "wrist_1": Camera("wrist_1", 640, 360, 326.214, 325.748, 316.314, 178.360, wrist_blur, noise),
    }


def _rot(axis: np.ndarray, deg: float) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(axis, float) / np.linalg.norm(axis) * np.radians(deg))[0]


def overhead_pose(sheet_mm: tuple[float, float], range_mm: float = 829.0, off_axis_deg: float = 15.7,
                  normal_deg: float = 21.9, sight_deg: float = 14.7, spin_deg: float = 90.0) -> np.ndarray:
    """camera_from_sheet for the overhead D555 as a 2026-11-10 draw's set-up measured the print: its centre
    range_mm away, off_axis_deg off the optical axis, the print's normal normal_deg from the axis and sight_deg
    from the line of sight. spin_deg turns the print in its plane (90: its long side along the image's x)."""
    d = _rot([1, 0, 0], off_axis_deg) @ np.array([0, 0, 1.0])
    # The normal (toward the camera) at normal_deg from -z, and sight_deg from -d: search its azimuth.
    best = None
    for az in np.radians(np.arange(0, 360, 0.25)):
        n = -np.array([np.sin(np.radians(normal_deg)) * np.cos(az), np.sin(np.radians(normal_deg)) * np.sin(az),
                       np.cos(np.radians(normal_deg))])
        err = abs(np.degrees(np.arccos(np.clip(n @ -d, -1, 1))) - sight_deg)
        if best is None or err < best[0]:
            best = (err, n)
    n = best[1]
    # Sheet axes: x in the plane, y = n x x so the sheet's +z (into the print) is -n.
    ref = _rot(n, spin_deg) @ np.cross(n, [0, 1.0, 0])
    x = ref - (ref @ n) * n
    x /= np.linalg.norm(x)
    z = -n
    y = np.cross(z, x)
    r = np.stack([x, y, z], 1)                   # sheet axes in camera coordinates
    w, h = sheet_mm
    out = np.eye(4)
    out[:3, :3] = r
    out[:3, 3] = d * range_mm - r @ np.array([w / 2, h / 2, 0])
    return out


def wrist_pose(point_mm: tuple[float, float], distance_mm: float, tilt_deg: float, azimuth_deg: float,
               roll_deg: float = 0.0) -> np.ndarray:
    """camera_from_sheet for a wrist camera looking at a print point from distance_mm, its optical axis tilt_deg
    from the print's normal, leaning toward azimuth_deg in the print's plane (0: from the print's -x side)."""
    p = np.array([point_mm[0], point_mm[1], 0.0])
    a, t = np.radians(azimuth_deg), np.radians(tilt_deg)
    eye = p + distance_mm * np.array([-np.cos(a) * np.sin(t), -np.sin(a) * np.sin(t), -np.cos(t)])
    pose = look_at(eye, p, up=np.array([np.sin(a), -np.cos(a), 0.0]))
    if roll_deg:
        pose[:3] = _rot([0, 0, 1], roll_deg) @ pose[:3]
    return pose


def view(layout: Layout, image: np.ndarray, ppm: float, camera: Camera, camera_from_sheet: np.ndarray,
         rng: np.random.Generator, patch_mm: tuple[float, float, float, float] | None = None) -> dict:
    """One flat view scored: markers in frame, read where printed, false or misplaced reads, corner error, and
    the patch's placement error from the read markers alone."""
    frame = render_flat(image, ppm, camera, camera_from_sheet, rng)
    truth = {m.tag_id: project(camera, camera_from_sheet, np.c_[m.corners_mm(), np.zeros(4)]) for m in layout.markers}
    framed = in_frame(layout, camera, camera_from_sheet)
    found = read(layout, frame, camera.name)
    good = placed(found, truth)
    corner = (float(np.median(np.concatenate([np.linalg.norm(good[i] - truth[i], axis=1) for i in good])))
              if good else None)
    out = {"camera": camera.name, "in_frame": len(framed), "read": len(good), "false": len(found) - len(good),
           "ids": sorted(good), "corner_px": corner}
    if patch_mm is not None:
        out["pose"] = planar_pose_error(layout, camera, camera_from_sheet, good, patch_mm)
    return out


# ---- part A: flat prints ---------------------------------------------------------------------------------------

# Fitted to a two-ink draw on the 111 x 157.5 mm silicone print (2026-11-10): the overhead read 18-21 of its 23
# markers with the arm clear; wrist_2 reads nearly all at any blur up to 3 px. wrist_1's is fitted to that draw's
# own hover frames read by this reader (a median of 15 to 16 of 23, the 18 mm markers among them), not to the
# counts the session logged: its older decoder reads about half as many in the same frames.
FITTED = {"overhead_blur": 1.0, "wrist_blur": 0.8, "wrist_1_blur": 1.2, "noise": 0.01}


def fitted_cameras() -> dict[str, Camera]:
    cams = rig_cameras(FITTED["overhead_blur"], FITTED["wrist_blur"], FITTED["noise"])
    cams["wrist_1"] = dataclasses.replace(cams["wrist_1"], blur_px=FITTED["wrist_1_blur"])
    return cams


WRIST_VIEWS = {"wrist_2": {"distance_mm": 190.0, "tilt_deg": 47.0}, "wrist_1": {"distance_mm": 215.0, "tilt_deg": 54.0}}


def score_flat(layout: Layout, cams: dict[str, Camera], *, ink=None, design_mm: tuple[float, float] | None = None,
               seed: int = 0, ppm: float = 16.0, azimuths=(0, 90, 180, 270)) -> dict:
    """The print scored by every camera: the overhead from its measured placement (overhead_pose, three in-plane turns), each
    wrist camera hovering over a 3 x 3 grid of points across the design's footprint (or the sheet's middle
    two-thirds) from four directions. Pose error is measured over the design's footprint."""
    rng = np.random.default_rng(seed)
    image = albedo(layout, ppm, ink=ink)
    w, h = layout.sheet_mm
    dw, dh = design_mm or (w * 2 / 3, h * 2 / 3)
    patch = ((w - dw) / 2, (h - dh) / 2, (w + dw) / 2, (h + dh) / 2)
    rows = {"overhead": [view(layout, image, ppm, cams["overhead"], overhead_pose(layout.sheet_mm, spin_deg=sp), rng,
                              patch) for sp in (90, 270, 0)]}
    points = [(patch[0] + fx * dw, patch[1] + fy * dh) for fy in (0.2, 0.5, 0.8) for fx in (0.2, 0.5, 0.8)]
    for name, how in WRIST_VIEWS.items():
        rows[name] = [view(layout, image, ppm, cams[name], wrist_pose(p, how["distance_mm"], how["tilt_deg"], az),
                           rng, patch) for p in points for az in azimuths]
    out = {"layout": layout.name, "markers": len(layout.markers), "note": layout.note}
    for name, views in rows.items():
        reads = np.array([v["read"] for v in views])
        errs = [v["pose"]["max_mm"] for v in views if v["pose"]["max_mm"] is not None]
        out[name] = {"read_median": float(np.median(reads)), "read_min": int(reads.min()),
                     "in_frame_median": float(np.median([v["in_frame"] for v in views])),
                     "views_under_3": int((reads < 3).sum()), "views": len(views),
                     "false": int(sum(v["false"] for v in views)),
                     "pose_max_mm_median": float(np.median(errs)) if errs else None,
                     "pose_max_mm_worst": float(np.max(errs)) if errs else None,
                     "pose_unsolved": len(views) - len(errs)}
    return out


def flat_candidates(sheet_mm: tuple[float, float] = (111.0, 157.5)) -> list[Layout]:
    """Part A's candidate prints on the bef888 sheet's 111 x 157.5 mm: uniform grids, two-size mixes, border-only
    and border-plus-interior rings, in 16h5 (30 codes a sheet) and, where a layout needs more ids, 36h11."""
    sh, wide = sheet_mm, "apriltag_36h11"
    out = [grid("grid-24", sh, 24, 6), grid("grid-18", sh, 18, 9), grid("grid-15", sh, 15, 12),
           grid("grid-12-36h11", sh, 12, 4, wide), grid("grid-15-36h11", sh, 15, 5, wide),
           two_size("two-40-14", sh, 40, 14, 6), two_size("two-30-12", sh, 30, 12, 8),
           two_size("two-36-12-36h11", sh, 36, 12, 4, wide),
           border("border-18", sh, 18, 4), border("border-14-c30", sh, 14, 4, corner_mm=30),
           border("border-12-c40", sh, 12, 4, corner_mm=40),
           border("border-18-in-12", sh, 18, 4, interior=(12, 32)),
           border("border-14-c30-in-14", sh, 14, 4, corner_mm=30, interior=(14, 36))]
    for layout in out:
        layout.check()
    return out


# ---- part B: a strip round the wrist and forearm ----------------------------------------------------------------

PATCH_B = (-25.0, 40.0, 25.0, 110.0)    # the inner-forearm patch: s from -25 to 25 mm, t 40 to 110 mm from the crease


@dataclasses.dataclass(frozen=True)
class Strip:
    """A layout printed flat and wrapped, its printed face out: print x maps to s = wrap_mm / 2 - x round the arm
    (the print's middle on the volar midline; s runs the other way so the transfer reads unmirrored from outside),
    print y to t = y along it from the crease."""
    layout: Layout

    def st(self, xy_mm: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy_mm, float)
        return np.stack([self.layout.sheet_mm[0] / 2 - xy[..., 0], xy[..., 1]], -1)


def strip_view(strip: Strip, arm: Forearm, pose: tuple[float, float], camera: Camera, camera_from_world: np.ndarray,
               image: np.ndarray, ppm: float, rng: np.random.Generator, *, depth_sigma_mm: float = 0.2,
               degree: tuple[int, int] = (3, 2)) -> dict:
    """One view of the wrapped strip: markers in frame and read, and the inner-forearm patch recovered from the
    read corners alone (each corner's pixel back-projected at its true depth plus depth_sigma_mm of noise,
    a polynomial map from (s, t) to space fitted through them) against where the patch truly lies."""
    pron, flex = pose
    h, w = image.shape[:2]
    gx, gy = np.meshgrid((np.arange(w) + 0.5) / ppm, (np.arange(h) + 0.5) / ppm)
    st = strip.st(np.stack([gx, gy], -1))
    pts, nrm = arm.surface(st[..., 0], st[..., 1], pron, flex)
    frame = render_surface(image, camera, camera_from_world, pts, nrm, rng)
    truth3, truth_px, framed = {}, {}, []
    for m in strip.layout.markers:
        c_st = strip.st(m.corners_mm())
        p3, n3 = arm.surface(c_st[:, 0], c_st[:, 1], pron, flex)
        pc = p3 @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
        facing = (np.einsum("ij,ij->i", n3 @ camera_from_world[:3, :3].T, pc) < 0).all()
        uv = project(camera, camera_from_world, p3)
        truth3[m.tag_id], truth_px[m.tag_id] = p3, uv
        if facing and (pc[:, 2] > 0).all() and ((uv >= 2) & (uv <= np.array([camera.width, camera.height]) - 3)).all():
            framed.append(m.tag_id)
    good = placed(read(strip.layout, frame, camera.name), truth_px)
    out = {"camera": camera.name, "pose": [pron, flex], "in_frame": len(framed), "read": len(good), "ids": sorted(good)}
    if not good:
        return {**out, "patch_max_mm": None, "patch_p95_mm": None}
    by_id = {m.tag_id: m for m in strip.layout.markers}
    k_inv = np.linalg.inv(camera.k())
    st_pts, xyz = [], []
    r, t = camera_from_world[:3, :3], camera_from_world[:3, 3]
    for i, px in good.items():
        depth = (truth3[i] @ r.T + t)[:, 2] + rng.normal(0, depth_sigma_mm, 4)
        rays = np.c_[px, np.ones(4)] @ k_inv.T
        cam_pts = rays * depth[:, None]
        xyz.append((cam_pts - t) @ r)                  # back to the world
        st_pts.append(strip.st(by_id[i].corners_mm()))
    fit = fit_surface(np.concatenate(st_pts), np.concatenate(xyz), degree)
    if fit is None:
        return {**out, "patch_max_mm": None, "patch_p95_mm": None}
    s0, t0, s1, t1 = PATCH_B
    ps, pt = np.meshgrid(np.linspace(s0, s1, 11), np.linspace(t0, t1, 15))
    true_patch, _ = arm.surface(ps.ravel(), pt.ravel(), pron, flex)
    err = np.linalg.norm(fit(np.c_[ps.ravel(), pt.ravel()]) - true_patch, axis=1)
    return {**out, "patch_max_mm": float(err.max()), "patch_p95_mm": float(np.percentile(err, 95))}


def band(name: str, wrap_mm: float, rows: list[tuple[float, float]], *, spine: tuple[float, float, float] | None = None,
         gap_mm: float = 4.0, family: str = FAMILY, height_mm: float = 160.0) -> Layout:
    """A strip wrap_mm round (the arm's circumference or less) and height_mm along: each row (t_mm, side_mm) a
    band of markers right round it at t_mm from the strip's top; spine (s_mm, side_mm, pitch_mm) a column along it
    from s_mm round the arm from the volar midline (to s_mm + side_mm), kept off the inner-forearm patch."""
    spots = []
    for t_mm, side in rows:
        n = int(wrap_mm // (side + gap_mm))
        if n == 0:
            raise ValueError(f"{name}: a {side:g} mm marker does not fit {wrap_mm:g} mm round")
        step = wrap_mm / n
        spots += [((k + 0.5) * step - side / 2, t_mm, side) for k in range(n)]
    if spine:
        s_mm, side, pitch = spine
        taken = [(x, y, x + sd, y + sd) for x, y, sd in spots]
        y = 0.0
        while y + side <= height_mm:
            x = wrap_mm / 2 - s_mm - side      # Strip.st: s = wrap / 2 - x, so the marker spans s_mm..s_mm + side
            if all(x + side + gap_mm <= a or x >= c + gap_mm or y + side + gap_mm <= b or y >= d + gap_mm
                   for a, b, c, d in taken):
                spots.append((x, y, side))
            y += pitch
    ids = _ids(len(spots), family)
    note = (f"{family}: " + ", ".join(f"band of {sd:g} mm at {t:g} mm" for t, sd in rows)
            + (f", spine of {spine[1]:g} mm at s {spine[0]:g} mm every {spine[2]:g} mm" if spine else ""))
    layout = Layout(name, (wrap_mm, height_mm),
                    tuple(Marker(i, sd, x, y) for i, (x, y, sd) in zip(ids, spots, strict=True)), family, note)
    layout.check()
    return layout


POSES_B = [(p, f) for p in (-60.0, -30.0, 0.0, 30.0) for f in (-40.0, 0.0, 40.0)]
DEPTH_SIGMA_MM = {"overhead": 1.5, "wrist_2": 0.2, "wrist_1": 0.25}


def forearm_cameras(arm: Forearm, pose: tuple[float, float]) -> list[tuple[str, np.ndarray]]:
    """(camera, camera_from_world) for one arm pose: each wrist camera hovering over the patch's centre as the
    session does (WRIST_VIEWS: its distance, its axis that far off the skin's normal), from the wrist's side and
    from the elbow's; the overhead 830 mm away, 20 degrees off vertical, toward the elbow."""
    p, n = arm.surface(np.array([0.0]), np.array([75.0]), *pose)
    p, n = p[0], n[0]
    e1 = np.cross(n, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    out = []
    for name, how in WRIST_VIEWS.items():
        for az in (90.0, 270.0):
            a, t = np.radians(az), np.radians(how["tilt_deg"])
            d = np.cos(t) * n + np.sin(t) * (np.cos(a) * e1 + np.sin(a) * e2)
            out.append((name, look_at(p + how["distance_mm"] * d, p, up=np.cross(d, e1))))
    centre = np.array([0.0, 75.0, 0.0])
    eye = centre + 830 * np.array([0, np.sin(np.radians(20)), np.cos(np.radians(20))])
    out.append(("overhead", look_at(eye, centre, up=np.array([0, 1.0, 0]))))
    return out


def score_strip(strip: Strip, arm: Forearm, cams: dict[str, Camera], *, ppm: float = 8.0, seed: int = 0) -> dict:
    """The strip over every pose of POSES_B and every camera: reads and the patch's error."""
    rng = np.random.default_rng(seed)
    image = albedo(strip.layout, ppm)
    views = []
    for pose in POSES_B:
        for name, cfw in forearm_cameras(arm, pose):
            views.append(strip_view(strip, arm, pose, cams[name], cfw, image, ppm, rng,
                                    depth_sigma_mm=DEPTH_SIGMA_MM[name]))
    return {"layout": strip.layout.name, "note": strip.layout.note, "markers": len(strip.layout.markers),
            "views": views}


# ---- print-ready output ----------------------------------------------------------------------------------------


def _confine_outside_repo(path: Path, *, repo: Path | None = None) -> tuple[Path, Path]:
    """Return (raw_expanded, resolved) after refusing any path inside the repository checkout."""
    root = (repo if repo is not None else REPO).resolve()
    raw = Path(path).expanduser()
    resolved = raw.resolve()
    if resolved.is_relative_to(root) or raw.parent.resolve().is_relative_to(root):
        raise ValueError(f"{path}: refusing to write inside the repository checkout ({root})")
    return raw, resolved


def check_output_file(path: Path, *, force: bool = False, repo: Path | None = None) -> Path:
    """Validate a file destination outside the repo; refuse existing files unless force is true."""
    raw, resolved = _confine_outside_repo(path, repo=repo)
    if resolved.is_dir():
        raise ValueError(f"{path}: output path is a directory")
    if not force and (resolved.exists() or raw.is_symlink()):
        raise FileExistsError(f"{path}: output file already exists (pass --force to overwrite)")
    return resolved


def check_output_dir(path: Path, *, repo: Path | None = None) -> Path:
    """Validate a directory destination outside the repo before creating or writing into it."""
    raw, resolved = _confine_outside_repo(path, repo=repo)
    if resolved.exists() and not resolved.is_dir():
        raise ValueError(f"{path}: output directory path is an existing file")
    if not resolved.exists() and raw.is_symlink():
        raise ValueError(f"{path}: output directory path is a broken symlink")
    return resolved


def print_png(layout: Layout, path: Path, dpi: int = DPI, margin_mm: float = 5.0, label: str = "", *,
              force: bool = False) -> None:
    """The layout at true scale for the stencil printer: markers black on white (their black preshrunk SHRINK_MM
    per edge, as the stencil generator prints), corner marks outside the print's corners, margin_mm round it, and
    under it a millimetre ruler as long as the print is wide (the stencil printer's app resizes a picture: the
    ruler is what says the size is true) and a label."""
    dest = check_output_file(path, force=force)
    ppm = PPM
    w, h = layout.sheet_mm
    page_w, page_h = w + 2 * margin_mm, h + 2 * margin_mm + 18
    img = np.full((round(page_h * ppm), round(page_w * ppm)), 255, np.uint8)
    for m in layout.markers:
        px = round(m.side_mm * ppm)
        tag = cv2.resize(tag_bits(m.tag_id, layout.family_of(m)) * 255, (px, px), interpolation=cv2.INTER_NEAREST)
        r, c = round((m.y_mm + margin_mm) * ppm), round((m.x_mm + margin_mm) * ppm)
        img[r:r + px, c:c + px] = tag
    k = round(SHRINK_MM * ppm)
    img = cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    x0, y0 = round(margin_mm * ppm), round(margin_mm * ppm)
    # Corner marks 2 to 4 mm outside the print's corners: a line touching a marker would join it to its edge.
    t, a, b = max(1, round(0.3 * ppm)), round(2 * ppm), round(4 * ppm)
    for cx, cy, sx, sy in ((x0, y0, -1, -1), (x0 + round(w * ppm), y0, 1, -1), (x0, y0 + round(h * ppm), -1, 1),
                           (x0 + round(w * ppm), y0 + round(h * ppm), 1, 1)):
        cv2.line(img, (cx + sx * a, cy), (cx + sx * b, cy), 0, t)
        cv2.line(img, (cx, cy + sy * a), (cx, cy + sy * b), 0, t)
    # The ruler: 6 mm under the print (past the corner marks), a tick every mm, longer at 5 and 10, numbered each 10.
    base, thin = y0 + round((h + 6) * ppm), max(1, round(0.15 * ppm))
    length = int(w // 10) * 10
    cv2.line(img, (x0, base), (x0 + round(length * ppm), base), 0, thin)
    for mm in range(length + 1):
        x = x0 + round(mm * ppm)
        cv2.line(img, (x, base), (x, base + round((3.0 if mm % 10 == 0 else 2.0 if mm % 5 == 0 else 1.2) * ppm)), 0, thin)
        if mm % 10 == 0:
            cv2.putText(img, f"{mm}" + (" mm" if mm == length else ""), (x - round(1.2 * ppm), base + round(6.5 * ppm)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.045 * ppm, 0, max(1, ppm // 20), cv2.LINE_AA)
    parts = layout.by_family()
    fam = "+".join(parts) if parts else layout.family
    text = label or f"{layout.name}  {fam}  {w:g} x {h:g} mm  {len(layout.markers)} markers"
    cv2.putText(img, text, (x0, round((margin_mm + h + 17) * ppm)), cv2.FONT_HERSHEY_SIMPLEX, 0.05 * ppm,
                0, max(1, ppm // 20), cv2.LINE_AA)
    out = cv2.resize(img, (round(page_w / 25.4 * dpi), round(page_h / 25.4 * dpi)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", out)
    if not ok:
        raise ValueError("PNG encoding failed")
    dest.write_bytes(_png_dpi(buf.tobytes(), dpi))


def _png_dpi(png: bytes, dpi: int) -> bytes:
    """The PNG with a pHYs chunk saying dpi, so a printer app prints it at true scale."""
    import struct
    import zlib
    ppm = round(dpi / 0.0254)
    body = b"pHYs" + struct.pack(">IIB", ppm, ppm, 1)
    chunk = struct.pack(">I", 9) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    return png[:33] + chunk + png[33:]     # after the 8-byte signature and the 25-byte IHDR chunk


def tile_record(layout: Layout) -> dict:
    """The layout as a stencil generator's tile record (the fields fiducials.stencil.tile reads), so a candidate
    can be scored or installed by the existing tools unchanged."""
    parts = layout.by_family()
    if len(parts) > 1:
        raise ValueError(f"{layout.name}: a tile record holds one family; write one per family (Layout.by_family)")
    family = next(iter(parts), layout.family)
    return {"layout": layout.name, "family": family, "tile_mm": list(layout.sheet_mm),
            "black_preshrink_mm": SHRINK_MM, "note": layout.note,
            "markers": [{"id": m.tag_id, "role": m.role, "side_mm": m.side_mm,
                         "corners_mm": m.corners_mm().tolist()} for m in layout.markers]}


def _load_tile(path: Path) -> Layout:
    layout = from_tile(json.loads(path.read_text()), path.stem)
    layout.check()
    return layout


def _cmd_score(args) -> int:
    out_path = check_output_file(args.out, force=args.force)
    layouts = [_load_tile(args.tile)] if args.tile else flat_candidates()
    cams = fitted_cameras()
    rows = []
    for layout in layouts:
        ink = program_ink(json.loads(args.program.read_text()), layout) if args.program else None
        rows.append(score_flat(layout, cams, ink=ink, design_mm=tuple(args.design_mm) if args.design_mm else None))
        print(json.dumps({k: rows[-1][k] for k in ("layout", "markers")}), flush=True)
    out_path.write_text(json.dumps(rows, indent=1))
    return 0


def _cmd_read(args) -> int:
    layout = _load_tile(args.tile)
    frame = cv2.imread(str(args.frame), cv2.IMREAD_COLOR)
    if frame is None:
        raise SystemExit(f"{args.frame}: not an image")
    decoded = read(layout, frame, args.camera)
    found = consistent(layout, decoded)
    print(json.dumps({"frame": str(args.frame), "camera": args.camera, "markers": len(layout.markers),
                      "read": len(found), "ids": sorted(found),
                      "decoded_elsewhere": sorted(set(decoded) - set(found))}))
    return 0


def _cmd_print(args) -> int:
    out_dir = check_output_dir(args.out)
    layouts = [layout for layout in flat_candidates() if not args.only or layout.name in args.only]
    planned = []
    for layout in layouts:
        png_path = check_output_file(out_dir / f"{layout.name}-300dpi.png", force=args.force)
        json_path = check_output_file(out_dir / f"{layout.name}.json", force=args.force)
        planned.append((layout, png_path, json_path))
    out_dir.mkdir(parents=True, exist_ok=True)
    for layout, png_path, json_path in planned:
        print_png(layout, png_path, force=args.force)
        json_path.write_text(json.dumps(tile_record(layout), indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("score", help="score a tile.json (or every Part A candidate) on the flat sheet")
    p.add_argument("--tile", type=Path, help="a stencil reference's tile.json; default: every flat candidate")
    p.add_argument("--program", type=Path, help="a compiled program.json inked over the print before scoring")
    p.add_argument("--design-mm", type=float, nargs=2, help="the design's footprint for the pose error")
    p.add_argument("--out", type=Path, required=True, help="where to write the scores (JSON)")
    p.add_argument("--force", action="store_true", help="overwrite existing output files")
    p = sub.add_parser("read", help="read a real camera frame of a candidate print, as the rig's camera would")
    p.add_argument("frame", type=Path, help="a colour frame (PNG/JPEG, BGR as OpenCV reads it)")
    p.add_argument("--tile", type=Path, required=True, help="the candidate's tile record")
    p.add_argument("--camera", choices=("overhead", "wrist_2", "wrist_1"), required=True)
    p = sub.add_parser("print", help="write the flat candidates as true-scale PNGs and tile records")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", nargs="*", help="candidate names")
    p.add_argument("--force", action="store_true", help="overwrite existing output files")
    args = parser.parse_args(argv)
    return {"score": _cmd_score, "read": _cmd_read, "print": _cmd_print}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

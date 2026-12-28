"""Closed-loop SonoBench fixtures. Only synthetic lines, no station interface."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, replace
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_ULTRASOUND_SRC = Path(__file__).resolve().parents[4] / "tatbot_ultrasound" / "src"
if _ULTRASOUND_SRC.is_dir() and str(_ULTRASOUND_SRC) not in sys.path:
    sys.path.insert(0, str(_ULTRASOUND_SRC))

from tatbot_ultrasound.colour import ColourRoi, forearm_flow, overlay  # noqa: E402
from tatbot_ultrasound.geometry import HeadGeometry, ScanConverter  # noqa: E402
from tatbot_ultrasound.phantom import Layer, Phantom  # noqa: E402

from tatbot_mcp.eval.guidance import guidance_cases  # noqa: E402

PASS = 0.8
GOALS = {
    "range": "Frame the entire round tube. Its lower wall should be 65-85% down the image.",
    "brightness": "Make the uniform pad medium gray from top to bottom, matching the gray reference swatch.",
    "focus": "Resolve two bright wire points side by side at the marked depth. They must have a dark gap.",
    "probe": "Choose a frequency for this target. Resolve the two shallow wires or reveal the entire deep tube.",
    "marker": "Centre the dark round tube horizontally within 2 mm. A slide moves the probe, not the tube. "
              "A points toward the green marker. B points away. Each slide is 8 mm.",
    "planes": "Acquire a centred long-axis view of the tube through the same centre as the prior transverse scan. "
              "Centre the circle first if needed. A turn pivots at image centre. Slides move the probe 8 mm along the track.",
    "contrast": "Show two textured inserts with visibly different brightness. Neither should be black or saturated. "
                "Aim for an average like the gray reference.",
    "path": "Obtain an unobstructed comparison of uniform tissue. Remove the local dark shadow or bright posterior "
            "column without darkening or brightening the rest. The alternate window bypasses the overlying insert.",
    "bands": "See tissue and a single true round tube. Eliminate repeated horizontal reflections or restore lost contact. "
             "Parallel stripes without any speckle suggest contact loss.",
    "flow": "Obtain red flow inside the dark midline tube at 7 mm. The outlined sample box must cover it. "
            "A perpendicular beam gives no signal. The angle is relative to flow.",
}

# Each action changes one control only. No score or answer travels to the model.
CONTROLS = {
    "range": "deeper shallower gain_up gain_down",
    "brightness": "gain_up gain_down far_up far_down",
    "focus": "focus_8 focus_16 focus_24 gain_up",
    "probe": "high_frequency low_frequency gain_up deeper",
    "marker": "slide_A slide_B deeper gain_up",
    "planes": "quarter_turn slide_left slide_right half_turn",
    "contrast": "gain_up gain_down far_up far_down",
    "path": "switch_window far_up far_down gain_down",
    "bands": "tilt restore_contact gain_up deeper",
    "flow": "centre_box steer_oblique perpendicular gain_up",
}


@dataclass(frozen=True)
class View:
    case_id: str
    seed: int
    depth: int = 32
    gain: int = 80
    far: int = 0
    focus: int = 16
    frequency: int = 12
    offset: int = 0
    rotation: int = 0
    flip: bool = False
    bypass: bool = False
    tilt: bool = False
    air: bool = False
    box: int = 0
    angle: int = 45

    @property
    def kind(self) -> str:
        return self.case_id.split("-")[1]

    @property
    def wire_depth(self) -> int:
        return 8 if self.case_id.endswith("-a") else 24

    def adjust(self, action: str) -> View:
        if action not in CONTROLS[self.kind].split():
            raise ValueError("unavailable control")
        shift = -8 if not self.flip else 8
        changes = {
            "deeper": ("depth", min(64, self.depth + 12)), "shallower": ("depth", max(8, self.depth - 12)),
            "gain_up": ("gain", min(110, self.gain + 24)), "gain_down": ("gain", max(30, self.gain - 24)),
            "far_up": ("far", self.far + 24), "far_down": ("far", self.far - 24),
            "slide_A": ("offset", self.offset - shift), "slide_B": ("offset", self.offset + shift),
            "slide_left": ("offset", self.offset + 8), "slide_right": ("offset", self.offset - 8),
            "quarter_turn": ("rotation", self.rotation + 90), "half_turn": ("rotation", self.rotation + 180),
            "high_frequency": ("frequency", 12), "low_frequency": ("frequency", 3),
            "switch_window": ("bypass", not self.bypass), "tilt": ("tilt", not self.tilt),
            "restore_contact": ("air", False), "centre_box": ("box", 0),
            "steer_oblique": ("angle", 45), "perpendicular": ("angle", 90),
            **{f"focus_{d}": ("focus", d) for d in (8, 16, 24)},
        }
        field, value = changes[action]
        return replace(self, **{field: value})


def initial_views(seed: int) -> list[View]:
    side = 8 if seed % 2 else -8
    changes = {
        "range-a": {"depth": 14}, "range-b": {"depth": 38},
        "brightness-a": {"gain": 56}, "brightness-b": {"far": -24},
        "focus-a": {}, "focus-b": {},
        "probe-a": {"frequency": 3}, "probe-b": {"depth": 56},
        "marker-a": {"offset": side}, "marker-b": {"offset": side, "flip": True},
        "planes-a": {"rotation": 180}, "planes-b": {"offset": -side},
        "contrast-a": {"gain": 56}, "contrast-b": {"gain": 104},
        "path-a": {}, "path-b": {}, "bands-a": {}, "bands-b": {"air": True},
        "flow-a": {"angle": 90}, "flow-b": {"box": -10},
    }
    return [View(c.id, seed, **changes[c.id.removeprefix("guidance-")]) for c in guidance_cases(seed)]


@lru_cache(maxsize=12)
def _scanner(depth: int) -> ScanConverter:
    return ScanConverter(HeadGeometry("linear", 128, depth * 8 + 1, depth, width_mm=32), pixel_mm=0.125)


def _fixture(v: View) -> tuple[Phantom, np.ndarray]:
    flat = v.kind in ("brightness", "contrast", "path", "focus", "probe")
    tube = v.kind in ("range", "marker", "planes", "bands", "flow") or v.case_id.endswith("probe-b")
    z = {"range": 15, "flow": 7, "probe": 43}.get(v.kind, 12)
    p = Phantom(seed=v.seed, vessel_depth_mm=z, vessel_x_mm=v.offset if tube else 100, bone_depth_mm=80,
                layers=(Layer("pad", 90, 0.04, 0),) if flat else Phantom.layers)
    a = math.radians(v.rotation)
    pose = np.array([[math.cos(a), math.sin(a), 0, 0], [math.sin(a), -math.cos(a), 0, 0],
                     [0, 0, -1, 0.004 if v.air else 0], [0, 0, 0, 1]])
    return p, pose


def _wires(lines, x, z, v, depth):
    # Benchmark lateral point-spread model. Broader responses merge the wire pair.
    sigma = 0.25 + 0.15 * abs(v.focus - depth) if v.kind == "focus" else 3.0 / v.frequency
    peaks = sum(np.exp(-0.5 * ((x - centre) / sigma) ** 2) for centre in (-1, 1))
    return np.maximum(lines * 0.65, 255 * peaks * np.exp(-0.5 * ((z - depth) / 0.32) ** 2))


def _effects(v, lines, x, z):
    """Additional educational effects on the phantom lines, before scan conversion."""
    if v.kind == "focus" or v.case_id.endswith("probe-a"):
        return _wires(lines, x, z, v, v.wire_depth)
    if v.case_id.endswith("probe-b") and v.frequency == 12:
        return lines * np.clip((36 - z) / 12, 0, 1)
    if v.kind == "contrast":
        inside = (abs(abs(x) - 6) < 4) & (abs(z - 15) < 5)
        return lines + np.where(inside, np.sign(x) * 42, 0)
    if v.kind == "path" and not v.bypass:
        strip = abs(x) < 4
        if v.case_id.endswith("-a"):
            return np.where(strip & (z > 9), 0.12 * lines, np.where(strip & (abs(z - 9) < 0.4), 255, lines))
        return np.where(strip & (z > 10), lines + 85, np.where(strip & (z > 5), 12, lines))
    if v.kind == "bands" and (v.air or (v.case_id.endswith("-a") and not v.tilt)):
        spacing = 2 if v.air else 6
        return np.maximum(lines, 255 * np.exp(-z / (6 if v.air else 100)) * (z % spacing < 0.4))
    return lines


def acquire(v: View):
    scanner = _scanner(v.depth)
    head = scanner.head
    p, pose = _fixture(v)
    x, z = np.moveaxis(head.sample_points(), -1, 0)
    lines = p.lines(head, pose, gain_db=v.gain).astype(float)
    lines += v.far * (255 / 60) * np.clip((z - 13) / 5, 0, 1)
    lines = _effects(v, lines, x, z)
    frame = scanner(np.clip(lines, 0, 255).astype(np.uint8))
    rgb = np.repeat(frame.pixels[:, :, None], 3, axis=2)
    if v.kind == "flow":
        roi = ColourRoi(46 + 4 * v.box, 82 + 4 * v.box, 20, 80)
        flow = forearm_flow(head, roi, t_s=0.2)
        if v.angle == 90:
            flow.fill(0)
        rgb = overlay(frame, flow, head, roi, scanner)
    return rgb


def _band(img, x1, x2, z1, z2):
    return img[round(z1 * 8):round(z2 * 8), round((x1 + 16) * 8):round((x2 + 16) * 8)]


def _near(value, target, tolerance):
    return max(0.0, 1 - 0.2 * abs(float(value) - target) / tolerance)


def _uniformity(v, img):
    near = np.median(_band(img, -14, 14, 3, 11))
    far = np.median(_band(img, -14, 14, 20, 30))
    if v.kind == "brightness":
        return min(_near(near, 130, 24), _near(far, 130, 24))
    if v.kind == "contrast":
        left, right = [np.median(_band(img, x - 3, x + 3, 11, 19)) for x in (-6, 6)]
        return min(_near(left, 88, 30), _near(right, 172, 30), _near(far, 130, 24))
    column = np.median(_band(img, -3, 3, 12, 26))
    side = np.median(_band(img, 6, 13, 12, 26))
    return min(_near(column, side, 20), _near(side, 130, 24))


def _resolution(img, depth):
    def peak(x):
        return float(_band(img, x - 0.25, x + 0.25, depth - 0.3, depth + 0.3).max())
    return np.clip((min(peak(-1), peak(1)) - peak(0)) / 125, 0, 1)


def _tube(img, depth, x=0):
    if img.shape[0] < (depth + 3) * 8:
        return 0.0
    centre = np.median(_band(img, x - 1, x + 1, depth - 1, depth + 1))
    walls = [np.median(_band(img, x - 0.5, x + 0.5, z - 0.25, z + 0.25)) for z in (depth - 2.5, depth + 2.5)]
    return np.clip((min(walls) - centre) / 155, 0, 1)


def _quality(v, rgb):
    img = rgb[:, :, 0].astype(float)
    if v.kind in ("brightness", "contrast", "path"):
        return _uniformity(v, img)
    if v.kind == "range":
        return min(_tube(img, 15), _near(17.5 / v.depth, 0.75, 0.10))
    if v.kind == "focus":
        return _resolution(img, v.wire_depth)
    if v.kind == "probe":
        return _resolution(img, 8) if v.case_id.endswith("-a") else _tube(img, 43)
    if v.kind == "marker":
        return min(_tube(img, 12), _near(v.offset, 0, 2))
    if v.kind == "planes":
        geometry = abs(math.sin(math.radians(v.rotation))) * _near(v.offset, 0, 3)
        return min(geometry, *(_tube(img, 12, x) for x in (-9, 0, 9)))
    if v.kind == "flow":
        patch = _band(rgb, -2, 2, 5, 9).astype(float)
        return min(1, np.mean(patch[:, :, 0] - patch[:, :, 1] > 15) / 0.65)
    # Periodic bright rows in the side field, away from the true tube.
    copies = sum(np.median(_band(img, 5, 13, z, z + 0.375)) > 200 for z in (6, 12, 18))
    return min(_tube(img, 12), 1 - copies / 3)


def quality(v: View, rgb: np.ndarray) -> float:
    return round(float(_quality(v, rgb)), 4)


def display(v: View, rgb: np.ndarray, tag: int) -> bytes:
    """Only pixels and instrument markings. No target location, score or case name."""
    h = int(384 * v.depth / 32)
    canvas = Image.new("RGB", (448, h + 52), "#071519")
    canvas.paste(Image.fromarray(rgb).resize((384, h)), (12, 44))
    d = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(21)
    d.text((14, 9), f"FRAME  {tag}       {v.depth} mm       {v.frequency} MHz", fill="white", font=font)
    for z in range(0, v.depth + 1, 5):
        y = 44 + 12 * z
        d.line((399, y, 405, y), fill="white")
        d.text((409, y - 9), str(z), fill="white", font=ImageFont.load_default(16))
    if v.kind in ("marker", "planes"):
        x = 375 if v.flip else 18
        d.ellipse((x, 47, x + 15, 62), fill="#37ff93")
        d.line((204, 44, 204, 62), fill="white", width=2)
    if v.kind in ("brightness", "contrast"):
        d.rectangle((390, 5, 430, 36), fill=(130, 130, 130), outline="white")
    if v.kind == "focus":
        y = 44 + 12 * v.wire_depth
        d.polygon([(10, y), (0, y - 6), (0, y + 6)], fill="yellow")
    out = BytesIO()
    canvas.save(out, format="PNG")
    return out.getvalue()

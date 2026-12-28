"""Unit tests for the multi-sensor transient splat bridge (`tatbot_rerun.splats`)."""

from __future__ import annotations

import zlib

import numpy as np
from tatbot_contracts import kiosk_splats as ks
from tatbot_rerun.splats import SplatBridge, bmode_points_world


class _FakePub:
    def __init__(self) -> None:
        self.payloads: list[bytes] = []

    def put(self, data: bytes) -> None:
        self.payloads.append(bytes(data))


class _FakeNode:
    def __init__(self, page_pose: np.ndarray) -> None:
        self._page = page_pose
        self.failed: set[str] = set()
        self.tr = None

    def _page_pose(self):
        return self._page


def test_bmode_projection_places_pixels_in_world():
    pixels = np.zeros((20, 20), dtype=np.uint8)
    pixels[10, 10] = 200
    picture = {"pixel_mm": 0.5, "x0_mm": -5.0, "z0_mm": 0.0}
    pose = np.eye(4)
    pose[:3, 3] = [0.1, 0.2, 0.3]
    pts, vals, depth_m = bmode_points_world(pixels, picture, pose, stride=2)
    assert len(pts) == 1
    assert int(vals[0]) == 200
    assert np.isclose(depth_m[0], 0.005, atol=1e-5)
    assert np.allclose(pts[0], [0.1, 0.2, 0.305], atol=1e-5)


def test_splat_bridge_gates_ultrasound_on_contact_and_publishes_compressed():
    page = np.eye(4)
    node = _FakeNode(page)
    bridge = SplatBridge(node, publish_hz=100.0)
    pub = _FakePub()
    bridge._pub = pub

    pixels = np.full((16, 16), 190, dtype=np.uint8)
    picture = {"pixel_mm": 0.5, "x0_mm": -4.0, "z0_mm": 0.0}
    probe_pose = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=float)

    # Probe in air -> contact below threshold -> ignored
    bridge.set_contact_share(0.0)
    assert bridge.ingest_ultrasound_frame(pixels, picture, probe_pose, page, stamp_s=10.0) == 0
    assert len(pub.payloads) == 0

    # Probe coupled -> paints into volume and publishes compressed TBSP blob
    bridge.set_contact_share(0.85)
    assert bridge.ingest_ultrasound_frame(pixels, picture, probe_pose, page, stamp_s=10.2) > 0
    assert len(pub.payloads) == 1

    # Add wrist + overhead depth points
    bridge.ingest_wrist_cloud(
        np.array([[0.0, 0.0, 0.002]], dtype=np.float32),
        np.array([[215, 170, 145]], dtype=np.uint8),
        np.eye(4),
        page,
        stamp_s=10.5,
    )
    bridge.ingest_overhead_cloud(
        np.array([[0.04, -0.03, -0.004]], dtype=np.float32),
        np.array([[150, 160, 190]], dtype=np.uint8),
        page,
        stamp_s=10.6,
    )
    raw = zlib.decompress(pub.payloads[-1])
    decoded = ks.unpack(raw)
    assert decoded["counts"]["ultrasound"] > 0
    assert decoded["counts"]["wrist"] == 1
    assert decoded["counts"]["overhead"] == 1


def test_convex_fan_mask_and_ringdown_filter():
    # Convex R45, 50 deg FOV, 60 mm depth: corners outside the fan and shallow ring-down < 1.2 mm are excluded.
    head = {"kind": "convex", "radius_mm": 45.0, "fov_deg": 50.0, "depth_mm": 60.0}
    pixels = np.full((60, 80), 210, dtype=np.uint8)
    picture = {"pixel_mm": 1.0, "x0_mm": -40.0, "z0_mm": 0.0}
    pts, vals, depth_m = bmode_points_world(pixels, picture, np.eye(4), head=head, stride=1, min_depth_mm=1.5)
    assert len(pts) > 0
    assert len(vals) == len(pts) == len(depth_m)
    # No point should have z < 1.5 mm (ring-down) or angle > 25 deg (outside fan)
    zs_mm = pts[:, 2] * 1e3
    xs_mm = pts[:, 0] * 1e3
    angles_deg = np.degrees(np.abs(np.arctan2(xs_mm, zs_mm + 45.0)))
    ranges_mm = np.hypot(xs_mm, zs_mm + 45.0) - 45.0
    assert angles_deg.max() <= 25.0 + 1e-3
    assert ranges_mm.min() >= 1.5 - 1e-3
    assert ranges_mm.max() <= 60.0 + 1e-3


def test_real_ultrasound_phantom_sweep_into_splats():
    from tatbot_ultrasound.geometry import HeadGeometry, ScanConverter
    from tatbot_ultrasound.phantom import Phantom

    head = HeadGeometry(kind="convex", lines=96, samples=256, depth_mm=45.0, radius_mm=45.0, fov_deg=49.9)
    conv = ScanConverter(head, pixel_mm=0.35)
    phantom = Phantom()
    page = np.eye(4)
    node = _FakeNode(page)
    bridge = SplatBridge(node, publish_hz=100.0)
    pub = _FakePub()
    bridge._pub = pub
    bridge.set_contact_share(0.95)

    for step in range(4):
        y_m = -0.015 + step * 0.010
        pose = np.array([[1, 0, 0, 0.0], [0, -1, 0, y_m], [0, 0, -1, 0.0], [0, 0, 0, 1.0]], dtype=float)
        lines = phantom.lines(head, pose, gain_db=80.0)
        bmode = conv(lines)
        picture = {"pixel_mm": bmode.pixel_mm, "x0_mm": bmode.x0_mm, "z0_mm": bmode.z0_mm}
        bridge.ingest_ultrasound_frame(bmode.pixels, picture, pose, page, stamp_s=100.0 + step * 0.2, head=head.as_dict())

    assert len(pub.payloads) >= 4
    decoded = ks.unpack(zlib.decompress(pub.payloads[-1]))
    assert decoded["counts"]["ultrasound"] > 100
    # All ultrasound splats lie below skin (z < 0) in page frame
    assert decoded["xyz_m"][:, 2].max() < 0.0


def test_idle_constellation_and_stickerless_probe_fallbacks():
    import json

    class _Sample:
        def __init__(self, obj: dict) -> None:
            self._raw = json.dumps(obj).encode("utf-8")

        class _Payload:
            def __init__(self, b: bytes) -> None:
                self._b = b

            def to_bytes(self) -> bytes:
                return self._b

        @property
        def payload(self):
            return self._Payload(self._raw)

    # 1. Stickerless freehand wand test (no ROS /tatbot/page, no constellation): anchors on first coupled touch.
    node = _FakeNode(None)
    bridge = SplatBridge(node, publish_hz=100.0)
    pub = _FakePub()
    bridge._pub = pub
    bridge.set_contact_share(0.9)

    pixels = np.full((16, 16), 195, dtype=np.uint8)
    picture = {"pixel_mm": 0.5, "x0_mm": -4.0, "z0_mm": 0.0}
    probe_pose = np.array([[1, 0, 0, 0.2], [0, -1, 0, 0.1], [0, 0, -1, 0.7], [0, 0, 0, 1]], dtype=float)
    assert bridge.ingest_ultrasound_frame(pixels, picture, probe_pose, None, stamp_s=50.0) > 0
    decoded = ks.unpack(zlib.decompress(pub.payloads[-1]))
    assert decoded["counts"]["ultrasound"] > 0
    assert decoded["xyz_m"][:, 2].max() < 0.0

    # 2. Idle forearm with overhead constellation stickers: constellation anchor supersedes probe anchor.
    h = 0.0075
    corners = {
        "197": [[0.2 - h, 0.1 - h, 0.7], [0.2 + h, 0.1 - h, 0.7], [0.2 + h, 0.1 + h, 0.7], [0.2 - h, 0.1 + h, 0.7]]
    }
    bridge._on_constellation(_Sample({"payload": {"source": "measured", "corners_world": corners}}))
    assert bridge._constellation_pose is not None
    assert bridge._probe_anchor is None
    assert bridge.ingest_overhead_cloud(
        np.array([[0.2, 0.1, 0.702]], dtype=np.float32),
        np.array([[170, 155, 165]], dtype=np.uint8),
        None,
        stamp_s=bridge._constellation_at + 0.1,
    ) == 1

    # 3. Temporary sticker occlusion keeps the constellation frame instead of snapping to a probe anchor.
    held = bridge.effective_page_pose(None, probe_pose=probe_pose, now_s=bridge._constellation_at + 120.0)
    np.testing.assert_allclose(held, bridge._constellation_pose)
    assert bridge._probe_anchor is None

    # 4. Once a real /tatbot/page arrives, it stays held even after explicit_page clears.
    explicit = np.eye(4)
    explicit[:3, 3] = [0.4, 0.05, 0.5]
    assert np.allclose(bridge.effective_page_pose(explicit, probe_pose=probe_pose), explicit)
    assert np.allclose(bridge.effective_page_pose(None, probe_pose=probe_pose), explicit)


def test_adaptive_speckle_floor_suppresses_high_gain_fog():
    # Simulate high-gain frame: 70% diffuse speckle at 48, 30% bright fascia/bone at 215.
    pixels = np.full((40, 40), 48, dtype=np.uint8)
    pixels[28:34, :] = 215
    picture = {"pixel_mm": 0.5, "x0_mm": -10.0, "z0_mm": 0.0}
    pts, vals, _ = bmode_points_world(pixels, picture, np.eye(4), stride=1, min_depth_mm=1.0)
    # Adaptive floor (~54) filters out all 48-level diffuse fog while preserving every 215-level bone pixel.
    assert len(pts) > 0
    assert vals.min() == 215


def test_convex_to_linear_head_switch_and_liftoff_resume():
    from tatbot_ultrasound.geometry import HeadGeometry, ScanConverter
    from tatbot_ultrasound.phantom import Phantom

    page = np.eye(4)
    node = _FakeNode(page)
    bridge = SplatBridge(node, publish_hz=100.0)
    pub = _FakePub()
    bridge._pub = pub
    phantom = Phantom()
    pose = np.array([[1, 0, 0, 0.0], [0, -1, 0, 0.0], [0, 0, -1, 0.0], [0, 0, 0, 1.0]], dtype=float)

    # 1. Start on convex head (coupled)
    convex = HeadGeometry(kind="convex", lines=64, samples=192, depth_mm=45.0, radius_mm=45.0, fov_deg=49.9)
    bmode_c = ScanConverter(convex, pixel_mm=0.4)(phantom.lines(convex, pose, gain_db=80.0))
    bridge.set_contact_share(0.9)
    assert bridge.ingest_ultrasound_frame(
        bmode_c.pixels,
        {"pixel_mm": bmode_c.pixel_mm, "x0_mm": bmode_c.x0_mm, "z0_mm": bmode_c.z0_mm},
        pose,
        page,
        stamp_s=200.0,
        head=convex.as_dict(),
    ) > 0

    # 2. Lift off into air (0% coupled) while switching heads -> ignored
    bridge.set_contact_share(0.0)
    n_before = len(pub.payloads)
    linear = HeadGeometry(kind="linear", lines=64, samples=192, depth_mm=35.0, width_mm=38.4)
    bmode_l = ScanConverter(linear, pixel_mm=0.35)(phantom.lines(linear, pose, gain_db=80.0))
    assert bridge.ingest_ultrasound_frame(
        bmode_l.pixels,
        {"pixel_mm": bmode_l.pixel_mm, "x0_mm": bmode_l.x0_mm, "z0_mm": bmode_l.z0_mm},
        pose,
        page,
        stamp_s=202.0,
        head=linear.as_dict(),
    ) == 0
    assert len(pub.payloads) == n_before

    # 3. Resume on linear head (coupled) -> seamlessly paints into the same volume
    bridge.set_contact_share(0.85)
    assert bridge.ingest_ultrasound_frame(
        bmode_l.pixels,
        {"pixel_mm": bmode_l.pixel_mm, "x0_mm": bmode_l.x0_mm, "z0_mm": bmode_l.z0_mm},
        pose,
        page,
        stamp_s=204.0,
        head=linear.as_dict(),
    ) > 0
    assert len(pub.payloads) == n_before + 1


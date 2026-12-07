"""Unit tests for the shared display-only ``tatbot.kiosk-scene/1`` contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from tatbot_contracts import kiosk_scene


class _FakeHeightField:
    extent = (-0.05, -0.05, 0.05, 0.05)

    def __init__(self, radius_m: float) -> None:
        self.radius_m = radius_m

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        return -(np.asarray(xy, float)[:, 0] ** 2) / (2.0 * self.radius_m)


class _FakeCurvedSurface:
    """Minimal PageSurface stand-in returning a smooth dome z = -x^2 / (2R)."""

    def __init__(self, radius_m: float = 0.05) -> None:
        self.height = _FakeHeightField(radius_m)


@dataclass
class _FakeRun:
    run_dir: Path
    design: str = "demo-pass"
    planned: dict[str, np.ndarray] = field(default_factory=dict)
    lines: dict[str, np.ndarray] = field(default_factory=dict)

    def on_page(self, pts: np.ndarray) -> np.ndarray:
        return np.asarray(pts, float)

    def colour(self, _op_id: str) -> tuple[int, int, int]:
        return (210, 224, 240)


def test_sample_page_grid_flat_and_curved():
    flat = kiosk_scene.sample_page_grid((0.09, 0.09), (0.06, 0.06), surface=None, nx=5, ny=5)
    assert flat["grid_nx"] == 5 and flat["grid_ny"] == 5
    assert len(flat["heights_m"]) == 25
    assert all(z == 0.0 for z in flat["heights_m"])

    curved = kiosk_scene.sample_page_grid((0.08, 0.08), (0.06, 0.06), surface=_FakeCurvedSurface(0.05), nx=5, ny=5)
    # Center (index 12) stays at z=0, edges at x=±0.04 drop by -0.04^2 / 0.1 = -0.016 m.
    assert curved["heights_m"][12] == 0.0
    assert abs(curved["heights_m"][10] - (-0.016)) < 1e-5
    assert abs(curved["heights_m"][14] - (-0.016)) < 1e-5


def test_build_plan_message_decimates_and_hides_strokes_when_idle(tmp_path: Path):
    dense = np.column_stack([np.linspace(-0.02, 0.02, 200), np.zeros(200)])
    run = _FakeRun(run_dir=tmp_path / "run-01", planned={"op-1": dense, "op-2": dense + 0.005})
    wfp = np.eye(4)

    idle_plan = kiosk_scene.build_plan_message(
        version=1,
        run=run,
        drawing=False,
        size_m=(0.092, 0.092),
        clear_m=(0.064, 0.064),
        world_from_page=wfp,
        pattern_id="stencil-abc",
    )
    assert idle_plan["schema"] == kiosk_scene.SCHEMA
    assert idle_plan["strokes"] == []
    assert idle_plan["world_from_page"] == wfp.tolist()

    draw_plan = kiosk_scene.build_plan_message(
        version=2,
        run=run,
        drawing=True,
        size_m=(0.092, 0.092),
        clear_m=(0.064, 0.064),
        world_from_page=wfp,
    )
    assert len(draw_plan["strokes"]) == 2
    assert len(draw_plan["strokes"][0]["points_m"]) < 80
    assert draw_plan["strokes"][0]["points_m"][-1] == [0.02, 0.0]


def test_build_frame_message_transforms_tcp_and_depth_hold(tmp_path: Path):
    run = _FakeRun(
        run_dir=tmp_path / "run-02",
        planned={"op-1": np.array([[0.0, 0.0], [0.01, 0.0]]), "op-2": np.array([[0.01, 0.01], [0.02, 0.01]])},
        lines={"op-1": np.array([[0.0, 0.0]])},
    )
    # Page placed at world (0.3, 0.1, 0.5) with identity rotation.
    world_from_page = np.eye(4)
    world_from_page[:3, 3] = [0.3, 0.1, 0.5]
    # TCP tip 1.5 mm below page surface (+z points down into page, so diag(1,-1,-1)).
    world_from_tcp = np.diag([1.0, -1.0, -1.0, 1.0])
    world_from_tcp[:3, 3] = [0.305, 0.102, 0.4985]

    frame = kiosk_scene.build_frame_message(
        now_s=12.5,
        plan_version=3,
        run=run,
        drawing=True,
        feedback={"op_id": "op-2", "phase": "DRAW", "arc_m": 0.004},
        safety={"estop_ok": True, "latched": False},
        trim={"m": -0.002, "used_m": -0.001, "limit_m": 0.004, "hold": True, "sample": [2, 3]},
        world_from_tcp=world_from_tcp,
        world_from_page=world_from_page,
        surface=None,
        trail=[[0.0, 0.0, 0.0, 1]],
        prev_tcp=[0.004, 0.002, -0.0015],
        dt_s=0.1,
    )
    assert frame["phase"] == "DEPTH_HOLD"
    assert frame["sim_mode"] == "depth_hold"
    assert frame["op_index"] == 1 and frame["op_total"] == 2
    assert frame["active_op_id"] == "op-2"
    assert frame["done_ops"] == ["op-1"]
    assert frame["tcp"]["pos_m"] == [0.005, 0.002, -0.0015]
    assert frame["tcp"]["depth_mm"] == 1.5
    assert frame["tcp"]["contact"] is True
    assert frame["tcp"]["speed_mms"] == 10.0
    assert frame["trim"]["held"] is True and frame["trim"]["hold"] is True
    assert frame["trim"]["sample"] == [2, 3]
    assert frame["controls"] == {
        "active": True,
        "can_trim": True,
        "can_dip": True,
        "can_continue": True,
        "can_reset": True,
    }

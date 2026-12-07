"""The station's stroke preview draws the geometry the ROS scene draws."""
import runpy
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
from tatbot_contracts import ros_scene as scene

REPO = Path(__file__).resolve().parents[2]


def test_preview_appends_the_return_edge_of_a_closed_stroke_once(monkeypatch):
    vertices = [[0.0, 0.0], [0.012, 0.0], [0.012, 0.005]]
    loop = [*vertices, vertices[0]]
    ops = [{"id": "open", "op": "stroke", "closed": False, "points_m": vertices},
           {"id": "loop", "op": "stroke", "closed": True, "points_m": vertices},
           {"id": "explicit", "op": "stroke", "closed": True, "points_m": loop}]
    monkeypatch.setenv("TATBOT_REPO", str(REPO))
    monkeypatch.setitem(sys.modules, "rerun", ModuleType("rerun"))
    preview = runpy.run_path(str(REPO / "station/bin/station-preview"))
    size = [0.1, 0.1]
    _, lines, _ = preview["strips"]({"page": {"size_m": size}, "resources": [], "ops": ops})
    for line, expected in zip(lines, [vertices, loop, loop], strict=True):
        np.testing.assert_allclose(line, scene.design_mm(expected, size))

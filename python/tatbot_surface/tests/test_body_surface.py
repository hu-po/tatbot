"""The checked-in SOMA mid surface and its baked pose rig read without Three.js or torch."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from tatbot_surface.gltf_surface import MODEL_ID, REST_SURFACE_SHA256, TOPOLOGY_SHA256, load_canonical_surface
from tatbot_surface.repo import repo_root
from tatbot_surface.rig import load_body_rig

BODIES = repo_root() / "web" / "inkmap" / "public" / "bodies"


def test_soma_mid_surface_matches_the_browser_contract():
    path = BODIES / f"{MODEL_ID}.glb"
    surface = load_canonical_surface(path)
    assert surface.vertices.shape == (36_108, 3, 3)
    assert surface.indexed_vertices.shape == (18_056, 3)
    assert surface.faces.shape == (36_108, 3)
    assert surface.sha256 == REST_SURFACE_SHA256
    promoted = replace(surface, indexed_vertices=surface.indexed_vertices.astype(np.float64))
    assert promoted.sha256 == REST_SURFACE_SHA256
    assert surface.topology_sha256 == TOPOLOGY_SHA256
    assert np.isfinite(surface.vertices).all()
    assert 1.4 <= np.ptp(surface.indexed_vertices, axis=0).max() <= 2.2


@pytest.mark.parametrize(("pose", "sites"), [
    ("reclined-left-arm-supported", ("forearm:left", "wrist:left")),
    ("reclined-left-arm-supported-relaxed", ("forearm:left",)),   # its fingers curl, a hand's length from the wrist
    ("reclined-right-arm-supported", ("forearm:right",)),
])
def test_an_arm_on_the_armrest_keeps_its_shape(pose, sites):
    """A forearm turned about its length at the elbow joint wrings its skin down to the wrist."""
    rig = load_body_rig()
    known = json.loads((repo_root() / "config/body-sites.json").read_text())["kiosk_sites"]
    standing, posed = (rig.pose_vertices[rig.pose_ids.index(name)].astype(float) for name in ("standing-neutral", pose))
    lengths = [np.linalg.norm(np.roll(skin, -1, axis=1) - skin, axis=-1) for skin in (standing, posed)]
    middle = standing.mean(axis=1)
    for site in sites:
        near = np.linalg.norm(middle - middle[known[site]["anchor"]["face"]], axis=1) < 0.10
        low, high = np.quantile((lengths[1] / lengths[0])[near], [0.01, 0.99])
        assert low > 0.8 and high < 1.25, (site, low, high)

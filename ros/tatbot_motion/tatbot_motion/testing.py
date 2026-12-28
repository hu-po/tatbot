"""Fixtures the stack's tests share: import one into a test package's conftest.py to use it there."""
from __future__ import annotations

import contextlib
from pathlib import Path

import pytest
from tatbot_description import repo_root

MARKER = "kasimir-felt-marker"
MARKER_TIP_M = (0.000957, -0.002242, 0.087247)   # its tip in the V8 as the contact-free sweep measured it, 2026-12-18
PALETTE = "merged_palette_v9"   # on the rig then: a marker session now fits the capless palette (palette_fit)


def fit_palette(patch, revision: str) -> None:
    """`revision` fitted on every checkout, as `tatbot ros palette fit` records it on the ROS owner, for `patch`'s
    life (a pytest MonkeyPatch)."""
    import palette_fit

    record = {"schema": palette_fit.SCHEMA, "revision": revision, "note": "a test's", "fitted_utc": None}
    patch.setattr(palette_fit, "load", lambda repo: record)


@contextlib.contextmanager
def marker_fitted():
    """The arm with the felt marker fitted in its V8 flexure on the hub's tool port, at its measured tip: the
    scene the station and keep-out clearances were measured in, whatever tool git's workspace seed names. The fit is
    a cartridge record, the ROS owner's own path, so the robot description renders the marker and its module; the
    palette that scene held is a palette override, the owner's path for one that is not the tool's."""
    import cartridge_fit
    import tool_spec

    section = tool_spec.parse_simple_yaml((repo_root() / tool_spec.WORKSPACE_RELPATH).read_text())["xarm"]
    record = cartridge_fit.fit(cartridge_fit.seeded(section, "xarm"), MARKER, MARKER_TIP_M, instance=None,
                               utc="2026-12-18T21:41:43Z")
    record["tips"][MARKER]["section"].pop("tool_fit")   # measured, not the datasheet's nominal
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cartridge_fit, "load", lambda repo, arm: record if arm == "xarm" else None)
        fit_palette(patch, PALETTE)
        yield record


@pytest.fixture(scope="module")
def marker_in_v8():
    """marker_fitted() for a whole test module."""
    with marker_fitted() as record:
        yield record


def palette_checkout(directory: Path, revision: str) -> Path:
    """`directory`/repo: this checkout's files linked in, an empty cap load of its own, and the palette `revision`
    fitted the ROS owner's way (palette_fit's record, in `directory`/calib), whatever tool git's seed names."""
    import palette_fit

    source, repo = repo_root(None), Path(directory) / "repo"
    for parent, skip in ((source, {"config"}), (source / "config", {"palette_load.yaml"})):
        into = repo / parent.relative_to(source)
        into.mkdir(parents=True, exist_ok=True)
        for child in parent.iterdir():
            if child.name not in skip and not (into / child.name).exists():
                (into / child.name).symlink_to(child)
    (repo / "config/palette_load.yaml").write_text("schema_version: 1\nutc: null\nslots: {}\n")
    palette_fit.fit(repo, revision, note="test checkout")
    return repo


@pytest.fixture(scope="module")
def capped_repo(tmp_path_factory):
    """A checkout with merged palette v9 fitted: its seventeen caps, for dips and the recorded sweeps."""
    return palette_checkout(tmp_path_factory.mktemp("capped"), "merged_palette_v9")


@pytest.fixture
def use_capped_palette(capped_repo, monkeypatch):
    """repo_root() and TATBOT_REPO on capped_repo for one test."""
    monkeypatch.setenv("TATBOT_REPO", str(capped_repo))
    return capped_repo

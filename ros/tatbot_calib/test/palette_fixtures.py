"""What the calibration tests share about the palette."""
from __future__ import annotations

from tatbot_description import repo_root

V9 = repo_root(None) / "urdf/merged_palette_v9.urdf"   # the palette with caps and the probe-ball camera


def observed_record(fix):
    """A synthetic fresh observation of the fixture in this checkout."""
    from tatbot_bridge.station import installed_identity

    fix.detail["palette_identity"] = installed_identity(repo_root(None))
    return fix.as_dict()

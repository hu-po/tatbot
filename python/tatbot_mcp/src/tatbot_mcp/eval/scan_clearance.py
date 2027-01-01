"""How a recorded SonoBench scan stood and how clear the arm kept, in the Sim 2 environment (``scan_replay``)."""

from __future__ import annotations

import sys
from pathlib import Path


def _replay(path):
    from tatbot_sim2 import scan_setup

    return scan_setup.clearance(path)


def _static(source, body):
    from tatbot_sim2 import scan_setup

    return scan_setup.support(source["body_placement"]["pose"], body)


def geometry_clear(row):
    """The setup could stand and the arm kept clear of it. These benchmark plans press so lightly that not even the
    lens may trip the live depth check, so no hit is allowed at all; a deployed plan's press trips it."""
    contracts = str(Path(__file__).resolve().parents[5] / "python/tatbot_contracts/src")
    if contracts not in sys.path:
        sys.path.insert(0, contracts)
    from tatbot_contracts import scan_setup

    return not row["hits"] and not scan_setup.faults({**row, "deepest_mm": 0.0})

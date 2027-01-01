"""The v7 placement reader."""

from __future__ import annotations

import copy

import pytest
from tatbot_surface.contracts import (
    ContractError,
    load_placement,
    validate_placement,
)
from tatbot_surface.repo import repo_root

EXAMPLES = repo_root() / "config" / "inkmap" / "examples"


def test_v7_placement_loads_and_old_schemas_are_generically_unsupported():
    placement = load_placement(EXAMPLES / "forearm-placement-v7.json")
    assert placement["placements"][0]["anchor"]["face"] == 7753
    for version in (1, 2, 3, 4, 5, 6):
        old = copy.deepcopy(placement)
        old["schema_version"] = version
        with pytest.raises(ContractError, match="unsupported schema/model"):
            validate_placement(old)
    broken = copy.deepcopy(placement)
    broken["body"]["topology_sha256"] = "0" * 64
    with pytest.raises(ContractError, match="unsupported schema/model"):
        validate_placement(broken)
    off_body = copy.deepcopy(placement)
    off_body["placements"][0]["anchor"]["face"] = 36_108
    with pytest.raises(ContractError, match=r"anchor.face must be in \[0,36108\)"):
        validate_placement(off_body)

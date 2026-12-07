"""Physical arm registry validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

from tatbot_cli import arms  # noqa: E402


def write_registry(root, document):
    (root / "config").mkdir(exist_ok=True)
    (root / "config/arms.json").write_text(json.dumps(document))


@pytest.mark.parametrize("field,value", [
    ("workspace_section", "other"), ("urdf_prefix", "other"),
    ("profile_ip_field", "outside/ip"), ("control_role", None),
])
def test_invalid_registry_cannot_reassign_identity(tmp_path, field, value):
    document = json.loads((REPO / "config/arms.json").read_text())
    document["arms"]["xarm"][field] = value
    write_registry(tmp_path, document)
    with pytest.raises(ValueError):
        arms.load(tmp_path)


def test_missing_registry_does_not_invent_a_default(tmp_path):
    with pytest.raises(ValueError, match="cannot read arm registry"):
        arms.load(tmp_path)

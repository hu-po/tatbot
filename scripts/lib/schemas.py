"""The artifact schema table (`config/schemas.json`).

`config/schemas.json` is the source and this module is its reader. Registered families carry
each artifact's schema and the field named by the family's `keyed_by`. The `legacy`
table maps each name written before the fold to its `[family, kind]`, so a run
directory recorded under an old name still opens: `is_schema` accepts a legacy
row exactly as it accepts the pair. Nothing here compares a date; the table is
emptied by a commit when the operator says old run directories need not open.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "config" / "schemas.json"

SURFACE = "tatbot.session-surface/1"
RECEIPT = "tatbot.receipt/1"
TRACK_READING = "tatbot.track-reading/1"


def load(path: Path = PATH) -> dict:
    return json.loads(path.read_text())


def table() -> dict:
    global _TABLE
    if _TABLE is None:
        _TABLE = load()
    return _TABLE


_TABLE = None


def resolve(schema, kind=None):
    """The `(family, kind)` a document's names resolve to, or None."""
    t = table()
    family = t["families"].get(schema)
    if family is not None:
        kind = kind if kind is not None else family.get("default_kind")
        return (schema, kind) if kind in t["kinds"].get(schema, []) else None
    row = t["legacy"].get(schema)
    return tuple(row) if row else None


def _kind_key(family):
    return table()["families"].get(family, {}).get("keyed_by", "kind")


def is_schema(document, family, kind):
    """The document carries this family and kind, or a legacy name mapping to them."""
    if not isinstance(document, dict) or not isinstance(document.get("schema"), str):
        return False
    kind_field = document.get(_kind_key(document["schema"]))
    return resolve(document["schema"], kind_field if isinstance(kind_field, str) else None) == (family, kind)


def stamp(family, kind):
    """Schema and family-specific kind field to extend with the document's fields."""
    return {"schema": family, _kind_key(family): kind}


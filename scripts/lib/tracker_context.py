"""Tracking vocabulary shared by catalogue evidence, profiles and reading rows."""
from __future__ import annotations

from dataclasses import dataclass, fields

CONTACTS = {"hover", "ink", "probe"}
MODES = {"off", "shadow", "fused"}


@dataclass(frozen=True)
class Context:
    """A tracking context. None records an unspecified stencil or tool in older evidence."""
    surface: str
    site: str
    contact: str
    stencil: str | None = None
    tool: str | None = None


CONTEXT_FIELDS = {field.name for field in fields(Context)}
OPTIONAL_FIELDS = {"stencil", "tool"}


def valid_context_value(key: str, value: object) -> bool:
    if value is None:
        return key in OPTIONAL_FIELDS
    return isinstance(value, str) and bool(value.strip()) and (key != "contact" or value in CONTACTS)

"""What a `tatbot` or `station-*` command answered, and the reading of its output."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CmdResult:
    """Normalized subprocess output."""

    code: int
    stdout: str
    stderr: str = ""

    @property
    def combined(self) -> str:
        return "\n".join(part for part in (self.stdout.strip(), self.stderr.strip()) if part).strip()


Runner = Callable[[list[str], float], CmdResult]


def last_json_object(text: str) -> dict[str, Any] | None:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


def tail(text: str, lines: int = 16) -> str:
    kept = [ln for ln in text.splitlines() if not ln.startswith("Follow it with")]
    return "\n".join(kept[-lines:])

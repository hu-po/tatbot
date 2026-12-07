"""File SHA-256 for scripts that run without tatbot_contracts on their import path."""

from __future__ import annotations

import hashlib
from pathlib import Path

_CHUNK = 1024 * 1024


def sha256_file(path) -> str:
    """Hex sha256 of a file's bytes, read in chunks rather than all at once."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()

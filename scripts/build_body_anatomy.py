#!/usr/bin/env python3
"""Build or verify the committed per-face body anatomy field from BodyParts3D 4.0.

Usage:
  uv run --no-project --with numpy --with scipy \
    --with-editable python/tatbot_contracts --with-editable python/tatbot_surface \
    python scripts/build_body_anatomy.py --archive /path/to/isa_BP3D_4.0_obj_99.zip

Pass ``--fetch`` to download the archive from the pinned BodyParts3D URL and
verify its SHA-256 before building. Pass ``--check`` to rebuild into a temporary
directory and verify byte-for-byte identity against the committed asset.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "lib"))
sys.path.insert(0, str(REPO / "python" / "tatbot_contracts" / "src"))
sys.path.insert(0, str(REPO / "python" / "tatbot_surface" / "src"))

from body_anatomy_builder import (  # noqa: E402
    BP3D_ARCHIVE_FILENAME,
    build_soma_body_anatomy,
)


def _default_cache_archive() -> Path:
    return Path.home() / ".cache" / "tatbot" / "bodyparts3d" / BP3D_ARCHIVE_FILENAME


def _default_out_dir(repo: Path) -> Path:
    return repo / "web" / "inkmap" / "public" / "bodies" / "anatomy"


def _check_outputs(expected_dir: Path, built_dir: Path) -> int:
    mismatches: list[str] = []
    for name in ("mhr-soma-v1.anatomy.bin", "mhr-soma-v1.anatomy.json", "NOTICE"):
        exp, got = expected_dir / name, built_dir / name
        if not exp.is_file():
            mismatches.append(f"missing committed file {exp}")
        elif exp.read_bytes() != got.read_bytes():
            mismatches.append(f"bytes differ for {name}")
    if mismatches:
        print("anatomy check failed:\n  " + "\n  ".join(mismatches), file=sys.stderr)
        return 1
    print("anatomy check passed: committed asset matches fresh deterministic build")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the committed SOMA body anatomy field from BodyParts3D 4.0.")
    parser.add_argument("--archive", type=Path, default=_default_cache_archive(), help="Path to isa_BP3D_4.0_obj_99.zip")
    parser.add_argument("--fetch", action="store_true", help="Download the archive from the pinned URL if missing")
    parser.add_argument("--out-dir", type=Path, default=_default_out_dir(REPO), help="Output directory")
    parser.add_argument("--check", action="store_true", help="Rebuild to a temp dir and compare byte-for-byte")
    args = parser.parse_args(argv)

    if args.check:
        with tempfile.TemporaryDirectory(prefix="tatbot-anatomy-check-") as tmp:
            build_soma_body_anatomy(REPO, args.archive, Path(tmp), fetch=args.fetch)
            return _check_outputs(args.out_dir, Path(tmp))

    json_path, bin_path = build_soma_body_anatomy(REPO, args.archive, args.out_dir, fetch=args.fetch)
    print(f"wrote {json_path}")
    print(f"wrote {bin_path}")
    print(f"wrote {args.out_dir / 'NOTICE'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

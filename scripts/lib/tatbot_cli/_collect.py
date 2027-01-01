"""Collector and body-cache workers. The caller supplies validated options as JSON."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tatbot_paths import bootstrap as configure_paths

    configure_paths()
    import tatbot_cli  # noqa: F401  (exposes the checkout’s contracts before the imports below)

from tatbot_contracts.body import (
    BodyCacheError,
    audit,
    bootstrap,
    input_hashes,
    public_refusal_code,
    write_audit_report,
)

from tatbot_cli import EXIT_OK, EXIT_USAGE


def _emit(ctx, payload: dict[str, Any]) -> None:
    if ctx.json:
        print(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    else:
        print(f"body {payload['status']}: {len(payload['assets'])} assets at {payload['cache_dir']}")
        print(f"  spec     {payload['model_spec_sha256']}")
        print(f"  revision {payload['asset_revision']}")
        print("  network  disabled by implementation")


def _refuse(
    ctx,
    action: str,
    exc: BodyCacheError,
    *,
    spec_path: Path,
    data_root: Path | None = None,
) -> int:
    code = public_refusal_code(exc.code)
    hashes = input_hashes(spec_path, data_root)
    if ctx.json:
        print(
            json.dumps(
                {
                    "status": "refused",
                    "action": action,
                    "code": code,
                    "cause_code": exc.code,
                    "detail": exc.detail,
                    "input_hashes": hashes,
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
            file=sys.stderr,
        )
    else:
        cause = f"; cause={exc.code}" if code != exc.code else ""
        print(f"tatbot body {action}: REFUSED [{code}{cause}]: {exc.detail}", file=sys.stderr)
        if hashes:
            print(f"  input hashes: {json.dumps(hashes, sort_keys=True, separators=(',', ':'))}", file=sys.stderr)
    return EXIT_USAGE


def body_bootstrap(ctx, ns, rest):
    spec_path = Path(ns.spec)
    source_dir = os.environ.get("TATBOT_BODY_SOURCE_DIR") if ns.source_dir is None else ns.source_dir
    try:
        if not source_dir:
            raise BodyCacheError("missing_source", "pass --source-dir")
        payload = bootstrap(
            spec_path,
            Path(source_dir),
            Path(ns.cache_dir),
            require_reviewed_spec=True,
        )
    except BodyCacheError as exc:
        return _refuse(ctx, "bootstrap", exc, spec_path=spec_path)
    _emit(ctx, payload)
    return EXIT_OK


def body_audit(ctx, ns, rest):
    spec_path = Path(ns.spec)
    cache_dir = Path(ns.cache_dir)
    try:
        payload = audit(spec_path, cache_dir, require_reviewed_spec=True)
        if ns.output:
            write_audit_report(payload, Path(ns.output), cache_dir)
        _emit(ctx, payload)
    except BodyCacheError as exc:
        return _refuse(ctx, "audit", exc, spec_path=spec_path, data_root=cache_dir)
    return EXIT_OK


if __name__ == "__main__":
    worker = {"bootstrap": body_bootstrap, "audit": body_audit}[sys.argv[1]]
    context = SimpleNamespace(repo=Path(__file__).resolve().parents[3], json=sys.argv[2] == "json")
    raise SystemExit(worker(context, SimpleNamespace(**json.loads(sys.argv[3])), []))

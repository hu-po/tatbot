"""body -- argument and output adapters for the shared immutable cache contract."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from tatbot_contracts.body import (
    REVIEWED_SPEC_SHA256,
    BodyCacheError,
    audit,
    bootstrap,
    input_hashes,
    public_refusal_code,
    write_audit_report,
)

from tatbot_cli import EXIT_OK, EXIT_USAGE
from tatbot_cli.registry import OFFLINE, Plan, verb

DOC = "docs/architecture.md#body-cache-verification"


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


def _common_args(parser) -> None:
    parser.add_argument("--spec", required=True, help="tracked BodyModelSpec JSON")
    parser.add_argument("--cache-dir", required=True, help="explicit destination/cache root")


def _bootstrap_args(parser) -> None:
    _common_args(parser)
    parser.add_argument(
        "--source-dir",
        help="already-downloaded allowlisted bytes (or TATBOT_BODY_SOURCE_DIR); no downloader is included",
    )


@verb(effects=('read_files', 'write_files'), visibility="public", native=True, output="json",
    noun="body",
    verb="bootstrap",
    tier=OFFLINE,
    summary="copy a pinned, pre-downloaded MHR and SOMA allowlist into an explicit verified cache",
    args=_bootstrap_args,
    example=(
        "--spec",
        "config/body-models/mhr-soma-v1.json",
        "--cache-dir",
        "/tmp/tatbot-body-cache",
        "--source-dir",
        "/tmp/tatbot-body-source",
    ),
    doc=DOC,
    invariants=(
        "Reads pre-downloaded assets from --source-dir, or from TATBOT_BODY_SOURCE_DIR when the flag is omitted.",
        f"Accepts only reviewed BodyModelSpec digest {REVIEWED_SPEC_SHA256}.",
        "Refuses mutable revisions, unlisted files, symlinks, path escapes, size or digest mismatch, and non-empty destinations.",
        "Verifies source files by size and SHA-256, then verifies the copies and marks them read-only.",
        "Copies bytes before any TorchScript, USD, NPZ, or OBJ parser can see them.",
        "JSON refusals use the plan's stable body_* code and include available input SHA-256 values.",
    ),
)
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


def _audit_args(parser) -> None:
    _common_args(parser)
    parser.add_argument("--output", help="optional directory for canonical audit.json evidence")


def _audit_effects(effects, ns, rest):
    return effects if ns.output else effects - {"write_files"}


@verb(refine_effects=_audit_effects, effects=('read_files', 'write_files'), visibility="public", native=True, output="json",
    noun="body",
    verb="audit",
    tier=OFFLINE,
    summary="read and hash every byte in an explicit MHR and SOMA cache without deserializing it",
    args=_audit_args,
    example=(
        "--spec",
        "config/body-models/mhr-soma-v1.json",
        "--cache-dir",
        "/tmp/tatbot-body-cache",
    ),
    doc=DOC,
    invariants=(
        "Read-only with respect to the cache and performs no network access or model deserialization.",
        f"Accepts only reviewed BodyModelSpec digest {REVIEWED_SPEC_SHA256}.",
        "Rejects writable cache files and cache or evidence paths inside a Git repository.",
        "The optional --output writes one read-only canonical audit.json outside the cache and refuses overwrite.",
        "JSON refusals use the plan's stable body_* code and include available input SHA-256 values.",
    ),
)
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


def _pose_synth_args(parser) -> None:
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--view", help="view with its spot and candidate poses, e.g. ultrasound.thyroid")
    query.add_argument("--target", help="target anatomical region (e.g. forearm.outer.left, forearm.inner)")
    parser.add_argument(
        "--provider",
        default="auto",
        choices=("auto", "claude", "codex", "gemini", "agy", "command", "heuristic"),
        help="agent backend (default: auto-detect local subscription CLI, fallback to heuristic)",
    )
    parser.add_argument("--model", default=None, help="optional model override for the CLI agent")
    parser.add_argument("--agent-cmd", default=None, help="shell command template when --provider=command")
    parser.add_argument("--poses", nargs="+", default=None, help="optional subset of catalog pose_ids to search")
    parser.add_argument("--max-rounds", type=int, default=5, help="maximum Generator-Critic rounds")
    parser.add_argument("--spacing-m", type=float, default=0.015, help="contact sample spacing in metres")
    parser.add_argument("--no-exposure", action="store_true", help="skip Stage 2 lowered-stroke exposure check")
    parser.add_argument("--no-backtrack", action="store_true", help="disable bounded numeric exposure backtracking")
    parser.add_argument("--out", default=None, help="output directory for trace.json and contact sheets")


@verb(
    effects=("read_files", "write_files"),
    visibility="public",
    output="json",
    noun="body",
    verb="pose-synth",
    tier=OFFLINE,
    summary="run the Generator-Critic-Orchestrator pose synthesis and exposure-backtracking loop on SOMA",
    args=_pose_synth_args,
    example=("--target", "forearm.inner", "--provider", "heuristic"),
    doc=DOC,
    audience="primary",
    disposition="offline SOMA pose authoring, visual critique, and stroke-exposure backtracking loop",
    wraps=("scripts/pose_synth.py",),
)
def body_pose_synth(ctx, ns, rest):
    cmd = [
        "uv",
        "run",
        "--project",
        ctx.path("python/tatbot_sim2"),
        "--extra",
        "viz",
        "python3",
        ctx.path("scripts/pose_synth.py"),
        "--view" if ns.view else "--target",
        ns.view or ns.target,
        "--provider",
        ns.provider,
        "--max-rounds",
        str(ns.max_rounds),
        "--spacing-m",
        str(ns.spacing_m),
    ]
    if ns.model:
        cmd.extend(["--model", ns.model])
    if ns.agent_cmd:
        cmd.extend(["--agent-cmd", ns.agent_cmd])
    if ns.poses:
        cmd.extend(["--poses", *ns.poses])
    if ns.no_exposure:
        cmd.append("--no-exposure")
    if ns.no_backtrack:
        cmd.append("--no-backtrack")
    if ns.out:
        cmd.extend(["--out", ns.out])
    if ctx.json:
        cmd.append("--json")
    cmd.extend(rest)
    return Plan(argv=cmd)


def _gown_args(parser) -> None:
    parser.add_argument("--body", action="append", help="catalog body, repeatable (default: every body)")
    parser.add_argument("--pose", action="append", help="catalog pose, repeatable (default: every one)")
    parser.add_argument("--again", action="store_true", help="simulate gowns that are already saved too")
    parser.add_argument("--pictures", default=None, help="write a picture of each gown it makes to this directory")
    parser.add_argument("--jobs", type=int, default=None, help="gowns at a time (default: a quarter of the cores)")


@verb(
    effects=("read_files", "write_files"),
    visibility="public",
    noun="body",
    verb="gown",
    tier=OFFLINE,
    summary="simulate and save the hospital gowns the simulated bodies wear, for new or edited poses and bodies",
    args=_gown_args,
    example=("--body", "reference", "--pose", "supine", "--pictures", "/tmp/gowns"),
    doc="docs/sim2/bodies.md#hospital-gown",
    disposition="cloth is simulated once per body and pose; episodes only read and cut the saved gown",
    wraps=("python/tatbot_sim2/bake_env/bake_gowns.py",),
)
def body_gown(ctx, ns, rest):
    cmd = ["uv", "run", "--locked", "--project", ctx.path("python/tatbot_sim2"), "python",
           ctx.path("python/tatbot_sim2/bake_env/bake_gowns.py")]
    for flag, values in (("--body", ns.body), ("--pose", ns.pose)):
        for value in values or ():
            cmd.extend([flag, value])
    if ns.again:
        cmd.append("--again")
    if ns.pictures:
        cmd.extend(["--pictures", ns.pictures])
    if ns.jobs:
        cmd.extend(["--jobs", str(ns.jobs)])
    return Plan(argv=[*cmd, *rest])

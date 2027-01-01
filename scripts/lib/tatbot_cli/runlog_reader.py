"""Run-log reader, liveness, retention, adoption, and fleet CLI (stdlib only).

Separated from ``scripts/lib/tatbot_runlog.py`` so workflow producers keep only
the writer and event schema while Python callers that still inspect local run
indexes share one reader/retention implementation.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import importlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def _same_file(mod, expected: Path) -> bool:
    path = getattr(mod, "__file__", None)
    if not path:
        return False
    try:
        return Path(path).resolve() == expected
    except OSError:
        return False


def _spec_matches(mod_name: str, expected: Path) -> bool:
    try:
        spec = importlib.util.find_spec(mod_name)
    except (ImportError, ValueError, ModuleNotFoundError):
        return False
    if spec is None or not spec.origin:
        return False
    try:
        return Path(spec.origin).resolve() == expected
    except OSError:
        return False


def _load_sibling_runlog():
    """Bind strictly to `../tatbot_runlog.py` from this checkout (never a decoy on PYTHONPATH)."""
    sibling = Path(__file__).resolve().parents[1] / "tatbot_runlog.py"
    existing = sys.modules.get("tatbot_runlog")
    if existing is not None:
        if _same_file(existing, sibling):
            return existing
    elif _spec_matches("tatbot_runlog", sibling):
        mod = importlib.import_module("tatbot_runlog")
        if _same_file(mod, sibling):
            return mod
    spec = importlib.util.spec_from_file_location("_tatbot_runlog_sibling", sibling)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load sibling runlog writer at {sibling}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rl = globals().get("_RL_OVERRIDE") or _load_sibling_runlog()

ADOPTED = rl.ADOPTED
ADOPTED_POLICY = rl.ADOPTED_POLICY
STRIP_STAGES = rl.STRIP_STAGES

SSH = ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
       "-o", "StrictHostKeyChecking=accept-new"]

_BOOT_TIME_CACHE: float | None = None


def log_root(cfg: dict | None = None) -> Path:
    return rl.log_root(cfg)


# --------------------------------------------------------------------------
# index reader & liveness
# --------------------------------------------------------------------------

def _index_row(line: str) -> dict:
    row = json.loads(line)
    if not isinstance(row, dict) or not isinstance(row.get("run_id"), str) or not row["run_id"]:
        raise ValueError("expected a row with a nonempty run_id")
    return row


def _read_index_lines(path: Path, *, strict: bool) -> list[str]:
    if not strict and not path.is_file():
        return []
    try:
        with path.open(encoding="utf-8", errors="strict" if strict else "replace") as stream:
            return stream.readlines()
    except FileNotFoundError:
        return []
    except Exception:
        if strict:
            raise
        return []


def index_rows(cfg: dict | None = None, limit: int | None = None, *, strict: bool = False) -> list[dict]:
    lines = _read_index_lines(rl.index_path(cfg), strict=strict)
    if limit:
        lines = lines[-limit * 4:]
    rows = []
    for line in lines:
        if not line.strip():
            continue
        try:
            rows.append(_index_row(line))
        except ValueError:
            if strict:
                raise
    return rows


def _run_order(row: dict) -> tuple[datetime, str]:
    run_id = row["run_id"]
    # Reindexed legacy artifacts have their file modification time in ended_at.
    stamp = row.get("ended_at" if row.get("schema") == "legacy" else "started_at")
    if isinstance(stamp, str):
        with contextlib.suppress(ValueError):
            start = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            return start.replace(tzinfo=start.tzinfo or timezone.utc), run_id
    with contextlib.suppress(ValueError):
        start = datetime.strptime(run_id.partition("-")[0], rl.RUN_ID_FMT)
        return start.replace(tzinfo=timezone.utc), run_id
    return datetime.min.replace(tzinfo=timezone.utc), run_id


def index_runs(cfg: dict | None = None, workflow: str | None = None, *, strict: bool = False) -> list[dict]:
    """Collapse the transition rows into one record per run, newest last."""
    merged: dict[str, dict] = {}
    for row in index_rows(cfg, strict=strict):
        rid = row.get("run_id")
        if not rid:
            continue
        merged.setdefault(rid, {}).update(row)
    runs = list(merged.values())
    if workflow:
        runs = [r for r in runs if r.get("workflow", "").startswith(workflow)]
    runs.sort(key=_run_order)
    return runs


def _boot_time() -> float | None:
    """Host boot epoch (UTC seconds) from /proc/stat btime, cached per process."""
    global _BOOT_TIME_CACHE
    if _BOOT_TIME_CACHE is not None:
        return _BOOT_TIME_CACHE
    try:
        for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines():
            if line.startswith("btime "):
                _BOOT_TIME_CACHE = float(line.split()[1])
                return _BOOT_TIME_CACHE
    except (OSError, ValueError, IndexError):
        return None
    return None


def _started_before_boot(row: dict) -> bool:
    """True when a row's started_at timestamp precedes this host's last boot (with 60s clock-skew grace)."""
    stamp = row.get("started_at")
    if not isinstance(stamp, str):
        return False
    boot = _boot_time()
    if boot is None:
        return False
    try:
        started = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return False
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    return started.timestamp() < boot - 60.0


def _pid_alive(pid, *, strict: bool = False) -> bool:
    try:
        if strict and (isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0):
            raise ValueError("run pid must be a positive integer")
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except Exception:
        if strict:
            raise
        return False


def resolve_status(row: dict, *, node: str | None = None, strict: bool = False) -> str:
    """A 'running' row only means running if it is this host, started since boot, and the pid lives."""
    status = row.get("status") or "unknown"
    if status != "running":
        return status
    if row.get("data_present") is False:
        return "pruned"
    if row.get("node") != (node or rl._node()):
        return "running (elsewhere)"
    if _started_before_boot(row):
        return "crashed (no finalize)"
    return "running" if _pid_alive(row.get("pid"), strict=strict) else "crashed (no finalize)"


def meta_status(meta: dict | None, *, node: str | None = None) -> str:
    """Resolve liveness status from a run's ``meta.json`` dict."""
    if not isinstance(meta, dict):
        return "unknown"
    node_info = meta.get("node") if isinstance(meta.get("node"), dict) else {}
    return resolve_status({
        "status": meta.get("status"),
        "node": node_info.get("hostname"),
        "pid": node_info.get("pid"),
        "started_at": meta.get("started_at"),
    }, node=node)


def live_ci_wait(meta: dict | None, *, now: float | None = None) -> dict | None:
    """Enrich a live run's recorded ``ci_wait`` with live ``elapsed_s``, or None when idle."""
    wait = meta.get("ci_wait") if isinstance(meta, dict) else None
    if not isinstance(wait, dict):
        return None
    out = dict(wait)
    since = wait.get("since")
    if isinstance(since, (int, float)) and not isinstance(since, bool):
        current = rl.time.time() if now is None else now
        out["elapsed_s"] = round(max(0.0, current - float(since)), 1)
    return out


def format_ci_wait(wait: dict) -> str:
    """Concise single-line summary of a live yield state, e.g. ``yielding to CI jetson-cuda (42.5s; unit ...)``."""
    label = str(wait.get("label") or "yielding")
    timing = []
    elapsed = wait.get("elapsed_s")
    if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
        timing.append(f"{elapsed:.1f}s")
    if wait.get("draining"):
        timing.append("draining")
    parts = [", ".join(timing)] if timing else []
    units = wait.get("units") or []
    if wait.get("suite") and units:
        parts.append(f"unit {', '.join(units)}")
    return f"{label} ({'; '.join(parts)})" if parts else label


# --------------------------------------------------------------------------
# retention & adoption
# --------------------------------------------------------------------------

def _read_meta(run_dir: Path) -> dict | None:
    return rl._read_meta(run_dir)


def _age_days(meta: dict) -> float:
    stamp = meta.get("ended_at") or meta.get("started_at")
    if not stamp:
        return 0.0
    with contextlib.suppress(Exception):
        dt = datetime.strptime(stamp[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
        return (rl._utcnow() - dt).total_seconds() / 86400.0
    return 0.0


def _path_not_deletable(run_dir: Path, root: Path, workflow: str) -> str | None:
    if run_dir.is_symlink():
        return "symlink"
    if not run_dir.is_dir():
        return "not a directory"
    if run_dir.parent.resolve() != (root / workflow).resolve():
        return "outside the workflow directory"
    if not rl.RUN_ID_RE.match(run_dir.name):
        return "name is not a run id"
    if run_dir.name == os.environ.get("TATBOT_RUN_ID"):
        return "the current run"
    if (run_dir / "KEEP").exists():
        return "KEEP marker"
    return None


def _meta_not_deletable(meta: dict | None, cfg: dict) -> str | None:
    if meta is None:
        return "meta.json unreadable"
    if meta.get("keep"):
        return "meta.keep"
    if meta.get("status") == "running":
        same_host = meta.get("node", {}).get("hostname") == rl._node()
        if same_host and _pid_alive(meta.get("node", {}).get("pid")):
            return "still running here"
        if _age_days(meta) * 24 < cfg.get("stale_running_hours", 24):
            return "recently started"
    return None


def why_not_deletable(run_dir: Path, root: Path, workflow: str, cfg: dict) -> str | None:
    """None if this directory may be deleted, else the reason it may not.

    This function is the only thing standing between the pruner and every log
    on the box, so it refuses on anything it does not positively recognise —
    including an unreadable meta.json.
    """
    reason = _path_not_deletable(run_dir, root, workflow)
    if reason:
        return reason
    return _meta_not_deletable(_read_meta(run_dir), cfg)


def _kept_by_count(candidates: list[Path], adopted: set[str], policies: dict[bool, dict]) -> set[str]:
    """The runs each group's keep_runs keeps (all of a disabled policy's), adopted runs and the
    workflow's own counted apart. Keepers are the UNION of both rules, never the intersection: a run
    is only eligible if it is both beyond the count AND beyond the age."""
    protected: set[str] = set()
    for is_adopted, policy in policies.items():
        group = [p for p in candidates if (p.name in adopted) == is_adopted]
        if policy.get("enabled") is False or policy.get("media_only"):
            protected.update(p.name for p in group)
        elif policy.get("keep_runs"):
            protected.update(p.name for p in group[-int(policy["keep_runs"]):])
    return protected


def _safe_media_pattern(pattern: str) -> bool:
    """True when `pattern` is a non-empty relative glob without `..` segments."""
    p = Path(pattern)
    return bool(p.parts) and not p.is_absolute() and ".." not in p.parts


def _inside_run(run_dir: Path, path: Path) -> bool:
    """True when `path` is a strict descendant of `run_dir` with no `..` steps or symlinked parents."""
    try:
        rel = path.relative_to(run_dir)
    except ValueError:
        return False
    return (bool(rel.parts) and ".." not in rel.parts
            and not any((run_dir / p).is_symlink() for p in rel.parents))


def _pattern_matches(run_dir: Path, pattern: str):
    """The pattern's matches in the run. One that ends in `/` selects directories only, so `*/` takes a
    run's directories and leaves the files beside them. Stated here: pathlib honours it from 3.11 on."""
    found = run_dir.glob(pattern.rstrip("/"))
    return (path for path in found if path.is_dir()) if pattern.endswith("/") else found


def _strip_stage(run_dir: Path, workflow: str, policy: dict, meta: dict, dry_run: bool,
                 verbose: bool, stage: str, taken: set[Path]) -> dict | None:
    """Delete the paths one stage names in one run (`media`, or later its `record`) and keep the rest of it.
    The marker goes in last, so a crash part way leaves the remainder for the next prune and never claims
    a strip that did not finish. `taken` is what another stage took from this run in the same pass: a dry
    run, which deletes nothing, must not count those bytes again."""
    matches = dict.fromkeys(
        path for pattern in policy.get(stage, ()) if _safe_media_pattern(pattern)
        for path in _pattern_matches(run_dir, pattern) if _inside_run(run_dir, path))
    covered = matches.keys() | taken
    paths = [path for path in matches if path not in taken and covered.isdisjoint(path.parents)]
    if not paths:
        return None
    taken.update(paths)
    size = sum(_dir_size(path) if path.is_dir() and not path.is_symlink() else path.lstat().st_size for path in paths)
    entry = {"run_id": run_dir.name, "workflow": workflow, "bytes": size,
             "status": meta.get("status"), "ended_at": meta.get("ended_at")}
    if dry_run:
        if verbose:
            print(f"prune: WOULD strip {run_dir.name} ({workflow}, {_human(size)} of {stage})",
                  file=sys.stderr)
        return entry
    try:
        for path in paths:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
        rl._atomic_write_json(run_dir / "meta.json",
                              {**meta, f"{stage}_pruned_at": rl._iso(), f"{stage}_bytes_freed": size})
    except Exception as exc:
        print(f"prune: failed to strip {run_dir}: {exc}", file=sys.stderr)
        return None
    if verbose:
        print(f"prune: stripped {run_dir.name} ({workflow}, {_human(size)} of {stage}, "
              f"ended {entry['ended_at']}, status {entry['status']})", file=sys.stderr)
    return entry


def _remove_run(run_dir: Path, workflow: str, meta: dict | None, cfg: dict, dry_run: bool,
                verbose: bool, *, index: Path | None = None) -> dict | None:
    """Delete one whole run, leaving its index row and a copy of its meta.json."""
    size = _dir_size(run_dir)
    entry = {"run_id": run_dir.name, "workflow": workflow, "bytes": size,
             "status": (meta or {}).get("status"),
             "ended_at": (meta or {}).get("ended_at")}
    if dry_run:
        if verbose:
            print(f"prune: WOULD remove {run_dir.name} "
                  f"({workflow}, {_human(size)})", file=sys.stderr)
        return entry
    try:
        pruned_dir = run_dir.parent / ".pruned"
        pruned_dir.mkdir(parents=True, exist_ok=True)
        if meta is not None:
            rl._atomic_write_json(pruned_dir / f"{run_dir.name}.meta.json", meta)
        rl._append_line(index or rl.index_path(cfg), {
            "schema_version": rl.SCHEMA_VERSION, "run_id": run_dir.name,
            "workflow": workflow, "node": rl._node(), "status": "pruned",
            "pruned_at": rl._iso(), "data_present": False, "bytes_freed": size})
        shutil.rmtree(run_dir)
    except Exception as exc:
        print(f"prune: failed to remove {run_dir}: {exc}", file=sys.stderr)
        return None
    if verbose:
        print(f"prune: removed {run_dir.name} ({workflow}, {_human(size)}, "
              f"ended {entry['ended_at']}, status {entry['status']})", file=sys.stderr)
    return entry


def _stage_days(policy: dict, meta: dict, stage: str) -> float:
    """The age at which a run loses this stage's paths; 0 keeps them. Under `media_only` a run that failed or
    did not complete waits for `failed_media_days` at either stage, and for good where that is unset."""
    days = float(policy[f"{stage}_days"])
    if not policy.get("media_only"):
        return days
    status = meta.get("status")
    if status not in ("ok", "fail", "timeout", "interrupted") or not meta.get("ended_at"):
        return 0
    summary = meta.get("summary")
    if status != "ok" or (isinstance(summary, dict) and summary.get("complete") is False):
        failed_days = policy.get("failed_media_days")
        return max(days, float(failed_days)) if failed_days else 0
    return days


def _strip_if_aged(run_dir: Path, root: Path, workflow: str, policy: dict, cfg: dict,
                   dry_run: bool, verbose: bool, stage: str, taken: set[Path]) -> dict | None:
    if _path_not_deletable(run_dir, root, workflow):
        return None
    with contextlib.ExitStack() as stack:
        mode = (fcntl.LOCK_SH if dry_run else fcntl.LOCK_EX) | fcntl.LOCK_NB
        try:
            if lock_name := policy.get("media_lock"):
                lock = stack.enter_context((run_dir / lock_name).open("rb"))
                fcntl.flock(lock, mode)
            directory = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, directory)
            fcntl.flock(directory, mode)
        except (FileNotFoundError, BlockingIOError):
            return None
        meta = _read_meta(run_dir)
        if _meta_not_deletable(meta, cfg):
            return None
        days = _stage_days(policy, meta, stage)
        if not days or _age_days(meta) < days:
            return None
        return _strip_stage(run_dir, workflow, policy, meta, dry_run, verbose, stage, taken)


def _strip_aged(runs: list[Path], root: Path, workflow: str, policy: dict, cfg: dict, deadline: float,
                dry_run: bool, verbose: bool, references: set[str]) -> list[dict]:
    """Strip each stage's paths from unpinned runs past its age window and outside its count window."""
    if policy.get("enabled") is False:
        return []
    outside = {stage: {run.name for run in runs[:-int(policy.get(f"{stage}_keep_runs", 0)) or None]}
               for stage in STRIP_STAGES if policy.get(f"{stage}_days")}
    stripped = []
    for run_dir in runs:
        if time.time() > deadline:
            break
        if run_dir.name in references:
            continue
        taken: set[Path] = set()
        for stage, names in outside.items():
            if run_dir.name not in names:
                continue
            entry = _strip_if_aged(run_dir, root, workflow, policy, cfg, dry_run, verbose, stage, taken)
            if entry:
                stripped.append(entry)
    return stripped


@contextlib.contextmanager
def _try_dir_lock(run_dir: Path, *, dry_run: bool):
    """Non-blocking flock on a run directory so pruning never deletes under an active `_locked_meta()`."""
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(run_dir, flags)
    except OSError:
        yield False
        return
    try:
        mode = (fcntl.LOCK_SH if dry_run else fcntl.LOCK_EX) | fcntl.LOCK_NB
        try:
            fcntl.flock(fd, mode)
        except BlockingIOError:
            yield False
            return
        except OSError as exc:
            if exc.errno not in (errno.EOPNOTSUPP, errno.ENOLCK, errno.EINVAL):
                yield False
                return
        yield True
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def prune(workflow: str, cfg: dict | None = None, dry_run: bool = True,
          budget_s: float | None = None, verbose: bool = True,
          *, root: Path | None = None, references: set[str] | None = None) -> list[dict]:
    """Delete the oldest runs of one workflow past its retention policy."""
    cfg = cfg or rl.load_config()
    removed: list[dict] = []
    root = Path(root).expanduser() if root is not None else rl.log_root(cfg)
    wf_dir = root / workflow
    try:
        wf_stat = os.lstat(wf_dir)
    except FileNotFoundError:
        return removed
    if stat.S_ISLNK(wf_stat.st_mode) or not stat.S_ISDIR(wf_stat.st_mode):
        return removed
    budget = budget_s if budget_s is not None else cfg.get("prune_budget_s", 20)
    deadline = time.time() + budget

    candidates = sorted(p for p in wf_dir.iterdir()
                        if p.is_dir() and not p.is_symlink() and rl.RUN_ID_RE.match(p.name))
    adopted = {p.name for p in candidates if (p / ADOPTED).is_file()}
    policies = {False: rl.retention_for(workflow, cfg), True: rl.retention_for(ADOPTED_POLICY, cfg)}
    # Starts never contact another node for citations. Only an explicit prune supplies a fresh snapshot.
    if policies[False].get("reference_reader") and references is None:
        policies[False] = {**policies[False], "enabled": False}
    references = references or set()
    cited = {p.name for p in candidates if p.name in references or p.name[-4:] in references}
    protected = _kept_by_count(candidates, adopted, policies) | cited

    for run_dir in candidates:
        if time.time() > deadline:
            if verbose:
                print(f"prune: budget reached, {len(candidates)} candidates left "
                      "for the next run", file=sys.stderr)
            break
        if run_dir.name in protected:
            continue
        with _try_dir_lock(run_dir, dry_run=dry_run) as acquired:
            if not acquired:
                continue
            keep_days = policies[run_dir.name in adopted].get("keep_days")
            meta = _read_meta(run_dir)
            if keep_days and meta is not None and _age_days(meta) < float(keep_days):
                continue
            if why_not_deletable(run_dir, root, workflow, cfg):
                continue
            entry = _remove_run(run_dir, workflow, meta, cfg, dry_run, verbose,
                                index=root / "index.jsonl")
            if entry:
                removed.append(entry)
    excluded = adopted | {entry["run_id"] for entry in removed}
    own = [p for p in candidates if p.name not in excluded]
    return removed + _strip_aged(own, root, workflow, policies[False], cfg, deadline, dry_run, verbose, cited)


def _dir_size(path: Path) -> int:
    total = 0
    with contextlib.suppress(Exception):
        for root_dir, dirs, files in os.walk(path):
            parent = Path(root_dir)
            for name in files + [name for name in dirs if (parent / name).is_symlink()]:
                with contextlib.suppress(OSError):
                    total += (parent / name).lstat().st_size
    return total


def _human(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num) < 1024.0:
            return f"{num:.1f}{unit}"
        num /= 1024.0
    return f"{num:.1f}PB"


# --------------------------------------------------------------------------
# fleet & CLI reader/maintenance commands
# --------------------------------------------------------------------------

def _node_of(run_id: str) -> str | None:
    m = rl.RUN_ID_RE.match(run_id)
    return m.group(1) if m else None


def _remote_argv(node: str, args: list[str], nmap: dict | None = None) -> list[str]:
    """The ssh command that runs this same CLI on `node`."""
    nmap = rl._fleet_map() if nmap is None else nmap
    fleet = rl._fleet_module()
    if fleet is not None and node in nmap:
        target = fleet.ssh_target(nmap, node) or node
        checkout = fleet.remote_checkout(nmap, node)
    else:
        target, checkout = node, "$HOME/tatbot"
    script = f"{checkout}/scripts/lib/tatbot_runlog.py"
    return SSH + [target, f"python3 {script} " + " ".join(map(_q, args))]


def _remote(node: str, args: list[str]) -> tuple[int, str]:
    """Run this same CLI on another node over ssh."""
    try:
        cmd = _remote_argv(node, args)
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return out.returncode, (out.stdout or out.stderr)
    except Exception as exc:
        return 255, f"{node}: unreachable ({exc})"


def _q(s: str) -> str:
    return "'" + str(s).replace("'", "'\\''") + "'"

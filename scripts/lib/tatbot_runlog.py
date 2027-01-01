#!/usr/bin/env python3
"""Run logging for every tatbot workflow — the writer, the index, and the CLI.

    scripts/tatbot-logs last ros-draw         # what happened most recently
    scripts/tatbot-logs show <run-id>         # one run, resolved to its node
    scripts/tatbot-logs tail <run-id> -f      # follow a live run

Each run directory holds structured events and metadata about the code,
versions and hardware used. Shell launchers tee stdout and stderr to
console.log during capture. The Python logging handler writes to debug.log
when attached to a shell run and to console.log when Python owns the run.
The CLI can read runs on the node that produced them over SSH.

The log root resolves TATBOT_LOG_ROOT > "log_root" in the runlog config
layers > the XDG state dir (~/.local/state/tatbot/logs). The private rig
sets "~/tatbot-logs" in its config/runlog.json; a fresh public clone with a
clean environment lands in XDG state and never touches ~/tatbot-logs.

STDLIB ONLY, ON PURPOSE. The sim uv environment, the ROS stack and bare system
Python all use this module. A dependency-free file located by path works in
each environment.

Every entry point degrades to a no-op on failure: a broken logger must never
stop a run that moves the arm.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import logging.config
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

# BEGIN LAYOUT — the run directory as written; scripts/tests/test_runlog.py
# fails when a run writes a file this block does not name.
# <log-root>/<workflow>/<run-id>/      (log root: see module docstring)
#   meta.json     run identity: git sha, versions, hardware, argv, exit code
#   console.log   shell stdout/stderr during capture, or Python logging records
#   debug.log     attached Python logger's output when a shell owns console.log
#   run.jsonl     structured events, append-only
#   KEEP          optional operator marker: this run is never pruned
#   ADOPTED       written by `adopt`: this run was moved in from another log
#                 root (a sim lane's); its retention is "adopted"'s
#   ...           workflow artifacts: flight-*.csv, analysis.json,
#                 rs/, session.rrd
#
# <log-root>/index.jsonl               one row per run state transition
# <log-root>/<workflow>/latest         symlink to the newest run
# <log-root>/<workflow>/.pruned/       meta.json of runs whose data was deleted
# <log-root>/.remote/<node>/           runs fetched from another node
# END LAYOUT

# run-id: <UTC>-<node>-<short>. The prefix records the launch to the second.
# The node is embedded so an agent on one node can resolve a run from another.
RUN_ID_RE = re.compile(r"^\d{8}T\d{6}Z-([a-z0-9][a-z0-9_.-]*)-[0-9a-f]{4}$")
RUN_ID_FMT = "%Y%m%dT%H%M%SZ"

BANNER_TOKEN = "tatbot-run"

DEFAULT_CONFIG = {
    "schema_version": 1,
    # No home-dir default here: the private rig supplies
    # "~/tatbot-logs" via config/runlog.json; unset means the XDG state dir.
    "log_root": None,
    "stale_running_hours": 24,
    "prune_budget_s": 20,
    "default": {"class": "text", "keep_days": 90, "keep_runs": 500},
    "workflows": {
        "vision": {"class": "media", "keep_days": 7, "keep_runs": 5},
        "calib": {"class": "media", "keep_days": 30, "keep_runs": 20},
        "selftest": {"class": "text", "keep_days": 1, "keep_runs": 5},
        # Pre-runlog vision evidence (hundreds of GB) lives under the same
        # workflow directories. `reindex --legacy` indexes it for visibility;
        # prune never deletes it (why_not_deletable refuses non-run-id names).
        "legacy": {"enabled": False},
    },
}

_CURRENT: "RunLog | None" = None


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime | None = None) -> str:
    return (dt or _utcnow()).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


_HOST_NODE: str | None = None


def _node() -> str:
    """TATBOT_NODE, else `hostname -s` mapped through a `hostname` alias in
    config/nodes.json, as tatbot_cli.nodes.this_node does (a node's hostname
    need not be its name). Resolved once per process: every index row asks."""
    global _HOST_NODE
    env = os.environ.get("TATBOT_NODE")
    if env:
        return env
    if _HOST_NODE is None:
        host = socket.gethostname().split(".")[0].lower()
        _HOST_NODE = next((name for name, rec in _fleet_map().items()
                           if isinstance(rec, dict) and str(rec.get("hostname", "")).lower() == host), host)
    return _HOST_NODE


def _run(cmd, cwd=None, timeout=5) -> str | None:
    """Best-effort command capture. Never raises, never blocks a run."""
    try:
        out = subprocess.run(cmd, cwd=cwd, timeout=timeout, check=False,
                             capture_output=True, text=True)
        return out.stdout.removesuffix("\n") if out.returncode == 0 else None
    except Exception:
        return None


def _repo_root(start: Path | None = None) -> Path | None:
    here = (start or Path(__file__)).resolve()
    for parent in here.parents:
        ci_layout = (
            parent.name == "trusted"
            and (parent / "scripts/lib/tatbot_runlog.py").is_file()
            and (parent / "config/runlog.json").is_file()
            and (parent.parent / "installed-policy.json").is_file()
        )
        if ci_layout:
            return parent
        # Fleet releases and the viewer overlay are git archives. Their
        # checked-in retention policy must resolve exactly as in a checkout;
        # requiring .git silently sends services to a different log index.
        archive_layout = (
            (parent / "scripts/lib/tatbot_runlog.py").is_file()
            and (parent / "scripts/tatbot").is_file()
            and (parent / "config/runlog.json").is_file()
        )
        if (parent / "AGENTS.md").is_file() and (
            (parent / ".git").exists() or archive_layout
        ):
            return parent
    return None


def load_config() -> dict:
    """Apply repo policy, then per-node overrides, merging individual workflow fields."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    repo = _repo_root()
    for path in (
        (repo / "config" / "runlog.json") if repo is not None else None,
        Path("~/.config/tatbot/runlog.json").expanduser(),
    ):
        if not path or not path.is_file():
            continue
        try:
            layer = json.loads(path.read_text())
        except Exception as exc:
            print(f"runlog: ignoring unreadable {path}: {exc}", file=sys.stderr)
            continue
        for key, val in layer.items():
            if isinstance(val, dict) and isinstance(cfg.get(key), dict):
                for k2, v2 in val.items():
                    if isinstance(v2, dict) and isinstance(cfg[key].get(k2), dict):
                        cfg[key][k2].update(v2)
                    else:
                        cfg[key][k2] = v2
            else:
                cfg[key] = val
    return cfg


def _same_file(mod: Any, expected: Path) -> bool:
    path = getattr(mod, "__file__", None)
    if not path:
        return False
    try:
        return Path(path).resolve() == expected
    except OSError:
        return False


def _spec_matches(mod_name: str, expected: Path) -> bool:
    import importlib.util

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


class _ModuleView:
    """Live attribute view over this module's globals (for path-loaded and __main__ instances)."""

    def __init__(self, namespace: dict[str, Any]):
        self._ns = namespace

    def __getattr__(self, name: str):
        try:
            return self._ns[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


_SIBLING_CLI: dict[tuple[Path, str], Any] = {}


def _registered_sibling(name: str, pkg_init: Path, mod_path: Path, *, inject_rl: bool):
    """Reuse or import `tatbot_cli.<name>` through sys.modules only when this exact checkout owns both."""
    registered = sys.modules.get("tatbot_runlog")
    if registered is None or getattr(registered, "__dict__", None) is not globals():
        return None
    full_name = f"tatbot_cli.{name}"
    existing = sys.modules.get(full_name)
    if existing is not None:
        if _same_file(existing, mod_path) and (not inject_rl or getattr(existing, "rl", None) is registered):
            return existing
        return None
    pkg = sys.modules.get("tatbot_cli")
    pkg_ok = _same_file(pkg, pkg_init) if pkg is not None else _spec_matches("tatbot_cli", pkg_init)
    if not pkg_ok:
        return None
    import importlib

    mod = importlib.import_module(full_name)
    if _same_file(mod, mod_path) and (not inject_rl or getattr(mod, "rl", None) is registered):
        return mod
    return None


def _load_sibling_cli(name: str, *, inject_rl: bool = False):
    """Load `tatbot_cli/<name>.py` strictly from this file's checkout (never a decoy on PYTHONPATH)."""
    here = Path(__file__).resolve()
    pkg_init = here.parent / "tatbot_cli" / "__init__.py"
    mod_path = here.parent / "tatbot_cli" / f"{name}.py"
    if not mod_path.is_file():
        raise ImportError(f"sibling tatbot_cli.{name} not found at {mod_path}")

    shared = _registered_sibling(name, pkg_init, mod_path, inject_rl=inject_rl)
    if shared is not None:
        return shared

    key = (mod_path, name)
    cached = _SIBLING_CLI.get(key)
    if cached is not None:
        return cached

    import importlib.util

    spec = importlib.util.spec_from_file_location(f"_tatbot_cli_sibling_{name}", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load sibling {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    if inject_rl:
        mod._RL_OVERRIDE = _ModuleView(globals())  # type: ignore[attr-defined]
    spec.loader.exec_module(mod)
    _SIBLING_CLI[key] = mod
    return mod


def _fleet_module():
    """Sibling `tatbot_cli.nodes` — the `--on` hop's reading of config/nodes.json — or None."""
    try:
        return _load_sibling_cli("nodes")
    except ImportError:
        return None


def _fleet_map() -> dict:
    """config/nodes.json as `tatbot --on` reads it; {} without a fleet.

    Reads the file directly with stdlib json so producer paths never import
    `tatbot_cli`.
    """
    repo = _repo_root()
    if repo is None:
        return {}
    path = repo / "config" / "nodes.json"
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, dict):
        return {}
    return {k: v for k, v in doc.items() if not k.startswith(("//", "__"))}


def log_root(cfg: dict | None = None) -> Path:
    root = os.environ.get("TATBOT_LOG_ROOT") or (cfg or load_config()).get("log_root")
    if root:
        return Path(root).expanduser()
    xdg = os.environ.get("XDG_STATE_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".local/state"
    return base / "tatbot" / "logs"


def retention_for(workflow: str, cfg: dict) -> dict:
    policy = dict(cfg["default"])
    policy.update(cfg["workflows"].get(workflow, {}))
    return policy


# --------------------------------------------------------------------------
# metadata
# --------------------------------------------------------------------------

# Whole-environment dumps leak credentials (cameras.env, HF tokens), so the
# capture is an allowlist plus everything TATBOT_* except known-secret substrings.
ENV_ALLOW = ("DISPLAY", "CUDA_VISIBLE_DEVICES", "VIRTUAL_ENV", "HF_HOME",
             "CONDA_DEFAULT_ENV", "ROS_DOMAIN_ID", "LD_LIBRARY_PATH")

# Substrings that must never be persisted even if they happen to be TATBOT_*.
# Covers TATBOT_CAMERA_PASSWORD_*, *_TOKEN, *_SECRET, *_KEY, *_PASSWORD,
# *_CREDENTIALS — matches anywhere in the key, not just suffix (camera keys
# are TATBOT_CAMERA_PASSWORD_CAMERA{N}, which contains _PASSWORD_ mid-string).
_ENV_SECRET_SUBSTRINGS = ("_PASSWORD", "_TOKEN", "_SECRET", "_KEY", "_CREDENTIALS")


def _is_secret_env(name: str) -> bool:
    return any(sub in name for sub in _ENV_SECRET_SUBSTRINGS)


# Versions for the numerical and model runtimes used by Python workflows.
VERSION_PKGS = ("torch", "numpy", "transformers")


def _git_meta(repo: Path | None) -> dict:
    if repo is None:
        return {}
    g = ["git", "-C", str(repo)]
    meta: dict = {"repo": str(repo)}
    sha = _run(g + ["rev-parse", "HEAD"])
    if sha:
        meta["sha"] = sha
        meta["short"] = sha[:7]
    meta["branch"] = _run(g + ["rev-parse", "--abbrev-ref", "HEAD"])
    status = _run(g + ["status", "--porcelain"])
    if status is not None:
        files = [ln[3:] for ln in status.splitlines() if ln.strip()]
        meta["dirty"] = bool(files)
        meta["dirty_files"] = files[:40]
    upstream = _run(g + ["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"])
    if upstream:
        meta["upstream"] = upstream
        counts = _run(g + ["rev-list", "--left-right", "--count", f"{upstream}...HEAD"])
        if counts and len(counts.split()) == 2:
            behind, ahead = counts.split()
            meta["behind"], meta["ahead"] = int(behind), int(ahead)
    meta["committed_at"] = _run(g + ["log", "-1", "--format=%cI"])
    return {k: v for k, v in meta.items() if v is not None}


def _pkg_versions() -> dict:
    out = {}
    try:
        import importlib.metadata as md
    except Exception:
        return out
    for name in VERSION_PKGS:
        # A package simply not installed in this interpreter is the norm, not
        # an error: each environment carries a different subset.
        with contextlib.suppress(Exception):
            out[name] = md.version(name)
    return out


def collect_meta(workflow: str, argv: list[str] | None = None,
                 extra: dict | None = None) -> dict:
    """Identity of this run. Budgeted, individually failure-tolerant, and it
    NEVER opens a hardware connection — the arm driver is exclusive (AGENTS.md),
    so driver/firmware versions are filled in later by the caller that already
    holds the connection."""
    now = _utcnow()
    repo = _repo_root()
    meta = {
        "schema_version": SCHEMA_VERSION,
        "workflow": workflow,
        "status": "running",
        "exit_code": None,
        "started_at": _iso(now),
        "started_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "ended_at": None,
        "duration_s": None,
        "node": {
            "hostname": _node(),
            "user": os.environ.get("USER") or "",
            "pid": os.getpid(),
            "python": sys.version.split()[0],
        },
        "cmd": {
            "argv": list(argv if argv is not None else sys.argv),
            "cwd": os.getcwd(),
        },
        "env": {k: os.environ.get(k) for k in ENV_ALLOW},
        "versions": {"python_packages": _pkg_versions()},
        "artifacts": [],
        "counters": {"warn": 0, "error": 0, "estop": 0, "overforce": 0},
        "summary": None,
        "keep": False,
    }
    meta["env"].update({k: v for k, v in os.environ.items()
                        if k.startswith("TATBOT_") and not _is_secret_env(k)})
    with contextlib.suppress(Exception):
        meta["node"]["kernel"] = os.uname().release
    with contextlib.suppress(Exception):
        meta["git"] = _git_meta(repo)
    if extra:
        # Scrub any secret-substring keys that arrived via extra["env"].
        try:
            if isinstance(extra.get("env"), dict):
                extra = dict(extra)
                extra["env"] = {k: v for k, v in extra["env"].items()
                                if not _is_secret_env(k)}
        except Exception:
            pass
        _deep_update(meta, extra)
    return meta


def _deep_update(base: dict, new: dict) -> dict:
    for key, val in new.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], val)
        else:
            base[key] = val
    return base


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    os.replace(tmp, path)


@contextlib.contextmanager
def _flocked(path: Path, flags: int):
    """An fd on the file `path` names, holding its exclusive flock.

    `logs compact` replaces the index under this lock, so a caller that opened
    the old file and then waited for the lock reopens instead of writing into
    an unlinked inode. The third attempt keeps whatever it opened.
    """
    for attempt in range(3):
        fd = os.open(path, flags, 0o644)
        try:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_EX)
            if attempt < 2 and not _names(path, fd):
                continue
            yield fd
            return
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


def _names(path: Path, fd: int) -> bool:
    try:
        return os.path.samestat(os.fstat(fd), os.stat(path))
    except OSError:
        return False


def _append_line(path: Path, obj: dict) -> None:
    """One kernel-atomic append. Concurrent workflows share these files, so the
    line must fit in a single write and the lock is held only for the write."""
    line = json.dumps(obj, default=str)
    if len(line) > 4000:
        obj = dict(obj)
        for key, val in list(obj.items()):
            if isinstance(val, str) and len(val) > 500:
                obj[key] = val[:500]
        obj["_truncated"] = True
        line = json.dumps(obj, default=str)
    data = (line + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _flocked(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND) as fd:
        os.write(fd, data)


# --------------------------------------------------------------------------
# logging attachment
# --------------------------------------------------------------------------

# Chatty third-party loggers at DEBUG turn a useful file into an unusable one.
_NOISY = ("urllib3", "PIL", "matplotlib", "numba", "asyncio", "fsspec",
          "huggingface_hub", "botocore", "filelock", "h5py", "git")


class _RunFileHandler(logging.FileHandler):
    """A file handler that survives logging.basicConfig(force=True).

    Forced reconfiguration removes and closes the existing root handlers.
    Keep the run file open across reconfiguration and close it at finalize().
    """

    def __init__(self, path: Path, console_level: int):
        super().__init__(path, encoding="utf-8")
        self.console_level = console_level
        self._final = False

    def close(self) -> None:
        if self._final:
            super().close()

    def final_close(self) -> None:
        self._final = True
        with contextlib.suppress(Exception):
            self.close()

    def _tatbot_attach_to_root(self) -> None:
        if self._final:
            return
        root = logging.getLogger()
        root.addHandler(self)
        # DEBUG has to reach the file while the terminal keeps its own threshold.
        root.setLevel(min(root.level or logging.WARNING, self.level))
        for other in root.handlers:
            if (other is not self
                    and not hasattr(other, "_tatbot_attach_to_root")
                    and other.level < self.console_level):
                other.setLevel(self.console_level)
        for name in _NOISY:
            logging.getLogger(name).setLevel(max(logging.INFO, self.level))


def _patch_reconfigurers() -> None:
    for mod, name in ((logging, "basicConfig"),
                      (logging.config, "dictConfig"),
                      (logging.config, "fileConfig")):
        orig = getattr(mod, name, None)
        if orig is None or getattr(orig, "_tatbot_wrapped", False):
            continue

        def wrapper(*args, _orig=orig, **kwargs):
            # Runlog can be loaded by path in the same process as an imported copy.
            restore = [h._tatbot_attach_to_root for h in logging.getLogger().handlers
                       if hasattr(h, "_tatbot_attach_to_root")]
            try:
                return _orig(*args, **kwargs)
            finally:
                for attach in restore:
                    with contextlib.suppress(Exception):
                        attach()

        setattr(wrapper, "_tatbot_wrapped", True)  # noqa: B010
        setattr(mod, name, wrapper)


# --------------------------------------------------------------------------
# RunLog
# --------------------------------------------------------------------------

class RunLog:
    """One run's directory. Every method is failure-tolerant by contract."""

    def __init__(self, run_dir: Path, workflow: str, run_id: str,
                 owns_console: bool = True, *, root: Path | None = None):
        self.dir = run_dir
        self.workflow = workflow
        self.run_id = run_id
        self.started_at = time.time()
        self.owns_console = owns_console
        self._root = Path(root).expanduser() if root is not None else None
        self._seq = 0
        self._handler: _RunFileHandler | None = None
        self._final = False

    # -- paths ------------------------------------------------------------
    def path(self, name: str) -> Path:
        return self.dir / name

    @property
    def meta_path(self) -> Path:
        return self.dir / "meta.json"

    def read_meta(self) -> dict:
        try:
            return json.loads(self.meta_path.read_text())
        except Exception:
            return {}

    @contextlib.contextmanager
    def _locked_meta(self):
        """Serialize metadata edits on the run directory: replacing meta.json changes its inode."""
        fd = os.open(self.dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_EX)
            yield self.read_meta()
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    # -- structured events ------------------------------------------------
    def event(self, kind: str, **fields) -> None:
        try:
            self._seq += 1
            row = {"t": _iso(), "mono": round(time.time() - self.started_at, 3),
                   "seq": self._seq, "pid": os.getpid(), "kind": kind}
            row.update(fields)
            _append_line(self.dir / "run.jsonl", row)
            if kind in ("warn", "error", "estop", "overforce"):
                self._bump(kind)
            if self._handler is not None:
                self._handler._tatbot_attach_to_root()
        except Exception:
            pass

    def _bump(self, counter: str) -> None:
        with contextlib.suppress(Exception), self._locked_meta() as meta:
            counters = meta.setdefault("counters", {})
            counters[counter] = counters.get(counter, 0) + 1
            _atomic_write_json(self.meta_path, meta)

    def artifact(self, path, **fields) -> Path:
        p = Path(path)
        with contextlib.suppress(Exception):
            entry: dict[str, Any] = {"name": p.name, "path": str(p)}
            if p.is_file():
                entry["bytes"] = p.stat().st_size
            entry.update(fields)
            with self._locked_meta() as meta:
                meta.setdefault("artifacts", []).append(entry)
                _atomic_write_json(self.meta_path, meta)
            self.event("artifact", **entry)
        return p

    def update(self, **fields) -> None:
        with contextlib.suppress(Exception), self._locked_meta() as meta:
            _deep_update(meta, fields)
            _atomic_write_json(self.meta_path, meta)

    def set_field(self, key: str, value: Any) -> None:
        """Atomically replace top-level ``meta[key]``, or remove it when ``value is None``."""
        with contextlib.suppress(Exception), self._locked_meta() as meta:
            if value is None:
                meta.pop(key, None)
            else:
                meta[key] = value
            _atomic_write_json(self.meta_path, meta)

    # -- logging ----------------------------------------------------------
    def attach_logging(self, console_level=logging.INFO,
                       file_level=logging.DEBUG) -> None:
        """Write records at file_level and above (DEBUG by default).

        Use debug.log when the shell owns console.log so the two writers
        cannot interleave their output in the same file.
        """
        try:
            name = "console.log" if self.owns_console else "debug.log"
            handler = _RunFileHandler(self.dir / name, console_level)
            handler.setLevel(file_level)
            handler.setFormatter(logging.Formatter(
                "%(asctime)s %(levelname)-7s %(name)s [%(filename)s:%(lineno)d] %(message)s"))
            self._handler = handler
            handler._tatbot_attach_to_root()
            _patch_reconfigurers()
            if self.owns_console and not any(
                    isinstance(h, logging.StreamHandler)
                    and not isinstance(h, logging.FileHandler)
                    for h in logging.getLogger().handlers):
                stream = logging.StreamHandler()
                stream.setLevel(console_level)
                stream.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
                logging.getLogger().addHandler(stream)
        except Exception as exc:
            print(f"runlog: file logging unavailable: {exc}", file=sys.stderr)

    # -- lifecycle --------------------------------------------------------
    def _record_console_counters(self, meta: dict) -> None:
        console = self.dir / "console.log"
        if not console.is_file():
            return
        counters = meta.setdefault("counters", {})
        counters["console_bytes"] = console.stat().st_size
        # Native C++ workflows cannot attach the Python logger. Their
        # deterministic transition line still makes the run-level
        # counter useful; Python workflows emit structured events and
        # therefore already have a nonzero counter here.
        if not counters.get("estop"):
            with contextlib.suppress(Exception), console.open(errors="replace") as stream:
                counters["estop"] = sum(line.startswith("E-STOP:") for line in stream)

    def finalize(self, exit_code: int = 0, status: str | None = None) -> None:
        if self._final:
            return
        self._final = True
        try:
            ended = _utcnow()
            duration = round(time.time() - self.started_at, 3)
            if status is None:
                status = {0: "ok", 130: "interrupted", 124: "timeout"}.get(
                    exit_code, "fail")
            with self._locked_meta() as meta:
                if meta.get("status") not in (None, "running"):
                    return
                meta.update({"status": status, "exit_code": exit_code,
                             "ended_at": _iso(ended), "duration_s": duration})
                meta.pop("ci_wait", None)
                self._record_console_counters(meta)
                _atomic_write_json(self.meta_path, meta)
            self.event("run.end", status=status, exit_code=exit_code,
                       duration_s=duration)
            index_append(self, meta, terminal=True, root=self._root or self.dir.absolute().parent.parent)
        except Exception:
            pass
        finally:
            if self._handler is not None:
                with contextlib.suppress(Exception):
                    logging.getLogger().removeHandler(self._handler)
                    self._handler.final_close()
            global _CURRENT
            if _CURRENT is self:
                _CURRENT = None

    def __enter__(self) -> "RunLog":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.finalize(0 if exc_type is None else 1,
                      status="ok" if exc_type is None else
                      ("interrupted" if exc_type is KeyboardInterrupt else "fail"))
        return False


# --------------------------------------------------------------------------
# index
# --------------------------------------------------------------------------

def index_path(cfg: dict | None = None) -> Path:
    return log_root(cfg) / "index.jsonl"


def index_append(run: "RunLog", meta: dict, terminal: bool = False,
                 cfg: dict | None = None, *, root: Path | None = None) -> None:
    """Append a transition. Readers merge rows by run_id so fields from the
    start row, including started_at, survive finalization and compaction.

    Append-only is what makes this safe for concurrent workflows and honest
    about crashed ones: a 'running' row with no terminal row is evidence.
    """
    row = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run.run_id,
        "workflow": run.workflow,
        "node": meta.get("node", {}).get("hostname", _node()),
        "dir": str(run.dir),
        "status": meta.get("status"),
        "t": _iso(),
    }
    if terminal:
        row.update({"exit_code": meta.get("exit_code"),
                    "ended_at": meta.get("ended_at"),
                    "duration_s": meta.get("duration_s"),
                    "counters": meta.get("counters", {}),
                    "summary": meta.get("summary"),
                    "artifacts": [a.get("name") for a in meta.get("artifacts", [])]})
    else:
        row.update({"started_at": meta.get("started_at"),
                    "pid": meta.get("node", {}).get("pid"),
                    "git": meta.get("git", {}).get("short"),
                    "dirty": meta.get("git", {}).get("dirty"),
                    "key": meta.get("key", {})})
    target = (Path(root).expanduser() / "index.jsonl" if root is not None else
              run._root / "index.jsonl" if getattr(run, "_root", None) is not None else
              index_path(cfg))
    with contextlib.suppress(Exception):
        _append_line(target, row)


def _read_meta(run_dir: Path) -> dict | None:
    try:
        return json.loads((run_dir / "meta.json").read_text())
    except Exception:
        return None


STRIP_STAGES = ("record", "media")
"""What a run loses before the run itself goes, each at its own `<stage>_days` and outside the newest
`<stage>_keep_runs`: its `media` early (frames, bags), its `record` later (what its scores were computed
from). The later stage is tried first: a record usually holds its media, and one pass then takes both."""

ADOPTED = "ADOPTED"
ADOPTED_POLICY = "adopted"
"""The retention row (config/runlog.json "workflows") of runs `adopt` moved in."""


def _reader():
    """Load the sibling reader/retention CLI module (`tatbot_cli/runlog_reader.py`).

    Workflow producers remain standalone: when `tatbot_cli/runlog_reader.py` is
    not present beside this file, writer entry points degrade cleanly without
    consulting `PYTHONPATH` or another checkout.
    """
    return _load_sibling_cli("runlog_reader", inject_rl=True)


def prune(workflow: str, cfg: dict | None = None, dry_run: bool = True,
          budget_s: float | None = None, verbose: bool = True,
          *, root: Path | None = None, references: set[str] | None = None) -> list[dict]:
    """Apply retention for one workflow via the sibling `tatbot_cli.runlog_reader`."""
    return _reader().prune(workflow, cfg=cfg, dry_run=dry_run, budget_s=budget_s,
                           verbose=verbose, root=root, references=references)


# --------------------------------------------------------------------------
# entry points
# --------------------------------------------------------------------------

def _mint_run_id(node: str | None = None) -> str:
    return (f"{_utcnow().strftime(RUN_ID_FMT)}-{node or _node()}-"
            f"{os.urandom(2).hex()}")


def banner(kind: str, run_id: str, rest: str = "") -> str:
    return f"=== {BANNER_TOKEN} {kind} {run_id}{(' ' + rest) if rest else ''} ==="


def _emit(line: str) -> None:
    """Banners go to stderr: unbuffered, and it survives | tee and | head, so
    the run id is in whatever a human ends up pasting."""
    with contextlib.suppress(Exception):
        sys.stderr.write(line + "\n")
        sys.stderr.flush()


def _create_run_dir(base: Path, workflow: str) -> tuple[str, Path]:
    """Mint a run id and claim its directory atomically so same-second launches never collide."""
    wf_dir = base / workflow
    wf_dir.mkdir(parents=True, exist_ok=True)
    for _ in range(64):
        run_id = _mint_run_id()
        run_dir = wf_dir / run_id
        try:
            run_dir.mkdir(exist_ok=False)
            return run_id, run_dir
        except FileExistsError:
            continue
    raise FileExistsError(f"could not mint unique run_id under {wf_dir}")


def init(workflow: str, *, meta: dict | None = None,
         argv: list[str] | None = None, root: Path | None = None,
         attach_logging: bool = True, console_level: int = logging.INFO,
         file_level: int = logging.DEBUG, prune_first: bool = True,
         owns_console: bool | None = None, emit_banner: bool = True) -> RunLog:
    """Create a run directory and become the current run."""
    global _CURRENT
    cfg = load_config()
    base = Path(root).expanduser() if root is not None else log_root(cfg)
    run_id, run_dir = _create_run_dir(base, workflow)

    if owns_console is None:
        owns_console = os.environ.get("TATBOT_RUN_CONSOLE") != "shell"
    run = RunLog(run_dir, workflow, run_id, owns_console=owns_console, root=base)

    payload = collect_meta(workflow, argv=argv, extra=meta)
    payload["run_id"] = run_id
    payload["retention"] = retention_for(workflow, cfg)
    _atomic_write_json(run.meta_path, payload)
    run.event("run.start", workflow=workflow, argv=payload["cmd"]["argv"])
    index_append(run, payload, terminal=False)
    _update_latest(base / workflow, run_dir)

    if attach_logging:
        run.attach_logging(console_level=console_level, file_level=file_level)
    if emit_banner:
        _emit(banner("start", run_id, f"pid={payload['node']['pid']} log={run_dir}"))
    if prune_first:
        # Prune synchronously before connecting hardware so no background deletion outlives the run.
        # The shell launcher starts tee after begin returns, so prune notices go to stderr.
        with contextlib.suppress(Exception):
            prune(workflow, cfg=cfg, dry_run=False, verbose=True, root=base)
    _CURRENT = run
    return run


def _join_run(path: Path, *, workflow: str | None = None, run_id: str | None = None,
              owns_console: bool = True) -> RunLog:
    """Open a writer on the existing run's timeline."""
    run = RunLog(path, workflow or path.parent.name, run_id or path.name, owns_console=owns_console)
    meta = run.read_meta()
    started = meta.get("started_at") if isinstance(meta, dict) else None
    if isinstance(started, str):
        with contextlib.suppress(ValueError, OverflowError, OSError):
            dt = datetime.fromisoformat(started.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            run.started_at = dt.timestamp()
    return run


def attach(run_dir=None, *, attach_logging: bool = True,
           console_level: int = logging.INFO,
           file_level: int = logging.DEBUG) -> RunLog | None:
    """Join a run a parent process already created. None if there is none.

    Bench tests and directly invoked scripts can run without a parent log.
    Callers must keep working when this returns None.
    """
    global _CURRENT
    if _CURRENT is not None:
        return _CURRENT
    target = run_dir or os.environ.get("TATBOT_RUN_DIR")
    if not target or os.environ.get("TATBOT_RUNLOG", "1") == "0":
        return None
    path = Path(target).expanduser()
    if not path.is_dir():
        return None
    run = _join_run(path, run_id=os.environ.get("TATBOT_RUN_ID"),
                    workflow=os.environ.get("TATBOT_RUN_WORKFLOW"),
                    owns_console=os.environ.get("TATBOT_RUN_CONSOLE") != "shell")
    if attach_logging:
        run.attach_logging(console_level=console_level, file_level=file_level)
    _CURRENT = run
    return run


def current() -> RunLog | None:
    return _CURRENT


def _update_latest(workflow_dir: Path, run_dir: Path) -> None:
    """Atomic 'latest' symlink — replaces three different ls/find hacks."""
    with contextlib.suppress(Exception):
        link = workflow_dir / "latest"
        tmp = workflow_dir / f".latest.{os.getpid()}"
        if tmp.is_symlink() or tmp.exists():
            tmp.unlink()
        tmp.symlink_to(run_dir.name)
        os.replace(tmp, link)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

# -- shell-facing subcommands (scripts/lib/runlog.sh calls these) ------------

def _cmd_begin(args) -> int:
    extra = {}
    argv = [args.argv0] if args.argv0 else None
    for pair in args.set or []:
        key, _, val = pair.partition("=")
        extra.setdefault("key", {})[key] = val
    if args.parent_pid:
        # The launcher shell is the run; this process exits once it prints the dir.
        extra["node"] = {"pid": args.parent_pid}
    run = init(args.workflow, meta=extra, argv=argv,
               owns_console=True, attach_logging=False, emit_banner=True)
    print(run.dir)          # stdout is the contract: runlog.sh captures this
    return 0


def _cmd_end(args) -> int:
    path = Path(args.dir)
    run = _join_run(path)
    run.finalize(args.exit_code)
    meta = _read_meta(path) or {}
    _emit(banner("end", path.name,
                 f"exit={args.exit_code} {meta.get('duration_s', 0)}s  ->  "
                 f"scripts/tatbot-logs show {path.name}"))
    return 0


def _cmd_artifact(args) -> int:
    _join_run(Path(args.dir)).artifact(args.path)
    return 0


def _add_writer_subcommands(sub) -> None:
    """Register the writer-only CLI subcommands (`root`, `begin`, `end`, `artifact`)."""
    p = sub.add_parser("root", help="print the resolved log root and exit")
    p.set_defaults(func=lambda a: print(log_root()) or 0)

    # Shell-facing: scripts/lib/runlog.sh drives these.
    p = sub.add_parser("begin")
    p.add_argument("--workflow", required=True)
    p.add_argument("--argv0")
    p.add_argument("--parent-pid", type=int)
    p.add_argument("--set", action="append")
    p.set_defaults(func=_cmd_begin)

    p = sub.add_parser("end")
    p.add_argument("--dir", required=True)
    p.add_argument("--exit-code", type=int, default=0)
    p.set_defaults(func=_cmd_end)

    p = sub.add_parser("artifact")
    p.add_argument("--dir", required=True)
    p.add_argument("--path", required=True)
    p.set_defaults(func=_cmd_artifact)


def _build_writer_parser():
    import argparse
    parser = argparse.ArgumentParser(description="Write a run's log. `tatbot logs` finds and reads one.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    _add_writer_subcommands(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_writer_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

"""A generation job that survives being interrupted.

A batch of a thousand images is not one long request; it is a thousand small
ones with a bookkeeping problem. This module owns the bookkeeping and nothing
else — it does not know how to draw (that is `engine.py`), and it does not know
what an artwork is (the caller supplies a converter). Stdlib only, so it runs on
the Space payload, on a fleet worker, and in a test with no GPU anywhere.

The standalone command writes these files under the job root.

    .job/request.json   the frozen request manifest — what was asked for, once
    .job/ledger.json    the mutable ledger — where each item actually got to
    .job/raw/           retained model output, keyed by request digest
    *.png, *.json       accepted source images and their metadata

`run` exits 0 when every requested slot has an accepted image, including
slots filled by a replacement.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import time
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from contracts import (
    PRODUCER,
    PRODUCER_VERSION,
    SEED_MAX,
    GenerationRequest,
    GenerationSettings,
    RequestError,
    canonical_digest,
    normalize_style,
    normalize_subject,
)

JOB_SCHEMA = "tatbot.inkgen-job/1"
LEDGER_SCHEMA = "tatbot.inkgen-job-ledger/1"

MAX_ITEMS = 10_000
MAX_ERROR_CHARS = 400
DEFAULT_MAX_ATTEMPTS = 3

# pending  -> nothing has been asked of the generator yet
# running  -> a worker claimed it; a crash leaves it here and resume reclaims it
# generated-> raster retained and verified; conversion has not run or not finished
# accepted -> converted, validated and published into the library
# duplicate-> byte-identical to an earlier accepted item; kept, not published twice
# refused  -> the output was not usable as artwork, and retrying it will not help
# failed   -> attempts exhausted against a transport, engine or retryable conversion error
TERMINAL = {"accepted", "duplicate", "refused", "failed"}
STATES = {"pending", "running", "generated", *TERMINAL}


class BatchError(RuntimeError):
    """The job could not proceed, with the reason a caller can act on."""


class JobBusyError(BatchError):
    """Another worker owns this job right now."""


class ConversionRefusedError(BatchError):
    """The raster was retained, but it cannot become artwork. Not retryable."""


def _slug(text: str) -> str:
    words = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if len(words) > 40:   # whole words: History shows this name to people
        words = words[:41].rpartition("-")[0] or words[:40]
    return words or "item"


def _derive_seed(job_seed: int, key: str) -> int:
    """A seed that belongs to the item, not to its position in a list."""
    raw = hashlib.sha256(f"{job_seed}:{key}".encode()).digest()
    return int.from_bytes(raw[:4], "big") % (SEED_MAX + 1)


@dataclass(frozen=True, slots=True)
class JobItem:
    """One requested image, identified by something stable."""

    key: str
    subject: str
    seed: int
    ordinal: int
    style: str | None = None
    replaces: str | None = None

    def request(self, settings: GenerationSettings) -> GenerationRequest:
        return GenerationRequest(subject=self.subject, seed=self.seed, style=self.style,
                                 settings=settings, seed_requested=True)

    def as_json(self) -> dict:
        return {"key": self.key, "subject": self.subject, "seed": self.seed,
                "ordinal": self.ordinal, "style": self.style, "replaces": self.replaces}

    @classmethod
    def from_json(cls, document: dict) -> JobItem:
        return cls(key=str(document["key"]), subject=str(document["subject"]),
                   seed=int(document["seed"]), ordinal=int(document["ordinal"]),
                   style=document.get("style"), replaces=document.get("replaces"))


def plan_items(subjects: Sequence[str], count: int, *, seed: int,
               style: str | None = None) -> list[JobItem]:
    """Turn a subject pool and a count into stable, content-derived items.

    Keys count occurrences of each slug in the planned items. Subjects that
    share a slug share its counter. The job seed and item key determine the
    image seed, and the ordinal records the requested output order.
    """
    pool = [value for value in subjects if value.strip()]
    if not pool:
        raise RequestError("at least one non-empty subject is required")
    if not 0 < count <= MAX_ITEMS:
        raise RequestError(f"count must be 1-{MAX_ITEMS}, got {count}")
    clean = [normalize_subject(value) for value in pool[:count]]
    style = normalize_style(style)
    occurrences: dict[str, int] = {}
    items = []
    for ordinal in range(count):
        subject = clean[ordinal % len(clean)]
        slug = _slug(subject)
        occurrences[slug] = occurrences.get(slug, 0) + 1
        key = f"{slug}-{occurrences[slug]:03d}"
        items.append(JobItem(key=key, subject=subject, seed=_derive_seed(seed, key),
                             ordinal=ordinal, style=style))
    return items


def freeze_request(items: Sequence[JobItem], *, settings: GenerationSettings, seed: int,
                   backend: str, replacement_budget: int = 0, label: str = "") -> dict:
    """The immutable half of a job: what was asked for, and on which weights."""
    if not items:
        raise RequestError("a job needs at least one item")
    if len(items) > MAX_ITEMS:
        raise RequestError(f"a job holds at most {MAX_ITEMS} items")
    keys = [item.key for item in items]
    if len(set(keys)) != len(keys):
        raise RequestError("job item keys must be unique")
    if not 0 <= replacement_budget <= max(8, len(items)):
        raise RequestError("replacement budget must be between 0 and the job size or 8, whichever is larger")
    document = {"schema": JOB_SCHEMA, "label": label, "seed": int(seed), "backend": backend,
                "settings": settings.as_json(), "replacement_budget": int(replacement_budget),
                "producer": PRODUCER, "producer_version": PRODUCER_VERSION,
                # Sort by key for hashing. Each item retains its output ordinal.
                "items": [item.as_json() for item in sorted(items, key=lambda i: i.key)]}
    document["job_id"] = canonical_digest(document)
    return document


@dataclass
class LedgerEntry:
    key: str
    request_sha256: str
    state: str = "pending"
    attempts: int = 0
    error: str | None = None
    png_sha256: str | None = None
    conversion_sha256: str | None = None
    conversion_key: str | None = None
    artifacts: dict[str, str] = field(default_factory=dict)
    duplicate_of: str | None = None
    seconds: float | None = None

    def as_json(self) -> dict:
        return {"key": self.key, "request_sha256": self.request_sha256, "state": self.state,
                "attempts": self.attempts, "error": self.error, "png_sha256": self.png_sha256,
                "conversion_sha256": self.conversion_sha256, "conversion_key": self.conversion_key,
                "artifacts": dict(self.artifacts),
                "duplicate_of": self.duplicate_of,
                "seconds": self.seconds}

    @classmethod
    def from_json(cls, document: dict) -> LedgerEntry:
        state = str(document.get("state", "pending"))
        if state not in STATES:
            raise BatchError(f"ledger has an unknown item state {state!r}")
        return cls(key=str(document["key"]), request_sha256=str(document["request_sha256"]),
                   state=state, attempts=int(document.get("attempts", 0)),
                   error=document.get("error"), png_sha256=document.get("png_sha256"),
                   conversion_sha256=document.get("conversion_sha256"),
                   conversion_key=document.get("conversion_key"),
                   artifacts=dict(document.get("artifacts") or {}),
                   duplicate_of=document.get("duplicate_of"),
                   seconds=document.get("seconds"))


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Publish a file only once it is complete; a reader never sees a half one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, document: object) -> None:
    _atomic_write_bytes(path, (json.dumps(document, indent=2, sort_keys=True,
                                          allow_nan=False) + "\n").encode())


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_matches(path: Path, expected_sha256: str) -> bool:
    return path.is_file() and _digest(path.read_bytes()) == expected_sha256


def _valid_seconds(value: object) -> bool:
    return type(value) in (int, float) and 0 <= value < math.inf


def _checked_image(png: object, meta: object) -> tuple[bytes, dict, str]:
    """The generator's bytes, its metadata object, and the digest of those bytes."""
    if not isinstance(png, bytes) or not png:
        raise BatchError("generator returned no image bytes")
    if not isinstance(meta, dict):
        raise BatchError("generator metadata must be a JSON object")
    digest = _digest(png)
    if meta.get("png_sha256") not in (None, digest):
        raise BatchError("generator reported a digest that differs from its own bytes")
    return png, meta, digest


def _recorded_seconds(reported: object, started: float):
    """The generator's own seconds, or the wall clock when it reported none."""
    if reported is None:
        reported = time.monotonic() - started
    elif not _valid_seconds(reported):
        raise BatchError(f"generator reported invalid seconds: {reported!r}")
    return round(reported, 3)


def _plain_artifact(name: object, data: object) -> bytes:
    """Bytes for one library file. A name that is not a single plain basename is refused."""
    if not isinstance(name, str) or not name or Path(name).name != name or name.startswith("."):
        raise BatchError(f"artifact name must be a plain basename, got {name!r}")
    return data.encode() if isinstance(data, str) else bytes(data)


def _replacement_number(key: str, origin: str) -> int:
    """0 for the slot's original item, N for the replacement named `origin#rN`."""
    return 0 if key == origin else int(key.rpartition("#r")[2])


def _restore_raster(raw: Path, meta_path: Path, entry: LedgerEntry,
                    request: GenerationRequest) -> tuple[bytes, dict] | None:
    try:
        png = raw.read_bytes()
        meta = json.loads(meta_path.read_text())
    except (FileNotFoundError, ValueError):
        return None
    if not isinstance(meta, dict) or meta.get("png_sha256") != _digest(png):
        return None
    if entry.png_sha256 is None:
        # An interruption can leave both files on disk before the ledger records their digest.
        if meta.get("key") != entry.key or meta.get("request") != request.as_json():
            return None
        seconds = meta.get("seconds")
        if seconds is not None:
            if not _valid_seconds(seconds):
                return None
            entry.seconds = round(seconds, 3)
        entry.png_sha256 = meta["png_sha256"]
    elif meta["png_sha256"] != entry.png_sha256:
        return None
    return png, meta


def _legacy_blank_style_match(existing: dict, request: dict) -> bool:
    """True when `existing` is the same frozen job created before blank `--style` normalized to None."""
    items = existing.get("items")
    if not isinstance(items, list) or not any(isinstance(item, dict) and item.get("style") == "" for item in items):
        return False
    normalized = {key: value for key, value in existing.items() if key != "job_id"}
    normalized["items"] = [{**item, "style": None} if item.get("style") == "" else item for item in items]
    return canonical_digest(normalized) == request.get("job_id")


class Job:
    """One worker's exclusive handle on one job directory."""

    def __init__(self, root: Path, request: dict) -> None:
        self.root = Path(root)
        self.request = request
        self.settings = GenerationSettings(**request["settings"])
        self.items = {item["key"]: JobItem.from_json(item) for item in request["items"]}
        self.entries: dict[str, LedgerEntry] = {}
        self._lock_handle = None

    # ---- paths -----------------------------------------------------------
    @property
    def job_dir(self) -> Path:
        return self.root / ".job"

    @property
    def raw_dir(self) -> Path:
        return self.job_dir / "raw"

    @property
    def ledger_path(self) -> Path:
        return self.job_dir / "ledger.json"

    def _raw_path(self, entry: LedgerEntry, suffix: str) -> Path:
        return self.raw_dir / f"{entry.request_sha256}{suffix}"

    # ---- opening ---------------------------------------------------------
    @classmethod
    def open(cls, root: Path, request: dict) -> Job:
        """Create or resume a job, refusing to resume a different one here."""
        root = Path(root)
        job = cls(root, request)
        frozen = job.job_dir / "request.json"
        if not frozen.is_file() and job._freeze_new(frozen, request):
            return job
        existing = load_job(root)
        if existing.get("job_id") != request.get("job_id") and not _legacy_blank_style_match(existing, request):
            raise BatchError(
                f"{root} holds job {existing.get('job_id', '?')[:12]} and this is "
                f"{request.get('job_id', '?')[:12]}; resume the original or choose a new directory")
        return cls(root, existing)

    @classmethod
    def peek(cls, root: Path) -> Job:
        """The job as its ledger last recorded it: no lock, no reconciliation, nothing written."""
        root = Path(root)
        job = cls(root, load_job(root))
        job._read_ledger()
        for key, item in job.items.items():
            job.entries.setdefault(key, LedgerEntry(key=key, request_sha256=item.request(job.settings).digest))
        return job

    def _refuse_completed_library(self) -> None:
        if (self.root / "manifest.json").exists():
            raise BatchError(f"{self.root} already holds a completed artwork library")

    def _freeze_new(self, frozen: Path, request: dict) -> bool:
        """Freeze `request` into an empty directory. False when another worker froze one while we waited."""
        self._refuse_completed_library()
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        with self._writer_lock():
            if frozen.is_file():
                return False
            self._refuse_completed_library()
            _atomic_write_json(frozen, request)
            return True

    def _writer_lock(self):
        self.job_dir.mkdir(parents=True, exist_ok=True)
        handle = (self.job_dir / "lock").open("a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise JobBusyError(f"another worker owns {self.root}; wait for it or use a different job") from exc
        return handle

    def acquire(self) -> Job:
        """One writer. A second gets a refusal, not a corrupted ledger."""
        self._lock_handle = self._writer_lock()
        try:
            self._resume()
        except BaseException:
            self.release()
            raise
        return self

    def release(self) -> None:
        if self._lock_handle is not None:
            fcntl.flock(self._lock_handle, fcntl.LOCK_UN)
            self._lock_handle.close()
            self._lock_handle = None

    def __enter__(self) -> Job:
        return self.acquire()

    def __exit__(self, *_exc) -> None:
        self.release()

    # ---- ledger ----------------------------------------------------------
    def _read_ledger(self) -> None:
        if not self.ledger_path.is_file():
            return
        document = json.loads(self.ledger_path.read_text())
        if document.get("schema") != LEDGER_SCHEMA or document.get("job_id") != self.request["job_id"]:
            raise BatchError("ledger belongs to a different job")
        self.entries = {row["key"]: LedgerEntry.from_json(row) for row in document["items"]}
        # Replacement candidates live only in the ledger.
        for key in self.entries:
            origin, marker, _ = key.partition("#r")
            if marker and key not in self.items and origin in self.items:
                self.items[key] = self._replacement(self.items[origin], key)

    def _resume(self) -> None:
        self._read_ledger()
        for key, item in self.items.items():
            digest = item.request(self.settings).digest
            entry = self.entries.get(key)
            if entry is None:
                self.entries[key] = LedgerEntry(key=key, request_sha256=digest)
            elif entry.request_sha256 != digest:
                # The frozen request cannot change under a job, so this means the
                # ledger was hand-edited or copied. Refuse; do not reconcile.
                raise BatchError(f"ledger item {key} records a different request than the frozen manifest")
        self._reconcile()
        self._save_ledger()

    def _reconcile(self) -> None:
        """Crash recovery: verify retained bytes, reclaim abandoned work.

        Completed work is never discarded, and bytes that no longer hash to what
        the ledger says are never silently accepted: the item goes back to
        pending and its next attempt is a new attempt, counted.
        """
        self._resume_unfilled_slots()
        for entry in self.entries.values():
            self._reclaim(entry)

    def _reclaim(self, entry: LedgerEntry) -> None:
        """A crashed worker's claim goes back to pending. Bytes that no longer hash are dropped."""
        if entry.state == "running":
            entry.state = "pending"  # its worker is gone; the attempt still counted
        if self._raster_lost(entry):
            self._invalidate(entry, "retained raster is missing or corrupt")
            return
        missing = self._missing_artifact(entry)
        if missing is not None:
            self._invalidate(entry, f"published artifact {missing} is missing or corrupt")

    def _raster_lost(self, entry: LedgerEntry) -> bool:
        return bool(entry.state in {"pending", "generated", "accepted"} and entry.png_sha256
                    and not _file_matches(self._raw_path(entry, ".png"), entry.png_sha256))

    def _missing_artifact(self, entry: LedgerEntry) -> str | None:
        if entry.state != "accepted":
            return None
        for name, expected in entry.artifacts.items():
            if not _file_matches(self.root / name, expected):
                return name
        return None

    def _resume_unfilled_slots(self) -> None:
        """Recover a terminal candidate's outstanding replacement. With the
        replacement budget spent, reopening retries the newest failed candidate."""
        slots: dict[str, list[str]] = {}
        for key, item in self.items.items():
            slots.setdefault(item.replaces or key, []).append(key)
        for origin, keys in slots.items():
            states = {self.entries[key].state for key in keys}
            if "accepted" in states or not states <= TERMINAL:
                continue
            newest_first = sorted(keys, key=lambda key: _replacement_number(key, origin), reverse=True)
            newest = newest_first[0]
            if self._mint_replacement(self.items[newest], self.entries[newest]):
                continue
            for key in newest_first:
                if self.entries[key].state == "failed":
                    self.entries[key].state = "pending"
                    break

    def _invalidate(self, entry: LedgerEntry, reason: str) -> None:
        for name in entry.artifacts:
            (self.root / name).unlink(missing_ok=True)
        self._raw_path(entry, ".png").unlink(missing_ok=True)
        self._raw_path(entry, ".json").unlink(missing_ok=True)
        entry.state = "pending"
        entry.error = reason[:MAX_ERROR_CHARS]
        entry.png_sha256 = None
        entry.conversion_sha256 = None
        entry.artifacts = {}

    def _save_ledger(self) -> None:
        _atomic_write_json(self.ledger_path, {
            "schema": LEDGER_SCHEMA, "job_id": self.request["job_id"],
            "items": [self.entries[key].as_json() for key in sorted(self.entries)]})

    # ---- the work --------------------------------------------------------
    def _ordered_keys(self) -> list[str]:
        return sorted(self.items, key=lambda k: (self.items[k].ordinal, k))

    def pending_keys(self) -> list[str]:
        """Work still to do, in output order."""
        return [key for key in self._ordered_keys() if self.entries[key].state not in TERMINAL]

    def counts(self) -> dict[str, int]:
        tally = dict.fromkeys(sorted(STATES), 0)
        for entry in self.entries.values():
            tally[entry.state] += 1
        return tally

    def accepted_keys(self) -> list[str]:
        return [key for key in self._ordered_keys() if self.entries[key].state == "accepted"]

    def run(self, *, generate: Callable[[GenerationRequest], tuple[bytes, dict]],
            convert: Callable[[bytes, dict, JobItem], dict],
            conversion_key: str | None = None,
            max_attempts: int = DEFAULT_MAX_ATTEMPTS,
            stop: Callable[[], bool] | None = None) -> dict:
        """Work the pending items until they are done, or until asked to stop.

        `generate` gets a normalized request and returns (png, metadata).
        `convert` gets retained bytes and returns {'artifacts': {name: bytes},
        'record': {...}}, or raises ConversionRefusedError for output that no retry
        will fix. Everything else is retried up to `max_attempts`.

        `conversion_key` identifies the conversion itself — its dimensions, its
        tracer and its options. An item accepted under a different key is
        reconverted from the raster already on disk, which costs nothing: the
        generation cache is keyed by the request and stays valid. Without this,
        rerunning a job at a new artwork size silently kept the old one.
        """
        if self._lock_handle is None:
            raise BatchError("run() needs the job lock; use `with Job.open(...) as job:`")
        if isinstance(max_attempts, bool) or max_attempts < 1:
            raise RequestError(f"max_attempts must be at least 1, got {max_attempts}")
        cancelled = False
        attempts_this_run: Counter[str] = Counter()
        self._reconvert(conversion_key)
        while True:
            pending = self.pending_keys()
            if not pending:
                break
            if stop is not None and stop():
                cancelled = True
                break
            key = pending[0]
            item, entry = self.items[key], self.entries[key]
            if attempts_this_run[key] >= max_attempts:
                self._fail_exhausted(entry)
            else:
                attempts_this_run[key] += 1
                self._work_one(item, entry, generate=generate, convert=convert, conversion_key=conversion_key)
            if entry.state in {"refused", "failed", "duplicate"}:
                self._mint_replacement(item, entry)
        return {**self.status(), "cancelled": cancelled}

    def _fail_exhausted(self, entry: LedgerEntry) -> None:
        entry.state = "failed"
        entry.error = (entry.error or "attempts exhausted")[:MAX_ERROR_CHARS]
        self._save_ledger()

    def _reconvert(self, conversion_key: str | None) -> None:
        """Drop published artifacts whose conversion no longer describes them."""
        if conversion_key is None:
            return
        previous: list[tuple[LedgerEntry, dict[str, str], str | None, str]] = []
        stale: list[str] = []
        for entry in self.entries.values():
            if entry.state != "accepted" or entry.conversion_key == conversion_key:
                continue
            previous.append((entry, entry.artifacts, entry.conversion_sha256, entry.state))
            stale.extend(entry.artifacts)
            entry.artifacts = {}
            entry.conversion_sha256 = None
            # The raster stays: only the tracing has to happen again.
            entry.state = "generated" if entry.png_sha256 else "pending"
        if not previous:
            return
        try:
            self._save_ledger()
        except BaseException:
            for entry, artifacts, conversion_sha256, state in previous:
                entry.artifacts = artifacts
                entry.conversion_sha256 = conversion_sha256
                entry.state = state
            raise
        for name in stale:
            (self.root / name).unlink(missing_ok=True)

    def _ensure_raster(self, item: JobItem, entry: LedgerEntry,
                       generate: Callable[[GenerationRequest], tuple[bytes, dict]]) -> tuple[bytes, dict]:
        """Return retained PNG bytes and metadata, generating and persisting them when absent."""
        raw = self._raw_path(entry, ".png")
        meta_path = self._raw_path(entry, ".json")
        request = item.request(self.settings)
        if entry.attempts > 1 or entry.png_sha256 is not None:
            cached = _restore_raster(raw, meta_path, entry, request)
            if cached is not None:
                return cached
        # The raster is persisted before anything is traced, so a
        # conversion failure never costs another GPU request.
        started = time.monotonic()
        png, meta = generate(request)
        png, meta, digest = _checked_image(png, meta)
        seconds = _recorded_seconds(meta.get("seconds"), started)
        return self._retain_raster(raw, meta_path, item, entry, request, png, meta, digest, seconds)

    def _retain_raster(self, raw: Path, meta_path: Path, item: JobItem, entry: LedgerEntry,
                       request: GenerationRequest, png: bytes, meta: dict, digest: str, seconds) -> tuple[bytes, dict]:
        """Write the raster and its sidecar, then record them on the ledger."""
        _atomic_write_bytes(raw, png)
        _atomic_write_json(meta_path, {**meta, "png_sha256": digest, "key": item.key, "seconds": seconds,
                                       "request": request.as_json()})
        entry.png_sha256 = digest
        entry.seconds = seconds
        entry.state = "generated"
        entry.error = None
        self._save_ledger()
        return raw.read_bytes(), json.loads(meta_path.read_text())

    def _work_one(self, item: JobItem, entry: LedgerEntry, *, generate, convert,
                  conversion_key: str | None = None) -> None:
        entry.state = "running"
        entry.attempts += 1
        self._save_ledger()
        try:
            png, meta = self._ensure_raster(item, entry, generate)
            duplicate = self._first_accepted_with(entry.png_sha256, exclude=item.key)
            if duplicate is not None:
                # Both requests are kept; only one artwork enters the library.
                entry.state, entry.duplicate_of, entry.error = "duplicate", duplicate, None
                self._save_ledger()
                return
            result = convert(png, meta, item)
            self._publish(entry, result, conversion_key=conversion_key)
        except ConversionRefusedError as exc:
            entry.state, entry.error = "refused", str(exc)[:MAX_ERROR_CHARS]
            self._save_ledger()
        except Exception as exc:
            entry.error = f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]
            entry.state = "generated" if entry.png_sha256 else "pending"
            self._save_ledger()

    def _first_accepted_with(self, png_sha256: str | None, *, exclude: str) -> str | None:
        if not png_sha256:
            return None
        for key in self.accepted_keys():
            if key != exclude and self.entries[key].png_sha256 == png_sha256:
                return key
        return None

    def _publish(self, entry: LedgerEntry, result: dict,
                 *, conversion_key: str | None = None) -> None:
        """Write the converted artifacts, then mark the item accepted."""
        artifacts = result.get("artifacts") or {}
        if not artifacts:
            raise BatchError("converter published no artifacts")
        conversion_sha256 = canonical_digest(result.get("record") or {})
        previous = (entry.artifacts, entry.conversion_sha256, entry.conversion_key,
                    entry.state, entry.error, entry.duplicate_of)
        written: dict[str, str] = {}
        try:
            for name, data in artifacts.items():
                payload = _plain_artifact(name, data)
                _atomic_write_bytes(self.root / name, payload)
                written[name] = _digest(payload)
            entry.artifacts = written
            entry.conversion_sha256 = conversion_sha256
            entry.conversion_key = conversion_key
            entry.state = "accepted"
            entry.error = None
            entry.duplicate_of = None
            self._save_ledger()
        except BaseException:
            (entry.artifacts, entry.conversion_sha256, entry.conversion_key,
             entry.state, entry.error, entry.duplicate_of) = previous
            for name in written:
                (self.root / name).unlink(missing_ok=True)
            raise

    def _mint_replacement(self, item: JobItem, entry: LedgerEntry) -> bool:
        """Spend a unit of the retry budget on a fresh candidate for one slot.

        A replacement is a different seed for the same intent — not an extra
        dataset item. It inherits the original's ordinal so the published
        library keeps the order the job was asked for.
        """
        budget = int(self.request.get("replacement_budget", 0))
        used = len(self.items) - len(self.request["items"])
        if used >= budget:
            return False
        origin = item.replaces or item.key
        key = f"{origin}#r{used + 1}"
        if key in self.items:
            return False
        fresh = self._replacement(self.items[origin], key)
        self.items[key] = fresh
        self.entries[key] = LedgerEntry(key=key, request_sha256=fresh.request(self.settings).digest)
        self._save_ledger()
        return True

    def _replacement(self, origin: JobItem, key: str) -> JobItem:
        return JobItem(key=key, subject=origin.subject, seed=_derive_seed(int(self.request["seed"]), key),
                       ordinal=origin.ordinal, style=origin.style, replaces=origin.key)

    # ---- reporting and finalization --------------------------------------
    def _effort(self) -> tuple[int, float]:
        attempts = sum(entry.attempts for entry in self.entries.values())
        seconds = round(sum(entry.seconds or 0 for entry in self.entries.values()), 3)
        return attempts, seconds

    def status(self) -> dict:
        counts = self.counts()
        attempts, seconds = self._effort()
        return {"schema": "tatbot.inkgen-job-status/1", "job_id": self.request["job_id"],
                "root": str(self.root), "requested": len(self.request["items"]),
                "candidates": len(self.items), "counts": counts,
                "accepted": counts["accepted"], "complete": self.is_complete(),
                "attempts": attempts, "generation_seconds": seconds}

    def is_complete(self) -> bool:
        """Every originally requested slot ended with one accepted artwork."""
        accepted = {self.items[key].replaces or key for key in self.accepted_keys()}
        return accepted >= {item["key"] for item in self.request["items"]}

    def report(self) -> dict:
        """Requested, accepted, refused, failed, duplicate — never one number."""
        counts = self.counts()
        attempts, seconds = self._effort()
        return {"requested": len(self.request["items"]), "candidates": len(self.items),
                "accepted": counts["accepted"], "refused": counts["refused"],
                "failed": counts["failed"], "duplicate": counts["duplicate"],
                "pending": counts["pending"] + counts["running"] + counts["generated"],
                "attempts": attempts, "generation_seconds": seconds}


def load_job(root: Path) -> dict:
    """The frozen request of an existing job, for resume and for reporting."""
    path = Path(root) / ".job" / "request.json"
    if not path.is_file():
        raise BatchError(f"{root} is not a generation job directory")
    document = json.loads(path.read_text())
    if document.get("schema") != JOB_SCHEMA:
        raise BatchError(f"{path} is not a {JOB_SCHEMA}")
    contents = {key: value for key, value in document.items() if key != "job_id"}
    if document.get("job_id") != canonical_digest(contents):
        raise BatchError(f"{path} does not match its frozen job ID")
    return document


def replan(request: dict, *, settings: GenerationSettings) -> dict:
    """The same job on different weights is a different job, and says so."""
    items = [JobItem.from_json(row) for row in request["items"]]
    return freeze_request(items, settings=settings, seed=int(request["seed"]),
                          backend=str(request["backend"]),
                          replacement_budget=int(request.get("replacement_budget", 0)),
                          label=str(request.get("label", "")))


__all__ = ["JOB_SCHEMA", "BatchError", "ConversionRefusedError", "Job", "JobBusyError",
           "JobItem", "LedgerEntry", "freeze_request", "load_job", "plan_items", "replan"]


# ---- standalone entry point -------------------------------------------------
# `python batch.py ...` from this directory, with no Tatbot checkout, no fleet
# configuration and no node map. It generates and retains rasters; turning them
# into artwork is DBV3 acquisition's job (`tatbot drawingbot generate`).
def _png_converter(png: bytes, meta: dict, item: JobItem) -> dict:
    stem = f"{item.ordinal:04d}-{item.key}"
    return {"artifacts": {f"{stem}.png": png,
                          f"{stem}.json": json.dumps({**meta, "key": item.key}, indent=2,
                                                     sort_keys=True) + "\n"},
            "record": {"key": item.key, "png": f"{stem}.png", "png_sha256": meta["png_sha256"]}}


def _local_generator():
    from engine import Engine

    engine = Engine()
    engine.pin()
    return engine


def _http_error(error) -> BatchError:
    """Decode a refusal body and wait out a bounded retry_after_s before the next attempt."""
    try:
        detail = json.loads(error.read(1 << 20))
    except ValueError:
        detail = {}
    finally:
        error.close()
    if not isinstance(detail, dict):
        detail = {}
    wait = detail.get("retry_after_s")
    if (isinstance(wait, (int, float)) and not isinstance(wait, bool)
            and (isinstance(wait, int) or math.isfinite(wait)) and wait > 0):
        time.sleep(float(min(wait, 600.0)))
    return BatchError(f"HTTP {error.code}: {detail.get('error') or error.reason}")


def _http_generator(url: str, timeout_s: float):
    import base64
    import urllib.error
    import urllib.request

    timeout_s = _validated_timeout_s(timeout_s)

    def generate(request: GenerationRequest) -> tuple[bytes, dict]:
        # The job's own settings, so the endpoint draws what the job's ledger records, or refuses (a model or
        # revision it does not hold); left out, it drew at its own defaults.
        settings = {k: v for k, v in request.settings.as_json().items() if v is not None}
        body = json.dumps({"provider": "inkgen", "subject": request.subject, "seed": request.seed, **settings,
                           **({"style": request.style} if request.style else {})}).encode()
        post = urllib.request.Request(url.rstrip("/") + "/api/generate", data=body,
                                      headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(post, timeout=timeout_s) as response:
                reply = json.loads(response.read(64 << 20))
        except urllib.error.HTTPError as error:
            raise _http_error(error) from error
        return base64.b64decode(reply["png_base64"], validate=True), {
            "seed": int(reply.get("seed", request.seed)), "prompt": reply.get("prompt"),
            "model": reply.get("model"), "model_revision": reply.get("model_revision"),
            "png_sha256": reply.get("png_sha256"), "seconds": reply.get("seconds")}
    return generate


def _build_parser():
    import argparse

    parser = argparse.ArgumentParser(prog="inkgen-batch", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        p = sub.add_parser(name, help="freeze a job manifest" if name == "plan" else "run or resume a job")
        p.add_argument("root", type=Path)
        p.add_argument("--subject", action="append", default=[], required=True)
        p.add_argument("--count", type=int, required=True)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--style")
        p.add_argument("--replacement-budget", type=int, default=0)
        if name == "run":
            p.add_argument("--api", help="an HTTP generator; omit to load the model in this process")
            p.add_argument("--timeout-s", type=float, default=300.0)
            p.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    status = sub.add_parser("status", help="read an existing job's ledger; contacts nothing")
    status.add_argument("root", type=Path)
    return parser


def _validated_api(raw: str | None) -> str | None:
    if raw is None:
        return None
    url = raw.strip()
    try:
        endpoint = urlsplit(url)
        _ = endpoint.port  # urlsplit checks an explicit port only when read.
    except ValueError:
        raise RequestError("--api has an invalid host or port") from None
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname:
        raise RequestError("--api must be an absolute HTTP or HTTPS URL with a host")
    return url


def _validated_timeout_s(raw: float) -> float:
    if isinstance(raw, bool) or not math.isfinite(raw) or raw <= 0:
        raise RequestError(f"timeout_s must be a finite positive number, got {raw}")
    return float(raw)


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "status":
        # Acquiring the job would reconcile it (failed back to pending) and rewrite the ledger.
        print(json.dumps(Job.peek(args.root).report(), indent=2, sort_keys=True))
        return 0

    api = _validated_api(getattr(args, "api", None))
    if args.command == "run":
        if args.max_attempts < 1:
            raise RequestError(f"max_attempts must be at least 1, got {args.max_attempts}")
        _validated_timeout_s(args.timeout_s)
    settings = GenerationSettings.from_env()
    items = plan_items(args.subject, args.count, seed=args.seed, style=args.style)
    request = freeze_request(items, settings=settings, seed=args.seed,
                             backend="local" if api is None else "endpoint",
                             replacement_budget=args.replacement_budget)
    if args.command == "plan":
        job = Job.open(args.root, request)
        print(json.dumps({"job_id": job.request["job_id"], "root": str(job.root),
                          "items": len(job.items)}, indent=2))
        return 0

    if api is not None:
        generate = _http_generator(api, args.timeout_s)
    else:
        engine = _local_generator()
        request = replan(request, settings=engine.settings)
        generate = engine.generate
    with Job.open(args.root, request) as job:
        status_document = job.run(generate=generate, convert=_png_converter,
                                  max_attempts=args.max_attempts)
        print(json.dumps({**status_document, "report": job.report()}, indent=2, sort_keys=True))
        return 0 if job.is_complete() else 1


if __name__ == "__main__":
    raise SystemExit(main())

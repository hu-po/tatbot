"""What the kiosk's History button shows: every run of the arm, and the scans that can be opened from it.

`tatbot ros history` names the runs, each a scan, drawing, tattoo, calibration or experiment with what it was calibrated
with (scripts/lib/tatbot_run_history.py). The last answer is kept here, so the list is there at once and with the rig
asleep. `tatbot ros scan-report` prepares one run's scan on the ros node and copies it here, where it opens again
without asking. Listing also starts copying the newest scan the ros node has prepared, so that it opens at once.
"""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from tatbot_mcp.backend import log_words
from tatbot_mcp.scan_sites import site_words

RUN_ID = re.compile(r"\d{8}T\d{6}Z-[A-Za-z0-9-]+")
CACHE = Path("~/.cache/tatbot/scans")
KEPT = 40                     # scans kept here, the newest runs'
LAST_ANSWER = "history.json"
LIST_TTL_S = 10.0
LIST_TIMEOUT_S, PREPARE_TIMEOUT_S = 30.0, 600.0
BUSY = 6                      # the CLI's exit code while a draw or touch runs
THREE_CDN = "https://cdn.jsdelivr.net/npm/three@0.185.1/"    # what a scan's page loads its 3D library from ...
THREE_HERE = "/assets/three/"                                # ... and the copy the kiosk's build serves (vite.config.ts)
# The page's colours before 2026-12-27, for the scans built with them: tatbot.ai's, as the page now has them.
RECOLOURED = {"22d3ee": "c7b4fb", "50dcff": "ddd1fd", "[16, 28, 42, 255]": "[30, 24, 46, 255]",
              "Cyan: touching": "Purple: touching"}

Run = Callable[[list[str], float], "subprocess.CompletedProcess[str]"]


def _run(argv: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)


class ScanError(Exception):
    """Why a scan cannot be shown, in words for the kiosk's screen."""


@dataclass
class HistoryShelf:
    """`tatbot` is the CLI's path, or None for a kiosk with no rig: it then shows only what is saved here."""

    tatbot: Path | None
    root: Path = field(default_factory=CACHE.expanduser)
    run: Run = _run
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)          # the list
    _copying: threading.Lock = field(default_factory=threading.Lock, init=False)       # one build or copy at a time
    _listed: list[dict] | None = field(default=None, init=False)
    _listed_at: float | None = field(default=None, init=False)
    _note: str = field(default="", init=False)

    def runs(self, saved: bool = False) -> dict:
        """Every run, newest first, each with `here` (its scan opens at once), and a note when the ros node did not
        answer. `saved` gives the last answer without asking for a new one."""
        if self._listed is None:
            self._listed = self._saved()
        if self.tatbot and not saved:
            with self._lock:
                if self._listed_at is None or time.monotonic() - self._listed_at > LIST_TTL_S:
                    self._ask()
                    self._listed_at = time.monotonic()
                    self._copy_newest()
        rows = {row["run_id"]: {**row, "here": False} for row in self._listed}
        for summary in self.root.glob("*/summary.json"):
            with contextlib.suppress(OSError, ValueError):
                made = json.loads(summary.read_text(encoding="utf-8"))
                run_id = summary.parent.name
                row = rows.get(run_id) or {"run_id": run_id, "type": "ultrasound", "title": "", "seconds": made.get("seconds")}
                rows[run_id] = {**row, "scan": "made", "verdict": made.get("verdict"), "here": True}
        return {"runs": [rows[run_id] for run_id in sorted(rows, reverse=True)], "note": "" if saved else self._note}

    def _saved(self) -> list[dict]:
        with contextlib.suppress(OSError, ValueError):
            return json.loads((self.root / LAST_ANSWER).read_text(encoding="utf-8"))
        return []

    def _copy_newest(self) -> None:
        newest = max((row["run_id"] for row in self._listed or [] if row.get("scan") == "made"), default=None)
        if newest and not self._here(newest) and not self._copying.locked():
            threading.Thread(target=self._copy, args=(newest,), daemon=True).start()

    def _here(self, run_id: str) -> bool:
        return (self.root / run_id / "report.html").is_file()

    def _copy(self, run_id: str) -> None:
        with contextlib.suppress(ScanError):    # the arm began to work, say: opening the scan tries again and says why
            self.prepare(run_id)

    def _ask(self) -> None:
        try:
            done = self.run([str(self.tatbot), "ros", "history", "--json"], LIST_TIMEOUT_S)
            answer = next(line for line in reversed(done.stdout.splitlines()) if line.startswith('{"history"'))
            rows = json.loads(answer)["history"]
        except (OSError, subprocess.TimeoutExpired, StopIteration, ValueError):
            self._note = "The arm computer did not answer. Showing what was saved here."
            return
        for row in rows:
            if row.get("site"):
                words = site_words(row["site"])
                row["site"] = words[:1].upper() + words[1:]
            if why := str(row.get("why") or ""):   # the run's own last words, as the chat says them
                why = log_words(why[:1].lower() + why[1:])
                row["why"] = why[:1].upper() + why[1:]
        self._listed, self._note = rows, ""
        with contextlib.suppress(OSError):           # a full disk costs the copy, not the list
            self.root.mkdir(parents=True, exist_ok=True)
            fresh = self.root / f"{LAST_ANSWER}.new"
            fresh.write_text(json.dumps(rows), encoding="utf-8")
            fresh.replace(self.root / LAST_ANSWER)

    def prepare(self, run_id: str) -> None:
        """Have the scan's copy here, building it on the ros node when it has none yet."""
        if not RUN_ID.fullmatch(run_id):
            raise ScanError("No such scan.")
        if self._here(run_id):
            return
        with self._copying:                                      # a second tap finds it done
            if self._here(run_id):
                return
            if self.tatbot is None:
                raise ScanError("This scan is not saved here.")
            try:
                done = self.run([str(self.tatbot), "ros", "scan-report", run_id, "--fetch", str(self.root)], PREPARE_TIMEOUT_S)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise ScanError("The arm computer did not answer.") from exc
            if done.returncode == BUSY:
                raise ScanError("The arm is working. Open this scan when it has finished.")
            if done.returncode or not self._here(run_id):
                said = [line for line in (done.stdout + done.stderr).splitlines() if line.startswith("scan-report:")]
                raise ScanError(said[-1].removeprefix("scan-report: ") if said else "This scan could not be prepared.")
            self._listed_at = None
            for old in sorted(self.root.glob("*T*Z-*"), reverse=True)[KEPT:]:
                if old.name != run_id:
                    shutil.rmtree(old, ignore_errors=True)

    def page(self, run_id: str) -> str | None:
        """The scan's page, in the kiosk's colours and with its 3D library from this computer; None without a copy."""
        path = self.root / run_id / "report.html"
        if not RUN_ID.fullmatch(run_id) or not path.is_file():
            return None
        page = path.read_text(encoding="utf-8").replace(THREE_CDN, THREE_HERE)
        for old, new in RECOLOURED.items():
            page = page.replace(old, new)
        return page

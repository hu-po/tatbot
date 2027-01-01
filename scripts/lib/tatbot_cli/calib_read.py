"""What an arm's installed calibrations rest on: when each was measured, the tour the overhead camera's took, and how far
the wrist's stickers have stood since from where it puts them.

Sent to the ros node on stdin (`python3 - ARM CALIB_DIR`), so it uses the standard library alone. It reads files.
"""

import contextlib
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

RECENT = 9   # sightings: one taken as the arm moves off reads tens of pixels, so their median is what counts
STACK_RUNS = Path.home() / "tatbot-logs" / "ros-stack"
WRIST_FILES = {"hand_eye": "hand-eye-wrist-gauge", "gauge": "wrist-gauge"}   # a lens's camera mounts, and a pen's or marker's


def _read(path):
    with contextlib.suppress(OSError, ValueError):
        return json.loads(path.read_text())
    return {}


def _run_utc(run):
    stamp = re.match(r"(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)Z", run)
    return "{}-{}-{}T{}:{}:{}Z".format(*stamp.groups()) if stamp else None


def _log_sightings(log, registration):
    """One stack run's sightings of the wrist's stickers against this registration, oldest first. The watch writes its
    last sighting again on every row, so a row that repeats one is passed over unparsed."""
    seen, before = {}, None
    with log.open(errors="replace") as rows:
        for row in rows:
            last = row.partition('"last": ')[2][:48]
            if registration not in row or last.startswith("null") or last == before:
                continue
            before = last
            with contextlib.suppress(ValueError):
                sighting = json.loads(row)["last"]
                seen[sighting["stamp_ns"]] = sighting
    return [seen[stamp] for stamp in sorted(seen)]


def sightings(runs, registration, since):
    """The newest sightings against the registration, back to the stack run it was measured under."""
    found = []
    for log in sorted(runs.glob("2*/registration-watch.jsonl"), reverse=True):
        found = _log_sightings(log, registration) + found
        if len(found) >= RECENT or log.parent.name < since:
            break
    return found[-RECENT:]


def overhead(calib, runs, arm):
    path = calib / f"arm-registration-{arm}-current.json"
    if not path.is_file():
        return None
    raw = path.read_bytes()
    run = Path(json.loads(raw)["camera_bundle_path"]).parent
    seen = sightings(runs, hashlib.sha256(raw).hexdigest(), run.name)
    last = seen[-1]["stamp_ns"] / 1e9 if seen else None
    return {"run": run.name, "utc": _run_utc(run.name), "argv": _read(run / "meta.json").get("cmd", {}).get("argv") or [],
            "sightings_px": [row["median_px"] for row in seen], "limit_px": seen[-1]["limit_px"] if seen else None,
            "seen_utc": last and dt.datetime.fromtimestamp(last, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def wrist(calib, arm):
    """{kind: {camera role: {"utc", "serial", "spread_m"}}} of the camera mounts measured on the palette's tag."""
    found = {}
    for kind, name in WRIST_FILES.items():
        records = {path.stem.removeprefix(f"{name}-{arm}-"): _read(path) for path in calib.glob(f"{name}-{arm}-*.json")}
        found[kind] = {role: {"utc": record.get("utc"), "serial": record.get("serial"), "spread_m": record.get("tip_spread_m")}
                       for role, record in records.items() if record.get("independent_hand_eye")}
    return found


def main(argv):
    arm, calib = argv[0], Path(argv[1]).expanduser()
    print(json.dumps({"ok": True, "overhead": overhead(calib, STACK_RUNS, arm), "wrist": wrist(calib, arm)}))


if __name__ == "__main__":
    main(sys.argv[1:])

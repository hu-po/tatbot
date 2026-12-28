"""Run SonoBench placements directly in the Sim 2 environment. See the tatbot_mcp README."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __package__:
    from . import scan_worker
else:
    import scan_worker


class _Visitor:
    """Use the worker's normal checkpoints and ask it to complete or interrupt the scan."""

    def __init__(self, stop):
        self.commands = iter((b"progress\n", b"later\n", b"stop\n" if stop else b"receipt\n"))

    def readline(self, limit):
        return next(self.commands)

    def write(self, data):
        pass

    def flush(self):
        pass


def _replay(path):
    from tatbot_sim2 import scan_setup

    return scan_setup.clearance(path)


def _static(source, body):
    from tatbot_sim2 import scan_setup

    return scan_setup.support(source["body_placement"]["pose"], body)


def geometry_clear(row):
    """The setup could stand and the arm kept clear of it. These benchmark plans press so lightly that not even the
    lens may trip the live depth check, so no hit is allowed at all; a deployed plan's press trips it."""
    contracts = str(Path(__file__).resolve().parents[5] / "python/tatbot_contracts/src")
    if contracts not in sys.path:
        sys.path.insert(0, contracts)
    from tatbot_contracts import scan_setup

    return not row["hits"] and not scan_setup.faults({**row, "deepest_mm": 0.0})


def _passed(row):
    if not geometry_clear(row):
        return False
    if row["stop"]:
        return row["status"] == "stopped"
    if row.get("site") in scan_worker.PLAN_SITES:
        return row["status"] == "completed" and row["passes"] == 4 and (row["coupled"] or 0) > 0
    return row["status"] == "completed" and row["passes"] == 2 and (row["coupled"] or 0) > 0


def _run(job):
    from tatbot_sim2 import drive, resolve

    root, site, body, stop = job
    case = root / f"{site}_{body}" / ("stop" if stop else "complete")
    case.mkdir(parents=True, exist_ok=False)
    row = {"site": site, "body": body, "stop": stop, "passed": False}
    try:
        source = scan_worker.scan_input(site, body=body)
        (case / "source.json").write_text(json.dumps(source, indent=2))
        row.update(_static(source, body))
        r = resolve.resolve(source, "rigid-contact", Path.cwd())
        visitor = scan_worker.ScanOperator(_Visitor(stop), later_s=scan_worker.checkpoint(source))
        path = drive.run_batch(r, case / "batch", operator=visitor)
        row.update(status=visitor.status, **_replay(path))
        row["passed"] = _passed(row)
    except Exception as exc:
        (case / "error.txt").write_text(traceback.format_exc())
        row["error"] = str(exc)
    (case / "result.json").write_text(json.dumps(row, indent=2, allow_nan=False))
    print(site, body, case.name, row, flush=True)
    return row


def main():
    from tatbot_site import identities

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--site", choices=(*scan_worker.POSITIONS, *scan_worker.PLAN_SITES), action="append")
    parser.add_argument("--body", choices=identities.bodies(), action="append")
    parser.add_argument("--stop", action="store_true", help="interrupt at the late visit checkpoint")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    jobs = [
        (root, site, body, args.stop)
        for body in dict.fromkeys(args.body or identities.bodies())
        for site in dict.fromkeys(args.site or scan_worker.POSITIONS)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(_run, jobs))
    with (root / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    return int(not all(row["passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())

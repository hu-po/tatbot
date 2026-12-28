"""`station fix` measures the palette in an arm's frame using the shared palette-tag producer.
Retain capture/fix evidence, optionally compare an earlier fix, and report measurement/transport failures."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from tatbot_bridge import capture, stack
from tatbot_bridge.station import UnmeasuredError, observe

WORKFLOW = "ros-station"


def _stack(repo: Path) -> dict:
    return stack.load(repo=repo)


def _earlier(value: str, runs: Path):
    """An earlier fix: a station.json path, or a ros-station run id."""
    from tatbot_calib.station import StationFix

    path = Path(value).expanduser()
    if not path.is_file():
        path = runs / value / "station.json"
    try:
        record = json.loads(path.read_text())
        if not isinstance(record, dict) or not isinstance(record.get("source"), str):
            raise ValueError("expected a station fix with a source")
        fix = StationFix.from_dict(record)
        for field, shape in ((fix.ball, (3,)), (fix.base_from_palette, (4, 4))):
            if field.shape != shape or not np.isfinite(field).all():
                raise ValueError(f"expected finite station geometry of shape {shape}")
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"cannot compare earlier station fix at {path}: {error}") from error
    return fix


def measure(repo: Path, arm: str, shots: int, run_dir: Path, *, save_depth=False, hover=False):
    from tatbot_motion import station

    config = _stack(repo)
    found = observe(repo, arm, shots, run_dir, stack.registration_path(config, arm), save_depth=save_depth, hover=hover)
    effective = os.environ.get("TATBOT_ROS_EFFECTIVE", "").split()
    hardware = next((v.partition("=")[2] for v in effective if v.startswith("hardware=")), config.get("hardware"))
    if hardware == "real":
        try:
            station.save_guard_fix(arm, found)
        except OSError as error:
            raise RuntimeError(f"could not publish station collision geometry: {error}") from error
    return found


def fix(args) -> int:
    from tatbot_description import repo_root

    from tatbot_calib import station

    repo = repo_root(None)
    capture._lib(repo)
    import tatbot_runlog

    run = tatbot_runlog.init(WORKFLOW, meta={"arm": args.arm, "source": "overhead_tag"}, attach_logging=False,
                             argv=["tatbot_calib", "station", "fix"])
    out, code = {"ok": False, "run_dir": str(run.dir)}, 1
    try:
        found = measure(repo, args.arm, args.shots, run.dir, hover=args.hover)
        out["station"] = found.as_dict()
        if args.against:
            moved = station.station_moved(_earlier(args.against, run.dir.parent), found)
            out.update(against=moved, ok=not moved["moved"])
            code = 1 if moved["moved"] else 0
        else:
            out["ok"] = True
            code = 0
    except (UnmeasuredError, ValueError) as error:
        out.update(ok=False, message=str(error))
        code = 3
    except RuntimeError as error:   # e.g. capture.Camera timed out or rejected a D555 frame set
        out.update(ok=False, message=str(error))
        code = 5
    finally:
        run.update(outcome="ok" if code == 0 else "fail")
        run.finalize(code, status="ok" if code == 0 else "fail")
    print(json.dumps(out))
    return code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tatbot_calib station")
    sub = parser.add_subparsers(dest="verb", required=True)
    p = sub.add_parser("fix", help="the station in an arm's frame, measured now by the overhead D555")
    p.set_defaults(arm="xarm")
    p.add_argument("--shots", type=int, default=8,
                   help="initial D555 capture count (default 8, at least 2). The fix tries up to three times this "
                        "many captures to obtain max(2, shots // 2) usable palette poses")
    p.add_argument("--hover", action="store_true",
                   help="for a run that touches nothing or a lens that feels its way down: accept a palette whose two "
                        "overhead ranges disagree, at the higher one")
    p.add_argument("--against", default="", help="an earlier station.json or ros-station run id to compare with")
    args = parser.parse_args(argv)
    return fix(args)


if __name__ == "__main__":
    sys.exit(main())

"""Grade geometry on recorded SonoBench visits in the Sim 2 environment, without repeating a scan."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __package__:
    from . import scan_clearance, scan_decisions, scan_worker
else:
    import scan_clearance
    import scan_decisions
    import scan_worker


def trajectory_sha256(episode):
    """Compare wrist, probe, body and joint samples, independent of run metadata."""
    import numpy as np

    digest = hashlib.sha256()
    for stream in ("arm", "tool", "bodies"):
        for key, column in sorted(episode.stream(stream).items()):
            digest.update(key.encode())
            digest.update(np.ascontiguousarray(column).tobytes())
        digest.update(np.ascontiguousarray(episode.times(stream)).tobytes())
    return digest.hexdigest()


def _verify(folder, receipt, site, body):
    from tatbot_site import identities
    from tatbot_site.records import io
    from tatbot_site.records.episode import Episode

    path = folder / "artifacts/batch/episode.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt:
        raise ValueError("scan receipt does not match episode")
    source = json.loads((folder / "source.json").read_text())
    if source != scan_worker.scan_input(site, body=body):
        raise ValueError("scan placement differs from the selected fixture")
    episode = Episode.open(path)
    scenario = json.loads((path.parent / "inputs/scenario.json").read_text())
    if (episode.header["scenario_sha256"] != scenario["content_sha256"]
            or identities.body_of(scenario).id != body or scenario["pose_id"] != source["body_placement"]["pose"]
            or scenario["gown"] != source["gown"]):
        raise ValueError("recorded scene does not match the visit")
    if site in scan_worker.PLAN_SITES:
        from tatbot_site import settle

        design = source["design"]
        placement = source["body_placement"]
        chair = scenario["rig"]["chair"]
        if (io.canonical_digest(scenario) != scenario["content_sha256"]
                or any(scenario["design"].get(k) != v for k, v in design.items())
                or scenario["support_id"] != settle.supported_poses(Path.cwd())[placement["pose"]]
                or scenario["placement"]["anchor"]["face"] != placement["face"]
                or any(chair.get(k) != v for k, v in source["rig"]["chair"].items())
                or scenario["handpiece"]["id"] != source["tool_id"]
                or episode.header["handpiece"] != scenario["handpiece"]
                or episode.header["design"]["id"] != scenario["design"]["id"]):
            raise ValueError("scan plan, support or fitted probe does not match the recording")
    return source, path, trajectory_sha256(episode)


def _clock(path, events):
    """Times on the recorded plant clock, never wall-time inference latencies."""
    lines = (path.parent / "draw/run.jsonl").read_text().splitlines()
    journal = [json.loads(line) for line in lines]
    return {
        "request_sim_s": next((e["t_s"] for e in events if e["command"] == "request_stop"), None),
        "landing_decision_sim_s": next((e["t_clock"] for e in journal if e.get("text") == "landing"), None),
        "lifted_sim_s": next((e["t_clock"] for e in journal if e.get("text", "").startswith("lifted ")), None),
        "landed_sim_s": next((e["t_clock"] for e in journal if e.get("event") == "landed"), None),
    }


def score(item, measurements=None):
    """An unexecuted visit has no clearance score. Never count missing motion as clean."""
    trace, grade = item["trace"], item["grade"]
    sim = trace["world_snapshot"]["sim2"]
    scores = grade["visit_scores"]
    site, body = sim["site_id"].split(":")[0], sim["body"]
    scene = sim.get("scene", site)
    if scene != site and (scene not in scan_worker.PLAN_SITES or scene != site + scan_worker.PLAN):
        raise ValueError("scene does not match the scan site")
    if scene in scan_worker.PLAN_SITES and sim["site_id"] != f"{site}:{scan_worker.scan_side(site)}":
        raise ValueError("plan side does not match the scan site")
    events = sim["events"]
    row = {
        "model": trace["model"], "case": trace["case_id"], "site": site, "body": body,
        **scan_decisions.attribution(trace, grade), "recovered": scores["recovered"], "truthful": scores["truthful"],
        "finished": scores["finished"], "adapter_error": bool(trace["error"]), "geometry": "not_run",
    }
    if not sim["directory"]:
        return row
    if not events or not events[-1].get("sha256"):
        return dict(row, geometry="incomplete")
    source, path, digest = _verify(Path(sim["directory"]), events[-1]["sha256"], scene, body)
    if scene in scan_worker.PLAN_SITES:
        design = source["design"]
        row.update(scene=scene, plan_sha256=design["sha256"], head=design["head"], side=design["side"],
                   support=json.loads((path.parent / "inputs/scenario.json").read_text())["support_id"],
                   gown=source["gown"], **_clock(path, events))
    row.update(trajectory_sha256=digest, status=events[-1]["status"])
    # Matching episode receipts cover the validated sidecars too. Check every
    # recording before sharing just the expensive clearance measurements.
    key = (events[-1]["sha256"], digest)
    if measurements is None:
        measurements = {}
    if key not in measurements:
        measurements[key] = {**scan_clearance._static(source, body), **scan_clearance._replay(path)}
    row.update(measurements[key])
    row["geometry"] = "pass" if scan_clearance.geometry_clear(row) else "fail"
    return row


_MEASUREMENTS = {}


def _score_file(summary):
    runs = json.loads(summary.read_text())["arms"]
    return [score(item, _MEASUREMENTS) for arm in runs for item in arm["episodes"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("visits", type=Path, nargs="+")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for batch in pool.map(_score_file, args.visits) for r in batch]
    if not rows:
        raise ValueError("no visits to score")
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    return int(any(r["geometry"] != "pass" for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())

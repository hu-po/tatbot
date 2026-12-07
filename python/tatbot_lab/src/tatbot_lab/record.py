"""A wiki experiment record written from studies' ledgers: the question, the bounds, and every read trial's numbers,
the wrist's and the overhead's latest reads. What a person saw and why is theirs to add below it."""
from __future__ import annotations

import statistics
import subprocess
from pathlib import Path

import yaml

from tatbot_lab import store

HEADER = ("| trial | cell | technique | ink | trim mm | speed mm/s | other settings | wrist dL (floor) | overhead dL "
          "| ink width mm | speckle | notes |\n" + "|---" * 12 + "|")


def owner_repo(url: str | None = None) -> str:
    """owner/name of the repository this code runs from: the wiki's owner_repo."""
    if url is None:
        url = subprocess.run(["git", "-C", str(Path(__file__).parent), "remote", "get-url", "origin"],
                             capture_output=True, text=True, check=True).stdout
    owner, name = url.strip().removesuffix(".git").replace(":", "/").split("/")[-2:]
    return f"{owner}/{name}"


def _num(value, spec: str = "g") -> str:
    """A measured value as written, blank where the read could not measure it; never a negative zero."""
    return "" if value is None else format(value + 0.0, spec)


def _latest(trial: dict, instrument: str) -> dict:
    reads = [r for r in trial.get("reads", []) if r["instrument"] == instrument and r.get("side") == "after"
             and r.get("metrics")]
    return reads[-1]["metrics"] if reads else {}


def _notes(trial: dict, m: dict) -> str:
    notes = []
    for cycle in (m.get("carry") or [])[:1]:
        if cycle.get("strong_mm") is not None:
            notes.append(f"first dip strong over {cycle['strong_mm']:g} mm"
                         + (" and still going at the next dip" if cycle["outlasted"] else ""))
    amplitudes = [(a, p) for q in m.get("bands") or [] if q.get("amplitude_dL")   # reads before 2026-11-15 had none
                  for a, p in zip(q["amplitude_dL"], q["periods_mm"], strict=True)]
    if amplitudes:
        amplitude, period = max(amplitudes)
        notes.append(f"strongest band {period:.1f} mm, {amplitude:.1f} L*")
    if trial["technique"] == "corners" and (ends := m.get("stroke_ends")):
        notes.append("ends over the middles: " + ", ".join(f"{k} {ends[f'{k}_over_middles']:g}"
                                                          for k in ("starts", "stops", "turns")
                                                          if ends.get(f"{k}_over_middles") is not None))
    return "; ".join(notes + [trial.get("hypothesis") or ""]).strip("; ").replace("|", "/")


def _row(trial: dict) -> str:
    wrist, overhead = _latest(trial, "wrist"), _latest(trial, "overhead")
    settings = dict(trial["settings"])
    trim, speed = settings.pop("trim_mm"), settings.pop("speed_mm_s")
    widths = [w for w in wrist.get("ink_width_mm") or [] if w is not None]
    speckle = (wrist.get("speckle") or {}).get("share")
    cells = [trial["id"], f"{trial['placement']['sheet']}/{trial['placement']['cell']}", trial["technique"],
             ",".join(trial["inks"]), f"{trim:g}", f"{speed:g}", ", ".join(f"{k} {v:g}" for k, v in settings.items()),
             f"{_num(wrist.get('dL_mean'))} ({_num(wrist.get('noise_dL'))})".strip() if wrist else "",
             _num(overhead.get("dL_mean")), _num(statistics.mean(widths) if widths else None, ".2f"),
             _num(speckle, ".1%"), _notes(trial, wrist)]
    return "| " + " | ".join(cells) + " |"


def _section(study: dict, trials: list[dict]) -> str:
    bounds = ", ".join(f"{k} {lo:g}..{hi:g}" for k, (lo, hi) in study["bounds"].items())
    constants = ", ".join(f"{k} {v:g}" for k, v in study["constants"].items())
    read = [t for t in trials if t["status"] == "read"]
    rest = [f"{t['id']} {t['technique']} at trim {t['settings']['trim_mm']:g} ({t['status']})"
            for t in trials if t["status"] != "read"]
    return "\n".join([
        f"## {study['id']}", "", study["question"], "",
        f"{', '.join(study['cartridges'])} in {', '.join(study['inks'])} on the {study['arm']}, "
        f"{study['stencil']['layout']} print ({study['stencil']['pattern_id'][:16]}), {study['cell_mm']:g} mm cells. "
        f"Bounds: {bounds}. Held: {constants}.", "", HEADER, *map(_row, read), "",
        *([f"Not read: {'; '.join(rest)}.", ""] if rest else [])])


def experiment(study_ids: list[str], experiment_id: str) -> str:
    """The record of `experiment_id` (its directory's name under the wiki's experiments/) from these studies."""
    studies = [(store.load(s), list(store.trials(s).values())) for s in study_ids]
    trials = [t for _, ts in studies for t in ts]
    read = [t for t in trials if t["status"] == "read"]
    dates = [r["at"][:10] for t in read for r in t.get("reads", [])]
    if not dates:
        raise ValueError(f"no read trial in {', '.join(study_ids)}: nothing to record")
    runs = sorted({(s["id"], t["placement"]["plan"], t["placement"]["run"], t["run"]["run_id"])
                   for s, ts in studies for t in ts if t["status"] == "read" and (t.get("run") or {}).get("run_id")})
    darkening = [_latest(t, "wrist").get("dL_mean") for t in read]
    darkening = [d for d in darkening if d is not None]
    meta = {
        "id": f"experiments.{experiment_id}", "kind": "experiment",
        "summary": f"{len(read)} of {len(trials)} lab trials read on the {' and '.join(sorted({s['arm'] for s, _ in studies}))} in "
                   f"{', '.join(study_ids)}" + (f"; wrist darkening {min(darkening):g} to {max(darkening):g} dL"
                                                if darkening else "") + ". Generated by `tatbot lab record`.",
        "status": "current", "updated": max(dates), "owner_repo": owner_repo(),
        "question": " ".join(s["question"] for s, _ in studies),
        "implementation": "tatbot lab studies " + ", ".join(study_ids) + "; ros-draw runs "
                          + ", ".join(f"{s}/{p}/{r} {rid}" for s, p, r, rid in runs),
    }
    front = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=10_000)
    return (f"---\n{front}---\n\n# {experiment_id}\n\nWritten from the studies' ledgers by `tatbot lab record`: each "
            "trial's latest wrist and overhead reads after the draw. Ink width is the strokes' mean.\n\n"
            + "\n".join(_section(s, ts) for s, ts in studies))

"""`tatbot ros cartridge status|fit` and `tatbot ros calib apply`'s tip, on the ROS owner: the arm's fitted cartridge
and each cartridge's measured tip, in calib/cartridge-<arm>.json beside the deployed repo (cartridge_fit), which deploy
never touches. Moves nothing; the CLI restarts a running stack afterwards so it plans with them.

    status
    fit lutin-5rl-mast --instance "box 2"
    adopt --run 20261110T161721Z-node-4625 --across-only --derive-gauges
    remember --run 20261120T195532Z-node-7eaa

A swap run's candidate (tatbot_calib.swap) carries each wrist camera's gauge as that camera measured it, and adopt
installs those with its tip in place of deriving them. A `calib cartridge` wrist pass (its tcp held) is also stored as
its type's whole calibration (cartridge_fit.store), which a fit of that type restores; `remember` stores one after
the fact, with the type's tip as the record holds it.

Prints one JSON line, `ok` false with the exit code and why when it refuses.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import cartridge_fit
import gauge_derive
import probe_calibration_adopt
import tool_spec
import tool_urdf

CALIB_RUNS = Path("~/tatbot-logs/ros-calib")   # where `calib run` and `calib sweep` leave candidate.json
TOUCH_CARRIES_M = 0.005   # tatbot_motion.station.TOUCH_TCP_CHANGE_M: past it the station touch is another seat's
HELD_TIP_MATCH_M = 1e-5   # a tcp_held wrist pass's gauges were pinned to its fit.tip_m; refuse a mismatched record tip


class RefusedError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def record(repo: Path, arm: str) -> dict:
    """The arm's record; its first is seeded from the deployed section."""
    workspace = tool_spec.read_workspace(repo)
    if arm not in workspace:
        raise RefusedError(2, f"config/workspace.yaml has no {arm} section")
    return cartridge_fit.load(repo, arm) or cartridge_fit.seeded(workspace[arm], arm)


def install(repo: Path, arm: str, new: dict) -> None:
    """Write the record once the robot description can carry it: tool_urdf refuses a tool with no mount on the arm
    and a measured tip far from its datasheet's or leaning off the bore, which would stop the stack from starting."""
    workspace = tool_spec.read_workspace(repo)
    try:
        tool_urdf.tip(repo, arm, {**workspace, arm: cartridge_fit.fitted_section(workspace[arm], new)})
    except (ValueError, tool_spec.ToolMountError) as error:
        raise RefusedError(3, str(error)) from None
    cartridge_fit.write(repo, new)


def _same_machine(repo: Path, tool_a: str | None, tool_b: str) -> bool:
    """tatbot_description.same_machine: two cartridges in one machine body (config/tools/<id>.yaml `body`)."""
    if tool_a == tool_b:
        return True
    try:
        bodies = [tool_spec.load_tool(tool, repo).raw.get("body") for tool in (tool_a, tool_b)]
    except (OSError, ValueError, TypeError):
        return False
    return bool(bodies[0]) and bodies[0] == bodies[1]


def touch_carries(repo: Path, touch: dict, tool_id: str, tcp: list[float]) -> str | None:
    """Why the station touch would not carry to the fitted cartridge's tcp, or None: the rules of
    station.touched_palette that need no fresh fix (the tool or its machine, how far the tcp moved). A dip checks the
    rest, the palette's move and the registration, against its own fix."""
    if not touch:
        return "the station has not been touched with this arm"
    if not _same_machine(repo, touch.get("tool_id"), tool_id):
        return f"the station was touched with {touch.get('tool_id')}, another machine than {tool_id}"
    moved = math.dist(tcp, touch.get("tcp_m") or [math.inf] * 3)
    if moved > TOUCH_CARRIES_M:
        return f"the tcp stands {moved * 1000:.1f} mm from the touch's, past {TOUCH_CARRIES_M * 1000:.0f}"
    return None


def _measured_with(repo: Path, arm: str, fitted: dict, tcp: list[float]) -> dict:
    """What the station touch and each wrist gauge were measured with, whether they predate the cartridge, and
    whether the touch carries to its tcp."""
    calib = cartridge_fit.calib_dir(repo)
    since = fitted.get("fitted_utc") or ""

    def read(path: Path) -> dict:
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return {}

    touch = read(calib / f"station-touch-{arm}.json")
    tip = fitted["tips"][fitted["tool_id"]]
    restored = tip["source"] if cartridge_fit.tip_state(fitted) == "restored" else None
    gauges = {}
    for path in sorted(calib.glob(f"wrist-gauge-{arm}-*.json")):
        gauge = read(path)
        gauges[path.stem.removeprefix(f"wrist-gauge-{arm}-")] = {
            "measured_with": gauge.get("measured_with"), "utc": gauge.get("utc"),
            "derived": (gauge.get("derived") or [{}])[-1].get("run"),
            "current": gauge.get("measured_with") == fitted["tool_id"] and (
                str(gauge.get("utc") or "") >= since or (restored is not None and gauge.get("run") == restored))}
    return {"station_touch": {"tool_id": touch.get("tool_id"), "measured_utc": touch.get("measured_utc"),
                              "height_source": touch.get("height_source") or None,
                              "before_fit": bool(touch) and str(touch.get("measured_utc") or "") < since,
                              "not_carried": touch_carries(repo, touch, fitted["tool_id"], tcp)},
            "gauges": gauges}


def status(repo: Path, arm: str) -> dict:
    """The fitted cartridge, its tip and how it stands, what was measured with it, and what to measure next: nothing
    when fit restored a stored calibration, `calib cartridge` after a swap to a fresh cartridge of a type the arm has
    measured, or the full chain for a type it never has, a station touch that does not carry, or an outdated gauge."""
    rec = record(repo, arm)
    tip = rec["tips"][rec["tool_id"]]
    state = cartridge_fit.tip_state(rec)
    section = tool_spec.read_workspace(repo)[arm]
    measured = _measured_with(repo, arm, rec, [float(section[f"pen_tip_offset_{axis}"]) for axis in "xyz"])
    todo = []
    if state == cartridge_fit.NOMINAL:
        todo.append(f"tatbot ros calib sweep, then tatbot ros calib apply --run <its run>: "
                    f"{rec['tool_id']} was never measured on this arm")
    if (why := measured["station_touch"]["not_carried"]) is not None:
        todo.append(f"tatbot ros calib run --station-only, then tatbot ros calib height "
                    f"({why})")
    if state == "restored":
        pass   # its stored calibration, tip and gauges, put back by the fit
    elif state == "carried":
        todo.append("tatbot ros calib cartridge: the tip across its axis from the palette camera's sweep, then every "
                    "wrist gauge pinned at it; when it refuses, the step it names")
    else:
        for role, gauge in measured["gauges"].items():
            if not gauge["current"]:
                todo.append(f"tatbot ros calib wristcam --camera {role} --adopt")
    return {"ok": True, "arm": arm, "tool_id": rec["tool_id"], "instance": rec.get("instance"),
            "fitted_utc": rec.get("fitted_utc"), "record": str(cartridge_fit.path(repo, arm))
            if cartridge_fit.load(repo, arm) else None,
            "tip": {"state": state, "utc": tip.get("utc"), "source": tip.get("source"),
                    "pen_tip_offset_m": [section[f"pen_tip_offset_{axis}"] for axis in "xyz"],
                    "touchoff": section.get("touchoff")},
            **measured, "next": todo}


def fit(repo: Path, arm: str, tool: str, instance: str | None) -> dict:
    """Record `tool` as the cartridge now in the arm's mount, its stored calibration restored when it has one and the
    fit names no other instance (cartridge_fit.restorable): that tip, and its wrist gauges installed. `changed`:
    whether the tool, its tip or a gauge did, which a running stack plans with; `restored`: the stored calibration's
    wrist pass, or None."""
    known = tool_spec.list_tools(repo)
    if tool not in known:
        raise RefusedError(2, f"{tool} is not a datasheet in config/tools/ (known: {', '.join(known)})")
    spec = tool_spec.load_tool(tool, repo)
    before = record(repo, arm)
    utc = _utc()
    after = cartridge_fit.fit(before, tool, spec.touchoff_nominal_m, instance=instance or None, utc=utc)
    entry = cartridge_fit.restorable(before, tool, instance or None)
    restored_gauges = swap_gauges(arm, tool, entry["gauges"]) if entry else None
    if entry is not None:
        after = {**cartridge_fit.restore(after, entry, utc=utc), "instance": entry.get("instance")}
    install(repo, arm, after)
    wrote = install_gauges(cartridge_fit.calib_dir(repo), restored_gauges) if restored_gauges is not None else []
    changed = (before["tool_id"] != tool or before["tips"].get(tool, {}).get("section") != after["tips"][tool]["section"]
               or bool(wrote))
    return {**status(repo, arm), "changed": changed, "restored": entry["run"] if entry else None}


def _check_held_tip(candidate: dict, section: dict) -> None:
    """RefusedError when a tcp_held wrist pass's gauges were pinned to a different tip than `section`'s."""
    fit = candidate.get("fit")
    want = fit.get("tip_m") if isinstance(fit, dict) else None
    have = [section.get(f"pen_tip_offset_{axis}") for axis in "xyz"]
    if not (isinstance(want, list) and len(want) == 3
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in want)):
        raise RefusedError(3, f"run {candidate.get('run_id')} has no finite tip_m to match its gauges against")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in have):
        raise RefusedError(3, "the record holds no finite tip to match the wrist pass against")
    apart = math.dist(want, have)
    if apart > HELD_TIP_MATCH_M and not math.isclose(apart, HELD_TIP_MATCH_M):
        raise RefusedError(
            3, f"run {candidate.get('run_id')} pinned its gauges to {[round(float(v) * 1000, 3) for v in want]} mm, "
            f"{apart * 1000:.3f} mm from the record's {[round(float(v) * 1000, 3) for v in have]} mm: "
            f"with {candidate['tool']} fitted, run tatbot ros calib cartridge")


def remember(repo: Path, arm: str, run: str, instance: str | None) -> dict:
    """A `calib cartridge` wrist pass `run` (its tcp held) stored as its type's whole calibration: its gauges and that
    type's tip as the record holds it, for the cartridge `instance` (else the one the record names when that type is
    fitted)."""
    candidate = _candidate(run, arm)
    tool = candidate.get("tool")
    if not candidate.get("tcp_held") or "gauges" not in candidate:
        raise RefusedError(3, f"run {run} is not a calib cartridge wrist pass (its tcp held, its gauges measured)")
    rec = record(repo, arm)
    if tool not in rec["tips"]:
        raise RefusedError(3, f"the record holds no tip for {tool}: calibrate it first")
    _check_held_tip(candidate, rec["tips"][tool]["section"])
    named = {**rec, "instance": instance or (rec.get("instance") if rec["tool_id"] == tool else None)}
    stored = cartridge_fit.store(named, tool, run=candidate["run_id"], utc=candidate["utc"],
                                 gauges=swap_gauges(arm, tool, candidate["gauges"]))
    cartridge_fit.write(repo, {**rec, "stored": stored["stored"]})
    return {**status(repo, arm), "remembered": {tool: candidate["run_id"]}}


def _candidate(run: str, arm: str) -> dict:
    try:
        candidate = json.loads((CALIB_RUNS.expanduser() / run / "candidate.json").read_text())
    except (OSError, ValueError) as error:
        raise RefusedError(2, f"run {run}: no candidate ({error})") from None
    if candidate.get("arm") != arm:
        raise RefusedError(2, f"run {run} calibrated the {candidate.get('arm')} arm, not {arm}")
    return candidate


def follow_gauges(calib: Path, arm: str, tool_id: str, before: list[float], before_utc: str | None,
                  now: list[float], run: str, *, write: bool) -> tuple[dict, bool]:
    """Each wrist gauge of the arm against the tip `run` adopted (gauge_derive): how its tip moves in its camera and
    how far along its plane's normal, or why it cannot follow. `write` installs the derived gauges, each one it
    replaces kept beside it as .replaced-<utc>; without it they are only reported. Also whether any was written."""
    out, wrote = {}, False
    for path in sorted(calib.glob(f"wrist-gauge-{arm}-*.json")):
        role = path.stem.removeprefix(f"wrist-gauge-{arm}-")
        try:
            gauge = json.loads(path.read_text())
            then = gauge_derive.tip_before(gauge, tool_id, before, before_utc)
            derived = gauge_derive.derive(gauge, then, now, gauge_derive.hand_eye(gauge, CALIB_RUNS.expanduser()),
                                          tool_id=tool_id, run=run, utc=_utc())
        except (OSError, ValueError, gauge_derive.NotDerivedError) as error:
            out[role] = {"derived": False, "why": str(error)}
            continue
        step = derived["derived"][-1]
        moved = write and any(step["tip_moved_mount_mm"])
        out[role] = {"derived": moved, "tip_moved_cam_mm": step["tip_moved_cam_mm"],
                     "along_normal_mm": gauge_derive.along_normal_mm(gauge, derived)}
        if moved:
            wrote = True
            path.rename(path.with_name(path.name + time.strftime(".replaced-%Y%m%dT%H%M%SZ", time.gmtime())))
            path.write_text(json.dumps(derived, indent=1) + "\n")
    return out, wrote


def swap_gauges(arm: str, tool_id: str, gauges: dict) -> dict:
    """A swap run's gauges by file name, or RefusedError for one that is not this arm's wrist gauge for `tool_id`."""
    name = re.compile(rf"wrist-gauge-{re.escape(arm)}-[\w-]+\.json")
    for file, gauge in gauges.items():
        if not name.fullmatch(file) or gauge.get("arm") != arm or gauge.get("measured_with") != tool_id:
            raise RefusedError(3, f"the run's gauge {file} is not a wrist gauge of the {arm} arm measured with "
                                  f"{tool_id}")
    return gauges


def install_gauges(calib: Path, gauges: dict) -> list[str]:
    """Each gauge in place of its file, the one it replaces kept beside it as .replaced-<utc>: the files written (a
    gauge that is the installed one already is not)."""
    wrote = []
    for file, gauge in gauges.items():
        path = calib / file
        try:
            old = json.loads(path.read_text())
        except (OSError, ValueError):
            old = None
        if old == gauge:
            continue
        calib.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.rename(path.with_name(path.name + time.strftime(".replaced-%Y%m%dT%H%M%SZ", time.gmtime())))
        path.write_text(json.dumps(gauge, indent=1) + "\n")
        wrote.append(file)
    return wrote


def adopt(repo: Path, arm: str, run: str, across_only: bool, derive_gauges: bool = False) -> dict:
    """A calib run's or sweep's tip as the fitted cartridge's measured one. Each wrist gauge's tip follows it when
    `derive_gauges`; without it the gauges stay as they are and what they would become is reported. A swap run's
    gauges, each its camera's own measurement, are installed with its tip. A run whose tip is the installed one
    already writes nothing: `changed` says whether the record or a gauge was."""
    candidate = _candidate(run, arm)
    rec, section = record(repo, arm), tool_spec.read_workspace(repo)[arm]
    installed = rec["tips"][rec["tool_id"]]
    if candidate.get("tcp_held") and candidate.get("tool") == rec["tool_id"]:
        _check_held_tip(candidate, installed["section"])
    calibration = tool_spec.load_tool(rec["tool_id"], repo).raw.get("calibration") or {}
    tip, why = probe_calibration_adopt.apply(candidate, section, calibration, across_only=across_only)
    if why:
        raise RefusedError(3, "not adopted: " + "; ".join(why))
    swapped = swap_gauges(arm, rec["tool_id"], candidate["gauges"]) if "gauges" in candidate else None
    # a wrist pass that held the tcp (calib cartridge) installs its gauges; the tip stays its sweep's
    reach_mm = candidate.get("needle_reach_mm")
    wrote = not candidate.get("tcp_held") and (
        installed["source"] != candidate["run_id"] or installed["section"] != tip
        or (reach_mm is not None and installed.get("needle_reach_mm") != reach_mm))
    if wrote:
        install(repo, arm, cartridge_fit.adopt(rec, tip, run_id=candidate["run_id"], utc=candidate["utc"],
                                               needle_reach_mm=reach_mm))
    before, now = ([float(s[f"pen_tip_offset_{axis}"]) for axis in "xyz"] for s in (section, tip))
    calib = cartridge_fit.calib_dir(repo)
    if swapped is None:
        followed, gauges_wrote = follow_gauges(calib, arm, rec["tool_id"], before, installed.get("utc"), now,
                                               candidate["run_id"], write=derive_gauges)
        installed_gauges = []
    else:
        followed, installed_gauges = {}, install_gauges(calib, swapped)
        gauges_wrote = bool(installed_gauges)
        if candidate.get("tcp_held"):   # a calib cartridge wrist pass: the type's whole calibration, kept
            kept = record(repo, arm)
            cartridge_fit.write(repo, cartridge_fit.store(kept, kept["tool_id"], run=candidate["run_id"],
                                                          utc=candidate["utc"], gauges=swapped))
    moved = [round((b - a) * 1000, 3) for a, b in zip(before, now, strict=True)]
    return {**status(repo, arm), "adopted": run, "moved_mm": moved, "gauges_followed": followed,
            "gauges_installed": installed_gauges, "changed": wrote or gauges_wrote}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("status", "fit", "adopt", "remember"))
    parser.add_argument("tool", nargs="?", default="")
    parser.set_defaults(arm="xarm")
    parser.add_argument("--instance", default="")
    parser.add_argument("--run", default="")
    parser.add_argument("--across-only", dest="across_only", action="store_true")
    parser.add_argument("--derive-gauges", dest="derive_gauges", action="store_true")
    ns = parser.parse_args(argv)
    repo = Path(os.environ["TATBOT_REPO"])
    try:
        if ns.action == "fit" and not ns.tool:
            raise RefusedError(2, "fit needs the cartridge's datasheet id")
        if ns.action in ("adopt", "remember") and not ns.run:
            raise RefusedError(2, f"{ns.action} needs --run <ros-calib run id>")
        result = {"status": lambda: status(repo, ns.arm), "fit": lambda: fit(repo, ns.arm, ns.tool, ns.instance),
                  "adopt": lambda: adopt(repo, ns.arm, ns.run, ns.across_only, ns.derive_gauges),
                  "remember": lambda: remember(repo, ns.arm, ns.run, ns.instance or None)}[ns.action]()
    except RefusedError as error:
        print(json.dumps({"ok": False, "code": error.code, "message": str(error)}))
        return 0
    except ValueError as error:   # a record or datasheet that does not read: said, never fallen back from
        print(json.dumps({"ok": False, "code": 1, "message": str(error)}))
        return 0
    print(json.dumps(result, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

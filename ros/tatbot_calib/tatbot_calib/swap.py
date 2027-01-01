"""A cartridge swap's calibration: the pen's end as both wrist cameras see it, in one pass over the palette
(ros/README.md section 6, Cartridge swaps).

A swap moves only where the new tube's end sits on the mount: the station touch, the ball's height, the wrist
cameras' mounts and the palette tag's seat stand. After a 3RL swap on 2026-11-18 the full chain took 20 min of arm time
to measure a tip 0.3 mm from the last cartridge's, and its re-touch read the ball 5 mm low for `calib height` to
repair. What the stack needs of a new cartridge is where each wrist camera sees its end, which the tracker inks by
(seen.py, track.py), and the tcp the dips aim by, which the station touch carries for a move under
station.TOUCH_TCP_CHANGE_M.

One pass of HOLDS_WANTED holds over the palette (wristcam.HandEye's poses, most varied first; no tag is read), every
wrist camera at each: each camera's frames give its pen's end in pixel and depth (seen.tip, seen.depth), the tip in
that camera, and through the hand-eye its gauge records (calib wristcam), the tip in the mount. The tcp moves across
the pen to the cameras' mean and keeps its installed length (as in probe_calibration_adopt's across_only).
An independent hand-eye keeps its mount and tracks the observed tip separately. Legacy gauges stay tip-pinned.
Over the four swaps of 2026-11-15..18 the two cameras put the tip
0.2-0.9 mm apart across, and their mean stood 0.5-0.9 mm from the palette camera's sweep, whose own sigma is
0.3-0.6 mm.

The run writes no candidate and ends 3, naming the full chain's step, when the fitted type was never measured on the
arm (its length is its datasheet's), a camera's gauge records no hand-eye, the station touch does not carry, the pen's
end or its depth is not made out, a half of its frames puts it over SEEN_APART_PX from all of them (each half read
within the whole's outline, seen.read), the cameras put the tip over CAMERAS_APART_M apart across (a camera moved on
the bracket), or the touch would not carry the new tcp. The run writes holds.jsonl, frames/<camera>/, report.md and, when
it passes, candidate.json: the tip as probe_calibration_adopt takes it and each camera's gauge, which `tatbot ros calib
swap` adopts on the ROS owner (ros_cartridge adopt).

With --keep-tcp (`tatbot ros calib cartridge`, after the palette camera's sweep was adopted) the tcp stays the
sweep's: each camera's gauge is pinned to its own end at it, each camera's reading checks it across within
CAMERAS_APART_M, and a camera that made out no end keeps its mount, its gauge following the tcp through it, as long as
the other one reads.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from tatbot_calib import geometry, program, reach, seen, square, station, wristcam
from tatbot_calib.tool import ToolRefusedError, fitted_tool

HOLDS_WANTED = 2 * seen.MIN_FRAMES   # each half of a camera's frames is read on its own as well
SPARES = 16                          # candidates past them, for the ways the checks refuse
SETTLE_S = wristcam.SETTLE_S
MOVED_RAD = 2e-3                     # a joint that turned this much while the cameras read: the frames are not kept
SEEN_APART_PX = seen.SEEN_APART_PX
CAMERAS_APART_M = 0.0015             # the cameras' tips in the mount, across: 0.2-0.9 mm over the swaps of 2026-11-15..18
METHOD = "the pen's end as each wrist camera sees it after a cartridge swap, the hand-eyes kept (tatbot ros calib swap)"


class RefusedError(Exception):
    """Why the swap's calibration measures or adopts nothing."""


def read_end(gauge: dict, frames, shots, k, dist) -> dict:
    """The pen's end in one camera's frames, looked for where the camera's gauge has the last cartridge's: its pixel,
    how far each half of the frames puts it from all of them (px), its depth and the tip in the camera. `why` says
    what was not made out."""
    tip_px, cone_px = geometry.project([gauge["tip_cam_m"], gauge["cone_end_cam_m"]], k, dist)
    end, halves = seen.read(frames, tip_px, cone_px)
    if end is None:
        return {"why": f"the pen's end was not made out in its {len(frames)} frames"}
    if any(half is None for half in halves):
        return {"why": f"a half of its {len(frames)} frames shows no pen's end ({seen.MIN_FRAMES} frames each)"}
    out = {"pixel": end.tolist(), "was_px": tip_px.tolist(),
           "apart_px": max(float(np.linalg.norm(half - end)) for half in halves)}
    if out["apart_px"] > SEEN_APART_PX:
        return {**out, "why": f"each half of its frames puts the pen's end up to {out['apart_px']:.1f} px from where "
                              f"all of them do (at most {SEEN_APART_PX})"}
    far = seen.depth(shots, end, end + (cone_px - tip_px), gauge["tip_cam_m"][2])
    if far is None:
        return {**out, "why": "the pen's end's depth was not read in its depth frames"}
    return {**out, "depth_m": far, "tip_cam_m": seen.point(end, k, dist, far).tolist()}


def in_mount(gauge: dict, tip_cam) -> np.ndarray:
    """A point in the camera's frame in the tool mount's, through the hand-eye the gauge records."""
    mount_from_camera = np.asarray(gauge["mount_from_camera"], float)
    # A swap measures a change from the installed tool, not the hand-eye's absolute tip residual.
    if gauge.get("independent_hand_eye"):
        delta = np.subtract(tip_cam, gauge["tip_cam_m"])
        return np.asarray(gauge["tip_mount_m"]) + mount_from_camera[:3, :3] @ delta
    return mount_from_camera[:3, :3] @ np.asarray(tip_cam, float) + mount_from_camera[:3, 3]


def across(tips: dict[str, np.ndarray], tcp) -> tuple[np.ndarray, float]:
    """The tcp moved across its axis to the cameras' mean, its length kept, and how far apart the cameras put the
    tip across (m)."""
    points = [np.asarray(tip, float)[:2] for tip in tips.values()]
    apart = max(float(np.linalg.norm(a - b)) for a in points for b in points)
    return np.array([*np.mean(points, axis=0), float(tcp[2])]), apart


def swapped_gauge(gauge: dict, reading: dict, tcp, k, dist, *, arm: str, tool: str, run: str, holds: int) -> dict:
    """Keep a palette hand-eye fixed. An older tip-anchored file must stay consistent on the next swap."""
    mount = np.asarray(gauge["mount_from_camera"])
    if not gauge.get("independent_hand_eye"):
        mount = seen.pinned(mount, tcp, reading["pixel"], k, dist, reading["depth_m"])
    tip = seen.point(reading["pixel"], k, dist, reading["depth_m"])
    record = wristcam.gauge_record(mount, tcp, arm, tool, observed_tip=tip)
    record.update({k: gauge[k] for k in ("independent_hand_eye", "serial") if k in gauge})
    record.update(source=METHOD, run=run, holds=holds, depth_seen_m=reading["depth_m"], tip_seen_px=reading["pixel"],
                  tip_spread_m=reading["apart_px"] * reading["depth_m"] / float(np.asarray(k, float)[0, 0]),
                  hand_eye_run=gauge.get("hand_eye_run") or gauge.get("run"))
    return record


def _mm(value) -> list[float]:
    return np.round(np.asarray(value, float) * 1000, 2).tolist()


def measure(gauges: dict[str, dict], readings: dict[str, dict], tcp,
            held: bool = False) -> tuple[np.ndarray, dict[str, np.ndarray], list[str]]:
    """(the new tcp, each camera's tip in the mount, the report's lines), or RefusedError with the camera's why.
    `held`: the tcp is the palette camera's, adopted just before (calib cartridge), and stays; a camera that made out
    no end is left out (its gauge follows the tcp through its mount, held_gauge) as long as one camera reads, and each
    reading must stand within CAMERAS_APART_M of the tcp across, the two instruments checking each other."""
    if held:
        return measure_held(gauges, readings, tcp)
    lines = []
    for role, reading in readings.items():
        if "why" in reading:
            raise RefusedError(f"the {role} camera: {reading['why']}")
        moved = np.asarray(reading["pixel"]) - reading["was_px"]
        deeper = reading["depth_m"] - gauges[role]["tip_cam_m"][2]
        lines.append(f"- {role}: the pen's end at pixel ({reading['pixel'][0]:.1f}, {reading['pixel'][1]:.1f}), "
                     f"({moved[0]:+.1f}, {moved[1]:+.1f}) px from the last cartridge's, each half of the frames within "
                     f"{reading['apart_px']:.1f} px of it; {reading['depth_m'] * 1000:.1f} mm deep "
                     f"({deeper * 1000:+.2f} mm)")
    tips = {role: in_mount(gauges[role], reading["tip_cam_m"]) for role, reading in readings.items()}
    new, apart = across(tips, tcp)
    lines.append("- the tip in the mount, by each camera: "
                 + "; ".join(f"{role} {_mm(tip)} mm" for role, tip in tips.items()))
    if apart > CAMERAS_APART_M:
        raise RefusedError(f"the cameras put the tip {apart * 1000:.2f} mm apart across the pen (at most "
                           f"{CAMERAS_APART_M * 1000:.1f}): a camera moved on its bracket, or one of them misread the "
                           "pen's end (each one's frames are in the run)")
    along = float(np.mean([tip[2] for tip in tips.values()]) - tcp[2])
    step = new - np.asarray(tcp, float)
    lines.append(f"- the tcp moves ({step[0] * 1000:+.2f}, {step[1] * 1000:+.2f}) mm across its axis to the cameras' "
                 f"mean, {apart * 1000:.2f} mm apart; along the pen they see the tube's end {along * 1000:+.2f} mm from "
                 "the tcp, whose installed length is kept")
    return new, tips, lines


def measure_held(gauges: dict[str, dict], readings: dict[str, dict], tcp) -> tuple[np.ndarray, dict[str, np.ndarray],
                                                                                  list[str]]:
    """measure() with the tcp held: the palette camera's, which each wrist camera that read the pen's end checks."""
    tcp = np.asarray(tcp, float)
    read = {role: reading for role, reading in readings.items() if "why" not in reading}
    if not read:
        raise RefusedError("no wrist camera made out the pen's end: " + "; ".join(
            f"the {role} camera: {reading['why']}" for role, reading in readings.items()))
    tips = {role: in_mount(gauges[role], reading["tip_cam_m"]) for role, reading in read.items()}
    lines = [f"- the tcp held at {_mm(tcp)} mm in the mount, the palette camera's. "
             "Along the pen, positive points from the mount toward the tube end."]
    for role, reading in readings.items():
        if role not in tips:
            lines.append(f"- {role}: {reading['why']}; its mount is kept and its gauge follows the tcp through it")
            continue
        off = tips[role][:2] - tcp[:2]
        along = float(tips[role][2] - tcp[2])
        lines.append(f"- {role}: the pen's end at pixel ({reading['pixel'][0]:.1f}, {reading['pixel'][1]:.1f}), each half "
                     f"of the frames within {reading['apart_px']:.1f} px of it, {reading['depth_m'] * 1000:.1f} mm deep; "
                     f"through its hand-eye ({off[0] * 1000:+.2f}, {off[1] * 1000:+.2f}) mm across from the tcp, "
                     f"{along * 1000:+.2f} mm along")
        if np.linalg.norm(off) > CAMERAS_APART_M:
            raise RefusedError(f"the {role} camera sees the pen's end {np.linalg.norm(off) * 1000:.2f} mm across from "
                               f"the palette camera's tcp (at most {CAMERAS_APART_M * 1000:.1f}): a camera moved on its "
                               "bracket, or one of them misread the pen's end (both cameras' frames are in the runs)")
    return tcp, tips, lines


def held_gauge(gauge: dict, tcp, *, arm: str, tool: str, run: str, why: str) -> dict:
    """The gauge of a camera that made out no pen's end: its mount kept, its tip the held tcp through it."""
    record = wristcam.gauge_record(np.asarray(gauge["mount_from_camera"], float), tcp, arm, tool)
    record.update({k: gauge[k] for k in ("independent_hand_eye", "serial") if k in gauge})
    record.update(source=f"{METHOD}; its end not made out ({why}), so its mount is kept and its tip follows the tcp",
                  run=run, hand_eye_run=gauge.get("hand_eye_run") or gauge.get("run"))
    return record


def carried(cal: program.Calibration, fix, tool_id: str, tcp) -> str | None:
    """Why the station touch would not carry the tcp `tcp` (station.touched_palette), or None."""
    try:
        touch = square.load_touch(cal)
        station.touched_palette(touch, fix, tool_id=tool_id, tcp_m=tcp, joint_offsets=station.joint_offsets(cal.repo,
                                cal.arm), palette_urdf=station.fitted_palette_urdf(cal.repo),
                                same_body=station.same_machine(cal.repo, touch.tool_id, tool_id))
    except station.StaleStationError as error:
        return str(error)
    return None


def gauges_before(repo: Path, arm: str) -> dict[str, tuple[str, str, Path, dict]]:
    """Each wrist camera on the arm: (its serial, its colour frame, its gauge file, that gauge), or RefusedError for
    one whose gauge records no hand-eye, and when the arm carries fewer than two (the cameras check each other)."""
    import wrist_cameras

    out = {}
    for camera in wrist_cameras.mounted_for_arm(repo, arm):
        role = camera["role"]
        serial, frame, path = program.wrist_camera(repo, arm, role)
        gauge = json.loads(path.read_text()) if path.is_file() else {}
        if not all(key in gauge for key in ("mount_from_camera", "tip_cam_m", "cone_end_cam_m")):
            raise RefusedError(f"the {role} camera's gauge ({path.name}) records no hand-eye: tatbot ros calib "
                               f"wristcam --camera {role} --adopt")
        out[role] = (serial, frame, path, gauge)
    if len(out) < 2:
        raise RefusedError(f"the {arm} arm carries {len(out)} wrist camera(s): the swap's cameras check each other, "
                           "so it needs two; the full chain (tatbot ros cartridge status)")
    return out


def tip_measured(repo: Path, arm: str) -> None:
    """RefusedError when the fitted type was never measured on the arm: its tip, and its length, are its datasheet's."""
    import cartridge_fit

    record = cartridge_fit.load(repo, arm)
    if record is not None and cartridge_fit.tip_state(record) == cartridge_fit.NOMINAL:
        raise RefusedError(f"{record['tool_id']} was never measured on the {arm} arm: its length is its datasheet's. "
                           f"The full chain: tatbot ros calib sweep, then tatbot ros calib apply")


class Pass:
    """One pass of holds over the palette with every wrist camera open, each camera's frames kept apart."""

    def __init__(self, cal: program.Calibration, hand: wristcam.HandEye, cameras: dict):
        self.cal, self.hand, self.cameras = cal, hand, cameras
        self.frames = {role: [] for role in cameras}
        self.shots = {role: [] for role in cameras}
        self.holds = 0

    def keep(self, label: str, taken: dict) -> None:
        import cv2

        for role, (color, shot) in taken.items():
            out = self.cal.run.dir / "frames" / role
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / f"{self.holds:02d}-{label}.jpg"), color, [cv2.IMWRITE_JPEG_QUALITY, 92])
            self.frames[role].append(color)
            self.shots[role].append(shot)
        self.holds += 1

    def run(self) -> int:
        """The holds taken: the arm at each, a frame and a depth frame from every camera."""
        program._preflight(self.cal)
        pool = self.hand.candidates(HOLDS_WANTED + SPARES)
        self.cal.say(f"{len(pool)} holds over the palette for {HOLDS_WANTED}, every wrist camera at each")
        for i, pose in reach.nearest_first(self.cal.kin, self.cal.rig.joints, pool, lambda: HOLDS_WANTED - self.holds):
            label = f"hold{i:02d}"
            try:
                self.cal.go_to(label, pose)
            except RuntimeError as error:
                if program._latched(self.cal):
                    raise
                self.cal.say(f"{label}: skipped ({error})")
                continue
            self.cal.rig.spin(SETTLE_S)
            before = self.cal.rig.joints()
            taken = {}
            for role, camera in self.cameras.items():
                colors, _ = camera.grab_both(1)
                taken[role] = (colors[0], (camera.raw_depth[0], camera.depth_metadata))
            if float(np.max(np.abs(self.cal.rig.joints() - before)[self.cal.kin.revolute])) > MOVED_RAD:
                self.cal.say(f"{label}: the arm moved")
                continue
            self.keep(label, taken)
            self.cal.log("holds.jsonl", {"label": label, "q": before.tolist()})
        return self.holds


def run(args) -> int:
    from tatbot_description import repo_root, robot_description
    from tatbot_motion import Kinematics

    started = time.monotonic()
    repo = repo_root(None)
    try:
        tool, halo_tip = fitted_tool(repo, args.arm, args.tool)
    except ToolRefusedError as error:
        print(json.dumps({"ok": False, "refused": True, "message": str(error)}))
        return 3
    sys.path.insert(0, str(repo / "scripts" / "lib"))
    sys.path.insert(0, str(repo / "scripts" / "vision"))
    import tatbot_runlog

    try:
        tip_measured(repo, args.arm)
        before = gauges_before(repo, args.arm)
    except RefusedError as error:
        print(json.dumps({"ok": False, "refused": True, "message": str(error)}))
        return 3
    fix = program.opening_fix(args)
    kin, fix = square.to_palette(Kinematics(robot_description(None, arms=(args.arm,)), args.arm), fix)
    run_log = program.open_run_log(tatbot_runlog, args, tool, "swap", "swap")
    cal = program.Calibration(None, run_log, repo, args.arm, halo_tip, 0.0, kin)
    code = 1
    try:
        with contextlib.ExitStack() as cleanup:
            cleanup.callback(program.close_rig, cal)
            try:
                candidate = measure_pass(cal, args, fix, tool, before, cleanup)
                elapsed = time.monotonic() - started
            except RefusedError as error:
                code = finish(run_log, cal, None, str(error))
                return code
            except RuntimeError as error:
                cal.say(f"stopped: {error}")
                print(json.dumps({"ok": False, "run_dir": str(run_log.dir)}), flush=True)
                return code
        code = finish(run_log, cal, candidate, elapsed=elapsed)
        return code
    finally:
        run_log.finalize(code, status="ok" if code == 0 else "fail")


def measure_pass(cal, args, fix, tool, before, cleanup) -> dict:
    """Take the holds and return the candidate. The caller owns the cameras and rig until retreat finishes."""
    from fiducials import load_inventory, tag_model_corners
    from tatbot_motion import load_motion

    from tatbot_calib import inspect as ins
    from tatbot_calib import sweep

    repo = cal.repo
    sweep.equip(cal, fix, load_motion())
    touched = program.touched_fix(cal, fix, tool.tool_id)
    if touched is fix:   # the holds keep clear of the station where the touch places it (calib wristcam's rule)
        raise RefusedError("the station touch does not carry (the line above says why): tatbot ros calib run "
                           "--station-only, then tatbot ros calib height")
    program.place_station(cal, touched)
    base_from_tag = touched.base_from_palette @ station.palette_from_tag(station.fitted_palette_urdf(repo),
                                                                         require_confirmed=True)
    session = program.wrist_camera(repo, args.arm, "")[2]   # the candidates' tag view is the session camera's
    role = next((role for role, (_, _, path, _) in before.items() if path == session), next(iter(before)))
    inventory = load_inventory(repo / "config" / "fiducials.json")
    edge = inventory.target(station.palette_target(station.fitted_palette_urdf(repo))).edge_m
    cameras = {}
    for name, (serial, _, _, _) in before.items():
        cameras[name] = ins.open_wrist_camera(serial, depth=True)
        cleanup.callback(cameras[name].close)
    cameras[role].size = (1280, 720)
    cal.rig = program.Rig(args.arm)
    hand = wristcam.HandEye(cal, base_from_tag, cameras[role], None, tag_model_corners(edge), before[role][1],
                            gauge=before[role][3])
    holds = Pass(cal, hand, cameras)
    reached = holds.run()
    if reached < HOLDS_WANTED:
        raise RefusedError(f"only {reached} holds were taken, {HOLDS_WANTED} needed: nothing measured")
    gauges = {name: gauge for name, (_, _, _, gauge) in before.items()}
    readings = {name: read_end(gauges[name], holds.frames[name], holds.shots[name], cam.k, cam.dist)
                for name, cam in cameras.items()}
    return adoptable(cal, fix, tool.tool_id, before, readings, cameras, reached, args.keep_tcp)


def adoptable(cal, fix, tool_id: str, before: dict, readings: dict, cameras: dict, holds: int,
              held: bool = False) -> dict:
    """The run's candidate: the new tcp (`held`: the installed one, kept), each camera's gauge and the report's
    lines; or RefusedError."""
    gauges = {role: gauge for role, (_, _, _, gauge) in before.items()}
    tcp, tips, lines = measure(gauges, readings, cal.tip0, held)
    if (why := carried(cal, fix, tool_id, tcp)) is not None:
        raise RefusedError(f"with the tcp the cameras give, {why}")
    run = cal.run.dir.name
    swapped = {path.name: swapped_gauge(gauges[role], readings[role], tcp, cameras[role].k, cameras[role].dist,
                                        arm=cal.arm, tool=tool_id, run=run, holds=holds) if role in tips else
               held_gauge(gauges[role], tcp, arm=cal.arm, tool=tool_id, run=run, why=readings[role]["why"])
               for role, (_, _, path, _) in before.items()}
    rms = {role: float(np.linalg.norm(tips[role][:2] - tcp[:2])) for role in tips}
    return {"schema": "tatbot.probe-tip-candidate/2", "method": METHOD, "arm": cal.arm, "tool": tool_id,
            "fit": {"tip_m": tcp.tolist(), "length_measured": False, "rms_m": rms}, "tcp_held": held,
            "tip0_m": np.asarray(cal.tip0, float).tolist(), "contacts": 0, "holds": holds, "run_id": run,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cameras": {role: {**readings[role], **({"tip_mount_m": tips[role].tolist()} if role in tips else {})}
                        for role in readings},
            "gauges": swapped, "lines": [f"- {holds} holds, every wrist camera at each", *lines]}


def finish(run_log, cal, candidate: dict | None, why: str = "", elapsed: float | None = None) -> int:
    """The run's report, and its candidate when one passed: 0, else 3 (refused, nothing written to adopt)."""
    lines = candidate["lines"] if candidate else [f"- refused: {why}"]
    if elapsed is not None:
        lines.append(f"- {elapsed:.0f} s from the run's start to its measurement")
    (run_log.dir / "report.md").write_text("# The cartridge swap's calibration\n\n" + "\n".join(lines) + "\n")
    for line in lines:
        cal.say(line)
    if candidate:
        (run_log.dir / "candidate.json").write_text(json.dumps({k: v for k, v in candidate.items() if k != "lines"},
                                                               indent=1) + "\n")
    code = 0 if candidate else 3
    print(json.dumps({"ok": bool(candidate), "refused": not candidate, "run_dir": str(run_log.dir),
                      "run_id": run_log.dir.name, **({} if candidate else {"message": why})}), flush=True)
    return code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tatbot_calib swap", description=__doc__.split("\n\n")[0])
    program.add_run_arguments(parser)
    parser.add_argument("--keep-tcp", action="store_true",
                        help="the installed tcp (the palette camera's sweep, adopted just before) stays: each camera's "
                             "gauge is pinned to its own end at it (calib cartridge)")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())

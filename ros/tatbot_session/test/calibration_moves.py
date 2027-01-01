"""Job 9's other half: calibration's own programs, at the station of a stand-in, as at the rig.

    calibration_moves.py <folder> <holds>

asks for the palette's place, touches its ball for a station fix (`calib run --station-only`, whole), wakes the arm and
holds it at `holds` of a wrist camera calibration's views (`wristcam`), then takes it home. One thing is not calibration's
own: the picture. A hold counts as seen, for no camera looks at the palette here. Its last line is what it did."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def locate_palette() -> dict:
    import rclpy
    from tatbot_interfaces.srv import LocatePalette

    rclpy.init()
    node = rclpy.create_node("ask_for_the_palette")
    client = node.create_client(LocatePalette, "/tatbot/locate_palette")
    if not client.wait_for_service(timeout_sec=20.0):
        raise RuntimeError("no /tatbot/locate_palette")
    answer = client.call_async(LocatePalette.Request(shots=8, timeout_s=20.0))
    rclpy.spin_until_future_complete(node, answer, timeout_sec=30.0)
    rclpy.shutdown()
    if not answer.result().ok:
        raise RuntimeError(answer.result().message)
    return json.loads(answer.result().record_json)


def wrist_views(args, wanted: int) -> list[str]:
    """wristcam.run without its camera and its fit."""
    import types

    import numpy as np
    from fiducials import load_inventory, tag_model_corners
    from tatbot_calib import program, square, station, sweep, wristcam
    from tatbot_calib.tool import fitted_tool
    from tatbot_description import repo_root, robot_description
    from tatbot_motion import Kinematics, load_motion

    sys.path.insert(0, str(repo_root(None) / "scripts/lib"))
    import tatbot_runlog

    repo = repo_root(None)
    tool, halo_tip = fitted_tool(repo, args.arm, None)
    fix = program.opening_fix(args)
    kin, fix = square.to_palette(Kinematics(robot_description(None, arms=(args.arm,)), args.arm), fix)
    log = program.open_run_log(tatbot_runlog, args, tool, "wristcam", "wristcam")
    cal, code = program.Calibration(None, log, repo, args.arm, halo_tip, 0.0, kin), 1
    try:
        sweep.equip(cal, fix, load_motion(), inflate=True)
        touched = program.touched_fix(cal, fix, tool.tool_id)
        program.place_station(cal, touched)
        urdf = station.fitted_palette_urdf(repo)
        target = load_inventory(repo / "config/fiducials.json").target(station.palette_target(urdf))
        lens = types.SimpleNamespace(k=np.array([[640.0, 0, 640], [0, 640.0, 360], [0, 0, 1]]), dist=np.zeros(5), size=(1280, 720))
        cal.rig = program.Rig(args.arm)
        hand = wristcam.HandEye(cal, touched.base_from_palette @ station.palette_from_tag(urdf, require_confirmed=True), lens,
                                None, tag_model_corners(target.edge_m), program.wrist_camera(repo, args.arm)[1])
        hand.grab = lambda label, q: {"label": label, "camera_from_tag": np.eye(4), "frames": 0, "q": list(map(float, q))}
        wristcam.HOLDS_WANTED = wanted
        held = [hold["label"] for hold in hand.run()]
        code = 0 if len(held) == wanted else 1
        return held
    finally:
        program.close_run(cal, log, code)


def main() -> int:
    folder, wanted = Path(sys.argv[1]), int(sys.argv[2])
    from tatbot_calib import program
    from tatbot_motion import station

    started, fix = time.time(), folder / "station.json"
    fix.write_text(json.dumps(seen := locate_palette()))
    station.save_guard_fix("xarm", station.StationFix.from_dict(seen))   # as every reading on the rig (tatbot_calib cli.measure)
    if code := program.main(["run", "--station", str(fix), "--run-started", str(started), "--station-only"]):
        return code
    subprocess.run(["ros2", "run", "tatbot_session", "client", "wake"], check=True)
    args = argparse.Namespace(arm="xarm", tool=None, station=str(fix), run_started=started, max_age_s=3600.0)
    print(json.dumps({"held": wrist_views(args, wanted)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

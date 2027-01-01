"""`client inspect` and `client views`: pictures of a page from the wrist cameras, and the overhead's beside them.

Nothing here moves the arm itself: every move is a goal to the running session's Touch action (MODE_VIEW, one joint
move), planned here first exactly as the session plans it, and refused here when that way brings the arm onto itself,
onto a keep-out or too near the skin. Pictures come from visiond's socket. The arm lands at the end (`--no-rest`: it
holds the last view)."""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np
from tatbot_description import repo_root

from tatbot_calib import closeup, gauge, geometry, moved, photo, program, reach, register, views
from tatbot_calib import inspect as ins
from tatbot_calib.ready import solve_ik, solve_ik_seeded

ESCAPE_SLACK_M = 0.0005    # a tip that starts too near the skin comes no nearer than this on its way up
ESCAPE_ASIDE_M = 0.005     # ... and goes no farther aside than this before it is clear
HOVER_UNDER_M = 0.003      # a close-up's way down may pass this far under its hover height, never lower
MAX_ARM_RAD = 0.65


class RefusedError(RuntimeError):
    """A move that is not sent."""


def say(text: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} [xarm] {text}", flush=True)


def warn(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class Flight:
    """The arm carrying its camera over one page: `used` (base <- page) and the page's curved `skin`, if it has one."""

    def __init__(self, rig, *, settle_s: float):
        from tatbot_description import robot_description
        from tatbot_motion import Kinematics, load_motion

        self.rig, self.settle_s = rig, settle_s
        self.kin = Kinematics(robot_description(None, arms=(rig.arm,)), rig.arm)
        self.motion = load_motion()
        self.used, self.skin = np.eye(4), None
        self.body = ins.wrist_bodies(self.kin)
        self.guard, why = program._guard(repo_root(None), self.motion, rig.arm)
        if self.guard is None:
            raise RuntimeError(f"no camera view without the collision guard: {why}")

    def over(self, used, skin=None) -> None:
        self.used, self.skin = np.asarray(used, float), skin

    def heights(self, points) -> np.ndarray:
        """Points (N, 3) in the base over the page's plane or its skin, whichever is nearer."""
        points = np.asarray(points, float).reshape(-1, 3)
        plane = (points - self.used[:3, 3]) @ self.used[:3, 2]
        return plane if self.skin is None else np.minimum(plane, self.skin.heights_over(points))

    def tip_height(self, q) -> float:
        return float(self.heights(self.kin.fk(q)[:3, 3])[0])

    def margin(self, q, tip_m: float) -> float:
        """How much room one pose has left (m), negative where it is refused: for ins.aim's choice among views."""
        room = min(self.guard.pose_clearance_m(self.rig.arm, q, check_tool=True), self.tip_height(q) - tip_m)
        bodies = [self.kin.frame(q, name)[:3, 3] for name in self.body]
        room = min(room, float(self.heights(bodies).min()) - ins.BODY_CLEARANCE_M)
        return room if room < 0.0 else self.guard.self_gap(self.rig.arm, q)

    def refusal(self, rows, tip_m: float) -> str | None:
        """Why the way `rows` (joints) is not flown."""
        if why := self.guard.refusal(self.rig.arm, rows, check_tool=True):
            return f"the collision guard refuses it ({why})"
        tips = np.array([self.kin.fk(q)[:3, 3] for q in rows])
        if why := self.near(tips, self.heights(tips), tip_m, "the tip"):
            return why
        for name in self.body:
            points = np.array([self.kin.frame(q, name)[:3, 3] for q in rows])
            if why := self.near(points, self.heights(points), ins.BODY_CLEARANCE_M, name):
                return why
        return None

    def near(self, points, over, floor_m: float, what: str) -> str | None:
        """Why a body's heights along a way are too low: under `floor_m` anywhere, or, for a way that starts under it,
        coming nearer, straying aside before it is clear, or never clear."""
        if not np.isfinite(over).all():
            return f"{what}'s height over the skin is not known"
        clear = int(np.argmax(over >= floor_m)) if (over >= floor_m).any() else None
        if clear is None or over[clear:].min() < floor_m:
            low = float(over[-1] if clear is None else over[clear:].min())
            return f"{what} comes within {low * 1e3:.1f} mm of the skin (at least {floor_m * 1e3:.0f} mm)"
        start = over[:clear + 1]
        if (np.maximum.accumulate(start) - start).max() > ESCAPE_SLACK_M:
            return f"{what} comes nearer the skin on its way up"
        aside = np.linalg.norm(((points[:clear + 1] - points[0]) @ self.used[:3, :3])[:, :2], axis=1).max()
        if aside > ESCAPE_ASIDE_M:
            return f"{what} slides {aside * 1e3:.1f} mm aside before it is clear of the skin"
        return None

    def way(self, pose, tip_m: float, q=None) -> np.ndarray:
        """The joints along the session's way from `q` (where the arm stands) to the tcp `pose`; RefusedError."""
        try:
            rows = reach.view_move(self.kin, self.motion, self.rig.joints() if q is None else q, pose).q
        except (ValueError, RuntimeError) as error:
            raise RefusedError(str(error)) from None
        if why := self.refusal(rows, tip_m):
            raise RefusedError(why)
        return rows

    def go(self, pose, tip_m: float) -> np.ndarray:
        """Fly to the tcp `pose` and stand still there: the joints it holds."""
        self.way(pose, tip_m)
        self.rig.goal(pose, view=True, guard=0)
        time.sleep(self.settle_s)
        q = register.settled(self.rig)
        if why := register.off_hold(self.kin, q, pose):
            raise RuntimeError(why)
        return q

    def lift(self, height_m: float) -> None:
        """Straight up to `height_m` over the page, when the tip stands lower."""
        here = self.kin.fk(self.rig.joints())
        rise = height_m - float((here[:3, 3] - self.used[:3, 3]) @ self.used[:3, 2])
        if rise > 0.001:
            up = here.copy()
            up[:3, 3] += rise * self.used[:3, 2]
            self.go(up, min(height_m, 0.015))


def ready_to_fly(rig) -> str | None:
    """Why the arm may not be asked to move now, in words, or None."""
    from tatbot_interfaces.msg import SafetyState

    rig.spin(0.5)
    now = rig.safety
    if now is None:
        return "the session publishes no safety state: is the stack up?"
    if now.landed or now.landing:
        return program.landed_refusal(rig.arm)
    if now.latched or now.controller_error:
        names = {getattr(SafetyState, n): n[6:].lower().replace("_", " ") for n in dir(SafetyState) if n.startswith("LATCH_")}
        return f"{rig.arm}: latched ({names.get(now.latch_reason, now.latch_reason)}); decide first"
    return None


def newest_page(rig, page: dict) -> np.ndarray:
    """The page the drawing was made on, moved with its stickers since: photo.page_now over READ_S of the overhead's
    readings."""
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String
    from tatbot_cli.ros_constellation import TOPIC

    frames: list[dict] = []

    def on_reading(msg) -> None:
        try:
            frames.append({int(m): c for m, c in (json.loads(msg.data).get("corners") or {}).items()})
        except (ValueError, AttributeError):   # not a reading
            return

    reading = rig.node.create_subscription(String, TOPIC, on_reading, qos_profile_sensor_data)
    rig.spin(photo.READ_S)
    rig.node.destroy_subscription(reading)
    return photo.page_now(page, page["used"], frames)


def pen_off_design(flight: Flight, cam, drawing: dict, centre, q, first, frame: str, aim: dict):
    """`first` (ins.aim's view of the design's centre) looked at a little aside, so the pen covers none of the design:
    the same tilt, distance and turn, so few views are solved. `first` itself when none is reachable."""
    sys.path.insert(0, str(repo_root(None) / "scripts/lib"))
    import tool_spec

    q_view, view = first
    fit = gauge.calibration_path(flight.rig.arm)
    tip = json.loads(fit.read_text()).get("tip_cam_m") if fit.exists() else None
    tool = tool_spec.load_active_tool(repo_root(None), flight.rig.arm).profile
    covered = ins.tool_footprint(flight.kin, q_view, cam.k, tool, frame, tip_cam=tip)
    see = photo.seen_by(drawing, flight.used, cam.k, cam.dist, covered, surface=flight.skin)
    return ins.aim(flight.kin, solve_ik, flight.used, centre, q, frame=frame,
                   **{**aim, "azimuths": [np.radians(view["azimuth_deg"])], "tilts_deg": (view["tilt_deg"],),
                      "distances_m": (view["distance_m"],), "rolls_deg": (view["roll_deg"],)},
                   see=see, around=photo.around()) or first


def far_views(flight: Flight, cam, drawing: dict, extent, out: Path, args) -> tuple[list, list]:
    """The page seen from `--poses` sides (one for a photo): each view's page image, and what it was."""
    import cv2

    strokes = [p[:2] for op in drawing["ops"] if op.get("op") == "stroke" for p in op["points_m"]]
    centre = (np.min(strokes, axis=0) + np.max(strokes, axis=0)) / 2 if strokes else np.zeros(2)
    frame = ins.camera_frame(flight.rig.arm)
    side = (None if args.side_margin is None else
            float((flight.used @ [centre[0], centre[1], 0.0, 1.0])[1]) - args.side_margin)
    pages, poses, best = [], [], None
    round_it = np.radians(np.arange(0.0, 360.0, photo.AZIMUTH_STEP_DEG)) if args.photo else None
    for n in range(1 if args.photo else max(1, args.poses)):
        q, turn = flight.rig.joints(), 1 if n % 2 else -1
        aim = {"clearance_m": args.clearance, "tilts_deg": (20, 25, 30), "distances_m": (0.18, 0.20),
               "azimuths": round_it if best is None else
               [np.radians(best["azimuth_deg"] + turn * d) for d in (15, 30, 45)],
               "max_arm_rad": MAX_ARM_RAD, "max_y": side, "self_gap": lambda v: flight.margin(v, args.clearance)}
        aimed = ins.aim(flight.kin, solve_ik, flight.used, centre, q, frame=frame, **aim)
        if aimed is not None and args.photo:
            aimed = pen_off_design(flight, cam, drawing, centre, q, aimed, frame, aim)
        if aimed is None:
            warn(f"pose {n}: no reachable camera pose with the pen {args.clearance * 1000:.0f} mm clear")
        else:
            try:
                q = flight.go(flight.kin.fk(aimed[0]), args.clearance)
            except RefusedError as why:
                warn(f"pose {n}: refused view move ({why})")
                aimed = None
        if aimed is None:
            if best is None:
                break
            continue
        view = aimed[1]
        best = best or view
        images, camera = cam.grab_both(args.frames)[0], flight.kin.frame(q, frame)
        for j, image in enumerate(images):
            cv2.imwrite(str(out / f"pose{n}-{j}.png"), image)
        # one page image a pose: views from other sides do not overlay to the millimetre through the camera's place in
        # the arm's description
        pages.append(ins.median_stack(ins.rectify(images, flight.used, camera, cam.k, cam.dist, extent, args.px_per_mm,
                                                  surface=flight.skin)))
        poses.append({"pose": n, "xy_m": centre.tolist(), **view, "q": q.tolist(), "base_from_camera": camera.tolist(),
                      "frames": len(images)})
        say(f"pose {n}: camera {view['distance_m'] * 1000:.0f} mm from the design, {view['tilt_deg']:.0f} deg off the "
            f"normal at azimuth {view['azimuth_deg']:.0f} deg, {len(images)} frames")
    return pages, poses


def hold_page(flight: Flight, cam, q, cal: dict, page: dict, xy, window, args, stem: Path):
    """One close-up hold's page image, kept within HOLD_RADIUS_M of the tip, or None when the camera makes out neither
    pen and paper nor two of the page's stickers."""
    import cv2

    colors, _ = cam.grab_both(args.frames)
    curved = flight.skin is not None
    cv2.imwrite(str(stem) + ".png", colors[0])
    np.savez_compressed(str(stem) + ".npz", depth_raw=cam.raw_depth[0], q=np.asarray(q, float),
                        meta=json.dumps(cam.depth_metadata))
    frame = gauge.measure(cam.raw_depth[0], colors[0], cam.depth_metadata, cal, curved=curved)
    here, shape = flight.used, flight.skin
    if frame is None:
        stickers = (page.get("constellation") or {}).get("fiducials")
        seen = closeup.pnp_pose(colors[0], cam.k, cam.dist, stickers, flight.used) if stickers else None
        if seen is None:
            return None
        camera, paper = seen[0], np.ones(colors[0].shape[:2], bool)
    else:
        tcp = flight.kin.fk(q)[:3, 3]
        normal = flight.used[:3, 2] if shape is None else shape.foot(tcp)[2]
        camera = closeup.anchored(closeup.camera_pose(flight.kin, q, cal, ins.camera_frame(flight.rig.arm)), tcp, frame,
                                  cal, normal)
        if curved:
            here, shape = closeup.on_skin(shape, camera, frame)
        else:
            here = closeup.on_paper(here, camera, frame)
        paper = gauge.on_paper(cam.raw_depth[0], cam.depth_metadata, frame, colors[0].shape, curved=curved)
    gx, gy = ins.page_grid(window, args.px_per_mm)
    far = np.hypot(gx - xy[0], gy - xy[1]) > closeup.HOLD_RADIUS_M
    # without the cartridge and whatever else is off the paper
    pages = ins.rectify([np.where(paper[..., None], image, 0).astype(np.uint8) for image in colors], here, camera, cam.k,
                        cam.dist, window, args.px_per_mm, surface=shape)
    for page_image in pages:
        page_image[far] = 0
    return ins.median_stack(pages)


def close_views(flight: Flight, cam, cal: dict, page: dict, drawing: dict, clear_m, cfg: dict, out: Path, args):
    """The pen held low over the drawing at several places, and every stroke scored for the ink along it."""
    import cv2

    hover, approach = float(cfg.get("closeup_hover_m", 0.012)), float(cfg.get("closeup_approach_m", 0.040))
    window, kin, q = closeup.extent(drawing), flight.kin, flight.rig.joints()
    base = views.heading(page, kin.fk(q))   # the drawing's own heading
    camera = np.linalg.inv(kin.fk(q)) @ closeup.camera_pose(kin, q, cal, ins.camera_frame(flight.rig.arm))
    flight.lift(args.lift)
    pages, holds = [], []
    plan = closeup.hold_headings(closeup.holds(drawing, float(cfg.get("closeup_step_m", 0.012))), flight.used, base,
                                 flight.skin, camera[:3, 3])
    for n, (xy, turned) in enumerate(plan):
        stand = hover
        if flight.skin is not None:   # the hover is the skin's, never under the plane's
            foot = flight.skin.lift(np.atleast_2d(xy), hover)[0][0]
            stand = max(hover, float((foot - flight.used[:3, 3]) @ flight.used[:3, 2]))
        why = None
        for heading in (turned, base):
            above, low = (geometry.tool_down_pose(flight.used, xy, h, heading) for h in (stand + approach, stand))
            floor = max(hover - HOVER_UNDER_M, 0.005)
            try:   # the whole hold is planned before its first move
                q_over = flight.way(above, min(args.clearance, floor))[-1]
                if not ins.wrist_in_range(kin, q_over):
                    raise RefusedError("the wrist would stand outside its range")
                flight.way(above, floor, flight.way(low, floor, q_over)[-1])
            except RefusedError as error:
                why = str(error)
                continue
            why = None
            break
        where = f"close-up hold {n} over ({xy[0] * 1e3:+.1f} {xy[1] * 1e3:+.1f}) mm"
        if why is not None:
            warn(f"{where}: skipped ({why})")
            holds.append({"hold": n, "xy_m": list(map(float, xy)), "skipped": why})
            continue
        flight.go(above, min(args.clearance, floor))
        q = flight.go(low, floor)
        image = hold_page(flight, cam, q, cal, page, xy, window, args, out / f"closeup-hold{n}")
        flight.go(above, floor)
        holds.append({"hold": n, "xy_m": list(map(float, xy)), "read": image is not None})
        if image is None:
            warn(f"{where}: the wrist camera makes out no pen and paper")
            continue
        say(f"{where}: read")
        cv2.imwrite(str(out / f"closeup-page{n}.png"), image)
        pages.append(image)
    if not pages:
        return None
    image = ins.median_stack(pages)
    valid = (image.max(axis=2) > 0) & closeup.in_clear(window, args.px_per_mm, clear_m)   # no printed border
    result = closeup.coverage(drawing, closeup.ink_score(image, valid, args.px_per_mm), valid, window, args.px_per_mm,
                              tol_m=float(cfg.get("closeup_tol_m", 0.0015)))
    cv2.imwrite(str(out / "closeup.png"), image)
    cv2.imwrite(str(out / "closeup-overlay.png"), closeup.overlay(image, result, drawing, window, args.px_per_mm))
    (out / "closeup.json").write_text(json.dumps({"window_m": window, "px_per_mm": args.px_per_mm, "holds": len(pages),
                                                  "holds_meta": holds, **result}, indent=1))
    for name, r in result["resources"].items():
        say(f"close-up {name}: " + ("unseen" if r["ink"] is None else
                                    f"ink along {r['ink'] * 100:.0f}% of the {r['seen'] * 100:.0f}% of the plan seen"))
    return {"resources": result["resources"], "best_shift_m": result["best_shift_m"]}


def no_close_up(args, drawing: dict, cfg: dict) -> str | None:
    """Why there are no close-up holds. On a person only when they are asked for."""
    if args.photo or args.closeup is False:
        return "off"
    if args.closeup is None and drawing.get("substrate") == "human_skin":
        return "skipped on human_skin (pass --closeup to include)"
    if args.closeup is None and not cfg.get("closeup", False):
        return "off"
    path = gauge.calibration_path(args.arm)
    return None if path.exists() else f"no wrist gauge fit at {path}"


def end(rig, args) -> str | None:
    """The arm lands, unless told to stay: why it did not, or None."""
    if not args.rest:
        return None
    rig.moved = None
    try:
        rig.land()
    except RuntimeError as error:
        warn(f"rest: {error}")
        return str(error)
    return None


def inspect(rig, args) -> int:
    import cv2
    from tatbot_bridge import config

    root = Path(args.logs).expanduser()
    run = ins.newest_run(root, args.run)
    if run is None:
        warn(f"no draw run with page.json under {root}")
        return 2
    page, drawing = (json.loads((run / name).read_text()) for name in ("page.json", "program.json"))
    if "used" not in page:
        warn(f"{run.name}: its page set-up never finished, so there is no page to look at")
        return 2
    settings = config.load_stack().get("page") or {}
    cfg, clear, extent = settings.get("inspect") or {}, settings["clear_m"], ins.page_extent(settings["size_m"])
    if why := ready_to_fly(rig):
        warn(why)
        return 1
    out = run / "inspect" / time.strftime("%Y%m%dT%H%M%S")
    if args.depth_only:
        from tatbot_cli.ros_depth import stationary

        out.mkdir(parents=True, exist_ok=True)
        stationary(rig, page, out, args)
        return 0
    try:
        used = newest_page(rig, page) if args.photo else np.array(page["used"], float)
    except photo.RefusedError as refused:
        warn(f"photo: {refused}")
        return 3
    pages, poses, close, picture, refused, problem = [], [], None, None, None, None
    cam = ins.open_wrist_camera(args.serial, depth=True)
    try:
        flight = Flight(rig, settle_s=args.settle)
        flight.over(used, closeup.page_skin(page, used))
        out.mkdir(parents=True, exist_ok=True)
        skip = no_close_up(args, drawing, cfg)
        say(f"inspect {run.name}: {'far views only' if skip else 'far views and close-up holds'}")
        try:
            flight.lift(args.lift)
            pages, poses = far_views(flight, cam, drawing, extent, out, args)
            if pages:
                if args.photo:
                    picture = Path(args.photo).expanduser()
                    picture.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(picture), photo.crop(pages[0], drawing, extent, args.px_per_mm))
                analysis = ins.analyse(pages, drawing, clear, extent, args.px_per_mm, ink_prior_m=cfg.get("ink_prior_m"),
                                       ink_gate_m=float(cfg.get("ink_gate_m", 0.003)), centre_m=poses[0]["xy_m"])
                ins.write_inspection(out, pages, analysis, drawing, clear, extent, args.px_per_mm)
            (out / "meta.json").write_text(json.dumps(
                {"run": run.name, "camera": {"serial": cam.serial, "k": cam.k.tolist(), "dist": cam.dist.tolist(),
                                             "model": cam.model, "frame": ins.camera_frame(args.arm)},
                 "base_from_page": used.tolist(), "extent_m": list(extent), "px_per_mm": args.px_per_mm, "poses": poses},
                indent=1))
            if skip is None:
                cal = json.loads(gauge.calibration_path(args.arm).read_text())
                close = close_views(flight, cam, cal, page, drawing, clear, cfg, out, args)
            else:
                say(f"close-up: {skip}")
        except RuntimeError as error:   # a move refused, not reached or stopped: the arm still lands
            problem = str(error)
            warn(f"inspect: {problem}")
        finally:
            refused = end(rig, args)
    finally:
        cam.close()
    ok = (bool(pages) or close is not None) and refused is None and problem is None
    print(json.dumps({"ok": ok, "dir": str(out), "overlays": [str(out / f"overlay{n}.png") for n in range(len(pages))],
                      "poses": len(poses), "closeup": close, "photo": None if picture is None else str(picture),
                      **({} if refused is None else {"rest_refused": refused})}))
    return 0 if ok else 1


def views_over_page(flight: Flight, cameras: dict, points, page: dict, out: Path, args) -> list[dict]:
    """A view over every page point: over it, straight down to the hover, the frames, straight up."""
    from tatbot_bridge import config

    cfg = (config.load_stack().get("page") or {}).get("inspect") or {}
    hover = float(cfg.get("closeup_hover_m", 0.012)) if args.hover is None else args.hover
    approach, floor = float(cfg.get("closeup_approach_m", 0.040)), max(hover - HOVER_UNDER_M, 0.005)
    turn, records, q = views.heading(page, flight.kin.fk(flight.rig.joints())), [], flight.rig.joints()
    for k, xy in enumerate(points):   # every hold solved before the first move
        q = solve_ik_seeded(flight.kin, geometry.tool_down_pose(flight.used, xy, hover + approach, turn), q)
        if not ins.wrist_in_range(flight.kin, q):
            raise RefusedError(f"view {k} over ({xy[0] * 1e3:+.1f} {xy[1] * 1e3:+.1f}) mm: the wrist would stand outside "
                               f"{flight.kin.arm_model.wrist_range_rad}: is the page right?")
    flight.lift(args.lift)
    for k, xy in enumerate(points):
        above, low = (geometry.tool_down_pose(flight.used, xy, h, turn) for h in (hover + approach, hover))
        flight.go(above, floor)
        q = flight.go(low, floor)
        records.append(views.take(cameras, k, q, flight.kin.fk(q), args.frames, out))
        flight.go(above, floor)
    return records


def wrist_views(rig, args, points, run, out: Path, meta: dict) -> int:
    """The wrist cameras' part of `client views` into `meta`."""
    import wrist_cameras

    if why := ready_to_fly(rig) if points else None:
        warn(why)
        return 1
    cameras: dict = {}
    try:
        mounted, silent = wrist_cameras.mounted_for_arm(repo_root(None), args.arm), None
        for camera in mounted:
            try:
                cameras[camera["role"]] = ins.open_wrist_camera(camera["serial"], depth=args.depth)
            except RuntimeError as error:   # the other one's views are worth as much without it
                warn(f"goes on without it: {error}")
                silent = error
        if silent and not cameras:
            raise silent
        if not cameras:
            warn(f"{args.arm}: carries no wrist camera (vision.toml)")
            return 2
        flight = Flight(rig, settle_s=args.settle)
        if points:
            used, page = views.page_record(run)
            flight.over(used, closeup.page_skin(page, used))
            meta["base_from_page"] = [used.tolist()]
            try:
                meta["views"] = views_over_page(flight, cameras, points, page, out, args)
            finally:
                if (refused := end(rig, args)) is not None:
                    meta["rest_refused"] = refused
        else:
            q = rig.joints()
            meta["views"] = [views.take(cameras, 0, q, flight.kin.fk(q), args.frames, out)]
        meta["cameras"] = {role: {"serial": cam.serial, "k": cam.k.tolist(), "dist": cam.dist.tolist()}
                           for role, cam in cameras.items()}
    except (RuntimeError, ValueError) as error:
        warn(f"views: {error}")
        return 1
    finally:
        for cam in cameras.values():
            cam.close()
    return int("rest_refused" in meta)


def take_views(rig, args) -> int:
    from tatbot_bridge import capture

    try:
        out = Path(args.out).expanduser()
        if not views.LABEL.fullmatch(out.name):
            raise ValueError(f"--out {args.out}: its last part names the views, letters, digits and _ . - only")
        points = [(x / 1000.0, y / 1000.0) for x, y in views.points_mm(args.points)]
        run = views.page_run(Path(args.logs), args.run) if points else None
    except ValueError as error:
        warn(str(error))
        return 2
    out.mkdir(parents=True, exist_ok=True)
    meta = {"label": out.name, "arm": args.arm, "page_run": run.name if run else None, "base_from_page": [],
            "points_m": [list(p) for p in points], "frames": args.frames, "views": [], "cameras": {}, "overhead": None,
            "taken": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    code = 0
    if args.overhead:
        camera = capture.Camera(repo_root(None))
        try:
            meta["overhead"] = views.overhead(camera, args.frames, out_dir=out, depth=args.depth)
        except (RuntimeError, ValueError, OSError) as error:
            warn(f"views: no overhead capture: {error}")
            return 1
        finally:
            camera.close()
    if args.wrist:
        code = wrist_views(rig, args, points, run, out, meta)
    if code == 0 or "rest_refused" in meta:
        (out / "views.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(json.dumps({"ok": code == 0, "dir": str(out), "views": len(meta["views"]), "cameras": sorted(meta["cameras"]),
                          "overhead": meta["overhead"] is not None, "page_run": meta["page_run"],
                          **({"rest_refused": meta["rest_refused"]} if "rest_refused" in meta else {})}))
    return code


def parse(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="tatbot_session client", description=(__doc__ or "").split("\n\n")[0])
    verbs = parser.add_subparsers(dest="verb", required=True)
    p = verbs.add_parser("inspect", help="photograph a finished drawing and read the ink along it")
    p.add_argument("--run", default="", help="a ros-draw run id (default: the newest)")
    p.add_argument("--logs", default="~/tatbot-logs/ros-draw")
    p.add_argument("--serial", default="", help="the wrist D405 (default: stack.yaml page.locate.camera's)")
    p.add_argument("--clearance", type=float, default=0.015, help="pen tip over the skin at least, m")
    p.add_argument("--lift", type=float, default=0.040, help="lift the pen to this height first, m")
    p.add_argument("--poses", type=int, default=3)
    p.add_argument("--side-margin", type=float, default=None,
                   help="keep the camera and the wrist this far on the arm's side of the design, m")
    p.add_argument("--frames", type=int, default=5)
    p.add_argument("--settle", type=float, default=0.8)
    p.add_argument("--px-per-mm", type=float, default=10.0)
    p.add_argument("--no-rest", dest="rest", action="store_false", help="hold the last view instead of landing")
    p.add_argument("--depth-only", action="store_true", help="keep the depth from where the arm stands; no motion")
    p.add_argument("--photo", default="", metavar="PATH",
                   help="write one picture of the drawing for the person who asked: the pen off it, no close-up holds")
    p.add_argument("--closeup", action=argparse.BooleanOptionalAction, default=None,
                   help="close-up ink holds after the far views (default: page.inspect.closeup, and never on human_skin)")
    p = verbs.add_parser("views", help="photograph page points with every wrist camera")
    p.add_argument("--out", required=True, help="where the frames and views.json go; its name labels the views")
    p.add_argument("--points", default="", help="wrist targets in page mm, e.g. '--points=-10,0;10,0'. "
                                                "Omit for one view from the current pose")
    p.add_argument("--run", default="", help="the ros-draw or ros-touch run whose page to aim by (default the newest)")
    p.add_argument("--logs", default="~/tatbot-logs", help="the log root holding ros-draw and ros-touch")
    p.add_argument("--frames", type=int, default=9)
    p.add_argument("--settle", type=float, default=0.8)
    p.add_argument("--lift", type=float, default=0.040, help="lift the pen to this height first, m")
    p.add_argument("--no-rest", dest="rest", action="store_false", help="hold the last view instead of landing")
    p.add_argument("--hover", type=float, default=None, help="the pen's height over the page at a hold, m (default "
                                                            "page.inspect.closeup_hover_m, 0.012)")
    p.add_argument("--overhead", action="store_true", help="the overhead D555's view too, taken first")
    p.add_argument("--no-wrist", dest="wrist", action="store_false", help="no wrist views: the arm is not used")
    p.add_argument("--depth", action="store_true", help="each view's depth too (vNN-role.npz)")
    args = parser.parse_args(argv)
    if args.verb == "views" and not (args.wrist or args.overhead):
        parser.error("--no-wrist leaves only the overhead: add --overhead")
    args.arm = "xarm"
    return args


def main(argv=None) -> int:
    args = parse(argv)
    rig = program.Rig(args.arm)
    stopped = []
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):   # the running goal is cancelled, then the arm lands
        signal.signal(number, lambda *_: stopped.append(1))
    rig.moved = lambda: "stopped" if stopped else None
    try:
        return {"inspect": inspect, "views": take_views}[args.verb](rig, args)
    except (moved.MovedError, RuntimeError, OSError) as error:
        warn(f"{args.verb}: {error}")
        return 1
    finally:
        rig.close()


if __name__ == "__main__":
    sys.exit(main())

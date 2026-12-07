"""Page setup, wrist locate, gauge holds, and surface fitting mixin for ArmExecutor."""
from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import math
import numbers
import os
from pathlib import Path

import numpy as np
from tatbot_description import names

from tatbot_session import (
    closeup,
    config,
    curved,
    gauge,
    geometry,
    hold_record,
    ready,
    rules,
    track,
)
from tatbot_session.executor_common import (
    Cancelled,
    P,
    SheetMoved,
    SheetsInView,
    _HoldPlacement,
    _median_move,
    _median_pose,
    _page_by_constellation,
    _past,
    _SurfaceFit,
    _yaw,
)
from tatbot_session.ports import Event


class _PageMixin:
    # --- page ----------------------------------------------------------------------------------
    # The locate plans its views about the page tilted at most AIM_TILT_RAD from the base's z, its centre and turn kept;
    # each view reads the print on `prior` itself. About the overhead's page of a forearm print at 19.1 and 20.5 deg
    # (the chord plane of its markers in view, 2026-10-20) no view was reachable; about the bent layout's 14.5 and 12.6
    # deg (stencild since) 17 and 21 were, capped at 10 deg 22 and 24 (replayed without the self-collision test).
    AIM_TILT_RAD = np.radians(10.0)

    def wrist_locate(self, prior: np.ndarray, cfg: dict, ledger=None, program=None,
                     surface=None, alone: bool = False) -> tuple[np.ndarray, dict]:
        """Fuse overhead and wrist XY/yaw, recording page depth and replayable captures; `alone` (a prior no overhead
        pose placed, _blind_prior): the wrist's own, searched for over the overhead's skin when no view reads it
        (_overhead_skin).
        Each reachable view reads the print's markers on the page plane (inspect.view_fit) and samples native
        depth; see ros/README.md. On a curved page each marker corner is lifted by its own depth instead
        (track.print_read), and no depth plane gives a height: rectified onto the overhead's plane, 8.8 mm over a
        forearm's skin, a 50 deg view read no marker and the other a turn 0.5 deg off the holds' (2026-10-19). The
        lifted corners place the print layout in 3-D. track.lifted_fit reads the fitted centre's XY and the
        heading of its u axis in `prior`'s frame.
        """
        from tatbot_session import inspect as ins

        # The view search solves hundreds of candidates, most unreachable: over a straight-down search's 576 (2026-10-22)
        # those that converged took 5 iterations median, 71 at most; the 274 that did not, 98% of its time at 400 each.
        solve_ik = functools.partial(ready.solve_ik, iterations=100)
        page, z, plan = self.stack["page"], prior[:3, 2], np.array(prior, float)
        tilt = min(float(np.arccos(np.clip(z[2], -1.0, 1.0))), self.AIM_TILT_RAD)   # its z turned the least onto it
        plan[:3, :3] = closeup._turn(z, [*z[:2] / max(np.hypot(*z[:2]), 1e-12) * np.sin(tilt), np.cos(tilt)]) @ prior[:3, :3]
        frame, ppm = ins.camera_frame(self.arm), 5.0
        extent = ins.page_extent(page["size_m"])
        tile = self._print_tile(page.get("pattern_id"))
        max_y = float(prior[1, 3]) - float(cfg.get("side_margin_m", 0.0))
        from tatbot_cli import ros_depth

        cam, clear = self.setup_camera(), float(cfg.get("clearance_m", 0.015))
        sols, views, further, best, curved_page = [], [], [], None, self._curved()
        hint = self._view_hint(plan, page.get("pattern_id"))

        def to_view(q_t):   # at a third of the pen-up speed joint_3 chattered at 5 Hz lowering, the tip 2.8-6.7 mm
            return self._transit(self.io.seed(), q_t, 0.5 * clear)   # a far view (another IK branch) by the tuck

        skin = self._overhead_skin(plan, ledger) if alone else None   # read at rest, the arm out of the overhead's view
        guard = getattr(self.node, "guard", None)
        self_gap = None if guard is None else (lambda q: guard.self_gap(self.arm, q))

        # The views over the print are chosen by the markers they see past the tool, straight down from as high as its
        # smallest keeps MARKER_PX and looking aside of it too; a search's (where the print may be) as before.
        see = None if tile is None else self._markers_seen(cam, plan, tile, frame)
        down = {} if see is None else {"see": see, "around": ins.AROUND,
                                       "distances_m": ins.top_down_distances(tile, cam.k[0, 0])}
        oblique = {} if see is None else {"see": see}

        def reach(n, page_n, xy):   # straight down on it first (inspect.top_down), else obliquely as before
            return self._reach_view(n, best, hint, to_view, clear, [functools.partial(
                how, self.kin, solve_ik, page_n, xy, self.io.measured(), frame=frame, clearance_m=clear, max_y=max_y,
                self_gap=self_gap, **(chosen if page_n is plan else {}))
                for how, chosen in ((ins.top_down, down), (ins.aim, oblique))], page=None if page_n is plan else page_n)

        def look(n, q_t, view, search=None):   # one view: moved to, its frames and depth kept, its print read
            nonlocal best
            best, xy = best or (view if "azimuth_deg" in view else None), (0.0, 0.0) if search is None else search["xy"]
            grid = (ins.page_extent(page["size_m"], 0.010 + max(map(abs, xy))), ppm)   # a search's print moved this far
            self.move(functools.partial(to_view, q_t), P.PHASE_TRAVEL, f"locate view {n}", ledger)
            self.clock.sleep(float(cfg.get("settle_s", 0.8)))
            frames, depths = cam.grab_both(int(cfg.get("frames", 5)), observe=lambda: ros_depth.observe(self.io),
                                           fresh=True)
            q_view = self.io.measured()
            base_from_cam = self.kin.frame(q_view, frame)
            capture = f"depth{n}-{int(self.clock.utc() * 1e9)}"
            out = None if self.run_dir is None else self.run_dir / "locate" / capture
            height, depth_observation, clearance = ros_depth.retain(
                cam, frames, depths, self.kin, q_view, prior, out, depth_frame=ins.camera_frame(self.arm, "depth"),
                color_frame=frame)
            self._keep_skin(view, cam, depths, q_view)
            image, sol, why = self._view_read(cam, frames, base_from_cam, prior, tile, grid, curved_page, surface)
            self._say_view(n, sol, why)
            sols.append(sol)
            views.append({**view, "fit": sol, "depth": height, "depth_observation": depth_observation, "clearance": clearance,
                          **({"search": search} if search else {})})
            self._keep_view(n, image, frames[0], views[-1], capture)
            seen = self._locate_further(n, q_view, int(cfg.get("frames", 5)), sols, further, functools.partial(
                self._view_read, prior=prior, tile=tile, grid=grid, curved_page=curved_page, surface=surface))
            self._setup_watch()
            return sol or seen

        taken, poses = self._over_views(prior, cfg, look, functools.partial(
            ins.over_centre, self.kin, solve_ik, prior, (0.0, 0.0), frame=frame, clearance_m=clear,
            self_gap=self_gap, see=see), to_view, sols, alone)
        for n in range(taken, taken + poses):   # each about the page centre; their search said nothing, 53 s at first
            began, aimed = self.clock.now(), reach(n, plan, (0.0, 0.0))   # (2026-10-22)
            self.event(Event.KIND_PAGE, f"locate view {n}: {'none' if aimed is None else 'one'} reachable in "
                       f"{self.clock.now() - began:.1f} s")
            if aimed is None and best is None:   # every view searched from where the arm stands: so would the
                break                            # next pose's be (2026-10-17/18: three alike; 2026-10-20: 117 s)
            if aimed is not None:
                look(n, *aimed)
        aims = self._skin_search(skin, extent, plan, poses, reach, look) if alone and not any(sols) else []
        heights = [] if curved_page else [v["depth"]["offset_m"] for v in views if v["depth"] is not None]
        wrist = ins.combine_views(sols, floor=(float(cfg["wrist_floor_m"]), float(cfg["wrist_floor_m"]),
                                               float(cfg["wrist_floor_rad"])))
        record = {"overhead": prior.tolist(), "wrist": wrist, "views": views, **({"search": aims} if aims else {}),
                  **({"further": further} if further else {})}
        if not heights and not curved_page:
            reasons = ", ".join(v["depth_observation"]["reason"] for v in views) or "no reachable view"
            self.event(Event.KIND_PAGE, f"wrist depth: no usable page plane ({reasons}); no depth height enters fusion")
        if heights:
            spread = 1.4826 * float(np.median(np.abs(np.array(heights) - np.median(heights)))) if len(heights) > 2 else \
                float(np.ptp(heights)) / 2
            cfg_h = self.stack["page"]["height"]
            bias = float(cfg_h.get("wrist_depth_bias_m", 0.0))   # the CAD mount's measured offset over the touches
            record["depth"] = {"offset_m": float(np.median(heights)) - bias, "raw_offset_m": float(np.median(heights)),
                               "bias_m": bias, "views": len(heights),
                               "sigma_m": max(spread, float(cfg_h["wrist_depth_sigma_m"]))}
        if wrist is None:
            self.event(Event.KIND_PAGE, f"wrist locate: {len(views)} views of the print reached, none read its "
                       f"markers; the {'last page, raised,' if alone else 'overhead pose'} stands")
            return prior, record
        sigma_o = (float(cfg["overhead_sigma_m"]), float(cfg["overhead_sigma_m"]), float(cfg["overhead_sigma_rad"]))
        # The wrist's own estimate stands for a prior no overhead pose placed (alone), and for an overhead pose two views
        # or more read past three sigmas of the two from it: a resume (2026-10-20) took the overhead's first pose while
        # they jumped 35-80 mm frame to frame, the wrist read the print 34.9 mm, 7.7 deg from it, the fused page stood
        # 7 mm off the print, and the holds' shift (7.8 mm) came within 1.2 mm of where they would not have moved it.
        far = wrist["poses"] > 1 and (np.hypot(wrist["tx_m"], wrist["ty_m"]) > 3 * np.hypot(sigma_o[0], max(
            wrist["sigma"][:2])) or abs(wrist["theta_rad"]) > 3 * np.hypot(sigma_o[2], wrist["sigma"][2]))
        fused = {k: wrist[k] for k in ("tx_m", "ty_m", "theta_rad", "sigma")} if alone or far else ins.fuse(
            [((0.0, 0.0, 0.0), sigma_o), ((wrist["tx_m"], wrist["ty_m"], wrist["theta_rad"]), wrist["sigma"])])
        record["fused"] = {**fused, "overhead_set_aside": bool(far and not alone)}
        pose = prior @ np.linalg.inv(ins.correction_matrix(fused["tx_m"], fused["ty_m"], fused["theta_rad"]))
        matched = sum(s is not None for s in sols)
        self.event(Event.KIND_PAGE, "wrist locate: print {:+.1f} {:+.1f} mm {:+.2f} deg from the {} "
                   "(sigma {:.1f} {:.1f} mm, {} views, {} by its markers); {} {:+.1f} {:+.1f} mm {:+.2f} deg".format(
                       -wrist["tx_m"] * 1e3, -wrist["ty_m"] * 1e3, -np.degrees(wrist["theta_rad"]),
                       "last page, raised" if alone else "overhead pose",
                       wrist["sigma"][0] * 1e3, wrist["sigma"][1] * 1e3, wrist["poses"], matched,
                       "the overhead's set aside past 3 sigma: the wrist's own" if far and not alone else
                       "the wrist's own" if alone else "fused",
                       -fused["tx_m"] * 1e3, -fused["ty_m"] * 1e3, -np.degrees(fused["theta_rad"])))
        return pose, record

    def _over_views(self, prior: np.ndarray, cfg: dict, look, over, to_view, sols: list,
                    alone: bool) -> tuple[int, int]:
        """The locate's over-centre views (inspect.over_centre: `over` with the joints and height left to give), at
        each of page.locate.over_m in turn until page.locate.over_enough of the cameras' reads place the print, at the
        ready move's heading and branch (_ready_for); each read by `look`. A view whose markers none would be seen
        (markers_seen) is not moved to, nor one whose joint path takes the pen under half the clearance over the page.
        None on a blind locate (`alone`: no overhead pose under it). (The views taken, the top-down views still to
        take: page.locate.poses, none once enough reads placed the print.)"""
        poses = int(cfg.get("poses", 3))
        heights = [] if alone else [float(h) for h in cfg.get("over_m") or ()]
        if not heights:
            return 0, poses
        clear, began, n = float(cfg.get("clearance_m", 0.015)), self.clock.now(), 0   # the first's time: the heading's
        heading, seed = self._ready_for(prior, self.stack["page"].get("pattern_id"))   # search too
        for h in heights:
            aimed = over(self.io.measured(), heading, height_m=h, seed=seed)
            seen = None if aimed is None else aimed[1]["seen"]
            self.event(Event.KIND_PAGE, f"locate view {n}: over the page centre at {h * 1e3:.0f} mm, " + (
                "not reachable" if aimed is None else "reachable" if seen is None else f"{seen} markers in view")
                + f" ({self.clock.now() - began:.1f} s)")
            low = None if aimed is None or seen == 0 else self.lowest_over_page(to_view(aimed[0]))
            if low is not None and low < 0.5 * clear:
                self.event(Event.KIND_REPLAN, f"locate view {n} skipped: the move would take the pen "
                                              f"{low * 1e3:+.1f} mm over the page")
            elif low is not None:
                look(n, *aimed)
                n += 1
                if sum(s is not None for s in sols) >= int(cfg.get("over_enough", 2)):
                    return n, 0
            began = self.clock.now()
        return n, poses

    def _locate_further(self, n: int, q, count: int, sols: list, further: list, read):
        """Locate view n read by the further cameras too (_further_frames: page.locate.cameras), from the same pose `q`
        at their own URDF pose (`read`: the view's _view_read): each fit appended to `sols` (combine_views) and its
        record to `further`, its images kept as locate/view<n>-<role>.png. The first fit read, or None."""
        found = None
        for other, cam, (shots, _, _) in self._further_frames(None, q, count):
            image, seen, why = read(cam, shots, self.kin.frame(q, other["frame"]))
            self._say_view(f"{n} by {other['role']}", seen, why)
            sols.append(seen)
            further.append({"view": n, "camera": other["role"], "fit": seen})
            self._keep_view(f"{n}-{other['role']}", image, shots[0], further[-1])
            found = found or seen
        return found

    def _markers_seen(self, cam, page: np.ndarray, tile, frame: str):
        """inspect.aim's `see` for views of `tile` laid on `page`: base_from_camera -> its markers seen past the fitted
        tool, whose datasheet footprint stands on the gauge's measured tip (inspect.tool_footprint)."""
        from tatbot_session import inspect as ins

        gauged = gauge.calibration_path(self.arm)
        tip = json.loads(gauged.read_text()).get("tip_cam_m") if gauged.exists() else None
        profile = config.tool_datasheet(self.repo, config.fitted_tool(self.repo, self.arm)).profile
        hidden = ins.tool_footprint(self.kin, self.io.measured(), cam.k, profile, frame, tip)
        return lambda base_from_camera: ins.markers_seen(page, base_from_camera, tile, cam.k, hidden)

    def _say_view(self, n: int, sol, why: str) -> None:
        """A locate view that placed nothing says why: the markers decoded and the check that dropped each."""
        if sol is None:
            self.event(Event.KIND_PAGE, f"locate view {n} read no placement: {why}")

    def _keep_view(self, n, image, frame, view: dict, capture: str | None = None) -> None:
        """A locate view's page image and first frame under the run's locate/, its depth capture named in its record."""
        if self.run_dir is None:
            return
        import cv2

        (self.run_dir / "locate").mkdir(exist_ok=True)
        cv2.imwrite(str(self.run_dir / "locate" / f"view{n}.png"), image)
        cv2.imwrite(str(self.run_dir / "locate" / f"frame{n}.png"), frame)
        if capture is not None:
            view["depth_capture"] = f"locate/{capture}.npz"

    def _reach_view(self, n: int, best, hint, to_view, clear: float, aims, page=None):
        """The view (joints, view) the locate's pose n moves to, or None: by each of `aims` in turn (the straight-down
        views, then the oblique ones), about its first view (alternating sides), else about `hint`'s (_view_hint) and
        then among every view; one whose joint path takes the pen under half `clear` over the page (`page`, a search's
        raised over its skin, else the page in use) is skipped (a view pose keeps the pen clear, the path to it need
        not: go_ready)."""
        side = 1 if n % 2 else -1
        ways = [[best["azimuth_deg"] + side * d for d in (15, 30, 45)]] if best else (
            [] if not hint else [[h + d for h in hint for d in (-15, 0, 15)]]) + [None]
        for aim, azimuths in itertools.product(aims, ways):
            aimed = aim(azimuths=None if azimuths is None else np.radians(azimuths))
            if aimed is not None and (low := self.lowest_over_page(to_view(aimed[0]), page)) < 0.5 * clear:
                self.event(Event.KIND_REPLAN, f"locate view {n} skipped: the move would take the pen "
                                              f"{low * 1e3:+.1f} mm over the page")
            elif aimed is not None:
                return aimed
        return None

    # A blind locate whose views read no marker searches the skin the overhead's depth still reads where it decodes no
    # print (2026-10-21: a forearm's markers inked over, the person's arm perhaps moved since): more views over the
    # last page's centre and the eight points the print's extent from it that have skin under them (inspect.skin_aims),
    # each over its own highest skin, BLIND_LIFT_M up, at the locate's own clearance, until one reads the print's
    # markers. A search that reads none, or no depth to aim it, leaves the refusal as it was.
    def _overhead_skin(self, page: np.ndarray, ledger=None) -> np.ndarray | str:
        """The overhead D555's depth in `page`'s frame (N, 3), every second pixel, or why there is none, read with the
        arm at rest out of its view (clear_view: no move when there already). The lens's distortion is left out: it
        aims views and measures nothing."""
        from tatbot_bridge import capture

        self.clear_view(ledger)
        try:
            camera = capture.Camera(self.repo)
            try:
                shot = camera.capture(int(self.clock.utc() * 1e9))
            finally:
                camera.close()
            k, _ = capture.k_dist(capture.intrinsics_of(shot["metadata"]))
        except Exception as error:  # noqa: BLE001 - no capture from the overhead's owner: no search
            return str(error) or type(error).__name__
        base = self.node.base_from_world(self.arm)
        if shot["depth_m"] is None or base is None:
            return "its capture carries no depth" if base is not None else "no transform to the arm's base"
        from tatbot_session import inspect as ins

        points = ins.depth_points(shot["depth_m"], k, stride=2, near_m=0.2, far_m=2.0)
        return (np.linalg.inv(page) @ base @ np.c_[points, np.ones(len(points))].T)[:3].T

    def _skin_search(self, skin, extent, plan, first: int, reach, look) -> list[dict]:
        """The search's aims, its views reached (`reach`) and read (`look`, numbered from `first`) until one reads the
        print; each planned about `plan` raised over its own skin, the print still read on the locate's prior."""
        from tatbot_session import inspect as ins

        if isinstance(skin, str):
            self.event(Event.KIND_PAGE, f"wrist search: no overhead depth to aim it ({skin})")
            return []
        aims = ins.skin_aims(skin, extent[2:], lift_m=self.BLIND_LIFT_M)
        wide = [] if aims else ins.wide_aims(skin, extent[2:], lift_m=self.BLIND_LIFT_M)
        self.event(Event.KIND_PAGE, f"wrist search: the overhead's depth reads skin under {len(aims)} of 9 points about "
                   "the last page" + ("" if aims or not wide else ", and under {} about the skin nearest it, {:+.0f} {:+.0f} "
                                      "mm from it".format(len(wide), *np.multiply(wide[0]["xy"], 1e3)))
                   + (f", the views raised up to {max(a['rise_m'] for a in aims or wide) * 1e3:.1f} mm over "
                      f"it: {len(aims or wide)} more locate views" if aims or wide else ": no search"))
        aims = aims or wide
        for n, at in enumerate(aims, first):
            aimed = reach(n, plan @ geometry.translation([0.0, 0.0, at["rise_m"]]), at["xy"])
            if aimed is None:   # said: 2026-10-21's nine aims reached none, and the log was silent
                self.event(Event.KIND_PAGE, "wrist search: view {} over the skin {:+.0f} {:+.0f} mm from the last page "
                           "not reachable".format(n, *np.multiply(at["xy"], 1e3)))
            elif look(n, *aimed, search=at) is not None:
                self.event(Event.KIND_PAGE, "wrist search: view {} over the skin {:+.0f} {:+.0f} mm from the last page "
                           "read the print's markers".format(n, *np.multiply(at["xy"], 1e3)))
                break
        return aims

    @staticmethod
    def _view_read(cam, frames, base_from_cam, prior, tile, grid, curved_page: bool, surface=None):
        """Return the view image, marker fit (or None), and a reason if the fit is missing. A flat page uses
        inspect.view_fit on the median of frames rectified to the page grid. For a curved page, track.print_read
        detects markers in the median image and the individual frames, lifts their corners with pooled depth,
        and obtains the in-plane correction from the fitted 3-D print pose."""
        from tatbot_session import inspect as ins

        if not curved_page:
            image = ins.median_stack([ins.rectify(f, prior, base_from_cam, cam.k, cam.dist, *grid) for f in frames])
            sol = ins.view_fit(image, tile, *grid)
            return image, sol, "" if sol is not None else "no marker of the print kept its shape on the page"
        image, seen = ins.median_stack(frames), {}
        read = track.print_read({"bgr": image, "frames": frames, "depth": gauge.pool(cam.raw_depth),
                                 "meta": cam.depth_metadata, "used": prior, "base_from_camera": base_from_cam,
                                 "surface": surface}, tile, seen)
        sol = read.get("print_sol") if "print_fit" in read else None
        ins.wrist_tap.show_markers(cam, getattr(cam, "stamp_ns", None), image.shape, "locate", seen, sol)
        return image, sol, read.get("print_none", "")

    PAGE_FIRST_WAIT_S = 10.0   # a page message after a stack restart; page.wait_s extends it for a lost print

    def _wait_page(self, ledger=None, clear: bool = False, last: dict | None = None, *,
                   after_retract: bool = False) -> tuple[np.ndarray, dict] | None:
        """The overhead's fresh pose of the page and its info, waited for; refused (RuntimeError) without one. `clear`
        (a page it places mid-draw): one measured once the arm cleared its view, as at a first setup (over it: 11.5 deg).
        With `last` (_last_page: the wrist can place the page) PAGE_FIRST_WAIT_S more at most, and None without one."""
        max_lost_s = float(self.stack["page"].get("max_lost_s", 5.0))
        wait_s = min(float(self.stack["page"].get("wait_s", self.PAGE_FIRST_WAIT_S)),
                     2 * self.PAGE_FIRST_WAIT_S if last else np.inf)
        clear_view = functools.partial(self.clear_view, after_retract=True) if after_retract else self.clear_view
        if clear:
            clear_view(ledger)
            self._rehome()
        since = self.clock.now() if clear else None
        camera = self.node.wait_camera_page(self.arm, timeout=min(wait_s, self.PAGE_FIRST_WAIT_S), max_lost_s=max_lost_s,
                                            since=since)
        stale = "no page pose yet" if camera is None else geometry.stale_page(camera[1], max_lost_s)
        if stale and wait_s > self.PAGE_FIRST_WAIT_S:
            # The arm itself hides a print through a draw and a held inspection; the tracker decodes it again
            # once uncovered. Waiting for that measurement keeps the freshness rule; it never accepts a stale pose.
            self.event(Event.KIND_PAGE, f"{stale}: waiting up to {wait_s - self.PAGE_FIRST_WAIT_S:.0f} s more for "
                       "the cameras to measure it again")
            clear_view(ledger)
            self._rehome()
            looked = self.clock.now()
            camera = self.node.wait_camera_page(
                self.arm, timeout=wait_s - self.PAGE_FIRST_WAIT_S, max_lost_s=max_lost_s, since=since,
                should_stop=lambda: self.stopping() or self._refused_sheets(looked) is not None)
            if self.stopping():
                raise Cancelled()
        stale = "no page pose" if camera is None else geometry.stale_page(camera[1], max_lost_s)
        if stale and last is not None:
            self.event(Event.KIND_PAGE, f"{stale}: the overhead reads no print, so the wrist and the gauge holds "
                       "place the page from the last one")
            return None
        if stale and (refused := self._refused_sheets(self.clock.now() - wait_s)) is not None:
            raise SheetsInView(f"{stale}: the overhead reads {len(refused)} sheet(s) of the print, none of them the "
                               "page the stack follows (the sheet it followed left the view): "
                               + ", ".join(f"at {p[0] * 1e3:.0f},{p[1] * 1e3:.0f} mm" for p in refused)
                               + "; draw again with --sheet-at=X,Y naming the sheet to draw on, e.g. "
                               f"--sheet-at={refused[0][0] * 1e3:.0f},{refused[0][1] * 1e3:.0f}")
        if camera is None:
            raise RuntimeError(f"no page pose for {self.arm} (page.source {self.stack['page']['source']})")
        if stale:
            raise RuntimeError(f"{stale}; give the overhead cameras a clear view of the page, then draw again")
        return camera

    REHOME_S, REHOME_TURNS = 5.0, 3
    REHOME_WAIT_S = 15.0   # how long _rehome waits for REHOME_TURNS readings while the overhead reads any sheet
    REFUSED_TURNS = 3      # turns that read sheets while the bridge holds no page: none of them is the page

    def _refused_sheets(self, since: float) -> list | None:
        """The sheets of the print the overhead read on the newest turn after `since` (node.sheets_seen, in the base),
        once REFUSED_TURNS turns since then read some while the stack's bridge held no page; else None."""
        turns = self.node.sheets_seen(self.arm, since)
        return turns[-1] if len(turns) >= self.REFUSED_TURNS else None

    def _rehome(self) -> bool:
        """With the arm clear of the overhead's view and the page lost to the bridge, the one sheet of the print the
        overhead reads is the page again, within page.copies rehome_m of where the page stood: True once the bridge
        was asked (its page_at). The bridge follows a sheet only while each reading stands within same_m of the last,
        so that a spare never stands in for a page the arm hides; a sheet pushed 57 mm under the arm (2026-11-14)
        stayed lost in plain view, the wrist searched for it from the old place, and the draw went on 5 min 15 s
        later. Here the arm hides nothing, and REHOME_TURNS turns that read the print read one sheet alone within
        REHOME_S, or within REHOME_WAIT_S while the overhead reads any: round a bottle it read the print in one frame
        of three to five (2026-11-22)."""
        reach = float((self.stack["page"].get("copies") or {}).get("rehome_m", 0.0))
        newest = self.node.camera_page(self.arm)
        if not reach or newest is None or newest[1].get("source") != "lost":
            return False
        at, sheet = self.clock.now(), None
        while sheet is None and not self.stopping() and (self.clock.now() < at + self.REHOME_S or (
                self.clock.now() < at + self.REHOME_WAIT_S and self.node.sheets_seen(self.arm, at))):
            self.clock.sleep(0.5)
            sheet = self.node.lone_sheet(self.arm, at, self.REHOME_TURNS)
        moved = None if sheet is None else float(np.linalg.norm(sheet - newest[0][:3, 3]))
        if moved is None or moved > reach:
            return False
        self.node.choose_sheet(self.arm, sheet[:2])
        self.event(Event.KIND_PAGE, f"the page was lost with one sheet of the print in the overhead's clear view, "
                   f"{moved * 1e3:.0f} mm from where the page stood (page.copies rehome_m {reach * 1e3:.0f} mm): "
                   "that sheet is the page")
        return True

    # A curved page starts on the overhead's pose of it, and its tilt is read from the print's markers: under
    # geometry.TILT_MARKERS that tilt is noise. Round a bottle the overhead read two 12 px markers in one frame of five:
    # one set-up's page 35 deg from the base's z put the first hold's skin 72 deg off it, its first hover 5.1 mm off and
    # the run set up again ("the sheet moved"), where the next, 20 deg the other way, drew (ros-draw, 2026-11-22). Such a
    # page starts level about the markers it read, whose place the tilt does not move; the holds read the skin's slope.
    # The sheet watch's reference (self.overhead) stays the overhead's own pose.
    def _level_start(self, cam: np.ndarray, found, kept) -> np.ndarray:
        """`cam`, the overhead's page (`found`) of a curved sheet not kept, level (geometry.level_page) when its newest
        marker reading holds under geometry.TILT_MARKERS markers (none counts as under), about the centroid of the
        corners read in the base (as _marks_over has them), else its origin; as it is otherwise."""
        count = len(self._marks_seen[-1]) if self._marks_seen else 0
        if not found or kept is not None or not self._curved() or count >= geometry.TILT_MARKERS:
            return cam
        base, pivot = self.node.base_from_world(self.arm), None
        corners = [geometry.corners_3d(c) for reading in self._marks_seen for c in reading.values()]
        if base is not None and corners:
            pts = np.concatenate(corners)
            pivot = (base @ np.c_[pts, np.ones(len(pts))].T)[:3].mean(axis=1)
        self.event(Event.KIND_PAGE, f"the overhead read {count} of the print's markers, under {geometry.TILT_MARKERS}: "
                   f"its page's tilt, {geometry.tilt_deg(cam):.1f} deg from the base's z, not believed; the page starts "
                   f"level about {'the markers it read' if pivot is not None else 'its centre'}")
        return geometry.level_page(cam, pivot)

    def _name_the_sheet(self, cam: np.ndarray, info: dict) -> None:
        """Say which sheet is the page when the overhead sees others of the print (tatbot_bridge.page.PageChooser)."""
        if others := info.get("other_copies_m"):
            self.event(Event.KIND_PAGE, f"the page is the sheet {np.linalg.norm(cam[:3, 3]) * 1e3:.0f} mm from the arm; "
                       f"{len(others)} more of the print in view, {', '.join(f'{d * 1e3:.0f}' for d in others)} mm from it")

    def _constellation_cfg(self, program: dict | None) -> dict:
        prog_cfg = ((program or {}).get("page") or {}).get("constellation") or {}
        stack_cfg = (self.stack.get("page") or {}).get("constellation") or {}
        return {**stack_cfg, **prog_cfg}

    def _constellation_fiducial_cfg(self) -> tuple[set[int], list[float], float]:
        """Load constellation AprilTag 36h11 ID pool and edge sizes from config/fiducials.json."""
        from tatbot_description import repo_root

        repo = Path(getattr(self, "repo", None) or repo_root(None))
        cfg_path = repo / "config" / "fiducials.json"
        if not cfg_path.is_file():
            cfg_path = Path(repo_root(None)) / "config" / "fiducials.json"
        data = json.loads(cfg_path.read_text())
        cfg = data.get("constellation") or {}
        allowed: set[int] = set()
        for lo, hi in cfg.get("id_ranges") or [[100, 586]]:
            allowed.update(range(max(0, int(lo)), int(hi) + 1))
        excluded = {int(i) for i in cfg.get("excluded_ids") or (0, 1, 4, 5, 30)}
        for target in (data.get("targets") or {}).values():
            excluded.update(int(i) for i in target.get("ids") or ())
        edge_sizes = [float(v) for v in (cfg.get("edge_sizes_m") or [0.012, 0.020])]
        default_edge = float(cfg.get("default_edge_m", 0.012))
        return allowed - excluded, edge_sizes, default_edge

    @staticmethod
    def _detect_overhead_rgbd(
        shot: dict,
        base_from_world: np.ndarray,
        allowed_ids: set[int],
        edge_sizes_m: list[float],
    ) -> dict[int, np.ndarray]:
        """Fallback 2x-upscaled CLAHE + raw AprilTag 36h11 detection and 3D depth lifting on D555 RGB-D."""
        import cv2
        from tatbot_bridge import capture

        bgr, depth_m, meta = shot.get("image"), shot.get("depth_m"), shot.get("metadata")
        if bgr is None or depth_m is None or meta is None:
            return {}
        k, dist = capture.k_dist(capture.intrinsics_of(meta))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        detect = track._aruco_36h11_detector(min_perimeter=0.015)
        seen: dict[int, np.ndarray] = {}
        dups: set[int] = set()
        for img in (clahe.apply(up), up):
            corners, ids, _ = detect(img)
            if ids is not None:
                scaled = [c * 0.5 for c in corners]
                track._merge_constellation_pass(scaled, ids.ravel(), allowed_ids, seen, dups)
        for mid in dups:
            seen.pop(mid, None)
        return _PageMixin._lift_overhead_markers(seen, depth_m, k, dist, base_from_world, edge_sizes_m)

    @staticmethod
    def _lift_overhead_markers(
        seen_px: dict[int, np.ndarray],
        depth_m: np.ndarray,
        k: np.ndarray,
        dist: np.ndarray,
        base_from_world: np.ndarray,
        edge_sizes_m: list[float],
    ) -> dict[int, np.ndarray]:
        """Lift overhead 2D tag corners to 3D arm-base corners and filter implausible sticker geometry."""
        import cv2

        h, w = depth_m.shape[:2]
        lo_m = max(0.004, min(edge_sizes_m) * 0.45) if edge_sizes_m else 0.004
        hi_m = (max(edge_sizes_m) * 2.0) if edge_sizes_m else 0.045
        out: dict[int, np.ndarray] = {}
        t_bw = np.asarray(base_from_world, float)
        for mid, c_px in seen_px.items():
            zs = []
            for u, v in np.round(c_px).astype(int):
                patch = depth_m[max(v - 2, 0):min(v + 3, h), max(u - 2, 0):min(u + 3, w)]
                vals = patch[np.isfinite(patch) & (patch > 0.2) & (patch < 2.0)]
                zs.append(float(np.median(vals)) if len(vals) else np.nan)
            if not np.isfinite(zs).all():
                continue
            rays = cv2.undistortPoints(c_px.reshape(-1, 1, 2).astype(float), k, dist)[:, 0]
            pts_w = np.c_[rays, np.ones(4)] * np.asarray(zs)[:, None]
            pts_b = pts_w @ t_bw[:3, :3].T + t_bw[:3, 3]
            edges = np.linalg.norm(np.roll(pts_b, -1, axis=0) - pts_b, axis=1)
            min_e, max_e = float(edges.min()), float(edges.max())
            diag_mid_gap = float(np.linalg.norm(0.5 * (pts_b[0] + pts_b[2]) - 0.5 * (pts_b[1] + pts_b[3])))
            if (min_e >= lo_m and max_e <= hi_m
                    and (max_e / max(min_e, 1e-9)) <= 1.8
                    and diag_mid_gap <= 0.35 * max_e):
                out[int(mid)] = pts_b
        return out

    def _pool_constellation_overhead(
        self,
        node,
        allowed_ids: set[int],
        *,
        since: float | None,
        pool_s: float,
    ) -> dict[int, np.ndarray]:
        """Pool fresh `/tatbot/constellation_overhead` frames over `pool_s` seconds into per-marker medians."""
        poll_since = since if since is not None else self.clock.now() - 5.0
        deadline = self.clock.now() + pool_s
        while True:
            rows = node.measured_constellations(self.arm, poll_since)
            seen_ids = {
                int(m)
                for _, row_obs in rows
                for m in row_obs.corners_base
                if int(m) in allowed_ids
            }
            if self.clock.now() >= deadline or (len(rows) >= 3 and len(seen_ids) >= 6):
                break
            self.clock.sleep(0.1)
        buckets: dict[int, list[np.ndarray]] = {}
        for _, row_obs in rows:
            for m, c in row_obs.corners_base.items():
                mid = int(m)
                if mid in allowed_ids:
                    buckets.setdefault(mid, []).append(np.asarray(c, float).reshape(4, 3))
        return {m: np.median(np.stack(vals, axis=0), axis=0) for m, vals in sorted(buckets.items())}

    def _capture_constellation_overhead(
        self,
        allowed_ids: set[int],
        edge_sizes_m: list[float],
        *,
        since: float | None = None,
        timeout_s: float = 3.0,
        pool_s: float = 0.0,
    ) -> dict[int, np.ndarray]:
        """Acquire 3D base-frame overhead stickers from `/tatbot/constellation_overhead` or RGB-D fallback."""
        node = getattr(self, "node", None)
        if node is not None and hasattr(node, "wait_constellation_overhead"):
            obs = node.wait_constellation_overhead(self.arm, timeout_s, max_age_s=5.0, since=since)
            if obs is not None:
                if pool_s > 0.0 and hasattr(node, "measured_constellations") and hasattr(self, "clock"):
                    pooled = self._pool_constellation_overhead(node, allowed_ids, since=since, pool_s=pool_s)
                    if pooled:
                        return pooled
                filtered = {int(m): np.asarray(c, float) for m, c in obs.corners_base.items() if int(m) in allowed_ids}
                if filtered:
                    return filtered
        if not hasattr(self, "repo") or node is None or not hasattr(node, "base_from_world"):
            return {}
        try:
            from tatbot_bridge import capture

            camera = capture.Camera(self.repo)
            try:
                shot = camera.capture(int(self.clock.utc() * 1e9), timeout_s=max(2.0, timeout_s))
            finally:
                camera.close()
        except Exception:  # noqa: BLE001 - overhead RGB-D fallback unavailable
            return {}
        base = node.base_from_world(self.arm)
        return {} if base is None else self._detect_overhead_rgbd(shot, base, allowed_ids, edge_sizes_m)

    def _constellation_wrist_active(self) -> bool:
        """Whether wrist camera capture is available for constellation setup / re-lock."""
        if getattr(self, "_cam", None) is not None or getattr(self, "wrist_port", None) is not None:
            return True
        return bool(hasattr(self, "wrist_on") and self.wrist_on())

    def _ensure_constellation_camera(self):
        """Ensure session wrist camera is open and wait briefly for preview cameras (`wrist_2`) to start."""
        cam = self.setup_camera()
        preview = getattr(cam, "preview", None)
        thread = getattr(preview, "thread", None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        return cam

    def _constellation_primary_cal(self) -> dict:
        """Load session camera gauge calibration if present and matching the fitted tool, else `{}`."""
        try:
            path = gauge.calibration_path(self.arm)
        except Exception:  # noqa: BLE001
            return {}
        if not path.exists():
            return {}
        try:
            cal = json.loads(path.read_text())
        except (OSError, ValueError):
            return {}
        fitted = getattr(self, "tool_id", "") or ""
        if not fitted and hasattr(self, "repo"):
            try:
                fitted = config.fitted_tool(self.repo, self.arm)
            except Exception:  # noqa: BLE001
                fitted = ""
        if fitted and cal.get("measured_with") and cal.get("measured_with") != fitted:
            return {}
        return cal

    @staticmethod
    def _constellation_cam_meta(cam_obj, meta):
        if isinstance(meta, dict) and "k" in (meta.get("color_intrinsics") or {}):
            return meta
        if getattr(cam_obj, "k", None) is not None:
            dist = getattr(cam_obj, "dist", None)
            coeffs = np.zeros(5, dtype=float) if dist is None else np.asarray(dist, float)
            return {
                "color_intrinsics": {
                    "k": np.asarray(cam_obj.k, float).tolist(),
                    "coeffs": coeffs.tolist(),
                }
            }
        return meta

    def _capture_constellation_camera_set(self, cam_dev, q: np.ndarray, frames_n: int) -> list[tuple]:
        """Grab primary (`wrist_1`) and optional further (`wrist_2`) frames at pose `q`."""
        from tatbot_session import inspect as ins

        entries: list[tuple] = []
        primary_role = (self.stack["page"].get("locate") or {}).get("camera") or ins.session_role() or "wrist_1"
        try:
            colors, depths = cam_dev.grab_both(frames_n, fresh=True)
            raw_depth = list(getattr(cam_dev, "raw_depth", []) or [])
            depth = raw_depth[-1] if raw_depth else (depths[-1] if depths else None)
            meta = self._constellation_cam_meta(cam_dev, getattr(cam_dev, "depth_metadata", None))
            entries.append((primary_role, self._constellation_primary_cal(),
                            self.kin.frame(q, ins.camera_frame(self.arm)), colors[-1], depth, meta))
        except RuntimeError as error:
            self.event(Event.KIND_PAGE, f"constellation {primary_role} capture failed: {error}")
        for view, _other, (colors, depths, meta) in self._further_frames(None, q, frames_n, allow_uncalibrated=True):
            if colors:
                depth = depths[-1] if depths else None
                meta = self._constellation_cam_meta(_other, meta)
                entries.append((view["role"], view["cal"], self.kin.frame(q, view["frame"]),
                                colors[-1], depth, meta))
        return entries

    def _capture_constellation_view(
        self,
        cam_dev,
        q: np.ndarray,
        allowed_ids: set[int],
        frames_n: int,
        *,
        pose_group: int | str | None = None,
    ) -> tuple[list, list[dict[int, np.ndarray]]]:
        """Detect constellation stickers and lift 3D seeds across primary + further wrist cameras at pose `q`."""
        from tatbot_session.constellation import CameraIntrinsics, WristObservation

        tcp = self.kin.fk(q)
        wrist_obs: list[WristObservation] = []
        seeds_3d: list[dict[int, np.ndarray]] = []
        for role, cal, urdf_pose, bgr, depth, meta in self._capture_constellation_camera_set(cam_dev, q, frames_n):
            shown = track._detect_constellation_markers(bgr, allowed_ids)
            if not shown:
                continue
            cam_pose = track._constellation_camera_pose({"tcp": tcp, "cal": cal, "base_from_camera": urdf_pose})
            ci = (meta or {}).get("color_intrinsics") or {}
            if cam_pose is None or "k" not in ci:
                continue
            intr = CameraIntrinsics(np.asarray(ci["k"], float), np.asarray(ci.get("coeffs") or np.zeros(5), float))
            wrist_obs.append(WristObservation(role, cam_pose, intr, shown, pose_group=pose_group))
            lifted = track.lift_constellation_corners(bgr, depth, meta, shown, cam_pose)
            if lifted:
                seeds_3d.append(lifted)
        return wrist_obs, seeds_3d

    def _constellation_view_ok(self, q_from: np.ndarray, q_t: np.ndarray, cam: np.ndarray, clear: float) -> bool:
        """Check target clearance and `q_from -> q_t` transit clearance over `cam`."""
        from tatbot_session import inspect as ins

        body = ins.wrist_bodies(self.kin)
        if not ins.view_clear(self.kin, q_t, cam, margin_rad=0.0667, clearance_m=clear,
                              body=body, body_clearance_m=ins.BODY_CLEARANCE_M, side=[], max_y=None):
            return False
        prev_camera = getattr(self, "camera", None)
        prev_surface = getattr(self, "surface_field", None)
        self.camera, self.surface_field = cam.copy(), None
        try:
            traj = self._transit(q_from, q_t, 0.5 * clear)
        finally:
            self.camera, self.surface_field = prev_camera, prev_surface
        if traj is None:
            return True
        clearance = getattr(getattr(self, "io", None), "clearance", None)
        if clearance is not None and clearance(self.arm, traj.q) is not None:
            return False
        prev_h = float((self.kin.fk(q_from)[:3, 3] - cam[:3, 3]) @ cam[:3, 2])
        low = self.lowest_over_page(traj, page=cam)
        if prev_h >= 0.5 * clear:
            return low >= 0.5 * clear
        return low >= prev_h - 1e-3

    def _constellation_reference_seed(self, cam: np.ndarray, solve_ik, q_seed: np.ndarray) -> np.ndarray | None:
        from tatbot_session import inspect as ins

        ref = ins.pen_down_reference(self.kin, solve_ik, cam, (0.0, 0.0), q_seed)
        if ref is not None:
            return ref
        z = np.asarray(cam, float)[:3, 2]
        plan = np.array(cam, float)
        tilt = min(float(np.arccos(np.clip(z[2], -1.0, 1.0))), np.radians(25.0))
        xy_norm = float(np.hypot(*z[:2]))
        if xy_norm > 1e-12:
            axis_z = [*(z[:2] / xy_norm * np.sin(tilt)), np.cos(tilt)]
            plan[:3, :3] = closeup._turn(z, axis_z) @ cam[:3, :3]
        ref = ins.pen_down_reference(self.kin, solve_ik, plan, (0.0, 0.0), q_seed)
        if ref is not None:
            return ref
        return ins.pen_down_reference(self.kin, solve_ik, plan, (0.0, 0.0), ready.default_seed(self.kin))

    def _constellation_heading_seed(self, cam: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
        if hasattr(self, "_ready_for") and hasattr(self, "motion") and hasattr(self, "run_dir"):
            return self._ready_for(cam, None)
        q_upright = ready.default_seed(self.kin)
        heading = ready.pen_heading(self.kin, cam, (0.04, 0.04), 0.060, q_upright)
        return heading, q_upright

    def _constellation_non_roll_joints(self, n_joints: int) -> list[int]:
        rev = np.arange(n_joints)[self.kin.revolute]
        wrist = getattr(getattr(self.kin, "arm_model", None), "wrist", ())
        roll = int(wrist[-1]) if wrist else None
        return [int(j) for j in rev if int(j) != roll]

    def _constellation_same_branch(self, q: np.ndarray, q_center: np.ndarray) -> bool:
        joints = self._constellation_non_roll_joints(len(q_center))
        return float(np.max(np.abs(q[joints] - q_center[joints]))) < np.radians(30.0)

    @staticmethod
    def _rotated_heading(heading: np.ndarray, cam: np.ndarray, yaw_deg: float) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        r_yaw = Rotation.from_rotvec(np.radians(yaw_deg) * cam[:3, 2]).as_matrix()
        out = np.array(heading, float)
        out[:3, :3] = r_yaw @ out[:3, :3]
        return out

    def _try_over_centre_heights(
        self,
        cam: np.ndarray,
        heading: np.ndarray | None,
        q_seed: np.ndarray,
        q_prev: np.ndarray,
        solve_ik,
        *,
        frame: str,
        clear: float,
        self_gap,
        heights: tuple[float, ...],
        seed: np.ndarray | None = None,
    ) -> np.ndarray | None:
        from tatbot_session import inspect as ins

        if heading is None:
            return None
        for h in heights:
            aimed = ins.over_centre(self.kin, solve_ik, cam, (0.0, 0.0), q_seed, heading,
                                    frame=frame, clearance_m=clear, height_m=h, self_gap=self_gap, seed=seed)
            if aimed is not None and self._constellation_view_ok(q_prev, aimed[0], cam, clear):
                return aimed[0]
        return None

    def _try_top_down_aim_seed(
        self,
        cam: np.ndarray,
        seed: np.ndarray,
        q_prev: np.ndarray,
        solve_ik,
        *,
        frame: str,
        clear: float,
        self_gap,
        ref: np.ndarray | None,
        dists: tuple[float, ...],
        rolls,
    ) -> np.ndarray | None:
        from tatbot_session import inspect as ins

        aim0 = ins.top_down(self.kin, solve_ik, cam, (0.0, 0.0), seed, frame=frame, clearance_m=clear,
                            self_gap=self_gap, distances_m=(0.19, 0.24), tilts_deg=(0, 10),
                            azimuths=np.radians(range(0, 360, 45)), rolls_deg=rolls)
        if aim0 is not None and self._constellation_view_ok(q_prev, aim0[0], cam, clear):
            return aim0[0]
        aim0 = ins.aim(self.kin, solve_ik, cam, (0.0, 0.0), seed, frame=frame, clearance_m=clear,
                       self_gap=self_gap, tilts_deg=(0, 10, 15, 20), distances_m=dists,
                       azimuths=np.radians(range(0, 360, 45)), rolls_deg=rolls,
                       reference=ref, max_pen_tilt_deg=60.0, cube_up_m=0.0)
        if aim0 is not None and self._constellation_view_ok(q_prev, aim0[0], cam, clear):
            return aim0[0]
        return None

    def _plan_constellation_center_view(
        self,
        cam: np.ndarray,
        q_seed: np.ndarray,
        q_prev: np.ndarray,
        solve_ik,
        *,
        frame: str,
        clear: float,
        self_gap,
        ref: np.ndarray | None,
        dists: tuple[float, ...],
        rolls,
        heading: np.ndarray | None = None,
        q_upright: np.ndarray | None = None,
    ) -> np.ndarray | None:
        if q_upright is not None:
            q_over = self._try_over_centre_heights(
                cam, heading, q_upright, q_prev, solve_ik,
                frame=frame, clear=clear, self_gap=self_gap, heights=(0.08, 0.10, 0.06, 0.12), seed=q_upright,
            )
            if q_over is not None:
                return q_over
        for seed in ((q_seed,) if q_upright is None else (q_upright, q_seed)):
            q_hit = self._try_top_down_aim_seed(
                cam, seed, q_prev, solve_ik,
                frame=frame, clear=clear, self_gap=self_gap, ref=ref, dists=dists, rolls=rolls,
            )
            if q_hit is not None:
                return q_hit
        return None

    def _plan_constellation_same_branch_views(
        self,
        cam: np.ndarray,
        heading: np.ndarray | None,
        q_center: np.ndarray | None,
        q_prev: np.ndarray,
        solve_ik,
        *,
        frame: str,
        clear: float,
        self_gap,
        max_views: int,
    ) -> list[tuple[str, np.ndarray]]:
        views: list[tuple[str, np.ndarray]] = []
        if heading is None or q_center is None:
            return views
        for yaw_deg in (25.0, -25.0):
            if 1 + len(views) >= max_views:
                return views
            q_hit = self._try_over_centre_heights(
                cam, self._rotated_heading(heading, cam, yaw_deg), q_center, q_prev, solve_ik,
                frame=frame, clear=clear, self_gap=self_gap, heights=(0.08, 0.10, 0.06), seed=q_center,
            )
            if q_hit is not None and self._constellation_same_branch(q_hit, q_center):
                views.append((f"yaw{yaw_deg:+.0f}", q_hit))
                q_prev = q_hit
        for az in (0, 180, 90, 270):
            if 1 + len(views) >= max_views:
                return views
            toward = (math.cos(math.radians(az)), math.sin(math.radians(az)))
            lean_cam = ready._leaned(cam, toward, np.radians(12.0))
            q_hit = self._try_over_centre_heights(
                lean_cam, heading, q_center, q_prev, solve_ik,
                frame=frame, clear=clear, self_gap=self_gap, heights=(0.08, 0.10), seed=q_center,
            )
            if q_hit is not None and self._constellation_same_branch(q_hit, q_center):
                views.append((f"lean12-{az}", q_hit))
                q_prev = q_hit
        return views

    def _plan_constellation_view_targets(
        self,
        cam: np.ndarray,
        cfg: dict,
        *,
        max_views: int = 3,
    ) -> list[tuple[str, np.ndarray]]:
        """Plan narrow same-branch `over_centre` + `yaw±25 deg` views, falling back to `ins.aim`."""
        from tatbot_session import inspect as ins

        if not hasattr(self.kin, "model") or not hasattr(self.kin, "frame"):
            return []
        solve_ik = functools.partial(ready.solve_ik, iterations=100)
        clear = float(cfg.get("clearance_m", 0.015))
        guard = getattr(self.node, "guard", None)
        self_gap = None if guard is None else (lambda q: guard.self_gap(self.arm, q))
        frame = ins.camera_frame(self.arm)
        q_seed = self.io.measured()
        heading, q_upright = self._constellation_heading_seed(cam)
        ref = self._constellation_reference_seed(cam, solve_ik, q_seed)
        dists = (0.18, 0.22, 0.26)
        rolls = range(0, 360, 45)
        planned: list[tuple[str, np.ndarray]] = []
        q_prev = self.io.seed()
        q_center = self._plan_constellation_center_view(
            cam, q_seed, q_prev, solve_ik, frame=frame, clear=clear, self_gap=self_gap,
            ref=ref, dists=dists, rolls=rolls, heading=heading, q_upright=q_upright,
        )
        if q_center is not None:
            planned.append(("center", q_center))
            q_prev = q_center
        if max_views <= 1:
            return planned
        for label, q_side in self._plan_constellation_same_branch_views(
            cam, heading, q_center, q_prev, solve_ik,
            frame=frame, clear=clear, self_gap=self_gap, max_views=max_views,
        ):
            planned.append((label, q_side))
            q_prev = q_side
        for az in (0, 180, 90, 270, 45, 225, 135, 315):
            if len(planned) >= max_views:
                break
            aimed = ins.aim(self.kin, solve_ik, cam, (0.0, 0.0), q_prev, frame=frame, clearance_m=clear,
                            self_gap=self_gap, tilts_deg=(25, 30, 35, 40, 45, 50), distances_m=dists,
                            azimuths=np.radians([az]), rolls_deg=rolls,
                            reference=ref, max_pen_tilt_deg=60.0, cube_up_m=0.0)
            if aimed is not None and self._constellation_view_ok(q_prev, aimed[0], cam, clear):
                planned.append((f"tilt-{az}", aimed[0]))
                q_prev = aimed[0]
        return planned

    def _scan_constellation_views(
        self,
        cam: np.ndarray,
        ov_corners: dict[int, np.ndarray],
        allowed_ids: set[int],
        edge_sizes_m: list[float],
        default_edge_m: float,
        cfg: dict,
        ledger,
    ):
        """Run pole-safe 3-view wrist scan (`wrist_1` + optional `wrist_2`) and triangulate reference."""
        from tatbot_session.constellation import (
            infer_marker_sizes_m,
            reference_reproj_rms_px,
            triangulate_reference,
            triangulate_reference_aligned,
        )

        if not self._constellation_wrist_active():
            self._constellation_setup_rms_px = None
            sizes = infer_marker_sizes_m(ov_corners, edge_sizes_m, default_edge_m)
            return triangulate_reference(ov_corners, [], overhead_corners=ov_corners, marker_sizes_m=sizes), sizes
        cam_dev = self._ensure_constellation_camera()
        clear = float(cfg.get("clearance_m", 0.015))
        frames_n = int(cfg.get("frames", 3))
        settle_s = float(cfg.get("settle_s", 0.5))
        wrist_obs, seeds_3d = [], []
        prev_camera = getattr(self, "camera", None)
        prev_surface = getattr(self, "surface_field", None)
        self.camera, self.surface_field = cam.copy(), None
        try:
            targets = self._plan_constellation_view_targets(cam, cfg, max_views=3)
            if not targets:
                self.event(Event.KIND_PAGE,
                           "constellation setup: no reachable wrist view targets; falling back to overhead corners")
            for idx, (label, q_t) in enumerate(targets):
                self.move(lambda q=q_t: self._transit(self.io.seed(), q, 0.5 * clear), P.PHASE_TRAVEL,
                          f"constellation view {idx} ({label})", ledger)
                self.clock.sleep(settle_s)
                obs, s3d = self._capture_constellation_view(cam_dev, self.io.measured(), allowed_ids, frames_n)
                obs = [dataclasses.replace(o, pose_group=idx) if getattr(o, "pose_group", None) is None else o
                       for o in obs]
                wrist_obs.extend(obs)
                seeds_3d.extend(s3d)
            if len(targets) > 1:
                q_ret = targets[0][1]
                if self._constellation_view_ok(self.io.seed(), q_ret, cam, clear):
                    self.move(lambda q=q_ret: self._transit(self.io.seed(), q, 0.5 * clear), P.PHASE_TRAVEL,
                              "constellation view return", ledger)
                elif ledger is not None and hasattr(self, "clear_view"):
                    self.clear_view(ledger)
        finally:
            self.camera, self.surface_field = prev_camera, prev_surface
        sizes = infer_marker_sizes_m([*seeds_3d, ov_corners], edge_sizes_m, default_edge_m)
        wrist_ids = {int(m) for o in wrist_obs for m in o.corners_px}
        ov_seed = {m: c for m, c in ov_corners.items() if not wrist_ids or int(m) in wrist_ids}
        ref, self._constellation_setup_rms_px = triangulate_reference_aligned(
            seeds_3d or ov_seed or ov_corners,
            wrist_obs,
            overhead_corners=ov_corners,
            marker_sizes_m=sizes,
        )
        if self._constellation_setup_rms_px is not None and self._constellation_setup_rms_px > 2.0:
            roles = sorted({o.camera_id for o in wrist_obs})
            parts = [
                f"{r}={rms_r:.2f}px"
                for r in roles
                if (rms_r := reference_reproj_rms_px(ref, [o for o in wrist_obs if o.camera_id == r])) is not None
            ]
            if parts:
                self.event(Event.KIND_PAGE, f"constellation setup rms breakdown: {', '.join(parts)}")
        return ref, sizes

    def _constellation_size(self, program: dict | None, ref, cam: np.ndarray) -> tuple[float, float]:
        """The page's size: the program's page.size_m, else the stickers' extent about the page's origin."""
        size = ((program or {}).get("page") or {}).get("size_m") or (self.stack.get("page") or {}).get("size_m")
        if size is not None:
            return float(size[0]), float(size[1])
        page_from_base = np.linalg.inv(cam)
        pts = np.concatenate([np.asarray(c, float) for c in ref.corners_base.values()])
        xy = np.abs(pts @ page_from_base[:3, :3].T + page_from_base[:3, 3])[:, :2]
        return float(2 * xy[:, 0].max()), float(2 * xy[:, 1].max())

    def _apply_constellation_page(
        self,
        cam: np.ndarray,
        ref,
        profile: str,
        marker_sizes: dict[int, float],
        *,
        again: bool,
        ledger,
        overhead: np.ndarray | None = None,
        align: tuple[np.ndarray, np.ndarray] | None = None,
        program: dict | None = None,
    ) -> None:
        """Persist constellation setup state, page_record, and attach live tracker."""
        from tatbot_session.constellation import ConstellationTracker, page_layout

        base_frame = cam.copy() if overhead is None else np.asarray(overhead, float).copy()
        t_align = np.eye(4, dtype=float)
        if align is not None:
            t_align[:3, :3], t_align[:3, 3] = np.asarray(align[0], float), np.asarray(align[1], float)
        self.camera = cam.copy()
        self.overhead = base_frame
        self.overhead_at = self.clock.now()
        self.slid = t_align
        self._setup_slid = t_align.copy()
        self.correction = np.eye(4, dtype=float)
        self.prior_correction = np.eye(4, dtype=float)
        self._constellation_ref = ref
        self._constellation_profile = profile
        self._constellation_overhead_bias = dict(ref.overhead_bias)
        self._constellation_tracker = ConstellationTracker(ref, profile=profile)
        self._constellation_layout = page_layout(ref, cam, self._constellation_size(program, ref, cam))
        self._printed = None
        self._constellation_warp = None
        self._peel_reacquire_why = ""
        self._wrist_rots = []
        if align is not None:
            self._constellation_tracker.set_seed_pose(align[0], align[1])
        node = getattr(self, "node", None)
        head = node.head_pose(self.arm, max_age_s=5.0) if node is not None and hasattr(node, "head_pose") else None
        self._constellation_head_ref = None if head is None else (np.linalg.inv(t_align) @ np.asarray(head[0], float))
        self._setup_index = getattr(self, "_setup_index", -1) + 1
        self._hold_fit = None
        self._approach_high = bool((hasattr(self, "_curved") and self._curved()) or again)
        reproj_rms_px = getattr(self, "_constellation_setup_rms_px", None)
        self._constellation_setup_rms_px = None
        self.page_record = {
            "setup_index": self._setup_index,
            "source": "constellation",
            "profile": profile,
            "markers": ref.marker_ids(),
            "camera_at_setup": cam.tolist(),
            "overhead": base_frame.tolist(),
            **({"slid": t_align.tolist()} if align is not None else {}),
            "touches": [],
            "prior_correction": self.prior_correction.tolist(),
            "constellation": {
                "profile": profile,
                "frame": cam.tolist(),
                "overhead": base_frame.tolist(),
                **({"slid": t_align.tolist()} if align is not None else {}),
                "reference": ref.to_dict(),
                "overhead_bias": {str(k): np.asarray(v, float).tolist() for k, v in sorted(ref.overhead_bias.items())},
                "marker_ids": ref.marker_ids(),
                **({"marker_sizes_m": {str(k): float(v) for k, v in sorted(marker_sizes.items())}}
                   if marker_sizes else {}),
                **({"reproj_rms_px": round(float(reproj_rms_px), 4)} if reproj_rms_px is not None else {}),
            },
        }
        self.surface_field, self._surface_chart, self._patches = None, None, {}
        self._hold_low, self._provisional, self._start = 0.0, None, None
        cfg_h = (self.stack.get("page") or {}).get("height") or {}
        self._placing = {
            "cam": cam,
            "info": {"source": "constellation"},
            "sources": [],
            "cfg": cfg_h,
            "warn_m": float(cfg_h.get("warn_m", 0.003)),
            "prior": cam.copy(),
            "kept": None,
            "found": True,
        }
        if getattr(self, "tracker", None) is not None and hasattr(self.tracker, "set_constellation"):
            self.tracker.set_constellation(ref, profile=profile, t0=self.overhead_at)
            if align is not None and getattr(self.tracker, "constellation", None) is not None:
                self.tracker.constellation.set_seed_pose(align[0], align[1])
        rms_note = "" if reproj_rms_px is None else f", rms={reproj_rms_px:.2f}px"
        self.event(Event.KIND_PAGE, f"constellation page ready ({profile}, markers={ref.marker_ids()}{rms_note})")
        if ledger is not None:
            self.go_ready(ledger)

    def _constellation_head_anchor(self) -> np.ndarray | None:
        node = getattr(self, "node", None)
        if node is None or not hasattr(node, "head_pose"):
            return None
        res = node.head_pose(self.arm, max_age_s=5.0)
        return None if res is None else np.asarray(res[0], float)[:3, 3]

    def _try_reference_overhead_lock(
        self,
        ref,
        allowed_ids: set[int],
        edge_sizes_m: list[float],
    ) -> tuple[np.ndarray, np.ndarray] | None:
        from tatbot_session.constellation import align_reference_to_overhead

        ov_corners = self._capture_constellation_overhead(allowed_ids, edge_sizes_m)
        if not ov_corners:
            return None
        return align_reference_to_overhead(ref, ov_corners)

    def _setup_constellation_page(self, program: dict | None, touch: bool = False, ledger=None) -> None:
        """Set up a sticker-only curved or compliant page from a 3D fiducial constellation."""
        from tatbot_session.constellation import (
            ConstellationReference,
            ConstellationTracker,
            cluster_constellation_corners,
            fit_constellation_frame,
            infer_marker_sizes_m,
            page_layout,
        )

        again = bool(getattr(self, "_again", False))
        afresh = bool(getattr(self, "_afresh", False))
        self._again, self._afresh = False, False
        self._constellation_setup_rms_px = None
        cfg = self._constellation_cfg(program)
        profile = str(cfg.get("profile", "scalp_rigid"))
        live = bool(getattr(getattr(self, "node", None), "page_pose_live", False))
        if live:
            if "frame" not in cfg or "reference" not in cfg:
                raise RuntimeError("page.source constellation requires page.constellation.frame (4x4) and reference")
            cam = np.asarray(cfg["frame"], dtype=float).reshape(4, 4)
            ref = ConstellationReference.from_dict(cfg["reference"])
            self._constellation_ref = ref
            self._constellation_profile = profile
            self._constellation_tracker = ConstellationTracker(ref, profile=profile)
            self._constellation_layout = page_layout(ref, cam, self._constellation_size(program, ref, cam))
            self._printed = None   # _layout(): the stickers, read again from this set-up's layout
            self._constellation_live_setup = True
            try:
                self._setup_stencil_page(program, touch, ledger)
            finally:
                self._constellation_live_setup = False
            self.page_record.update(page_source="constellation", profile=profile, markers=ref.marker_ids())
            if getattr(self, "tracker", None) is not None:
                self.tracker.set_constellation(ref, profile=profile, t0=self.overhead_at)
            self.event(Event.KIND_PAGE, f"constellation page ready ({profile}, markers={ref.marker_ids()})")
            return

        if not again and not afresh and "frame" in cfg and "reference" in cfg:
            cam = np.asarray(cfg["frame"], dtype=float).reshape(4, 4)
            ref = ConstellationReference.from_dict(cfg["reference"])
            sizes = {int(k): float(v) for k, v in (cfg.get("marker_sizes_m") or {}).items()}
            overhead = np.asarray(cfg["overhead"], dtype=float).reshape(4, 4) if "overhead" in cfg else None
            align = None
            if overhead is not None:
                t_align = (np.asarray(cfg["slid"], dtype=float).reshape(4, 4) if "slid" in cfg
                           else cam @ np.linalg.inv(overhead))
                align = (t_align[:3, :3], t_align[:3, 3])
            self._apply_constellation_page(cam, ref, profile, sizes, again=False, ledger=ledger,
                                           overhead=overhead, align=align, program=program)
            return

        allowed_ids, edge_sizes_m, default_edge_m = self._constellation_fiducial_cfg()
        if not again and not afresh and "reference" in cfg:
            ref = ConstellationReference.from_dict(cfg["reference"])
            if (aligned := self._try_reference_overhead_lock(ref, allowed_ids, edge_sizes_m)) is not None:
                rot, trans = aligned
                base_frame = fit_constellation_frame(ref.corners_base)
                t_align = np.eye(4, dtype=float)
                t_align[:3, :3], t_align[:3, 3] = rot, trans
                cam = t_align @ base_frame
                sizes = infer_marker_sizes_m(ref.corners_base, edge_sizes_m, default_edge_m)
                self._apply_constellation_page(
                    cam, ref, profile, sizes, again=False, ledger=ledger, overhead=base_frame, align=(rot, trans),
                    program=program,
                )
                return

        if ledger is not None and hasattr(self, "io") and hasattr(self, "kin"):
            self.clear_view(ledger)
        setup_since = self.clock.now() if hasattr(self, "clock") else None
        ov_corners = self._capture_constellation_overhead(allowed_ids, edge_sizes_m, since=setup_since, pool_s=1.2)
        if not ov_corners:
            raise RuntimeError("constellation setup: no overhead constellation stickers detected")
        anchor = self._constellation_head_anchor()
        clustered = cluster_constellation_corners(ov_corners, anchor_point=anchor)
        cam = fit_constellation_frame(clustered)
        ref, sizes = self._scan_constellation_views(cam, clustered, allowed_ids, edge_sizes_m,
                                                    default_edge_m, cfg, ledger)
        cam = fit_constellation_frame(cluster_constellation_corners(ref.corners_base, anchor_point=anchor))
        self._apply_constellation_page(cam, ref, profile, sizes, again=again, ledger=ledger, program=program)

    def _relock_constellation_priors(self) -> list:
        node = getattr(self, "node", None)
        head_ref = getattr(self, "_constellation_head_ref", None)
        if node is None or not hasattr(node, "head_prior") or head_ref is None:
            return []
        prior = node.head_prior(self.arm, head_ref)
        return [prior] if prior.valid else []

    def _relock_wrist_confirm(self, pred_cam: np.ndarray, allowed_ids: set[int], cfg: dict, ledger) -> list | None:
        """Capture 1 quick wrist confirmation frame over `pred_cam`; None if view is unreachable."""
        if not self._constellation_wrist_active():
            return []
        prev_camera = getattr(self, "camera", None)
        prev_surface = getattr(self, "surface_field", None)
        self.camera, self.surface_field = pred_cam.copy(), None
        try:
            targets = self._plan_constellation_view_targets(pred_cam, cfg, max_views=1)
            if not targets:
                self.event(Event.KIND_PAGE, "constellation fast re-lock: no reachable wrist confirmation view")
                return None
            cam_dev = self._ensure_constellation_camera()
            clear = float(cfg.get("clearance_m", 0.015))
            self.move(lambda q=targets[0][1]: self._transit(self.io.seed(), q, 0.5 * clear),
                      P.PHASE_TRAVEL, "constellation fast re-lock confirm", ledger)
            self.clock.sleep(float(cfg.get("settle_s", 0.5)))
            obs, _ = self._capture_constellation_view(cam_dev, self.io.measured(), allowed_ids,
                                                      int(cfg.get("frames", 2)))
            return obs
        finally:
            self.camera, self.surface_field = prev_camera, prev_surface

    def _relock_quality_ok(self, warp, wrist_obs: list, ref, tracker, cfg: dict) -> bool:
        if not warp.locked or warp.peel_flags:
            return False
        if wrist_obs:
            confirmed = {int(m) for o in wrist_obs for m in o.corners_px if int(m) in ref.corners_base}
            max_rms = float(cfg.get("relock_max_rms_px", 5.0))
            if not confirmed or warp.reproj_rms_px is None or warp.reproj_rms_px > max_rms:
                return False
        return True

    def _recheck_seen_excluded(self, tracker, warp, seen_prev: list[int], wrist_obs: list, ov_obs, priors: list, cfg: dict):
        """Keep observed previously excluded markers excluded unless re-inclusion fits cleanly (z<=2, |noff|<=1.5mm)."""
        obs_ids = {int(m) for m in ov_obs.corners_base} | {int(m) for o in wrist_obs for m in o.corners_px}
        if not seen_prev or len((obs_ids & set(tracker.active_marker_ids())) - set(seen_prev)) < 2:
            return warp
        prev_excl = set(tracker._excluded)
        prev_state = (tracker._last_rot.copy(), tracker._last_trans.copy(), tracker._prev_rot.copy())
        tracker.exclude_markers(seen_prev)
        sub_warp = tracker.update(wrist=wrist_obs, overhead=ov_obs, priors=priors)
        if not self._relock_quality_ok(sub_warp, wrist_obs, tracker.reference, tracker, cfg):
            tracker._excluded = prev_excl
            tracker._rebuild_marker_index()
            tracker._last_rot, tracker._last_trans, tracker._prev_rot = prev_state
            return warp
        still_bad = [
            m for m in seen_prev
            for z_m, noff_m in (tracker.marker_relock_residual(m, sub_warp, wrist_obs, ov_obs, priors),)
            if z_m > 2.0 or (noff_m is not None and abs(noff_m) > 0.0015)
        ]
        if len(still_bad) == len(seen_prev):
            return sub_warp
        tracker._excluded = prev_excl | set(still_bad)
        tracker._rebuild_marker_index()
        tracker._last_rot, tracker._last_trans, tracker._prev_rot = prev_state
        return tracker.update(wrist=wrist_obs, overhead=ov_obs, priors=priors) if still_bad else warp

    def _relock_solve_constellation(self, ref, ov_corners, wrist_obs: list, rot_seed, trans_seed, profile: str, cfg: dict):
        from tatbot_session.constellation import ConstellationTracker, OverheadObservation

        ov_obs = OverheadObservation(ov_corners)
        priors = self._relock_constellation_priors()
        tracker = ConstellationTracker(ref, profile=profile)
        tracker.set_seed_pose(rot_seed, trans_seed)
        warp = tracker.update(wrist=wrist_obs, overhead=ov_obs, priors=priors)
        if warp.locked and warp.peel_flags:
            clean_warp, peel_why = self._evaluate_constellation_peel(
                tracker, warp, wrist=wrist_obs, overhead=ov_obs, priors=priors, commit=False,
            )
            if clean_warp is None:
                self.event(Event.KIND_PAGE, f"constellation fast re-lock rejected: {peel_why}")
                return None, None
            warp = clean_warp
        if not self._relock_quality_ok(warp, wrist_obs, ref, tracker, cfg):
            return None, None
        obs_ids = {int(m) for m in ov_corners} | {int(m) for o in wrist_obs for m in o.corners_px}
        prev_excl = [int(m) for m in (self.page_record.get("excluded_markers") or ()) if int(m) in ref.corners_base]
        unseen_prev = [m for m in prev_excl if m not in obs_ids]
        if unseen_prev and len(set(tracker.active_marker_ids()) - set(unseen_prev)) >= 2:
            tracker.exclude_markers(unseen_prev)
            warp = tracker.update(wrist=wrist_obs, overhead=ov_obs, priors=priors)
            if not self._relock_quality_ok(warp, wrist_obs, ref, tracker, cfg):
                return None, None
        seen_prev = [m for m in prev_excl if m in obs_ids and m not in tracker._excluded]
        warp = self._recheck_seen_excluded(tracker, warp, seen_prev, wrist_obs, ov_obs, priors, cfg)
        if not self._relock_quality_ok(warp, wrist_obs, ref, tracker, cfg):
            return None, None
        return tracker, warp

    @staticmethod
    def _shift_hold_fit(hold_fit, step_rel: np.ndarray):
        if not (isinstance(hold_fit, tuple) and len(hold_fit) == 2):
            return hold_fit
        rot, trans = step_rel[:3, :3], step_rel[:3, 3]
        base_hf, holds_hf = hold_fit
        shifted = []
        for h in holds_hf:
            entry = dict(h)
            for key in ("point", "tip"):
                if entry.get(key) is not None:
                    entry[key] = rot @ np.asarray(entry[key], float) + trans
            if entry.get("patch") is not None:
                entry["patch"] = np.asarray(entry["patch"], float) @ rot.T + trans
            shifted.append(entry)
        return step_rel @ np.asarray(base_hf, float), shifted

    def _shift_constellation_holds(self, step_rel: np.ndarray) -> None:
        """Carry Setup 0 hold/touch geometry into a fast re-locked frame and drop stale transient hover skin caches."""
        self._hop_from = None
        self._skins, self._ride, self._ridden = [], ("", 0.0), None
        if np.allclose(step_rel, np.eye(4, dtype=float), atol=1e-9):
            return
        rot, trans = step_rel[:3, :3], step_rel[:3, 3]
        patches = getattr(self, "_patches", None)
        if isinstance(patches, dict):
            self._patches = {k: np.asarray(v, float) @ rot.T + trans for k, v in patches.items()}
        self._hold_fit = self._shift_hold_fit(getattr(self, "_hold_fit", None), step_rel)
        rec = getattr(self, "page_record", None)
        if not isinstance(rec, dict):
            return
        for touch in rec.get("touches") or ():
            if touch.get("contact") is not None:
                touch["contact"] = (rot @ np.asarray(touch["contact"], float) + trans).tolist()
        for read in rec.get("gauge") or ():
            if read.get("point") is not None:
                read["point"] = (rot @ np.asarray(read["point"], float) + trans).tolist()
            if read.get("tcp") is not None:
                read["tcp"] = (step_rel @ np.asarray(read["tcp"], float)).tolist()
            if read.get("normal") is not None:
                read["normal"] = (rot @ np.asarray(read["normal"], float)).tolist()

    def _relock_used_frame(self) -> np.ndarray:
        if hasattr(self, "used"):
            return self.used()
        trim = (((getattr(self, "stack", None) or {}).get("page") or {}).get("trim") or {}).get(
            getattr(self, "arm", "xarm"), [0.0, 0.0],
        )
        return geometry.page_used(self.camera, self.correction, trim)

    def _commit_fast_relock(self, tracker, warp, base_ref: np.ndarray, t_warp: np.ndarray, ledger) -> None:
        self._constellation_tracker = tracker
        self._constellation_warp = warp
        self._peel_reacquire_why = ""
        self._wrist_rots = []
        self._approach_high = bool(hasattr(self, "_curved") and self._curved())
        self._setup_index = getattr(self, "_setup_index", -1) + 1
        if warp.excluded_markers:
            self.page_record["excluded_markers"] = list(warp.excluded_markers)
        else:
            self.page_record.pop("excluded_markers", None)
        used_now = self._relock_used_frame()
        if getattr(self, "placed", None) is not None and hasattr(self, "_place"):
            self.placed = self._place(used_now)
        self.page_record.update({
            "setup_index": self._setup_index,
            "camera_at_setup": self.camera.tolist(),
            "slid": t_warp.tolist(),
            "correction": self.correction.tolist(),
            "prior_correction": self.prior_correction.tolist(),
            "used": used_now.tolist(),
        })
        if "touched" in self.page_record:
            self.page_record["touched"] = (self.camera @ self.correction).tolist()
        if isinstance(self.page_record.get("surface"), dict):
            self.page_record["surface"]["base_from_page"] = used_now.tolist()
        if getattr(self, "pen", None) is not None and dataclasses.is_dataclass(self.pen):
            self.page_record["pen"] = dataclasses.asdict(self.pen)
        if isinstance(self.page_record.get("constellation"), dict):
            self.page_record["constellation"].update({
                "frame": self.camera.tolist(), "overhead": base_ref.tolist(), "slid": t_warp.tolist(),
            })
        if ledger is not None:
            aborted = getattr(self, "_aborted_pages", ())
            ledger.append("page", self.arm, page=self.page_record, workspace=self.workspace(), preceding=aborted)
            if isinstance(aborted, list):
                aborted.clear()
            self.go_ready(ledger)
        self.event(Event.KIND_PAGE, f"constellation fast re-lock succeeded (rms={warp.reproj_rms_px})")

    def _try_fast_relock_constellation(self, program: dict | None, ledger) -> bool:
        """Attempt fast Kabsch SE(3) + 1-view wrist-confirmed re-lock of `self._constellation_ref`."""
        from tatbot_session.constellation import align_reference_to_overhead, fit_constellation_frame

        ref = getattr(self, "_constellation_ref", None)
        if ref is None:
            return False
        cfg = self._constellation_cfg(program)
        allowed_ids, edge_sizes_m, _ = self._constellation_fiducial_cfg()
        ov_corners = self._capture_constellation_overhead(allowed_ids, edge_sizes_m,
                                                          since=self.clock.now(), timeout_s=2.0)
        aligned = align_reference_to_overhead(ref, ov_corners) if ov_corners else None
        if aligned is None:
            return False
        rot_seed, trans_seed = aligned
        t_seed = np.eye(4, dtype=float)
        t_seed[:3, :3], t_seed[:3, 3] = rot_seed, trans_seed
        base_ref = self.overhead if self.overhead is not None else fit_constellation_frame(ref.corners_base)
        wrist_obs = self._relock_wrist_confirm(t_seed @ base_ref, set(ref.marker_ids()), cfg, ledger)
        if wrist_obs is None or (self._constellation_wrist_active() and not wrist_obs):
            return False
        profile = getattr(self, "_constellation_profile", None) or str(cfg.get("profile", "scalp_rigid"))
        tracker, warp = self._relock_solve_constellation(ref, ov_corners, wrist_obs, rot_seed, trans_seed, profile, cfg)
        if tracker is None:
            return False
        t_warp = np.eye(4, dtype=float)
        t_warp[:3, :3], t_warp[:3, 3] = warp.rot, warp.trans
        old_slid_raw = getattr(self, "slid", None)
        old_slid = np.eye(4, dtype=float) if old_slid_raw is None else np.asarray(old_slid_raw, float)
        old_camera = getattr(self, "camera", None)
        old_corr = np.asarray(getattr(self, "correction", np.eye(4, dtype=float)), float)
        preserved_corr = (
            np.linalg.inv(base_ref) @ np.linalg.inv(old_slid) @ np.asarray(old_camera, float) @ old_corr
            if old_camera is not None else np.eye(4, dtype=float)
        )
        self.slid = t_warp
        self._setup_slid = t_warp.copy()
        self.camera = t_warp @ base_ref
        self.overhead_at = self.clock.now()
        self.correction = preserved_corr
        self.prior_correction = preserved_corr.copy()
        self._shift_constellation_holds(t_warp @ np.linalg.inv(old_slid))
        if isinstance(getattr(self, "_placing", None), dict):
            self._placing["cam"] = self.camera.copy()
            self._placing["prior"] = self.camera @ self.correction
        self._commit_fast_relock(tracker, warp, base_ref, t_warp, ledger)
        return True

    def _sync_constellation_exclude(self, marker_ids) -> None:
        for trk in (getattr(self, "_constellation_tracker", None),
                    getattr(getattr(self, "tracker", None), "constellation", None)):
            if trk is not None and hasattr(trk, "exclude_markers"):
                trk.exclude_markers(marker_ids)

    def _take_peel_stop(self) -> str | None:
        why = getattr(self, "_peel_reacquire_why", "")
        if not why:
            return None
        self._peel_reacquire_why = ""
        return why

    @staticmethod
    def _constellation_clean_obs_ids(tracker, wrist, overhead, active: set[int], peel_flags: dict) -> list[int]:
        obs_ids = {int(m) for o in (wrist or ()) for m in o.corners_px if int(m) in active}
        if overhead is not None:
            obs_ids.update(int(m) for m in overhead.corners_base
                           if int(m) in active and m in tracker.reference.overhead_bias)
        pool = obs_ids if obs_ids else active
        return sorted(pool - set(peel_flags))

    @staticmethod
    def _constellation_clean_obs_count(tracker, wrist, overhead, active: set[int], peel_flags: dict) -> int:
        return len(_PageMixin._constellation_clean_obs_ids(tracker, wrist, overhead, active, peel_flags))

    @staticmethod
    def _two_marker_tilt_why(tracker, clean_warp, clean_ref: list[int], pre_rot, full_rot, sigma_w: float) -> str:
        if pre_rot is None:
            return ""
        from tatbot_session.constellation import fit_constellation_frame

        m_a, m_b = clean_ref
        c_a = tracker.reference.corners_base[m_a].mean(axis=0)
        c_b = tracker.reference.corners_base[m_b].mean(axis=0)
        n_ref = fit_constellation_frame(tracker.reference.corners_base)[:3, 2]
        n_clean = clean_warp.rot @ n_ref
        oop_rad = math.acos(float(np.clip(np.dot(n_clean, pre_rot @ n_ref), -1.0, 1.0)))
        baseline = max(float(np.linalg.norm(c_a - c_b)), 1e-3)
        tilt_tol = max(0.055, 1.25 * sigma_w / baseline)
        if oop_rad <= tilt_tol:
            return ""
        if full_rot is not None:
            oop_full = math.acos(float(np.clip(np.dot(n_clean, full_rot @ n_ref), -1.0, 1.0)))
            if oop_full <= max(tilt_tol, 0.105):
                return ""
        return (f"remaining 2-marker out-of-plane tilt {math.degrees(oop_rad):.2f}deg > "
                f"{math.degrees(tilt_tol):.2f}deg (likely multi-marker outward peel)")

    @staticmethod
    def _excluded_marker_inward_why(tracker, clean_warp, peeled_id: int,
                                    *, wrist=None, overhead=None) -> str:
        """Reject single-marker exclusion when the excluded marker sits inward of the remaining subset."""
        if not hasattr(tracker, "marker_normal_offset_for_warp"):
            return ""
        sigma_w = float(getattr(tracker.profile, "sigma_warp_m", 0.0))
        noff = tracker.marker_normal_offset_for_warp(peeled_id, clean_warp, wrist or [], overhead)
        inward_tol = max(1.5 * sigma_w, 0.0020)
        if noff is not None and noff < -inward_tol:
            return f"excluded marker {peeled_id} sits {noff * 1e3:+.2f}mm inward (likely multi-marker outward peel)"
        return ""

    @staticmethod
    def _verify_two_marker_clean_subset(tracker, clean_warp, clean_ref: list[int], peeled_id: int,
                                        *, wrist=None, overhead=None, pre_rot=None, full_rot=None) -> str:
        """Verify remaining 2 markers against reference + outward peel normal before allowing n=3 exclusion."""
        if wrist and clean_warp.reproj_rms_px is not None:
            max_rms = max(4.0 * max((float(o.sigma_px) for o in wrist), default=0.8), 3.5)
            if clean_warp.reproj_rms_px > max_rms:
                return f"remaining 2-marker reprojection RMS {clean_warp.reproj_rms_px:.2f}px > {max_rms:.2f}px"
        sigma_w = float(getattr(tracker.profile, "sigma_warp_m", 0.0))
        if sigma_w > 1e-6 and clean_warp.warps_m:
            max_w = max(float(np.linalg.norm(v)) for v in clean_warp.warps_m.values())
            w_tol = max(2.5 * sigma_w, 0.0020)
            if max_w > w_tol:
                return f"remaining 2-marker warp {max_w * 1e3:.2f}mm > {w_tol * 1e3:.2f}mm"
        m_a, m_b = clean_ref
        bias = getattr(tracker.reference, "overhead_bias", {})
        if overhead is not None and m_a in overhead.corners_base and m_b in overhead.corners_base and m_a in bias and m_b in bias:
            p_a = np.asarray(overhead.corners_base[m_a], float).mean(axis=0) - np.asarray(bias[m_a], float).mean(axis=0)
            p_b = np.asarray(overhead.corners_base[m_b], float).mean(axis=0) - np.asarray(bias[m_b], float).mean(axis=0)
            d_obs = float(np.linalg.norm(p_a - p_b))
            d_ref = float(np.linalg.norm(
                tracker.reference.corners_base[m_a].mean(axis=0) - tracker.reference.corners_base[m_b].mean(axis=0)
            ))
            dist_tol = max(3.5 * float(getattr(overhead, "sigma_m", 0.0012)), 2.5 * sigma_w, 0.0030)
            if abs(d_obs - d_ref) > dist_tol:
                return f"remaining 2-marker spacing mismatch {abs(d_obs - d_ref) * 1e3:.2f}mm > {dist_tol * 1e3:.2f}mm"
        inward_why = _PageMixin._excluded_marker_inward_why(
            tracker, clean_warp, peeled_id, wrist=wrist, overhead=overhead,
        )
        if inward_why:
            return inward_why
        return _PageMixin._two_marker_tilt_why(tracker, clean_warp, clean_ref, pre_rot, full_rot, sigma_w)

    @staticmethod
    def _verify_peel_clean_subset(tracker, clean_warp, clean_obs_ids: list[int], peeled_id: int,
                                  *, wrist=None, overhead=None, pre_rot=None, full_rot=None) -> str:
        if not clean_warp.locked or clean_warp.peel_flags:
            return f"locked={clean_warp.locked}, peel_flags={clean_warp.peel_flags}"
        if len(clean_obs_ids) == 2:
            return _PageMixin._verify_two_marker_clean_subset(
                tracker, clean_warp, clean_obs_ids, peeled_id, wrist=wrist, overhead=overhead,
                pre_rot=pre_rot, full_rot=full_rot,
            )
        return _PageMixin._excluded_marker_inward_why(
            tracker, clean_warp, peeled_id, wrist=wrist, overhead=overhead,
        )

    def _evaluate_constellation_peel(self, tracker, warp, *, wrist=None, overhead=None, priors=None, op_id: str = "",
                                     commit: bool = True):
        """Isolate a single peeled sticker when >= 2 clean reference & observed markers remain under extreme gate."""
        if not warp.peel_flags:
            return warp, ""
        max_z = max(float(v) for v in warp.peel_flags.values())
        extreme_gate = float(getattr(tracker.profile, "peel_extreme_sigma_gate",
                                     6.0 * tracker.profile.peel_sigma_gate))
        active = set(tracker.active_marker_ids() if hasattr(tracker, "active_marker_ids")
                     else tracker.reference.marker_ids())
        clean_ref = sorted(active - set(warp.peel_flags))
        clean_obs_ids = self._constellation_clean_obs_ids(tracker, wrist, overhead, active, warp.peel_flags)
        clean_obs = len(clean_obs_ids)
        if len(warp.peel_flags) != 1 or len(clean_ref) < 2 or clean_obs < 2 or max_z > extreme_gate:
            return None, (f"constellation sticker peel gate ({dict(warp.peel_flags)}, "
                          f"clean_ref={len(clean_ref)}, clean_obs={clean_obs}, max_z={max_z:.2f}/{extreme_gate:.1f})")
        peeled_id = next(iter(warp.peel_flags))
        prev_excluded = set(getattr(tracker, "_excluded", ()))
        prev_rot = tracker._last_rot.copy() if hasattr(tracker, "_last_rot") else None
        prev_trans = tracker._last_trans.copy() if hasattr(tracker, "_last_trans") else None
        pre_update_rot = tracker._prev_rot.copy() if hasattr(tracker, "_prev_rot") else None
        prior_rot = next((p.rot for p in (priors or ())
                          if getattr(p, "valid", False) and getattr(p, "sigma_rot_rad", 0.0) > 0), None)
        tracker.exclude_markers([peeled_id])
        clean_warp = tracker.update(wrist=wrist, overhead=overhead, priors=priors)
        detail = self._verify_peel_clean_subset(
            tracker, clean_warp, clean_obs_ids, peeled_id, wrist=wrist, overhead=overhead,
            pre_rot=(prior_rot if prior_rot is not None else pre_update_rot), full_rot=warp.rot,
        )
        if detail:
            if hasattr(tracker, "_excluded"):
                tracker._excluded = prev_excluded
                tracker._rebuild_marker_index()
            if prev_rot is not None:
                tracker._last_rot = prev_rot
            if prev_trans is not None:
                tracker._last_trans = prev_trans
            if pre_update_rot is not None:
                tracker._prev_rot = pre_update_rot
            return None, f"constellation peel re-solve failed after excluding {peeled_id} ({detail})"
        if commit:
            self._sync_constellation_exclude([peeled_id])
            if isinstance(getattr(self, "page_record", None), dict):
                self.page_record["excluded_markers"] = sorted(
                    set(self.page_record.get("excluded_markers") or ()) | {peeled_id}
                )
            self.event(Event.KIND_PAGE, f"constellation sticker peel: excluded marker {peeled_id} (z={max_z:.2f}); "
                       f"{len(clean_ref)} clean markers remain", op_id)
        return clean_warp, ""

    def update_constellation(self, t: float, *, wrist=None, overhead=None, priors=None,
                             program=None, ledger=None, op_id: str = ""):
        """Update live constellation pose and enforce the peel-gate safety policy."""
        tracker = getattr(self, "_constellation_tracker", None)
        if tracker is None:
            return None
        warp = tracker.update(wrist=wrist, overhead=overhead, priors=priors)
        if not warp.locked:
            return warp
        if not hasattr(self, "_evaluate_constellation_peel"):
            if warp.peel_flags:
                self.event(Event.KIND_PAGE, f"constellation sticker peel alert: {warp.peel_flags}")
            t_warp = warp.se3
            self.slid = t_warp
            self.camera = t_warp @ self.overhead
            return warp
        if warp.peel_flags:
            clean_warp, peel_why = self._evaluate_constellation_peel(
                tracker, warp, wrist=wrist, overhead=overhead, priors=priors, op_id=op_id,
            )
            if clean_warp is None:
                self._peel_reacquire_why = peel_why
                self.event(Event.KIND_PAGE, f"constellation peel stop: {peel_why}", op_id)
                if program is not None and ledger is not None:
                    self._afresh = True
                    self._reacquire_move(program, ledger, peel_why, op_id)
                return warp
            warp = clean_warp
        self._constellation_warp = warp
        trk = getattr(self, "tracker", None)
        fused = trk is not None and (getattr(trk, "tracker_modes", None) or {}).get("constellation") == "fused"
        if not fused:
            t_warp = warp.se3
            self.slid = t_warp
            self.camera = t_warp @ self.overhead
        return warp

    def setup_page(self, program: dict | None, touch: bool, ledger=None) -> None:
        self._heading_deg = (program or {}).get("page", {}).get("heading_deg")
        self.snag_guard(False)
        if _page_by_constellation(self.stack, program):
            self._setup_constellation_page(program, touch, ledger)
            return
        self._constellation_layout = None
        self._setup_stencil_page(program, touch, ledger)

    def _setup_stencil_page(self, program: dict | None, touch: bool, ledger=None) -> None:
        (again, self._again), (afresh, self._afresh) = (self._again, False), (self._afresh, False)
        afresh = afresh or self._curved()   # a curved page: every page from fresh tracking (_goal_page)
        self._carried_yaw, self._over_skin, self._located_heading = None, [], None
        self._retracked, self._carry_unread, self._carry_located = None, False, False
        self._page_fresh()
        kept = self._kept_page() if again and not afresh else None   # after a move in a set-up, none (_set_up)
        if afresh:   # no page an earlier set-up or run placed: holds that read nothing leave this one's (_placed_moved)
            self.placed = None
        fixed = self.stack["page"]["source"] == "fixed"   # afresh: only the overhead's fresh page places it
        last = None if kept is not None or fixed or afresh else self._last_page(again)
        self._approach_high = afresh
        try:
            found = self._wait_page(ledger, clear=again and kept is None and not fixed, last=last,
                                    after_retract=again and afresh)
        except RuntimeError as blind:
            if not afresh or fixed or isinstance(blind, SheetsInView):
                raise
            raise RuntimeError(f"{blind}: a page set up afresh (after a move, or any curved page) is "
                               "placed by the overhead's fresh page alone, never an older page the skin may have "
                               "left: the run stops; give the overhead a clear view of the print, then draw again"
                               ) from blind
        cam, info = found or self._blind_prior(last, again)
        self._name_the_sheet(cam, info)
        self.camera, self.overhead = cam, cam if found else np.asarray(last.get("overhead") or last["camera_at_setup"])
        self._marks_seen = [] if kept is not None else [m for _, m in self.node.measured_marks(
            self.clock.now() - float(self.stack["page"].get("max_lost_s", 5.0)))]
        cam = self.camera = self._level_start(cam, found, kept)
        self.overhead_at, self.slid = self.clock.now(), np.eye(4)
        self._setup_slid = np.eye(4)
        self._watch_from(program)
        if found is None:   # the last page, raised, is the prior: no correction from an overhead pose
            self.correction = self.prior_correction = np.eye(4)
        if kept is not None:   # the holds stand on it: its height and normal are the last holds', and from here on
            # it is the page in use, the old field on it: the locate's clearance and its corners are judged on it
            self.camera, self.correction, self.prior_correction = kept, np.eye(4), np.eye(4)
            cam = kept
        elif self._curved():   # placed afresh: the last setup's height, tilt and field are another skin's
            self._level_prior()
        cfg = self.stack["page"].get("height") or {}
        warn_m = float(cfg.get("warn_m", 0.002))
        sources = [("overhead", 0.0, float(cfg.get("overhead_sigma_m", 0.002)))]
        depth = (info.get("locate") or {}).get("depth")
        if depth is not None:
            sources.append(("wrist depth", float(depth["offset_m"]), float(depth["sigma_m"])))
        carried = self._page_prior(cam, info, sources, warn_m, carry=not again)
        if kept is not None:
            self.prior_correction = np.eye(4)
        self.correction = self.prior_correction
        self._setup_index += 1
        self._hold_fit = None
        self.page_record = {"setup_index": self._setup_index, "camera_at_setup": cam.tolist(),
                            "overhead": self.overhead.tolist(), **info, "touches": [], "prior_correction": self.prior_correction.tolist(), "carried": carried}
        self.surface_field, self._surface_chart, self._patches = None, None, {}
        self._hold_low, self._provisional, self._start = 0.0, None, None
        self.go_ready(ledger)
        self._turn_carried()
        contacts, prior = [], cam @ self.prior_correction   # the page the gauge holds are made on
        if touch and not self._curved():   # a curved page's holds are its strokes' own (_stroke_hold)
            contacts = self.page_touches(self._touch_layout(program), ledger,
                                         known=(carried or {}).get("offset_m") is not None or kept is not None)
            self._setup_watch()
        self._placing = {"cam": cam, "info": info, "sources": sources, "cfg": cfg, "warn_m": warn_m, "prior": prior,
                         "kept": kept, "found": found}
        self._place_by_holds(program, ledger, contacts)

    def _place_by_holds(self, program: dict | None, ledger, contacts: list) -> None:
        """The page placed on the gauge holds made so far (the set-up's, or each stroke's own: _stroke_hold) and on the
        set-up's overhead page and locate (_placing): its plane through them, its place on the print by them
        (_hold_page), its field fitted to their skin, and the watch's reference where they read the sheet."""
        a = self._placing
        cam, kept, found = a["cam"], a["kept"], a["found"]
        overhead = self._steady_overhead()
        measured = {}
        n, o = cam[:3, 2], cam[:3, 3]
        normal, d = self._page_plane(contacts, cam, a["sources"], a["cfg"], a["warn_m"], measured)
        self._compare_planes(contacts, n, o, measured)
        placement = self._hold_page(geometry.touched_page(cam, normal, d), a["prior"], keep_prior=kept is not None)
        placed_at = self.clock.now()
        if found is None and not (placement.votes or {}).get("used"):
            raise RuntimeError(f"the overhead reads no print and the gauge holds did not place the page on it "
                               f"({self._holds_read(placement.votes)}): not drawn; give the cameras a print they can "
                               "read (a darker transfer, more light, the overhead's view clear), then draw again")
        correction = np.linalg.inv(cam) @ placement.page
        base = self.used(correction)
        fit = self._fit_surface(program, base)
        # The watch measures rise, marker reach and followed motion in the proposed frame.
        try:
            self._setup_watch(page=base)
        except SheetMoved as moved:
            self.page_record["refused_surface"] = {"reason": str(moved), "base_from_page": base.tolist(),
                                                   "holds": placement.votes, "report": fit.report if fit else None}
            self.placed = None
            raise
        if fit is not None and self.run_dir is not None:
            fit.save_patches(self.run_dir)
        self.page_record.pop("refused_surface", None)
        if overhead is not None:
            self.overhead = overhead
            measured["overhead"] = overhead.tolist()
        self.page_record.update(measured)
        placement.install(self)
        self.correction = self.prior_correction = correction
        self.page_record.update(plane=[*normal.tolist(), d], touched=placement.page.tolist(),
                                correction=correction.tolist(), used=base.tolist())
        self._install_surface(fit)
        self._mark_reference(self.overhead_at, self._placed_at(placed_at))   # the sheet the holds placed it on
        if kept is None and found:   # a kept page's height is the holds', not the overhead's: the next run's start stays
            self._carry_paper(cam, a["info"])   # the first's; a page the wrist placed has no overhead pose to carry it by
        self._reference_writing_height(program)

    # A curved page's set-up makes no gauge holds (the owner, 2026-11-19: "no holds in the set-up, one hold at each
    # stroke's start just before it descends"; the set-up's holds were deleted 2026-11-19): a stroke whose start lies
    # past HOLD_SHARE_M of every hold made since the last move gets one there (_gauge_point: stand high, step to the
    # skin, its frames' agreement), before its hover; the page and its field are placed again on the holds so far
    # (_place_by_holds), and the hold read into the tracker. A stroke whose start no hold reads goes down nowhere: the
    # goal ends. A move read while it holds stops it (_reacquire: the page set up afresh where the sheet lies once it is
    # still), and it holds there on the new page; a hover after any set-up holds first (_rehover).
    # Every set-up failure of 2026-11-18 came from the set-up's holds and a move during them; each stroke's hover read
    # the skin within ~0.3 mm of their field.
    # On an unplaced page, _far_hold scans every XY vertex from the current stroke op onward. If the farthest is
    # more than FAR_HOLD_M from the (possibly resumed) start, it is held first. The start gets its own hold. One hold's
    # skin cannot tell the wrist camera's tilt from the skin's own slope (curved.fit fits it from two or more): every
    # field of two or more holds on the medium print found it at 10-35 mrad, and a one-hold field stood 1.5-1.8 mm under
    # the skin 10-15 mm away, its readings' maps decoded 2-5 markers and the strokes on it drew 1.2-2.6 mm off (ros-draw
    # run 1451); that run's and run 1656's pages of two and three holds drew 0.1-0.4 mm. A later stroke can share
    # the far hold if its start is within HOLD_SHARE_M. Round a 33 mm bottle the mini triskele's starts lay under 20 mm apart while its strokes ran 41 mm, one hold's field turned 50 deg 12 mm out and
    # s0003 stopped 44.6 mm along it on a 5.4 deg tilt off the field; the next set-up's read 28 deg (ros-draw 94a5,
    # 2026-11-22).
    HOLD_SHARE_M = 0.020
    FAR_HOLD_M = 0.008

    def _stroke_hold(self, program: dict, op: dict, from_arc: float, ledger) -> None:
        """One hold at op's start before it descends (above), unless one since the last move stands within
        HOLD_SHARE_M of it or op goes on pen-down from its chain; on a page no hold has placed since the last move, one
        across the design first (_far_hold)."""
        from tatbot_motion import timelaw

        if not self._hold_due(op, from_arc):
            return
        start = timelaw.trim_polyline(geometry.stroke_points(op), from_arc)[0]
        self.stop_preplan()
        self.machine_off()
        for _ in range(self.SETUP_MOVES):
            since, extras = self.clock.utc(), self._initial_holds(program, op, start)   # afresh after a move's set-up
            try:
                reads = [self._hold_once(self._next_touch(), xy, ledger) for xy in [*extras, start]]
                if not reads[-1]:
                    raise RuntimeError(f"{op['id']}'s hold read no skin at its start: not drawn there; "
                                       + (f"{self._gauge_why}; " if self._gauge_why else "")
                                       + "give the wrist camera a clear view of the skin, then draw again")
                self._place_by_holds(program, ledger,
                                     [np.asarray(t["contact"], float) for t in self.page_record["touches"]])
                break
            except SheetMoved as moved:
                hold_record.aborted(self, moved, op["id"])
                self._reacquire(program, ledger, f"the sheet moved at {op['id']}'s hold: {moved}", op["id"])
        else:
            raise RuntimeError(f"the sheet moved at each of {self.SETUP_MOVES} holds at {op['id']}'s start: not drawn")
        self._held_for = op["id"]   # its hover reads where the hold stands (_measure_over)
        if self.tracker is not None:
            self.tracker.seed(since, self._lone_holds)
        ledger.append("page", self.arm, op["id"], page=self.page_record, workspace=self.workspace())
        across = self._describe_initial_holds(extras)
        self.event(Event.KIND_PAGE, f"{op['id']}: its hold at its start (none within {self.HOLD_SHARE_M * 1e3:.0f} mm "
                   f"since the last move){across}; the page placed on {len(self.page_record['touches'])} holds", op["id"])

    def _hold_due(self, op: dict, from_arc: float) -> bool:
        """Whether op gets a hold of its own before it goes down (_stroke_hold): a curved page's stroke that lowers
        the pen, its start past HOLD_SHARE_M of every hold made since the last move."""
        from tatbot_motion import timelaw

        if not self._curved() or self._joins(op, from_arc):
            return False
        start = timelaw.trim_polyline(geometry.stroke_points(op), from_arc)[0]
        return not any(np.linalg.norm(start - np.asarray(t["xy"], float)) <= self.HOLD_SHARE_M
                       for t in self.page_record.get("touches", []))

    def _next_touch(self) -> int:
        return 1 + max((r["touch"] for r in self.page_record.get("gauge", [])), default=-1)

    def _far_hold(self, program: dict, op: dict, start) -> np.ndarray | None:
        """On a page no hold has placed since the last move, the point of a stroke from op on farthest from `start`, when
        past FAR_HOLD_M of it (held first, above); None on a placed page or with no such stroke."""
        points = self._remaining_stroke_points(program, op)
        if points is None:
            return None
        far = points[int(np.argmax(np.linalg.norm(points - start, axis=1)))]
        return far if np.linalg.norm(far - start) > self.FAR_HOLD_M else None

    @staticmethod
    def _stroke_points(ops: list[dict]) -> np.ndarray | None:
        points = []
        for o in ops:
            if o.get("op") != "stroke":
                continue
            raw = o.get("points_m")
            if raw is None or len(raw) == 0:
                continue
            pts = np.asarray(raw, float)
            if pts.ndim == 2 and pts.shape[1] >= 2:
                points.append(pts[:, :2])
        return np.concatenate(points) if points else None

    def _remaining_stroke_points(self, program: dict, op: dict) -> np.ndarray | None:
        if self.page_record.get("touches"):
            return None
        ops = program.get("ops", [])
        at = next((k for k, o in enumerate(ops) if o.get("id") == op["id"]), len(ops))
        return self._stroke_points(ops[at:])

    def _program_stroke_points(self, program: dict) -> np.ndarray | None:
        return self._stroke_points(program.get("ops", []))

    FLANK_HOLD_M = 0.005          # minimum perpendicular reach from start->far to sample both curved flanks
    FLANK_SEP_M = 0.008           # minimum separation between flank warmup holds on narrow designs
    COLLINEAR_HOLD_M = 0.0015     # perpendicular spread below which remaining strokes lack 2D spread
    FLANK_CLEAR_MARGIN_M = 0.005  # inset from page clear_m edges for off-line wide-body flanking holds

    def _select_initial_holds(self, points: np.ndarray, start: np.ndarray,
                              limit: int) -> tuple[list[np.ndarray], float, float]:
        far = points[int(np.argmax(np.linalg.norm(points - start, axis=1)))]
        span = float(np.linalg.norm(far - start))
        if span <= self.FAR_HOLD_M:
            return [], span, 0.0
        extras = [far]
        axis = (far - start) / span
        perp = np.array([-axis[1], axis[0]])
        signed = (points - start) @ perp
        perp_spread = float(np.max(np.abs(signed)))
        if limit <= 1:
            return extras, span, perp_spread
        for sign in (1.0, -1.0):
            if len(extras) >= limit:
                break
            idx = int(np.argmax(sign * signed))
            if float(sign * signed[idx]) > self.FLANK_HOLD_M:
                cand = points[idx]
                if all(float(np.linalg.norm(cand - p)) > self.FLANK_SEP_M for p in (start, *extras)):
                    extras.append(cand)
        return extras, span, perp_spread

    @staticmethod
    def _finite_real(raw) -> float | None:
        """Convert a non-boolean real numeric scalar to a finite float, or None if invalid or overflowing."""
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, numbers.Real):
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        return val if math.isfinite(val) else None

    def _wide_end_radius(self) -> float:
        """Finite positive wide-end tool radius (m) from the real wrist gauge calibration when gauge is in use."""
        if self._gauge_mode() != "use":
            return 0.0
        sensing = self.sensing
        if getattr(sensing, "wrist", None) != "real":
            return 0.0
        cal = getattr(sensing, "cal", None)
        if cal is None and sensing.ready(self.arm):
            cal = getattr(sensing, "cal", None)
        if not isinstance(cal, dict) or self._finite_real(cal.get("end_radius_m", 0.0)) is None:
            return 0.0
        try:
            radius = gauge.end_radius_m(cal)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        return radius if math.isfinite(radius) and radius > 0.0 else 0.0

    @classmethod
    def _valid_clear_m(cls, raw) -> np.ndarray | None:
        """Finite positive 2-element (x, y) clear extents in metres, or None if missing or malformed."""
        if isinstance(raw, np.ndarray):
            if raw.shape != (2,):
                return None
            items = (raw[0], raw[1])
        elif isinstance(raw, (list, tuple)) and len(raw) == 2:
            items = (raw[0], raw[1])
        else:
            return None
        vals = [cls._finite_real(v) for v in items]
        if any(v is None or v <= 0.0 for v in vals):
            return None
        return np.array(vals, dtype=float)

    @classmethod
    def _valid_inset_m(cls, raw) -> float | None:
        """Finite non-negative hold inset in metres (defaulting to geometry.HOLD_INSET_M when omitted)."""
        if raw is None:
            return geometry.HOLD_INSET_M
        inset = cls._finite_real(raw)
        return inset if inset is not None and inset >= 0.0 else None

    def _flank_clear_half(self, program: dict) -> np.ndarray | None:
        """Usable half-extents (m) inside both installed and program clear_m after applying the hold inset
        (covering FLANK_CLEAR_MARGIN_M, page.inset_m, and _gauge_point's X retry steps)."""
        page_cfg = self.stack.get("page")
        inst_clear = self._valid_clear_m(page_cfg.get("clear_m")) if isinstance(page_cfg, dict) else None
        inset = self._valid_inset_m(page_cfg.get("inset_m")) if isinstance(page_cfg, dict) else None
        if inst_clear is None or inset is None:
            return None
        prog_page = program.get("page")
        if prog_page is not None and not isinstance(prog_page, dict):
            return None
        if isinstance(prog_page, dict) and "clear_m" in prog_page:
            prog_clear = self._valid_clear_m(prog_page["clear_m"])
            if prog_clear is None:
                return None
            clear = np.minimum(inst_clear, prog_clear)
        else:
            clear = inst_clear
        retry_x = max((abs(float(step)) for step in self.GAUGE_STEPS_M), default=0.0)
        inset_y = max(self.FLANK_CLEAR_MARGIN_M, inset)
        half = clear * 0.5 - np.array([max(inset_y, retry_x), inset_y])
        return half if bool(np.all(half > 0.0)) else None

    @staticmethod
    def _box_ray_reach(origin: np.ndarray, direction: np.ndarray, half: np.ndarray) -> float:
        """Maximum non-negative distance from `origin` along `direction` staying inside `[-half, +half]`."""
        t_max = float("inf")
        for k in (0, 1):
            dk = float(direction[k])
            if abs(dk) > 1e-12:
                lim = float(half[k]) if dk > 0.0 else -float(half[k])
                t_max = min(t_max, (lim - float(origin[k])) / dk)
            elif abs(float(origin[k])) > float(half[k]):
                return -1.0
        return t_max

    def _wide_body_flank_hold(self, program: dict, start_xy: np.ndarray, far_xy: np.ndarray) -> np.ndarray | None:
        """Off-line flanking hold inside clear_m for a genuinely 1D wide-body program, placing the shadowed stroke
        midpoint strictly beyond CORE_M + end_radius_m in the wide gauge's nominal sampling annulus (targeting
        +WIDE_BAND_M / 2). Actual depth coverage still depends on the returned wrist patch."""
        end_r = self._wide_end_radius()
        half = self._flank_clear_half(program) if end_r > 0.0 else None
        span = float(np.linalg.norm(far_xy - start_xy))
        if half is None or span <= self.FAR_HOLD_M:
            return None
        axis = (far_xy - start_xy) / span
        perp, mid = np.array([-axis[1], axis[0]]), 0.5 * (start_xy + far_xy)
        core = gauge.CORE_M + end_r
        reach = core + 0.5 * gauge.WIDE_BAND_M
        min_reach = max(self.FLANK_HOLD_M, core)
        best = None
        for sign in (1.0, -1.0):
            t = min(reach, self._box_ray_reach(mid, sign * perp, half))
            cand = mid + t * (sign * perp)
            if t <= min_reach + 1e-9 or not np.all(np.abs(cand) <= half + 1e-9):
                continue
            if min(float(np.linalg.norm(cand - start_xy)), float(np.linalg.norm(cand - far_xy))) <= self.FLANK_SEP_M:
                continue
            key = (round(t, 6), -float(np.linalg.norm(cand)))
            if best is None or key > best[0]:
                best = (key, cand)
        return None if best is None else best[1]

    def _initial_holds(self, program: dict, op: dict, start) -> list[np.ndarray]:
        """Extra warmup holds before `start` on an unplaced curved page. With page.surface.warmup_holds <= 2 (default
        when omitted), returns [far] as before. With warmup_holds > 2, also adds up to two perpendicular flank points
        past FLANK_HOLD_M of the start->far axis so PageSurface and PageFilter's 2x2 spatial gradient are seeded across
        both left and right flanks even on narrow (~24 mm) designs. When remaining strokes from `op` onward lack 2D
        spread (span <= FAR_HOLD_M or max perpendicular distance from start->far < COLLINEAR_HOLD_M, e.g. a mid-stroke
        re-setup on a collinear lane or short tail), widens selection to all stroke points in `program` so the surface
        fit does not collapse to a 1-hold or collinear 2-hold setup while leaving genuinely curved remaining arcs
        unchanged. When even the full program is genuinely 1D and the fitted real wrist gauge in use has a wide body
        (finite end_radius_m > 0), appends one off-line flanking hold inside both installed and program clear_m so the
        shadowed midpoint lies strictly beyond CORE_M + end_radius_m in the nominal sampling annulus."""
        points = self._remaining_stroke_points(program, op)
        if points is None:
            return []
        start_xy = np.asarray(start, float)[:2]
        limit = int((self.stack["page"].get("surface") or {}).get("warmup_holds", 2)) - 1
        extras, span, perp_spread = self._select_initial_holds(points, start_xy, limit)
        if limit > 1 and (span <= self.FAR_HOLD_M or perp_spread < self.COLLINEAR_HOLD_M):
            eligible_perp = perp_spread
            full = self._program_stroke_points(program)
            if full is not None and len(full) > len(points):
                wide, wide_span, wide_perp = self._select_initial_holds(full, start_xy, limit)
                eligible_perp = max(eligible_perp, wide_perp)
                if len(wide) > len(extras):
                    extras, span, perp_spread = wide, wide_span, wide_perp
            if len(extras) == 1 and eligible_perp < self.COLLINEAR_HOLD_M:
                flank = self._wide_body_flank_hold(program, start_xy, extras[0])
                if flank is not None:
                    return [*extras, flank]
        return extras

    @staticmethod
    def _describe_initial_holds(extras: list[np.ndarray]) -> str:
        if not extras:
            return ""
        if len(extras) == 1:
            far = extras[0]
            return f" and one across the design at ({far[0] * 1e3:+.1f}, {far[1] * 1e3:+.1f}) mm"
        pts = ", ".join(f"({p[0] * 1e3:+.1f}, {p[1] * 1e3:+.1f})" for p in extras)
        return f" and {len(extras)} across the design at {pts} mm"

    def _hold_once(self, touch: int, xy, ledger) -> list:
        """One gauge hold at page point `xy` (_gauge_point) under the move watch, the tracker's camera lent to it; its
        contacts ([] with no steady reading)."""
        self._watching, lent = True, self._cam is None and self.tracker is not None
        if lent:
            self._cam = self.tracker.cam
        try:
            read = self._gauge_point(touch, np.asarray(xy, float), {"known": False, "level": 0.0},
                                     float(self.motion["touch"].get("start_above_m", 0.010)), self.tcp(), ledger)
            return read or []   # no lift: the stroke's hover reads where the hold left the arm (_measure_over)
        finally:
            self._watching = False
            if lent:
                self._cam = None

    # A set-up the overhead places no page for (an inked print it no longer reads: 2026-10-20, a forearm's tattoo ended
    # waiting for it while the wrist read 4-7 of its markers at every hold) starts from the last page, raised this far
    # along its normal: the overhead's page stood 4.7-9.3 mm over the gauge's skin, so its first hold and locate views
    # stand as high over its skin, unmoved, as they would on the overhead's page. The wrist's locate alone places it on
    # the print, the gauge holds then must (else not drawn). A
    # goal's first set-up starts from a page an earlier goal measured, the limb perhaps put back since: BLIND_RESUME_LIFT_M,
    # from which the first hold (25 mm over that page) still steps down to an unmoved skin in its three 5 mm steps.
    BLIND_LIFT_M, BLIND_RESUME_LIFT_M = 0.008, 0.015

    # The page record such a set-up starts from: mid-draw the page in use's, on a goal's first set-up the retained one
    # restore_page did not keep (_resumed); None without the gauge holds to place it on the print (page.locate.holds,
    # the gauge in use). _blind_prior: it raised, its info (source 'wrist'), never its ready pose: fresh holds measure
    # the page at the heading a new page takes (pen_heading, the dips' first), not the one an old page searched.
    def _last_page(self, again: bool) -> dict | None:
        record = self.page_record if again else self._resumed
        ok = record and "correction" in record and self._gauge_ready()   # a seed for the locate
        return record if ok and (self.stack["page"].get("locate") or {}).get("holds") else None

    def _blind_prior(self, record: dict, again: bool) -> tuple[np.ndarray, dict]:
        page = np.asarray(record["camera_at_setup"], float) @ np.asarray(record["correction"], float)
        info = {k: record[k] for k in ("pattern_id", "print_id") if k in record}
        lift = self.BLIND_LIFT_M if again else self.BLIND_RESUME_LIFT_M
        return page @ geometry.translation([0.0, 0.0, lift]), {**info, "source": "wrist"}

    # The holds' offset a set-up carries from the last page (_level_prior) is mostly the gauge tip's ~7 mm
    # across the pen axis, fixed to the tool: the pages of five runs read it 85-103 deg from their ready heading at
    # headings -15 to -106 deg (2026-10-20). Carried unturned onto holds made at another heading (a new page takes the
    # dips', 488e27913) it stood them ~8.7 mm off. Turned here, about the page's normal, once go_ready chose the heading.
    HELD_OFF_MAX_M = 0.010   # the holds' offset a set-up carries at most: the gauge tip's ~7 mm and the holds' shift

    def _offset_carries(self, off: float, page: dict) -> bool:
        """Whether a set-up carries the last page's holds' offset (`off`, m in the page's plane): only from a page its
        holds placed (holds used), and up to HELD_OFF_MAX_M. A fake skin's page the overhead moved after its holds read
        nothing carried 33.8 mm into the next run's holds, which aimed that far off (2026-11-18)."""
        placed = bool((page.get("holds") or {}).get("used"))
        if off <= 1e-4 or (placed and off <= self.HELD_OFF_MAX_M):
            return True
        self.event(Event.KIND_PAGE, f"the last page's holds' offset ({off * 1e3:.1f} mm) not carried: " + (
            f"past {self.HELD_OFF_MAX_M * 1e3:.0f} mm" if placed else "its holds did not place that page"))
        return False

    def _turn_carried(self) -> None:
        was, self._carried_yaw = self._carried_yaw, None
        heading = (self.page_record.get("ready") or {}).get("heading")
        if was is None or heading is None:
            return
        turn = float(np.angle(np.exp(1j * (ready.heading_yaw(self.camera, np.asarray(heading, float)) - was))))
        c = self.prior_correction.copy()
        c[:2, 3] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]] @ c[:2, 3]
        self.correction = self.prior_correction = c
        if abs(turn) > 1e-3:
            self.event(Event.KIND_PAGE, f"the holds' offset carried from the last page ({np.hypot(*c[:2, 3]) * 1e3:.1f} mm) "
                       f"turned {np.degrees(turn):+.0f} deg with the pen's heading")

    RISE_M = 0.004   # a sheet the markers read risen or sunk farther along the page's normal is not kept (_kept_page)
    WATCH_RISE_M = 0.004   # ... and between strokes is set up again at once (_watch_marks; under it a move waits, the
    # pen lifted, until it lasts page.track.watch hold_s). Depth, so not doubled with the stops (2026-10-20): a hover
    # whose gauge reads no skin has no other bound, the 3RL then had 4 mm of reach at a nominal tube height of 5 mm

    def _kept_page(self) -> np.ndarray | None:
        """Where a page set up again mid-draw is held (_reacquire): the page in use moved in its own plane as the
        overhead's readings of the print's markers within page.max_lost_s put the sheet (_mark_moves), its height and
        normal the last gauge holds'. Never the overhead's pose: one of ten re-setups on 2026-10-19 took it with the
        arm over the sheet tilted 11.5 deg and raised 3.8 mm, and its holds stood that far off the skin. None without
        such a reading, or when they read the sheet risen or sunk past RISE_M along the page's normal (a lifted limb:
        its holds would stand that far into the skin, and the lift reads ~0.7 of itself as a slide across the rays), or
        moved past page.replan_* (a big move, the limb or sheet put down elsewhere: the last holds' height and normal
        are another place's): the overhead places the sheet, as at a first setup."""
        page = self.stack["page"]
        moves = [] if self.camera is None else self._mark_moves(since=self.clock.now() - float(page.get("max_lost_s", 5.0)))
        moved = _median_move(moves)
        if moved is None:
            return None
        tilt = geometry.tilt_rad(geometry.median_slope(moves)) if len(moves) >= 2 else 0.0
        if abs(moved[3]) > self.RISE_M or tilt > self.MOVED_RAD or _past(
                moved, page["replan_translation_m"], page["replan_rotation_rad"]):
            tilted = f", tilted {np.degrees(tilt):.1f} deg" if tilt > self.MOVED_RAD else ""
            self.event(Event.KIND_PAGE, f"the print's markers read the sheet {moved[0] * 1e3:.1f} mm, {np.degrees(abs(moved[1])):.1f} "
                       f"deg, {moved[3] * 1e3:+.1f} mm along the page's normal{tilted} (past {self.RISE_M * 1e3:.0f} mm along it "
                       "or page.replan_*): the overhead places the page, as at a first setup")
            return None
        frame = np.linalg.inv(self.slid) @ self.camera @ self.correction   # the page set up, without the trim
        kept = _median_pose(frame, [frame @ curved.in_plane(m[2]) for m in moves])
        d = np.linalg.inv(self.camera @ self.correction) @ kept
        self.event(Event.KIND_PAGE, f"the page set up again on the last holds' height and normal, moved "
                   f"{d[0, 3] * 1e3:+.1f} {d[1, 3] * 1e3:+.1f} mm {np.degrees(_yaw(d)):+.1f} deg in its plane as "
                   f"{len(moves)} readings of the print's markers put the sheet; the overhead's pose not read")
        return kept

    def _steady_overhead(self) -> np.ndarray | None:
        """On a curved page the overhead's pose the sheet watch measures from is the median of those it measured while
        the page was set up (the page's centre and its turn, as sheet_slide takes them), not the one it started from:
        on the forearm (2026-10-07) single poses scattered +-5 deg, and one stroke after setup the watch read a still
        forearm as turned 8.8 deg."""
        if not self._curved() or self.overhead is None:
            return
        poses = self.node.measured_pages(self.arm, self.overhead_at)
        if len(poses) < 3:
            return
        overhead = _median_pose(self.overhead, poses)
        local = np.linalg.inv(self.overhead) @ overhead
        self.event(Event.KIND_PAGE, f"the overhead's page: the median of its {len(poses)} poses during the setup, "
                   f"{local[0, 3] * 1e3:+.1f} {local[1, 3] * 1e3:+.1f} mm, {np.degrees(_yaw(local)):+.1f} deg from its "
                   "first")
        return overhead

    def _mark_reference(self, since: float, until: float | None = None) -> None:
        """Where the overhead read the print's markers as the holds placed the page: each corner's median over the
        newest page.track.watch follow_s of its readings since `since` up to `until` (none by then: up to now; none at
        all: its newest three), the watch reading from there (a mount slid 65 mm under a curved page's check holds was
        a reference taken at the set-up's end, 2026-10-24), with the markers the arm hid that the readings since
        `since` saw where it reads the sheet (geometry.marks_extended, within the watch's follow_m, follow_rad and
        rise_m); kept for a resume. None (refresh_page judges the overhead's pose) without marker readings (a mock's)
        or a marker layout; {} for a page the wrist placed (_blind_prior) with no reading since `since`."""
        since = max(since, self._still_from)
        cfg, readings = self._watch(), self._marks(since)
        held = [] if until is None else [r for r in readings if r[0] <= until]
        recent = geometry.window(held or readings, cfg["follow_s"], 1)
        due = not recent and self.page_record.get("source") == "wrist"   # never the readings from before it went blind
        marks = {} if due else geometry.marks_median(recent or [m for _, m in self._marks(max(0.0, self._still_from))[-3:]])
        if marks and self._layout():
            marks = geometry.marks_extended(marks, [m for _, m in self._marks(since)], self._printed,
                                            self._overhead_up(), cfg["follow_m"], cfg["follow_rad"], cfg["rise_m"])
        self.marked_at = until if held else self.clock.now()
        self.marks = marks if (marks or due) and self._layout() else None
        self.page_record["overhead_marks"] = None if self.marks is None else {
            str(i): c.tolist() for i, c in self.marks.items()}
        if self.marks is None and self.stack["page"]["source"] != "fixed":
            self.event(Event.KIND_PAGE, "the overhead's pages carry no marker readings of the print: a moved sheet is "
                       "judged by its pose")

    # The watch's reference is the overhead's reading of the sheet where the holds read it as they placed the page,
    # not when they were done: a sheet slid 41 mm during the last of five holds, which read no print, was placed by the
    # four before it, and the reference taken after the slide read the slid sheet as the page's; the overhead measured
    # the whole move, the watch saw none, and both strokes drew 40 mm off the print (ros-draw run c265, 2026-11-19).
    def _placed_at(self, done: float) -> float:
        """When the sheet stood where the holds placed the page: the newest of the holds whose reading of the print
        placed it (_hold_page used them), else `done`."""
        if not (self.page_record.get("holds") or {}).get("used"):
            return done
        return max((r["t"] for r in self.page_record.get("gauge", []) if "t" in r and not r.get("unused")
                    and (r.get("print") or {}).get("accepted")), default=done)

    def _print_tile(self, pattern_id: str | None = None):
        """The print's tile: the wrist port's when present (ports.WristPort), else the installed reference."""
        if getattr(self.wrist_port, "tile", None) is not None:
            return self.wrist_port.tile
        rec = getattr(self, "page_record", None) or {}
        is_const = (self.stack["page"]["source"] == "constellation"
                    or rec.get("source") == "constellation"
                    or rec.get("page_source") == "constellation"
                    or bool(getattr(self, "_constellation_live_setup", False)))
        if is_const and getattr(self, "_constellation_layout", None) is not None:
            return self._constellation_layout   # the stickers (_setup_constellation_page)
        from tatbot_session import inspect as ins

        return ins.print_artwork(self.stack["page"].get("pattern_id") if pattern_id is None else pattern_id)

    def _layout(self) -> dict:
        """The installed print's markers' printed corners (inspect.print_artwork), loaded once; {} without a tile."""
        if self._printed is None:
            tile = self._print_tile()
            self._printed = {} if tile is None else tile.corners
        return self._printed

    def _timed_moves(self, since=None, marks=None, *, page=None) -> list:
        """(when, geometry.marks_moved from `marks`, setup's) of the overhead's readings since setup (`since`) that move."""
        marks = self.marks if marks is None else marks
        if not marks or not self._layout():
            return []
        up = self._overhead_up(page)
        key = None if up is None else np.round(up, 6).tobytes()   # each reading's move once per reference (~1 ms each)
        if not (self._moved[0] is marks and self._moved[1] == key) or len(self._moved[2]) > 500:
            self._moved = (marks, key, {})
        readings, cache = self._marks(self.overhead_at if since is None else since, page), self._moved[2]
        cache.update({id(r): (r, geometry.marks_moved(marks, r, self._printed, up)) for _, r in readings
                      if id(r) not in cache})   # the reading kept with its move: its id stays its own
        return [(t, m) for t, r in readings if (m := cache[id(r)][1]) is not None]

    def _overhead_up(self, page=None) -> np.ndarray | None:
        """The page in use's normal in the overhead's frame (marks_moved's rise); None before a page or the transform."""
        base = self.node.base_from_world(self.arm)
        if base is None or self.camera is None:
            return None
        page = self.camera @ self.correction if page is None else page
        return base[:3, :3].T @ page[:3, 2]

    # The overhead's readings of the print's markers since `since` (node.measured_marks) that read every marker within
    # its print's reach of the page in use's centre (the farthest printed corner and MARKS_REACH_M): on a silicone run
    # (2026-10-20) it read a second copy of the print 8 times in 304, a marker of each 0.33-0.79 m from the centre, one
    # went into the watch's reference, and the page was set up again twice for 154 and 271 mm "moves" the wrist never
    # saw. A limb's own move reads up to MARKS_REACH_M: the forearm tattoo's readings put a marker up to 85 mm from it,
    # and 50 mm past the print (page.replan_translation_m) left a 59-69 mm slide unread. All of them before the page or
    # the overhead's transform is known.
    MARKS_REACH_M = 0.2

    def _marks(self, since: float, page=None) -> list:
        readings, base = self.node.measured_marks(since), self.node.base_from_world(self.arm)
        if base is None or self.camera is None or not self._layout():
            return readings
        page = self.used() if page is None else page
        centre = (np.linalg.inv(base) @ page[:, 3])[:3]
        reach = max(float(np.linalg.norm(c, axis=1).max()) for c in self._printed.values()) + self.MARKS_REACH_M
        return [(t, r) for t, r in readings if all(
            np.linalg.norm(geometry.corners_3d(c).mean(axis=0) - centre) <= reach for c in r.values())]

    def _mark_moves(self, marks=None, since=None) -> list:
        """The newest WATCH_POSES of _timed_moves' moves."""
        return [m for _, m in self._timed_moves(since, marks)][-self.WATCH_POSES:]

    def _watch(self) -> dict:
        """The overhead's watch of the sheet by its markers: geometry.WATCH, page.track.watch over it."""
        return {**geometry.WATCH, **((self.stack["page"].get("track") or {}).get("watch") or {})}

    def _overhead_now(self, newest: np.ndarray) -> np.ndarray:
        """The overhead's pose of the sheet now: `newest`, its newest pose; on a curved page the median of its newest
        WATCH_POSES (its match on a raised print scatters ±3-4 mm and ±5 deg pose to pose, and with the arm over the
        print it measures one now and then: a single stray pose stopped the swallow after three strokes, 2026-10-07)."""
        poses = self.node.measured_pages(self.arm, 0.0)[-self.WATCH_POSES:] if self._curved() else []
        return _median_pose(newest, poses) if len(poses) >= 3 else newest

    def _fit_surface(self, program, base) -> _SurfaceFit | None:
        """page.surface.mode fitted: the height field over the page from the gauge holds the strokes made so far
        (_stroke_hold, curved.fit); none before the first. A stroke point far from every hold is drawn on the field's
        extrapolation, and each stroke's hover reads the skin under its start and rides it. A flat page plans as the
        plane."""
        if not self._curved():
            return
        reads = {r["touch"]: r for r in self.page_record.get("gauge", [])}
        holds = [self._surface_hold(r) for _, r in sorted(reads.items())]
        if any(h["point"] is not None for h in holds):
            return self._surface_fit(holds, program, base)
        return None

    def _surface_hold(self, read: dict) -> dict:
        """A gauge reading as a hold of curved.fit. Too few frames or disagreement past gauge_spread_m gives no
        point, as on the plane, but its skin: on the forearm's far side from the camera (2026-10-07) such holds read the
        skin under the tip 1-3 mm off, while their patches were the field's only long baseline across the arm."""
        return {"xy": read["xy"], "point": read["point"] if self._gauge_held(read) else None,
                "patch": self._patches.get(read["touch"], np.zeros((0, 3))),
                "tip": np.asarray(read["tcp"], float)[:3, 3] if "tcp" in read else None}

    def _surface_fit(self, holds: list, program: dict | None, base: np.ndarray) -> _SurfaceFit:
        """Fit in the proposed page frame, before the move watch accepts the placement."""
        size, drawing = self.stack["page"]["size_m"], self._stroke_uv(program) if program else np.zeros((0, 2))
        field, report = curved.fit(base, holds, bounds=(size[0] / 2 - 0.002, size[1] / 2 - 0.002),
                                   turned=self.sensing.wrist == "real" and curved.load_turn(self.arm) is not None,
                                   drawing=drawing if len(drawing) else None)
        return _SurfaceFit(base, holds, field, report)

    def _install_surface(self, fit: _SurfaceFit | None) -> None:
        if fit is None:
            if self._curved():
                self.surface_field, self._surface_chart, self._hold_fit = None, None, None
                self.page_record.pop("surface", None)
            return
        base, holds, field, report = fit.base, fit.holds, fit.field, fit.report
        self._hold_fit = (base, holds)
        self.surface_field, self._surface_chart = field, None
        field_index = (self.page_record.get("surface") or {}).get("field_index", -1) + 1
        self.page_record["surface"] = {"field": field.as_dict(), "report": report, "field_index": field_index,
                                       "base_from_page": base.tolist()}
        relief = (f"{report['relief_m'] * 1e3:.2f} mm of relief along the strokes, " if report["drawing_m"] else "") + (
            f"{report['relief_extent_m'] * 1e3:.2f} mm over all the skin fitted")
        self.event(Event.KIND_PAGE, "surface: a field (stiffness {:g}) over {} points from {} gauge holds ({} under the tip), "
                   "{}; the wrist camera's turn {}, {:+.1f} {:+.1f} mrad {} about "
                   "their tips; each hold's skin off it {} mm (rms); without a hold the rest put its point {} mm "
                   "off".format(field.stiffness, report["points"], len(holds), report["gauged"], relief,
                       report["turn"], *(v * 1e3 for v in report["camera_tilt_rad"]),
                       "left in the patches" if report["turn"] == "calibrated" else "taken out of the patches",
                       ", ".join(f"{v * 1e3:.2f}" if v is not None else "unread" for v in report["patch_rms_m"]),
                       ", ".join(f"{v * 1e3:+.2f}" if v is not None else "unread" for v in report["loo_m"])))

    def skin_tilt(self):
        """The camera tilt the surface's fit took out of its holds' skin (curved.fit, its turn fitted per setup): the
        skin every later hover reads is turned by it alike (curved.untilt). None otherwise."""
        report = (self.page_record.get("surface") or {}).get("report") or {}
        return report.get("camera_tilt_rad") if report.get("turn") == "fitted" else None

    def _pen_height(self) -> None:
        """The pen's path over the field, its resource's (tatbot_motion.pen_down), rebuilt with the pen (a resource
        change) or a resumed page."""
        if self.pen is not None:
            cfg = self.motion["pen"][self.pen.mode]
            if self.pen.machine:
                base = float(cfg["fraction"]) * self.pen.stroke_m
                if self.pen.reach_m is not None and self.pen.height_m < base:
                    base = self.pen.height_m
            else:
                base = cfg.get("height_m", cfg.get("lift_m"))
            self.pen = dataclasses.replace(self.pen, height_m=float(base))

    def _gauge_ready(self) -> bool:
        return self._gauge_mode() == "use" and self.sensing.ready(self.arm)

    def _touch_layout(self, program) -> np.ndarray:
        """Where the page is measured. Touches stay under a small drawing (geometry.touch_layout: a touch leaves
        a dot). The wrist gauge leaves none (geometry.gauge_layout): about a ladder 8 mm wide the touches' triangle
        was 8 mm across, too short a base for the page's tilt, and five points name a bad one (_gauge_plane)."""
        spread = float(self.stack.get("touch", {}).get("spread_m", 0.012))
        if not self._gauge_ready():
            return geometry.touch_layout(program, spread)
        return geometry.gauge_layout(program, spread, self.stack["page"]["clear_m"], self.stack["page"].get("inset_m"))

    def _page_plane(self, contacts, cam, sources, cfg, warn_m, measured) -> tuple[np.ndarray, float]:
        """The page's plane (normal, d): through the wrist gauge's points when they made it (_gauge_plane); the
        touches' plane with touch.fit_tilt; else the cameras' tilt at the fused height of every source."""
        from tatbot_session import inspect as ins

        n, o = cam[:3, 2], cam[:3, 3]
        gauged = [t for t in self.page_record["touches"] if t.get("method") == "wrist gauge"]
        plane = self._gauge_plane(contacts, n, cfg, measured) if len(gauged) == len(contacts) >= 3 else None
        if plane is not None:
            return plane
        if contacts and self.stack.get("touch", {}).get("fit_tilt", False):
            return geometry.fit_plane(contacts, n)
        n = self._skin_normal(n)
        fused = ins.fuse_heights(self._height_sources(sources, contacts, n, o, cfg), warn_m=warn_m)
        measured["height"] = fused
        self.event(Event.KIND_PAGE, "page height {:+.1f} mm over the overhead page (sigma {:.1f} mm) from {}".format(
            fused["offset_m"] * 1e3, fused["sigma_m"] * 1e3,
            ", ".join(f"{x['name']} {x['offset_m'] * 1e3:+.1f}" for x in fused["sources"])))
        if fused["warn"]:
            self.event(Event.KIND_PAGE, "page height sources disagree: " + ", ".join(fused["warn"]))
        return n, -(float(n @ o) + fused["offset_m"])

    # A curved page placed by fewer holds than a plane needs kept the tilt it started with: the overhead's (35 deg off a
    # bottle's skin from two markers) or level (_level_start; 25-30 deg off it, the skin under the print facing that far
    # from the base's z). On that page one hold read the skin turning 50 deg at 12 mm, its field 6 mm of relief, and a
    # stroke stopped on the skin tilted off the field after every set-up (ros-draw 68f5, 2026-11-23). Each hold already
    # measures the skin's own normal under the tip (gauge._curved: a quadric over the depth about it, any shape); one
    # hold's patch put it within 0.1-3.2 deg of the bottle's whole surface fitted across three runs. The page takes the
    # mean of the holds' normals, where their frames agree within SKIN_NORMAL_SPREAD_RAD; its height and turn as before.
    SKIN_NORMAL_SPREAD_RAD = np.radians(5.0)

    def _skin_normal(self, hint: np.ndarray) -> np.ndarray:
        """A curved page's normal under fewer than three gauge holds: the mean of the skin normals its holds measured
        (gauge.WristGauge.gauge), oriented like `hint`, from the holds whose frames' normals agree within
        SKIN_NORMAL_SPREAD_RAD; `hint` (the tilt the page started with) on a flat page or with no such hold."""
        if not self._curved():
            return hint
        # A stepped hold reads again at the same touch. Unnumbered reads each have their own vote.
        last = {r.get("touch", -1 - k): r for k, r in enumerate(self.page_record.get("gauge", []))}
        reads = [r for r in last.values() if r.get("normal") is not None and not r.get("unused")]
        good = [np.asarray(r["normal"], float) for r in reads
                if np.radians(r.get("normal_spread_deg", 0.0)) <= self.SKIN_NORMAL_SPREAD_RAD]
        if not good:
            if reads:
                self.event(Event.KIND_PAGE, f"page tilt: the holds' skin normals spread past "
                           f"{np.degrees(self.SKIN_NORMAL_SPREAD_RAD):.0f} deg over their frames: the page keeps its tilt")
            return hint
        n = np.mean(good, axis=0)
        n = n / np.linalg.norm(n) * (1.0 if float(n @ hint) >= 0.0 else -1.0)
        self.event(Event.KIND_PAGE, f"page tilt: the skin's normal under {len(good)} hold(s), "
                   f"{np.degrees(np.arccos(np.clip(n @ hint, -1.0, 1.0))):.1f} deg from the page's start, "
                   f"{np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0))):.1f} deg from the base's z")
        return n

    CURVED_PLANE_MIN_WIDTH_M = 0.005
    CURVED_PLANE_MIN_ASPECT = 0.15
    CURVED_PLANE_MAX_SKIN_TILT_DEG = 15.0

    @classmethod
    def _curved_plane_narrow(cls, pts: np.ndarray) -> tuple[float, float] | None:
        _, singular, _ = np.linalg.svd(pts - pts.mean(axis=0))
        spread = singular / np.sqrt(len(pts))
        if spread[1] < cls.CURVED_PLANE_MIN_WIDTH_M or spread[1] < cls.CURVED_PLANE_MIN_ASPECT * spread[0]:
            return float(spread[0]), float(spread[1])
        return None

    def _curved_plane_off_skin(self, normal: np.ndarray, hint: np.ndarray) -> float | None:
        """Angle (deg) by which a curved-page 3-point plane disagrees with the holds' own measured skin normals,
        when past CURVED_PLANE_MAX_SKIN_TILT_DEG (e.g. two flank holds and one crest hold chording a cylinder)."""
        last = {r.get("touch", -1 - k): r for k, r in enumerate(self.page_record.get("gauge") or [])}
        good = [np.asarray(r["normal"], float) for r in last.values()
                if r.get("normal") is not None and not r.get("unused")
                and np.radians(r.get("normal_spread_deg", 0.0)) <= self.SKIN_NORMAL_SPREAD_RAD]
        if not good:
            return None
        skin = np.mean(good, axis=0)
        skin = skin / np.linalg.norm(skin) * (1.0 if float(skin @ hint) >= 0.0 else -1.0)
        deg = float(np.degrees(np.arccos(np.clip(abs(float(normal @ skin)), 0.0, 1.0))))
        return deg if deg > self.CURVED_PLANE_MAX_SKIN_TILT_DEG else None

    def _gauge_plane(self, points, hint, cfg, measured=None) -> tuple[np.ndarray, float] | None:
        """The plane through the wrist gauge's points under a fitted surface (residuals are the skin's curve, taken
        by _fit_surface). Returns None, keeping the holds' skin normal, when the points are too narrow across or their
        plane tilts past CURVED_PLANE_MAX_SKIN_TILT_DEG off the holds' measured skin normals."""
        measured = self.page_record if measured is None else measured
        pts = np.asarray(points, float)
        normal, d = geometry.fit_plane(pts, hint)
        if (narrow := self._curved_plane_narrow(pts)) is not None:
            self.event(Event.KIND_PAGE, "page plane: the {} wrist gauge points are too narrow across "
                       "({:.1f} x {:.1f} mm) to fix a curved page's tilt: skin normal kept".format(
                           len(pts), narrow[0] * 1e3, narrow[1] * 1e3))
            return None
        if (off_deg := self._curved_plane_off_skin(normal, hint)) is not None:
            self.event(Event.KIND_PAGE, "page plane: the {} wrist gauge points' plane tilts {:.1f} deg off "
                       "the holds' measured skin normals: skin normal kept".format(len(pts), off_deg))
            return None
        residual = pts @ normal + d
        measured["height"] = {"method": "wrist gauge plane under a curved page",
                              "residuals_m": residual.tolist()}
        self.event(Event.KIND_PAGE, "page plane through {} wrist gauge points under a curved page (their curve "
                   "{:.2f} mm from it at most)".format(len(pts), float(np.max(np.abs(residual))) * 1e3))
        return normal, d

    def _page_prior(self, cam, info, sources, warn_m, carry: bool = True) -> dict | None:
        """Where the touches start: the paper the last accepted touches on this page found (returned), else the cameras'
        fused height. The cameras are no witness of the paper's height: on 2026-10-03 the overhead depth plane stood
        8-10 mm and the wrist depth up to 15 mm over the paper the arm touched (1-3 mm over its base, as the 2026-09-29
        touch found it), so a search from them is long and meets the guard's trips in the air first. A mid-draw set-up
        (`carry` False) carries only its ready pose (_page_ready)."""
        from tatbot_session import inspect as ins

        # a set-up the overhead places mid-draw is a sheet that moved, rose or went unread: on a limb lifted 12 mm the
        # paper this run's first setup touched put the ready pose and the first hold in the skin (review, 2026-10-19)
        carried = self._carried_paper(cam, info, height=carry and not self._curved())   # curved: _level_prior
        if (paper := "offset_m" in (carried or {})) or len(sources) > 1 and not self._curved():
            offset = carried["offset_m"] if paper else ins.fuse_heights(sources, warn_m=warn_m)["offset_m"]
            self.prior_correction = geometry.translation([0.0, 0.0, offset])
        if paper:
            self.event(Event.KIND_PAGE, f"the paper as run {carried['run']} touched it, {carried['offset_m'] * 1e3:+.1f} mm "
                       f"over the overhead page, {carried['age_s'] / 60:.0f} min ago")
        return carried

    # A curved page placed afresh (not kept) starts on the overhead's own page, as a stack's first setup does: the last
    # correction keeps only its XY offset in that page's plane (the gauge tip's offset from the TCP is ~7.9 mm of a fresh
    # set-up's shift), never its height or tilt, nor a carried paper's height, and the last field goes. The locate's
    # views, the ready move and the first hold are judged on it. The overhead reads each skin 4.7-9.3 mm over the gauge's,
    # its own way: a silicone's -7.0 mm, carried, stood a live forearm's first hold 7.6 mm over it (2026-10-20), and a
    # later one's would have left the ready move's floor 0.4-4.1 mm over the next. On the overhead's page the ready pose
    # and the first hold stand 14.5-18 mm up, and the hold steps down 5 mm at a time on frames that agree (_step).
    def _level_prior(self) -> None:
        c = self.prior_correction
        if abs(c[2, 3]) > 1e-4 or c[2, 2] < 1.0 - 1e-6:
            self.event(Event.KIND_PAGE, "a curved page set up afresh: its holds start on the overhead's page, not "
                       f"{c[2, 3] * 1e3:+.1f} mm, {np.degrees(np.arccos(min(c[2, 2], 1.0))):.1f} deg off it as the last's")
        if not self._offset_carries(float(np.hypot(c[0, 3], c[1, 3])), self.page_record):
            c = np.eye(4)
        self.correction = self.prior_correction = geometry.translation(c[:2, 3])
        self.surface_field, self._surface_chart = None, None
        last, heading = self.page_record.get("camera_at_setup"), (self.page_record.get("ready") or {}).get("heading")
        if np.hypot(c[0, 3], c[1, 3]) > 0.0 and last is not None and heading is not None:   # turned with the pen's
            self._carried_yaw = ready.heading_yaw(np.asarray(last, float), np.asarray(heading, float))   # heading

    def _carry_path(self):

        return None if self.run_dir is None else Path(self.run_dir).parents[1] / f"page-touched-{self.arm}.json"

    def _carried(self) -> dict:   # where the last accepted touches found the paper (_carry_paper), else {}
        path = self._carry_path()
        return self.carried or (json.loads(path.read_text()) if path is not None and path.exists() else {})

    def _carried_paper(self, cam, info, height: bool = True) -> dict | None:
        """The paper the last accepted touches found, while it is the same page: the same print, the cameras' page
        within page.carry_move_m of where it was then, no older than page.carry_max_s; None otherwise. Its ready pose,
        and with `height`, within RISE_M of it along its normal, an offset along the camera page's normal (offset_m)."""
        page, record = self.stack["page"], self._carried()
        if not record or record.get("arm") != self.arm or record.get("pattern_id") != info.get("pattern_id"):
            return None
        then, age = np.asarray(record["camera"], float), self.clock.utc() - float(record["utc_s"])
        carry_max_s = float(page.get("carry_max_s", 43200.0))   # 0: never (a simulator's runs share one clock)
        if carry_max_s <= 0.0 or age > carry_max_s or \
                np.linalg.norm(then[:3, 3] - cam[:3, 3]) > float(page.get("carry_move_m", 0.015)):
            return None
        out = {"run": record.get("run", ""), "age_s": age, "ready": record.get("ready")}   # the page's IK branch, heading
        if not height or record.get("plane") is None:   # a curved page's run carries no plane for its skin
            return out
        n, d = np.asarray(record["plane"][:3], float), float(record["plane"][3])
        if abs(rise := float((cam[:3, 3] - then[:3, 3]) @ n)) > self.RISE_M:   # a limb lifted under 15 mm
            self.event(Event.KIND_PAGE, f"the cameras' page stands {rise * 1e3:+.1f} mm along its normal from where "
                       f"run {out['run']} touched the paper: its height not carried")
        else:
            out["offset_m"] = -(float(n @ cam[:3, 3]) + d) / float(n @ cam[:3, 2])
        return out

    def _carry_paper(self, cam, info) -> None:
        """Keeps where this run's accepted touches tripped (the trips' own heights, not the first-contact
        estimates: the next run judges trips against it) for the next run on the same page, with the ready pose
        they were measured from: the next run takes the same IK branch, so the height it starts from is its own. A
        curved page's trips carry no plane: their mean over a curved skin is no paper's height, and a later run on the
        same print with page.surface.mode plane would start from it (_carried_paper)."""
        n = cam[:3, 2]
        trips = [float(np.asarray(t["tcp"])[:3, 3] @ n) for t in self.page_record["touches"]]
        if not trips:   # no touches this run: the paper is where it was
            return
        locate = self.page_record.get("locate") or {}
        first = next((v["azimuth_deg"] for v in locate.get("views") or () if "azimuth_deg" in v), None)
        self.carried = {"arm": self.arm, "pattern_id": info.get("pattern_id"), "camera": cam.tolist(),
                        "plane": None if self._curved() else [*n.tolist(), -float(np.mean(trips))],
                        "utc_s": self.clock.utc(),
                        "run": self.run_dir.name if self.run_dir is not None else "",
                        "ready": self.page_record.get("ready"),
                        "view_deg": self._carried().get("view_deg") if first is None else first,
                        "view_base_deg": self._carried_view() if first is None else
                        float(first + np.degrees(_yaw(np.asarray(locate["overhead"])))) % 360.0}
        path = self._carry_path()
        if path is not None:
            path.write_text(json.dumps(self.carried, indent=1) + "\n")

    # The azimuth (deg) the last setup reached its first locate view at (the carried paper's), which the next searches
    # about first: every view (inspect.aim, 964 IK solves, 616 failing after 400 iterations) took 39-43 s on the ros
    # node before the arm moved (2026-10-20), three azimuths about 1 s. A view's azimuth is the page's (inspect.look_at)
    # and its reach the arm's, so it is carried in the arm's base too and turned onto this page: carried as the page's
    # alone, a print turned 87-125 deg since its last setup missed it and searched every view, 63-83 s, four setups
    # running (2026-10-24), where the first view stood within 182-253 deg of the base's x over every setup since
    # 2026-10-20, whichever print. Which markers the tool hides is the print's, though: on the same print turned
    # 59 deg (2026-10-23) the page's azimuth saw 10 markers and the base's 4. On the same print both are searched
    # together, the most markers seen first (inspect.aim); the page's alone when the base's lies within 15 deg of it.
    def _view_hint(self, page, pattern_id) -> list[float]:
        """The azimuths on `page` (base_from_page) the first view is searched about: the carried first view's turned
        from the base onto it, and on the same print its own; none without a carried view."""
        carried = self._carried()
        base = self._carried_view() if carried.get("arm") == self.arm else None
        if base is None:
            return []
        out = [(base - float(np.degrees(_yaw(np.asarray(page))))) % 360.0]
        if carried.get("pattern_id") == pattern_id and carried.get("view_deg") is not None:
            own = float(carried["view_deg"]) % 360.0
            out = [own] if abs((own - out[0] + 180.0) % 360.0 - 180.0) < 15.0 else [own, *out]
        return out

    def _carried_view(self) -> float | None:
        """The carried first view's azimuth about the base's z from its x; a file from before it was carried so, its
        page azimuth (view_deg) turned by the page it was carried with."""
        carried = self._carried()
        if carried.get("view_base_deg") is not None:
            return float(carried["view_base_deg"])
        if carried.get("view_deg") is None or carried.get("camera") is None:
            return None
        return float(carried["view_deg"] + np.degrees(_yaw(np.asarray(carried["camera"])))) % 360.0

    @staticmethod
    def _height_sources(sources, contacts, n, o, cfg) -> list:
        """Every sensor is a height along the page normal at the page centre: the overhead page, the wrist depth
        plane, each touch's first contact. Inverse-variance fused; one far from the rest is named in a warning,
        never dropped (bench 2026-09-26). The wrist camera sees the page, not the tip, so once the tip has
        touched, the wrist plane starts the touches and checks them but no longer votes."""
        touches = [(f"touch {i}", float((np.asarray(c) - o) @ n), float(cfg.get("touch_sigma_m", 0.002)))
                   for i, c in enumerate(contacts)]
        return [s for s in sources if not touches or s[0] != "wrist depth"] + touches

    def _compare_planes(self, contacts, n, o, measured) -> None:
        """Every flat run measures the wrist depth plane against the touches, and the three planes' tilts against each
        other, so the wrist bias in stack.yaml and the choice of tilt rest on numbers (page_record["planes"]). Not on a
        curved page, where planes' angles are the skin's curve."""
        if self._curved():
            return

        def angle(a, b):
            return float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a, b))), -1.0, 1.0))))

        nd = None
        views = [v["depth"] for v in (self.page_record.get("locate") or {}).get("views", []) if v.get("depth")]
        out, words = {}, []
        if views and contacts:
            nd = np.mean([v["normal"] for v in views], axis=0)
            nd /= np.linalg.norm(nd)
            p0 = o + float(np.median([v["offset_m"] for v in views])) * n
            over = [float((p0 - np.asarray(c)) @ nd / (n @ nd)) for c in contacts]
            bias = float(self.stack["page"]["height"].get("wrist_depth_bias_m", 0.0))
            out.update(wrist_over_touches_m=over, wrist_tilt_deg=angle(nd, n))
            words.append(f"wrist depth {np.mean(over) * 1e3:+.2f} mm over the touches (spread "
                         f"{np.ptp(over) * 1e3:.2f}, usually {bias * 1e3:+.1f}), {angle(nd, n):.2f} deg from the overhead")
            if abs(np.mean(over) - bias) > 0.002:
                words.append(f"the tip sits {(np.mean(over) - bias) * 1e3:+.1f} mm from where the wrist camera "
                             "expects it: a touch that tripped in the air, or the tool moved in its holder")
        if len(contacts) >= 3:
            nt, _ = geometry.fit_plane(contacts, n)
            out["touch_tilt_deg"] = angle(nt, n)
            words.append(f"touches {angle(nt, n):.2f} deg from the overhead"
                         + (f", {angle(nt, nd):.2f} deg from the wrist depth" if views and contacts and nd is not None else ""))
        if words:
            measured["planes"] = out
            self.event(Event.KIND_PAGE, "planes: " + "; ".join(words))

    def _reference_writing_height(self, program):
        if not program or not program.get('writing_height_reference'):
            return
        from tatbot_cli.ros_writing_height import resolve

        self.pen, evidence = resolve(program, self.arm, self.run_dir, self.page_record, self.pen, self.workspace())
        self.page_record['writing_height_reference'] = evidence
        self.event(Event.KIND_PAGE, f"writing reference: buffer {self.pen.height_m * 1000:.2f} mm; "
                   f"at least {evidence['lift_m'] * 1000:.2f} mm over the completed source path")

    def _constellation_active_ids(self) -> set[int]:
        for trk in (getattr(self, "_constellation_tracker", None),
                    getattr(getattr(self, "tracker", None), "constellation", None)):
            if trk is not None and hasattr(trk, "active_marker_ids"):
                return set(trk.active_marker_ids())
        ref = getattr(self, "_constellation_ref", None)
        if ref is None:
            return set()
        excluded = set((getattr(self, "page_record", None) or {}).get("excluded_markers") or ())
        return set(ref.marker_ids()) - excluded

    def _active_constellation_ref(self):
        from tatbot_session.constellation import ConstellationReference

        ref = getattr(self, "_constellation_ref", None)
        if ref is None:
            return None
        active = self._constellation_active_ids()
        if not active or len(active) == len(ref.corners_base):
            return ref
        return ConstellationReference(
            corners_base={m: ref.corners_base[m] for m in sorted(active) if m in ref.corners_base},
            overhead_bias={m: ref.overhead_bias[m] for m in sorted(active) if m in ref.overhead_bias},
        )

    def _fresh_constellation_obs(self, since: float) -> list:
        node = getattr(self, "node", None)
        if node is None or not hasattr(node, "measured_constellations"):
            return []
        rows = node.measured_constellations(self.arm, since)
        if not rows:
            return []
        if rows[-1][0] > self.clock.now():
            return []
        cutoff_fn = getattr(node, "first_constellation_after_retirement", None)
        if callable(cutoff_fn):
            first = cutoff_fn()
            rows = [(t, obs) for t, obs in rows if t >= first]
        return rows

    def _constellation_overhead_poses(self, since: float, *, min_markers: int = 2) -> list[tuple[float, np.ndarray]]:
        from tatbot_session.constellation import align_reference_to_overhead

        ref = self._active_constellation_ref()
        if ref is None:
            return []
        plane_normal = self.used()[:3, 2] if getattr(self, "camera", None) is not None else None
        poses: list[tuple[float, np.ndarray]] = []
        for t, obs in self._fresh_constellation_obs(since):
            shared = {m: obs.corners_base[m] for m in ref.corners_base if m in obs.corners_base}
            if len(shared) < min_markers:
                continue
            aligned = align_reference_to_overhead(ref, shared, plane_normal=plane_normal)
            if aligned is None:
                continue
            t_mat = np.eye(4, dtype=float)
            t_mat[:3, :3], t_mat[:3, 3] = aligned
            poses.append((t, t_mat))
        return poses

    @staticmethod
    def _median_se3(poses: list[np.ndarray]) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        base_rot = poses[0][:3, :3]
        rotvecs = np.array([Rotation.from_matrix(base_rot.T @ p[:3, :3]).as_rotvec() for p in poses])
        out = np.eye(4, dtype=float)
        out[:3, :3] = base_rot @ Rotation.from_rotvec(np.median(rotvecs, axis=0)).as_matrix()
        out[:3, 3] = np.median([p[:3, 3] for p in poses], axis=0)
        return out

    def _constellation_delta(self, t_now: np.ndarray, points: np.ndarray) -> tuple[float, float, float]:
        used = self.used()
        slid = getattr(self, "slid", np.eye(4, dtype=float))
        step = t_now @ np.linalg.inv(slid)
        pts = np.atleast_2d(np.asarray(points, float))[:, :2]
        at = used @ np.c_[pts, np.zeros(len(pts)), np.ones(len(pts))].T
        diff = (step @ at - at)[:3]
        shift = float(np.max(np.linalg.norm(diff, axis=0)))
        rise = float(np.max(np.abs(used[:3, 2] @ diff)))
        turn = float(geometry.rotation_angle(slid, t_now))
        return shift, rise, turn

    def _moved_by_constellation(self, points: np.ndarray) -> str:
        since = max(getattr(self, "overhead_at", 0.0), getattr(self, "_wrist_led", -np.inf),
                    getattr(self, "_still_from", -np.inf))
        poses = self._constellation_overhead_poses(since)
        if not poses:
            return ""
        t_now = self._median_se3([p for _, p in poses[-self.WATCH_POSES:]])
        shift, rise, turn = self._constellation_delta(t_now, points)
        page = self.stack["page"]
        stop = self._track_stop_m()
        shift_lim = stop or float(page.get("replan_translation_m", 0.050))
        rot_lim = self.MOVED_RAD if stop else float(page.get("replan_rotation_rad", self.MOVED_RAD))
        if shift <= shift_lim and turn <= rot_lim and rise <= self.WATCH_RISE_M:
            return ""
        return (f"constellation overhead reads the sheet {shift * 1e3:.1f} mm, "
                f"{rise * 1e3:+.1f} mm normal, {np.degrees(turn):.1f} deg from the page")

    def refresh_page(self, program: dict, ledger, op_id: str = "") -> None:
        """Set the page up again (_reacquire, then _kept_page) when the sheet moved since this run set it up: first in
        every stroke's loop, before the watch or a hover moves the arm over it. With the print's markers kept, by them
        (_watch_marks), never the overhead's pose, whose tilt and height are a plane's over a curved skin: a still
        forearm's read 5.4 mm, 13.8 deg (2026-10-19). A page without them (a mock's) is judged by its pose, past
        page.replan_*."""
        page = self.stack["page"]
        if page["source"] == "fixed" or self.camera is None or self._static():
            return
        if peel_why := self._take_peel_stop():
            self._afresh = True
            self._reacquire_move(program, ledger, peel_why, op_id)
            return
        if self._is_constellation_active(program):
            if why := self._moved_by_constellation(self._drawing(program)):
                self._reacquire_move(program, ledger, why, op_id)
            return
        if self.marks is not None:
            return self._watch_marks(program, ledger, op_id)
        if why := self._moved_by_pose():
            self._reacquire_move(program, ledger, why, op_id)

    def _moved_by_pose(self) -> str:
        """What the overhead's newest pose of the sheet says of a move from where the page was set up, past
        page.replan_* (a page without the print's markers kept), or ""."""
        page, newest = self.stack["page"], self.node.camera_page(self.arm)
        if newest is None:
            return ""
        cam, now = self.page_overhead(), self._overhead_now(newest[0])
        shift, turn = float(np.linalg.norm(now[:3, 3] - cam[:3, 3])), geometry.rotation_angle(cam, now)
        if shift <= page["replan_translation_m"] and turn <= page["replan_rotation_rad"]:
            return ""
        return (f"the overhead reads the sheet {shift * 1e3:.1f} mm, {np.degrees(turn):.1f} deg (by its pose) from "
                "where the page was set up, past page.replan_*")

    def _risen_or_tilted(self) -> str:
        """Immediate normal rise (past WATCH_RISE_M) or out-of-plane tilt (past MOVED_RAD, two readings at least) by
        the overhead's newest marker moves, or ""."""
        moves = self._mark_moves()
        moved = _median_move(moves)
        if moved is not None and abs(moved[3]) > self.WATCH_RISE_M:
            return (f"the print's markers read the sheet {moved[3] * 1e3:+.1f} mm along its normal, past "
                    f"{self.WATCH_RISE_M * 1e3:.0f} mm")
        if len(moves) >= 2 and (tilt := geometry.tilt_rad(geometry.median_slope(moves))) > self.MOVED_RAD:
            return (f"the print's markers read the sheet tilted {np.degrees(tilt):.1f} deg, past "
                    f"{np.degrees(self.MOVED_RAD):.0f} deg")
        return ""

    def _moved_by_marks(self, points: np.ndarray) -> str:
        """What the overhead's readings of the print's markers say of the sheet as _watch_marks judges it, without
        acting on it: a rise past WATCH_RISE_M, a tilt past MOVED_RAD, or a move the watch has fired or not yet held at
        `points` (the drawing's box); "" for neither, or with no markers kept."""
        if not self.marks:
            return ""
        if why := self._risen_or_tilted():
            return why
        verdict, why = self._sheet_watch_at(points)
        return "" if verdict is None else f"the print's markers read the sheet {why}"

    def moved_off_work(self) -> str:
        """What the overhead read of the sheet moving while the arm stood off the work, at the palette (cap.Cycle.back,
        before a dip's return to the page standoff), judged as refresh_page judges it at the next stroke: by the print's
        markers at the drawing the set-up watched, else by the overhead's pose; "" when it read no move, or watches
        none (a fixed page, a page set up from nothing the overhead measured)."""
        page = self.stack["page"]
        if page["source"] == "fixed" or self.camera is None or self._static():
            return ""
        if peel_why := getattr(self, "_peel_reacquire_why", ""):
            return peel_why
        if self._is_constellation_active():
            pts = self._watch_pts if self._watch_pts is not None else np.zeros((1, 2))
            return self._moved_by_constellation(pts)
        if self.marks is not None:
            return "" if self._watch_pts is None else self._moved_by_marks(self._watch_pts)
        return self._moved_by_pose()

    WAIT_S, CLEAR_S = 15, 3   # a move not yet held page.track.watch hold_s waits this long; with no reading of the
    # markers in CLEAR_S of it the arm clears the overhead's view (it hides the print)

    def _watch_marks(self, program: dict, ledger, op_id: str) -> None:
        """Set up again for a rise past WATCH_RISE_M, a tilt past MOVED_RAD, or a move _waited reads. A drift is
        _follow_marks'. A page the wrist placed blind takes its reference once three readings come in follow_s."""
        if self.marks == {}:
            if geometry.window(self._marks(self.marked_at), self._watch()["follow_s"]):
                self._rebase(ledger, "the overhead reads the print again", op_id)
            return
        if why := self._risen_or_tilted():
            return self._reacquire_move(program, ledger, why, op_id)
        verdict, why = self._waited(program, ledger, op_id)
        if verdict is not None and not self.stopping():
            self._reacquire_move(program, ledger, f"the print's markers read the sheet {why}", op_id)

    HOVER_WATCH_S = 10   # a hover stop this long (a view cleared for the overhead, a rehover): the watch judges again

    def _moved_meanwhile(self, program: dict, began: float, op_id: str) -> bool:
        """After a hover stop since `began` that lasted HOVER_WATCH_S, whether the overhead's readings read the sheet
        moved as _watch_marks judges it (a rise past WATCH_RISE_M, a move fired or not yet held): the stroke's loop then
        goes round again from refresh_page before it goes down, not on the judgement from before the hover. On
        2026-10-24 a forearm moved 45 mm under the pen: its hover cleared the view and waited 41 s, the readings that
        came in meanwhile read the move, and the stroke went down 18 mm off it (the mid-stroke stop lifted it)."""
        if not self.marks or self.clock.now() - began < self.HOVER_WATCH_S:
            return False
        if not self._moved_by_marks(self._drawing(program)):
            return False
        self.event(Event.KIND_PAGE, "track: the overhead read the sheet move during the hover: judged again before the "
                   "stroke goes down", op_id)
        return True

    # _sheet_watch, a move not yet held waited out up to WAIT_S, the pen lifted and the machine off (MARKS_S more from a
    # cleared view: a lifted pen hid the right forearm's print before every stroke, 2026-10-20), back to ready from there
    # unless it lasts. Still pending at the end is a move.
    def _waited(self, program: dict | None, ledger, op_id: str = "") -> tuple[str | None, str]:
        verdict, why = self._sheet_watch(program)
        if verdict != "pending":
            return verdict, why
        self.machine_off()
        self.lift_off("lift while the overhead reads the sheet", ledger)
        self.event(Event.KIND_PAGE, f"the print's markers read the sheet {why}: waiting up to {self.WAIT_S} s for it to "
                   "stay there or come back", op_id)
        at, cleared, until = self.clock.now(), False, self.clock.now() + self.WAIT_S
        while verdict == "pending" and self.clock.now() < until and not self.stopping():
            if not cleared and self.clock.now() >= at + self.CLEAR_S and not self._timed_moves(at):
                self.clear_view(ledger)
                cleared, until = True, max(until, self.clock.now() + self.MARKS_S)
            self.clock.sleep(1.0)
            verdict, why = self._sheet_watch(program)
        if cleared and verdict is None and not self.stopping():
            self.go_ready(ledger)
        return verdict, why

    def _sheet_watch(self, program: dict | None) -> tuple[str | None, str]:
        """geometry.sheet_watch at the drawing from the page (_followed); its total page.track.watch's on a curved
        page, page.replan_* on a flat one."""
        return self._sheet_watch_at(self._drawing(program))

    def _sheet_watch_at(self, points: np.ndarray) -> tuple[str | None, str]:
        """_sheet_watch at `points`, page metres (the drawing's box)."""
        page, cfg = self.stack["page"], self._watch()
        total = ((cfg["total_m"], cfg["total_rad"]) if self._curved() else
                 (page["replan_translation_m"], page["replan_rotation_rad"]))
        return geometry.sheet_watch(self._timed_moves(max(self.marked_at, self._wrist_led)), points,
                                    self._followed(), total, cfg)

    # The move the page has followed since setup (slid), 3 x 3 in its plane: the markers' moves' frame.
    def _followed(self, page=None) -> np.ndarray:
        page = self.used() if page is None else page
        setup_slid = np.asarray(getattr(self, "_setup_slid", np.eye(4)), float)
        slid_rel = self.slid @ np.linalg.inv(setup_slid)
        return (np.linalg.inv(page) @ slid_rel @ page)[np.ix_([0, 1, 3], [0, 1, 3])]

    def _drawing(self, program: dict | None) -> np.ndarray:
        """The drawing's box's corners and centre (page metres), where a move of the sheet is measured."""
        centre, half = geometry.program_box(program) or (np.zeros(2), np.zeros(2))
        return centre + half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, 0]])

    # The overhead's watch starts again from the sheet as it reads it now, the page in use standing for it: its markers
    # (_mark_reference) and poses over the newest page.track.watch follow_s, no slide followed since; a page row keeps
    # it.
    def _rebase(self, ledger, why: str, op_id: str = "") -> None:
        since = (now := self.clock.now()) - self._watch()["follow_s"]
        poses = self.node.measured_pages(self.arm, since)
        self.overhead = _median_pose(self.page_overhead(), poses) if poses else self.page_overhead()
        if self.tracker is not None:
            self.tracker.rebased()
        self.slid, self.overhead_at = np.eye(4), now
        self._mark_reference(since)
        self.placed = self.placed and self._place(self.camera @ self.correction, self.marks)
        self.page_record.update(overhead=self.overhead.tolist(), slid=self.slid.tolist())
        ledger.append("page", self.arm, page=self.page_record, workspace=self.workspace())
        self.event(Event.KIND_PAGE, f"track: {why}: its watch starts from the sheet as it reads it now", op_id)

    def guarded(self, traj, guard: int = names.GUARD_TIP_LAG) -> tuple[str, str, np.ndarray | None]:
        """Run a touch plan under a driver guard; returns (status, text, trip joints when it tripped). The
        tip-lag guard is armed at the first TOUCH knot, after the fast leg's own lag has decayed. The probe
        has no such false trips: its guard is armed at rest before the plan starts, so a probe that is silent
        or already triggered stops nothing but the start (status "refused"). The guard's own latch is
        unlatched here; self.touch_stop is the last knot reached."""
        probe = guard == names.GUARD_PROBE
        ours = names.LATCH_GUARD_PROBE if probe else names.LATCH_GUARD_TIP_LAG
        rows = np.flatnonzero(np.asarray(traj.phase) == P.PHASE_TOUCH)
        t_arm = float(traj.t[rows[0]]) if len(rows) and not probe else 0.0
        armed = {"done": probe}
        self.touch_stop = 0

        def tick(i: int) -> None:
            if not armed["done"] and traj.t[i] >= t_arm:
                armed["done"] = True
                self.io.write(guard_mode=guard)
            self.touch_stop = i
            self.feedback(phase=int(traj.phase[i]))

        try:
            if probe:
                self.io.write(guard_mode=guard)
                self.io.wait(lambda: self.io.latched or self.io.safety.get("guard_mode") == guard, 1.0)
            status, _, text = (("latched", 0, self.io.latch_text()) if self.io.latched
                               else self.io.execute(traj, should_stop=self.stopping, on_tick=tick))
        finally:
            stopped = self.io.latched and self.io.latch_reason == ours
            tripped = stopped and (not probe or self.io.flag("guard_tripped"))
            q_trip = self.io.trip_joints() if tripped else None
            refusal = self.probe_refusal() if stopped and not tripped else ""
            self.io.write(guard_mode=names.GUARD_NONE)
            self._snag = names.GUARD_NONE
        if stopped:
            ok, why = self.io.unlatch()
            if not ok:
                raise RuntimeError(f"unlatch after the touch {'trip' if tripped else 'guard'}: {why}")
        if tripped:
            return "tripped", text, self.io.measured() if q_trip is None else q_trip
        return ("refused", refusal, None) if stopped else (status, text, None)

    def probe_refusal(self) -> str:
        """Why the probe guard held without a touch (the driver's log line has it too)."""
        if self.io.flag("probe_triggered"):
            return "the probe guard held: the probe read triggered when armed (still touching, or a broken wire)"
        return "the probe guard held: no fresh probe frame (is the probe relay up, and the stack up with --probe?)"

    def refine_contact(self, samples, normal) -> dict | None:
        """First contact from a touch's recordings, three ways: the tip height along the page normal by FK
        (encoders; right until the arm and mount start to give), the tip force along the tool from the
        joint torques (its ramp extrapolated to zero, geometry.first_contact), and the overhead EE
        fiducial against FK of the same frame (the gap opens when the EE stops and the encoders do not,
        geometry.fiducial_contact_time). Returns the fused offset of first contact over the trip with
        each estimate, or None when neither found one."""
        from tatbot_description import names as dnames

        samples = samples[::4]   # 400 Hz joint states; 100 Hz is plenty for a 0.2 mm/s descent
        if len(samples) < 20:
            return None
        heights = np.array([float(self.kin.fk(q)[:3, 3] @ normal) for q, _, _ in samples])
        forces = [geometry.tip_force_along_tool(self.kin, q, tau) for q, tau, _ in samples]
        estimates = []
        force = geometry.first_contact(heights, forces, nominal_n_m=float(self.motion["touch"].get("give_n_m", 1500.0)))
        if force is not None:
            estimates.append(("force", force["offset_m"], 0.0006 if force["method"] == "fit" else 0.001))
        fid = None
        ee = getattr(self.io, "ee_samples", [])
        if len(ee) >= 16:
            ts = np.array([s[2] for s in samples])
            frame = dnames.EE_TRACKING_FRAME.format(arm=self.arm)
            et = np.array([e[0] for e in ee])
            inside = (et >= ts[0]) & (et <= ts[-1])
            if inside.sum() >= 16:
                idx = np.clip(np.searchsorted(ts, et[inside]), 0, len(ts) - 1)
                gap = [float((ee_p - self.kin.frame(samples[i][0], frame)[:3, 3]) @ normal)
                       for (_, ee_p, _), i in zip([e for e, k in zip(ee, inside, strict=True) if k], idx, strict=True)]
                fid = geometry.fiducial_contact_time(et[inside], gap)
                if fid is not None:
                    h_c = float(np.interp(fid["t_c"], ts, heights))
                    sigma = max(0.0003, float(np.std(gap)) / np.sqrt(fid["after"]))
                    estimates.append(("fiducial", h_c - heights[-1], sigma))
        top = float(self.motion["touch"].get("first_contact_max_m", 0.005))
        estimates = [e for e in estimates if -0.001 <= e[1] <= top]   # further from the trip is no contact estimate
        if not estimates:
            return None
        w = np.array([1.0 / s ** 2 for _, _, s in estimates])
        offset = float(np.sum(w * np.array([o for _, o, _ in estimates])) / w.sum())
        return {"offset_m": offset, "sigma_m": float(1.0 / np.sqrt(w.sum())),
                "estimates": [{"name": n, "offset_m": o, "sigma_m": s} for n, o, s in estimates],
                "force": force, "fiducial": fid, "method": "+".join(n for n, _, _ in estimates),
                "stiffness_n_m": (force or {}).get("stiffness_n_m", 0.0), "rise_n": (force or {}).get("rise_n", 0.0)}

    def page_touches(self, points_xy, ledger=None, known: bool = False) -> list[np.ndarray]:
        """A guarded descent at each point; a trip counts once another meets it. The guard's contact force,
        read from the joint torques, also trips with nothing under the pen (a joint's stiction winding up
        at 0.2 mm/s ramps it like the paper does: two of three touches, 13 mm over the page, 2026-10-03).
        So each trip is followed by a descent from touch.confirm_back_m over the lowest trip so far: the
        page stops it again within confirm_tol_m, while a trip in the air leaves room and the next goes lower.
        A trip the arm's own cables cause repeats at the same pose (three at one touch, 2026-10-03), so each
        confirming descent turns the tool confirm_turn_deg about its axis, alternating sides: every joint and
        the cables' pull change, the page does not. Once the paper is known (`known`: the prior is where the
        last accepted touches tripped; or this run's first accepted touch), a descent starts known_above_m over
        it and a trip more than known_band_m over it is in the air and not counted. A flat page's: a curved page's holds
        are its strokes' own (_stroke_hold)."""
        from tatbot_motion import plan_touch

        if self.camera is None:
            raise RuntimeError("no page pose known")
        cam = self.camera
        touch = self.motion["touch"]
        above = float(touch.get("start_above_m", 0.010))
        heading, contacts, self._hop_from = self.tcp(), [], None   # every touch's heading: the turns never add up
        paper = {"known": known, "level": 0.0}   # the paper's trip height over the prior page, once known
        points = [np.asarray(p, float) for p in points_xy]
        for i, xy in enumerate(points):
            trips, seen = [], []   # the trips that count, and every trip, as tip heights over the prior page (m)
            gauged = self._gauge_point(i, xy, paper, above, heading, ledger)
            if gauged is not None:   # page.height.gauge use: the gauge is the touch ([]: no steady reading there)
                contacts += gauged
                if i == len(points) - 1:   # the holds before it lift on the way to the next (_hold_travel)
                    self.lift(f"touch {i} lift", ledger)
                continue
            while True:
                prior = cam @ self.prior_correction
                start_above, start = self._touch_start(prior, xy, trips, len(seen), paper, heading)
                traj = self.knots(plan_touch(q_seed=self.io.seed(), start_base_from_tcp=start,
                                             direction=-prior[:3, 2], max_travel_m=float(touch["max_travel_m"]),
                                             kin=self.kin, motion=self.motion, prior_distance_m=start_above))
                self.io.record(True)
                try:
                    status, text, q_trip = self.guarded(traj)
                finally:
                    samples = self.io.record(False)
                if status == "tripped":
                    q_arr = self.io.measured() if q_trip is None else q_trip
                    contact = self.kin.fk(q_arr)
                    seen.append(float((contact[:3, 3] - prior[:3, 3]) @ prior[:3, 2]))
                    self._trip_snapshot(f"{i}-{len(seen)}", q_arr)
                    if not self._trip_met(i, trips, seen, paper):
                        self.lift(f"touch {i} lift", ledger)   # never plan the next descent from a loaded trip
                        continue
                    contacts.append(self._record_touch(i, xy, q_arr, contact, samples, prior[:3, 2], trips,
                                                       paper["level"] - seen[-1]))
                    self.lift(f"touch {i} lift", ledger)
                    break
                self._touch_held(i, status, text, ledger)
        return contacts

    def _touch_held(self, i: int, status: str, text: str, ledger=None) -> None:
        """A descent that ended without a trip: none within max_travel_m is an error, a cancel stops the run, a
        latch waits for the operator's decision (a LAND lands); the descent is then tried again."""
        if status == "ok":
            raise RuntimeError(f"touch {i} did not trip within {self.motion['touch']['max_travel_m'] * 1000:.0f} mm")
        if status == "cancelled" and not self.land_requested:
            raise Cancelled()
        if status != "cancelled":
            self.event(Event.KIND_LATCHED if status == "latched" else Event.KIND_ERROR, f"touch {i}: {text}")
        if self.wait_decision("latched", ledger=ledger) == rules.LAND:
            self.land()

    def _touch_start(self, prior, xy, trips: list, tries: int, paper: dict, heading) -> tuple[float, np.ndarray]:
        """Where a descent starts, over the prior page: confirm_back_m over the lowest trip that counts, else
        known_above_m over the known paper, else start_above_m; turned confirm_turn_deg about the tool's axis,
        alternating sides, from the second descent on."""
        touch = self.motion["touch"]
        if trips:
            above = min(trips) + float(touch.get("confirm_back_m", 0.003))
        elif paper["known"]:
            above = paper["level"] + float(touch.get("known_above_m", 0.004))
        else:
            above = float(touch.get("start_above_m", 0.010))
        side = 0.0 if not tries else (1.0 if tries % 2 else -1.0)
        turn = geometry.rpy_matrix([0.0, 0.0, 0.0], [0.0, 0.0, side * np.radians(float(touch.get("confirm_turn_deg", 20.0)))])
        return above, geometry.tool_down_pose(prior, xy, above, heading) @ turn

    def _trip_met(self, i: int, trips: list, seen: list, paper: dict) -> bool:
        """Judges the newest trip (seen[-1]); True once enough trips lie within touch.confirm_tol_m of the
        lowest that counts: two when the paper is known, three otherwise (two trips in the air met within
        1.3 mm, 2026-10-03). Refuses the touch after touch.confirm_trips."""
        touch = self.motion["touch"]
        tol, band = float(touch.get("confirm_tol_m", 0.0025)), float(touch.get("known_band_m", 0.003))
        over = seen[-1] - paper["level"]
        if paper["known"] and over < -band:
            paper["known"] = False
            self.event(Event.KIND_PAGE, f"touch {i}: a trip {over * 1e3:+.2f} mm under the known paper: it is not "
                       "where the last touches found it; searching for it")
        counted = not paper["known"] or over <= band
        if counted:
            trips.append(seen[-1])
        near = [h for h in trips if h - min(trips) <= tol] if trips else []
        if len(near) >= (2 if paper["known"] else 3):
            paper["known"], paper["level"] = True, float(np.mean(near))
            return True
        heights = ", ".join(f"{h * 1e3:+.2f}" for h in seen)
        if len(seen) >= int(touch.get("confirm_trips", 6)):
            raise RuntimeError(f"touch {i}: no paper in {len(seen)} trips ({heights} mm over the page prior"
                               + (f", the known paper at {paper['level'] * 1e3:+.2f}" if paper["known"] else "")
                               + "): the guard is tripping in the air")
        self.event(Event.KIND_TOUCH, f"touch {i}: trips at {heights} mm over the page prior"
                   + ("" if counted else f" (the last {over * 1e3:+.2f} over the known paper {paper['level'] * 1e3:+.2f}: in "
                      "the air, not counted)") + "; again")
        return False

    def _trip_snapshot(self, name: str, q) -> None:
        """The wrist D405's colour and raw depth at a trip, with the joints (touches/<name>.png and .npz): the
        witness of whether the pen met the paper, which the guard's force cannot tell (2026-10-03). Real
        hardware with the wrist camera only; a failed capture is reported and the touches go on."""
        self._wrist_frames(name, q, 1)

    def wrist_camera(self, serial: str):
        """The wrist D405 with depth; stack.yaml wrist_tap republishes each grab_both's last frames on the tatbot bus
        for the demo viewer, and opens its preview cameras while this one is open (scripts/lib/wrist_tap.py: display
        only, off at its first error)."""
        if self.wrist_port is not None:
            return self.wrist_port.open(self)
        from tatbot_bridge import stack

        from tatbot_session import inspect as ins

        shared = {"repo": self.repo, "arm": self.arm, "open_bus": lambda: stack.open_bus(stack.bus_endpoint()),
                  "run_id": getattr(self.run_dir, "name", "")}
        tap = ins.wrist_tap.factory(self.stack.get("wrist_tap"), frames=(ins.camera_frame(self.arm),
                                    ins.camera_frame(self.arm, "depth")), **shared)
        opener = functools.partial(ins.open_wrist_camera, stack=self.stack, depth=True)
        preview = ins.wrist_tap.previews(self.stack.get("wrist_tap"), **shared, open_camera=opener)
        return opener(serial, tap=tap, preview=preview)

    def idle_feed(self):
        """Both wrist D405s on the demo viewer between readings (stack.yaml wrist_tap.idle, wrist_claim.IdleFeed):
        opened as previews once no reading has claimed them for `quiet_s` and the rig is awake, closed at the next
        claim. None off real hardware, when the tap or the feed is off, with none of its cameras on this arm, or
        with an owner streaming the cameras (wrist_source.mode owner: nothing here opens a device to let go of)."""
        import wrist_cameras
        from tatbot_bridge import stack
        from tatbot_cli import rig

        from tatbot_session import inspect as ins

        tap = self.stack.get("wrist_tap") or {}
        idle = tap.get("idle") or {}
        if (self.stack["hardware"] != "real" or not tap.get("enabled") or not idle.get("enabled")
                or ins.wrist_source(self.stack)["mode"] == "owner"):
            return None
        mounted = {camera["role"] for camera in wrist_cameras.mounted_for_arm(self.repo, self.arm)}
        cameras = [role for role in idle.get("cameras") or () if role in mounted]
        if not cameras:
            return None
        start = ins.wrist_tap.previews(
            {"enabled": True, "preview": {**(tap.get("preview") or {}), "cameras": cameras}},
            repo=self.repo, arm=self.arm, open_bus=lambda: stack.open_bus(stack.bus_endpoint()),
            open_camera=functools.partial(ins.WristCamera, depth=True, claim=False))
        return ins.wrist_claim.IdleFeed(start, quiet_s=float(idle.get("quiet_s", ins.wrist_claim.QUIET_S)),
                                        asleep=lambda: rig.asleep() is not None)

    # A setup's wrist D405 opens once, at its first reading, and stays open to the goal's end or the tracker
    # (track.Tracker.start). Opened at each one it cost ~2 s (the pipeline and 30 frames of auto exposure) at each of a
    # setup's 14-23 readings, and writing a reading's 50 files 1.0-1.3 s more (2026-10-20).
    def setup_camera(self):
        if self._cam is None:
            self._cam = self.wrist_camera("")   # stack.yaml's (ins.configured_serial)
        return self._cam

    def take_camera(self):
        cam, self._cam = self._cam, None
        return cam

    def _close_camera(self) -> None:
        if (cam := self.take_camera()) is not None:
            cam.close()

    # The setup's work in the background (frames written, _wrist_frames; readings' prints, _hold_tip), waited for and
    # each print put into its reading before the holds place the page, the tracker reads their frames, or the goal ends.
    def _settle(self) -> None:
        later, self._later = self._later, []
        for read, futures in later:
            if any(future.cancelled() for future in futures):   # a touch's reading a later one superseded
                continue
            results = [future.result() for future in futures]
            if read is None or read.get("unused"):
                continue
            outs = [out for out, _, _ in results]   # each camera's (_hold_tip), the session camera's first
            read["print_seen"] = sorted({int(i) for _, marks, _ in results for i in marks})   # said when no placement
            read["print_support"] = [support for _, _, support in results]
            if len(outs) > 1:
                read["print_cameras"] = outs
            read["print"] = result = self._one_vote(self._voters(read, results))
            if (result or {}).get("lifted") and result.get("accepted"):
                self.event(Event.KIND_PAGE, f"touch {read['touch']}: the page's map kept {result['map_markers']} of "
                           f"the print's markers; their own depth places it by {result['markers']} "
                           f"({result['rms_m'] * 1e3:.2f} mm rms)")
            if not (result or {}).get("accepted"):
                seen = read.pop("print_seen")
                self.event(Event.KIND_PAGE, f"touch {read['touch']}: its frames place no print: " + (
                    f"decoded {seen}" if seen else "no marker of it decoded") + ("" if result is None else
                    f", {result['markers']} kept their shape ({result['ids']}, {result['rms_m'] * 1e3:.2f} mm rms)"
                    + (", one alone farther from the page than a misread reaches" if result["markers"] == 1 else "")))

    def _wrist_frames(self, name: str, q, count: int, every: bool = False) -> tuple[list, list, dict] | None:
        """`count` colour and raw depth frames from the wrist D405 taken from now, the first written behind as
        touches/<name>.png and .npz with the joints q (with `every`, each further frame too, as
        touches/<name>/<k>.jpg and touches/<name>/<k>.npz); None without the real wrist (sensing.wrist), without the wrist camera, or when the
        capture fails (reported: the camera opens afresh at the next reading)."""
        if not self.wrist_on():
            return None
        try:
            cam = self.setup_camera()
            colors, _ = cam.grab_both(count, fresh=True)
        except RuntimeError as error:
            self._close_camera()
            self.event(Event.KIND_ERROR, f"wrist frames {name}: {error}")
            return None
        depths, meta = list(cam.raw_depth), cam.depth_metadata
        self._later.append((None, [self._writes.submit(self._write_frames, self.run_dir / "touches", name, colors,
                                                       depths, np.asarray(q, float), meta, every, self.clock.utc())]))
        return colors, depths, meta

    def wrist_on(self) -> bool:
        """Whether the setup reads the real wrist D405 (page.locate.wrist, a run directory to keep its frames)."""
        return (self.run_dir is not None and self.sensing.wrist == "real"
                and bool((self.stack["page"].get("locate") or {}).get("wrist")))

    def _further_frames(self, name: str | None, q, count: int, every: bool = False, *,
                        allow_uncalibrated: bool = False) -> list:
        """(view, its open camera, (colours, raw depths, meta)) of each further wrist camera page.locate.cameras
        names (track.views) that the session camera's preview has open (track.view_camera): `count` frames taken from
        now, with `name` written behind as touches/<role>/<name>.png and .npz (the tracker's seed reads the session
        camera's, touches/gauge-*.npz). A camera that fails a grab is said and left out; the session camera's goes on."""
        roles = (self.stack["page"].get("locate") or {}).get("cameras") or []
        path = gauge.calibration_path(self.arm)
        if self._cam is None or not roles or (not allow_uncalibrated and not path.exists()):
            return []
        cal = self._constellation_primary_cal() if allow_uncalibrated else json.loads(path.read_text())
        out = []
        for view in track.views(self, roles, cal):
            if (other := track.view_camera(self._cam, view)) is None:
                continue
            try:
                colors, _ = other.grab_both(count, fresh=True)
            except RuntimeError as error:
                self.event(Event.KIND_PAGE, f"{view['role']} frames {name or ''}: {error}; the session camera's alone")
                continue
            depths, meta = list(getattr(other, "raw_depth", []) or []), getattr(other, "depth_metadata", None)
            if name is not None and self.run_dir is not None:
                self._later.append((None, [self._writes.submit(
                    self._write_frames, self.run_dir / "touches" / view["role"], name, colors, depths,
                    np.asarray(q, float), meta, every, self.clock.utc())]))
            out.append((view, other, (colors, depths, meta)))
        return out

    @staticmethod
    def _write_frames(out, name: str, colors, depths, q, meta, every: bool, utc: float | None = None) -> None:
        import cv2

        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / f"{name}.png"), colors[0])
        npz = out / f"{name}.npz"
        np.savez_compressed(npz, depth_raw=depths[0], q=q, meta=json.dumps(meta))
        if utc is not None:
            os.utime(npz, (utc, utc))
        if every:   # the rest of the series, to read each frame again offline: touches/<name>/<k>.npz and .jpg
            (out / name).mkdir(exist_ok=True)
            for k in range(1, len(colors)):
                cv2.imwrite(str(out / name / f"{k}.jpg"), colors[k], [cv2.IMWRITE_JPEG_QUALITY, 92])
                np.savez_compressed(out / name / f"{k}.npz", depth_raw=depths[k], q=q, meta=json.dumps(meta))

    def _gauge_mode(self) -> str:
        return str((self.stack["page"].get("height") or {}).get("gauge", "off"))

    def _gauge_limit(self) -> float:   # page.height.gauge_spread_m: a reading whose frames disagree past it is no point
        return float((self.stack["page"].get("height") or {}).get("gauge_spread_m", 0.0005))

    # A reading in one frame has no spread to judge: a hold read the skin 26.59 mm under the tip in one frame where the
    # rest read 10.3-11.7 mm in three to six, sat 23.36 mm rms off the field it bent 2.76 mm (2026-11-18).
    GAUGE_MIN_FRAMES = 2

    def _gauge_held(self, read: dict) -> bool:
        """A gauge reading a hold takes: GAUGE_MIN_FRAMES frames or more read the skin (a record without its count is
        not refused for it), agreeing within the limit."""
        return (read.get("frames", self.GAUGE_MIN_FRAMES) >= self.GAUGE_MIN_FRAMES
                and curved.disagree(read) <= self._gauge_limit())

    GAUGE_STEPS_M = (0.0, 0.004, -0.004)   # a hold's places across the page: its own, then to either side

    def _gauge_point(self, i: int, xy, paper: dict, above: float, heading, ledger=None) -> list | None:
        """page.height.gauge check or use, with the wrist gauge fitted for the fitted tool (gauge.py): the pen held
        where touch i starts, the paper's point under it by the wrist camera, recorded in page_record["gauge"]; for
        use also as the touch itself, returned in a list ([] when no reading held still). A reading whose frames
        disagree by more than page.height.gauge_spread_m (one put the paper 4 mm high, its frames 1.6 mm apart,
        2026-10-03) is taken again 4 mm to either side. None for check, or without the gauge (sensing.ready, which
        refuses a gauge measured with another tool)."""
        if self._gauge_mode() == "off" or not self.sensing.ready(self.arm):
            return None
        prior = self.camera @ self.prior_correction
        hover = paper["level"] + float(self.motion["touch"].get("known_above_m", 0.004)) if paper["known"] else above
        first_read = len(self.page_record.get("gauge", []))
        margin = 0.0
        if self._curved():   # a known paper's plane is ~2 mm off a forearm's crest: every hold at the full height
            if not first_read:   # the setup's first hold
                self._seed_hold(prior, xy)
                margin = self._overhead_height_margin()
            hover = self._hold_start(prior, xy, above, bool(first_read), i) + margin
        for side, step in enumerate(self.GAUGE_STEPS_M):
            at = np.asarray(xy, float) + [step, 0.0]
            read, hover = self._gauge_try(i, at, hover, above, prior, heading, ledger,
                                          margin=margin if step == 0.0 else 0.0, side=side)
            if read is not None and self._gauge_held(read):
                if self._curved() and self._provisional is None:
                    self._provisional = self._first_skin(prior, read)
                    foot = np.linalg.inv(prior) @ np.r_[read["point"], 1.0]
                    over, self._marks_seen = self._marks_over(prior, foot[:2]), []
                    if over is not None:   # how the overhead reads this skin (_seed_hold)
                        self.anchor_offset = float(foot[2] - over)
                        self.event(Event.KIND_PAGE, f"touch {i}: the overhead's markers read the skin "
                                   f"{-self.anchor_offset * 1e3:.1f} mm over where the gauge put it")
                break
            if read is not None:
                read["unused"] = True   # nor its print reading (_hold_page, _settle): the sheet may be moving
                self.event(Event.KIND_PAGE, f"touch {i}: the wrist gauge " + (
                    f"read the skin in {read['frames']} frame, under {self.GAUGE_MIN_FRAMES}"
                    if read.get("frames", self.GAUGE_MIN_FRAMES) < self.GAUGE_MIN_FRAMES else
                    f"'s frames disagree by {curved.disagree(read) * 1e3:.2f} mm")
                    + f" at ({at[0] * 1e3:+.1f} {at[1] * 1e3:+.1f}) mm: not used")
        else:
            self._reject_gauge_touch(first_read)
            return [] if self._gauge_mode() == "use" else None
        if self._gauge_mode() != "use":
            return None
        pose = np.asarray(read["tcp"], float).copy()
        pose[:3, 3] = read["point"]
        self.page_record["touches"].append({"xy": at.tolist(), "tcp": pose.tolist(), "q": read["q"],
                                            "contact": read["point"], "method": "wrist gauge"})
        return [np.asarray(read["point"], float)]

    def _reject_gauge_touch(self, first_read: int) -> None:
        """Mark every reading from this failed touch, including one before a step that saw no skin."""
        for read in self.page_record.get("gauge", [])[first_read:]:
            read["unused"] = True

    SEED_R_M = 0.012   # the overhead's marker corners this near a hold's foot give the skin's height there

    def _marks_over(self, prior: np.ndarray, xy) -> float | None:
        """The median height over `prior` of the overhead's marker corners within SEED_R_M of page point xy, in 3-D
        (geometry.corners_3d) as it read them when a first setup began; None with under four, or no transform."""
        base = self.node.base_from_world(self.arm)
        if base is None or not self._marks_seen:
            return None
        pts = np.concatenate([geometry.corners_3d(c) for reading in self._marks_seen for c in reading.values()])
        local = np.c_[pts, np.ones(len(pts))] @ (np.linalg.inv(prior) @ base).T
        near = local[np.hypot(*(local[:, :2] - np.asarray(xy, float)[:2]).T) < self.SEED_R_M, 2]
        return float(np.median(near)) if len(near) >= 4 else None

    def _keep_skin(self, view: dict, cam, depths, q) -> None:   # an over-centre view's, for the first curved hold
        if "over_m" in view:
            self._over_skin.append(self._skin_seen(cam, depths, q))

    def _skin_seen(self, cam, depths, q) -> dict:
        """An over-centre locate view's depth as points in the base (ros_depth.base_points), with the wrist gauge's tip
        (its calibration's, less its offset along the pen) and the tcp there in the base: _skin_over's."""
        from tatbot_cli import ros_depth

        from tatbot_session import inspect as ins

        points, _ = ros_depth.base_points(cam, depths, self.kin.frame(q, ins.camera_frame(self.arm, "depth")))
        gauged = gauge.calibration_path(self.arm)
        cal = json.loads(gauged.read_text()) if gauged.exists() else {}
        tcp = self.kin.fk(q)
        tip = None
        if cal.get("tip_cam_m") is not None:
            tip = (self.kin.frame(q, ins.camera_frame(self.arm)) @ np.r_[np.asarray(cal["tip_cam_m"], float), 1.0])[:3]
            tip = tip + float(cal.get("offset_m", 0.0)) * tcp[:3, 2]   # the gauge reads the tip over the skin less it
        return {"points": points.astype(np.float32), "tcp": tcp[:3, 3], "tip": tip}

    OVER_SEED_R_M = 0.005     # the over-centre views' depth points this near a hold's foot give the skin's height there
    OVER_SEED_POINTS = 50     # ... with this many at least (the pen's own points, 10 mm under its tip or more, left out)

    def _skin_over(self, prior: np.ndarray, xy) -> tuple[float, int] | None:
        """(the skin's height over `prior` at page point xy as the wrist gauge would put it, the points it rests on) by
        the setup's over-centre locate views (_skin_seen) in the order taken, the lowest first: the median height of
        their depth points within OVER_SEED_R_M of xy, raised by the tcp's height over the gauge's tip, from which a
        hold reads the skin. None with under OVER_SEED_POINTS."""
        inv = np.linalg.inv(prior)
        for seen in self._over_skin:
            local = seen["points"] @ inv[:3, :3].T + inv[:3, 3]
            tcp = inv[:3, :3] @ seen["tcp"] + inv[:3, 3]
            tip = tcp if seen["tip"] is None else inv[:3, :3] @ seen["tip"] + inv[:3, 3]
            near = local[(np.hypot(*(local[:, :2] - np.asarray(xy, float)[:2]).T) < self.OVER_SEED_R_M)
                         & (local[:, 2] < tip[2] - 0.010), 2]
            if len(near) >= self.OVER_SEED_POINTS:
                return float(np.median(near)) + float(tcp[2] - tip[2]), len(near)
        return None

    def _seed_hold(self, prior: np.ndarray, xy) -> None:
        """A first setup's first curved hold stands touch.start_above_m over the higher of `prior` and the skin under
        it: as the locate's over-centre views' depth puts it (_skin_over), the gauge's own camera from 40-90 mm higher
        in the hold's arm configuration; else as the overhead's markers put it (_marks_over), less the offset the last
        setup's first hold read between them and the skin. Over a skin the depth reads more than HOLD_STEP_M under
        `prior` it starts HOLD_STEP_M over where the depth puts the hold, and comes down by its readings: never lowered,
        a forearm put back 20-30 mm lower (2026-11-18) left every hold out of the gauge's reach at all its places. The
        markers' height never lowers it, and the holds measure and are held again as before (_step). On 2026-10-19 the markers read silicone 8.1-9.3 mm over the gauge's skin, then a
        live forearm 6.1: the silicone's page, still the prior, stood the forearm's first hold 7.6 mm over its skin, the
        markers would have 8.0; round a bottle (2026-10-24) the first hold stood 4.2 mm over the skin and was held again
        6.0 mm higher, 9 s."""
        if (wrist := self._skin_over(prior, xy)) is not None:
            low = -wrist[0] - self.HOLD_STEP_M   # a skin under the prior: down to HOLD_STEP_M over the depth's hold
            self._hold_low = max(self._hold_low, low) if low > 0 else min(self._hold_low, -wrist[0])
            self.event(Event.KIND_PAGE, f"the wrist's depth from over the page centre puts the skin {wrist[0] * 1e3:+.1f} "
                       f"mm over the page under the first hold ({wrist[1]} points): it stands "
                       + (f"{self._hold_low * 1e3:.1f} mm lower" if self._hold_low > 0 else
                          f"{-self._hold_low * 1e3:.1f} mm higher"))
            return
        over = self._marks_over(prior, xy)
        if over is None or self.anchor_offset is None:
            return
        skin = over + self.anchor_offset
        self._hold_low = min(self._hold_low, -skin)
        self.event(Event.KIND_PAGE, f"the overhead's markers put the skin {skin * 1e3:+.1f} mm over the page under the "
                   f"first hold (the last setup's read {-self.anchor_offset * 1e3:.1f} mm under them): it stands "
                   f"{-self._hold_low * 1e3:.1f} mm higher")

    # The holds after a curved page's first fly there open-loop and unguarded: inside the patch of the first hold that
    # read firm, each starts touch.start_above_m and HOLD_SKIN_M over that hold's own skin (_first_skin, a quadric
    # through its patch) along its normal there, and steps as any hold (_step); elsewhere HOLD_SKIN_M over the skin the
    # locate's over-centre views' depth puts there (_skin_over), else HOLD_STEP_M over the stand the last firm reading
    # needed no step at. Replayed over the last set-up of 63 curved runs (2026-10-13..20) no later hold started under
    # 9.1 mm over its field (by the stand alone 8.1), and 940 readings became 799 (1.0 mm: 766 and 9.0 mm; 2.0 mm:
    # 853). On the silicone tile (2026-10-24) the hold outside the first's patch stood 16.2 mm by the stand and was held
    # again, where the first hold, by that depth, read 9.96 mm.
    HOLD_SKIN_M = 0.0015

    # Before any of those, a later hold starts HOLD_NEAR_SKIN_M over the skin the nearest firm reading of this setup put
    # within HOLD_NEAR_M of it (_skin_near): one grid step. On the bef888 silicone (2026-10-25) the far column stood
    # ~20 mm by the stand and took two steps every row, and a resume's near column stood 4.4-5.6 mm by the first hold's
    # quadric. Replayed over 83 curved set-ups (618 later holds, 2026-10-13..25), 218 holds again became 126, starts
    # under 7 mm 52 became 27, and no hold so placed started under 6.0 mm (those holds before: 1.1 mm).
    HOLD_NEAR_M = 0.028
    HOLD_NEAR_SKIN_M = 0.0005

    def _skin_near(self, prior: np.ndarray, xy) -> tuple[float, float, int] | None:
        """(skin height over `prior`, distance, touch) of this setup's firm reading nearest xy within HOLD_NEAR_M, before
        the hold the pen stands at when one is: as the hop planned ahead from it saw (else replanned, ~1.2 s, 10-25)."""
        inv, best, at = np.linalg.inv(prior), {}, self._hop_from[0] if self._hop_from else None
        for read in self.page_record.get("gauge") or []:
            far, own = float(np.hypot(*(np.asarray(read["xy"], float)[:2] - np.asarray(xy, float)[:2]))), read["touch"] == at
            if far < self.HOLD_NEAR_M and far < best.get(own, (0, 1.0))[1] and self._firm(read):
                best[own] = (float((inv @ np.r_[read["point"], 1.0])[2]), far, int(read["touch"]))
        return best.get(False) or best.get(True)

    def _overhead_height_margin(self) -> float:
        """Margin (m) added above touch.start_above_m on the first curved hold when the page's height rests on the
        overhead alone (no wrist depth or prior touch yet), else 0: one wrist-gauge step (HOLD_STEP_M), capped at the
        overhead's stated sigma_m, so overhead height error cannot bring the tool inside the clearance bound before
        the wrist reads the skin."""
        height = self.page_record.get("height") or {}
        sources = height.get("sources") or []
        if [s.get("name") for s in sources] != ["overhead"]:
            return 0.0
        return min(self.HOLD_STEP_M, max(0.0, float(height.get("sigma_m", 0.0))))

    def _hold_start(self, prior: np.ndarray, xy, above: float, later: bool, touch: int) -> float:
        if later and (near := self._skin_near(prior, xy)) is not None:
            self.event(Event.KIND_PAGE, f"touch {touch}: starts over the skin touch {near[2]} read "
                       f"{near[1] * 1e3:.1f} mm from it, {near[0] * 1e3:+.1f} mm over the page")
            return above + near[0] + self.HOLD_NEAR_SKIN_M
        if later and self._start is not None and self._start[1].find_simplex(np.asarray(xy, float)[:2]) >= 0:
            return curved.over_field(self._start[0], prior, xy, above + self.HOLD_SKIN_M)
        if later and (wrist := self._skin_over(prior, xy)) is not None:
            return above + wrist[0] + self.HOLD_SKIN_M
        return above - self._hold_low + self.HOLD_STEP_M * later   # the next skin's unread

    @staticmethod
    def _hull(prior: np.ndarray, patch):   # the patch's convex hull over `prior`'s plane (scipy Delaunay)
        from scipy.spatial import Delaunay

        return Delaunay((np.c_[patch, np.ones(len(patch))] @ np.linalg.inv(prior).T)[:, :2])

    HOLD_HEIGHT_M = 0.002   # a curved page's hold this far from touch.start_above_m over the skin is held again there,
    HOLD_STEP_M = 0.005     # toward the skin at most this far a step, and a further step only on a reading this near
    HOLD_AIM_M = 0.0015     # where the last aimed (141 agreeing steps' readings landed -0.67 to +1.13 mm off it)
    HOLD_DOWN_STEPS = 3     # firm readings may step toward the skin this many times, plus the first hold's margin

    def _gauge_try(self, i, at, hover: float, above: float, prior, heading, ledger=None, *, margin=0.0, side=0):
        """(one hold's reading at `at`, the hover its next try starts at): `hover` over `prior`; a curved hold held
        again by _step. The holds after it start HOLD_STEP_M over where a firm reading needed no step (_hold_low).
        Its skin is watched (_setup_watch) against where the wrist's readings before put it: a try after a step,
        where the step aimed; a hold's first try, by nothing."""
        stand, aim, down = hover, None, 0
        steps = [self.HOLD_STEP_M] * self.HOLD_DOWN_STEPS
        if margin:
            steps.append(margin)
        steps.append(0.0)   # an away step remains possible after all downward steps

        def hold(height_step, expect):
            read = self._gauge_hold(i, at, stand, prior, heading, ledger)
            try:
                self._setup_watch(read, expect)
                if self._watching and side == 0 and height_step == 0 and read is not None:
                    tilt = self._hold_overlap_tilt(read)
                    if tilt is not None and tilt > self.HOLD_OVERLAP_TILT_RAD:
                        raise SheetMoved(f"touch {i}: the skin reads tilted {np.degrees(tilt):.1f} deg on the fitted "
                                         f"overlap, past {np.degrees(self.HOLD_OVERLAP_TILT_RAD):g} deg")
            except SheetMoved as moved:
                moved.finish_hold = hold_record.observe(self, read, i, at, side, height_step, prior=prior, defer=True)
                raise
            hold_record.observe(self, read, i, at, side, height_step, prior=prior)
            return read

        read = hold(0, None)
        for height_step, _ in enumerate(steps, 1):
            observed = read.get("motion_gauge", read) if read is not None else None
            step = self._step(observed, above, aim, steps[down]) if observed is not None and self._curved() else 0.0
            if not step:
                break
            stand, aim, down = stand - step, observed["height_m"] - step, down + (step > 0)
            read = hold(height_step, aim)
        if not step and observed is not None and self._firm(observed):
            self._hold_low = above - stand
        return read, stand

    def _firm(self, read: dict) -> bool:   # frames that agree, three pooled groups at least (one "agrees" with itself)
        return len(read.get("heights_m") or []) >= 3 and curved.disagree(read) <= self._gauge_limit()

    def _step(self, read: dict, above: float, aim, max_down_m: float) -> float:
        """How far a curved hold's tip goes toward the skin (negative: away) to stand `above` over it by `read`: away
        by the nearest frame on any reading, toward by it and HOLD_STEP_M at most on a firm one. On 2026-10-20's
        forearm flank frames 7.9-19.7 mm apart took the tip 8.7 mm down by their median, to 4.8-7.1 mm over the skin."""
        near, apart, h = min(read.get("heights_m") or [read["height_m"]]), curved.disagree(read), read["height_m"]
        toward = (max_down_m > 0 and near > above and h - above > self.HOLD_HEIGHT_M and self._firm(read)
                  and (aim is None or abs(h - aim) <= self.HOLD_AIM_M))
        step = near - above if near < above - self.HOLD_HEIGHT_M else min(near - above, max_down_m) * toward
        if step:
            self.event(Event.KIND_PAGE, f"touch {read['touch']}: the tip stood {h * 1e3:.1f} mm over the skin (its "
                       f"frames {apart * 1e3:.2f} mm apart, the nearest {near * 1e3:.1f}); held again "
                       f"{abs(step) * 1e3:.1f} mm {'lower' if step > 0 else 'higher'}")
        return step

    def _first_skin(self, prior: np.ndarray, read: dict):
        """A curved page's first hold's skin as a surface over `prior` (tatbot_motion.surface.PageSurface): a quadric
        through its patch and its point, along whose normals the other holds stand (_along_skin),
        and over which, read firm, they start (_hold_start); None when its patch is too small. Held square to one page
        the tool stood up to 13 deg off a forearm's skin at the corners, and 8.6 deg over read the skin ~1.1 mm higher
        (2026-10-07): the arm's error with its pose, which the pen, turned to each normal, meets too. Along the normals
        each hold is made in the pose the pen draws in there, the camera seeing the skin alike from every hold."""
        skin = self._skin_of(prior, self._patches.get(read["touch"]), read["point"])
        if skin is None:
            return None
        self._start = (skin, self._hull(prior, self._patches[read["touch"]])) if self._firm(read) else None
        tilt = max(np.degrees(np.arccos(np.clip(skin.normals_page([[x, y]])[0, 2], -1.0, 1.0)))
                   for x in (-0.012, 0.012) for y in (-0.012, 0.012))
        roll_note = " — steep roll (>15 deg): consider flattening the limb for uniform depth" if tilt > 15.0 else ""
        self.event(Event.KIND_PAGE, f"touch {read['touch']}: its skin turns up to {tilt:.1f} deg from the page 12 mm "
                   f"from the centre{roll_note}")
        return skin

    @staticmethod
    def _skin_of(prior: np.ndarray, patch, point):
        """One hold's skin as a field over `prior` (a PageSurface) through its patch and its point, or None."""
        from tatbot_motion.surface import PageSurface, fit_height

        if patch is None or len(patch) < 300:
            return None
        local = np.c_[np.r_[patch, [point]], np.ones(len(patch) + 1)] @ np.linalg.inv(prior).T
        try:
            return PageSurface(prior, fit_height(local[:, :3], np.r_[np.ones(len(patch)), 50.0], reject_m=0.001))
        except ValueError:
            return None

    @staticmethod
    def _left_out(other: dict) -> str:
        """Why a further camera's heights stayed out of a hold (gauge.WristGauge.gauge), in words."""
        off, limit = other.get("off_m"), other.get("limit_m")
        if off is None or limit is None:
            return "outside the gauge's agreement checks"
        if other.get("left_out") == "median":
            return (f"{off * 1e3:+.2f} mm from the session camera's, past page.height.gauge_spread_m "
                    f"{limit * 1e3:.2f} mm")
        return (f"{off * 1e3:+.2f} mm from the session camera's, but its frames would spread the hold's past "
                f"page.height.gauge_spread_m {limit * 1e3:.2f} mm")

    def _gauge_hold(self, i: int, xy, hover: float, prior, heading, ledger=None, frame=None) -> dict | None:
        """The pen held hover over page point xy, its wrist gauge's heights (sensing.gauge): the paper's point under the
        tip, recorded in page_record["gauge"]; None when the gauge makes out no pen and paper. On a curved page
        (page.surface.mode fitted) the gauge reads the skin under the tip (gauge.measure curved), the point stands
        along that skin's normal, and the skin about it is kept for the height field (_fit_surface)."""
        start = self._hold_pose(prior, xy, hover, heading, frame)
        self._hold_travel(i, start, ledger)
        self.clock.sleep(float(self.motion["touch"].get("settle_s", 0.5)))
        q = self.io.measured()
        local = self._curved()
        count = int(curved.config(self.stack)["frames"] if local else
                    (self.stack["page"].get("height") or {}).get("gauge_frames", 5))
        tcp = self.kin.fk(q)
        sensed = self.sensing.gauge(q, tcp, prior, curved=local, count=count, name=f"gauge-{i}")
        if sensed is None:
            why = getattr(self.sensing, "why", "")
            self._gauge_why = why
            self.event(Event.KIND_PAGE, f"touch {i}: the wrist gauge made out no pen and paper" + (f": {why}" if why else ""))
            return None
        self._gauge_why = ""
        heights, point = list(sensed.heights_m), np.asarray(sensed.point_base, float)
        stats = gauge.height_record(heights, curved=local)
        if local:   # the skin about the tip for the field, and its normal under the tip (_skin_normal)
            self._patches[i] = np.asarray(sensed.patch_base, float)
            stats["normal"] = np.asarray(sensed.normal_base, float).tolist()
            stats["normal_spread_deg"] = float(np.degrees(getattr(sensed, "normal_spread_rad", 0.0)))
            stats["tool_tilt_deg"] = float(np.degrees(np.arccos(np.clip(-tcp[:3, 2] @ prior[:3, 2], -1.0, 1.0))))
        read = {"touch": i, "t": self.clock.now(), "xy": [float(v) for v in xy], "tcp": tcp.tolist(), "q": q.tolist(),
                "point": point.tolist(), **stats,
                **({} if getattr(sensed, "pen_seen", True) else {"pen_seen": False})}
        if getattr(sensed, "motion_heights_m", None) is not None:
            read["motion_gauge"] = {"touch": i, **gauge.height_record(sensed.motion_heights_m, curved=local)}
        for other in sensed.further:   # the further cameras' heights: in the hold's when they agree with its own
            hs, role = other["heights_m"], other["view"]["role"]
            read.setdefault("cameras", {})[role] = {"height_m": float(np.median(hs)) if hs else None, "used": other["used"]}
            if not other["used"]:
                self.event(Event.KIND_PAGE, f"touch {i}: {role} " + (f"puts the paper {np.median(hs) * 1e3:.2f} mm under "
                           f"the tip, {self._left_out(other)}: its heights left out" if hs else "made out no pen and paper"))
        if (by := getattr(sensed, "by", None)) is not None:
            read["by"] = by[0]
            self.event(Event.KIND_PAGE, f"touch {i}: the session camera's frames stand {by[1] * 1e3:.2f} mm apart and "
                       f"{by[0]}'s agree: a still sheet it sees edge on, read by {by[0]}")
        self._hold_tip(read, sensed.raw, q, prior, local, sensed.further)
        self.page_record.setdefault("gauge", []).append(read)
        self.event(Event.KIND_PAGE, f"touch {i}: the wrist gauge puts the paper {read['height_m'] * 1e3:.2f} mm "
                   "under the tip, at "
                   f"({point[0]:.4f} {point[1]:.4f} {point[2]:.4f}) m ({len(heights)} frames, spread "
                   f"{read['spread_m'] * 1e3:.2f} mm)" + ("" if read.get("pen_seen", True) else
                                                         "; no frame showed the pen: read at its fitted place"))
        return read

    HOP_TURN_RAD = 0.01   # a hold whose pen turns farther from the one the pen stands at is lifted off and travelled to
    # the pen this near the stand its hold's travel commanded stands there still: a settle moves a joint an encoder count
    # (0.38 mrad), up to 0.31 mm at the tip, after 29 of 2026-10-20's 56 holds; a lift moves it touch.lift_m
    HOP_AT_M = 0.002

    def _hold_travel(self, i: int, start: np.ndarray, ledger=None) -> None:
        """The pen to gauge hold i's stand `start`. From another hold's stand (_hop_from, which lift() clears;
        page_touches puts that hold's lift off), in one move up and over onto it, again from where a
        latch stopped it: tatbot_motion.hop_via, rising touch.lift_m out along the page's normal at either end (_up).
        Between the 2026-10-20 tattoo's holds a lift, a ~1 s stop and a travel down took 8.4-11.5 s and three of the
        arm's stick-slip starts and stops; the hop takes 5.0-6.7 s and one. A hop the planner refuses, that would pass
        nearer the page than either end, whose pen turns past HOP_TURN_RAD, or from a pen HOP_AT_M off that stand lifts
        off the hold first and travels as before, and says why. A hold's own steps and tries aside travel straight.
        The first hold on a page set up afresh (_approach_high: after a move, and every curved page) goes up
        and over to its stand, READY_HIGH_M out along the page's normal at either end, and comes down onto it along the
        normal: never across at the page's old height (_reacquire)."""
        from tatbot_motion import PlanError

        held = self._hop_from
        if held is None and self._approach_high:
            self._approach_high = False
            self.move(lambda: self._hop_plan(self.io.seed(), start, True, rise=self.READY_HIGH_M), P.PHASE_TRAVEL,
                      f"touch {i} gauge, up and over from clear of the moved sheet", ledger)
            self._hop_from = (i, start[:3, 3].copy())
            return

        def travel(hop: bool):   # straight, or up and over from where the pen stands
            return self._hop_plan(self.io.seed(), start, hop)

        here, plans, why = self.kin.fk(self.io.seed()), [], ""
        if held is not None and held[0] != i:
            off, turn = float(np.linalg.norm(here[:3, 3] - held[1])), geometry.rotation_angle(here, start)
            why = (f"the pen stands {off * 1e3:.1f} mm off its stand" if off > self.HOP_AT_M else
                   f"its pen turns {turn:.3f} rad" if turn > self.HOP_TURN_RAD else "")
            try:
                plans = [] if why else [travel(True)]
                if plans and (low := self.lowest_over_page(plans[0])) < min(self._over(here[:3, 3]), self._over(start[:3, 3])) - 0.0005:
                    why, plans = f"it passes {low * 1e3:.1f} mm over the page, under its ends", []
            except (PlanError, ValueError) as error:
                why = str(error)
            if why:
                self.event(Event.KIND_REPLAN, f"touch {i}: no hop from touch {held[0]} ({why}): lifted off it first")
                self.lift(f"touch {held[0]} lift", ledger)
        hop = bool(plans)
        try:
            self.move(lambda: plans.pop() if plans else travel(hop), P.PHASE_TRAVEL, f"touch {i} gauge", ledger,
                      should_stop=self._hold_travel_stop())
        finally:
            if self.tracker is not None and hasattr(self.tracker, "finish_watch"):
                self.tracker.finish_watch()
        self._hop_from = (i, start[:3, 3].copy())

    HOLD_WATCH_S = 0.25   # wrist skin watch cadence while approaching an existing page's gauge stand

    def _skin_gap_moved(self, gap: float | None, where: str) -> str:
        """Why a measured skin height `gap` over the fitted field stops the move at `where`, or ""."""
        if gap is None:
            return ""
        cfg = curved.config(self.stack)["rigid"]
        if not self._gap_stop(gap, cfg):
            return ""
        key = "skin_stop_m" if gap > 0 else "skin_stop_under_m"
        return (f"the skin {where} reads {abs(gap) * 1e3:.1f} mm {'over' if gap > 0 else 'under'} the field "
                f"(past page.surface.rigid.{key} {float(cfg[key]) * 1e3:.1f} mm)")

    def _hold_wrist_moved(self, surface) -> str:
        """Why a moving wrist skin read on the way to an existing page's gauge stand stops the approach, or ""."""
        seen = self.tracker.watch_skin(surface, self.HOLD_WATCH_S)
        if seen is None:
            return ""
        tilt, gap = seen
        if tilt is not None and tilt > self.SKIN_TILT_RAD:
            return (f"the skin on the way to its hold reads tilted {np.degrees(tilt):.1f} deg off "
                    f"the field (past {np.degrees(self.SKIN_TILT_RAD):.0f} deg)")
        return self._skin_gap_moved(gap, "on the way to its hold")

    def _hold_overhead_moved(self, since: float, check_existing: bool) -> float:
        """Advance the hold approach overhead cursor and raise SheetMoved on rise or confirmed overhead move."""
        fresh = self._timed_moves(since)
        for stamp, move in fresh:
            since = stamp
            if move[3] > self.WATCH_RISE_M:
                raise SheetMoved(f"the overhead read the sheet {move[3] * 1e3:.1f} mm higher on the way to its hold")
        if (fresh or check_existing) and (why := self._overhead_moved()):
            raise SheetMoved(why)
        return since

    def _hold_travel_stop(self):
        """Cancel a watched approach to an existing page's gauge stand as soon as overhead marker depth or the wrist
        camera shows the sheet moved."""
        watched = bool(self._watching and self.page_record.get("touches"))
        overhead = bool(watched and self._watched and self.marks)
        surface = self.surface() if watched else None
        wrist = surface is not None and self.tracker is not None and hasattr(self.tracker, "watch_skin")
        if not (overhead or wrist):
            return self.stopping
        since = max(self.marked_at, self.clock.now() - self.WATCH_RECENT_S) if overhead else -np.inf

        def stop(*, check_existing: bool = False):
            nonlocal since
            if self.stopping():
                return True
            if overhead:
                since = self._hold_overhead_moved(since, check_existing)
            if wrist and not check_existing and (why := self._hold_wrist_moved(surface)):
                raise SheetMoved(why)
            return False

        if overhead:
            stop(check_existing=True)   # also check observations already in the watch window
        return stop

    @staticmethod
    def _hold_pose(prior: np.ndarray, xy, stand: float, heading, frame=None) -> np.ndarray:
        """A gauge hold's stand: the pen `stand` over `prior` at page point xy, or along a curved skin's normal
        (`frame`, _along_skin)."""
        return (geometry.tool_down_pose(prior, xy, stand, heading) if frame is None
                else geometry.tool_down_pose(frame, (0.0, 0.0), stand, heading))

    def _hop_plan(self, seed: np.ndarray, start: np.ndarray, hop: bool, rise: float | None = None):
        """A hold's travel from joints `seed` to `start`: up and over (hop_via, `rise` out along the page's normal at
        either end: touch.lift_m) or straight. When an explicit clear `rise` is requested and the pen already stands
        at or above `rise`, descend straight onto `start` so long as the path stays clear of `start`'s height."""
        from tatbot_motion import PlanError, hop_via, plan_travel

        p = self.kin.fk(seed)[:3, 3]
        explicit = rise is not None
        rise = float(self.motion["touch"]["lift_m"] if rise is None else rise)
        if hop and explicit and self._over(p) >= rise - 0.005:
            try:
                traj = self.knots(plan_travel(q_seed=seed, base_from_tcp=start, kin=self.kin, motion=self.motion, via=None))
                if self.lowest_over_page(traj) >= self._over(start[:3, 3]) - 0.0005:
                    return traj
            except (PlanError, ValueError):
                pass   # try the up-and-over path from the same seed
        way = hop_via(p, self._up(p), start[:3, 3], self._up(start[:3, 3]), rise) if hop else None
        return self.knots(plan_travel(q_seed=seed, base_from_tcp=start, kin=self.kin, motion=self.motion, via=way))

    # Read behind the hold's step, which never waited for it (1-2 s a reading, 2026-10-20), into read["print"] (_settle).
    # A hold's frames are written on one worker and each camera's print read on another (READ_WORKERS): on one worker
    # both cameras' 25 frames written (0.95 s a camera on x86) and read (1.6 s a camera there, 19 markers a frame on the
    # silicone tile) took ~13 s a hold on the ros node, its holds 10 s apart, and held the setup 48 s after its holds and
    # 12 s after its checks (2026-10-24). A read is mostly the markers' edge fits in Python, under the GIL: four reads at
    # once took as long as one after another, so one worker a camera, not more, beside the hold's own planning.
    READ_WORKERS = 2

    def _hold_tip(self, read: dict, raw, q, prior, curved_page: bool, further=()) -> None:
        """Where a gauge hold's wrist frames put the tip on the print (inspect.hold_tip), with page.locate.holds and
        the installed tile print's markers; raw: the real wrist's (shots, frames, calibration), else None; prior: the
        page the hold was made on; a curved page's read on its skin (the first hold's, else its own) in the print's mm.
        `further` (GaugeRead.further): the further cameras' frames, each read alike on its own calibration and pose
        (the URDF's, as the tracker's further views), the hold's print one vote of them all (_one_vote)."""
        from tatbot_session import inspect as ins

        page, read["print"], read["prior"] = self.stack["page"], None, np.asarray(prior, float).tolist()
        if raw is None or not (page.get("locate") or {}).get("holds"):
            return
        (shots, frames, cal), turn = raw, curved.load_turn(self.arm)
        camera, first, patch, point = (self.kin.frame(q, ins.camera_frame(self.arm)), self._provisional,
                                       self._patches.get(read["touch"]), read["point"])
        # each camera's markers onto its wrist pane, at the stamp its tap published its frame at: taken now, before the
        # next hold's grab
        role = getattr(self.wrist_port, "session_role", None) or (page.get("locate") or {}).get("camera") or "session"
        reads = [(cam, getattr(cam, "stamp_ns", None), shots, frames, cal, None, role)
                 for cam in [self._cam]] + [(f["camera"], getattr(f["camera"], "stamp_ns", None), f["shots"], f["frames"],
                                            f["view"]["cal"], self.kin.frame(q, f["view"]["frame"]), f["view"]["role"])
                                           for f in further]

        def tip(cam, stamp, shots, got, own, base, role):   # one camera's, off the kinematics, on what the hold held
            tile = self._print_tile(page.get("pattern_id"))
            skin = (first or self._skin_of(prior, patch, point)) if curved_page else None
            colors, depths, meta, *every = shots
            tip_cam, axis = own["tip_cam_m"], own.get("axis_cam")   # the tip followed down the pen's axis
            base = base if base is not None else curved.camera_pose(camera, tip_cam, turn) if curved_page else camera
            marks = {}
            out = None if tile is None else ins.hold_tip(colors, got, meta, tip_cam, np.linalg.inv(base) @ prior,
                                                         page, tile, markers=marks, every=next(iter(every), None),
                                                         axis_cam=axis, surface=skin, curved=curved_page,
                                                         near_m=track.near_m(self.stack))
            if tile is not None:   # a thin map's read by its markers' own depth (track.trusted_read)
                out = track.trusted_read(out, lambda: None if not depths else track.lifted_hold(
                    colors[0], depths[0], meta, tip_cam, base, prior, tile, out, axis_cam=axis))
            ins.wrist_tap.show_markers(cam, stamp, np.shape(colors[-1]), f"hold {read['touch']}", marks, out)
            return out, marks, hold_record.print_support(role, tile, out, marks)
        # A hold votes by its last reading: an earlier reading of this touch whose print reads have not begun is
        # cancelled (a moved mount's stepping holds queued theirs 8-27 s each, 2026-11-18).
        for earlier, futures in self._later:
            if earlier is not None and earlier.get("touch") == read["touch"]:
                for future in futures:
                    future.cancel()
        self._later.append((read, [self._reads.submit(tip, *each) for each in reads]))   # one vote of them (_settle)

    SURE_MARKERS = 3   # a hold's camera reading the print by this many markers or more, accepted, is sure of it

    def _voters(self, read: dict, results: list) -> list:
        """Each camera's reading as it enters its hold's vote (_one_vote), the session camera's first: an accepted one
        that holds no pose (_print_pose) is no reading of that camera's (None, as a camera that read nothing), and
        said. The vote averaged its cameras' tips and turns as they came: one camera's NaN tip made the hold's NaN,
        which no limit reads as far, and the other camera's sure reading 31 mm from the holds before stopped nothing;
        one with no tip or turn, or a tip of another length, raised out of the set-up."""
        voters = []
        for k, (out, _, support) in enumerate(results):
            if out and out.get("accepted") and self._print_pose(out) is None:
                role = (support or {}).get("role") or ("the session camera" if k == 0 else f"camera {k + 1}")
                self.event(Event.KIND_ERROR, f"touch {read['touch']}: {role}'s accepted print reading holds no pose "
                           f"(tip_m {out.get('tip_m')!r}, turn_rad {out.get('turn_rad')!r}): it has no vote in the "
                           "hold's print")
                out = None
            voters.append(out)
        return voters

    @classmethod
    def _one_vote(cls, prints: list) -> dict | None:
        """A hold's print from its cameras' hold_tip readings (_voters: an accepted one holds a pose), the session
        camera's first: a hold votes once (_hold_page), its cameras sharing the stop's own error. Every camera sure
        (accepted, SURE_MARKERS or more):
        their tip and turn averaged, its markers the most one read, and each further camera's tip offset from the
        session camera's kept (offsets_m: holds_shift has no state for a mount that moves, so it is watched); else
        the session camera's if sure, else a further one's that is, else the first accepted, else the session
        camera's."""
        sure = [p for p in prints if p and p.get("accepted") and p.get("markers", 0) >= cls.SURE_MARKERS]
        if len(sure) == len(prints) > 1:
            return {**sure[0], "tip_m": np.mean([p["tip_m"] for p in sure], axis=0).tolist(),
                    "turn_rad": float(np.mean([p["turn_rad"] for p in sure])), "markers": max(p["markers"] for p in sure),
                    "cameras": len(sure), "offsets_m": [np.subtract(sure[0]["tip_m"][:2], p["tip_m"][:2]).tolist()
                                                        for p in sure[1:]]}
        return next(iter(sure), None) or next((p for p in prints if p and p.get("accepted")), prints[0])

    HOLD_SHIFT_MAX_M = 0.030   # a larger shift from the holds is not taken: the set-up's page stands
    # A curved page's holds past HOLD_SHIFT_CURVED_M move it only when every kept reading, and every one by two markers
    # or more, stands within HOLD_AGREE_M of the shift, those by two markers or more kept at two places or more (a hold
    # made again is its place again). The limit stood against a coded skin's band aliasing (2026-10-17); a tile print's
    # markers name their places, and ~7.9 mm of a fresh set-up's shift is the tool: the gauge's calibrated tip stands
    # that far across the axis from the drawing TCP (2026-10-20, five set-ups). HOLD_AGREE_M and HOLD_SHIFT_MAX_M are
    # twice what they were before every stop was doubled (2026-10-20); the curved limit 12 mm, not 18 (9 before).
    HOLD_SHIFT_CURVED_M, HOLD_AGREE_M = 0.012, 0.003
    FEW_HOLDS = 3   # inspect.holds_shift's own min_holds: under it a curved page takes its holds' shift alone

    def _holds_read(self, holds) -> str:
        """How a setup's gauge holds read the print, for the refusal when they place no page: a faint bicep transfer
        (2026-10-24) the overhead read nowhere and the holds by one marker at two of five, which the refusal said as
        "give the overhead cameras a clear view" over a clear view."""
        if holds is not None:
            return f"{holds['holds']} holds put it {np.hypot(*holds['shift_m']) * 1e3:.1f} mm off, past the limit: not taken"
        last = {r.get("touch", k): r for k, r in enumerate(self.page_record.get("gauge", []))}
        read = [r["print"].get("markers", 0) for r in last.values() if (r.get("print") or {}).get("accepted")]
        return (f"{len(read)} of {len(last)} holds read it, {sum(m >= 2 for m in read)} by two markers or more; "
                "three must agree")

    def _hold_page(self, touched: np.ndarray, prior: np.ndarray, *, keep_prior: bool = False,
                   shift: bool = True) -> _HoldPlacement:
        """`touched` (the paper's height and tilt) placed on the print where the gauge holds' wrist frames put the
        tool (inspect.holds_shift): `prior`, the page the holds were made on, moved by where the tip stood on the
        print, so the plan lands on the print whatever the locate's far views made of it. Without that, the last page
        they placed moved as the overhead saw the sheet move (_placed_moved), else `touched` as it is; with
        `keep_prior` (a resume: the retained page's place) prior's place."""
        from tatbot_session import inspect as ins

        self._settle()
        # Each hold's believed point is the gauge's skin point down the pen's axis, as the track takes the TCP's foot
        # and the reading the tip's (gauge.WristGauge.gauge, inspect.tip_on_print): the commanded xy stands 10 mm up
        # along the prior's normal, 0.4-1.2 mm off it over a curved skin (2026-10-19).
        # A hold votes once, by its last reading (the field's, _fit_surface, and the track's seed): a curved hold reads
        # again as it steps (_gauge_try), its first reading 5-10 mm higher, where the print's tip moved 0.14-0.28 mm a
        # mm of stand on a forearm (2026-10-20); counted, one hold read three times moved a page and set its turn, and
        # those readings put agreeing holds past HOLD_AGREE_M.
        back = np.linalg.inv(prior)
        last = {r.get("touch", k): r for k, r in enumerate(self.page_record.get("gauge", [])) if not r.get("unused")}
        holds = [{"xy": (back @ [*r["point"], 1.0])[:2], "tip_m": place[0], "margin": r["print"].get("margin"),
                  "turn_rad": place[1], "markers": r["print"].get("markers", 0)}
                 for r in last.values() if r.get("print") and (place := self._print_place(r, back)) is not None]
        # A curved page's first strokes' holds place it on the print by their shift alone (no turn from so few: one
        # hold's marker turn carries the camera's yaw): with no locate views, the overhead's few mm off the print were
        # the filter's "move since setup", and past page.track.stop_m the first hover would set the page up again,
        # again, on the same overhead page (run 885e's first hover corrected 4.5 mm, 2026-11-19).
        few = self._curved() and len(holds) < self.FEW_HOLDS
        if few:   # by their own print alone: a reading of two markers or more (one is a misread's shape)
            holds = [h for h in holds if h["markers"] >= 2]
        found = ins.holds_shift(holds, turned=self._curved() and not few, min_holds=1 if few else self.FEW_HOLDS)
        if found is None and not keep_prior and self.placed is not None \
                and (moved := self._placed_moved()) is not None:
            prior, keep_prior = moved, True
        if found is not None:
            dx, dy = (v * 1e3 for v in found["shift_m"])
            limit = self.HOLD_SHIFT_CURVED_M if self._curved() else self.HOLD_SHIFT_MAX_M
            past = bool(np.hypot(dx, dy) > limit * 1e3)   # past it on a curved page, holds that agree move the page
            used = shift and (not past or self._curved() and found["off_m"] <= self.HOLD_AGREE_M and found["places"] > 1)
            found = {**found, "used": used}
            self.event(Event.KIND_PAGE, "the gauge holds put the tool {:+.1f} {:+.1f} mm{} off the print ({} holds, "
                       "spread {:.1f} {:.1f} mm, the farthest {:.1f} mm off it, {} places read by two markers or more): "
                       "{}".format(dx, dy, f", {np.degrees(found['turn_rad']):+.2f} deg" if found["turn_rad"] else "",
                                   found["holds"], *(v * 1e3 for v in found["spread_m"]), found["off_m"] * 1e3,
                                   found["places"], f"past {limit * 1e3:.0f} mm, they agree: the page moved onto it"
                                   if used and past else "the page moved onto it"
                                   if used else f"past {limit * 1e3:.0f} mm, not used" if shift else
                                   "a resume keeps its page's place, not used"))
            if used:
                prior, keep_prior = prior @ np.linalg.inv(ins.correction_matrix(*found["move"])), True
        if not keep_prior:
            return _HoldPlacement(touched, found, self.placed)
        d = np.linalg.inv(touched) @ prior
        page = touched @ ins.correction_matrix(d[0, 3], d[1, 3], float(np.arctan2(d[1, 0], d[0, 0])))
        cache = self._place(page) if (found or {}).get("used") or self.placed is not None else None
        return _HoldPlacement(page, found, cache)

    def _print_place(self, read: dict, back: np.ndarray) -> tuple[np.ndarray, float | None] | None:
        """What a hold's print gives the page's place (_hold_page): (its tip on the print, its markers' turn, None
        when it gives no turn), or None, and said, when it holds no tip or a turn that is no finite angle
        (_print_pose). A saved print is read here whether or not a set-up's watch read it first (_read_moved: a flat
        resume's holds place its page unwatched), and one without a tip raised KeyError out of the placement."""
        p = read["print"]
        pose = self._print_pose(p if p.get("turn_rad") is not None else {**p, "turn_rad": 0.0})
        if pose is None:
            self.event(Event.KIND_ERROR, f"touch {read.get('touch')}: its print reading holds no pose (tip_m "
                       f"{p.get('tip_m')!r}, turn_rad {p.get('turn_rad')!r}): not used to place the page")
            return None
        turn = None if p.get("turn_rad") is None else pose[1]
        if turn is not None and read.get("prior") is not None:
            # Later holds read against the already placed page. Express their marker turn in the setup frame.
            turn -= _yaw(back @ read["prior"])
        return pose[0], turn

    def _place(self, page: np.ndarray, marks: dict | None = None) -> dict:
        """What _placed_moved later moves a page by: `page`, the one the gauge holds placed or the page followed to,
        and where the overhead read the print's markers then (`marks`, else the median of its readings over the
        watch's newest follow_s; {} without one)."""
        if marks is None:
            readings = self._marks(self.clock.now() - self._watch()["follow_s"])
            marks = geometry.marks_median([r for _, r in readings]) if readings else {}
        return {"page": np.asarray(page, float), "marks": marks}

    def _placed_moved(self) -> np.ndarray | None:
        """The last page the gauge holds placed, moved in its own plane as the overhead's newest readings of the print's
        markers put the sheet since then (_mark_moves from the markers kept with it, _place): where holds that read
        nothing leave the page. Never the overhead's pose: the change between two of its plane fits over a curved skin
        scatters 3-4 mm and 5 deg pose to pose (_overhead_now), and its own place is several mm off the print (7.7 mm
        on a half-skin, 2026-10-06). None, said, while the overhead reads none of those markers (a mini stencil turned
        49 deg under the arm read "-0.2 deg" by its last pose, 2026-11-18), or when they read the sheet risen past
        RISE_M, tilted past MOVED_RAD or moved past page.replan_*: the last holds' height and normal are another
        place's."""
        page, marks = self.stack["page"], self.placed.get("marks")
        since = self.clock.now() - float(page.get("max_lost_s", 5.0))
        moves = self._mark_moves(marks=marks, since=since) if marks else []
        moved = _median_move(moves)
        if moved is None:
            self.event(Event.KIND_PAGE, "the gauge holds read nothing, and the overhead reads none of the print's "
                       "markers it read when they last placed the page: that page is not moved")
            return None
        tilt = geometry.tilt_rad(geometry.median_slope(moves)) if len(moves) >= 2 else 0.0
        if abs(moved[3]) > self.RISE_M or tilt > self.MOVED_RAD or _past(
                moved, page["replan_translation_m"], page["replan_rotation_rad"]):
            self.event(Event.KIND_PAGE, f"the gauge holds read nothing, and the print's markers read the sheet "
                       f"{moved[0] * 1e3:.1f} mm, {np.degrees(abs(moved[1])):.1f} deg, {moved[3] * 1e3:+.1f} mm along "
                       f"its normal, tilted {np.degrees(tilt):.1f} deg since they last placed the page (past "
                       f"{self.RISE_M * 1e3:.0f} mm, {np.degrees(self.MOVED_RAD):.0f} deg or page.replan_*): that page "
                       "is not moved")
            return None
        placed = self.placed["page"]
        out = _median_pose(placed, [placed @ curved.in_plane(m[2]) for m in moves])
        d = np.linalg.inv(placed) @ out
        self.event(Event.KIND_PAGE, "the gauge holds read nothing: the page is the last one they placed, moved in its "
                   f"plane as {len(moves)} readings of the print's markers put the sheet ({d[0, 3] * 1e3:+.1f} "
                   f"{d[1, 3] * 1e3:+.1f} mm, {np.degrees(_yaw(d)):+.1f} deg); the overhead's pose not read")
        return out

    def _record_touch(self, i: int, xy, q_arr, contact, samples, normal, trips, shift: float = 0.0) -> np.ndarray:
        """The confirmed touch's contact point, recorded: the last trip moved `shift` along the normal to the mean
        of the trips that agreed (the turns' own offsets, +-1 mm, cancel there), then its first contact refined
        from the last trip's recordings."""
        point = contact[:3, 3] + shift * normal
        refined = self.refine_contact(samples, normal)
        if refined is not None:
            point = point + refined["offset_m"] * normal
        ee = len(getattr(self.io, "ee_samples", []))
        self.page_record["touches"].append({"xy": [float(v) for v in xy], "tcp": contact.tolist(), "q": q_arr.tolist(),
                                            "contact": point.tolist(), "first_contact": refined, "trips_m": trips,
                                            "ee_samples": ee})
        first = "" if refined is None else ", first contact {:+.2f} mm over the trip ({})".format(
            refined["offset_m"] * 1000, ", ".join("{} {:+.2f}".format(x["name"], x["offset_m"] * 1000)
                                                  for x in refined["estimates"]))
        self.event(Event.KIND_TOUCH, "touch {} at ({:.4f} {:.4f} {:.4f}) m, trips at {} mm over the page prior, "
                   "{} EE fiducials{}".format(i, *point, ", ".join(f"{h * 1e3:+.2f}" for h in trips), ee, first))
        return point


"""The palette beside the fake page: the answer to "where does it stand now" (tatbot_interfaces/srv/LocatePalette on
/tatbot/locate_palette, for the overhead camera's own node, tatbot_bridge locate_palette), and its touch probe.

    with standin_palette.running(graph.env, graph.tmp, place=(0.38, 0.20, 0.115, 0, 0, 0)) as palette:
        ...
        palette("fault unseen")

`place` is the fitted palette's root in the arm's base: x y z in m, roll pitch yaw in deg, so a palette may lean. `rinse`,
when given, is the rinse holder's root in the same way. The answer is the record calibration writes (tatbot_motion.station).

The overhead camera is millimetres out, as the rig's is every day: its answer lies `off` (m, base axes) from the truth, scatters by
SCATTER_M and takes ANSWERS_S. Its state says how near the tool has come to the probe's collar and body (`beside_m`) where they stand,
wherever anybody thinks they do. With `touched`, a file, the arm has touched the palette's ball there with `tool`, as calibration leaves
it (tatbot.station-touch/1).

With `probe_port`, the driver's own (stack.yaml probe.udp_port, enabled, relay_addr 127.0.0.1), its ball feels the
fitted `tool` where the fake arm holds it and sends the relay's PRB1 frames, for a touch with GUARD_PROBE.

Orders: `place x y z roll pitch yaw` (somebody moved it), `fault <answer>` and `ball <state>`.
  unseen      its tag is covered            wrong    another palette stands there
  unmeasured  the camera gives no picture   silent   no answer at all, until another fault is ordered
  none        it is seen
The ball: `ok`, `silent` (no frames), `pressed` (reads touched whatever the arm does)."""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import math
import socket
import threading
import time
from pathlib import Path

import numpy as np
import standin

FAILURES = {   # the fault's `failure` in the answer, and why
    "unseen": ("unseen", "the D555 measured the palette tag in 0 of {n} shots (the palette tag is not in the picture)"),
    "wrong": ("wrong_palette", "the D555 sees another palette than the fitted one"),
    "unmeasured": ("unmeasured", "no picture from the D555")}
FAULTS = ("none", *FAILURES, "silent")
BALL = ("ok", "silent", "pressed")
HEADING_DEG = -30.0         # the rig's in December, the one its dips then kept
LOWER = np.array([0.0005, -0.0018, -0.0031])   # m: how far a measured ball stands from the drawn one
OFF = (0.0022, -0.0020, 0.0040)   # the rig's fix stands 3 to 6 mm off, in height and across: 3.8 mm too high on 2026-12-31
SCATTER_M, ANSWERS_S = 0.0003, 0.7   # from one answer to the next (0.1 to 0.7 mm over eight shots); from the question to it (12-31)
FRAME_S = 0.02              # tatbot-relay sends the probe at 50 Hz, and at once on an edge


@contextlib.contextmanager
def running(env, folder, *, place=(0.38, 0.20, 0.115, 0.0, 0.0, 0.0), off=OFF, touched=None, fault: str = "none",
            probe_port: int | None = None, tool: str | None = None, ball: str = "ok", rinse=None):
    options = {"place": place, "off": off, "touched": touched, "fault": fault, "probe_port": probe_port, "tool": tool,
               "ball": ball, "rinse": rinse}
    with standin.running("standin_palette.py", options, env, folder) as palette:
        yield palette


def measured(repo: Path) -> None:
    """The ball of the small palette, fitted in `repo` (standin.fitted), as calibration measured it, 4 mm at most from where it
    is drawn (tatbot_calib palette_probe). What is kept off the arm about it is as much wider."""
    import hashlib

    from tatbot_bridge.station import installed_identity
    from tatbot_motion import probe_geometry, station

    folder, drawn = repo / "urdf", (repo / "urdf").resolve()
    folder.unlink()
    folder.mkdir()
    for entry in drawn.iterdir():
        (folder / entry.name).symlink_to(entry)
    urdf = station.fitted_palette_urdf(repo)
    text = urdf.read_bytes()
    urdf.unlink()
    urdf.write_bytes(text)      # a file of its own: the measurement lies beside the checkout that has the file
    palette = {key: value for key, value in installed_identity(repo).items() if key != "probe_m"}
    record = {"schema": probe_geometry.SCHEMA, "revision": urdf.stem, "palette": palette,
              "urdf_sha256": hashlib.sha256(text).hexdigest(), "ball_m": (station.nominal_ball(urdf) + LOWER).tolist()}
    file = probe_geometry.path(urdf)
    file.parent.mkdir(exist_ok=True)
    file.write_text(json.dumps(probe_geometry.validate(urdf, record)))


class Ball:
    """The touch probe on the palette: a ball that switches when the tool comes within its radius."""

    def __init__(self, record: standin.Record, port: int, tool: str, state: str):
        import yaml
        from tatbot_contracts.convex_calibration import BALL_RADIUS_M
        from tatbot_description import repo_root

        profile = np.array(yaml.safe_load((repo_root() / "config" / "tools" / f"{tool}.yaml").read_text())["profile"])
        end = [profile[-1, 0], 0.0]              # the tool's end is flat, and its middle is the tip
        self.outline = np.vstack([profile, end]) - end
        self.radius, self.record, self.port, self.state = BALL_RADIUS_M, record, port, state
        self.centre = None                       # in the arm's base
        self.stands, self.posts, self.beside = np.eye(4), {}, {}   # the palette there; its collar and body: {name: (top, radius)} on it
        around, up = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False), np.arange(0.0, 0.1, 0.002)
        heights = np.concatenate([up, up[:1], up[:1]])
        radii = np.interp(-heights, self.outline[:-1, 0], self.outline[:-1, 1]) * np.r_[np.ones(len(up)), 0.0, 0.5]
        self.surface = np.stack([np.outer(np.cos(around), radii).ravel(), np.outer(np.sin(around), radii).ravel(),
                                 -np.tile(heights, len(around)), np.ones(len(around) * len(heights))])
        self.touched, self.edge, self.seq = state == "pressed", 0, 0
        self.sock, self.lock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), threading.Lock()

    def gap(self, tcp: np.ndarray) -> float:
        """How far the tool's surface is from the ball's; negative while it pushes it."""
        x, y, z = tcp[:3, :3].T @ (self.centre - tcp[:3, 3])
        at, a, b = np.array([z, math.hypot(x, y)]), self.outline[:-1], self.outline[1:]
        side = b - a
        along = np.clip(((at - a) * side).sum(axis=1) / (side ** 2).sum(axis=1), 0.0, 1.0)
        near = float(np.linalg.norm(at - a - along[:, None] * side, axis=1).min())
        inside = a[0, 0] <= z <= 0.0 and at[1] < np.interp(z, self.outline[:-1, 0], self.outline[:-1, 1])
        return (-near if inside else near) - self.radius

    def feel(self, _stamp: float, tcp: np.ndarray) -> None:
        x, y, z, _ = np.linalg.inv(self.stands) @ tcp @ self.surface
        for name, (top, radius) in self.posts.items():
            away, over = np.hypot(x, y) - radius, z - top
            gap = float(np.where(np.maximum(away, over) > 0, np.hypot(away.clip(0), over.clip(0)), np.maximum(away, over)).min())
            self.beside[name] = min(self.beside.get(name, math.inf), gap)
        if self.centre is not None:
            touched = self.state == "pressed" or self.gap(tcp) <= 0.0
            if touched != self.touched:
                self.touched, self.edge = touched, time.monotonic_ns()
                self.record("ball", touched=touched, tip=np.round(tcp[:3, 3], 5).tolist())
                self.send()

    def send(self) -> None:
        with self.lock:
            if self.state != "silent":
                self.seq += 1
                frame = b"PRB1 %d %d %d %d\n" % (self.seq, self.touched, self.edge, time.monotonic_ns())
                self.sock.sendto(frame, ("127.0.0.1", self.port))

    def run(self) -> None:
        while True:
            self.send()
            time.sleep(FRAME_S)


class Palette:
    def __init__(self, node, args, record: standin.Record):
        from rclpy.task import Future
        from tatbot_bridge.station import installed_identity
        from tatbot_description import repo_root
        from tatbot_interfaces.srv import LocatePalette
        from tatbot_motion import station

        repo = repo_root()
        self.record, self.fault, self.never, self.off = record, args.fault, Future(), np.array(args.off)
        self.chance = np.random.default_rng(1)
        self.ball_in_palette = station.ball_in_palette(station.fitted_palette_urdf(repo))
        self.identity, self.StationFix = installed_identity(repo), station.StationFix
        drawn = {name: (at[2], radius) for name, at, radius, _ in station.parts(np.eye(4), (), station.fitted_palette_urdf(repo))}
        wider = float(np.linalg.norm(self.ball_in_palette - station.nominal_ball(station.fitted_palette_urdf(repo))))
        self.ball = None
        if args.probe_port is not None:
            self.ball = Ball(record, args.probe_port, args.tool, args.ball)
            self.ball.posts = {name: (drawn[name][0], drawn[name][1] - wider) for name in ("probe_collar", "probe_body")}
            self.tip = standin.Tip(node, on_move=self.ball.feel)
            threading.Thread(target=self.ball.run, daemon=True).start()
        self.rinse = None if args.rinse is None else standin.pose(args.rinse[:3], np.radians(args.rinse[3:]))
        self._stand(args.place)
        if args.touched is not None:
            self._touch(Path(args.touched), args.tool, repo)
        node.create_service(LocatePalette, "/tatbot/locate_palette", self._answer)

    def _stand(self, place) -> None:
        self.place = [float(v) for v in place]
        if len(self.place) != 6:
            raise ValueError("place x y z roll pitch yaw")
        self.pose = standin.pose(self.place[:3], np.radians(self.place[3:]))
        self.ball_at = (self.pose @ np.append(self.ball_in_palette, 1.0))[:3]
        if self.ball is not None:
            self.ball.centre, self.ball.stands, self.ball.beside = self.ball_at, self.pose, {}

    async def _answer(self, request, response):
        self.record("asked", shots=request.shots, timeout_s=request.timeout_s, fault=self.fault, place=self.place)
        while self.fault == "silent":
            await self.never            # until another fault is ordered
        looked = type(self.never)()
        threading.Timer(ANSWERS_S, looked.set_result, (None,)).start()
        await looked
        if self.fault != "none":
            failure, why = FAILURES[self.fault]
            response.message, response.record_json = why.format(n=request.shots), json.dumps({"failure": failure})
            return response
        fix = self._seen(request.shots)
        response.ok, response.record_json = True, json.dumps(fix.as_dict(), allow_nan=False)
        return response

    def _seen(self, shots: int):
        """What the overhead camera makes of it."""
        now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        lean = math.degrees(math.acos(min(1.0, self.pose[2, 2])))
        detail = {"camera": "a stand-in", "calibration_id": "stand-in", "registration": "", "rms_px": 0.2,
                  "overhead_camera_m": [0.45, 0.0, 1.0], "palette_identity": self.identity,
                  "registration_sha256": "0" * 64, "tag_px": [640.0, 360.0], "placed_by_depth": 0,
                  "shots": shots, "shot_spread_mm": 0.4, "shot_spread_deg": 0.07, "lean_deg": round(lean, 2),
                  "rinse": {"why": "the stand-in has no rinse holder"} if self.rinse is None else {}}
        pose, rinse, off = self.pose.copy(), None if self.rinse is None else self.rinse.copy(), self.off + self.chance.normal(0.0, SCATTER_M, 3)
        for seen in (pose, rinse):   # one camera sees both, so it is as wrong about the rinse holder
            if seen is not None:
                seen[:3, 3] += off
        return self.StationFix("xarm", pose, self.ball_at + off, now, "overhead_tag", detail, rinse)

    def _touch(self, file: Path, tool: str, repo: Path) -> None:
        """The touch calibration made here: straight down, turned HEADING_DEG."""
        from tatbot_motion import Kinematics, station

        kin, q, fix = Kinematics.from_repo(repo, arm="xarm"), np.zeros(7), self._seen(8)
        tcp = (np.linalg.inv(kin.frame(q, "xarm/tool_mount")) @ kin.fk(q))[:3, 3]
        station.StationTouch("xarm", tool, self.ball_at, standin.pose((0, 0, 0), (math.pi, 0, math.radians(HEADING_DEG)))[:3, :3], tcp,
                             station.joint_offsets(repo, "xarm"), fix, "20270101T000000Z-stand-in", fix.measured_utc).write(file)

    def take(self, what: str, *value: str) -> None:
        if what == "fault" and value[0] in FAULTS:
            self.fault = value[0]
            never, self.never = self.never, type(self.never)()
            never.set_result(None)
        elif what == "place":
            self._stand(value)
        elif what == "ball" and self.ball is not None and value[0] in BALL:
            self.ball.state = value[0]
        else:
            raise ValueError(f"place x y z roll pitch yaw, fault {'|'.join(FAULTS)}, ball {'|'.join(BALL)}")
        self.record(what, value=value)

    def state(self) -> dict:
        return {"fault": self.fault, "place": self.place, "ball_m": np.round(self.ball_at, 5).tolist(),
                "ball": None if self.ball is None else {"state": self.ball.state, "touched": self.ball.touched},
                "beside_m": {} if self.ball is None else dict(self.ball.beside)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--place", type=float, nargs=6, default=(0.38, 0.20, 0.115, 0.0, 0.0, 0.0))
    parser.add_argument("--off", type=float, nargs=3, default=OFF)
    parser.add_argument("--touched")
    parser.add_argument("--rinse", type=float, nargs=6)
    parser.add_argument("--fault", choices=FAULTS, default="none")
    parser.add_argument("--probe-port", type=int)
    parser.add_argument("--tool", help="the fitted tool's id, for the ball")
    parser.add_argument("--ball", choices=BALL, default="ok")
    parser.add_argument("--record", required=True)
    args = parser.parse_args()
    if args.probe_port is not None and args.tool is None:
        parser.error("--probe-port needs --tool: the ball feels its outline")
    if args.touched is not None and args.tool is None:
        parser.error("--touched needs --tool: the one that touched it")
    standin.serve_node("tatbot_locate_palette", lambda node: Palette(node, args, standin.Record(args.record)))


if __name__ == "__main__":
    main()

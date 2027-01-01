"""The ultrasound probe on the arm, as the session's ProbeFeed hears it: the topics, the parameter and the service of the
real node (ros/tatbot_ultrasound), with numbers made from where the fake arm holds the lens. It sends no pictures: the
session reads none.

    with standin_probe.running(graph.env, graph.tmp, z=0.040) as probe:
        ...
        probe("fault frozen")

The true skin is a plane at height `z` in the arm's base (hardware fake lays its page level there), leaning by `lean`
(deg about the base's x and y). The fitted head's own lens (its datasheet) stands where the fake arm holds it: the lines
whose part of it touches are coupled, few as it meets the skin and all once it is `full_mm` in, for skin gives round it.
Of these more hear deep, and deeper, the nearer the lens stands to `best` (rock, fan; deg from the true skin's normal,
turned as plan_probe_fan turns it), so a look round has a best angle. It looks round on a cross, one of the two at a
time, so a best with both is never seen.

Orders: `fault <one of these>`, `contact <0..1>`, `skin <mm>`, `sinks <mm a minute>`.
  off      the probe is off its Wi-Fi: the node says `not joined`, no pictures. Given from the start: a silent probe
  frozen   its pictures stop, its link still answers
  dead     the node itself says nothing any more
  mute     pictures come, but the node does not say of what: no status
  pressed  every picture shows skin on the whole lens, also in the air
  padded   a 20 mm gel pad sticks to the lens: in the air it rings that deep
  wet      gel stays on the lens from its first contact on: in the air too most of its lines couple, but hear nothing deep
  none     all well again
`contact` is the share of the lens that couples where it should: 0 is a lens pressed on skin it has lost. `skin` moves
the true skin along its normal (mm, + up) while the arm's page stays. `sinks`: from now on it goes down this fast.

Its record has a row for every picture (`at`: when it was taken, utc; `depth_mm`: how far the lens is in the true
skin at its deepest; `tilt`: rock and fan; `coupled` and `lines`: how many lines touch, and hear deep), and one for each
setting asked, air reference asked and order."""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import time

import numpy as np
import standin

FAULTS = ("none", "off", "frozen", "dead", "mute", "pressed", "padded", "wet")
LINES = {"convex": 160, "linear": 128}
RATE_HZ, LATENCY_S = 13.0, 0.12
AIR_PICTURES = 15           # tatbot_ultrasound.contact.AIR_FRAMES: a second of pictures make an air reference
BAND_MM, FIRST_BAND = 5.0, 1   # echo.BAND_MM; the lens rings through the first
DEEP_MM = 160.0             # the deepest echo at the best angle
DEEP_LINES = 0.6            # the share of the lines that hear it there: a lens rolled 20 deg still couples more
WIDTH_DEG = 10.0            # how fast both fall off beside it
LEVEL = 0.3                 # what is left of them far from it
UNDER_MM = 20.0             # farther in is not in the skin but under it: an arm may rest lower than its page
WET = 111 / 128             # the share of the lines that a wet lens couples in the air (the rig, 2026-12-31)
WRAP_MM = 4.2               # how far soft skin pressed `full_mm` in comes up round a lens: the convex one's whole arc


@contextlib.contextmanager
def running(env, folder, *, z: float, lean=(0.0, 0.0), head: str = "convex", tool: str | None = None,
            best=(0.0, 14.0), full_mm: float = 0.8, fault: str = "none"):
    options = {"z": z, "lean": lean, "head": head, "tool": tool, "best": best, "full_mm": full_mm, "fault": fault}
    with standin.running("standin_probe.py", options, env, folder) as probe:
        yield probe


def tilt_deg(into_skin: np.ndarray) -> tuple[float, float]:
    """(rock, fan) of a lens that sees the way into the skin as `into_skin` in its own frame: rolled about its y, then
    tilted about its x."""
    x, y, z = into_skin
    return math.degrees(-math.asin(max(-1.0, min(1.0, x)))), math.degrees(math.atan2(y, z))


def lens_points(tool: str, lines: int) -> np.ndarray:
    """[lines, 5, 3]: the lens's face in the tip's frame (m), a row for each line, by the tool's datasheet."""
    import yaml
    from tatbot_description import repo_root

    sheet = yaml.safe_load((repo_root() / "config" / "tools" / f"{tool}.yaml").read_text())["calibration"]

    def sag(at, radius):
        return 0.0 * at if radius is None else radius - np.sqrt(radius ** 2 - at ** 2)

    x, y = np.meshgrid(np.linspace(-0.5, 0.5, lines) * sheet["lens_chord_x_m"],
                       np.linspace(-0.5, 0.5, 5) * sheet["lens_width_y_m"], indexing="ij")
    return np.stack([x, y, -sag(x, sheet.get("lens_radius_x_m")) - sag(y, sheet.get("lens_radius_y_m"))], axis=-1)


class Probe:
    def __init__(self, node, args, record: standin.Record):
        from rcl_interfaces.msg import SetParametersResult
        from std_msgs.msg import String
        from std_srvs.srv import Trigger
        from tatbot_description import names

        self.node, self.record, self.head = node, record, args.head
        self.String, self.Result = String, SetParametersResult
        self.tool = args.tool or f"eagleview-dual-{args.head}"
        self.lens = lens_points(self.tool, LINES[args.head])
        self.normal = standin.pose((0, 0, 0), np.radians([*args.lean, 0.0]))[:3, 2]
        self.skin, self.best, self.full_mm = np.array([0.0, 0.0, args.z]), args.best, args.full_mm
        self.fault, self.share, self.asked, self.gelled = args.fault, 1.0, False, False
        self.setting = None
        self.sinks, self.since = 0.0, time.time()   # m a second, from when
        self.air, self.taking = None, 0          # the air reference, and the pictures taken for the next
        self.frame_at = self.heard_at = None
        self.last, self.sent = {}, 0
        self.tip = standin.Tip(node)
        self.frame = names.ultrasound_frame("xarm")
        self.status = node.create_publisher(String, names.ULTRASOUND_STATUS_TOPIC, 5)
        self.bone = node.create_publisher(String, names.ULTRASOUND_BONE_TOPIC, 5)
        self.profile = node.create_publisher(String, names.ULTRASOUND_PROFILE_TOPIC, 20)
        node.declare_parameter("scan_request", "")
        node.add_on_set_parameters_callback(self._setting)
        node.create_service(Trigger, names.ULTRASOUND_CAPTURE_AIR_SERVICE, self._capture_air)
        node.create_timer(1.0 / RATE_HZ, self._picture)
        node.create_timer(1.0, self._status)

    # --- the lens in the true skin ---------------------------------------------------------------------------
    def _look(self) -> tuple[float, tuple[float, float], int]:
        """(how deep the lens is in the skin in mm, its (rock, fan), the lines it couples); far off while the arm is
        unheard."""
        deepest, tilt, lines = -math.inf, (0.0, 0.0), 0
        if self.tip.now is not None:
            tcp = self.tip.now[1]
            skin = self.skin - self.normal * self.sinks * (time.time() - self.since)
            depth = ((skin - tcp[:3, 3] - self.lens @ tcp[:3, :3].T) @ self.normal).max(axis=1) * 1e3
            deepest, tilt = float(depth.max()), tilt_deg(tcp[:3, :3].T @ -self.normal)
            if 0.0 < deepest < UNDER_MM:
                lines = int((depth >= deepest - WRAP_MM * deepest / self.full_mm).sum())
        of = LINES[self.head]
        self.gelled = self.fault == "wet" and (self.gelled or lines > 0)
        return deepest, tilt, of if self.fault == "pressed" else round(lines * self.share)

    # --- what the node sends ---------------------------------------------------------------------------------
    def _send(self, publisher, record: dict) -> None:
        publisher.publish(self.String(data=json.dumps(record, separators=(",", ":"))))

    def _picture(self) -> None:
        if self.fault in ("frozen", "dead", "off"):
            if self.fault == "frozen":
                self.heard_at = time.monotonic()
            return
        depth, tilt, lines = self._look()
        coupled = max(lines, round(WET * LINES[self.head])) if self.gelled else lines
        self._take_air(coupled)
        self.frame_at = self.heard_at = time.monotonic()
        self.sent += 1
        stamp = time.time_ns() - int(LATENCY_S * 1e9)
        said = {"frame_id": self.frame, "stamp_ns": stamp}
        self._send(self.bone, {"schema": "tatbot.ultrasound-bone/1", **said, "traced": True, "surfaces": []})
        off = math.hypot(tilt[0] - self.best[0], tilt[1] - self.best[1])
        seen = LEVEL + (1.0 - LEVEL) * math.exp(-0.5 * (off / WIDTH_DEG) ** 2)
        of = LINES[self.head]
        deep = round(min(lines, DEEP_LINES * of) * seen)
        if self.air is not None:
            bands = sum(1 << k for k in range(FIRST_BAND, 1 + int(DEEP_MM * seen / BAND_MM)))
            heard = [bands] * deep + [0] * (of - deep)
            self._send(self.profile, {"schema": "tatbot.ultrasound-profile/1", **said, "band_mm": BAND_MM, "lines": heard,
                                      "confidence": self._confidence(lines, seen)})
        self.last = {"depth_mm": None if math.isinf(depth) else round(depth, 3), "tilt": [round(v, 2) for v in tilt],
                     "coupled": coupled, "lines": deep}
        at = None if self.tip.now is None else np.round(self.tip.now[1][:3, 3], 5).tolist()
        self.record("picture", at=stamp / 1e9, tip=at, **self.last)

    def _confidence(self, lines: int, seen: float) -> dict:
        score = round(0.5 * seen * lines / LINES[self.head], 3)
        return {"mean": score, "depth_score": score, "barycenter_x": 0.5, "effective_depth": round(seen, 3)}

    def _take_air(self, lines: int) -> None:
        """An air reference after a second of pictures: of whatever the lens is on when it was asked for, else only of
        air. One asked for on the skin takes the skin for air, as the real one does."""
        if not self.asked and (self.air is not None or lines):
            self.taking = 0
            return
        self.taking += 1
        if self.taking >= AIR_PICTURES:
            self.air = {"origin": "asked" if self.asked else "auto", "on_lines": lines}
            self.asked, self.taking = False, 0
            self.record("air", **self.air)

    def _contact(self) -> dict:
        ringing = 20.0 if self.fault == "padded" else {"convex": 12.0, "linear": 4.6}[self.head]
        air = None if self.air is None else {"origin": self.air["origin"], "frames": AIR_PICTURES, "uniformity": 0.9,
                                             "ringdown_samples": 60, "ringdown_mm": ringing, "searched_mm": 90.0}
        out = {"reference": air, "capturing": self.taking, "asked": self.asked, "auto_rejected": 0, "threshold": 2.0}
        if self.air is not None and self.last:
            coupled, of = max(0, self.last["coupled"] - self.air["on_lines"]), LINES[self.head]
            out.update(fraction=round(coupled / of, 3), coupled_lines=coupled, lines=of)
        return out

    def _status(self) -> None:
        if self.fault in ("dead", "mute"):
            return
        now, off = time.monotonic(), self.fault == "off"
        streaming = not off and self.frame_at is not None and now - self.frame_at < 2.0
        ago = {key: None if at is None else round(now - at, 2)
               for key, at in (("heard_s_ago", self.heard_at), ("frame_s_ago", self.frame_at))}
        link = {"model": "SX-8CT", "transport": "tcp", "host": "127.0.0.1", "joined": not off, "connected": not off, **ago,
                "state": "not joined" if off else "streaming" if streaming else "connected",
                "probe": {"live": streaming, "head": "AB"[self.head == "linear"], "zoom": 0, "gain": 80}, "last_error": ""}
        fitted = {"tool_id": self.tool, "head": self.head, "mark_side": None, "model": "SX-8CT"}
        self._send(self.status, {
            "schema": "tatbot.ultrasound-status/1", "source": "probe", "frame_id": self.frame, "fps": RATE_HZ,
            "frames": self.sent, "published": self.sent, "latency_s": LATENCY_S, "volume": False, "link": link,
            "fitted": fitted, "picture_from": "a stand-in", "head_mismatch": False, "contact": self._contact(),
            "confidence": None, "bone": None, "mode": "b"})

    # --- what the session asks -------------------------------------------------------------------------------
    def _setting(self, parameters):
        """A receiver setting (`scan_request`): taken unless it has expired. The air reference was another setting's."""
        for asked in (p.value for p in parameters if p.name == "scan_request"):
            try:
                late = time.time() >= float(json.loads(asked)["expires"])
            except (KeyError, TypeError, ValueError) as error:
                return self.Result(successful=False, reason=f"not a request: {error!r}")
            self.record("setting", asked=json.loads(asked), late=late, **self.last)
            if late:
                return self.Result(successful=False, reason="The imaging request expired.")
            setting = {key: value for key, value in json.loads(asked).items() if key != "expires"}
            if setting != self.setting:         # the same one keeps its reference: a wet lens could give no other
                self.air, self.taking = None, 0
            self.setting = setting
        return self.Result(successful=True)

    def _capture_air(self, _request, response):
        self.record("capture_air", **self.last)
        self.asked, self.taking = True, 0
        response.success, response.message = True, "taking the next pictures as the probe in air"
        return response

    # --- orders ----------------------------------------------------------------------------------------------
    def take(self, what: str, value: str) -> None:
        if what == "fault" and value in FAULTS:
            self.fault = value
        elif what == "contact":
            self.share = min(1.0, max(0.0, float(value)))
        elif what == "skin":
            self.skin = self.skin + self.normal * float(value) * 1e-3
        elif what == "sinks":
            now = time.time()
            self.skin = self.skin - self.normal * self.sinks * (now - self.since)
            self.sinks, self.since = float(value) / 6e4, now
        else:
            raise ValueError(f"fault {'|'.join(FAULTS)}, contact <0..1>, skin <mm>, sinks <mm a minute>")
        self.record(what, value=value)

    def state(self) -> dict:
        return {"fault": self.fault, "contact": self.share, "pictures": self.sent, "air": self.air, **self.last}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--z", type=float, required=True)
    parser.add_argument("--lean", type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument("--head", choices=tuple(LINES), default="convex")
    parser.add_argument("--tool")
    parser.add_argument("--best", type=float, nargs=2, default=(0.0, 14.0))
    parser.add_argument("--full-mm", type=float, default=0.8)
    parser.add_argument("--fault", choices=FAULTS, default="none")
    parser.add_argument("--record", required=True)
    args = parser.parse_args()

    from tatbot_description import names

    standin.serve_node(names.ULTRASOUND_NODE, lambda node: Probe(node, args, standin.Record(args.record)))


if __name__ == "__main__":
    main()

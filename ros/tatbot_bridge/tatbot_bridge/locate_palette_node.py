"""`ros2 run tatbot_bridge locate_palette`: tells the session where the palette stands now
(tatbot_interfaces/srv/LocatePalette on names.LOCATE_PALETTE_SERVICE).

The overhead reads it with calibration's own code (tatbot_bridge.station.observe), so a dip and a calibration mean the
same pose. Each answer is a ros-station run with its pictures, as `tatbot ros station` leaves one. On real hardware the
fix also becomes the one the collision guard starts the next goal with (station.save_guard_fix). It moves nothing.
"""
from __future__ import annotations

import contextlib
import json
import sys
import time

import rclpy
from rclpy.node import Node
from tatbot_description import names, repo_root
from tatbot_description.lifecycle import run_until_stopped
from tatbot_interfaces.srv import LocatePalette
from tatbot_motion.station import save_guard_fix

from tatbot_bridge import stack, station

WORKFLOW = "ros-station"


class PaletteLocator(Node):
    def __init__(self):
        super().__init__(names.LOCATE_PALETTE_NODE)
        param = stack.string_parameters(self, ("config", "arms"))
        self.stack = stack.load(param["config"])
        self.arm = stack.arms(param["arms"], self.stack)[0]
        stack.log_root()   # puts tatbot_runlog on the path
        import tatbot_runlog

        self.runlog = tatbot_runlog
        with contextlib.suppress(Exception):   # now, not while a dip waits for its answer
            tatbot_runlog.prune(WORKFLOW, dry_run=False)
        self.create_service(LocatePalette, names.LOCATE_PALETTE_SERVICE, self._answer)

    def _answer(self, request, response):
        until = time.monotonic() + request.timeout_s
        failure = "unmeasured"
        try:
            response.record_json = json.dumps(self._locate(request.shots, until).as_dict(), allow_nan=False)
            response.ok = True
            return response
        except station.PaletteMismatchError as error:
            failure, why = "wrong_palette", error
        except station.UnseenError as error:
            failure, why = "unseen", error
        except Exception as error:   # no camera, no registration, a picture that does not decode: said, never fatal
            why = error
        response.message = str(why) or repr(why)
        response.record_json = json.dumps({"failure": failure})
        self.get_logger().warning(f"palette {failure}: {response.message}")
        return response

    def _locate(self, shots: int, until: float):
        run = self.runlog.init(WORKFLOW, meta={"arm": self.arm, "source": "overhead_tag"}, attach_logging=False,
                               argv=["tatbot_bridge", "locate_palette"], prune_first=False)
        code = 1
        try:
            fix = station.observe(repo_root(), self.arm, shots, run.dir, stack.registration_path(self.stack, self.arm),
                                  until=until)
            if self.stack["hardware"] == "real":
                save_guard_fix(self.arm, fix)
            code = 0
        finally:
            run.finalize(code, status="ok" if code == 0 else "fail")
        return fix


def main(argv=None) -> int:
    rclpy.init(args=argv if argv is not None else sys.argv)
    node = PaletteLocator()
    run_until_stopped(lambda: rclpy.spin(node), node.destroy_node)
    return 0

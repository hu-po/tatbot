"""Launch the xArm on fake hardware and verify its controllers, safety status and trajectory."""
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

CHECK = Path(__file__).resolve().parents[1] / "scripts" / "mock_check.py"
pytestmark = pytest.mark.slow


@pytest.mark.skipif(not shutil.which("ros2"), reason="needs a sourced ROS 2 workspace")
def test_mock_stack(tmp_path):
    hardware = os.environ.get("TATBOT_CHECK_HARDWARE", "fake")
    env = dict(os.environ, TATBOT_LOG_ROOT=str(tmp_path / "logs"))
    out = subprocess.run([sys.executable, str(CHECK), "--port", "0", "--domain", str(random.randint(100, 199)),
                          "--logs", str(tmp_path / "check"), f"hardware:={hardware}"],
                         env=env, capture_output=True, text=True, timeout=200)
    lines = [line for line in out.stdout.splitlines() if line.startswith("{")]
    assert lines, out.stdout + out.stderr
    result = json.loads(lines[-1])
    assert result["ok"] and result["session_ok"], json.dumps(result, indent=1) + (tmp_path / "check" / "launch.log").read_text()[-4000:]
    launch_log = (tmp_path / "check" / "launch.log").read_text()
    assert "Received robot description" in launch_log   # the words by which the launch knows that the manager is not stuck
    expected = ["joint_state_broadcaster", "xarm_arm_controller", "xarm_safety_controller"]
    # A lost reply restarts the client. Each attempt checks already-active controllers in order.
    attempts = result["activation_attempts"]
    for active in attempts[:-1]:
        assert active == expected[:len(active)], launch_log[-4000:]
    assert attempts[-1] == expected, launch_log[-4000:]
    assert launch_log.index("Activated xarm_safety_controller") < launch_log.index("[session-")

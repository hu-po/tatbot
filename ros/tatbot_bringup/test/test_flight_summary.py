"""flight_summary.py on a synthetic ring: periods, a latch, effort, the signed tip lag."""
import importlib.util
from pathlib import Path

import numpy as np
from tatbot_description import arm_model

XARM = arm_model.load("ufactory-xarm7")
XARM = arm_model.load("ufactory-xarm7")
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "flight_summary.py"
spec = importlib.util.spec_from_file_location("flight_summary", SCRIPT)
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)


class Kin:
    """tcp at (q0, q1, q2) m with +z pointing down (toward the paper)."""

    def fk(self, q):
        m = np.diag([1.0, -1.0, -1.0, 1.0])
        m[:3, 3] = q[:3]
        return m


def test_summary_of_a_synthetic_ring(tmp_path):
    n = 400
    r = np.zeros(n, dtype=fs.DTYPE)
    r["t"] = 100.0 + np.arange(n) * 0.0025
    r["t"][200:] += 0.0005  # one 3.0 ms period
    r["phase"] = fs.RUNNING
    r["estop_ok"] = 1
    r["effort"][:, 6] = 1.5
    r["qd"][:150, 0] = 0.2  # moving, then resting
    r["cmd_q"][:, 2] = -0.0003  # the command 0.3 mm below the measured tip: lag toward the paper
    r["latched"][300:], r["latch_reason"][300:], r["estop_ok"][300:] = 1, 1, 0
    path = tmp_path / "xarm-flight.bin"
    path.write_bytes(f"tatbot-flight 2 xarm realtime0=1700000000.5 {fs.DTYPE.itemsize}\n".encode() + r.tobytes())
    ring = fs.read(path)
    assert len(ring) == n and fs.DTYPE.itemsize == 256
    assert fs.header(path) == {"version": 2, "arm": "xarm", "record_bytes": 256, "realtime0": 1700000000.5}
    out = fs.summarize(ring, XARM, Kin())
    assert out["period_max_ms"] == 3.0 and out["jitter_ms"] == 0.5
    (latch,) = out["latches"]
    assert latch["reason"] == 1 and latch["estop_ok"] == 0 and latch["still_after_ms"] == 0.0
    assert abs(out["tip_lag_mm"]["p50"] - 0.3) < 1e-3
    assert fs.main([str(tmp_path / "absent")]) == 2


def test_version_1_rings_still_read(tmp_path):
    r = np.zeros(10, dtype=fs.DTYPES[1])
    path = tmp_path / "xarm-flight.bin"
    path.write_bytes(f"tatbot-flight 1 xarm {r.itemsize}\n".encode() + r.tobytes())
    assert len(fs.read(path)) == 10 and r.itemsize == 188 and "realtime0" not in fs.header(path)


def test_a_sim_ring_names_its_clock(tmp_path):
    """A sim arm's ring carries clock=sim instead of realtime0: its t is the sim server's clock, no wall time."""
    r = np.zeros(4, dtype=fs.DTYPE)
    path = tmp_path / "xarm-flight.bin"
    path.write_bytes(f"tatbot-flight 2 xarm clock=sim {fs.DTYPE.itemsize}\n".encode() + r.tobytes())
    assert fs.header(path) == {"version": 2, "arm": "xarm", "record_bytes": 256, "clock": "sim"}
    assert len(fs.read(path)) == 4


def test_tracking_splits_the_error_along_across_and_into_the_page():
    """A command drawing along x at 4 mm/s, measured 0.1 mm behind, 0.2 mm aside and 0.3 mm deeper."""
    n = 2000
    r = np.zeros(n, dtype=fs.DTYPE)
    r["t"] = np.arange(n) * 0.0025
    x = 0.004 * r["t"]
    r["sent_q"][:, 0], r["sent_qd"][:, 0] = x, 0.004
    r["q"][:, 0], r["q"][:, 1], r["q"][:, 2] = x - 0.0001, 0.0002, -0.0003   # Kin's tool +z points down
    out = fs.tracking(r, Kin(), XARM)
    assert out["seconds"] > 4
    assert abs(out["along_mm"]["p50"] + 0.1) < 1e-3 and abs(out["cross_mm"]["p50"] - 0.2) < 1e-3
    assert abs(out["depth_mm"]["p50"] - 0.3) < 1e-3


def test_a_delayed_arm_is_measured_against_the_command_its_joints_answer():
    """The xArm's joints follow the sent command its model's command_delay_s later: drawing along x at 4 mm/s they
    trail the command of the same instant by 0.38 mm, the one they answer by nothing."""
    n = 2000
    r = np.zeros(n, dtype=fs.DTYPE)
    r["t"] = np.arange(n) * 0.0025
    r["phase"] = fs.RUNNING
    x = 0.004 * r["t"]
    r["sent_q"][:, 0], r["sent_qd"][:, 0], r["cmd_q"][:, 0] = x, 0.004, x
    r["q"][:, 0] = 0.004 * (r["t"] - XARM.command_delay_s)
    assert abs(fs.tracking(r, Kin(), XARM)["along_mm"]["p50"] + 0.004 * XARM.command_delay_s * 1000) < 1e-3
    out = fs.summarize(r, XARM, Kin())
    assert abs(out["tracking"]["along_mm"]["p50"]) < 1e-6 and abs(out["tip_lag_mm"]["max"]) < 1e-6
    assert fs.answered(r, 0.0) is r


def test_a_compressed_ring_reads_as_the_plain_one(tmp_path):
    """A later stack compresses the ring to .bin.zst (scripts/lib/flight_pack.py); the reader takes either."""
    import shutil
    import subprocess

    import pytest

    if shutil.which("zstd") is None:
        pytest.skip("no zstd on this host")
    r = np.zeros(8, dtype=fs.DTYPE)
    r["t"] = np.arange(8) * 0.0025
    plain = tmp_path / "xarm-flight.bin"
    plain.write_bytes(f"tatbot-flight 2 xarm realtime0=1700000000.5 {fs.DTYPE.itemsize}\n".encode() + r.tobytes())
    assert fs.ring_path(tmp_path, "xarm") == plain
    subprocess.run(["zstd", "-q", "--rm", str(plain)], check=True)
    packed = fs.ring_path(tmp_path, "xarm")
    assert packed.name == "xarm-flight.bin.zst"
    assert fs.header(packed)["realtime0"] == 1700000000.5
    assert np.array_equal(fs.read(packed)["t"], r["t"])

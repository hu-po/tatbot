"""scan_report.py: a recorded bag in, the report, its summary and its volume out."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "scan_report.py"
spec = importlib.util.spec_from_file_location("scan_report", SCRIPT)
sr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sr)


def require_ultrasound():
    if not (SCRIPT.parents[3] / "python" / "tatbot_ultrasound" / "src").is_dir():
        pytest.skip("ultrasound sources are absent from this checkout")
    sr.ultrasound_src()


def _pose(face, beam=(0, 0, -1.0), array=(1.0, 0, 0)):
    z = np.asarray(beam, float)
    x = np.asarray(array, float)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    pose[:3, 3] = face
    return pose


def test_a_recorded_bag_is_prepared_end_to_end(tmp_path, monkeypatch, capsys):
    """The command on a real bag: a probe lowered from air onto the phantom and moved, its pose from tf."""
    pytest.importorskip("cv2")
    rosbag2_py = pytest.importorskip("rosbag2_py")

    from geometry_msgs.msg import TransformStamped
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage
    require_ultrasound()
    from tatbot_ultrasound.heads import nominal
    from tatbot_ultrasound.phantom import Phantom

    run_id = "20270101T000000Z-n-0001"
    monkeypatch.setenv("HOME", str(tmp_path))
    run = tmp_path / "tatbot-logs" / "ros-draw" / run_id
    run.mkdir(parents=True)
    (run / "program.json").write_text(json.dumps({"preparation": {"scan_plan": "femoral-vein"}}))
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(run / "bag"), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    for k, (topic, kind) in enumerate({"/tatbot/ultrasound/lines": "sensor_msgs/msg/Image", "/tf": "tf2_msgs/msg/TFMessage",
                                       "/tatbot/ultrasound/geometry": "std_msgs/msg/String"}.items()):
        writer.create_topic(rosbag2_py.TopicMetadata(id=k, name=topic, type=kind, serialization_format="cdr"))
    head, rng = nominal("convex", 40.0), np.random.default_rng(0)
    s = np.arange(head.samples)
    ring = np.where(s * head.sample_mm < 12, 160 - .8 * s + 30 * np.cos(2 * np.pi * s / 24), 20)
    record = {"head": head.as_dict(), "settings": {"model": "phantom"}, "frame_id": "xarm/ultrasound"}
    writer.write("/tatbot/ultrasound/geometry", serialize_message(String(data=json.dumps(record))), 10**9)
    for n in range(50):
        ns = 10**9 + n * 80_000_000
        z, y = (0.05, 0.0) if n < 20 else (0.0, 0.001 * (n - 20))
        tf = TransformStamped()
        tf.header.frame_id, tf.child_frame_id = "world", "xarm/ultrasound"
        tf.transform.translation.y, tf.transform.translation.z = y, z
        tf.transform.rotation.x, tf.transform.rotation.w = 1.0, 0.0                    # the beam points down
        lines = (np.clip(ring + rng.normal(0, 4, (head.lines, head.samples)), 0, 255).astype(np.uint8) if n < 20
                 else Phantom().lines(head, _pose([0.0, y, 0.0]), gain_db=80.0))
        image = Image(height=head.lines, width=head.samples, encoding="mono8", step=head.samples, data=lines.tobytes())
        for msg in (tf, image):
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 10**9)
        writer.write("/tf", serialize_message(TFMessage(transforms=[tf])), ns)
        writer.write("/tatbot/ultrasound/lines", serialize_message(image), ns)
    del writer                                                                         # closes the bag

    assert sr.main(["--list"]) == 0
    (before,) = json.loads(capsys.readouterr().out)["scans"]
    assert (before["run_id"], before["frames"], before["prepared"]) == (run_id, 50, False)
    assert sr.main([run_id]) == 0
    assert capsys.readouterr().out.startswith(f"scan-report: {run}/scan (")
    read = json.loads((run / "scan" / "summary.json").read_text())
    assert read["verdict"]["grade"] == "good" and read["coupled_frames"] == 30
    assert read["confidence"]["median_depth_score"] > 0.1
    assert read["confidence"]["peak_depth_score"] >= read["confidence"]["median_depth_score"] and read["area_cm2"] > 5
    page = (run / "scan" / "report.html").read_text()
    assert json.loads(page.split('id="report">')[1].split("</script>")[0].replace("<\\/", "</"))["scan_plan"] == "femoral-vein"   # survives `--fetch`
    assert {f.name for f in (run / "scan").iterdir()} == {"report.html", "summary.json", "volume.nrrd"}
    (scan,) = sr.list_scans(tmp_path / "tatbot-logs")
    assert scan["prepared"] and scan["verdict"] == read["verdict"]


def test_gel_left_on_the_lens_is_no_contact_and_a_run_that_starts_with_it_still_has_its_air():
    """Three scans of the practice block in a row, 2026-12-31: gel rings as skin does, so the first read 121 s of contact
    where there were 50, and the next two had no air to start from: "Contact unknown", and no volume."""
    require_ultrasound()
    from tatbot_ultrasound.heads import nominal
    head, rng = nominal("linear", 40.0), np.random.default_rng(0)
    s = np.arange(head.samples)

    def frame(on_block):
        gel = np.where(s * head.sample_mm < 5, 190 - .5 * s, 0) + rng.normal(0, 12, (head.lines, head.samples)) * (s * head.sample_mm < 5)
        return np.clip(rng.normal(90, 25, gel.shape) if on_block else gel + 8, 0, 255).astype(np.uint8)

    on = np.array(([False] * 20 + [True] * 20) * 2)
    air = sr.in_the_air([None if k < 3 else 1.0 if block else 0.05 for k, block in enumerate(on)])
    assert (air == ~on).all()
    fractions, flags, reference = sr.coupling([frame(block) for block in on], head, {}, air)
    assert reference is not None
    assert (fractions[on] > 0.9).all() and not fractions[~on].any()
    assert not sr.in_the_air([0.05] * 80).any()          # nothing in the run hears deep: silence says nothing

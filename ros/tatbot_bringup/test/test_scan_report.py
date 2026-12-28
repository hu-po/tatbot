"""scan_report.py: which frames a report keeps, where they go on the page, and what the page carries."""
import base64
import importlib.util
import json
import os
import threading
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "scan_report.py"
spec = importlib.util.spec_from_file_location("scan_report", SCRIPT)
sr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sr)


def test_it_keeps_every_frame_near_contact_and_one_a_second_elsewhere():
    t = np.arange(0, 100, 0.1)                                   # 10 fps for 100 s
    coupled = np.zeros(len(t), bool)
    coupled[(t >= 50) & (t < 52)] = True
    kept = sr.pick_frames(t, coupled, pad_s=5.0, every_s=1.0)
    near = (t[kept] >= 45) & (t[kept] <= 57)
    assert np.array_equal(kept[near], np.flatnonzero((t >= 45 - 1e-9) & (t <= 57 + 1e-9)))
    far = t[kept][~near]
    assert len(far) == pytest.approx(100 - 12, abs=2)            # one per second outside the padded stretch


def test_two_contacts_apart_keep_two_stretches_not_the_gap_between():
    t = np.arange(0, 200, 0.1)
    coupled = (np.abs(t - 20) < 0.5) | (np.abs(t - 180) < 0.5)
    kept = t[sr.pick_frames(t, coupled, pad_s=2.0, every_s=1.0)]
    assert 9 <= ((kept >= 100) & (kept < 110)).sum() <= 11   # the gap between them: one a second


def test_it_stays_under_its_frame_limit():
    t = np.arange(0, 100, 0.01)
    kept = sr.pick_frames(t, np.ones(len(t), bool), limit=500)
    assert len(kept) <= 500 and kept[0] == 0 and kept[-1] == len(t) - 1


def _pose(face, beam=(0, 0, -1.0), array=(1.0, 0, 0)):
    z = np.asarray(beam, float)
    x = np.asarray(array, float)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    pose[:3, 3] = face
    return pose


def test_the_page_is_centred_on_the_contact_with_z_against_the_beam():
    poses = np.stack([_pose([0.1, 0.2, 0.3]), _pose([0.2, 0.2, 0.3]), _pose([5.0, 5.0, 5.0])])
    centre, rows = sr.display_frame(poses, np.array([True, True, False]))
    assert centre == pytest.approx([0.15, 0.2, 0.3])
    assert rows[2] == pytest.approx([0, 0, 1])                   # the beam points down the page
    shown = sr.to_display([[0.15, 0.2, 0.25]], centre, rows)
    assert shown[0] == pytest.approx([0, 0, -50])                # 50 mm along the beam is 50 mm down


def test_zero_depth_is_where_the_probe_stayed_not_the_mean_of_its_touches():
    poses = np.stack([_pose([0.1, 0.2, 0.312]), *[_pose([0.1, 0.2, 0.3])] * 5])        # a light touch 12 mm up, then the scan
    centre, _ = sr.display_frame(poses, np.ones(6, bool))
    assert centre == pytest.approx([0.1, 0.2, 0.3])


def test_an_image_point_lands_along_the_beam_and_the_array():
    pose = _pose([1.0, 2.0, 3.0])
    world = sr.image_to_world(pose, [(10.0, 0.0), (0.0, 20.0)])
    assert world[0] == pytest.approx([1.01, 2.0, 3.0])          # x along the array
    assert world[1] == pytest.approx([1.0, 2.0, 2.98])          # z along the beam


def test_bone_records_pair_by_their_stamp_within_tolerance():
    records = {1_000_000_000: ["a"], 2_000_000_000: ["b"]}
    out = sr.pair_by_stamp([1_000_000_500, 1_500_000_000, 2_010_000_000], records)
    assert out == [["a"], None, ["b"]]


def test_pictures_pack_into_one_blob_with_their_spans():
    blob, spans = sr.pack_jpegs([b"\xff\xd8one", b"\xff\xd8two!"])
    raw = base64.b64decode(blob)
    assert [raw[o:o + n] for o, n in spans] == [b"\xff\xd8one", b"\xff\xd8two!"]


def test_the_page_holds_its_data_and_no_string_can_close_the_script():
    page = sr.render("<script>__REPORT_DATA__</script>", {"text": "</script><b>"})
    assert page.count("</script>") == 1
    assert json.loads(page[len("<script>"):-len("</script>")]) == {"text": "</script><b>"}


def test_the_template_has_its_one_placeholder():
    assert sr.TEMPLATE.read_text().count("__REPORT_DATA__") == 1


def test_the_summary_counts_coupled_time_and_bone():
    t = np.arange(0, 10, 0.1)
    fractions = np.zeros(len(t))
    fractions[20:30] = 0.25
    s = sr.summary(t, fractions, 160, [[], [[1, 2]], None], True)
    assert (s["coupled_frames"], s["coupled_s"], s["peak_lines"], s["bone_frames"]) == (10, 1.0, 40, 1)


@pytest.mark.parametrize(("shares", "referenced", "grade"), [
    ([0, 0], True, "none"), ([0, .2, .2, .9], True, "weak"), ([0, .8, .9], True, "good"), ([0, 0], False, "unknown")])
def test_the_verdict_grades_the_typical_contact_not_its_best_moment(shares, referenced, grade):
    assert sr.verdict(np.array(shares, float), 160, referenced)["grade"] == grade


def _run(root, name, status=None, frames=None, prepared=None, workflow="ros-draw", pid=0):
    run = root / workflow / name
    run.mkdir(parents=True)
    if status:
        (run / "meta.json").write_text(json.dumps({"status": status, "pid": pid}))
    if frames is not None:
        (run / "bag").mkdir()
        (run / "bag" / "metadata.yaml").write_text(
            "info:\n  duration:\n    nanoseconds: 12500000000\n  topics:\n"
            f"    - topic_metadata:\n        name: /tatbot/ultrasound/lines\n      message_count: {frames}\n")
    if prepared:
        (run / "scan").mkdir()
        (run / "scan" / "summary.json").write_text(json.dumps(prepared))


def test_the_list_has_probe_runs_only_newest_first_and_keeps_a_scan_whose_bag_is_gone(tmp_path):
    _run(tmp_path, "20270101T000000Z-n-0001", prepared={"frames": 9, "verdict": {"grade": "good"}})
    _run(tmp_path, "20270102T000000Z-n-0002", frames=0)                        # no probe fitted
    _run(tmp_path, "20270103T000000Z-n-0003", frames=40, workflow="ros-touch")
    listed = sr.list_scans(tmp_path)
    assert [(s["run_id"][-4:], s["prepared"], s["frames"]) for s in listed] == [("0003", False, 40), ("0001", True, 9)]
    assert listed[0]["seconds"] == 12.5


def test_it_sees_a_run_in_progress_but_not_a_dead_ones_record(tmp_path):
    import os
    _run(tmp_path, "20270101T000000Z-n-0001", status="running", pid=2**22 + 1)
    assert sr.running(tmp_path) is None
    _run(tmp_path, "20270102T000000Z-n-0002", status="running", pid=os.getpid())
    assert sr.running(tmp_path) == "20270102T000000Z-n-0002"


def sweep(head_kind="linear"):
    """A phantom scanned for 30 frames after 20 in air, as a run's bag would give it."""
    import sys
    sys.path.insert(0, str(SCRIPT.parents[3] / "python" / "tatbot_ultrasound" / "src"))
    from tatbot_ultrasound.contact import AirReference
    from tatbot_ultrasound.heads import nominal
    from tatbot_ultrasound.phantom import Phantom
    head = nominal(head_kind, 40.0)
    rng, k = np.random.default_rng(0), np.arange(head.samples)
    ring = np.where(k < 80, 160 - .8 * k + 30 * np.cos(2 * np.pi * k / 24), 12)
    air = [np.clip(ring + rng.normal(0, 3, (head.lines, head.samples)), 0, 255).astype(np.uint8) for _ in range(20)]
    down = [_pose([0.4, 0.1 + 0.001 * n, 0.0], array=(1.0, 0, 0)) for n in range(30)]
    skin = [Phantom().lines(head, pose, gain_db=80.0) for pose in down]
    poses = [_pose([0.4, 0.1, 0.05])] * 20 + down
    flags = [np.zeros(head.lines, bool)] * 20 + [np.ones(head.lines, bool)] * 30
    reference = AirReference.from_frames("k", np.stack(air), "asked")
    t = np.arange(50) / 12.5
    record = {"head": head.as_dict(), "settings": {"model": "phantom"}}
    contact = (np.array([f.mean() for f in flags]), flags, reference)
    about = {"run_id": "20270101T000000Z-n-0001", "workflow": "ros-draw", "started": "2027-01-01T00:00:00Z", "tool": "phantom"}
    return sr.compose(about, record, air + skin, t, contact, np.arange(50), dict(enumerate(poses)), [None] * 50,
                      {"events": [], "phases": [{"t": 0.0, "op": "scan", "phase": "travel"}, {"t": 1.6, "op": "scan", "phase": "draw"}]},
                      lambda centre, rows: None)


def test_a_sweep_becomes_a_page_a_summary_and_a_volume_of_where_it_went():
    pytest.importorskip("cv2")
    import gzip
    files = sweep()
    assert list(files)[-1] == "summary.json"                     # written last: it marks the scan as prepared
    read = json.loads(files["summary.json"])
    assert read["verdict"]["grade"] == "good" and read["coupled_frames"] == 30
    assert read["confidence"]["median_depth_score"] > 0.1
    assert read["confidence"]["peak_depth_score"] >= read["confidence"]["median_depth_score"]
    header, body = files["volume.nrrd"].split(b"\n\n", 1)
    nx, ny, nz = (int(n) for n in header.split(b"sizes: ")[1].split(b"\n")[0].split())
    levels = np.frombuffer(gzip.decompress(body), np.uint8).reshape(nz, ny, nx)
    assert ny * 0.8 == pytest.approx(30, abs=3) and nz * 0.8 == pytest.approx(41, abs=2)    # 29 mm swept, 40 mm deep
    assert (levels > 40).any() and b"tatbot.scan-report/2" in files["report.html"]


def _report_data(html: bytes) -> dict:
    text = html.decode()
    start, end = text.index('id="report">') + len('id="report">'), text.index("</script>", text.index('id="report">'))
    return json.loads(text[start:end].replace("<\\/", "</"))


def labelled_sweep():
    """Air, then the probe on the phantom at the origin, where the vessel is in the picture."""
    import sys
    sys.path.insert(0, str(SCRIPT.parents[3] / "python" / "tatbot_ultrasound" / "src"))
    from tatbot_ultrasound.contact import AirReference
    from tatbot_ultrasound.heads import nominal
    from tatbot_ultrasound.phantom import Phantom
    head = nominal("linear", 40.0)
    rng, k = np.random.default_rng(0), np.arange(head.samples)
    ring = np.where(k < 80, 160 - .8 * k + 30 * np.cos(2 * np.pi * k / 24), 12)
    air = [np.clip(ring + rng.normal(0, 3, (head.lines, head.samples)), 0, 255).astype(np.uint8) for _ in range(8)]
    on_skin = _pose([0.0, 0.0, 0.0])
    skin = [Phantom().lines(head, on_skin, gain_db=80.0) for _ in range(12)]
    poses = [_pose([0.0, 0.0, 0.05])] * 8 + [on_skin] * 12
    flags = [np.zeros(head.lines, bool)] * 8 + [np.ones(head.lines, bool)] * 12
    reference = AirReference.from_frames("k", np.stack(air), "asked")
    t = np.arange(20) / 12.5
    record = {"head": head.as_dict(), "settings": {"model": "phantom"}}
    contact = (np.array([f.mean() for f in flags]), flags, reference)
    about = {"run_id": "20270101T000000Z-n-0001", "workflow": "ros-draw", "started": "2027-01-01T00:00:00Z",
             "tool": "phantom"}
    return sr.compose(about, record, air + skin, t, contact, np.arange(20), dict(enumerate(poses)), [None] * 20,
                      {"events": [], "phases": []}, lambda centre, rows: None)


def test_a_phantom_coupled_scan_carries_display_labels_and_the_non_medical_note():
    pytest.importorskip("cv2")
    files = labelled_sweep()
    read = json.loads(files["summary.json"])
    html = files["report.html"].decode()
    data = _report_data(files["report.html"])
    coupled = [row for row in data["rows"] if row["frac"] > 0]
    air = [row for row in data["rows"] if row["frac"] <= 0]
    kinds = {item["text"].split()[0] for row in coupled for item in row["labels"]}
    assert {"Bone", "Muscle", "Vessel"} <= kinds
    assert read["labels_present"] == ["Bone", "Muscle", "Vessel"]
    assert read["disclaimer"] == sr.DISPLAY_NOTE == "Display labels only — not a medical diagnosis"
    assert sr.DISPLAY_NOTE in html and "Labels" in html
    assert all(item["display_only"] is True and "depth_mm" in item and "u" in item and "v" in item
               for row in coupled for item in row["labels"])
    assert all(row["labels"] == [] for row in air)
    assert "http://" not in html
    assert html.count("https://") == html.count("https://cdn.jsdelivr.net")


def air_sweep():
    """A probe that never left air: every frame uncoupled, so the scan carries no labels."""
    import sys
    sys.path.insert(0, str(SCRIPT.parents[3] / "python" / "tatbot_ultrasound" / "src"))
    from tatbot_ultrasound.contact import AirReference
    from tatbot_ultrasound.heads import nominal
    head = nominal("linear", 40.0)
    rng, k = np.random.default_rng(0), np.arange(head.samples)
    ring = np.where(k < 80, 160 - .8 * k + 30 * np.cos(2 * np.pi * k / 24), 12)
    air = [np.clip(ring + rng.normal(0, 3, (head.lines, head.samples)), 0, 255).astype(np.uint8) for _ in range(20)]
    poses = [_pose([0.4, 0.1, 0.05])] * 20
    flags = [np.zeros(head.lines, bool)] * 20
    reference = AirReference.from_frames("k", np.stack(air), "asked")
    t = np.arange(20) / 12.5
    record = {"head": head.as_dict(), "settings": {"model": "phantom"}}
    contact = (np.zeros(20), flags, reference)
    about = {"run_id": "20270101T000000Z-n-0001", "workflow": "ros-draw", "started": "2027-01-01T00:00:00Z",
             "tool": "phantom"}
    return sr.compose(about, record, air, t, contact, np.arange(20), dict(enumerate(poses)), [None] * 20,
                      {"events": [], "phases": []}, lambda centre, rows: None)


def test_an_air_scan_carries_zero_labels():
    pytest.importorskip("cv2")
    files = air_sweep()
    read = json.loads(files["summary.json"])
    data = _report_data(files["report.html"])
    assert read["coupled_frames"] == 0 and read["labels_present"] == []
    assert "confidence" not in read and "drift" not in read
    assert read["disclaimer"] == sr.DISPLAY_NOTE
    assert all(row["labels"] == [] for row in data["rows"])
    assert sr.DISPLAY_NOTE in files["report.html"].decode()


def test_a_recorded_bag_is_prepared_end_to_end(tmp_path, monkeypatch, capsys):
    """The command on a real bag: a probe lowered from air onto the phantom and moved, its pose from tf."""
    pytest.importorskip("cv2")
    rosbag2_py = pytest.importorskip("rosbag2_py")
    import sys

    from geometry_msgs.msg import TransformStamped
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage
    sys.path.insert(0, str(SCRIPT.parents[3] / "python" / "tatbot_ultrasound" / "src"))
    from tatbot_ultrasound.heads import nominal
    from tatbot_ultrasound.phantom import Phantom

    run_id = "20270101T000000Z-n-0001"
    monkeypatch.setenv("HOME", str(tmp_path))
    run = tmp_path / "tatbot-logs" / "ros-draw" / run_id
    run.mkdir(parents=True)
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
    assert {f.name for f in (run / "scan").iterdir()} == {"report.html", "summary.json", "volume.nrrd"}
    (scan,) = sr.list_scans(tmp_path / "tatbot-logs")
    assert scan["prepared"] and scan["verdict"] == read["verdict"]


def _probe_run(log_root: Path, workflow: str, run_id: str, probe: bool = True, status: str = "ok") -> Path:
    run = log_root / workflow / run_id
    (run / "bag").mkdir(parents=True)
    topic = "/tatbot/ultrasound/lines" if probe else "/tf"
    (run / "bag" / "metadata.yaml").write_text(
        f"duration:\n  nanoseconds: 5000000000\nname: {topic}\n  message_count: 9\n")
    (run / "meta.json").write_text(json.dumps({"status": status, "pid": os.getpid()}))
    return run


def test_newest_makes_the_newest_draw_with_the_probe_once(tmp_path, monkeypatch):
    logs = tmp_path / "tatbot-logs"
    run = _probe_run(logs, "ros-draw", "20270102T000000Z-node-0002")
    _probe_run(logs, "ros-draw", "20270101T000000Z-node-0001")
    _probe_run(logs, "ros-draw", "20270103T000000Z-node-0003", probe=False)
    _probe_run(logs, "ros-touch", "20270104T000000Z-node-0004")
    made = []

    def build(run, surface_now):
        made.append(run.name)
        read = {"frames": 9, "coupled_frames": 3, "verdict": {"text": "Good"}}
        return {"report.html": b"page", "summary.json": json.dumps(read).encode()}

    monkeypatch.setattr(sr, "build", build)
    monkeypatch.setattr(sr, "QUIET_S", 0.0)
    monkeypatch.setattr(sr.signal, "signal", lambda *_: None)
    monkeypatch.setattr(sr, "start_over_on_a_run", lambda _logs: None)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert sr.main(["--newest"]) == sr.main(["--newest"]) == sr.main([run.name]) == 0
    assert made == [run.name]
    os.utime(run / "scan" / "summary.json", (0, 0))                     # made by an older version: made again
    assert sr.main(["--newest"]) == 0 and made == [run.name] * 2


def test_a_scan_waits_for_a_calibration_and_starts_over_when_a_run_begins(tmp_path, monkeypatch, capsys):
    logs = tmp_path / "tatbot-logs"
    run = _probe_run(logs, "ros-draw", "20270101T000000Z-node-0001")
    monkeypatch.setenv("HOME", str(tmp_path))
    busy = _probe_run(logs, "ros-register", "20270102T000000Z-node-0002", status="running")
    assert sr.main([run.name]) == sr.BUSY and "ros-register" not in capsys.readouterr().err
    again = []
    monkeypatch.setattr(sr.os, "execv", lambda program, argv: again.append(argv))
    sr.start_over_on_a_run(logs)
    assert len(again) == 1
    monkeypatch.setattr(sr, "QUIET_S", 0.2)
    monkeypatch.setattr(sr, "POLL_S", 0.05)
    waiting = threading.Thread(target=sr.wait_for_quiet, args=(logs,))
    waiting.start()
    waiting.join(0.5)
    assert waiting.is_alive()
    (busy / "meta.json").write_text(json.dumps({"status": "ok", "pid": os.getpid()}))
    waiting.join(5)
    assert not waiting.is_alive()


def test_places_tilted_on_the_skin_get_a_wide_picture_each_and_the_verdict_is_theirs():
    """A slow light touch, then two places tilted with a hop between that leaves a line or two reading coupled."""
    pytest.importorskip("cv2")
    sr.ultrasound_src()
    from tatbot_ultrasound.contact import AirReference
    from tatbot_ultrasound.heads import nominal
    head, n = nominal("convex", 40.0), 260
    rng = np.random.default_rng(0)
    air = np.clip(12 + rng.normal(0, 3, (15, head.lines, head.samples)), 0, 255).astype(np.uint8)
    t = np.arange(n) / 12.5
    lines, flags, poses = [air[0]] * n, [], {}
    for i in range(n):
        on = np.zeros(head.lines, bool)
        tilting = 120 <= i < 180 or 192 <= i < 252
        on[: 10 if i < 110 else (120 if tilting else (2 if i >= 180 else 0))] = True
        flags.append(on)
        a = np.radians(8 * np.sin(i / 5)) if tilting else 0.0
        poses[i] = np.array([[np.cos(a), 0, np.sin(a), 0.4], [0, 1, 0, 0.01 * (i > 185)], [-np.sin(a), 0, np.cos(a), 0],
                             [0, 0, 0, 1.0]])
    reference = AirReference.from_frames("k", air, "asked")
    places, files, frames = sr.wide_places(lines, t, flags, reference, head, poses)
    assert [p["frames"] for p in places] == [60, 60] and [p["lines_ever"] for p in places] == [120, 120]
    assert sorted(files) == ["place-1.png", "place-2.png"] and all(b.startswith(b"\x89PNG") for b in files.values())
    fractions = np.array([f.mean() for f in flags])
    assert sr.verdict(fractions, head.lines, True)["grade"] == "weak"
    assert sr.verdict(fractions[frames], head.lines, True)["grade"] == "good"


def test_switching_between_bmode_and_colour_flow_line_counts_does_not_crash_scan_report():
    """On SX-8CT convex, B-mode has 160 lines and colour-flow has 128 lines. Toggling colour-flow mid-run
    crashed coupling(), pictures(), compound() and display_labels() with shape mismatches."""
    pytest.importorskip("cv2")
    sr.ultrasound_src()
    from tatbot_ultrasound import link
    from tatbot_ultrasound.colour import colour_geometry
    from tatbot_ultrasound.phantom import Phantom

    head_b = link.MODELS["SX-8CT"].heads["A"].geometry(0)
    head_c = colour_geometry(head_b)
    rng, s = np.random.default_rng(0), np.arange(head_b.samples)
    ring = np.where(s * head_b.sample_mm < 12, 160 - 0.8 * s + 30 * np.cos(2 * np.pi * s / 24), 20)
    air_b = [np.clip(ring + rng.normal(0, 3, (head_b.lines, head_b.samples)), 0, 255).astype(np.uint8) for _ in range(18)]
    skin_b = [Phantom().lines(head_b, _pose([0.0, 0.001 * n, 0.0]), gain_db=80.0) for n in range(10)]
    skin_c = [Phantom().lines(head_c, _pose([0.0, 0.010 + 0.001 * n, 0.0]), gain_db=80.0) for n in range(6)]
    all_lines = air_b + skin_b + skin_c
    t = np.arange(len(all_lines)) / 12.5
    settings = {"head": "A", "gain_db": 80.0, "model": "SX-8CT"}
    contact = sr.coupling(all_lines, head_b, settings)
    fractions, _flags, reference = contact
    assert reference is not None and int((fractions > 0).sum()) == 10
    poses = {i: _pose([0.0, 0.001 * max(0, i - 18), 0.05 if i < 18 else 0.0]) for i in range(len(all_lines))}
    record = {"head": head_b.as_dict(), "settings": settings}
    about = {"run_id": "20270101T000000Z-n-0099", "workflow": "ros-draw", "started": "2027-01-01T00:00:00Z",
             "tool": "eagleview-dual-convex"}
    files = sr.compose(about, record, all_lines, t, contact, np.arange(len(all_lines)), poses,
                       [None] * len(all_lines), {"events": [], "phases": []}, lambda centre, rows: None)
    read = json.loads(files["summary.json"])
    assert read["frames"] == len(all_lines) and read["coupled_frames"] == 10 and "report.html" in files


def test_slices_close_together_join_and_far_ones_do_not():
    mean = np.full((2, 12, 1), np.nan)
    mean[0, 1], mean[0, 5], mean[0, 11] = 10.0, 50.0, 90.0
    out = sr.joined(mean, 4)
    assert out[0, 1:6, 0].tolist() == [10.0, 20.0, 30.0, 40.0, 50.0]             # 4 apart: a line between them
    assert np.isnan(out[0, 6:11]).all() and np.isnan(out[0, 0]).all()           # 6 apart, and past the first
    assert np.isnan(out[1]).all() and np.isnan(mean[0, 2]).all()                 # an unscanned row; the input is kept


@pytest.mark.parametrize("ys, fan_deg, solid, says", [
    ([0.0] * 6, 0.0, False, "One flat slice"),                                    # a roll and its taps, 2026-12-23
    ([0.0, 14.0, 28.0], 0.0, False, "gaps up to 14 mm"),
    (list(range(0, 40, 3)), 0.0, True, "3D block 39 mm thick"),
    ([0.0, 0.0, 0.0], 5.0, True, "3D block"),                                     # a fan opens below the face
])
def test_it_says_whether_the_pictures_make_a_block(ys, fan_deg, solid, says):
    shown = {}
    for i, y in enumerate(ys):
        a = np.radians(fan_deg * (i - 1))
        shown[i] = np.eye(4)
        shown[i][:3, 2], shown[i][1, 3] = [0.0, np.sin(a), -np.cos(a)], y / 1000
    read = sr.block(shown, list(shown), 90.0)
    assert read["solid"] is solid and says in read["text"]
    assert sr.block(shown, [], 90.0) is None


def test_a_vessel_crossing_the_slices_keeps_its_size_and_its_course():
    """Taps 3 mm apart over a 6 mm vessel at 20 degrees to the scan: wall to wall and slope, between slices too."""
    sweep()                                                                      # puts the probe package on the path
    from tatbot_ultrasound.contact import AirReference
    from tatbot_ultrasound.heads import nominal
    from tatbot_ultrasound.phantom import Phantom
    head, turn = nominal("convex", 40.0), np.radians(20.0)
    world = np.eye(4)
    world[:2, :2] = [[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]]   # its axis: +y leaning to +x
    phantom = Phantom(world_from_phantom=world, vessel_depth_mm=12.0, vessel_radius_mm=3.0)
    shown = {n: _pose([0.0, 0.003 * n, 0.0], array=(1.0, 0, 0)) for n in range(-4, 5)}
    lines = {n: phantom.lines(head, pose, gain_db=80.0) for n, pose in shown.items()}
    silent = AirReference.from_frames("k", np.zeros((15, head.lines, head.samples), np.uint8), "asked")
    grid = sr.compound(lines, {n: np.ones(head.lines, bool) for n in shown}, silent, head, shown)
    levels, mm = sr.volume_levels(grid).astype(float), grid.voxel_m * 1000
    x, y, z = (grid.origin_m[a] * 1000 + (np.arange(levels.shape[a]) + 0.5) * mm for a in range(3))
    centres, heights = [], []
    for j in np.flatnonzero(np.abs(y) < 11):
        dark = (levels[:, j] > 0) & (levels[:, j] < 60) & (np.abs(x)[:, None] < 10) & (np.abs(z + 12) < 4)[None, :]
        i, _ = np.nonzero(dark)
        centres.append((y[j], x[i].mean()))
        column = levels[int(np.argmin(np.abs(x - x[i].mean()))), j]
        upper, lower = (z > -12) & (z < -7.5), (z < -12) & (z > -16.5)
        heights.append(z[upper][column[upper].argmax()] - z[lower][column[lower].argmax()])
    assert len(centres) >= 25                                                    # every voxel, not only the 9 taps
    slope = np.polyfit(*np.array(centres).T, 1)[0]
    assert slope == pytest.approx(np.tan(turn), abs=0.04)
    assert np.median(heights) == pytest.approx(6.0, abs=mm)


def test_a_simulated_probe_touches_only_while_an_op_reaches_for_the_skin():
    """The phantom's skin is an endless plane: an arm at rest under it saw echoes before the scan began."""
    sr.ultrasound_src()
    blank, echoes = np.full((8, 64), 2, np.uint8), np.full((8, 64), 90, np.uint8)
    phases = [{"t": 0.0, "op": "", "phase": "lift"}, {"t": 2.0, "op": "f1", "phase": "travel"}, {"t": 3.0, "op": "f1", "phase": "draw"}]
    fractions, flags, reference = sr.phantom_coupling([echoes, echoes, echoes, blank], np.array([10.0, 12.5, 13.5, 14.0]), phases)
    assert fractions.tolist() == [0, 0, 1, 0] and flags[2].all() and reference[(8, 64)].lines.max() == 0


@pytest.mark.parametrize(("hardware", "source", "simulated"), [
    ("real", "probe", False), ("mock", "sim", True), ("real", "sim", True), ("sim", None, True), (None, None, None)])
def test_a_scan_says_whether_it_was_simulated(hardware, source, simulated):
    assert sr.origin({"hardware": hardware}, {"source": source})["simulated"] is simulated


def test_a_run_folder_is_found_wherever_it_lies(tmp_path):
    (tmp_path / "kept" / "bag").mkdir(parents=True)
    assert sr.find_run(tmp_path / "logs", str(tmp_path / "kept")) == tmp_path / "kept"


def test_a_still_with_the_arm_over_the_place_is_told_from_one_in_other_light():
    k, centre = {"fx": 600.0, "fy": 600.0, "ppx": 640.0, "ppy": 360.0}, (0.0, 0.0, 1.0)
    skin = np.full((720, 1280, 3), (120, 150, 200), np.uint8)
    arm = skin.copy()
    arm[300:420, 600:700] = 30
    assert sr.hidden(arm, skin, k, centre) and not sr.hidden((skin * 0.85).astype(np.uint8), skin, k, centre)
    arm[:, :] = skin
    arm[300:420, 600:625] = 30                                               # only the picture's edge of it
    assert not sr.hidden(arm, skin, k, centre)
    assert not sr.hidden(skin, skin[:350], k, centre)                        # not the same view


def test_a_session_photo_keeps_only_the_scans_surroundings():
    k = {"fx": 640.0, "fy": 640.0, "ppx": 640.0, "ppy": 360.0}
    left, top, right, bottom = sr.photo_crop((1280, 720), k, (0.0, 0.0, 1.0))
    assert (left, right) == (640 - 352, 640 + 352) and (top, bottom) == (360 - 243, 360 + 243)
    assert sr.photo_crop((1280, 720), k, (-0.9, 0.0, 1.0))[0] == 0           # cut at the picture's edge
    left, _, right, _ = sr.photo_crop((1280, 720), k, (5.0, 0.0, 1.0))
    assert right - left < 50                                                 # outside its view: no photo is kept


def test_report_separates_a_planned_return_from_a_measured_pair():
    pytest.importorskip("cv2")
    sr.ultrasound_src()
    from tatbot_ultrasound import heads, phantom, strategy
    head = heads.nominal("linear", 40.)
    target = 24.
    a = _pose([0., 0., 0.])
    b = _pose([0., 0., 0.], array=(0., 1., 0.))
    t = np.arange(16) / 13
    for second in (a, b):
        poses = dict(enumerate([a] * 8 + [second] * 8))
        scene = phantom.Phantom(vessel_depth_mm=target, bone_depth_mm=36)
        lines = [scene.lines(head, pose) for pose in poses.values()]
        phases = [{"t": 0., "phase": "draw", "op": "f1"}]
        choice = strategy.optimize("linear", target)
        record = {"head": head.as_dict(), "settings": choice, "source": "sim",
                  "selection": choice, "plan": {"cross_plane": True}}
        about = {"run_id": "sample", "workflow": "ros-draw", "started": None, "tool": "phantom"}
        files = sr.compose(about, record, lines, t, sr.phantom_coupling(lines, t, phases), np.arange(len(t)),
                           poses, [None] * len(t), {"events": [], "phases": phases}, lambda *_: None)
        summary = json.loads(files["summary.json"])
        assert _report_data(files["report.html"])["summary"]["strategy"] == summary["strategy"]
        assert bool(summary["strategy"]["pair"]) == (second is b)
        assert "physical mount" in summary["reasoning"][0][1] and "108 settings" in summary["reasoning"][2][1]


def test_over_a_gel_pad_bones_and_labels_count_from_the_skin_and_the_contact_says_nothing_of_it():
    sr.ultrasound_src()
    from tatbot_ultrasound.heads import nominal
    from tatbot_ultrasound.phantom import Phantom
    head, pose, on = nominal("linear", 60.0), _pose([0.0, 0.0, 0.0]), np.ones(128, bool)
    scene = Phantom(vessel_depth_mm=12.0, bone_depth_mm=25.0)
    bare, padded = scene.lines(head, pose, gain_db=80.0), scene.under(20.0).lines(head, pose, gain_db=80.0)
    on = np.ones(head.lines, bool)
    at = [np.median(np.concatenate(sr.bones_under_pad([lines], [on], head, pad)[0])[:, -1])
          for lines, pad in ((bare, 0.0), (padded, 20.0))]
    assert at[1] - at[0] == pytest.approx(20.0, abs=1.0)                    # drawn where the picture shows it
    assert sr.bones_under_pad([padded], [np.zeros(head.lines, bool)], head, 20.0) == [[]]
    picture = {"w": 200, "h": 280, "x0": -25.0, "z0": -1.0, "pixel_mm": 0.25}
    found = [{item["text"].split()[0]: item for item in sr.display_labels(lines, head, on, {}, picture, 1.0, pad)}
             for lines, pad in ((bare, 0.0), (padded, 20.0))]
    assert found[1]["Bone"]["depth_mm"] == pytest.approx(found[0]["Bone"]["depth_mm"], abs=1.0)
    assert found[1]["Bone"]["v"] - found[0]["Bone"]["v"] == pytest.approx(20.0 / 0.25 / 280, abs=0.02)
    fractions = np.full(20, 0.9)
    assert sr.verdict(fractions, 128, True)["grade"] == "good"
    over = sr.verdict(fractions, 128, True, 20.0)
    assert over["grade"] == "unknown" and "does not show that the pad was on the skin" in over["text"]

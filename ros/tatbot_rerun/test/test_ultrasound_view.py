"""The ultrasound display's readers: the geometry record's mesh, mono8 and rgb8 pictures, and the sweep's cloud."""
import numpy as np
import pytest
from sensor_msgs.msg import Image, PointCloud2, PointField
from tatbot_rerun import ultrasound


def test_the_field_mesh_is_textured_across_the_picture():
    geometry = {"picture": {"rows": 101, "cols": 51, "pixel_mm": 0.4, "x0_mm": -10.0, "z0_mm": 0.0},
                "mesh": {"xz_mm": [[-10.2, -0.2], [10.2, -0.2], [10.2, 40.2], [-10.2, 40.2]],
                         "triangles": [[0, 1, 2], [0, 2, 3]]}}
    xyz, uv, triangles = ultrasound.field_mesh(geometry)
    assert xyz[2] == pytest.approx([0.0102, 0.0, 0.0402]) and triangles.dtype == np.uint32
    assert uv[0] == pytest.approx([0.0, 0.0]) and uv[2] == pytest.approx([1.0, 1.0])


def test_mono8_and_rgb8_pictures_are_read_and_padding_is_dropped():
    msg = Image(height=2, width=3, encoding="mono8", step=4, data=bytes(range(8)))
    assert ultrasound.pixels_of(msg).tolist() == [[0, 1, 2], [4, 5, 6]]
    rgb = Image(height=1, width=1, encoding="rgb8", step=3, data=bytes([255, 0, 0]))
    assert ultrasound.pixels_of(rgb).tolist() == [[[255, 0, 0]]]
    padded = Image(height=2, width=2, encoding="rgb8", step=8,
                   data=bytes([255, 0, 0, 0, 0, 255, 9, 9, 255, 255, 0, 1, 2, 3, 8, 8]))
    got = ultrasound.pixels_of(padded)
    assert got.shape == (2, 2, 3)
    assert got[0, 0].tolist() == [255, 0, 0] and got[0, 1].tolist() == [0, 0, 255]
    assert got[1, 0].tolist() == [255, 255, 0] and got[1, 1].tolist() == [1, 2, 3]
    assert ultrasound.pixels_of(Image(height=1, width=1, encoding="bgr8", step=3, data=bytes(3))) is None


def test_the_sweep_cloud_reads_back_its_points_and_grey():
    rows = np.array([(0.1, 0.2, 0.3, 40.0), (1.0, 2.0, 3.0, 250.0)],
                    dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4")])
    fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
              for i, n in enumerate(("x", "y", "z", "intensity"))]
    msg = PointCloud2(height=1, width=2, fields=fields, point_step=16, row_step=32, data=rows.tobytes())
    points, grey = ultrasound.cloud_points(msg)
    assert points[1] == pytest.approx([1.0, 2.0, 3.0]) and grey.tolist() == [40.0, 250.0]


def test_the_probe_state_goes_to_the_kiosk_and_its_contact_share_to_the_viewer():
    import json
    from types import SimpleNamespace

    from std_msgs.msg import String

    logged, sent = [], []
    rr = SimpleNamespace(log=lambda path, value: logged.append((path, value)), Scalars=lambda v: ("scalars", v))
    node = SimpleNamespace(create_subscription=lambda *args, **kwargs: None, rr=rr, failed=set(), bus=object(),
                           tr=SimpleNamespace(RateLimiter=lambda hz: None, set_capture_time=lambda ns: None))
    view = ultrasound.UltrasoundView(node, "draw/ros")
    view.pub = view.status_pub = SimpleNamespace(put=sent.append)                  # the bus is open
    status = {"source": "probe", "fps": 12.5, "link": {"state": "streaming"},
              "contact": {"reference": {"origin": "asked"}, "fraction": 0.5}}
    view.on_status(String(data=json.dumps(status)))
    assert logged == [("draw/ros/ultrasound_contact", ("scalars", 0.5))]
    message = json.loads(sent[0])
    assert (message["kind"], message["link"], message["contact"], message["air"], message["mode"]) == (
        "status", "streaming", 0.5, "asked", None)
    view.on_status(String(data=json.dumps({"source": "probe", "link": {"state": "not joined"}})))
    assert len(logged) == 1 and json.loads(sent[1])["link"] == "not joined"           # no share, no scalar


def test_the_bone_line_is_drawn_only_on_the_picture_it_was_traced_in():
    record = {"stamp_ns": 7, "surfaces": [[[-1.0, 20.0], [1.0, 21.0]], [[0.0, 3.0]]]}
    (surface,) = ultrasound.bone_surfaces(record, 7)                        # a single point is no line
    assert surface.tolist() == [[-1.0, 20.0], [1.0, 21.0]]
    assert ultrasound.bone_surfaces(record, 8) == [] and ultrasound.bone_surfaces(None, 7) == []


def test_a_replay_rebuilds_the_picture_from_the_bagged_lines():
    """Bags keep the raw lines, not the picture: replaying, the view scan-converts them at the record's grid."""
    import sys
    from types import SimpleNamespace

    from tatbot_description import repo_root

    sys.path.insert(0, str(repo_root() / "python" / "tatbot_ultrasound" / "src"))
    from tatbot_ultrasound.geometry import ScanConverter
    from tatbot_ultrasound.heads import nominal

    subscribed = []
    node = SimpleNamespace(create_subscription=lambda kind, topic, *a, **k: subscribed.append(topic), failed=set(),
                           tr=SimpleNamespace(RateLimiter=lambda hz: None))
    view = ultrasound.UltrasoundView(node, "draw/ros", rebuild=True)
    assert "/tatbot/ultrasound/lines" in subscribed
    head = nominal("linear", 40.0)
    expected = ScanConverter(head, 0.2)(np.full((head.lines, head.samples), 90, np.uint8))
    view.geometry = {"head": head.as_dict(), "picture": {"pixel_mm": 0.2, "rows": expected.pixels.shape[0],
                                                         "cols": expected.pixels.shape[1]}}
    shown = []
    view.on_image = shown.append
    lines = np.full((head.lines, head.samples), 90, np.uint8)
    msg = Image(height=head.lines, width=head.samples, encoding="mono8", step=head.samples, data=lines.tobytes())
    msg.header.frame_id = "xarm/ultrasound"
    view.on_lines(msg)
    (picture,) = shown
    assert ultrasound.pixels_of(picture).tolist() == expected.pixels.tolist()
    assert picture.header.frame_id == "xarm/ultrasound"


def test_live_scan_takes_the_echoes_of_the_same_picture_and_never_the_picture_itself():
    from types import SimpleNamespace

    from builtin_interfaces.msg import Time as Stamp

    placed = []
    node = SimpleNamespace(create_subscription=lambda *a, **k: None, failed=set(), bus=None,
                           tr=SimpleNamespace(RateLimiter=lambda hz: SimpleNamespace(ready=lambda: True)),
                           splats=SimpleNamespace(ingest_ultrasound_frame=lambda pixels, *a, **k: placed.append(pixels)),
                           _lookup=lambda *a: np.eye(4), _page_pose=lambda: None)
    view = ultrasound.UltrasoundView(node, "draw/ros")
    view.geometry = {"picture": {"rows": 2, "cols": 2, "pixel_mm": 1.0, "x0_mm": 0.0, "z0_mm": 0.0}}
    view._draw = lambda *a: None

    def image(level, sec):
        msg = Image(height=2, width=2, encoding="mono8", step=2, data=bytes([level] * 4))
        msg.header.stamp = Stamp(sec=sec)
        return msg

    view.on_image(image(200, 1))                       # in air: no echoes were sent
    view.on_echoes(image(90, 2))
    view.on_image(image(200, 2))
    view.on_image(image(200, 3))                       # the last picture's echoes are not this one's
    assert not node.failed and [int(p[0, 0]) for p in placed] == [90]


def _ultrasound_src():
    import sys

    from tatbot_description import repo_root

    src = str(repo_root() / "python" / "tatbot_ultrasound" / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def _kiosk_view(rebuild=False):
    """A live (or replay) view whose kiosk bus is open and whose picture is always sent."""
    import json
    from types import SimpleNamespace

    sent, warnings = [], []
    node = SimpleNamespace(
        create_subscription=lambda *a, **k: None, failed=set(), bus=object(),
        tr=SimpleNamespace(RateLimiter=lambda hz: SimpleNamespace(ready=lambda: True),
                           set_capture_time=lambda ns: None),
        get_logger=lambda: SimpleNamespace(warning=warnings.append),
        _lookup=lambda *a: np.eye(4), _page_pose=lambda: None)
    view = ultrasound.UltrasoundView(node, "draw/ros", rebuild=rebuild)
    view.pub = SimpleNamespace(put=sent.append)
    view._draw = lambda *a: None
    view._warnings = warnings
    return view, sent, json.loads


def _picture_geometry(head, pixels, pixel_mm, source):
    xz, triangles = head.field_mesh()
    return {"source": source, "head": head.as_dict(),
            "picture": {"rows": int(pixels.shape[0]), "cols": int(pixels.shape[1]),
                        "pixel_mm": pixel_mm, "x0_mm": float(-0.5 * (pixels.shape[1] - 1) * pixel_mm),
                        "z0_mm": 0.0},
            "mesh": {"xz_mm": np.asarray(xz, float).tolist(), "triangles": np.asarray(triangles, int).tolist()},
            "settings": {}}


def _image(pixels, sec, nsec=0):
    from builtin_interfaces.msg import Time as Stamp

    data = np.ascontiguousarray(pixels, np.uint8)
    msg = Image(height=int(data.shape[0]), width=int(data.shape[1]), encoding="mono8",
                step=int(data.shape[1]), data=data.tobytes())
    msg.header.stamp = Stamp(sec=sec, nanosec=nsec)
    msg.header.frame_id = "xarm/ultrasound"
    return msg


def _phantom_frame(pixel_mm=0.25):
    _ultrasound_src()
    from tatbot_ultrasound.geometry import ScanConverter
    from tatbot_ultrasound.heads import nominal
    from tatbot_ultrasound.phantom import Phantom

    head = nominal("linear", 40.0)
    pose = np.eye(4)
    pose[:3, :3] = np.diag([1.0, -1.0, -1.0])
    lines = Phantom().lines(head, pose, gain_db=80.0)
    picture = ScanConverter(head, pixel_mm)(lines)
    return head, lines, picture.pixels, pixel_mm


def _air_ringing(head):
    k = np.arange(head.samples)
    ring = np.where(k < 80, 160 - 0.8 * k + 30 * np.cos(2 * np.pi * k / 24), 12)
    lines = np.clip(np.broadcast_to(ring, (head.lines, head.samples)), 0, 255).astype(np.uint8)
    assert float(lines.mean()) > 30
    return lines


def _show(view, lines, pixels, sec, echoes=True):
    view.on_raw_lines(_image(lines, sec))
    if echoes:
        view.on_echoes(_image(pixels, sec))
    view.on_image(_image(pixels, sec))


def test_a_coupled_live_frame_puts_display_labels_on_the_kiosk_picture():
    head, lines, pixels, pixel_mm = _phantom_frame()
    view, sent, loads = _kiosk_view()
    view.geometry = _picture_geometry(head, pixels, pixel_mm, "probe")
    view.contact = 0.9
    _show(view, lines, pixels, 1)
    message = loads(sent[0])
    assert message["png"] and message["labels"]
    assert all(item["display_only"] is True for item in message["labels"])


def test_unknown_or_zero_contact_emits_no_labels_even_on_air_ringing():
    head, _lines, pixels, pixel_mm = _phantom_frame()
    ringing = _air_ringing(head)
    for contact in (None, 0.0):
        view, sent, loads = _kiosk_view()
        view.geometry = _picture_geometry(head, pixels, pixel_mm, "probe")
        view.contact = contact
        _show(view, ringing, pixels, 1)
        message = loads(sent[0])
        assert message["png"] and message["labels"] == []


def test_raw_lines_with_another_stamp_emit_no_labels():
    head, lines, pixels, pixel_mm = _phantom_frame()
    view, sent, loads = _kiosk_view()
    view.geometry = _picture_geometry(head, pixels, pixel_mm, "probe")
    view.contact = 0.9
    view.on_raw_lines(_image(lines, 1))
    view.on_echoes(_image(pixels, 2))
    view.on_image(_image(pixels, 2))
    message = loads(sent[0])
    assert message["png"] and message["labels"] == []


def test_a_label_failure_still_publishes_the_kiosk_picture():
    head, lines, pixels, pixel_mm = _phantom_frame()
    view, sent, loads = _kiosk_view()
    view.geometry = _picture_geometry(head, pixels, pixel_mm, "probe")
    view.contact = 0.9

    def boom():
        raise ImportError("tatbot_ultrasound.labels missing")

    view._label_modules = boom
    _show(view, lines, pixels, 1)
    message = loads(sent[0])
    assert message["png"] and message["labels"] == []
    assert view._warnings and "labels" in view._warnings[0]


def test_a_live_probe_lift_off_drops_labels_before_status_catches_up():
    head, lines, pixels, pixel_mm = _phantom_frame()
    view, sent, loads = _kiosk_view()
    view.geometry = _picture_geometry(head, pixels, pixel_mm, "probe")
    view.contact = 0.9
    _show(view, lines, pixels, 1, echoes=False)
    assert loads(sent[0])["labels"] == []


def test_a_sim_phantom_labels_before_status_carries_a_contact_share():
    head, lines, pixels, pixel_mm = _phantom_frame()
    view, sent, loads = _kiosk_view()
    view.geometry = _picture_geometry(head, pixels, pixel_mm, "sim")
    view.contact = None
    _show(view, lines, pixels, 1, echoes=False)
    assert loads(sent[0])["labels"]


def _rgb_image(pixels, sec, nsec=0, step=None):
    from builtin_interfaces.msg import Time as Stamp

    data = np.ascontiguousarray(pixels, np.uint8)
    width = int(data.shape[1])
    row = 3 * width if step is None else int(step)
    if row == 3 * width:
        payload = data.tobytes()
    else:
        padded = np.zeros((data.shape[0], row), np.uint8)
        padded[:, :3 * width] = data.reshape(data.shape[0], 3 * width)
        payload = padded.tobytes()
    msg = Image(height=int(data.shape[0]), width=width, encoding="rgb8", step=row, data=payload)
    msg.header.stamp = Stamp(sec=sec, nanosec=nsec)
    msg.header.frame_id = "xarm/ultrasound"
    return msg


def _decode_kiosk_png(url):
    import base64
    import struct
    import zlib

    data = base64.b64decode(url.removeprefix("data:image/png;base64,"))
    width, height, _depth, colour = struct.unpack(">IIBB", data[16:26])
    chunks, at = {}, 8
    while at < len(data):
        (length,), kind = struct.unpack(">I", data[at:at + 4]), data[at + 4:at + 8]
        chunks[kind] = chunks.get(kind, b"") + data[at + 8:at + 8 + length]
        at += 12 + length
    raw = zlib.decompress(chunks[b"IDAT"])
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[colour]
    rows = np.frombuffer(raw, np.uint8).reshape(height, 1 + channels * width)
    packed = rows[:, 1:]
    pixels = packed.reshape(height, width) if channels == 1 else packed.reshape(height, width, channels)
    return colour, pixels


def test_an_rgb8_colour_flow_frame_reaches_the_viewer_echoes_and_the_kiosk():
    import json
    from types import SimpleNamespace

    head, lines, grey, pixel_mm = _phantom_frame()
    rgb = np.repeat(grey[:, :, None], 3, axis=2)
    rgb[8, 8], rgb[8, 9], rgb[8, 10] = (255, 0, 0), (0, 0, 255), (255, 255, 0)
    logged, sent, placed = [], [], []
    rr = SimpleNamespace(
        log=lambda path, value: logged.append((path, value)),
        Image=lambda pixels: ("image", np.asarray(pixels)),
        Mesh3D=lambda **kwargs: ("mesh", kwargs),
        LineStrips2D=lambda *a, **k: ("lines2d", a),
        LineStrips3D=lambda *a, **k: ("lines3d", a),
        Scalars=lambda v: ("scalars", v))
    node = SimpleNamespace(
        create_subscription=lambda *a, **k: None, failed=set(), bus=object(), rr=rr,
        tr=SimpleNamespace(RateLimiter=lambda hz: SimpleNamespace(ready=lambda: True),
                           set_capture_time=lambda ns: None),
        get_logger=lambda: SimpleNamespace(warning=lambda *_: None),
        splats=SimpleNamespace(ingest_ultrasound_frame=lambda pixels, *a, **k: placed.append(pixels),
                               effective_page_pose=lambda page, **k: page),
        _lookup=lambda *a: np.eye(4), _page_pose=lambda: None, _pose=lambda *a: None)
    view = ultrasound.UltrasoundView(node, "draw/ros")
    view.geometry = _picture_geometry(head, grey, pixel_mm, "probe")
    view.mesh = ultrasound.field_mesh(view.geometry)
    view.contact = 0.9
    view.mode = "colour"
    view.pub = SimpleNamespace(put=sent.append)
    view.on_raw_lines(_image(lines, 1))
    view.on_echoes(_image(grey, 1))
    view.on_image(_rgb_image(rgb, 1, step=3 * rgb.shape[1] + 4))
    assert not node.failed
    pictures = [value for path, value in logged if path.endswith("/ultrasound_picture")]
    assert pictures and pictures[0][1].ndim == 3 and pictures[0][1][8, 8].tolist() == [255, 0, 0]
    planes = [value for path, value in logged if path.endswith("/ultrasound/plane")]
    texture = planes[0][1]["albedo_texture"]
    assert texture.ndim == 3 and texture[8, 9].tolist() == [0, 0, 255] and texture[8, 10].tolist() == [255, 255, 0]
    assert len(placed) == 1 and placed[0].shape == grey.shape and int(placed[0][0, 0]) == int(grey[0, 0])
    message = json.loads(sent[0])
    colour, decoded = _decode_kiosk_png(message["png"])
    assert colour in (2, 6) and decoded.ndim == 3
    # max_side 256 may stride; find the painted pixels in the sent picture by searching unique colours
    assert np.any(np.all(decoded[..., :3] == (255, 0, 0), axis=-1))
    assert np.any(np.all(decoded[..., :3] == (0, 0, 255), axis=-1))
    assert np.any(np.all(decoded[..., :3] == (255, 255, 0), axis=-1))
    assert message["labels"] and all(item["display_only"] is True for item in message["labels"])
    assert message["status"].get("mode") == "colour"

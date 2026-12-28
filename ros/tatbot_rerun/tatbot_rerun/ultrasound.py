"""The ultrasound picture in the fleet viewer and the kiosk (display only).

Each B-mode (`mono8`) or colour-flow / power-Doppler (`rgb8`) frame on names.ULTRASOUND_IMAGE_TOPIC is textured
onto its scanned field (the geometry record's mesh: a fan for a convex head) at the probe's pose in tf at the
frame's stamp, under draw/ros/ultrasound/, and the picture itself goes to draw/ros/ultrasound_picture for a 2-D
view. The bone surface the node traced in the same frame (names.ULTRASOUND_BONE_TOPIC, sent just before it with
its stamp) is drawn on both as a line.
A bag keeps the raw lines, not the picture (names.ULTRASOUND_BAG_TOPICS): replaying one (`rebuild`), the view makes
each picture from its lines with tatbot_ultrasound's scan converter, at the geometry record's own pixel grid. The compounded sweep
(names.ULTRASOUND_VOLUME_TOPIC) shows as grey voxels at draw/ros/ultrasound_volume, and the share of the probe's
face on the skin (the node's status) as a scalar at draw/ros/ultrasound_contact. The kiosk gets the same plane, a
decimated sweep, the bone line and the probe's state on the tatbot bus (tatbot_contracts.kiosk_ultrasound), placed on the page.
Display-only Bone, Muscle and Vessel labels ride on the live picture when the frame is coupled; air and uncoupled
frames carry none. The words name what the picture shows and make no medical claim.
"""
from __future__ import annotations

import functools
import json
import sys
import time

import numpy as np
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import String
from tatbot_contracts import kiosk_ultrasound
from tatbot_description import names

BONE_COLOUR = (255, 176, 32)
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


def field_mesh(geometry: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The geometry record's field mesh: vertices in the image frame (metres), texture coordinates, triangles."""
    picture, mesh = geometry["picture"], geometry["mesh"]
    xz = np.asarray(mesh["xz_mm"], float).reshape(-1, 2)
    uv = kiosk_ultrasound.mesh_uv(xz, picture["pixel_mm"], picture["x0_mm"], picture["z0_mm"],
                                  (picture["rows"], picture["cols"]))
    xyz = np.column_stack((xz[:, 0], np.zeros(len(xz)), xz[:, 1])) * 1e-3
    return xyz, uv, np.asarray(mesh["triangles"], np.uint32).reshape(-1, 3)


def pixels_of(msg: Image) -> np.ndarray | None:
    """A mono8 `(H, W)` or rgb8 `(H, W, 3)` image's pixels, honouring row stride; None for anything else."""
    data = np.frombuffer(bytes(msg.data), np.uint8)
    if msg.height <= 0 or data.size < msg.height * msg.step:
        return None
    rows = data.reshape(msg.height, msg.step)
    if msg.encoding == "mono8" and msg.step >= msg.width:
        return rows[:, :msg.width]
    row = 3 * msg.width
    if msg.encoding == "rgb8" and msg.step >= row:
        return np.ascontiguousarray(rows[:, :row]).reshape(msg.height, msg.width, 3)
    return None


def msg_from_pixels(pixels: np.ndarray, like: Image) -> Image:
    """A mono8 Image of `pixels` with `like`'s header."""
    data = np.ascontiguousarray(pixels, np.uint8)
    out = Image(height=int(data.shape[0]), width=int(data.shape[1]), encoding="mono8", step=int(data.shape[1]),
                data=data.tobytes())
    out.header = like.header
    return out


def cloud_points(msg: PointCloud2) -> tuple[np.ndarray, np.ndarray]:
    """x, y, z and intensity of a float32 cloud laid out as the ultrasound node writes it."""
    offsets = {f.name: f.offset for f in msg.fields}
    rows = np.frombuffer(bytes(msg.data), np.uint8).reshape(-1, msg.point_step)

    def column(name):
        return rows[:, offsets[name]:offsets[name] + 4].copy().view("<f4").reshape(-1)

    return np.column_stack([column(axis) for axis in "xyz"]), column("intensity")


def bone_surfaces(record: dict | None, stamp_ns: int) -> list[np.ndarray]:
    """The bone record's surfaces, image-frame (x, z) millimetres, when it is this picture's; none otherwise."""
    if not record or record.get("stamp_ns") != stamp_ns:
        return []
    return [np.asarray(points, float).reshape(-1, 2) for points in record.get("surfaces") or [] if len(points) > 1]


def guarded(handler):
    """A display callback: its first error is logged on the bridge, every error swallowed."""
    @functools.wraps(handler)
    def run(self, *args):
        try:
            return handler(self, *args)
        except Exception as error:
            name = f"ultrasound.{handler.__name__}"
            if name not in self.node.failed:
                self.node.failed.add(name)
                self.node.get_logger().warning(f"{name}: {error!r} (logged once; display only)")
        return None
    return run


class UltrasoundView:
    """Subscribes on `node` (the RerunBridge) and draws with its recording, tf lookup and bus."""

    def __init__(self, node, root: str, hz: float = 10.0, rebuild: bool = False):
        self.node, self.root, self.rebuild = node, root, rebuild
        self.converter = None          # (head record, pixel_mm, ScanConverter) while rebuilding pictures from lines
        self.geometry, self.mesh, self.bone = None, None, None
        self.echoes = None             # (stamp_ns, pixels): the newest picture without the lens's ringing
        self.raw, self.contact = None, None   # (stamp_ns, lines) for display labels; contact share from status
        self.mode = None               # latest status mode (`b` / `colour` / `power`), or None until status arrives
        self._labels = None            # (labels, UltrasoundFrame, HeadGeometry) once imported
        self._labels_failed = False
        self.limit = node.tr.RateLimiter(hz)
        self.kiosk_limit = node.tr.RateLimiter(8.0)
        self.volume_limit = node.tr.RateLimiter(1.0)
        node.create_subscription(String, names.ULTRASOUND_GEOMETRY_TOPIC, self.on_geometry, LATCHED)
        node.create_subscription(Image, names.ULTRASOUND_IMAGE_TOPIC, self.on_image, 5)
        node.create_subscription(PointCloud2, names.ULTRASOUND_VOLUME_TOPIC, self.on_volume, 2)
        node.create_subscription(String, names.ULTRASOUND_STATUS_TOPIC, self.on_status, 5)
        node.create_subscription(String, names.ULTRASOUND_BONE_TOPIC, self.on_bone, 5)
        node.create_subscription(Image, names.ULTRASOUND_ECHOES_TOPIC, self.on_echoes, 5)
        node.create_subscription(Image, names.ULTRASOUND_LINES_TOPIC,
                                 self.on_lines if rebuild else self.on_raw_lines, 5)
        self.pub, self.volume_pub, self.status_pub = None, None, None

    def _kiosk(self):
        """The bus publishers, once the bridge's bus is open (its wrist thread opens it)."""
        bus = getattr(self.node, "bus", None)
        if bus is not None and self.pub is None:
            import zenoh

            opts = {"congestion_control": zenoh.CongestionControl.DROP, "priority": zenoh.Priority.DATA_LOW}
            self.pub = bus.declare_publisher(kiosk_ultrasound.TOPIC, **opts)
            self.volume_pub = bus.declare_publisher(kiosk_ultrasound.VOLUME_TOPIC, **opts)
            self.status_pub = bus.declare_publisher(kiosk_ultrasound.STATUS_TOPIC, **opts)
        return self.pub

    @guarded
    def on_geometry(self, msg: String):
        try:
            self.geometry = json.loads(msg.data)
            self.mesh = field_mesh(self.geometry)
        except (ValueError, KeyError, TypeError) as error:
            self.geometry = self.mesh = None
            self.node.get_logger().warning(f"ultrasound geometry unreadable: {error!r}")

    @guarded
    def on_bone(self, msg: String):
        self.bone = json.loads(msg.data)

    @guarded
    def on_echoes(self, msg: Image):
        self.echoes = (Time.from_msg(msg.header.stamp).nanoseconds, pixels_of(msg))

    def _pose(self, frame_id: str, stamp_ns: int):
        """The image frame in world at the frame's stamp, else the newest (a stamp tf has not reached yet)."""
        return self.node._lookup(frame_id, Time(nanoseconds=stamp_ns)) if stamp_ns else None

    def _keep_lines(self, msg: Image):
        lines = pixels_of(msg)
        if lines is not None:
            self.raw = (Time.from_msg(msg.header.stamp).nanoseconds, lines)
        return lines

    @guarded
    def on_raw_lines(self, msg: Image):
        """Live raw lines, kept so the kiosk picture can carry display-only labels."""
        self._keep_lines(msg)

    @guarded
    def on_lines(self, msg: Image):
        """A replayed frame's raw lines as the picture the node would have sent, through on_image's path."""
        lines = self._keep_lines(msg)
        if self.geometry is None or not self.geometry.get("head") or lines is None:
            return
        picture = msg_from_pixels(self._convert(lines), msg)
        self.on_image(picture)

    def _convert(self, lines: np.ndarray) -> np.ndarray:
        head, pixel_mm = self.geometry["head"], float(self.geometry["picture"]["pixel_mm"])
        if self.converter is None or self.converter[:2] != (head, pixel_mm):
            from tatbot_description import repo_root

            src = str(repo_root() / "python" / "tatbot_ultrasound" / "src")
            if src not in sys.path:
                sys.path.insert(0, src)
            from tatbot_ultrasound.geometry import HeadGeometry, ScanConverter

            self.converter = (head, pixel_mm, ScanConverter(HeadGeometry(**head), pixel_mm))
        return self.converter[2](lines).pixels

    @guarded
    def on_image(self, msg: Image):
        if not self.limit.ready() or self.geometry is None:
            return
        pixels = pixels_of(msg)
        picture = self.geometry["picture"]
        if pixels is None or pixels.shape[:2] != (picture["rows"], picture["cols"]):
            return
        stamp_ns = Time.from_msg(msg.header.stamp).nanoseconds
        pose = self._pose(msg.header.frame_id, stamp_ns)
        if pose is None:
            pose = self.node._lookup(msg.header.frame_id)
        bone = bone_surfaces(self.bone, stamp_ns)
        self._draw(pixels, pose, stamp_ns, bone)
        splats = getattr(self.node, "splats", None)
        # Live Scan places echoes only: the picture itself starts with the lens's own ringing (names' echoes topic)
        stamp, echoes = self.echoes or (None, None)
        if (splats is not None and pose is not None and stamp == stamp_ns and echoes is not None
                and echoes.shape == pixels.shape[:2]):
            splats.ingest_ultrasound_frame(
                echoes, picture, pose, self.node._page_pose(), stamp_ns / 1e9, head=self.geometry.get("head")
            )
        if self.kiosk_limit.ready() and self._kiosk() is not None:
            self._send_kiosk(pixels, pose, stamp_ns, bone)

    def _draw(self, pixels: np.ndarray, pose, stamp_ns: int, bone: list[np.ndarray]):
        rr = self.node.rr
        picture = self.geometry["picture"]
        self.node.tr.set_capture_time(stamp_ns)
        rr.log(f"{self.root}/ultrasound_picture", rr.Image(pixels))
        pixel_mm, origin = picture["pixel_mm"], np.array([picture["x0_mm"], picture["z0_mm"]])
        rr.log(f"{self.root}/ultrasound_picture/bone", rr.LineStrips2D(
            [(points - origin) / pixel_mm for points in bone], colors=[BONE_COLOUR], radii=1.0))
        if pose is None:
            return
        xyz, uv, triangles = self.mesh
        texture = pixels if pixels.ndim == 3 else np.repeat(pixels[:, :, None], 3, axis=2)
        self.node._pose(f"{self.root}/ultrasound", pose)
        rr.log(f"{self.root}/ultrasound/plane", rr.Mesh3D(
            vertex_positions=xyz, triangle_indices=triangles, vertex_texcoords=uv,
            albedo_texture=texture))
        rr.log(f"{self.root}/ultrasound/bone", rr.LineStrips3D(
            [np.column_stack((p[:, 0], np.zeros(len(p)), p[:, 1])) * 1e-3 for p in bone], colors=[BONE_COLOUR],
            radii=0.0004))

    def _send_kiosk(self, pixels: np.ndarray, pose, stamp_ns: int, bone: list[np.ndarray]):
        picture, mesh = self.geometry["picture"], self.geometry["mesh"]
        splats = getattr(self.node, "splats", None)
        page = (
            splats.effective_page_pose(self.node._page_pose(), probe_pose=pose, now_s=stamp_ns / 1e9)
            if splats is not None
            else self.node._page_pose()
        )
        settings = dict(self.geometry.get("settings") or {})
        mode = self.mode or settings.get("mode") or settings.get("flow_mode")
        if mode:
            settings["mode"] = mode
        message = kiosk_ultrasound.build_ultrasound_message(
            stamp_s=stamp_ns / 1e9, pixels=pixels, pixel_mm=picture["pixel_mm"], x0_mm=picture["x0_mm"],
            z0_mm=picture["z0_mm"], world_from_image=pose, world_from_page=page,
            mesh_xz_mm=np.asarray(mesh["xz_mm"], float), triangles=np.asarray(mesh["triangles"], int),
            source=str(self.geometry.get("source", "")), status=settings, bone_xz_mm=bone,
            labels=self._display_labels(stamp_ns, picture))
        self.pub.put(json.dumps(message, separators=(",", ":")).encode("utf-8"))

    def _paired_lines(self, stamp_ns: int):
        if self.raw is None:
            return None
        stamp, lines = self.raw
        return lines if stamp == stamp_ns else None

    def _may_label(self, stamp_ns: int) -> bool:
        """Labels only on a coupled picture. Unknown or zero contact fails closed, except a sim/fake phantom
        whose status may carry no share. A live probe also needs this stamp's echoes: the node publishes those
        only while a line is coupled, so a lift-off drops labels before the 1 Hz status catches up. Bags omit
        echoes, so a replay uses the bagged status instead."""
        source = str((self.geometry or {}).get("source") or "")
        phantom = source in ("sim", "fake")
        if self.contact is not None and self.contact <= 0:
            return False
        if self.contact is None and not phantom:
            return False
        if phantom or self.rebuild:
            return True
        stamp, echoes = self.echoes or (None, None)
        return stamp == stamp_ns and echoes is not None

    def _label_modules(self):
        """tatbot_ultrasound's label helpers, imported once."""
        if self._labels is None:
            from tatbot_description import repo_root

            src = str(repo_root() / "python" / "tatbot_ultrasound" / "src")
            if src not in sys.path:
                sys.path.insert(0, src)
            from tatbot_ultrasound import labels
            from tatbot_ultrasound.frame import UltrasoundFrame
            from tatbot_ultrasound.geometry import HeadGeometry

            self._labels = (labels, UltrasoundFrame, HeadGeometry)
        return self._labels

    def _display_labels(self, stamp_ns: int, picture: dict) -> list:
        """Bone, muscle and vessel display labels for this picture; empty on air or uncoupled frames."""
        try:
            return self._labels_for(stamp_ns, picture)
        except Exception as error:
            if not self._labels_failed:
                self._labels_failed = True
                self.node.get_logger().warning(
                    f"ultrasound.labels: {error!r} (logged once; display only, picture still sent)")
            return []

    def _labels_for(self, stamp_ns: int, picture: dict) -> list:
        if not self._may_label(stamp_ns):
            return []
        lines, head = self._paired_lines(stamp_ns), (self.geometry or {}).get("head")
        if lines is None or not head:
            return []
        detect, frame_cls, head_cls = self._label_modules()
        geom = head_cls(**{k: head[k] for k in ("kind", "lines", "samples", "depth_mm",
                                                "width_mm", "radius_mm", "fov_deg") if k in head})
        if lines.shape != (geom.lines, geom.samples):
            return []
        settings = dict((self.geometry or {}).get("settings") or {})
        frame = frame_cls(np.asarray(lines), geom, 0, stamp_ns, 0, "probe", settings=settings)
        found = detect.detect(frame, pixel_mm=float(picture["pixel_mm"]))
        radii, vessel_i, out = list(found.vessel_r_mm), 0, []
        for item in found.labels:
            entry = {"kind": item.kind, "text": item.text, "x_mm": item.x_mm, "z_mm": item.z_mm,
                     "depth_mm": item.depth_mm}
            if item.kind == "vessel" and vessel_i < len(radii):
                entry["r_mm"] = radii[vessel_i]
                vessel_i += 1
            out.append(entry)
        return out

    @guarded
    def on_volume(self, msg: PointCloud2):
        if not self.volume_limit.ready() or msg.width == 0:
            return
        points, values = cloud_points(msg)
        grey = np.clip(values, 0, 255).astype(np.uint8)
        rr = self.node.rr
        self.node.tr.set_capture_time(Time.from_msg(msg.header.stamp).nanoseconds)
        rr.log(f"{self.root}/ultrasound_volume", rr.Points3D(points, colors=np.repeat(grey[:, None], 3, axis=1),
                                                            radii=0.00025))
        if self._kiosk() is not None:
            message = kiosk_ultrasound.build_volume_message(
                stamp_s=Time.from_msg(msg.header.stamp).nanoseconds / 1e9, points_world_m=points, values=values,
                voxel_m=0.0005, world_from_page=self.node._page_pose())
            self.volume_pub.put(json.dumps(message, separators=(",", ":")).encode("utf-8"))

    @guarded
    def on_status(self, msg: String):
        """The node's status, once a second: the contact share into the viewer, the probe's state to the kiosk."""
        status = json.loads(msg.data)
        now_ns = time.time_ns()
        message = kiosk_ultrasound.build_status_message(stamp_s=now_ns / 1e9, status=status)
        self.contact = message["contact"]
        self.mode = message["mode"]
        splats = getattr(self.node, "splats", None)
        if splats is not None:
            splats.set_contact_share(message["contact"])
        if message["contact"] is not None:
            rr = self.node.rr
            self.node.tr.set_capture_time(now_ns)
            rr.log(f"{self.root}/ultrasound_contact", rr.Scalars(message["contact"]))
        if self._kiosk() is not None:
            self.status_pub.put(json.dumps(message, separators=(",", ":")).encode("utf-8"))

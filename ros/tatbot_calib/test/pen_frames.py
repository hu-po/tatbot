"""Synthetic wrist-camera observations for the pen-end and cartridge-swap tests.

Both suites use the same pen geometry with independently seeded colour backgrounds.
"""
import numpy as np

K = np.array([[651.08, 0.0, 650.44], [0.0, 650.32, 358.05], [0.0, 0.0, 1.0]])
END = np.array([678.0, 358.0])   # the pen's end, as the xArm's session camera sees a 3RL's
CONE = np.array([640.0, 372.0])


def color_frames(count: int, *, seed: int = 0, clear: bool = False, short: tuple[int, ...] = ()) -> list[np.ndarray]:
    """Draw a dark or clear pen over a changing background. Frames in `short` end 8 px before END."""
    import cv2

    rng, frames = np.random.default_rng(seed), []
    back = (END - CONE) / np.linalg.norm(END - CONE)
    side = np.array([-back[1], back[0]])
    for i in range(count):
        end = END - (8.0 * back if i in short else 0.0)
        pen = np.array([end + 1.5 * side, end - 1.5 * side, CONE - 60 * back - 22 * side, CONE - 60 * back + 22 * side])
        frame = np.full((720, 1280, 3), int(rng.integers(150, 220)), np.uint8)
        for _ in range(12):   # what the arm's move carries across the view: the palette's caps, a tag, a mat's edge
            x, y, w, h = rng.integers(0, 1280), rng.integers(0, 720), rng.integers(20, 200), rng.integers(20, 200)
            cv2.rectangle(frame, (int(x), int(y)), (int(x + w), int(y + h)), (int(rng.integers(40, 240)),) * 3, -1)
        shade = (float(frame[0, 0, 0]) * 0.8,) * 3 if clear else (25, 25, 25)
        cv2.fillConvexPoly(frame, np.round(pen).astype(np.int32), shade, lineType=cv2.LINE_AA)
        frames.append(frame)
    return frames


def depth_shots(count: int) -> list:
    """The tip is 157 mm from the camera. Its near side rises 0.25 mm per pixel against a background at 227 mm."""
    meta = {"depth_units_m": 1e-4, "width": 1280, "height": 720,
            "intrinsics": {"fx": K[0, 0], "fy": K[1, 1], "ppx": K[0, 2], "ppy": K[1, 2]},
            "color_intrinsics": {"k": K.tolist()},
            "color_from_depth": {"rotation": np.eye(3).ravel().tolist(), "translation_m": [0.0, 0.0, 0.0]}}
    back = (CONE - END) / np.linalg.norm(CONE - END)
    v, u = np.mgrid[0:720, 0:1280]
    along = (u - END[0]) * back[0] + (v - END[1]) * back[1]
    beside = np.abs(-(u - END[0]) * back[1] + (v - END[1]) * back[0])
    pen = (along >= 0) & (beside <= 1.5 + along * 0.3)
    depth = np.where(pen, 0.157 - 0.00025 * along, 0.227)
    return [(np.round(depth / 1e-4).astype(np.uint16), meta)] * count


def queued_wrist_camera(stale_pair, settled_pair, count: int):
    """A real WristCamera whose pipeline holds `count` stale frame-sets ahead of the settled one."""
    import threading
    from types import SimpleNamespace

    from tatbot_session.inspect import WristCamera

    def frame(data):
        return SimpleNamespace(get_data=lambda: data, get_timestamp=lambda: 0.0,
                               get_frame_timestamp_domain=lambda: "system")

    def frameset(pair):
        color, depth = frame(pair[0]), frame(pair[1])
        return SimpleNamespace(get_color_frame=lambda: color, get_depth_frame=lambda: depth)

    queued = [frameset(stale_pair)] * count
    settled = frameset(settled_pair)
    pipe = SimpleNamespace(
        poll_for_frames=lambda: bool(queued.pop(0)) if queued else False,
        wait_for_frames=lambda timeout: queued.pop(0) if queued else settled,
    )
    cam = WristCamera.__new__(WristCamera)
    cam.pipe, cam.lock, cam.align, cam.depth, cam.depth_scale = pipe, threading.Lock(), None, True, 1e-4
    cam.tap, cam.preview, cam.depth_metadata = None, None, {"width": 8, "height": 8}
    return cam

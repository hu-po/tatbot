"""Synthetic two-camera data with independent pose and ordering failures."""

from types import SimpleNamespace

import cv2
import numpy as np
from tatbot_calib import paired_route, paired_wrist, register


def test_the_first_camera_takes_a_route_the_other_can_repeat(monkeypatch):
    """2026-12-30, the palette 0.3 m from the base: camera 1's first headings were out of camera 2's reach, the two routes
    differed and the ball had no height."""
    said = []
    exp = SimpleNamespace(tag=np.eye(4), cal=SimpleNamespace(kin=None, say=said.append))
    other = SimpleNamespace(tag=exp.tag, cal=exp.cal)
    monkeypatch.setattr(register, "rest_heading_deg", lambda kin: 0)
    monkeypatch.setattr(paired_route, "quadrants", lambda tag, home: iter([(75, -15), (-15, 75), (165, 75)]))
    reach = {id(exp): {(75, -15), (165, 75)}, id(other): {(165, 75)}}

    def steps(who, start, pair, split):
        if pair not in reach[id(who)]:
            raise ValueError("own link")
        yield pair

    monkeypatch.setattr(paired_route, "_steps", steps)
    assert paired_route.plan(exp, np.zeros(7), partner=(other, np.zeros(7))) == [(165, 75)]
    assert any("(75, -15): the other wrist camera" in line for line in said)
    assert paired_route.plan(exp, np.zeros(7)) == [(75, -15)]
    reach[id(other)] = set()   # none for both: this camera's own first, and the touches are aimed by the two all the same
    assert paired_route.plan(exp, np.zeros(7), partner=(other, np.zeros(7))) == [(75, -15)]


def test_shadow_retry_uses_raw_edges_and_requires_one_supported_square():
    from fiducials.detector import Detection

    gray = np.full((170, 190), 120, dtype=np.uint8)
    gray[40:120, 50:130] = 20
    square = np.array([[50., 40.], [130., 40.], [130., 120.], [50., 120.]])
    hit = Detection("wrist", 1, square, 42, 80.)
    proposed = [hit]

    def detect(camera, image, stamp, **kwargs):
        if kwargs or image.ndim == 3:
            return []
        assert image.dtype == np.uint8 and image.shape == gray.shape
        if image.any():
            # Isolated sensor noise must not be amplified into a saturated dot.
            assert image[85, 90] < 255
        return proposed

    retry = paired_wrist.BorderRetry(SimpleNamespace(
        detect=detect, config=SimpleNamespace(adaptive_window_max=45, min_side_px=8.0)))
    gray[85, 90] = 80
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    found = retry.detect("wrist", frame, 42)
    assert len(found) == 1
    np.testing.assert_allclose(found[0].corners_px, square - .5, atol=.1)
    assert found[0].tag_id == 1 and found[0].timestamp_ns == 42
    assert not retry.detect("wrist", np.zeros_like(frame), 42)
    proposed.append(hit)
    assert not retry.detect("wrist", frame, 42)
    assert retry.normalized_hits == 1

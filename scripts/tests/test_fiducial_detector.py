"""fiducials.detector: subset dictionary and batch subpixel edge refinement."""

import cv2
import numpy as np
from fiducials.detector import (
    DetectorConfig,
    FiducialDetector,
    refine_edges,
    refine_edges_batch,
    subset_dictionary,
    tag_dictionary,
)


def _draw_tag(dictionary, tag_id: int, side_px: int) -> np.ndarray:
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dictionary, tag_id, side_px)
    return cv2.aruco.drawMarker(dictionary, tag_id, side_px)


def test_subset_dictionary_preserves_max_correction_bits_and_matches_full_dictionary():
    """Subsetting the AprilTag dictionary to allowed IDs preserves `maxCorrectionBits`, decodes the
    same allowed IDs with identical corners, and never misclassifies a foreign disallowed code."""
    for family, allowed, foreign in (
        ("apriltag_36h11", frozenset({3, 17, 42, 105, 512}), 200),
        ("apriltag_16h5", frozenset({1, 5, 11, 22}), 19),
    ):
        base = tag_dictionary(family)
        sub, lut = subset_dictionary(family, allowed)
        assert lut is not None and lut.tolist() == sorted(allowed)
        assert sub.markerSize == base.markerSize
        assert sub.maxCorrectionBits == base.maxCorrectionBits
        assert np.array_equal(sub.bytesList, base.bytesList[sorted(allowed)])

        frame = np.full((240, 480), 235, np.uint8)
        placed = [(sorted(allowed)[0], 30), (sorted(allowed)[-1], 190), (foreign, 350)]
        for tid, x0 in placed:
            frame[70:150, x0:x0 + 80] = _draw_tag(base, tid, 80)

        cfg = DetectorConfig(min_side_px=10.0, refinement="edges", skin=True)
        sub_det = FiducialDetector(allowed, cfg, family=family)
        full_det = FiducialDetector(set(range(int(base.bytesList.shape[0]))), cfg, family=family)
        sub_found = {d.tag_id: d.corners_px for d in sub_det.detect("cam", frame, 0)}
        full_found = {d.tag_id: d.corners_px for d in full_det.detect("cam", frame, 0) if d.tag_id in allowed}
        assert set(sub_found) == {sorted(allowed)[0], sorted(allowed)[-1]}
        assert set(sub_found) == set(full_found)
        for tid in sub_found:
            np.testing.assert_allclose(sub_found[tid], full_found[tid], atol=1e-6)


def test_refine_edges_batch_matches_single_and_rejects_degenerate_or_shifted_quads():
    """Batch vectorized `refine_edges_batch` matches `refine_edges` subpixel corners on rotated synthetic tags
    and rejects blank/degenerate or over-shifted quads."""
    base = tag_dictionary("apriltag_36h11")
    frame = np.full((260, 400), 230, np.uint8)
    quads = []
    for k, x0 in enumerate((40, 210)):
        frame[60:160, x0:x0 + 100] = _draw_tag(base, 10 + k, 100)
        quads.append(np.array([
            [x0 + 0.6, 59.5], [x0 + 99.4, 60.4],
            [x0 + 98.7, 159.3], [x0 + 0.3, 158.6],
        ], dtype=np.float64))
    blurred = cv2.GaussianBlur(frame, (3, 3), 0.7)
    batch, ok = refine_edges_batch(blurred, np.stack(quads, axis=0))
    assert ok.tolist() == [True, True]
    for i, _q in enumerate(quads):
        single = refine_edges(blurred, quads[i])
        assert single is not None
        np.testing.assert_allclose(batch[i], single, atol=1e-12)
        x0 = 40 if i == 0 else 210
        expected = np.array([[x0 - 0.5, 59.5], [x0 + 99.5, 59.5], [x0 + 99.5, 159.5], [x0 - 0.5, 159.5]])
        assert float(np.max(np.linalg.norm(batch[i] - expected, axis=1))) < 0.35

    blank = np.full((120, 120), 200, np.uint8)
    _, blank_ok = refine_edges_batch(blank, np.array([[[20, 20], [80, 20], [80, 80], [20, 80]]], float))
    assert blank_ok.tolist() == [False]
    _, tight_ok = refine_edges_batch(blurred, np.stack(quads, axis=0), max_shift_px=0.05)
    assert tight_ok.tolist() == [False, False]

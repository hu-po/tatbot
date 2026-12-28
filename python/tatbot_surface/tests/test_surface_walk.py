"""Unfolding, the design-footprint check and trace compilation on the reference rig."""

from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_surface.rig import load_body_rig
from tatbot_surface.surface_trace import (
    ChartSeam,
    SurfaceAnchor,
    SurfaceTraceError,
    UnfoldedPatch,
    _mesh_keys,
    anchor_frame,
    clip_to_box,
    compile_surface_trace,
    triangle_area_in_box,
    unfold_body_patch,
    validate_patch_footprint,
)

# The right forearm's region default anchor (web/inkmap/public/bodies/mhr-soma-v1.regions.json "forearm:right").
FOREARM_FACE = 25_804
CENTRE = (1 / 3, 1 / 3, 1 / 3)


def test_box_clip_keeps_inside_corners():
    triangle = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    inside = clip_to_box(list(triangle), ((-1, 3), (-1, 3)))
    assert len(inside) == 3
    np.testing.assert_array_equal(inside, triangle)
    clipped = clip_to_box(list(triangle), ((0.5, 1.0), (0.25, 0.5)))
    assert len(clipped) == 4
    for point in clipped:
        assert 0.5 - 1e-15 <= point[0] <= 1.0 + 1e-15 and 0.25 - 1e-15 <= point[1] <= 0.5 + 1e-15
    assert clip_to_box(list(triangle), ((5, 6), (5, 6))) == []


def test_box_clip_does_not_duplicate_vertices_on_box_boundary():
    triangle = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    clipped = clip_to_box(list(triangle), ((0.0, 2.0), (-1.0, 2.0)))
    assert len(clipped) == 3
    np.testing.assert_allclose(clipped, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], atol=1e-15)

    edge_touch = np.array([[-1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
    touched = clip_to_box(list(edge_touch), ((0.0, 1.0), (0.0, 1.0)))
    assert len(touched) == 2


def test_anchor_frame_falls_back_to_face_normal_when_smooth_normals_cancel():
    folded = np.array([
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    ], dtype=np.float64)
    _, normal, u, v = anchor_frame(folded, 0, CENTRE)
    assert np.isfinite(normal).all() and np.isfinite(u).all() and np.isfinite(v).all()
    np.testing.assert_allclose(normal, [0.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(np.cross(u, v), normal, atol=1e-12)


def test_box_clip_keeps_a_crossing_between_small_signed_distances():
    triangle = np.array([[-1e-200, 0.0], [1e-200, 0.0], [0.0, 1.0]])
    area = triangle_area_in_box(triangle, ((0.0, 1.0), (-1.0, 2.0)))
    assert area == 5e-201


def test_surface_trace_rejects_non_finite_and_empty_inputs():
    rig = _flat_strip_rig(4)
    anchor = SurfaceAnchor(0, CENTRE)
    for bad_radius in (float("nan"), float("inf")):
        with pytest.raises(SurfaceTraceError, match="patch radius must be positive"):
            unfold_body_patch(rig, anchor, 0.0, bad_radius)

    patch = unfold_body_patch(rig, anchor, 0.0, 0.01)
    with pytest.raises(SurfaceTraceError, match="design size must be positive"):
        validate_patch_footprint(patch, float("inf"), 0.001)
    with pytest.raises(SurfaceTraceError, match="not finite"):
        patch.anchors(np.array([[float("inf"), 0.0]]))

    placement = {"anchor": {"face": 0, "barycentric": list(CENTRE)}, "rotation_rad": 0.0}
    for bad_step in (float("nan"), float("inf")):
        with pytest.raises(SurfaceTraceError, match="max trace step must be positive"):
            compile_surface_trace(rig, placement, [np.array([[0.0, 0.0]])], max_step_m=bad_step)
    for bad_strokes in (
        [],
        [np.empty((0, 2))],
        [[[0.0, 0.0], [0.0]]],
        [np.array([[0.0, 0.0], [float("nan"), 0.0]])],
        [np.array([[0.0, 0.0], [float("inf"), 0.0]])],
    ):
        with pytest.raises(SurfaceTraceError):
            compile_surface_trace(rig, placement, bad_strokes)


def test_walk_accepts_contract_valid_slightly_negative_anchor_barycentric():
    # contracts.py accepts barycentric weights down to -1e-6; walking from the anchor
    # across an interior edge must cross cleanly instead of failing or stepping backwards.
    rig = _flat_strip_rig(4)
    # Face 1 corners are (b1, t1, t0); opposite corner 1 is the interior edge shared with face 0.
    patch = unfold_body_patch(rig, SurfaceAnchor(1, (0.5, -5e-7, 0.5000005)), 0.0, 0.01)
    anchors = patch.anchors(np.array([[0.0, 0.0], [0.0, -0.0002]]))
    assert anchors[0].face == 0 and anchors[1].face == 0
    assert all(0.0 <= w <= 1.0 for anchor in anchors for w in anchor.barycentric)


def test_degenerate_seed_triangle_raises_surface_trace_error():
    degenerate = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=float)
    rig = SimpleNamespace(rest_vertices=degenerate)
    with pytest.raises(SurfaceTraceError, match="degenerate"):
        unfold_body_patch(rig, SurfaceAnchor(0, CENTRE), 0.0, 0.01)


def test_a_collinear_seed_with_a_smooth_normal_is_refused():
    triangles = np.array([
        [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
        [[1, 0, 0], [0, 0, 0], [0, 1, 0]],
    ], dtype=float)
    rig = SimpleNamespace(rest_vertices=triangles)
    with pytest.raises(SurfaceTraceError, match="degenerate seed"):
        unfold_body_patch(rig, SurfaceAnchor(0, CENTRE), 0.0, 0.01)


def test_float32_stroke_preserves_its_sample_coordinates():
    rig = _flat_strip_rig(4)
    anchor = SurfaceAnchor(0, CENTRE)
    placement = {"anchor": {"face": 0, "barycentric": list(CENTRE)}, "rotation_rad": 0.0}
    end = np.array([0.0001, 0.001], dtype=np.float32)
    stroke = np.stack([np.zeros_like(end), end])
    expected = np.stack([end * (i / 3) for i in range(4)])
    patch = unfold_body_patch(rig, anchor, 0.0, 0.01)
    assert compile_surface_trace(rig, placement, [stroke]).strokes == (patch.anchors(expected),)


def test_half_precision_stroke_respects_the_requested_spacing():
    rig = _flat_strip_rig(4)
    placement = {"anchor": {"face": 0, "barycentric": list(CENTRE)}, "rotation_rad": 0.0}
    stroke = np.array([[0, 0], [0, 0.0001]], dtype=np.float16)
    max_step_m = 0.00005
    trace = compile_surface_trace(rig, placement, [stroke], max_step_m=max_step_m)
    (stroke_anchors,) = trace.strokes
    points = np.stack([np.asarray(a.barycentric) @ rig.rest_vertices[a.face] for a in stroke_anchors])
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    assert steps.sum() == pytest.approx(float(stroke[1, 1]))
    assert steps.max() <= max_step_m


@pytest.mark.parametrize(("bounds", "area"), [
    (((0.0, 1.0), (0.0, 1.0)), 1.0),       # the unit square lies under the hypotenuse x + y = 2
    (((-1.0, 0.5), (-1.0, 0.5)), 0.25),
    (((1.0, 3.0), (1.0, 3.0)), 0.0),       # touches the triangle only at (1, 1)
    (((-5.0, 5.0), (-5.0, 5.0)), 2.0),     # whole triangle
    (((1.5, 2.0), (0.0, 0.25)), 0.09375),  # x in [1.5, 2], y <= min(0.25, 2 - x)
])
def test_triangle_area_in_box_matches_hand_computed_areas(bounds, area):
    triangle = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    assert triangle_area_in_box(triangle, bounds) == pytest.approx(area, abs=1e-15)
    assert triangle_area_in_box(triangle[::-1], bounds) == pytest.approx(area, abs=1e-15)


def test_anchor_frame_is_right_handed_with_normal_out_of_the_skin():
    rig = load_body_rig()
    vertices = np.asarray(rig.rest_vertices, dtype=np.float64)
    point, normal, u, v = anchor_frame(vertices, FOREARM_FACE, CENTRE, rotation_rad=0.3)
    frame = np.stack([u, v, normal])
    np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.cross(u, v), normal, atol=1e-12)
    triangle = vertices[FOREARM_FACE]
    np.testing.assert_allclose(point, np.mean(triangle, axis=0), atol=1e-12)
    face_normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    assert np.dot(face_normal, normal) > 0


def _square_chart(**fields) -> UnfoldedPatch:
    """Two chart triangles tiling [-1, 1]^2 m, faces 0 and 1."""
    triangles = np.array([[[-1, -1], [1, -1], [1, 1]], [[-1, -1], [1, 1], [-1, 1]]], dtype=float)
    return UnfoldedPatch(seed_face=0, seed_triangle_uv=triangles[0],
                         mesh_vertices=np.zeros((2, 3, 3)), mesh_keys=[], face_indices=np.array([0, 1]),
                         triangles_uv=triangles, adjacent={0: {1}, 1: {0}}, **fields)


def test_footprint_accepts_a_forearm_design():
    rig = load_body_rig()
    patch = unfold_body_patch(rig, SurfaceAnchor(FOREARM_FACE, CENTRE), 0.0, 0.012)
    validate_patch_footprint(patch, 0.010, 0.010)
    with pytest.raises(SurfaceTraceError, match="design size must be positive"):
        validate_patch_footprint(patch, 0.0, 0.010)


def test_footprint_refuses_each_unflattenable_chart():
    validate_patch_footprint(_square_chart(), 2.0, 2.0)
    with pytest.raises(SurfaceTraceError, match="covers 50.0% of design area"):
        validate_patch_footprint(_square_chart(), 2.0, 4.0)  # the square is half of a 2 x 4 m design
    with pytest.raises(SurfaceTraceError, match="open surface edge at face 1"):
        validate_patch_footprint(_square_chart(boundary_faces=(1,)), 1.0, 1.0)
    seam = ChartSeam(face=0, neighbor=1, mismatch_m=1.0)
    with pytest.raises(SurfaceTraceError, match="faces 0 and 1 develop 1000.0 mm apart"):
        validate_patch_footprint(_square_chart(seams=(seam,)), 1.0, 1.0)
    far = _square_chart()
    far.triangles_uv = far.triangles_uv + 10.0
    with pytest.raises(SurfaceTraceError, match="no connected surface triangles"):
        validate_patch_footprint(far, 1.0, 1.0)


def test_a_compiled_trace_keeps_its_length_on_the_rest_surface_and_is_deterministic():
    rig = load_body_rig()
    placement = {"anchor": {"face": FOREARM_FACE, "barycentric": list(CENTRE)},
                 "rotation_rad": 0.0, "size_mm": [12, 4]}
    stroke = np.array([[-0.005, 0.0], [0.005, 0.0]])
    trace = compile_surface_trace(rig, placement, [stroke])
    again = compile_surface_trace(rig, placement, [stroke])
    assert trace == again
    points = np.stack([np.asarray(anchor.barycentric) @ rig.rest_vertices[anchor.face] for anchor in trace.strokes[0]])
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    assert length == pytest.approx(0.010, rel=0.02)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    assert steps.max() <= 5e-4


def _flat_strip_rig(squares: int) -> SimpleNamespace:
    """A flat 1 mm-wide strip along +x, two faces per square, so a walk along x crosses them in order."""
    triangles = []
    for i in range(squares):
        b0, b1, t0, t1 = (i, 0, 0), (i + 1, 0, 0), (i, 1, 0), (i + 1, 1, 0)
        triangles += [(b0, b1, t0), (b1, t1, t0)]
    vertices = np.asarray(triangles, dtype=float) * 1e-3
    return SimpleNamespace(rest_vertices=vertices)


def test_the_walk_crosses_512_faces_as_the_browser_walker_does():
    # The chart's v axis is world +x here (the normal is +z), and the anchor sits at x = y = 1/3 mm.
    patch = unfold_body_patch(_flat_strip_rig(300), SurfaceAnchor(0, CENTRE), 0.0, 1.0)
    (anchor,) = patch.anchors(np.array([[0.0, (256.4 - 1 / 3) * 1e-3]]))
    assert anchor.face == 512
    with pytest.raises(SurfaceTraceError, match="exceeded 512 crossed faces"):
        patch.anchors(np.array([[0.0, (256.8 - 1 / 3) * 1e-3]]))


def test_unsigned_integer_stroke_does_not_underflow_on_decreasing_coordinates():
    triangles = []
    for i in range(4):
        b0, b1, t0, t1 = (i, 0, 0), (i + 1, 0, 0), (i, 2, 0), (i + 1, 2, 0)
        triangles += [(b0, b1, t0), (b1, t1, t0)]
    rig = SimpleNamespace(rest_vertices=np.asarray(triangles, dtype=float))
    placement = {"anchor": {"face": 0, "barycentric": list(CENTRE)}, "rotation_rad": 0.0}
    expected = compile_surface_trace(rig, placement, [np.array([[0, 1], [0, 0]], dtype=np.float64)], max_step_m=0.5)
    actual = compile_surface_trace(rig, placement, [np.array([[0, 1], [0, 0]], dtype=np.uint8)], max_step_m=0.5)
    assert actual == expected


@pytest.mark.parametrize("bad_rotation", [float("nan"), float("inf"), -float("inf")])
def test_anchor_frame_and_unfold_refuse_non_finite_rotation(bad_rotation):
    rig = _flat_strip_rig(4)
    with pytest.raises(SurfaceTraceError, match="rotation"):
        anchor_frame(rig.rest_vertices, 0, CENTRE, rotation_rad=bad_rotation)
    with pytest.raises(SurfaceTraceError, match="rotation"):
        unfold_body_patch(rig, SurfaceAnchor(0, CENTRE), bad_rotation, 0.01)


@pytest.mark.parametrize("bad_bary", [
    (float("nan"), 0.5, 0.5),
    (float("inf"), 0.0, 0.0),
    (0.5, 0.5),
    (0.0, 0.0, 0.0),
    (2.0, 0.0, 0.0),
    (-1.0, 1.0, 1.0),
])
def test_anchor_frame_and_unfold_refuse_invalid_barycentric(bad_bary):
    rig = _flat_strip_rig(4)
    with pytest.raises(SurfaceTraceError, match="barycentric"):
        anchor_frame(rig.rest_vertices, 0, bad_bary)
    with pytest.raises(SurfaceTraceError, match="barycentric"):
        unfold_body_patch(rig, SurfaceAnchor(0, bad_bary), 0.0, 0.01)


@pytest.mark.parametrize("bad_face", [-1, 8, True, 1.5])
def test_anchor_frame_and_unfold_refuse_invalid_face_index(bad_face):
    rig = _flat_strip_rig(4)
    with pytest.raises(SurfaceTraceError, match="face"):
        anchor_frame(rig.rest_vertices, bad_face, CENTRE)
    with pytest.raises(SurfaceTraceError, match="face"):
        unfold_body_patch(rig, SurfaceAnchor(bad_face, CENTRE), 0.0, 0.01)


def test_unfold_cache_refuses_values_that_only_coerce_to_a_cached_anchor():
    """A cached chart must not accept a face, weight or rotation that merely truncates to it."""
    rig = _flat_strip_rig(4)
    rig.surface_sha256 = "c" * 64
    anchor = SurfaceAnchor(0, CENTRE)
    stroke = [np.array([[0.0, 0.0]])]
    unfold_body_patch(rig, anchor, 0.0, 0.01)
    unfold_body_patch(rig, anchor, 1.0, 0.01)
    unfold_body_patch(rig, SurfaceAnchor(0, (1.0, 0.0, 0.0)), 0.0, 0.01)
    compile_surface_trace(rig, {"anchor": {"face": 1, "barycentric": list(CENTRE)}, "rotation_rad": 0.0}, stroke)
    with pytest.raises(SurfaceTraceError, match="face"):
        unfold_body_patch(rig, SurfaceAnchor(False, CENTRE), 0.0, 0.01)
    with pytest.raises(SurfaceTraceError, match="face"):
        unfold_body_patch(rig, SurfaceAnchor(0.2, CENTRE), 0.0, 0.01)
    with pytest.raises(SurfaceTraceError, match="rotation"):
        unfold_body_patch(rig, anchor, True, 0.01)
    with pytest.raises(SurfaceTraceError, match="barycentric"):
        unfold_body_patch(rig, SurfaceAnchor(0, (True, False, False)), 0.0, 0.01)
    with pytest.raises(SurfaceTraceError, match="rotation"):
        unfold_body_patch(rig, anchor, 10**400, 0.01)
    with pytest.raises(SurfaceTraceError, match="face"):
        compile_surface_trace(
            rig,
            {"anchor": {"face": 1.5, "barycentric": list(CENTRE)}, "rotation_rad": 0.0},
            stroke,
        )


@pytest.mark.parametrize(
    ("placement", "max_step_m", "pattern"),
    [
        pytest.param({"anchor": {"face": 1.5, "barycentric": list(CENTRE)}, "rotation_rad": 0.0}, 5e-4, "face", id="float-face"),
        pytest.param({"anchor": {"face": True, "barycentric": list(CENTRE)}, "rotation_rad": 0.0}, 5e-4, "face", id="bool-face"),
        pytest.param({"anchor": {"face": 0, "barycentric": [True, False, False]}, "rotation_rad": 0.0}, 5e-4, "barycentric", id="bool-bary"),
        pytest.param({"anchor": {"face": 0, "barycentric": [True, 0.0, 0.0]}, "rotation_rad": 0.0}, 5e-4, "barycentric", id="mixed-bool-bary"),
        pytest.param({"anchor": {"face": 0, "barycentric": [0.5, 0.5]}, "rotation_rad": 0.0}, 5e-4, "barycentric", id="short-bary"),
        pytest.param({"anchor": {"face": 0, "barycentric": [0.0, 0.0, 0.0]}, "rotation_rad": 0.0}, 5e-4, "barycentric", id="zero-bary"),
        pytest.param({"anchor": {"face": 0, "barycentric": [-1.0, 1.0, 1.0]}, "rotation_rad": 0.0}, 5e-4, "barycentric", id="out-of-triangle-bary"),
        pytest.param({"anchor": {"face": 0, "barycentric": list(CENTRE)}, "rotation_rad": True}, 5e-4, "rotation", id="bool-rotation"),
        pytest.param({"anchor": {"face": 0, "barycentric": list(CENTRE)}, "rotation_rad": 10**400}, 5e-4, "rotation", id="huge-rotation"),
        pytest.param({"anchor": {"face": 0, "barycentric": list(CENTRE)}, "rotation_rad": 0.0, "size_mm": [True, 1.0]}, 5e-4, "design size must be positive", id="bool-size"),
        pytest.param({"anchor": {"face": 0, "barycentric": list(CENTRE)}, "rotation_rad": 0.0, "size_mm": [10.0]}, 5e-4, "design size must be positive", id="short-size"),
        pytest.param({"anchor": {"face": 0, "barycentric": list(CENTRE)}, "rotation_rad": 0.0, "size_mm": {1: 8, 2: 9}}, 5e-4, "design size must be positive", id="mapping-size"),
        pytest.param({"anchor": {"face": 0, "barycentric": list(CENTRE)}, "rotation_rad": 0.0}, True, "max trace step must be positive", id="bool-step"),
        pytest.param({"anchor": {"face": 0, "barycentric": list(CENTRE)}, "rotation_rad": 0.0}, np.timedelta64(1, "ns"), "max trace step must be positive", id="timedelta-step"),
    ],
)
def test_compile_surface_trace_refuses_coerced_or_malformed_placement_inputs(placement, max_step_m, pattern):
    rig = _flat_strip_rig(4)
    with pytest.raises(SurfaceTraceError, match=pattern):
        compile_surface_trace(rig, placement, [np.array([[0.0, 0.0]])], max_step_m=max_step_m)


def test_compile_preserves_a_real_valued_step():
    rig = _flat_strip_rig(4)
    placement = {"anchor": {"face": 0, "barycentric": CENTRE}, "rotation_rad": 0.0}
    strokes = [np.array([[0.0, 0.0], [0.0, 0.001]])]
    step = Fraction(1, 4000)
    assert compile_surface_trace(rig, placement, strokes, max_step_m=step) == compile_surface_trace(
        rig, placement, strokes, max_step_m=float(step)
    )


def test_boolean_dimensions_are_refused_by_unfold_and_footprint():
    rig = _flat_strip_rig(4)
    with pytest.raises(SurfaceTraceError, match="patch radius must be positive"):
        unfold_body_patch(rig, SurfaceAnchor(0, CENTRE), 0.0, True)
    with pytest.raises(SurfaceTraceError, match="design size must be positive"):
        validate_patch_footprint(_square_chart(), True, 1.0)


def _reference_mesh_keys(vertices: np.ndarray) -> list[list[tuple[int, int, int]]]:
    with np.errstate(invalid="ignore"):
        quantized = np.floor(np.asarray(vertices, dtype=np.float64) * 1e6 + 0.5).astype(np.int64)
    return [[tuple(point) for point in triangle] for triangle in quantized.tolist()]


def _reference_anchor_frame(vertices: np.ndarray, face: int, barycentric, rotation_rad: float = 0.0):
    """Direct full-mesh scan reference matching the original Python implementation."""
    keys = _reference_mesh_keys(vertices)
    bary = np.asarray(barycentric, dtype=np.float64)
    normals = {key: np.zeros(3) for key in keys[face]}
    for triangle, triangle_keys in zip(vertices, keys, strict=True):
        matched = [key for key in triangle_keys if key in normals]
        if not matched:
            continue
        tri_normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        for key in matched:
            normals[key] += tri_normal
    vertex_normals = {
        key: (value / max(np.linalg.norm(value), 1e-20)).astype(np.float32).astype(np.float64)
        for key, value in normals.items()
    }
    point = bary @ vertices[face]
    normal = sum(bary[i] * vertex_normals[keys[face][i]] for i in range(3))
    if np.dot(normal, normal) < 1e-12:
        triangle = vertices[face]
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    normal /= np.linalg.norm(normal)
    up = np.array([0.0, 0.0, 1.0])
    v = up - np.dot(up, normal) * normal
    if np.dot(v, v) < 1e-8:
        v = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
        if np.dot(v, v) < 1e-8:
            v = np.array([0.0, 1.0, 0.0]) - normal[1] * normal
    v /= np.linalg.norm(v)
    v = (v * np.cos(rotation_rad) + np.cross(normal, v) * np.sin(rotation_rad)
         + normal * np.dot(normal, v) * (1 - np.cos(rotation_rad)))
    u = np.cross(v, normal)
    u /= np.linalg.norm(u)
    return point, normal, u, v


def _assert_frames_bit_identical(actual, expected) -> None:
    for got, want in zip(actual, expected, strict=True):
        assert got.dtype == want.dtype and got.tobytes() == want.tobytes()


def test_mesh_keys_and_anchor_frame_match_reference_bit_for_bit_on_soma():
    rig = load_body_rig()
    rest64 = np.asarray(rig.rest_vertices, dtype=np.float64)
    posed64 = np.asarray(rig.posed("reclined-right-arm-supported").vertices, dtype=np.float64)
    assert _mesh_keys(rest64) == _reference_mesh_keys(rest64)
    assert _mesh_keys(np.empty((0, 3, 3), dtype=np.float64)) == []
    # Representative SOMA faces (default forearm, golden forearm/calf/scalp, low/high indices).
    cases = [
        (0, (0.2, 0.3, 0.5), 0.0),
        (FOREARM_FACE, CENTRE, 0.3),
        (25_409, (0.15, 0.55, 0.30), -0.7),
        (36_107, (0.4, 0.4, 0.2), 1.25),
    ]
    for vertices in (rest64, rig.rest_vertices, posed64):
        for face, bary, rot in cases:
            _assert_frames_bit_identical(
                anchor_frame(vertices, face, bary, rot),
                _reference_anchor_frame(vertices, face, bary, rot),
            )


def test_anchor_frame_bit_identity_across_rounding_fallback_and_mutation_edges():
    # Quantization boundary: vertex within 1e-6 rounds to the same key, vertex just past 1.5e-6 does not.
    boundary = np.array([
        [[0.5e-6, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]],
        [[1.49e-6, 0.0, 0.0], [0.0, 0.01, 0.0], [-0.01, 0.0, 0.01]],
        [[1.51e-6, 0.0, 0.0], [0.0, -0.01, 0.0], [0.01, 0.0, 0.01]],
        [[float("nan"), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],  # unrelated non-finite face
    ], dtype=np.float64)
    _assert_frames_bit_identical(
        anchor_frame(boundary, 0, CENTRE, 0.2),
        _reference_anchor_frame(boundary, 0, CENTRE, 0.2),
    )

    # Fallback path: huge coordinates (>= 1e9) and integer dtype meshes.
    huge = boundary[:3] + 2e9
    _assert_frames_bit_identical(
        anchor_frame(huge, 0, CENTRE, -0.4),
        _reference_anchor_frame(huge, 0, CENTRE, -0.4),
    )
    integer_mesh = np.array([
        [[0, 0, 0], [2, 0, 0], [0, 2, 0]],
        [[0, 0, 0], [0, 2, 0], [-2, 0, 2]],
    ], dtype=np.int64)
    _assert_frames_bit_identical(
        anchor_frame(integer_mesh, 0, CENTRE, 0.1),
        _reference_anchor_frame(integer_mesh, 0, CENTRE, 0.1),
    )

    # Cache/mutation safety: mutating vertices in place or reusing the same buffer for a
    # different mesh must never return stale normals or collide.
    mutable = np.array([
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
    ], dtype=np.float64)
    before = anchor_frame(mutable, 0, CENTRE, 0.0)
    mutable[1, 2, 2] = 1.0  # tilt neighbor face in place
    after = anchor_frame(mutable, 0, CENTRE, 0.0)
    assert not np.array_equal(before[1], after[1])
    _assert_frames_bit_identical(after, _reference_anchor_frame(mutable, 0, CENTRE, 0.0))

    # Overwriting the same array with a completely different mesh orientation must not collide.
    mutable[:] = np.array([
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
    ], dtype=np.float64)
    replaced = anchor_frame(mutable, 0, CENTRE, 0.0)
    assert not np.array_equal(after[1], replaced[1])
    _assert_frames_bit_identical(replaced, _reference_anchor_frame(mutable, 0, CENTRE, 0.0))

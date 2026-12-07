"""Observer-world pose, visibility and canonical material addressing."""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from tatbot_surface._rest_joints import REST_JOINTS_M
from tatbot_surface.anatomy import load_anatomy_field
from tatbot_surface.repo import repo_root
from tatbot_surface.rig import load_body_rig
from tatbot_surface.tracked import TrackedSurface, read_body_pose

FOREARM = {"LeftForeArm", "LeftHand", "LeftHandIndex2", "LeftHandPinky2"}


def message(visible):
    # Bus arrays may arrive in a different joint order. In v1 parents form a
    # visibility forest and several real joints have no visibility parent.
    names = list(reversed(REST_JOINTS_M))
    return {"schema": "tatbot.body-pose/1", "payload": {
        "source": "measured", "skeleton": "soma77", "frame": "world", "motion_authority": False,
        "joint_names": names, "joints_m": np.array([REST_JOINTS_M[n] for n in names]),
        "visible": [n in visible for n in names], "parents": [-1] * 77, "scale": 1.17,
    }}


def test_forearm_rigid_pose_preserves_addresses_and_confidence():
    recorded = message(FOREARM)
    body = recorded["payload"]
    rot = Rotation.from_rotvec([1.3, -0.4, 0.7]).as_matrix()
    offset = np.array([0.2, -0.3, 0.8])
    body["joints_m"] = body["joints_m"] @ rot.T + offset
    body["joints_m"][~np.array(body["visible"])] = 1000
    surface = read_body_pose(recorded)
    assert len(surface.face_ids) > 400
    assert {"LeftHand", "RightForeArm"} <= set(surface.unposed_segments)
    assert "LeftForeArm" not in surface.unposed_segments
    np.testing.assert_allclose(surface.triangles_m, load_body_rig().rest_vertices[surface.face_ids] @ rot.T + offset,
                               atol=1e-7)
    field = load_anatomy_field()
    for flag in (field.depth_to_bone_valid, field.low_confidence, field.cutaneous_nerve_low_confidence):
        i = np.flatnonzero(flag[surface.face_ids])[0]
        hit = surface.lookup(surface.triangles_m[i].mean(axis=0), field, max_distance_m=1e-8)
        assert hit.distance_m < 1e-12
        assert hit.anatomy == field.face(surface.face_ids[i])


def test_partial_reclined_arm_matches_catalogue_material_points():
    # Independent zero-identity provider output in the catalogue body axes,
    # before its whole-body display rotation. All other joints are hidden.
    joints = {
        "RightForeArm": [-0.4127430, -0.0764033, 0.3537768],
        "RightHand": [-0.6077590, -0.2003445, 0.2571828],
        "RightHandIndex2": [-0.6683775, -0.2680134, 0.2200400],
        "RightHandPinky2": [-0.6764038, -0.2075518, 0.2087611],
    }
    sample = message(joints)
    body = sample["payload"]
    for name, point in joints.items():
        body["joints_m"][body["joint_names"].index(name)] = point
    surface = read_body_pose(sample)
    rig = load_body_rig()
    truth = rig.pose_vertices[rig.pose_ids.index("reclined-right-arm-supported"), surface.face_ids]
    assert len(truth) > 400
    errors = np.linalg.norm((surface.triangles_m - truth).mean(axis=1), axis=1)
    assert np.percentile(errors, 95) < 0.003 and errors.max() < 0.005


def test_roll_about_the_bone_changes_which_face_is_at_a_point():
    sample = message(FOREARM)
    a = read_body_pose(sample)
    body = sample["payload"]
    origin = body["joints_m"][body["joint_names"].index("LeftHand")]
    elbow = body["joints_m"][body["joint_names"].index("LeftForeArm")]
    axis = (origin - elbow) / np.linalg.norm(origin - elbow)
    rot = Rotation.from_rotvec(1.4 * axis)
    body["joints_m"] = origin + rot.apply(body["joints_m"] - origin)
    b = read_body_pose(sample)
    np.testing.assert_array_equal(a.face_ids, b.face_ids)
    np.testing.assert_allclose(b.triangles_m, (a.triangles_m - origin) @ rot.as_matrix().T + origin, atol=1e-8)
    assert np.max(np.abs(b.triangles_m - a.triangles_m)) > 0.02


def test_bone_length_uses_both_anchors_and_preserves_nominal_radius():
    sample = message(FOREARM)
    before = read_body_pose(sample)
    body = sample["payload"]
    points = body["joints_m"]
    elbow = points[body["joint_names"].index("LeftForeArm")].copy()
    wrist = points[body["joint_names"].index("LeftHand")].copy()
    axis = (wrist - elbow) / np.linalg.norm(wrist - elbow)
    for name in FOREARM - {"LeftForeArm"}:
        points[body["joint_names"].index(name)] += 0.2 * (wrist - elbow)
    after = read_body_pose(sample)
    delta = ((before.triangles_m - elbow) @ axis)[..., None] * axis * 0.2
    np.testing.assert_allclose(after.triangles_m, before.triangles_m + delta, atol=1e-8)


def test_missing_endpoints_roll_and_lost_never_supply_skin():
    for missing in FOREARM:
        surface = read_body_pose(message(FOREARM - {missing}))
        assert not surface.face_ids.size
    sample = message(FOREARM)
    body = sample["payload"]
    for name in ("LeftHandIndex2", "LeftHandPinky2"):
        body["joints_m"][body["joint_names"].index(name)] = 0
    assert not read_body_pose(sample).face_ids.size
    body.update(source="lost", joints_m=None, visible=None)
    surface = read_body_pose(sample)
    assert surface.triangles_m.shape == (0, 3, 3)
    assert surface.lookup([1, 2, 3], load_anatomy_field(), max_distance_m=10) is None


@pytest.mark.parametrize("key,value", [
    ("visible", [1] * 77), ("visible", [True]), ("joints_m", np.zeros((76, 3))),
    ("joints_m", np.full((77, 3), np.nan)), ("joint_names", ["LeftHand"] * 77),
    ("source", "predicted"), ("motion_authority", True), ("frame", "base"),
])
def test_malformed_message(key, value):
    sample = message(FOREARM)
    sample["payload"][key] = value
    with pytest.raises(ValueError):
        read_body_pose(sample)


def test_fully_visible_limbs_and_seams():
    sample = message(set(REST_JOINTS_M))
    body = sample["payload"]
    wrist = body["joint_names"].index("RightHand")
    body["joints_m"][wrist] += [0.01, 0.02, 0.03]
    surface = read_body_pose(sample)
    assert not surface.unposed_segments
    rig = load_body_rig()
    assert np.all(np.diff(surface.face_ids) > 0)
    assert 10000 < len(surface.face_ids) < len(rig.faces)
    shared = rig.faces[surface.face_ids]
    vertices = np.empty_like(rig.indexed_vertices())
    vertices[shared] = surface.triangles_m
    np.testing.assert_array_equal(vertices[shared], surface.triangles_m)


def test_nearest_triangle_interior_edge_and_collapsed_face():
    triangles = np.array([[[0, 0, 0], [4, 0, 0], [0, 4, 0]],
                          [[0, 0, 1], [0, 0, 1], [0, 0, 1]]], float)
    surface = TrackedSurface(np.array([3, 9]), triangles, ())
    field = load_anatomy_field()
    # The nearer centroid belongs to face 9 but the nearer skin is on face 3.
    hit = surface.lookup([0.1, 0.1, 0.25], field, max_distance_m=0.25)
    assert hit.anatomy.face_index == 3 and hit.distance_m == 0.25
    edge = surface.lookup([2, -0.125, 0], field, max_distance_m=0.125)
    assert edge.anatomy.face_index == 3 and edge.distance_m == 0.125
    assert surface.lookup([2, -0.125, 0], field, max_distance_m=0.124) is None
    assert surface.lookup([0, 0, 1], field, max_distance_m=0).anatomy.face_index == 9
    for bound in (-1, np.nan, np.inf, True, [0.01]):
        with pytest.raises(ValueError, match="max_distance"):
            surface.lookup([1, 1, 1], field, max_distance_m=bound)
    with pytest.raises(ValueError, match="xyz"):
        surface.lookup([0, 0, np.nan], field, max_distance_m=1)
    with pytest.raises(ValueError, match="reference body"):
        surface.lookup([0, 0, 0], replace(field, body={}), max_distance_m=1)


def test_collinear_triangle_with_float_roundoff_never_returns_false_interior_hit():
    # Three collinear vertices whose cross product is nonzero float64 roundoff (~3.8e-20).
    a = np.array([-0.040314106165251606, 0.6121734116760448, 1.2200066862408656])
    b = np.array([-0.02954232428945733, 0.6029538778127704, 1.2295669897000612])
    c = np.array([-0.007998760537868785, 0.5845148100862217, 1.2486875966184523])
    far = np.array([10.731467769629024, -8.607360451598282, 10.780310145436445])
    point = a + 0.05 * (far - a)  # ~0.804 m from the collapsed segment
    surface = TrackedSurface(np.array([7500]), np.array([[a, b, c]]), ())
    field = load_anatomy_field()
    assert surface.lookup(point, field, max_distance_m=0.020) is None
    hit = surface.lookup(point, field, max_distance_m=1.0)
    assert hit is not None
    assert hit.distance_m == pytest.approx(np.linalg.norm(point - c), abs=1e-12)


def test_unsigned_integer_joint_coordinates_do_not_wrap_around():
    sample = message(FOREARM)
    body = sample["payload"]
    names = body["joint_names"]
    pts = np.zeros((77, 3), dtype=np.uint8)
    pts[names.index("LeftForeArm")] = [10, 10, 10]
    pts[names.index("LeftHand")] = [9, 10, 10]
    pts[names.index("LeftHandIndex2")] = [9, 10, 10]
    pts[names.index("LeftHandPinky2")] = [9, 11, 10]
    body["joints_m"] = pts
    surface = read_body_pose(sample)
    assert surface.face_ids.size > 400
    assert surface.triangles_m[..., 0].min() > 8.0 and surface.triangles_m[..., 0].max() < 11.0


def _winding_number(point: np.ndarray, triangles: np.ndarray) -> float:
    a, b, c = triangles[:, 0] - point, triangles[:, 1] - point, triangles[:, 2] - point
    la, lb, lc = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1), np.linalg.norm(c, axis=1)
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc
           + np.einsum("ij,ij->i", b, c) * la + np.einsum("ij,ij->i", c, a) * lb)
    return float(np.sum(2.0 * np.arctan2(num, den)) / (4.0 * np.pi))


def _expected_site(name: str) -> tuple[set[str] | None, int | None]:
    if name in ("Neck2", "Head", "Jaw", "LeftEye", "RightEye"):
        return None, None
    side = 1 if name.startswith("Left") else (2 if name.startswith("Right") else 0)
    part = name[4:] if side == 1 else (name[5:] if side == 2 else name)
    exact = {
        "Hips": {"sacrum"}, "Spine1": {"spine"}, "Spine2": {"spine"}, "Chest": {"spine"},
        "Neck1": {"nape"}, "HeadEnd": {"scalp"}, "Shoulder": {"collarbone"},
        "Arm": {"shoulder_cap"}, "ForeArm": {"elbow"}, "Hand": {"wrist"},
        "HandThumb1": {"wrist"}, "Leg": {"thigh"}, "Shin": {"knee"},
        "Foot": {"ankle", "achilles"}, "ToeBase": {"toes"}, "ToeEnd": {"sole"},
    }
    if part in exact:
        return exact[part], side
    if part.startswith("HandThumb"):
        return {"thumb"}, side
    if part.endswith("1"):
        return {"hand"}, side
    if part.endswith("2"):
        return {"knuckles"}, side
    return {"fingers"}, side


def test_rest_joint_coordinates_match_catalogue_bake():
    # Independent SOMA mid catalogue bake, zero rotations, Hips at the origin.
    # Hash the named SI rows at the precision published in _rest_joints.py.
    rows = [f"{name} {x:.7f} {y:.7f} {z:.7f}" for name, (x, y, z) in sorted(REST_JOINTS_M.items())]
    assert hashlib.sha256("\n".join(rows).encode("ascii")).hexdigest() == (
        "7a389474f9d85305e35704c429e45101f108ad28d929a8fe32c99c4e5e2b9431"
    )


def test_all_77_rest_joints_match_rest_mesh_regions_and_symmetry():
    rig = load_body_rig()
    verts = rig.indexed_vertices()
    tri = rig.rest_vertices.astype(np.float64)
    centroids = tri.mean(axis=1)
    tree = cKDTree(centroids)
    atlas = json.loads((repo_root() / "web/inkmap/public/bodies/mhr-soma-v1.regions.json").read_bytes())
    codes, sites = np.asarray(atlas["faces"]), atlas["sites"]
    lo, hi = verts.min(axis=0), verts.max(axis=0)

    assert len(REST_JOINTS_M) == 77
    assert REST_JOINTS_M["Hips"] == (0.0, 0.0, 0.0)

    exterior_limits_m = {
        "HeadEnd": 0.005, "Jaw": 0.005, "LeftEye": 0.013, "RightEye": 0.013,
        "LeftToeEnd": 0.004, "RightToeEnd": 0.004,
        "LeftHandThumbEnd": 0.002, "RightHandThumbEnd": 0.002,
        "LeftHandMiddleEnd": 0.002, "RightHandMiddleEnd": 0.002,
        "LeftHandPinkyEnd": 0.002, "RightHandPinkyEnd": 0.002,
    }
    for name, coords in REST_JOINTS_M.items():
        p = np.asarray(coords, dtype=np.float64)
        assert p.shape == (3,) and np.isfinite(p).all()
        assert np.all((p >= lo) & (p <= hi)), f"{name} outside rest mesh AABB"
        dist, idx = tree.query(p)
        wn = _winding_number(p, tri)
        if name in exterior_limits_m:
            assert abs(wn) < 1e-5 and dist <= exterior_limits_m[name], f"{name}: wn={wn}, dist={dist}"
        else:
            assert abs(wn - 1.0) < 1e-5, f"{name} not strictly inside rest mesh (wn={wn})"
        want_sites, want_side = _expected_site(name)
        code = int(codes[idx])
        if want_sites is None:
            assert code < 0, f"{name} unexpectedly mapped to {sites[code // 4]}"
        else:
            assert code >= 0 and sites[code // 4] in want_sites and code % 4 == want_side, (
                f"{name} landed on {sites[code // 4] if code >= 0 else 'unmapped'}({code % 4})"
            )

    midline = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "HeadEnd"]
    assert all(abs(REST_JOINTS_M[n][0]) < 0.003 for n in (*midline, "Jaw"))
    assert np.all(np.diff([REST_JOINTS_M[n][2] for n in midline]) > 0.04)
    assert abs(hi[2] - REST_JOINTS_M["HeadEnd"][2]) < 0.005

    left_names = [n for n in REST_JOINTS_M if n.startswith("Left")]
    assert len(left_names) == 34
    for left in left_names:
        right = "Right" + left[4:]
        lp, rp = np.asarray(REST_JOINTS_M[left]), np.asarray(REST_JOINTS_M[right])
        assert lp[0] > 0.01 and rp[0] < -0.01
        assert np.linalg.norm(lp - np.array([-rp[0], rp[1], rp[2]])) < 0.004

    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        arm = [f"{side}{p}" for p in ("Shoulder", "Arm", "ForeArm", "Hand")]
        assert np.all(np.diff([sign * REST_JOINTS_M[n][0] for n in arm]) > 0.15)
        for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            chain = ("1", "2", "3", "End") if digit == "Thumb" else ("1", "2", "3", "4", "End")
            xs = [sign * REST_JOINTS_M[f"{side}Hand{digit}{k}"][0] for k in chain]
            assert xs[0] > sign * REST_JOINTS_M[f"{side}Hand"][0] and np.all(np.diff(xs) > 0.015)
        leg_z = [REST_JOINTS_M[f"{side}{p}"][2] for p in ("Leg", "Shin", "Foot")]
        assert np.all(np.diff(leg_z) < -0.35)
        foot_y = [REST_JOINTS_M[f"{side}{p}"][1] for p in ("Foot", "ToeBase", "ToeEnd")]
        assert np.all(np.diff(foot_y) < -0.05)


def v2_fixture():
    return json.loads((repo_root() / "scripts/tests/fixtures/body_pose_v2.json").read_bytes())


def test_posed_v2_envelope_preserves_start_roll_in_world_with_only_endpoints_visible():
    # The publisher contract fixture has a quarter turn about camera X followed
    # by a quarter turn about world Y, and an unrelated wrist rotation.
    sample = v2_fixture()
    surface = read_body_pose(sample)
    assert surface.roll_sources == {"LeftForeArm": "model-start"}
    assert len(surface.face_ids) > 400
    rest = load_body_rig().rest_vertices[surface.face_ids].astype(float)
    expected = rest[..., [1, 2, 0]] * [1, -1, -1] + [0, 0, 1]
    np.testing.assert_allclose(surface.triangles_m, expected, atol=1e-7)


@pytest.mark.parametrize("case", ["no rotation", "shaft reversed", "endpoint hidden", "coincident"])
def test_untrusted_v2_has_no_landmark_fallback(case):
    sample = v2_fixture()
    body = sample["payload"]
    names = body["joint_names"]
    start, end = [names.index(n) for n in ("LeftForeArm", "LeftHand")]
    if case == "no rotation":
        body["joint_rotations_camera_xyzw"][start] = None
    elif case == "shaft reversed":
        body["joints_m"][start], body["joints_m"][end] = body["joints_m"][end], body["joints_m"][start]
    elif case == "endpoint hidden":
        body["visible"][end] = False
    else:
        body["joints_m"][end] = body["joints_m"][start]
    surface = read_body_pose(sample)
    assert "LeftForeArm" in surface.unposed_segments
    assert not surface.roll_sources and not surface.face_ids.size


@pytest.mark.parametrize("key,value", [
    ("world_from_camera_xyzw", [0, 0, 0, 0]), ("joint_rotations_camera_xyzw", [None] * 76),
    ("joint_rotations_camera_xyzw", [[0, 0, 1, 1]] * 77),
])
def test_malformed_v2_rotations_refused(key, value):
    sample = v2_fixture()
    sample["payload"][key] = value
    with pytest.raises(ValueError):
        read_body_pose(sample)


def test_shortest_swing_stretches_only_the_observed_shaft_and_refuses_a_backward_shaft():
    start = np.array(REST_JOINTS_M["LeftForeArm"])
    shaft = np.array(REST_JOINTS_M["LeftHand"]) - start
    along = shaft / np.linalg.norm(shaft)
    normal = np.cross(along, [0, 0, 1])
    normal /= np.linalg.norm(normal)
    sample = message(FOREARM)
    assert read_body_pose(sample).roll_sources == {"LeftForeArm": "landmarks:LeftHandIndex2,LeftHandPinky2"}
    sample["schema"] = "tatbot.body-pose/2"
    body = sample["payload"]
    body.update(world_from_camera_xyzw=[0, 0, 0, 1], joint_rotations_camera_xyzw=[[0, 0, 0, 1]] * 77)
    end = body["joint_names"].index("LeftHand")
    swing = Rotation.from_rotvec(np.deg2rad(40) * normal)
    body["joints_m"][end] = start + 1.25 * swing.apply(shaft)
    surface = read_body_pose(sample)
    rest = load_body_rig().rest_vertices[surface.face_ids].astype(float) - start
    stretched = rest + .25 * (rest @ along)[..., None] * along
    np.testing.assert_allclose(surface.triangles_m, start + stretched @ swing.as_matrix().T, atol=1e-8)
    # Knuckles still supply a well-conditioned v1 witness, but v2 refuses this segment.
    for angle in (90, 114, 180):
        body["joints_m"][end] = start + Rotation.from_rotvec(np.deg2rad(angle) * normal).apply(shaft)
        assert "LeftForeArm" in read_body_pose(sample).unposed_segments

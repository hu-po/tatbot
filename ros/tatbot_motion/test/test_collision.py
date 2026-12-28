"""The xArm collision scene and its clearance checks."""
from __future__ import annotations

import json

import numpy as np
import pytest

coal = pytest.importorskip("coal")
from tatbot_description import arm_model, names, robot_description, tool_spec  # noqa: E402
from tatbot_motion import load_motion  # noqa: E402
from tatbot_motion.collision import Guard, Scene, _capsules  # noqa: E402

# world <- base (the D555's colour optical frame is the world), from its registration that evening
REGISTRATION = [[-0.879673, -0.475165, -0.019833, 0.310598], [-0.408991, 0.777131, -0.478325, -0.043666],
                [0.242696, -0.412658, -0.877959, 0.847485], [0.0, 0.0, 0.0, 1.0]]
LANDED = np.array(arm_model.for_arm("xarm").rest)


@pytest.fixture(scope="module")
def guard():
    return Guard.from_registrations(None, {"xarm": REGISTRATION}, load_motion(), {"xarm": LANDED})


def _way(a, b, n=200):
    return np.linspace(a, b, n)


def test_without_a_registration_nothing_is_checked(tmp_path):
    missing = {"arms": ["xarm"], "registration": {"xarm": str(tmp_path / "none.json")}}
    guard, text = Guard.from_stack(None, missing, load_motion())
    assert guard is None and "no arm registration" in text


@pytest.mark.parametrize("relative", [False, True], ids=["absolute", "beside-stack"])
def test_the_registered_arm_its_tool_and_both_wrist_cameras_are_in_the_scene(tmp_path, relative):
    path = tmp_path / "xarm.json"
    path.write_text(json.dumps({"world_from_arm_base": REGISTRATION}))
    stack = {"arms": ["xarm"], "config_path": str(tmp_path / "stack.yaml"),
             "registration": {"xarm": path.name if relative else str(path)}}
    guard, text = Guard.from_stack(None, stack, load_motion())
    assert guard.scene.arms == ["xarm"] and "kept off itself" in text
    bodies = {body.name.split("/")[1] for body in guard.scene.geom.geometryObjects}
    assert {"tool_0", "realsense1_link_0", "realsense2_link_0", "end_effector_0"} <= bodies
    assert not len(guard.scene.geom.collisionPairs)   # nothing across arms


def _max_profile_miss(profile, capsules, *, tip_z_m: float | None = None) -> float:
    point = coal.Sphere(0.0)
    request = coal.DistanceRequest()
    worst = -float("inf")
    for start, end in zip(profile, profile[1:], strict=False):
        if tip_z_m is not None:
            if start[0] > tip_z_m + 1e-9:
                continue
            if end[0] > tip_z_m + 1e-9:
                t = (tip_z_m - start[0]) / (end[0] - start[0])
                end = (tip_z_m, start[1] + t * (end[1] - start[1]))
        for z, radius in np.linspace(start, end, 9):
            for x, y in [(0, 0), (0, radius / 2), (radius, 0), (0, -radius)]:
                at = coal.Transform3s(np.eye(3), np.array([x, y, z]))
                gap = min(
                    (coal.distance(shape, pose, point, at, request, coal.DistanceResult())
                     for shape, pose in capsules),
                    default=float("inf"),
                )
                worst = max(worst, gap)
    return worst


def _axial_capsules(profile, tip_z_m: float | None = None):
    return [(coal.Capsule(radius, length), coal.Transform3s(np.eye(3), np.array([0.0, 0.0, centre])))
            for centre, length, radius in _capsules(profile, tip_z_m=tip_z_m)]


def test_a_profile_becomes_capsules_as_wide_as_each_segments_wider_end():
    """A step (two radii at one z) leaves no zero-length capsule, and both adjoining segments enclose it."""
    got = _capsules([(0.0, 0.01), (0.02, 0.005), (0.02, 0.004), (0.05, 0.001)])
    assert np.allclose(got, [(0.01, 0.02, 0.01), (0.035, 0.03, 0.005)])

    flared_step = [(0.0, 0.001), (0.02, 0.010), (0.02, 0.002), (0.05, 0.002)]
    assert _max_profile_miss(flared_step, _axial_capsules(flared_step)) <= 1e-9

    thin_flange = [(0.0, 0.002), (0.02, 0.002), (0.02005, 0.010), (0.02010, 0.002), (0.05, 0.002)]
    assert _max_profile_miss(thin_flange, _axial_capsules(thin_flange)) <= 1e-9


def test_tip_z_clamp_encloses_the_truncated_profile():
    """Clamping with tip_z_m between samples interpolates the tip end instead of dropping the final segment."""
    two_point = [(0.0, 0.016), (0.073, 0.001)]
    assert _max_profile_miss(two_point, _axial_capsules(two_point, tip_z_m=0.070), tip_z_m=0.070) <= 1e-9

    profile = tool_spec.load_tool("lutin-7rl").profile
    assert _max_profile_miss(profile, _axial_capsules(profile, tip_z_m=0.070932), tip_z_m=0.070932) <= 1e-9


@pytest.mark.parametrize("tool_id", tool_spec.list_tools())
def test_tool_capsules_enclose_the_fitted_profile_in_the_pen_frame(tool_id, monkeypatch):
    spec = tool_spec.load_tool(tool_id)
    profile = spec.profile
    touch = np.array([0.003, -0.002, profile[-1][0] - 0.002])
    # A shorter, off-axis touch makes the tool body's frame distinct from the bore face.
    fitted = {"xarm": {"tool_id": tool_id, "tip_frame": names.tool_mount_frame("xarm"),
                       "pen_tip_offset_x": float(touch[0]), "pen_tip_offset_y": float(touch[1]),
                       "pen_tip_offset_z": float(touch[2])}}
    monkeypatch.setattr(tool_spec, "read_workspace", lambda repo: fitted)
    scene = Scene.from_repo()
    mount = scene.model.frames[scene.model.getFrameId(names.tool_mount_frame("xarm"))].placement
    pen = scene.model.frames[scene.model.getFrameId("xarm/tattoo_pen")].placement
    mount_from_pen = mount.inverse() * pen
    expected = tool_spec.resolved_tool_geometry(spec, fitted, "xarm")
    assert np.allclose(mount_from_pen.translation, expected.body_origin_m, atol=1e-9)
    assert np.allclose(mount_from_pen.rotation[:, 2], touch / np.linalg.norm(touch), atol=1e-9)
    assert np.allclose(mount_from_pen.act(np.array([0.0, 0.0, profile[-1][0]])), touch, atol=1e-9)

    capsules = []
    for body in scene.geom.geometryObjects:
        if body.name.startswith("xarm/tool_"):
            pose = pen.inverse() * body.placement
            capsules.append((body.geometry, coal.Transform3s(pose.rotation, pose.translation)))

    assert len(capsules) == len(_capsules(profile))
    miss = _max_profile_miss(profile, capsules)
    assert miss <= 1e-9, f"{tool_id} is {miss * 1000:.4f} mm outside"


# Folded pose crossing the xArm's base, also exercised by the end-effector test below.
HIT = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.31, 0.0])
GOOD_VIEWS = [LANDED + np.array([.12, -.1, .0, .1, .0, -.1, .2])]


def test_one_pose_says_how_far_the_arm_stands_from_itself(guard):
    """Guard.self_gap: for a view to choose (tatbot_session inspect.aim), one arm's joints alone, m; negative inside."""
    assert guard.self_gap("xarm", HIT) < 0.0
    assert all(guard.self_gap("xarm", view) > 0.0 for view in GOOD_VIEWS)
    assert guard.refusal("xarm", _way(LANDED, HIT)) is not None
    assert all(guard.refusal("xarm", _way(LANDED, view)) is None for view in GOOD_VIEWS)
    assert guard.self_gap("xarm", LANDED) >= 0.0          # its own rest is no collision


def test_an_arms_bodies_are_measured_to_fixed_parts_its_tool_left_out(guard):
    """Scene.parts_clearance: the station's parts as spheres and posts in the world; a body's pad makes it larger;
    the tool's own approach is its halo's check. 2026-09-30: a gripper's pad hung over the roof tag's box."""
    import pinocchio as pin

    scene = guard.scene
    scene._q[scene._iq["xarm"]] = LANDED
    pin.updateGeometryPlacements(scene.model, scene.data, scene.geom, scene.gdata, scene._q)
    link = next(i for i, b in enumerate(scene.geom.geometryObjects) if b.name == "xarm/link4_0")
    tool = next(i for i, b in enumerate(scene.geom.geometryObjects) if b.name.startswith("xarm/tool_"))
    at = np.asarray(scene.gdata.oMg[link].translation)
    near = scene.parts_clearance("xarm", [LANDED], [("box", "sphere", at, 0.002)])
    assert near.body_b == "box" and near.distance_m < 0.01
    at_tool = np.asarray(scene.gdata.oMg[tool].translation)
    assert scene.parts_clearance("xarm", [LANDED], [("x", "sphere", at_tool, 0.001)]).body_a.split("/")[1][:4] != "tool"
    post = scene.parts_clearance("xarm", [LANDED], [("p", "post", at + [0, 0, 0.3], 0.01, 0.05, [0, 0, 1])])
    assert np.isfinite(post.distance_m)


def test_the_xarm_keeps_off_itself_its_end_effector_included():
    """The xArm (urdf/xarm7.urdf) in the same scene, with its fitted pen: clear of itself at rest; the pen and the
    hub's parts, checked against the arm below its wrist, found inside it when the wrist bends the pen back over the
    folded arm (the RGB62 56 mm into link 1)."""
    scene = Scene(robot_description(arms=("xarm",)), {"xarm": tool_spec.load_tool("lutin-3rl-bugpin").profile})
    names = {body.name for body in scene.geom.geometryObjects}
    assert {"xarm/end_effector_0", "xarm/tool_0"} <= names
    assert scene.self_clearance("xarm", np.array(arm_model.for_arm("xarm").rest)).distance_m > 0.1
    folded = scene.self_clearance("xarm", np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.31, 0.0]))
    assert folded.distance_m < -0.05 and folded.body_b == "xarm/tool_0", folded
    gaps, bodies = scene.self_gaps("xarm", np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.31, 0.0])), scene.geom.geometryObjects
    hub = min(gap for gap, (i, j) in zip(gaps, scene.self_pairs["xarm"], strict=True)
              if bodies[j].name.startswith("xarm/end_effector_"))
    assert hub < -0.05


def test_the_xarms_wrist_cameras_their_cables_and_the_hubs_parts_are_kept_off_the_arm_below_the_wrist():
    """urdf/xarm7.urdf gives the hub and each part on its ports, each camera's case and body and its cable a collision
    (scripts/gen_arm_urdf.py): they ride link 7, so the guard pairs them with the base and links 1 to 4, not the wrist
    they turn about. A pose that swings D405-1's case into the base, the core 74 mm clear of everything, is found and a
    way to it refused."""
    scene = Scene(robot_description(arms=("xarm",)), {"xarm": tool_spec.load_tool("lutin-3rl-bugpin").profile})
    names = {body.name.split("/")[1] for body in scene.geom.geometryObjects}
    carried = {f"realsense{n}_{part}" for n in (1, 2) for part in ("mount_d405_0", "link_0", "link_1")}
    carried |= {f"end_effector_{k}" for k in range(6)}   # the hub, both camera modules, the light module, its lamp and face
    assert carried <= names
    pairs = {tuple(sorted(scene.geom.geometryObjects[k].name.split("/")[1] for k in pair))
             for pair in scene.self_pairs["xarm"]}
    assert all(tuple(sorted((lower, body))) in pairs for body in carried for lower in ("base_link_0", "link4_0"))
    assert not any(tuple(sorted((wrist, body))) in pairs for body in carried
                   for wrist in ("link5_0", "link6_0", "link7_0"))
    rest = np.array(arm_model.for_arm("xarm").rest)
    assert scene.self_clearance("xarm", rest).distance_m > 0.1
    swung = np.array([-3.09, -0.42, -2.68, 0.31, 0.62, 1.35, -0.07])
    gap = scene.self_clearance("xarm", swung)
    assert gap.distance_m < -0.02 and gap.body_a == "xarm/base_link_0" and gap.body_b.startswith("xarm/realsense1_")
    core = [k for k, (i, j) in enumerate(scene.self_pairs["xarm"])
            if not {scene.geom.geometryObjects[i].name.split("/")[1], scene.geom.geometryObjects[j].name.split("/")[1]}
            & carried]
    assert scene.self_gaps("xarm", swung)[core].min() > 0.05
    why = Guard(scene, {"xarm": rest}).refusal("xarm", _way(rest, swung))
    assert why is not None and "realsense1_" in why and "base_link" in why, why


def test_the_tool_ports_module_rides_link_7_as_the_hubs_parts_do(marker_in_v8):
    """The fitted tool's module (its datasheet's `hub_module`, here the marker's V8) is in the scene with the tool:
    each part its own body on link 7, paired with the base and links 1 to 4 and not with the wrist it turns about."""
    scene = Scene(robot_description(arms=("xarm",)), {"xarm": tool_spec.load_tool("kasimir-felt-marker").profile})
    bodies = scene.geom.geometryObjects
    module = {k for k, body in enumerate(bodies) if body.name.startswith("xarm/hub_module_")}
    assert len(module) == 2   # the V8's frame and jaw
    partners = {bodies[j if i in module else i].name.split("/")[1]
                for i, j in scene.self_pairs["xarm"] if {i, j} & module}
    assert {"base_link_0", "link1_0", "link4_0"} <= partners
    assert not partners & {"link5_0", "link6_0", "link7_0"}

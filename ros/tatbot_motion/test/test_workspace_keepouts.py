"""The workspace's fixed keep-outs (the calibrated rig's obstacle spec) and the guard's check of each keep-out and
obstacle on its own. The arm as the rig stood on 2026-12-05: its registration, its stencil's page, its station fix,
and the joints of a recorded run that swung the arm past the overhead's light where it then stood. The keep-outs as
measured on 2026-12-08, the touchscreen and the pole's head among them from side photos, and the overhead camera with
its light on the boom that has held them since 2026-12-18, where the camera's registration puts it."""
from __future__ import annotations

import cartridge_fit
import numpy as np
import pytest
import yaml
from tatbot_description import arm_model, repo_root, tool_spec
from tatbot_motion import Kinematics, load_motion
from tatbot_motion.collision import (
    RIG_KEEPOUTS,
    SELF_SLACK_M,
    Guard,
    keepouts_spec,
    load_keepouts,
)

MARKER = "kasimir-felt-marker"
MARKER_TIP_M = (0.000957, -0.002242, 0.087247)   # its tip in the V8 as the contact-free sweep measured it, 2026-12-18


@pytest.fixture(scope="module", autouse=True)
def marker_in_v8():
    """The arm with the felt marker fitted in its V8 flexure on the hub's tool port, at its measured tip: the scene the
    clearances were measured in, whatever tool git's workspace seed names. The fit is a cartridge record, the ROS
    owner's own path, so the robot description renders the marker and its module."""
    section = tool_spec.parse_simple_yaml((repo_root() / tool_spec.WORKSPACE_RELPATH).read_text())["xarm"]
    record = cartridge_fit.fit(cartridge_fit.seeded(section, "xarm"), MARKER, MARKER_TIP_M, instance=None,
                               utc="2026-12-18T21:41:43Z")
    record["tips"][MARKER]["section"].pop("tool_fit")   # measured, not the datasheet's nominal
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cartridge_fit, "load", lambda repo, arm: record if arm == "xarm" else None)
        yield


RIG_SPEC = RIG_KEEPOUTS
# world (the D555's colour optical frame) <- xarm/base_link, the registration adopted 2026-12-04
WORLD_FROM_BASE = np.array([[0.676166, 0.293741, -0.675660, -0.327273], [0.428760, -0.902675, 0.036646, -0.165659],
                            [-0.599137, -0.314474, -0.736302, 0.815931], [0.0, 0.0, 0.0, 1.0]])
REST = np.array(arm_model.for_arm("xarm").rest)
# the recorded run's measured joints: over the stencil at its end (the elbow dropped, a far IK branch) and its first
# view of the page, which it reached from rest straight
DROPPED = np.array([2.557846, -1.667713, -1.897979, 1.319231, 1.391374, -1.259567, -0.976047])
FIRST_VIEW = np.array([2.699079, -1.235652, -2.135840, 1.286177, 1.752387, -0.963965, -0.990280])
MOVING = ("base_link", "tool", "tattoo_needle")   # the guard's skip: the bodies it checks against the keep-outs


@pytest.fixture(scope="module")
def kin():
    return Kinematics.from_repo(repo_root())


@pytest.fixture(scope="module")
def rig():
    """The rig's guard: the arm by its registration, the spec's keep-outs in its base."""
    guard = Guard.from_registrations(None, {"xarm": WORLD_FROM_BASE}, load_motion(), {"xarm": REST})
    arm, parts = load_keepouts(repo_root() / RIG_SPEC)
    guard._set("keepouts", parts, arm)
    return guard


def _straight(kin, a, b, step_rad=0.005):
    """A pen-up joint move's rows (every joint at once, as the executor's travel goes), fine enough for the guard."""
    n = int(np.ceil(np.max(np.abs(np.asarray(b) - np.asarray(a))) / step_rad)) + 1
    return np.linspace(a, b, max(n, 2))


@pytest.mark.parametrize("outbound", [False, True], ids=["return", "outbound"])
def test_clearance_on_recorded_swings(kin, rig, outbound):
    rows = _straight(kin, REST, FIRST_VIEW) if outbound else _straight(kin, DROPPED, REST)
    reason = rig.refusal("xarm", rows)
    gaps = [rig.pose_clearance_m("xarm", q) for q in rows[::40]]
    assert np.isfinite(gaps).all()
    if outbound:
        assert reason and "overhead/panel_back" in reason
        assert min(gaps) < 0
    else:
        assert reason is None


# --- each part on its own --------------------------------------------------------------------------------------


def _camera_case(kin, q):
    """D405-2's case (on the hub's -Y camera module) at joints q, in the world."""
    return (WORLD_FROM_BASE @ kin.frame(q, "xarm/realsense2_mount_d405"))[:3, 3]


def _sphere_at_depth(kin, guard, q, name, depth_m, radius=0.040, away=None):
    """A sphere of `radius` placed beside the arm at joints q so its nearest body stands `depth_m` inside it: its
    centre moved out from D405-2's case along `away` (world; None: the base's -x) until the gap reads
    -depth_m."""
    centre = _camera_case(kin, q)
    away = WORLD_FROM_BASE[:3, :3] @ np.array([-1.0, 0.0, 0.0]) if away is None else away / np.linalg.norm(away)
    lo, hi = 0.0, 0.3
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        gap = guard.scene.parts_clearance("xarm", [q], [(name, "sphere", centre + mid * away, radius)],
                                          skip=MOVING).distance_m
        lo, hi = (mid, hi) if gap < -depth_m else (lo, mid)
    return (name, "sphere", centre + lo * away, radius)


def _slab(name, top_z):
    """The table as a 2 m slab 0.1 m thick about the base with its top at `top_z` in the base, in the world."""
    lo, hi = np.array([-1.0, -1.0, top_z - 0.1]), np.array([1.0, 1.0, top_z])
    return name, "box", (WORLD_FROM_BASE @ np.append((lo + hi) / 2, 1.0))[:3], tuple(hi - lo), WORLD_FROM_BASE[:3, :3]


@pytest.fixture(scope="module")
def bare():
    return Guard.from_registrations(None, {"xarm": WORLD_FROM_BASE}, load_motion(), {"xarm": REST})


@pytest.mark.parametrize("page_z", [0.050, 0.100])
def test_a_table_through_the_base_does_not_hide_another_part(kin, bare, page_z):
    """A table slab 30 mm under a raised page cuts through the arm's base, which is bolted where it is: it stands
    in no obstacle check. D405-2's case driven 17.4 mm into another part is refused."""
    q = REST + np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    post = _sphere_at_depth(kin, bare, q, "post", 0.0174)
    table = _slab("table", page_z - 0.030)
    base_in_table = bare.scene.parts_clearance("xarm", [REST], [table], skip=("tool", "tattoo_needle"))
    assert base_in_table.distance_m < 0 and base_in_table.body_a == "xarm/base_link_0"   # the old masking start
    bare._set("obstacles", [table, post])
    try:
        way = _straight(kin, REST, q)
        why = bare.refusal("xarm", way)
        assert why is not None and "-17 mm from post" in why
        assert bare.refusal("xarm", way[::-1]) is None   # and back out of it
    finally:
        bare._set("obstacles", [])


def test_starting_inside_one_part_does_not_excuse_another(kin, bare):
    """The arm starts 30 mm inside one part and the way takes D405-2's case 17 mm into a second: refused
    (the nearest start no longer sets every part's bar). Leaving the first part alone is not refused."""
    q = REST + np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    second = _sphere_at_depth(kin, bare, q, "second", 0.0174)
    first = _sphere_at_depth(kin, bare, REST, "first", 0.030, radius=0.030, away=_camera_case(kin, REST) - _camera_case(kin, q))
    start = bare.scene.parts_clearance("xarm", [REST], [first, second], skip=MOVING)
    end = bare.scene.parts_clearance("xarm", [q], [second], skip=MOVING)
    assert start.body_b == "first" and end.distance_m > start.distance_m - SELF_SLACK_M   # one bar would pass it
    bare._set("obstacles", [first, second])
    try:
        way = _straight(kin, REST, q)
        why = bare.refusal("xarm", way)
        assert why is not None and "from second" in why
        bare._set("obstacles", [first])
        assert bare.refusal("xarm", way) is None
    finally:
        bare._set("obstacles", [])


# --- frames and wiring -----------------------------------------------------------------------------------------


def test_keepouts_given_in_the_base_stand_where_the_arm_does_in_any_world(kin, rig):
    """The same spec under the identity registration and the rig's: every part's clearance along a way is the same,
    so a base-frame obstacle (the head dome's, the spec's) never lands beside the arm in the camera's frame."""
    identity = Guard.from_registrations(None, {"xarm": np.eye(4)}, load_motion(), {"xarm": REST})
    arm, parts = load_keepouts(repo_root() / RIG_SPEC)
    identity._set("keepouts", parts, arm)
    for q in _straight(kin, DROPPED, REST)[::20]:
        assert abs(rig.pose_clearance_m("xarm", q) - identity.pose_clearance_m("xarm", q)) < 1e-6


@pytest.fixture
def placed(tmp_path, monkeypatch):
    """A stack that drives and registers the xArm, as the rig's: its hardware and keepouts are each test's."""
    monkeypatch.setenv("HOME", str(tmp_path))
    registration = tmp_path / "xarm.json"
    registration.write_bytes((repo_root() / "config/sim2/overhead-registration-stepped-rig.json").read_bytes())
    return {"arms": ["xarm"], "registration": {"xarm": str(registration)}}


def test_a_real_stack_keeps_the_rigs_keepouts_without_naming_them(placed):
    guard, text = Guard.from_stack(None, {**placed, "hardware": "real"}, load_motion())
    _, parts = load_keepouts(RIG_KEEPOUTS)
    assert f"{len(parts)} workspace keep-outs (rig-scene-obstacles.yaml)" in text and "overhead/hero_clamp" in {p[0] for p in parts}
    table = next(part for part in parts if part[0] == "lower_table_top")
    assert table[3] == pytest.approx((0.768, 0.477, 0.022))   # as measured: the guard's 10 mm is the only margin


# A wristcam way's measured joints from its last 3 s (2026-12-18): j1 swung 67 deg with the wrist low by the arm's base,
# and D405-1's case, 11 mm from the desk clamp in the model, met it (the controller's collision trip).
CLAMP_WAY = np.array([
    (-0.0259, 0.3922, -0.2005, 0.2559, 0.1971, -0.1982, 0.1478),
    (-0.2200, 0.3764, -0.0651, 0.2405, 0.1802, -0.2280, 0.2827),
    (-0.4134, 0.3748, 0.0659, 0.2220, 0.1433, -0.2703, 0.4336),
    (-0.5766, 0.3861, 0.1694, 0.2021, 0.0972, -0.3216, 0.5883),
    (-0.6981, 0.4032, 0.2393, 0.1830, 0.0531, -0.3758, 0.7307),
    (-0.7757, 0.4194, 0.2784, 0.1666, 0.0183, -0.4245, 0.8485),
    (-0.8190, 0.4293, 0.2962, 0.1540, -0.0079, -0.4598, 0.9345),
    (-0.8387, 0.4308, 0.3006, 0.1452, -0.0284, -0.4788, 0.9915),
    (-0.8436, 0.4232, 0.2973, 0.1393, -0.0458, -0.4822, 1.0239),
    (-0.8404, 0.4124, 0.2905, 0.1348, -0.0598, -0.4779, 1.0398),
    (-0.8211, 0.4125, 0.2804, 0.1122, -0.0607, -0.5036, 1.0500),
    (-0.7904, 0.4184, 0.2671, 0.0784, -0.0558, -0.5472, 1.0627),
])


def test_the_way_that_met_the_desk_clamp_passes_measured_and_is_refused_inflated(placed):
    """The executor's guard keeps 10 mm off the keep-outs as measured, and passed this way; a calibration's ways, which
    cross by the arm's base with its wrist cameras where CAD puts them, keep each keep-out's margin as well."""
    measured, _ = Guard.from_stack(None, {**placed, "hardware": "real"}, load_motion())
    assert measured.refusal("xarm", CLAMP_WAY) is None
    inflated, _ = Guard.from_stack(None, {**placed, "hardware": "real"}, load_motion(), inflate=True)
    why = inflated.refusal("xarm", CLAMP_WAY)
    assert why is not None and "desk_clamp_neg_y" in why and "realsense1" in why


@pytest.mark.parametrize("hardware", ["real", "mock"])
def test_a_named_spec_that_does_not_load_stops_the_stack(placed, tmp_path, hardware):
    with pytest.raises(FileNotFoundError):
        Guard.from_stack(None, {**placed, "hardware": hardware, "keepouts": str(tmp_path / "none.yaml")}, load_motion())
    wrong = tmp_path / "wrong.yaml"
    wrong.write_text("schema: tatbot.something-else/1\nframe: xarm/base_link\nobstacles: []\n")
    with pytest.raises(ValueError, match="not a tatbot.sim-scene-obstacles/1"):
        Guard.from_stack(None, {**placed, "hardware": hardware, "keepouts": str(wrong)}, load_motion())


def test_the_shipped_stack_yaml_keeps_the_rigs_keepouts_only_on_real_hardware():
    """stack.yaml names no keepouts of its own (sim2 reads it, and its scenes are not the rig's): its own hardware
    (mock) keeps none, and `tatbot ros up --hardware real` (stack.launch.py's override) keeps those of the room the
    rig stands in (on_rig), or the calibrated rig's where it names none."""
    stack = yaml.safe_load((repo_root() / "ros/tatbot_bringup/config/stack.yaml").read_text())
    assert "keepouts" not in stack and stack["hardware"] == "mock"
    assert keepouts_spec(stack) is None
    assert keepouts_spec({**stack, "hardware": "real"}) == stack["on_rig"]["keepouts"] != RIG_KEEPOUTS
    assert keepouts_spec({**stack, "hardware": "real", "on_rig": {}}) == RIG_KEEPOUTS
    assert keepouts_spec({**stack, "hardware": "real", "on_rig": {"keepouts": None}}) is None
    assert load_keepouts(stack["on_rig"]["keepouts"], repo=repo_root())[0] == "xarm"
    assert all(keepouts_spec({**stack, "hardware": hw}) is None for hw in ("mock", "fake", "sim"))


def _spec(tmp_path, rows, frame="xarm/base_link"):
    """A keep-out spec of `rows` (YAML flow mappings) in `frame`."""
    path = tmp_path / "spec.yaml"
    path.write_text(f"schema: tatbot.sim-scene-obstacles/1\nframe: {frame}\nobstacles:\n"
                    + "".join(f"  - {row}\n" for row in rows))
    return path


BOX = "{{id: {id}, kind: box, center_m: [0.3, 0.0, -0.2], rpy_rad: [0, 0, 0], size_m: {size}, safety_margin_m: {m}}}"
POST = "{{id: post, kind: cylinder, center_m: [0.7, 0.0, 0.0], rpy_rad: [0, 0, 0], radius_m: {r}, height_m: {h}}}"


@pytest.mark.parametrize("row, key", [
    (BOX.format(id="flat", size="[0.5, 0.0, 0.02]", m=0.01), "size_m"),
    (BOX.format(id="shrunk", size="[0.5, 0.4, 0.02]", m=-0.01), "safety_margin_m"),
    (POST.format(r=0.02, h=".nan"), "height_m"),
])
def test_a_dimension_or_margin_that_is_no_number_for_it_is_refused(tmp_path, row, key):
    """Measured or inflated, a spec with a size, radius or height not positive and finite, or a margin negative or
    not finite, does not load: a zero or negative size would hide a part and NaN would hide the whole check."""
    for inflate in (False, True):
        with pytest.raises(ValueError, match=key):
            load_keepouts(_spec(tmp_path, [row]), inflate=inflate)


@pytest.mark.parametrize("change", [
    {"boom_clamp_offset_m": float("nan")}, {"overhead_uncertainty_m": {"head": -0.001}}, {"obstacles": []},
])
def test_invalid_boom_scene_cannot_silently_drop_the_guard(change):
    from tatbot_contracts import overhead

    repo = repo_root()
    with pytest.raises(ValueError, match="boom|uncertainty"):
        overhead.resolve_scene(repo, {**overhead.read_scene(repo), **change})


def test_a_part_that_does_not_compile_leaves_the_last_good_ones(kin, bare):
    end = REST + np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    centre = _camera_case(kin, end)
    bare._set("station", [("fixture", "sphere", centre, 0.04)])
    try:
        for invalid in [("box", centre, (0.1, 0.1)), ("sphere", centre, np.nan), ("post", centre, 0.1, 1, np.zeros(3))]:
            with pytest.raises(ValueError):
                bare._set("station", [("broken", *invalid)])
            assert "from fixture" in bare.refusal("xarm", [REST, end])
    finally:
        bare._set("station", [])

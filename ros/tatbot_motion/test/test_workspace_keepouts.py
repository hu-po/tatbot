"""The workspace's fixed keep-outs (the calibrated rig's obstacle spec) and the guard's check of each keep-out and
obstacle on its own. The arm as the rig stood on 2026-12-05: its registration, its stencil's page, its station fix,
and the joints of a recorded run that swung the arm past the overhead's light where it then stood. The keep-outs as
measured on 2026-12-08, the touchscreen and the pole's head among them from side photos, and the overhead camera with
its light on the boom that has held them since 2026-12-18, where the camera's registration puts it."""
from __future__ import annotations

import numpy as np
import pytest
import yaml

coal = pytest.importorskip("coal")
from tatbot_description import arm_model, repo_root  # noqa: E402
from tatbot_description.transforms import rpy_matrix  # noqa: E402
from tatbot_motion import Kinematics, load_motion, plan_travel, station  # noqa: E402
from tatbot_motion.collision import (  # noqa: E402
    RIG_KEEPOUTS,
    SELF_SLACK_M,
    Guard,
    keepouts_spec,
    load_keepouts,
)

pytestmark = pytest.mark.usefixtures("marker_in_v8", "use_capped_palette")   # V8 marker; 17-cap v9 dips

RIG_SPEC = RIG_KEEPOUTS
# world (the D555's colour optical frame) <- xarm/base_link, the registration adopted 2026-12-04
WORLD_FROM_BASE = np.array([[0.676166, 0.293741, -0.675660, -0.327273], [0.428760, -0.902675, 0.036646, -0.165659],
                            [-0.599137, -0.314474, -0.736302, 0.815931], [0.0, 0.0, 0.0, 1.0]])
REST = np.array(arm_model.for_arm("xarm").rest)
POSTURE = np.array(arm_model.for_arm("xarm").posture.target)   # the model's upright drawing posture, the pen down
# the recorded run's measured joints: over the stencil at its end (the elbow dropped, a far IK branch) and its first
# view of the page, which it reached from rest straight
DROPPED = np.array([2.557846, -1.667713, -1.897979, 1.319231, 1.391374, -1.259567, -0.976047])
FIRST_VIEW = np.array([2.699079, -1.235652, -2.135840, 1.286177, 1.752387, -0.963965, -0.990280])
# the station fix in the base: the palette's pose, the rinse holder's foot
PALETTE = rpy_matrix([0.437172, -0.202965, -0.195669], [0.0, 0.0, np.arctan2(-0.155813, -0.987787)])
RINSE = np.array([0.491239, -0.094531, -0.207158])
MOVING = ("base_link", "tool", "tattoo_needle")   # the guard's skip: the bodies it checks against the keep-outs


@pytest.fixture(scope="module")
def kin():
    return Kinematics.from_repo(repo_root())


@pytest.fixture(scope="module")
def rig():
    """The rig's guard: the arm by its registration, the spec's keep-outs in its base."""
    guard = Guard.from_registrations(None, {"xarm": WORLD_FROM_BASE}, load_motion(), {"xarm": REST})
    arm, parts = load_keepouts(repo_root() / RIG_SPEC)
    guard.set_keepouts(parts, arm)
    return guard


def _straight(kin, a, b, step_rad=0.005):
    """A pen-up joint move's rows (every joint at once, as the executor's travel goes), fine enough for the guard."""
    n = int(np.ceil(np.max(np.abs(np.asarray(b) - np.asarray(a))) / step_rad)) + 1
    return np.linspace(a, b, max(n, 2))


def _tucked(kin, a, b, share=0.5):
    """The tucked way between two postures: fold the pitch joints to `share` of rest's, roll the others over, unfold
    (the follow-up's transit, built here only to show the keep-outs pass it)."""
    pitch = [1, 3, 5]
    fold_a, fold_b = np.array(a, float), np.array(b, float)
    fold_a[pitch] = share * REST[pitch]
    fold_b[pitch] = share * REST[pitch]
    return np.vstack([_straight(kin, a, fold_a), _straight(kin, fold_a, fold_b), _straight(kin, fold_b, b)])


def _overhead_camera():
    """The overhead camera's optical centre in the base, where the spec states its registration puts it."""
    return np.array(yaml.safe_load((repo_root() / RIG_SPEC).read_text())["overhead_camera_m"], float)


def pen_toward_the_overhead(kin, distance_m):
    """Joints with the pen down as at the drawing posture (POSTURE), moved `distance_m` straight toward the overhead
    camera."""
    pose = kin.fk(POSTURE)
    toward = _overhead_camera() - pose[:3, 3]
    pose[:3, 3] += distance_m * toward / np.linalg.norm(toward)
    return kin.solve(pose, POSTURE)


def test_the_spec_loads_as_the_rigs_parts_in_the_arms_base():
    arm, parts = load_keepouts(repo_root() / RIG_SPEC)
    assert arm == "xarm"
    assert {"overhead/hero_elbow", "overhead/d555_body", "overhead/panel_back"} <= {p[0] for p in parts}
    named = {part[0]: part for part in parts}
    mast = named["camera_pole_mast"]
    assert mast[1] == "post" and mast[2] == pytest.approx([0.705, -0.049, -0.1275 + 0.4725])   # its top, under the head
    assert mast[3] == pytest.approx(0.016) and mast[4] == pytest.approx(0.945)
    assert "light_panel" not in named and "light_gooseneck" not in named   # the light went onto the boom
    housing = named["d555_housing"]   # the camera, the light on its head and the boom behind it
    assert housing[1] == "box" and housing[2] == pytest.approx([0.5326, 0.2127, 0.4564])
    assert housing[3] == (0.3, 0.22, 0.19)
    camera = housing[4].T @ (_overhead_camera() - housing[2])   # the registered camera, in the housing's axes
    assert np.all(np.abs(camera) < np.array(housing[3]) / 2)
    screen = named["touchscreen"]   # beside the pole, from under the table's top to 0.22 m over the base
    assert screen[2] == pytest.approx([0.706, -0.204, 0.032]) and screen[3] == (0.16, 0.06, 0.37)
    grown = {part[0]: part for part in load_keepouts(repo_root() / RIG_SPEC, inflate=True)[1]}
    assert grown["d555_housing"][3] == pytest.approx((0.35, 0.27, 0.24))   # 25 mm each side
    assert grown["camera_pole_mast"][3] == pytest.approx(0.016 + 0.025)


def test_a_boom_holds_the_overhead_so_no_post_stands_under_it():
    """A boom holds the rig's overhead (the spec's overhead_mount): station.overhead_posts stands no post under it."""
    assert station.overhead_mount() == "boom"
    assert station.overhead_posts(_overhead_camera()) == []


def test_a_spec_in_another_frame_or_schema_is_refused(tmp_path):
    spec = tmp_path / "spec.yaml"
    spec.write_text("schema: tatbot.sim-scene-obstacles/1\nframe: world\nobstacles: []\n")
    with pytest.raises(ValueError, match="base_link"):
        load_keepouts(spec)
    spec.write_text("schema: other/1\nframe: xarm/base_link\n")
    with pytest.raises(ValueError, match="obstacle spec"):
        load_keepouts(spec)


def test_the_light_extends_past_the_old_housing_envelope(kin, rig):
    """The recorded outbound swing clears the old housing but enters the light's placement allowance."""
    back, out = _straight(kin, DROPPED, REST), _straight(kin, REST, FIRST_VIEW)
    assert rig.refusal("xarm", back) is None
    assert "overhead/panel_back" in rig.refusal("xarm", out)
    with rig._lock:
        housing = [part for part in rig._keepouts if part[0] == "d555_housing"]
        assert rig.scene.parts_clearance("xarm", out, housing, skip=MOVING).distance_m == pytest.approx(0.052, abs=0.001)
        assert rig.scene.parts_clearance("xarm", back, housing, skip=MOVING).distance_m == pytest.approx(0.087, abs=0.001)
        gap = rig.scene.parts_clearance("xarm", out, rig._keepouts, skip=MOVING)
        assert gap.distance_m == pytest.approx(-0.007, abs=0.001)
    why = rig.refusal("xarm", _straight(kin, REST, pen_toward_the_overhead(kin, 0.080)))
    assert why is not None and "overhead/panel_back" in why


def test_the_same_swings_tucked_pass(kin, rig):
    assert rig.refusal("xarm", _tucked(kin, DROPPED, REST)) is None
    assert rig.refusal("xarm", _tucked(kin, REST, FIRST_VIEW)) is None
    with rig._lock:
        gap = rig.scene.parts_clearance("xarm", _tucked(kin, DROPPED, REST), rig._keepouts, skip=MOVING)
    assert gap.distance_m > 0.05


def test_every_cap_of_the_rigs_palette_dips_at_the_rigs_heading(kin, rig):
    """From 60 mm over each cap's rim down to it, the tool square to the table at the heading the rig's dips last
    went at (+45 deg): no keep-out refuses it."""
    repo = repo_root()
    rims = station.inkcap_rims(*station.palette_files(repo, "merged_palette_v9"), base_from_palette=PALETTE)
    from tatbot_motion.dip import read_cap

    motion = load_motion()
    for name, *_ in rims:
        cap = read_cap(repo, name, PALETTE)
        rim = rpy_matrix(cap.base_from_cap[:3, 3] + cap.axis * cap.rim_m, [np.pi, 0.0, np.radians(45.0)])
        over = rim.copy()
        over[:3, 3] += 0.060 * cap.axis
        hover = rim.copy()
        hover[:3, 3] += 0.008 * cap.axis
        q_over = kin.solve(over, REST)
        q_hover = kin.solve(hover, q_over)
        down = np.vstack([_straight(kin, q_over, q_hover), plan_travel(q_seed=q_hover, base_from_tcp=rim, kin=kin,
                                                                       motion=motion).q])
        assert np.linalg.norm(kin.fk(down[-1])[:3, 3] - rim[:3, 3]) < 1e-3, name
        assert rig.refusal("xarm", down) is None, name


def _rinse_dip(kin, heading_deg):
    """The pen from 60 mm over the rinse holder's cup down to 30 mm over its foot at a heading: the rows."""
    down = rpy_matrix(RINSE + [0.0, 0.0, 0.030], [np.pi, 0.0, np.radians(heading_deg)])
    over = down.copy()
    over[2, 3] += 0.060
    high = rpy_matrix(RINSE + [0.0, 0.0, 0.150], [np.pi, 0.0, np.radians(heading_deg)])
    q_over = kin.solve(over, kin.solve(high, REST))
    return _straight(kin, q_over, kin.solve(down, q_over))


def test_the_rinse_dip_passes_between_the_pole_and_the_touchscreen_at_minus_45(kin, rig):
    """The rinse stands between the camera pole and the touchscreen. The dual-D405 bracket's camera passed 23 mm from
    the touchscreen at -45 deg and came 6 mm from it at the -15 deg the rig's earlier dips went at, under the guard's
    10. The hub's parts stand nearer the tool and keep 52 mm or more off every keep-out at every heading from -75 to 0
    deg: the dip passes at each."""
    for heading in (-75.0, -60.0, -45.0, -30.0, -15.0, 0.0):
        assert rig.refusal("xarm", _rinse_dip(kin, heading)) is None, heading


def _flank_approach(kin, page_z, tilt_deg, flank_m=-0.055, page_y=0.105):
    """From 30 mm down to 5 mm over a page point 55 mm down the slope of a page tilted about the base's x axis (the
    tool along the page's normal), the page's centre at (0.416, page_y): the rows."""
    from tatbot_session.geometry import tool_down_pose

    page = np.eye(4)
    page[:3, :3] = rpy_matrix([0.0, 0.0, 0.0], [np.radians(tilt_deg), 0.0, 0.0])[:3, :3]
    page[:3, 3] = [0.416, page_y, page_z]
    tcp = kin.fk(DROPPED)
    q0 = kin.solve(tool_down_pose(page, [0.0, flank_m], 0.030, tcp), DROPPED)
    return _straight(kin, q0, kin.solve(tool_down_pose(page, [0.0, flank_m], 0.005, tcp), q0))


@pytest.mark.parametrize("tilt_deg", [20.0, 30.0])
@pytest.mark.parametrize("flank_m", [-0.055, 0.055], ids=["low", "high"])
def test_a_tilted_page_on_a_raised_rest_is_approached_at_both_flanks(kin, rig, tilt_deg, flank_m):
    """A page tilted 20 or 30 deg 87 mm over the table (a forearm on a rest): nothing under it but the calibrated
    table, so neither flank's approach is refused."""
    assert rig.refusal("xarm", _flank_approach(kin, -0.120, tilt_deg, flank_m)) is None


def test_a_tilted_page_down_on_the_table_is_refused_by_the_table_itself(kin, rig):
    """The same 30 deg page at the stencil's height: 5 mm over its low flank the dual-D405 bracket's camera would
    stand in the table. The marker's V8 holder, the hub's lowest part with the marker at its measured tip, keeps 32 mm
    over the table there and 12 mm over the extrusion rail along it, so the approach passes. Tilted 40 deg and 40 mm
    further from the rail, its low flank 2 mm over the table, the page would bring the holder within 9 mm of the
    table. The table refuses it: the real one, wherever the page is, not a box under the page."""
    assert rig.refusal("xarm", _flank_approach(kin, -0.170, 30.0)) is None
    why = rig.refusal("xarm", _flank_approach(kin, -0.170, 40.0, page_y=0.145))
    assert why is not None and "hub_module_0 9 mm from lower_table_top" in why


# --- each part on its own --------------------------------------------------------------------------------------


def _camera_case(guard, q):
    """The centre of D405-2's case (on the hub's -Y camera module) at joints q, in the world."""
    scene = guard.scene
    scene._q[scene._iq["xarm"]] = q
    scene._pin.updateGeometryPlacements(scene.model, scene.data, scene.geom, scene.gdata, scene._q)
    body = next(i for i, b in enumerate(scene.geom.geometryObjects) if b.name == "xarm/realsense2_mount_d405_0")
    return np.array(scene.gdata.oMg[body].translation)


def _sphere_at_depth(guard, q, name, depth_m, radius=0.040, away=None):
    """A sphere of `radius` placed beside the arm at joints q so its nearest body stands `depth_m` inside it: its
    centre moved out from D405-2's case's centre along `away` (world; None: the base's -x) until the gap reads
    -depth_m."""
    centre = _camera_case(guard, q)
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
    post = _sphere_at_depth(bare, q, "post", 0.0174)
    table = _slab("table", page_z - 0.030)
    with bare._lock:
        base_in_table = bare.scene.parts_clearance("xarm", [REST], [table], skip=("tool", "tattoo_needle"))
    assert base_in_table.distance_m < 0 and base_in_table.body_a == "xarm/base_link_0"   # the old masking start
    bare.set_obstacles([table, post])
    try:
        way = _straight(kin, REST, q)
        why = bare.refusal("xarm", way)
        assert why is not None and "-17 mm from post" in why
        assert bare.refusal("xarm", way[::-1]) is None   # and back out of it
    finally:
        bare.set_obstacles([])


def test_starting_inside_one_part_does_not_excuse_another(kin, bare):
    """The arm starts 30 mm inside one part and the way takes D405-2's case 17 mm into a second: refused
    (the nearest start no longer sets every part's bar). Leaving the first part alone is not refused."""
    q = REST + np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    second = _sphere_at_depth(bare, q, "second", 0.0174)
    first = _sphere_at_depth(bare, REST, "first", 0.030, radius=0.030, away=_camera_case(bare, REST) - _camera_case(bare, q))
    with bare._lock:
        start = bare.scene.parts_clearance("xarm", [REST], [first, second], skip=MOVING)
        end = bare.scene.parts_clearance("xarm", [q], [second], skip=MOVING)
    assert start.body_b == "first" and end.distance_m > start.distance_m - SELF_SLACK_M   # one bar would pass it
    bare.set_obstacles([first, second])
    try:
        way = _straight(kin, REST, q)
        why = bare.refusal("xarm", way)
        assert why is not None and "from second" in why
        bare.set_obstacles([first])
        assert bare.refusal("xarm", way) is None
    finally:
        bare.set_obstacles([])


def test_per_part_clearances_match_every_pair_measured(kin, rig):
    """The bounding-sphere shortcut skips only pairs that cannot be nearer: each part's answer is every pair's."""
    rng = np.random.default_rng(7)
    rows = np.vstack([_straight(kin, DROPPED, REST)[::40], REST + rng.normal(0.0, 0.4, size=(6, 7))])
    scene = rig.scene
    with rig._lock:
        parts = list(rig._keepouts)
        fast = scene.parts_clearances("xarm", rows, parts, skip=MOVING, max_step_rad=0.0)
        from tatbot_motion.collision import _coal_shape

        shapes = [_coal_shape(part) for part in parts]
        brute = {name: np.inf for name, *_ in shapes}
        bodies = [i for i, b in enumerate(scene.geom.geometryObjects)
                  if b.name.startswith("xarm/") and not b.name.split("/")[1].startswith(MOVING)]
        for row in rows:
            scene._q[scene._iq["xarm"]] = row
            scene._pin.updateGeometryPlacements(scene.model, scene.data, scene.geom, scene.gdata, scene._q)
            for i in bodies:
                at = coal.Transform3s(scene.gdata.oMg[i].rotation, scene.gdata.oMg[i].translation)
                for name, shape, where in shapes:
                    d = coal.distance(scene.geom.geometryObjects[i].geometry, at, shape, where,
                                      coal.DistanceRequest(), coal.DistanceResult())
                    brute[name] = min(brute[name], float(d))
    assert set(fast) == set(brute)
    assert max(abs(fast[name].distance_m - brute[name]) for name in brute) == 0.0


# --- frames and wiring -----------------------------------------------------------------------------------------


def test_keepouts_given_in_the_base_stand_where_the_arm_does_in_any_world(kin, rig):
    """The same spec under the identity registration and the rig's: every part's clearance along a way is the same,
    so a base-frame obstacle (the head dome's, the spec's) never lands beside the arm in the camera's frame."""
    identity = Guard.from_registrations(None, {"xarm": np.eye(4)}, load_motion(), {"xarm": REST})
    arm, parts = load_keepouts(repo_root() / RIG_SPEC)
    identity.set_keepouts(parts, arm)
    way = _straight(kin, DROPPED, REST)[::20]
    with rig._lock, identity._lock:
        a = rig.scene.parts_clearances("xarm", way, rig._keepouts, skip=MOVING)
        b = identity.scene.parts_clearances("xarm", way, identity._keepouts, skip=MOVING)
    assert max(abs(a[name].distance_m - b[name].distance_m) for name in a) < 1e-6


def test_obstacles_and_keepouts_are_set_apart(rig):
    keep = list(rig._keepouts)
    rig.set_obstacles([("head_dome", "ellipsoid", [0.4, 0.1, -0.05], (0.075, 0.095, 0.075))])
    try:
        assert rig._keepouts == keep and len(rig._obstacles) == 1
    finally:
        rig.set_obstacles([])
    assert rig._keepouts == keep


@pytest.fixture
def placed(tmp_path, monkeypatch):
    """A stack that drives and registers the xArm, as the rig's: its hardware and keepouts are each test's."""
    monkeypatch.setenv("HOME", str(tmp_path))
    registration = tmp_path / "xarm.json"
    registration.write_bytes((repo_root() / "config/sim2/overhead-registration-stepped-rig.json").read_bytes())
    return {"arms": ["xarm"], "registration": {"xarm": str(registration)}}


@pytest.mark.parametrize("hardware", ["mock", "fake", "sim", None])
def test_a_stack_not_on_real_hardware_has_no_keepouts_unless_it_names_them(placed, hardware):
    """mock, fake and sim (a sim2 stack, whose scenes are not the rig's) keep no rig parts by default."""
    stack = {**placed, **({} if hardware is None else {"hardware": hardware})}
    guard, text = Guard.from_stack(None, stack, load_motion())
    assert guard._keepouts == [] and "keep-outs" not in text
    guard, text = Guard.from_stack(None, {**stack, "keepouts": RIG_SPEC}, load_motion())
    assert "overhead/hero_clamp" in {p[0] for p in guard._keepouts} and "workspace keep-outs (rig-scene-obstacles.yaml)" in text


def test_a_real_stack_keeps_the_rigs_keepouts_without_naming_them(placed):
    guard, text = Guard.from_stack(None, {**placed, "hardware": "real"}, load_motion())
    assert "overhead/hero_clamp" in {p[0] for p in guard._keepouts} and "workspace keep-outs (rig-scene-obstacles.yaml)" in text
    table = next(part for part in guard._keepouts if part[0] == "lower_table_top")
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


def test_an_inflated_guard_grows_each_keepout_by_its_safety_margin(placed):
    guard, text = Guard.from_stack(None, {**placed, "hardware": "real"}, load_motion(), inflate=True)
    assert "overhead/hero_clamp" in {p[0] for p in guard._keepouts} and "each grown by its safety margin" in text
    table = next(part for part in guard._keepouts if part[0] == "lower_table_top")
    assert table[3] == pytest.approx((0.798, 0.507, 0.052))   # 15 mm a side


def test_the_way_that_met_the_desk_clamp_passes_measured_and_is_refused_inflated(placed):
    """The executor's guard keeps 10 mm off the keep-outs as measured, and passed this way; a calibration's ways, which
    cross by the arm's base with its wrist cameras where CAD puts them, keep each keep-out's margin as well."""
    measured, _ = Guard.from_stack(None, {**placed, "hardware": "real"}, load_motion())
    assert measured.refusal("xarm", CLAMP_WAY) is None
    inflated, _ = Guard.from_stack(None, {**placed, "hardware": "real"}, load_motion(), inflate=True)
    why = inflated.refusal("xarm", CLAMP_WAY)
    assert why is not None and "desk_clamp_neg_y" in why and "realsense1" in why


@pytest.mark.parametrize("none", ["", None, False, "none", "None", " NONE "])
def test_a_real_stack_says_none_and_has_none(placed, none):
    guard, text = Guard.from_stack(None, {**placed, "hardware": "real", "keepouts": none}, load_motion())
    assert guard._keepouts == [] and "no workspace keep-outs: stack.yaml keepouts says none" in text


def test_a_named_spec_replaces_the_rigs_on_real_hardware(placed, tmp_path):
    spec = _spec(tmp_path, [BOX.format(id="table", size="[0.5, 0.4, 0.02]", m=0.01)])
    guard, text = Guard.from_stack(None, {**placed, "hardware": "real", "keepouts": str(spec)}, load_motion())
    assert [part[0] for part in guard._keepouts] == ["table"] and "1 workspace keep-outs (spec.yaml)" in text


@pytest.mark.parametrize("hardware", ["real", "mock"])
def test_a_named_spec_that_does_not_load_stops_the_stack(placed, tmp_path, hardware):
    with pytest.raises(FileNotFoundError):
        Guard.from_stack(None, {**placed, "hardware": hardware, "keepouts": str(tmp_path / "none.yaml")}, load_motion())
    wrong = tmp_path / "wrong.yaml"
    wrong.write_text("schema: tatbot.something-else/1\nframe: xarm/base_link\nobstacles: []\n")
    with pytest.raises(ValueError, match="not a tatbot.sim-scene-obstacles/1"):
        Guard.from_stack(None, {**placed, "hardware": hardware, "keepouts": str(wrong)}, load_motion())


@pytest.mark.parametrize("value", [True, 0, 3, 0.5, ["config/sim2/rig-scene-obstacles.yaml"], {"real": RIG_SPEC}])
def test_a_keepouts_value_neither_a_path_nor_none_stops_the_stack(placed, value):
    with pytest.raises(ValueError, match="is not a path, nor empty, null, false or none"):
        keepouts_spec({"hardware": "real", "keepouts": value})
    with pytest.raises(ValueError, match="is not a path"):   # before the registration: a stack without one stops too
        Guard.from_stack(None, {"arms": ["xarm"], "hardware": "mock", "keepouts": value}, load_motion())


def test_the_shipped_stack_yaml_keeps_the_rigs_keepouts_only_on_real_hardware():
    """stack.yaml names no keepouts (sim2 reads it, and its scenes are not the rig's): its own hardware (mock)
    keeps none, and `tatbot ros up --hardware real` (stack.launch.py's override) keeps the rig's."""
    import yaml

    stack = yaml.safe_load((repo_root() / "ros/tatbot_bringup/config/stack.yaml").read_text())
    assert "keepouts" not in stack and stack["hardware"] == "mock"
    assert keepouts_spec(stack) is None
    assert keepouts_spec({**stack, "hardware": "real"}) == RIG_KEEPOUTS
    assert all(keepouts_spec({**stack, "hardware": hw}) is None for hw in ("mock", "fake", "sim"))


def _spec(tmp_path, rows, frame="xarm/base_link"):
    """A keep-out spec of `rows` (YAML flow mappings) in `frame`."""
    path = tmp_path / "spec.yaml"
    path.write_text(f"schema: tatbot.sim-scene-obstacles/1\nframe: {frame}\nobstacles:\n"
                    + "".join(f"  - {row}\n" for row in rows))
    return path


BOX = "{{id: {id}, kind: box, center_m: [0.3, 0.0, -0.2], rpy_rad: [0, 0, 0], size_m: {size}, safety_margin_m: {m}}}"
POST = "{{id: post, kind: cylinder, center_m: [0.7, 0.0, 0.0], rpy_rad: [0, 0, 0], radius_m: {r}, height_m: {h}}}"


def test_two_obstacles_of_one_id_are_refused(tmp_path):
    rows = [BOX.format(id="table", size="[0.5, 0.4, 0.02]", m=0.01)] * 2
    with pytest.raises(ValueError, match="share an id"):
        load_keepouts(_spec(tmp_path, rows))


def test_an_obstacle_of_another_kind_is_refused(tmp_path):
    rows = ["{id: ball, kind: sphere, center_m: [0.3, 0.0, 0.0], rpy_rad: [0, 0, 0], radius_m: 0.05}"]
    with pytest.raises(ValueError, match="'sphere', not a box or a cylinder"):
        load_keepouts(_spec(tmp_path, rows))


@pytest.mark.parametrize("row, key", [
    (BOX.format(id="flat", size="[0.5, 0.0, 0.02]", m=0.01), "size_m"),
    (BOX.format(id="inside_out", size="[0.5, -0.4, 0.02]", m=0.01), "size_m"),
    (BOX.format(id="endless", size="[.inf, 0.4, 0.02]", m=0.01), "size_m"),
    (BOX.format(id="unknown", size="[.nan, 0.4, 0.02]", m=0.01), "size_m"),
    (BOX.format(id="named", size="[a, 0.4, 0.02]", m=0.01), "size_m"),
    (BOX.format(id="two_sided", size="[0.5, 0.4]", m=0.01), "size_m"),
    (BOX.format(id="shrunk", size="[0.5, 0.4, 0.02]", m=-0.01), "safety_margin_m"),
    (BOX.format(id="unbounded", size="[0.5, 0.4, 0.02]", m=".inf"), "safety_margin_m"),
    (POST.format(r=0.0, h=1.0), "radius_m"),
    (POST.format(r=0.02, h=-1.0), "height_m"),
    (POST.format(r=0.02, h=".nan"), "height_m"),
])
def test_a_dimension_or_margin_that_is_no_number_for_it_is_refused(tmp_path, row, key):
    """Measured or inflated, a spec with a size, radius or height not positive and finite, or a margin negative or
    not finite, does not load: a zero or negative size would hide a part and NaN would hide the whole check."""
    for inflate in (False, True):
        with pytest.raises(ValueError, match=key):
            load_keepouts(_spec(tmp_path, [row]), inflate=inflate)


def test_keepouts_in_an_arm_the_stack_does_not_place_stop_it(tmp_path):
    registration = tmp_path / "xarm.json"
    registration.write_bytes((repo_root() / "config/sim2/overhead-registration-stepped-rig.json").read_bytes())
    stack = {"arms": ["xarm"], "registration": {"xarm": str(registration)},
             "keepouts": str(_spec(tmp_path, [BOX.format(id="table", size="[0.5, 0.4, 0.02]", m=0.01)],
                                   frame="other/base_link"))}
    with pytest.raises(ValueError, match="other arm's base, which no registration places"):
        Guard.from_stack(None, stack, load_motion())


def test_scene_keeps_the_displayed_boom_inside_its_guard_after_relocation(tmp_path):
    from tatbot_contracts import overhead

    repo = repo_root()
    spec = overhead.read_scene(repo)
    spec["boom_clamp_offset_m"] = .025
    spec["overhead_uncertainty_m"] = {"head": .035}
    path = tmp_path / "relocated.yaml"
    path.write_text(yaml.safe_dump(spec))
    optical = np.linalg.inv(yaml.safe_load((repo / "config/sim2/overhead-registration-stepped-rig.json").read_text())
                            ["world_from_arm_base"])
    optical[:3, 3] += [.035, .020, -.015]
    visible = {part["id"]: (part, pose) for part, pose in overhead.placed(repo, optical, path=path, table=True)}
    guard = {p[0]: p for p in load_keepouts(path, repo=repo, base_from_optical=optical)[1]}
    for name in ("d555_body", "panel_back", "hero_clamp", "hero_elbow", "hero_upper", "hero_lower"):
        part, pose = visible[name]
        _, kind, xyz, size, *rest = guard["overhead/" + name]
        allowance = max(part["uncertainty_m"])
        if kind == "box":
            np.testing.assert_allclose(size, np.array(part["size_m"]) + 2 * allowance)
            np.testing.assert_allclose(rest[0], pose[:3, :3], atol=1e-9)
        else:
            xyz = xyz - rest[1] * rest[0] / 2
            assert size == pytest.approx(part["radius_m"] + allowance)
            np.testing.assert_allclose(rest[1], pose[:3, 2], atol=1e-9)
        np.testing.assert_allclose(xyz, pose[:3, 3], atol=1e-9)
    assert visible["panel_back"][0]["uncertainty_m"] == [.035] * 3
    np.testing.assert_allclose(visible["upper_desk_top"][1][:3, 3], guard["upper_desk_top"][2])
    spec["overhead_mount"] = "post"
    path.write_text(yaml.safe_dump(spec))
    assert station.overhead_posts(optical[:3, 3], repo, {"keepouts": str(path)})
    assert not any(p[0].startswith("overhead/") for p in load_keepouts(path, repo=repo)[1])


@pytest.mark.parametrize("change", [
    {"boom_clamp_offset_m": 1.0}, {"boom_clamp_offset_m": float("nan")},
    {"overhead_uncertainty_m": {"head": -0.001}}, {"overhead_uncertainty_m": {"arm": float("inf")}},
    {"overhead_uncertainty_m": {"typo": .01}}, {"obstacles": []},
])
def test_invalid_boom_scene_cannot_silently_drop_the_guard(change):
    from tatbot_contracts import overhead

    repo = repo_root()
    with pytest.raises(ValueError, match="boom|uncertainty"):
        overhead.resolve_scene(repo, {**overhead.read_scene(repo), **change})


def test_electronics_bay_preserves_rail_and_ledge_below_open_space():
    def occupied(point, inflate=False):
        _, parts = load_keepouts(repo_root() / RIG_SPEC, inflate=inflate)
        return {name for name, kind, center, size, rotation, *_ in parts
                if name.startswith("electronics_shelf") and kind == "box"
                and np.all(abs(rotation.T @ (point - center)) <= np.asarray(size) / 2)}

    assert occupied([.25, -.275, -.12]) == {"electronics_shelf"}
    assert occupied([.425, -.315, -.15]) == {"electronics_shelf_rail"}
    assert occupied([.425, -.395, -.11]) == {"electronics_shelf_rear"}
    assert not occupied([.425, -.315, -.11])
    assert occupied([.425, -.275, -.203]) == {"electronics_shelf_ledge"}
    assert not occupied([.425, -.275, -.135])
    assert occupied([.425, -.275, -.135], inflate=True) == {"electronics_shelf_rail"}

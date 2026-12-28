"""The inspection's lift off the page before its views and close-up (client._inspect_lift), its holds' wrist, and the
guard its views are chosen by (client._inspect_self_gap)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import tatbot_motion
from tatbot_description import arm_model
from tatbot_session import client, config, inspect, ready


def _lift(monkeypatch, height_m):
    planned = []
    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kw: planned.append(kw["distance_m"]) or "traj")
    monkeypatch.setattr(tatbot_motion, "to_knots", lambda traj, rate: traj)
    tcp = np.eye(4)
    tcp[2, 3] = height_m
    kin = SimpleNamespace(fk=lambda q: tcp)
    io = SimpleNamespace(execute=lambda knots: ("ok", None, ""))
    client._inspect_lift(io, kin, np.zeros(7), np.eye(4), {}, SimpleNamespace(lift=0.040))
    return planned


def test_a_pen_already_at_the_lift_height_is_not_lifted_again(monkeypatch):
    """2026-10-18: after the views the pen stood at the lift height to IK round-off, and the close-up's lift of
    a few micrometres stalled the pen-up profile ("pen-up profile stalls"): no close-up was taken."""
    assert _lift(monkeypatch, 0.040 - 2e-6) == []
    assert _lift(monkeypatch, 0.0395) == []


def test_a_pen_under_the_lift_height_is_lifted_to_it(monkeypatch):
    assert np.allclose(_lift(monkeypatch, 0.010), [0.030])


def test_a_run_whose_page_set_up_never_finished_is_not_looked_at(tmp_path, monkeypatch, capsys):
    (tmp_path / "page.json").write_text("{}")
    (tmp_path / "program.json").write_text("{}")
    monkeypatch.setattr(inspect, "newest_run", lambda root, name: tmp_path)
    assert client._inspect(None, SimpleNamespace(logs=str(tmp_path), run="", arm="xarm")) == 2
    assert "never finished" in capsys.readouterr().err


def test_a_closeup_hold_turning_the_wrist_out_of_range_moves_nothing(monkeypatch):
    """2026-11-05: a failed run's page stood on its edge; its hold would have turned the wrist into its cables."""
    monkeypatch.setattr(ready, "solve_ik_seeded", lambda kin, target, q: np.array([0, 0, 0, -0.7, -0.6, -1.8, 0.0]))
    sent = []
    io = SimpleNamespace(measured=lambda: np.zeros(7), execute=lambda knots: sent.append(knots))
    with pytest.raises(RuntimeError, match="outside"):
        client._closeup_hold(io, SimpleNamespace(arm_model=arm_model.load("ufactory-xarm7")), None, np.eye(4), (0.0, 0.0),
                             np.eye(4), {}, None, {}, {}, None, None, 0)
    assert sent == []


def test_the_views_guard_is_the_inspected_arms_not_the_installed_stacks(tmp_path, monkeypatch):
    """The inspection guard is built for the inspected arm, never assuming stack.yaml's default `arms`."""
    pytest.importorskip("coal")
    registrations = {}
    for arm in ("xarm", "xarm"):
        path = tmp_path / f"arm-registration-{arm}-current.json"
        path.write_text(json.dumps({"world_from_arm_base": np.eye(4).tolist()}))
        registrations[arm] = str(path)
    monkeypatch.setattr(config, "load_stack", lambda path=None: {"arms": ["xarm"], "registration": registrations})
    self_gap = client._inspect_self_gap("xarm")
    assert self_gap(np.array(arm_model.for_arm("xarm").rest)) > 0.0
    assert self_gap(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.31, 0.0])) < -0.05   # R7's core folded into the base


def test_the_inspection_ends_with_one_joint_move_to_the_rest_pose():
    """client._rest: the joint move to the model's rest (601b49b6b dropped joint_move's carriage limit and left this
    call passing it: every inspection's move to rest raised on 2026-11-20 and the landing took the arm home)."""
    model = arm_model.load("ufactory-xarm7")
    kin = SimpleNamespace(arm_model=model, joint_names=[f"xarm/joint{i}" for i in range(1, 8)], fk=lambda q: np.eye(4))
    sent = []
    io = SimpleNamespace(latched=False, measured=lambda: np.zeros(7),
                         execute=lambda traj: sent.append(traj) or ("succeeded", None, ""))
    client._rest(io, kin, SimpleNamespace(rest=True, speed=0.3, arm="xarm"))
    assert len(sent) == 1 and np.allclose(sent[0].q[-1], model.rest)


def _forearm(crest_m=0.002, radius=0.040):
    """A 40 mm forearm's skin over a page whose plane stands crest_m under its crest (along page y), as a PageSurface."""
    from tatbot_motion.surface import PageSurface, fit_height

    xs = np.linspace(-0.025, 0.025, 26)
    grid = np.stack(np.meshgrid(xs, xs), -1).reshape(-1, 2)
    heights = np.sqrt(radius ** 2 - grid[:, 0] ** 2) - radius + crest_m
    return PageSurface(np.eye(4), fit_height(np.c_[grid, heights], np.ones(len(grid))))


def test_a_curved_closeup_hold_stands_its_hover_over_the_skin_never_under_the_plane(monkeypatch):
    """A 30 mm drawing on a 40 mm forearm spans 2.9 mm of sag, and the holds' plane stands ~2 mm under the crest: the
    close-up's 12 mm over the plane stood ~10 mm over the skin there. Over the crest the hold rises by the skin's
    height; 18 mm off it, where the skin falls 2.3 mm under the plane, it keeps the plane's (a field one hold
    extrapolated is not trusted lower)."""
    from tatbot_session import geometry

    stands = []
    monkeypatch.setattr(geometry, "tool_down_pose", lambda used, xy, height, heading: stands.append(height) or np.eye(4))
    monkeypatch.setattr(ready, "solve_ik_seeded", lambda kin, target, q: np.array([0, 0, 0, -0.7, -0.6, -1.8, 0.0]))
    io = SimpleNamespace(measured=lambda: np.zeros(7), execute=lambda knots: None)
    kin = SimpleNamespace(arm_model=arm_model.load("ufactory-xarm7"))
    cfg = {"closeup_hover_m": 0.012, "closeup_approach_m": 0.040}
    for xy, skin in (((0.0, 0.0), _forearm()), ((0.018, 0.0), _forearm()), ((0.0, 0.0), None)):
        with pytest.raises(RuntimeError, match="outside"):   # stops before moving: the stand is what is read
            client._closeup_hold(io, kin, None, np.eye(4), xy, np.eye(4), {}, None, {}, cfg, None, None, 0, skin)
    assert stands[0] == pytest.approx(0.012 + 0.002 + 0.040, abs=2e-4)   # the crest's 2 mm over the plane added
    assert stands[1] == pytest.approx(0.052) and stands[2] == pytest.approx(0.052)


def test_a_runs_curved_page_is_its_fields_surface_and_a_flat_page_none():
    from tatbot_session import curved

    skin = _forearm()
    page = {"surface": {"field": skin.height.as_dict()}}
    surface = curved.page_skin(page, np.eye(4))
    assert surface is not None and surface.heights_over(np.array([[0.0, 0.0, 0.002]]))[0] == pytest.approx(0.0, abs=2e-4)
    assert curved.page_skin({}, np.eye(4)) is None and curved.page_skin({"surface": {}}, np.eye(4)) is None


def test_closeup_skips_human_skin_by_default_and_honors_explicit_override(tmp_path, monkeypatch, capsys):
    from tatbot_session import gauge

    gauge_file = tmp_path / "wrist-gauge.json"
    gauge_file.write_text("{}")
    monkeypatch.setattr(config, "load_stack", lambda path=None: {"page": {"inspect": {"closeup": True}}})
    monkeypatch.setattr(gauge, "calibration_path", lambda arm: gauge_file)
    opened = []
    monkeypatch.setattr(inspect, "open_wrist_camera", lambda *a, **k: opened.append(a) or (_ for _ in ()).throw(
        RuntimeError("camera opened")))
    monkeypatch.setattr(client, "_inspect_lift", lambda *a, **k: None)

    human_program = {"substrate": "human_skin", "ops": [{"op": "stroke", "points_m": [[0.0, 0.0], [0.01, 0.0]]}]}
    silicone_program = {"substrate": "silicon_skin", "ops": [{"op": "stroke", "points_m": [[0.0, 0.0], [0.01, 0.0]]}]}
    omitted_program = {"ops": [{"op": "stroke", "points_m": [[0.0, 0.0], [0.01, 0.0]]}]}
    io = SimpleNamespace(measured=lambda: np.zeros(7))
    kin = SimpleNamespace(fk=lambda q: np.eye(4))

    # Default (closeup=None) on human_skin: skips without opening camera or moving arm
    args_default = SimpleNamespace(arm="xarm", closeup=None, serial="", lift=0.04, px_per_mm=10.0)
    assert client._closeup(io, kin, np.eye(4), {}, human_program, [0.09, 0.13], tmp_path, {}, args_default) is None
    assert opened == []
    assert "skipped on human_skin (pass --closeup to include)" in capsys.readouterr().out

    # Explicit --no-closeup on silicon_skin: skips without opening camera
    args_off = SimpleNamespace(arm="xarm", closeup=False, serial="", lift=0.04, px_per_mm=10.0)
    assert client._closeup(io, kin, np.eye(4), {}, silicone_program, [0.09, 0.13], tmp_path, {}, args_off) is None
    assert opened == []
    assert "close-up: off" in capsys.readouterr().out

    # Default on silicon_skin and omitted substrate, and explicit --closeup on human_skin: enters close-up pass
    args_on = SimpleNamespace(arm="xarm", closeup=True, serial="", lift=0.04, px_per_mm=10.0)
    for prog, args in ((silicone_program, args_default), (omitted_program, args_default), (human_program, args_on)):
        opened.clear()
        with pytest.raises(RuntimeError, match="camera opened"):
            client._closeup(io, kin, np.eye(4), {}, prog, [0.09, 0.13], tmp_path, {}, args)
        assert len(opened) == 1


def test_draw_announces_completion_before_final_json_line(monkeypatch, capsys):
    ok_result = SimpleNamespace(done=28, skipped=0, uncertain=[], run_id="R1", run_dir="/tmp/run", message="complete")
    monkeypatch.setattr(client, "_run_goal", lambda node, kind, name, goal, feedback: (True, ok_result, False))
    args = SimpleNamespace(program="", arm="xarm", from_op="", run_id="")
    assert client._draw(None, args) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2
    assert "drawing complete (28 ops done)" in lines[0]
    assert json.loads(lines[-1])["ok"] is True and json.loads(lines[-1])["done"] == 28

    fail_result = SimpleNamespace(done=5, skipped=0, uncertain=[], run_id="R2", run_dir="/tmp/run2", message="failed")
    monkeypatch.setattr(client, "_run_goal", lambda node, kind, name, goal, feedback: (False, fail_result, False))
    monkeypatch.setattr(client, "_swap", lambda run_dir: None)
    assert client._draw(None, args) == 1
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1 and "drawing complete" not in lines[0] and json.loads(lines[-1])["ok"] is False


def test_closeup_skip_reason_matches_stack_and_substrate(tmp_path):
    present = tmp_path / "gauge.json"
    present.write_text("{}")
    absent = tmp_path / "missing.json"

    assert client._closeup_skip_reason(SimpleNamespace(closeup=None), {"substrate": "human_skin"},
                                       {"closeup": True}, present) == "skipped on human_skin (pass --closeup to include)"
    assert client._closeup_skip_reason(SimpleNamespace(closeup=True), {"substrate": "human_skin"},
                                       {"closeup": True}, present) is None
    assert client._closeup_skip_reason(SimpleNamespace(closeup=None), {"substrate": "silicon_skin"},
                                       {"closeup": True}, present) is None
    assert client._closeup_skip_reason(SimpleNamespace(closeup=None), {"substrate": "silicon_skin"},
                                       {"closeup": False}, present) == "off"
    assert client._closeup_skip_reason(SimpleNamespace(closeup=True), {"substrate": "silicon_skin"},
                                       {"closeup": False}, present) is None
    assert "no wrist gauge fit" in client._closeup_skip_reason(
        SimpleNamespace(closeup=True), {"substrate": "human_skin"}, {"closeup": True}, absent)


def _rot_heading(deg: float) -> np.ndarray:
    rad = np.radians(deg)
    h = np.eye(4)
    h[:3, 0] = [np.cos(rad), np.sin(rad), 0.0]
    h[:3, 1] = [np.sin(rad), -np.cos(rad), 0.0]
    h[:3, 2] = [0.0, 0.0, -1.0]
    return h


def _real_xarm_kin_and_guard(tmp_path):
    """Build real xArm Kinematics and Guard with workspace keep-outs using a temporary registration."""
    from tatbot_description import repo_root, robot_description
    from tatbot_motion import Kinematics, load_motion
    from tatbot_motion.collision import Guard

    pytest.importorskip("coal")
    root = repo_root(None)
    kin = Kinematics(robot_description(root, arms=("xarm",)), "xarm")
    motion = load_motion()
    reg = tmp_path / "arm-registration-xarm-current.json"
    reg.write_text(json.dumps({"world_from_arm_base": np.eye(4).tolist()}))
    stack = {
        "arms": ["xarm"],
        "hardware": "real",
        "keepouts": "config/sim2/rig-scene-obstacles.yaml",
        "registration": {"xarm": str(reg)},
    }
    guard, why = Guard.from_stack(root, stack, motion)
    assert guard is not None, why
    return kin, guard


def test_closeup_rotated_hold_falls_back_on_wrist_or_guard_refusal(tmp_path, monkeypatch, capsys):
    """When a rotated close-up hold violates wrist_in_range, Guard, or lacks a guard, _closeup_hold falls back
    cleanly to base_heading (checking Guard+tool on the fallback too) and skips without moving if 0 deg also fails."""
    from tatbot_session import gauge

    model = arm_model.load("ufactory-xarm7")
    q_ok = np.array(model.rest, float)
    q_rot = q_ok.copy()
    q_rot[6] = 1.0
    q_bad_wrist = np.array([0.0, 0.0, 0.0, -0.7, -0.6, -1.8, 0.0])

    base_heading = _rot_heading(0.0)
    rot_heading = _rot_heading(105.0)
    used = np.eye(4)
    tcp_high = np.eye(4)
    tcp_high[2, 3] = 0.052
    args = SimpleNamespace(arm="xarm", speed=0.3, settle=0.0, frames=1, px_per_mm=10.0)
    cfg = {"closeup_hover_m": 0.012, "closeup_approach_m": 0.040}
    cam = SimpleNamespace(
        grab_both=lambda n: ([np.zeros((16, 16, 3), np.uint8)], None),
        raw_depth=[np.zeros((16, 16), np.uint16)],
        depth_metadata={},
        k=np.eye(3),
        dist=np.zeros(5),
    )

    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kw: SimpleNamespace(q=np.array([q_ok, q_ok])))
    monkeypatch.setattr(tatbot_motion, "to_knots", lambda traj, rate: traj)
    monkeypatch.setattr(ready, "joint_move", lambda *a, **k: "move")
    monkeypatch.setattr(gauge, "measure", lambda *a, **k: None)
    monkeypatch.setattr(client, "_closeup_pose", lambda *a, **k: None)
    monkeypatch.setattr(inspect, "view_clear", lambda *a, **k: True)

    check_tool_flags = []

    def _pass_refusal(arm, rows, *, check_tool=False):
        check_tool_flags.append(check_tool)
        return None

    passing_guard = SimpleNamespace(self_gap=lambda arm, q: 0.05, refusal=_pass_refusal)
    sent = []
    io = SimpleNamespace(measured=lambda: q_ok.copy(), execute=lambda knots: sent.append(knots) or ("ok", None, ""))
    kin = SimpleNamespace(arm_model=model, joint_names=[f"xarm/joint{i}" for i in range(1, 8)],
                          fk=lambda q: tcp_high)

    # Case 1: rotated yaw puts wrist outside range, base heading succeeds -> falls back to 0 deg.
    def ik_bad_rot(kin_arg, target, q):
        return q_bad_wrist if target[0, 0] < 0.5 else q_ok.copy()

    monkeypatch.setattr(ready, "solve_ik_seeded", ik_bad_rot)
    meta = {}
    client._closeup_hold(io, kin, cam, used, (-0.03, 0.015), rot_heading, {}, (-0.05, -0.05, 0.05, 0.05),
                         {}, cfg, args, tmp_path, 0, base_heading=base_heading, guard=passing_guard, meta_out=meta)
    assert len(sent) == 3  # joint_move, descend, lift
    assert meta["yaw_deg"] == 0.0
    assert meta["requested_yaw_deg"] == pytest.approx(105.0, abs=0.2)
    assert "wrist" in meta["fallback_reason"]
    assert "falling back" in capsys.readouterr().err
    assert check_tool_flags and all(check_tool_flags)

    # Case 2: Guard refuses rotated pose only, 0 deg fallback passes -> falls back to 0 deg and executes.
    def ik_rot_vs_base(kin_arg, target, q):
        return q_rot.copy() if target[0, 0] < 0.5 else q_ok.copy()

    monkeypatch.setattr(ready, "solve_ik_seeded", ik_rot_vs_base)
    rot_only_refusing_guard = SimpleNamespace(
        self_gap=lambda arm, q: 0.05,
        refusal=lambda arm, rows, *, check_tool=False: (
            "too close to keepout" if np.any(np.abs(np.asarray(rows)[:, 6] - 1.0) < 0.1) else None
        ),
    )
    meta2 = {}
    sent.clear()
    client._closeup_hold(io, kin, cam, used, (-0.03, 0.015), rot_heading, {}, (-0.05, -0.05, 0.05, 0.05),
                         {}, cfg, args, tmp_path, 1, base_heading=base_heading, guard=rot_only_refusing_guard,
                         meta_out=meta2)
    assert len(sent) == 3
    assert meta2["yaw_deg"] == 0.0
    assert "keepout" in meta2["fallback_reason"]

    # Case 3: Guard refuses BOTH rotated and 0 deg fallback -> skips hold cleanly without calling io.execute (B4).
    all_refusing_guard = SimpleNamespace(
        self_gap=lambda arm, q: 0.05,
        refusal=lambda arm, rows, *, check_tool=False: "camera pole clearance",
    )
    meta_skip = {}
    sent.clear()
    res_skip = client._closeup_hold(io, kin, cam, used, (-0.03, 0.015), rot_heading, {}, (-0.05, -0.05, 0.05, 0.05),
                                    {}, cfg, args, tmp_path, 2, base_heading=base_heading, guard=all_refusing_guard,
                                    meta_out=meta_skip)
    assert res_skip is None
    assert sent == []
    assert meta_skip["source"] == "skipped"
    assert "camera pole clearance" in meta_skip["skip_reason"]
    assert "0 deg fallback failed" in meta_skip["skip_reason"]

    # Case 4: guard=None fails closed on rotated holds -> refuses rotated yaw and runs base heading (B3).
    monkeypatch.setattr(ready, "solve_ik_seeded", lambda kin_arg, target, q: q_ok.copy())
    meta_noguard = {}
    sent.clear()
    client._closeup_hold(io, kin, cam, used, (-0.03, 0.015), rot_heading, {}, (-0.05, -0.05, 0.05, 0.05),
                         {}, cfg, args, tmp_path, 3, base_heading=base_heading, guard=None, meta_out=meta_noguard)
    assert len(sent) == 3
    assert meta_noguard["yaw_deg"] == 0.0
    assert "no guard loaded" in meta_noguard["fallback_reason"]

    # Case 5: rotated yaw passes all checks -> executes at +105 deg.
    meta3 = {}
    sent.clear()
    client._closeup_hold(io, kin, cam, used, (-0.03, 0.015), rot_heading, {}, (-0.05, -0.05, 0.05, 0.05),
                         {}, cfg, args, tmp_path, 4, base_heading=base_heading, guard=passing_guard, meta_out=meta3)
    assert len(sent) == 3
    assert meta3["yaw_deg"] == pytest.approx(105.0, abs=0.2)
    assert "fallback_reason" not in meta3

    # Case 6: seed 0 (q_cur from +105 deg) fails path_clear, default_seed(kin) passes -> succeeds at -90 deg.
    q_from_pos = q_ok.copy()
    q_from_pos[6] = -1.7
    q_tight = q_ok.copy()
    q_tight[0] = 0.25

    def ik_by_seed(kin_arg, target, seed):
        return q_tight if np.allclose(seed, q_from_pos) else q_ok.copy()

    monkeypatch.setattr(ready, "solve_ik_seeded", ik_by_seed)
    seed_guard = SimpleNamespace(
        self_gap=lambda arm, q: 0.010 if np.allclose(q, q_tight) else 0.040,
        refusal=lambda arm, rows, *, check_tool=False: None,
    )
    io_pos = SimpleNamespace(measured=lambda: q_from_pos.copy(), execute=lambda knots: sent.append(knots) or ("ok", None, ""))
    meta4 = {}
    sent.clear()
    client._closeup_hold(io_pos, kin, cam, used, (-0.03, -0.017), _rot_heading(-90.0), {},
                         (-0.05, -0.05, 0.05, 0.05), {}, cfg, args, tmp_path, 5,
                         base_heading=base_heading, guard=seed_guard, meta_out=meta4)
    assert len(sent) == 3
    assert meta4["yaw_deg"] == pytest.approx(-90.0, abs=0.2)
    assert "fallback_reason" not in meta4


def test_closeup_safety_skipped_hold0_does_not_abort_remaining_holds(tmp_path, monkeypatch):
    """A safety-skipped hold 0 (`source == 'skipped'`) does not trigger the unread-camera break in `_closeup`."""
    from tatbot_session import closeup, gauge

    gauge_file = tmp_path / "wrist-gauge.json"
    gauge_file.write_text("{}")
    monkeypatch.setattr(config, "load_stack", lambda path=None: {"page": {"inspect": {"closeup": True}}})
    monkeypatch.setattr(gauge, "calibration_path", lambda arm: gauge_file)
    monkeypatch.setattr(client, "_inspect_lift", lambda *a, **k: None)
    monkeypatch.setattr(client, "_inspect_self_gap", lambda *a, **k: None)
    monkeypatch.setattr(client, "_camera_offset_tcp", lambda *a, **k: None)
    monkeypatch.setattr(inspect, "open_wrist_camera", lambda *a, **k: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(closeup, "holds", lambda prog, step: [np.array([0.0, 0.0]), np.array([0.01, 0.0])])

    visited = []

    def fake_hold(*a, **k):
        n = a[12]
        visited.append(n)
        if n == 0:
            k["meta_out"].update({"hold": 0, "source": "skipped", "skip_reason": "refused"})
            return None
        k["meta_out"].update({"hold": n, "source": "none"})
        return None

    monkeypatch.setattr(client, "_closeup_hold", fake_hold)
    io = SimpleNamespace(measured=lambda: np.zeros(7))
    kin = SimpleNamespace(fk=lambda q: np.eye(4))
    prog = {"ops": [{"op": "stroke", "points_m": [[0.0, 0.0], [0.01, 0.0]]}]}
    args = SimpleNamespace(arm="xarm", closeup=True, serial="", lift=0.04, px_per_mm=10.0)
    assert client._closeup(io, kin, np.eye(4), {}, prog, [0.09, 0.13], tmp_path, {}, args) is None
    assert visited == [0, 1]


def test_single_arm_inspect_views_omits_legacy_dual_arm_max_y(monkeypatch, tmp_path):
    """Single-arm `_inspect_views` omits `max_y` only when a guard is loaded and `--side-margin` is unset;
    explicit `--side-margin` (including 0), multi-arm stacks, or missing guard (fail-closed B3) keep `max_y`."""
    seen_max_y = []
    monkeypatch.setattr(inspect, "aim", lambda *a, **k: (seen_max_y.append(k.get("max_y")), None)[1])
    io = SimpleNamespace(measured=lambda: np.zeros(7))

    def _fake_self_gap(arm):
        fn = lambda q: 0.05  # noqa: E731
        fn.guard = SimpleNamespace(
            self_gap=lambda a, q: 0.05,
            pose_clearance_m=lambda a, q, *, check_tool=False: 0.05,
            refusal=lambda a, rows, *, check_tool=False: None,
        )
        return fn

    # Single-arm with loaded guard and side_margin=None: max_y omitted.
    monkeypatch.setattr(config, "load_stack", lambda path=None: {"arms": ["xarm"]})
    monkeypatch.setattr(client, "_inspect_self_gap", _fake_self_gap)
    seen_max_y.clear()
    args = SimpleNamespace(arm="xarm", poses=3, side_margin=None, clearance=0.015)
    client._inspect_views(io, None, None, np.eye(4), np.array([0.0, 0.05]),
                          (-0.05, -0.05, 0.05, 0.05), "cam", tmp_path, args)
    assert seen_max_y == [None]

    # Single-arm with loaded guard and explicit --side-margin (0.0 or positive): honored.
    for sm, expected in ((0.0, 0.05), (0.02, 0.03)):
        seen_max_y.clear()
        args = SimpleNamespace(arm="xarm", poses=3, side_margin=sm, clearance=0.015)
        client._inspect_views(io, None, None, np.eye(4), np.array([0.0, 0.05]),
                              (-0.05, -0.05, 0.05, 0.05), "cam", tmp_path, args)
        assert seen_max_y == [pytest.approx(expected)]

    # Single-arm with guard=None (B3 fail-closed): legacy max_y retained even when side_margin=None.
    monkeypatch.setattr(client, "_inspect_self_gap", lambda arm: None)
    seen_max_y.clear()
    args = SimpleNamespace(arm="xarm", poses=3, side_margin=None, clearance=0.015)
    client._inspect_views(io, None, None, np.eye(4), np.array([0.0, 0.05]),
                          (-0.05, -0.05, 0.05, 0.05), "cam", tmp_path, args)
    assert seen_max_y == [pytest.approx(0.05)]

    # Multi-arm stack with loaded guard: legacy max_y still enforced.
    monkeypatch.setattr(config, "load_stack", lambda path=None: {"arms": ["xarm", "left"]})
    monkeypatch.setattr(client, "_inspect_self_gap", _fake_self_gap)
    seen_max_y.clear()
    args = SimpleNamespace(arm="xarm", poses=3, side_margin=None, clearance=0.015)
    client._inspect_views(io, None, None, np.eye(4), np.array([0.0, 0.05]),
                          (-0.05, -0.05, 0.05, 0.05), "cam", tmp_path, args)
    assert seen_max_y == [pytest.approx(0.05)]


def test_real_kinematics_rotated_closeup_rejects_scalp_dipping_transit(tmp_path):
    """B1 real-kinematics regression: a rotated close-up hold that passes endpoint view_clear and obstacle-free
    Guard.refusal but swings the tip below the page plane mid-transit is refused by production checks."""
    from tatbot_session import closeup, geometry

    kin, guard = _real_xarm_kin_and_guard(tmp_path)
    used = np.eye(4)
    used[:3, 3] = [0.29, 0.04, 0.07]
    base = closeup._rotated_heading(used, np.radians(-75.0))
    h_pos = closeup._rotated_heading(used, np.radians(-75.0 + 105.0))
    h_neg = closeup._rotated_heading(used, np.radians(-75.0 - 90.0))

    q0 = ready.solve_ik_seeded(kin, geometry.tool_down_pose(used, (0.0, 0.0), 0.052, base), ready.default_seed(kin))
    q_pos = ready.solve_ik_seeded(kin, geometry.tool_down_pose(used, (-0.02, 0.01), 0.052, h_pos), q0)
    above = geometry.tool_down_pose(used, (-0.02, 0.01), 0.052, h_neg)
    q_over_bad = ready.solve_ik_seeded(kin, above, ready.default_seed(kin))
    seg = client._sample_joint_segment(q_pos, q_over_bad, min_steps=12)
    min_tip_plane = float(np.min([(kin.fk(v)[:3, 3] - used[:3, 3]) @ used[:3, 2] for v in seg]))

    # Confirm the hazard itself: tip dips below the page plane while obstacle-free Guard.refusal returns None.
    assert min_tip_plane < -0.010
    assert guard.refusal("xarm", seg) is None
    # Production whole-path skin check catches it directly, and _closeup_rotated_check refuses the rotated hold.
    assert client._path_skin_refusal(kin, seg, used, tip_clearance_m=0.008,
                                     body_clearance_m=inspect.BODY_CLEARANCE_M) is not None
    over_rot, why = client._closeup_rotated_check(kin, used, (-0.02, 0.01), 0.012, 0.040, h_neg, q_pos, "xarm", guard)
    assert over_rot is None and why is not None

    # Full _resolve_closeup_over either returns a safe 0 deg fallback or skips (never a below-page transit).
    args = SimpleNamespace(arm="xarm")
    over, yaw_deg, _, _ = client._resolve_closeup_over(
        kin, used, (-0.02, 0.01), 0.012, 0.040, h_neg, base, q_pos, args, guard, 9,
    )
    assert yaw_deg == 0.0
    if over is not None:
        fb_seg = client._sample_joint_segment(q_pos, over, min_steps=12)
        assert client._path_skin_refusal(kin, fb_seg, used, tip_clearance_m=0.008,
                                         body_clearance_m=inspect.BODY_CLEARANCE_M) is None
        assert guard.refusal("xarm", fb_seg, check_tool=True) is None


def test_real_kinematics_far_view_rejects_scalp_dipping_transit(tmp_path, monkeypatch):
    """B2/B3 real-kinematics regression: a shifted page whose unconstrained far-view transit swings below the
    page plane (missed by obstacle-free Guard.refusal) is refused by production `_inspect_views` both with and
    without a loaded guard."""
    from tatbot_session import geometry

    kin, guard = _real_xarm_kin_and_guard(tmp_path)
    used = np.eye(4)
    used[:3, 3] = [0.258, 0.127, 0.067]
    base = ready.pen_heading(kin, used, [0.09, 0.134], 0.010, ready.default_seed(kin), lean_rad=ready.LEAN_RAD)
    assert base is not None
    q0 = ready.solve_ik_seeded(kin, geometry.tool_down_pose(used, (0.0, 0.0), 0.040, base), ready.default_seed(kin))

    # Confirm the legacy hazard: aim without skin-aware view_gap picks a transit that dives below the page plane.
    def legacy_gap(q_v):
        c = guard.pose_clearance_m("xarm", q_v)
        return c if c < 0.0 else guard.self_gap("xarm", q_v)

    aimed_legacy = inspect.aim(kin, ready.solve_ik, used, np.zeros(2), q0, frame=inspect.camera_frame("xarm"),
                               clearance_m=0.015, tilts_deg=(20, 25, 30), distances_m=(0.18, 0.20),
                               max_arm_rad=0.65, max_y=None, self_gap=legacy_gap)
    assert aimed_legacy is not None
    legacy_traj = ready.joint_move(kin.joint_names, q0, aimed_legacy[0], max_rad_s=0.3, rate_hz=100.0, kin=kin)
    assert float(np.min((legacy_traj.tip - used[:3, 3]) @ used[:3, 2])) < -0.020
    assert guard.refusal("xarm", legacy_traj.q) is None
    assert client._view_traj_refusal(kin, legacy_traj.q, used, "xarm", guard, 0.015) is not None

    # Production _inspect_views (both guarded and guard=None) must never fly a below-clearance move.
    monkeypatch.setattr(config, "load_stack", lambda path=None: {"arms": ["xarm"]})
    monkeypatch.setattr(inspect, "rectify", lambda *a, **k: np.zeros((4, 4, 3), np.uint8))
    cam = SimpleNamespace(k=np.eye(3), dist=np.zeros(5), grab=lambda n: [np.zeros((4, 4, 3), np.uint8)])

    def _sgp(arm):
        fn = lambda q: guard.self_gap(arm, q)  # noqa: E731
        fn.guard = guard
        return fn

    for provider in (_sgp, lambda arm: None):
        monkeypatch.setattr(client, "_inspect_self_gap", provider)
        sent = []
        state = {"q": q0.copy()}

        def _exec(traj, sent=sent, state=state):
            sent.append(traj)
            state["q"] = np.array(traj.q[-1], float)
            return "ok", None, ""

        io = SimpleNamespace(measured=lambda state=state: state["q"].copy(), execute=_exec)
        args = SimpleNamespace(arm="xarm", poses=3, side_margin=None, clearance=0.015,
                               speed=0.3, settle=0.0, frames=1, px_per_mm=10.0)
        client._inspect_views(io, kin, cam, used, np.zeros(2), (-0.05, -0.05, 0.05, 0.05),
                              inspect.camera_frame("xarm"), tmp_path, args)
        for traj in sent:
            assert client._path_skin_refusal(kin, traj.q, used, tip_clearance_m=0.015,
                                             body_clearance_m=inspect.BODY_CLEARANCE_M) is None
            assert guard.refusal("xarm", traj.q, check_tool=True) is None


def test_path_skin_refusal_catches_curved_crest_above_page_plane():
    """When curved `skin` rises above the page plane `used`, `_path_skin_refusal` enforces clearance over `skin`
    even where the tip stays above `used`."""
    skin = _forearm(crest_m=0.010)
    used = np.eye(4)
    tcp = np.eye(4)
    tcp[:3, 3] = [0.0, 0.0, 0.014]  # +14 mm over plane (> 8 mm), but only +4 mm over the +10 mm crest (< 8 mm)
    kin = SimpleNamespace(fk=lambda q: tcp)
    rows = np.zeros((3, 7))
    assert client._path_skin_refusal(kin, rows, used, tip_clearance_m=0.008, body_clearance_m=0.070, skin=None) is None
    why = client._path_skin_refusal(kin, rows, used, tip_clearance_m=0.008, body_clearance_m=0.070, skin=skin)
    assert why is not None and "over skin" in why


def test_closeup_and_closeup_hold_plumb_curved_skin_to_path_checks(tmp_path, monkeypatch):
    """N3 skin-plumbing pin: `_closeup` passes curved `skin` into `_closeup_hold`, and `_closeup_hold` passes `skin`
    into `_resolve_closeup_over` so a tip dipping below curved skin (while clear of the page plane) is skipped."""
    from tatbot_session import closeup, gauge

    skin = _forearm(crest_m=0.010)
    page = {"surface": {"field": skin.height.as_dict()}}
    gauge_file = tmp_path / "wrist-gauge.json"
    gauge_file.write_text("{}")
    monkeypatch.setattr(config, "load_stack", lambda path=None: {"page": {"inspect": {"closeup": True}}})
    monkeypatch.setattr(gauge, "calibration_path", lambda arm: gauge_file)
    monkeypatch.setattr(client, "_inspect_lift", lambda *a, **k: None)
    monkeypatch.setattr(client, "_inspect_self_gap", lambda *a, **k: None)
    monkeypatch.setattr(client, "_camera_offset_tcp", lambda *a, **k: None)
    monkeypatch.setattr(inspect, "open_wrist_camera", lambda *a, **k: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(closeup, "holds", lambda prog, step: [np.array([0.0, 0.0])])

    seen_skins = []

    def capture_hold(*a, **k):
        seen_skins.append(a[13] if len(a) > 13 else k.get("skin"))
        k["meta_out"].update({"hold": 0, "source": "skipped", "skip_reason": "probe"})
        return None

    monkeypatch.setattr(client, "_closeup_hold", capture_hold)
    io0 = SimpleNamespace(measured=lambda: np.zeros(7))
    kin0 = SimpleNamespace(fk=lambda q: np.eye(4))
    prog = {"ops": [{"op": "stroke", "points_m": [[0.0, 0.0], [0.01, 0.0]]}]}
    args0 = SimpleNamespace(arm="xarm", closeup=True, serial="", lift=0.04, px_per_mm=10.0)
    client._closeup(io0, kin0, np.eye(4), page, prog, [0.09, 0.13], tmp_path, {}, args0)
    assert len(seen_skins) == 1 and seen_skins[0] is not None
    assert seen_skins[0].heights_over(np.array([[0.0, 0.0, 0.010]]))[0] == pytest.approx(0.0, abs=2e-4)

    # Restore real _closeup_hold and pin `_closeup_hold -> _resolve_closeup_over` skin propagation directly.
    monkeypatch.undo()
    model = arm_model.load("ufactory-xarm7")
    q_ok = np.array(model.rest, float)
    tcp_crest = np.eye(4)
    tcp_crest[:3, 3] = [0.0, 0.0, 0.014]  # +14 mm over plane (> 8 mm), +4 mm over +10 mm skin crest (< 8 mm)
    kin = SimpleNamespace(arm_model=model, joint_names=[f"xarm/joint{i}" for i in range(1, 8)], fk=lambda q: tcp_crest)
    sent = []
    io = SimpleNamespace(measured=lambda: q_ok.copy(), execute=lambda t: sent.append(t) or ("ok", None, ""))
    monkeypatch.setattr(ready, "solve_ik_seeded", lambda kin_arg, target, q: q_ok.copy())
    monkeypatch.setattr(ready, "joint_move", lambda *a, **k: SimpleNamespace(q=np.array([q_ok, q_ok])))
    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kw: SimpleNamespace(q=np.array([q_ok, q_ok])))
    monkeypatch.setattr(tatbot_motion, "to_knots", lambda traj, rate: traj)
    monkeypatch.setattr(gauge, "measure", lambda *a, **k: None)
    monkeypatch.setattr(client, "_closeup_pose", lambda *a, **k: None)
    cam = SimpleNamespace(grab_both=lambda n: ([np.zeros((8, 8, 3), np.uint8)], None),
                          raw_depth=[np.zeros((8, 8), np.uint16)], depth_metadata={}, k=np.eye(3), dist=np.zeros(5))
    cfg = {"closeup_hover_m": 0.012, "closeup_approach_m": 0.040}
    args = SimpleNamespace(arm="xarm", speed=0.3, settle=0.0, frames=1, px_per_mm=10.0)
    base_h = _rot_heading(0.0)

    meta_curved = {}
    client._closeup_hold(io, kin, cam, np.eye(4), (0.0, 0.0), base_h, {}, (-0.05, -0.05, 0.05, 0.05),
                         {}, cfg, args, tmp_path, 0, skin=skin, base_heading=base_h, guard=None, meta_out=meta_curved)
    assert sent == [] and meta_curved["source"] == "skipped" and "over skin" in meta_curved["skip_reason"]

    meta_flat = {}
    client._closeup_hold(io, kin, cam, np.eye(4), (0.0, 0.0), base_h, {}, (-0.05, -0.05, 0.05, 0.05),
                         {}, cfg, args, tmp_path, 0, skin=None, base_heading=base_h, guard=None, meta_out=meta_flat)
    assert len(sent) == 3 and meta_flat["source"] != "skipped"


def test_inspect_plumbs_curved_skin_and_guard_to_views_and_rest(tmp_path, monkeypatch):
    """N3 plumbing pin: `_inspect` passes curved `skin` to `_inspect_views` and passes `guard`, `used`, `skin`,
    and `motion` to `_rest`."""
    import tatbot_description
    from tatbot_session import arm as arm_mod
    from tatbot_session import gauge

    skin = _forearm(crest_m=0.008)
    used = np.eye(4)
    (tmp_path / "page.json").write_text(json.dumps({"used": used.tolist(), "surface": {"field": skin.height.as_dict()}}))
    (tmp_path / "program.json").write_text(json.dumps({"ops": [{"op": "stroke", "points_m": [[0.0, 0.0], [0.01, 0.0]]}]}))

    fake_guard = SimpleNamespace(refusal=lambda a, r, *, check_tool=False: None, self_gap=lambda a, q: 0.05)
    fake_self_gap = lambda q: 0.05  # noqa: E731
    fake_self_gap.guard = fake_guard
    fake_motion = {"marker": "motion"}
    fake_cam = SimpleNamespace(serial="S", k=np.eye(3), dist=np.zeros(5), model="d405", close=lambda: None)

    class FakeArmIO:
        def __init__(self, node, arm, group):
            self.safety = {"ok": True}
            self.latched = False

        def on_joint_state(self, msg):
            pass

        def measured(self):
            return np.zeros(7)

        def wait(self, pred, timeout=2.0):
            return True

    class FakeExecutor:
        def __init__(self, num_threads=4):
            pass

        def add_node(self, node):
            pass

        def spin(self):
            pass

        def shutdown(self, timeout_sec=1.0):
            pass

    monkeypatch.setattr(inspect, "newest_run", lambda root, name: tmp_path)
    monkeypatch.setattr(config, "load_stack", lambda path=None: {"page": {"clear_m": [0.09, 0.13], "size_m": [0.1, 0.14]}})
    monkeypatch.setattr(client, "_goal_running", lambda node, arm: False)
    monkeypatch.setattr(arm_mod, "ArmIO", FakeArmIO)
    monkeypatch.setattr(client.rclpy.executors, "MultiThreadedExecutor", FakeExecutor, raising=False)
    monkeypatch.setattr(tatbot_description, "robot_description", lambda root, arms: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda xml, arm: SimpleNamespace(arm_model=arm_model.load("ufactory-xarm7")))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: fake_motion)
    monkeypatch.setattr(inspect, "camera_frame", lambda arm: "cam")
    monkeypatch.setattr(inspect, "open_wrist_camera", lambda serial: fake_cam)
    monkeypatch.setattr(gauge, "calibration_path", lambda arm: tmp_path / "missing.json")
    monkeypatch.setattr(client, "_inspect_self_gap", lambda arm, motion=None: fake_self_gap)
    monkeypatch.setattr(client, "_inspect_lift", lambda *a, **k: None)
    monkeypatch.setattr(client, "_closeup", lambda *a, **k: None)

    seen_views, seen_rest = {}, {}
    monkeypatch.setattr(client, "_inspect_views", lambda *a, **k: seen_views.update(k) or ([], []))
    monkeypatch.setattr(client, "_rest", lambda *a, **k: seen_rest.update(k))

    fake_node = SimpleNamespace(create_subscription=lambda *a, **k: None)
    args = SimpleNamespace(logs=str(tmp_path), run="", arm="xarm", serial="", poses=1, clearance=0.015, lift=0.04,
                           side_margin=None, frames=1, settle=0.0, speed=0.3, px_per_mm=10.0, rest=True, closeup=False)
    client._inspect(fake_node, args)
    assert seen_views.get("skin") is not None
    assert seen_views["skin"].heights_over(np.array([[0.0, 0.0, 0.008]]))[0] == pytest.approx(0.0, abs=2e-4)
    assert seen_rest.get("guard") is fake_guard
    assert seen_rest.get("skin") is not None and np.allclose(seen_rest.get("used"), used)
    assert seen_rest.get("motion") is fake_motion


def test_inspect_views_enforces_check_tool_on_far_view_trajectory(tmp_path, monkeypatch, capsys):
    """N3 check_tool pin: `_inspect_views` / `_view_traj_refusal` passes `check_tool=True` to `guard.refusal`,
    refusing a far-view trajectory that only fails when the fitted tool is checked."""
    q0 = np.zeros(7)
    q1 = np.full(7, 0.1)
    tcp_high = np.eye(4)
    tcp_high[2, 3] = 0.20
    kin = SimpleNamespace(joint_names=[f"xarm/joint{i}" for i in range(1, 8)], fk=lambda q: tcp_high)
    refusal_flags = []

    def tool_only_refusal(arm, rows, *, check_tool=False):
        refusal_flags.append(check_tool)
        return "tool hits keepout" if check_tool else None

    guard = SimpleNamespace(
        self_gap=lambda a, q: 0.05,
        pose_clearance_m=lambda a, q, *, check_tool=False: 0.05,
        refusal=tool_only_refusal,
    )
    self_gap = lambda q: 0.05  # noqa: E731
    self_gap.guard = guard

    monkeypatch.setattr(config, "load_stack", lambda path=None: {"arms": ["xarm"]})
    monkeypatch.setattr(client, "_inspect_self_gap", lambda arm: self_gap)
    monkeypatch.setattr(inspect, "aim", lambda *a, **k: (q1.copy(), {"distance_m": 0.2, "tilt_deg": 20.0, "azimuth_deg": 0.0}))
    sent = []
    io = SimpleNamespace(measured=lambda: q0.copy(), execute=lambda t: sent.append(t) or ("ok", None, ""))
    args = SimpleNamespace(arm="xarm", poses=1, side_margin=None, clearance=0.015, speed=0.3, settle=0.0, frames=1, px_per_mm=10.0)
    views, poses = client._inspect_views(io, kin, None, np.eye(4), np.zeros(2), (-0.05, -0.05, 0.05, 0.05), "cam", tmp_path, args)
    assert views == [] and poses == [] and sent == []
    assert refusal_flags and all(refusal_flags)
    assert "tool hits keepout" in capsys.readouterr().err


def test_zero_deg_closeup_uses_zero_end_margin_while_rotated_keeps_view_margin(monkeypatch):
    """N2: 0 deg base/fallback holds pass `end_margin_m=0.0` (the guard's own 10 mm self-clearance floor), while
    rotated close-up holds keep the 15 mm far-view selection margin."""
    model = arm_model.load("ufactory-xarm7")
    q_ok = np.array(model.rest, float)
    tcp_high = np.eye(4)
    tcp_high[2, 3] = 0.052
    kin = SimpleNamespace(arm_model=model, joint_names=[f"xarm/joint{i}" for i in range(1, 8)], fk=lambda q: tcp_high)
    monkeypatch.setattr(ready, "solve_ik_seeded", lambda kin_arg, target, q: q_ok.copy())
    monkeypatch.setattr(inspect, "view_clear", lambda *a, **k: True)

    # self_gap = +6 mm: above Guard's 0 mm floor (10 mm hard self-clearance), below 15 mm far-view preference margin.
    tight_guard = SimpleNamespace(self_gap=lambda a, q: 0.006, refusal=lambda a, r, *, check_tool=False: None)
    used = np.eye(4)
    base_h, rot_h = _rot_heading(0.0), _rot_heading(105.0)
    args = SimpleNamespace(arm="xarm")

    over_rot, why_rot = client._closeup_rotated_check(kin, used, (0.0, 0.0), 0.012, 0.040, rot_h, q_ok, "xarm", tight_guard)
    assert over_rot is None and "path_clear" in why_rot

    over, yaw, _, fallback_why = client._resolve_closeup_over(
        kin, used, (0.0, 0.0), 0.012, 0.040, rot_h, base_h, q_ok, args, tight_guard, 0,
    )
    assert over is not None and yaw == 0.0 and "path_clear" in fallback_why

    # Below 0 mm (violating Guard's hard self-clearance floor): 0 deg hold MUST still refuse.
    below_floor_guard = SimpleNamespace(self_gap=lambda a, q: -0.002, refusal=lambda a, r, *, check_tool=False: None)
    over_bad, _, _, bad_why = client._resolve_closeup_over(
        kin, used, (0.0, 0.0), 0.012, 0.040, base_h, base_h, q_ok, args, below_floor_guard, 0,
    )
    assert over_bad is None and "path_clear" in bad_why


def test_closeup_hold_refuses_bad_plan_lift_descent_and_lift_before_execute(tmp_path, monkeypatch, capsys):
    """N4: executed `plan_lift` descent and lift trajectories are checked against `_path_skin_refusal` and
    `guard.refusal(..., check_tool=True)` right before `io.execute`."""
    from tatbot_session import gauge

    model = arm_model.load("ufactory-xarm7")
    q_ok = np.array(model.rest, float)
    q_bad = q_ok.copy()
    q_bad[0] = 0.99
    tcp_high = np.eye(4)
    tcp_high[2, 3] = 0.052
    tcp_low = np.eye(4)
    tcp_low[2, 3] = 0.014  # > 8 mm over plane, < 8 mm over +10 mm curved crest
    kin = SimpleNamespace(arm_model=model, joint_names=[f"xarm/joint{i}" for i in range(1, 8)],
                          fk=lambda q: tcp_low if np.allclose(q, q_bad) else tcp_high)
    cam = SimpleNamespace(grab_both=lambda n: ([np.zeros((8, 8, 3), np.uint8)], None),
                          raw_depth=[np.zeros((8, 8), np.uint16)], depth_metadata={}, k=np.eye(3), dist=np.zeros(5))
    cfg = {"closeup_hover_m": 0.012, "closeup_approach_m": 0.040}
    args = SimpleNamespace(arm="xarm", speed=0.3, settle=0.0, frames=1, px_per_mm=10.0)
    base_h = _rot_heading(0.0)
    monkeypatch.setattr(ready, "solve_ik_seeded", lambda kin_arg, target, q: q_ok.copy())
    monkeypatch.setattr(ready, "joint_move", lambda *a, **k: SimpleNamespace(q=np.array([q_ok, q_ok])))
    monkeypatch.setattr(tatbot_motion, "to_knots", lambda traj, rate: traj)
    monkeypatch.setattr(gauge, "measure", lambda *a, **k: None)
    monkeypatch.setattr(client, "_closeup_pose", lambda *a, **k: None)

    # Case A: descent `plan_lift` trajectory violates `guard.refusal(..., check_tool=True)` only -> skips descent.
    guard_tool = SimpleNamespace(
        self_gap=lambda a, q: 0.05,
        refusal=lambda a, rows, *, check_tool=False: (
            "descent tool strike" if check_tool and np.any(np.abs(np.asarray(rows)[:, 0] - 0.99) < 0.05) else None
        ),
    )
    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kw: SimpleNamespace(q=np.array([q_ok, q_bad])))
    sent = []
    io = SimpleNamespace(measured=lambda: q_ok.copy(), execute=lambda t: sent.append(t) or ("ok", None, ""))
    meta_a = {}
    res = client._closeup_hold(io, kin, cam, np.eye(4), (0.0, 0.0), base_h, {}, (-0.05, -0.05, 0.05, 0.05),
                               {}, cfg, args, tmp_path, 0, base_heading=base_h, guard=guard_tool, meta_out=meta_a)
    assert res is None and len(sent) == 1  # approach only; refused descent not executed and no lift needed
    assert meta_a["source"] == "skipped" and "descent tool strike" in meta_a["skip_reason"]

    # Case B: descent `plan_lift` trajectory dips below curved `skin` (while > 8 mm over plane) -> skips descent.
    skin = _forearm(crest_m=0.010)
    sent.clear()
    meta_b = {}
    client._closeup_hold(io, kin, cam, np.eye(4), (0.0, 0.0), base_h, {}, (-0.05, -0.05, 0.05, 0.05),
                         {}, cfg, args, tmp_path, 0, skin=skin, base_heading=base_h, guard=None, meta_out=meta_b)
    assert len(sent) == 1 and meta_b["source"] == "skipped" and "over skin" in meta_b["skip_reason"]

    # Case C: descent passes, lift `plan_lift` violates `guard.refusal(..., check_tool=True)` -> raises without executing lift.
    monkeypatch.setattr(
        tatbot_motion, "plan_lift",
        lambda **kw: SimpleNamespace(q=np.array([q_ok, q_bad]) if float(kw["direction"][2]) > 0 else np.array([q_ok, q_ok])),
    )
    sent.clear()
    with pytest.raises(RuntimeError, match="lift: refused.*descent tool strike"):
        client._closeup_hold(io, kin, cam, np.eye(4), (0.0, 0.0), base_h, {}, (-0.05, -0.05, 0.05, 0.05),
                             {}, cfg, args, tmp_path, 0, base_heading=base_h, guard=guard_tool)
    assert len(sent) == 2  # approach + descent only; refused lift NOT sent to io.execute
    assert "lift: refused" in capsys.readouterr().err


def test_rest_enforces_check_tool_and_skin_and_refuses_cleanly_without_exit(capsys):
    """N1/N3: `_rest` checks `guard.refusal(..., check_tool=True)` and curved `skin`, and holds without calling
    `io.execute` when no safe exit exists."""
    model = arm_model.load("ufactory-xarm7")
    tcp_crest = np.eye(4)
    tcp_crest[:3, 3] = [0.0, 0.0, 0.014]
    kin = SimpleNamespace(arm_model=model, joint_names=[f"xarm/joint{i}" for i in range(1, 8)], fk=lambda q: tcp_crest)
    sent = []
    io = SimpleNamespace(latched=False, measured=lambda: np.zeros(7), execute=lambda t: sent.append(t) or ("ok", None, ""))
    args = SimpleNamespace(rest=True, speed=0.3, arm="xarm")

    # Guard refuses only with check_tool=True -> pins check_tool=True in _rest.
    flags = []

    def tool_guard_refusal(arm, rows, *, check_tool=False):
        flags.append(check_tool)
        return "tool hits obstacle" if check_tool else None

    tool_guard = SimpleNamespace(refusal=tool_guard_refusal)
    refused_tool = client._rest(io, kin, args, guard=tool_guard)
    assert refused_tool is not None and "tool hits obstacle" in refused_tool
    assert sent == [] and flags and all(flags)
    assert "rest: refused" in capsys.readouterr().err

    # Curved skin crest above plane refuses even with guard=None -> pins skin plumbing in _rest.
    skin = _forearm(crest_m=0.010)
    refused_skin = client._rest(io, kin, args, guard=None, used=np.eye(4), skin=skin)
    assert refused_skin is not None and "over skin" in refused_skin
    assert sent == []
    assert "over skin" in capsys.readouterr().err

    # Point outside REST_LATERAL_MARGIN_M from skin extent is gated off for both plane and skin.heights_over.
    tcp_far_low = np.eye(4)
    tcp_far_low[:3, 3] = [0.0, -0.20, -0.02]  # 175 mm outside +-25 mm forearm extent (> 80 mm margin), below plane
    kin_far = SimpleNamespace(arm_model=model, joint_names=[f"xarm/joint{i}" for i in range(1, 8)],
                              fk=lambda q: tcp_far_low)
    assert client._rest(io, kin_far, args, guard=None, used=np.eye(4), skin=skin) is None
    assert len(sent) == 1


def test_real_kinematics_rest_avoids_scalp_strike_via_checked_lift_exit(tmp_path):
    """N1 real-kinematics regression: a shifted page whose direct joint move to rest dives ~96 mm below the page
    plane (missed by obstacle-free Guard.refusal) is routed by `_rest` through a checked lift exit with 0 strike."""
    from tatbot_motion import load_motion
    from tatbot_session import geometry

    kin, guard = _real_xarm_kin_and_guard(tmp_path)
    motion = load_motion()
    used = np.eye(4)
    used[:3, 3] = [0.24, 0.14, 0.06]
    base = ready.pen_heading(kin, used, [0.09, 0.134], 0.010, ready.default_seed(kin), lean_rad=ready.LEAN_RAD)
    assert base is not None
    q0 = ready.solve_ik_seeded(kin, geometry.tool_down_pose(used, (0.0, 0.0), 0.040, base), ready.default_seed(kin))
    rest = np.array(kin.arm_model.rest, float)

    # Confirm the pre-existing hazard: direct joint move dives below the page plane while obstacle-free guard passes.
    direct = ready.joint_move(kin.joint_names, q0, rest, max_rad_s=0.3, rate_hz=100.0, kin=kin)
    assert float(np.min((direct.tip - used[:3, 3]) @ used[:3, 2])) < -0.050
    assert guard.refusal("xarm", direct.q, check_tool=True) is None

    # Production `_rest` routes around the hazard via a checked safe exit reaching rest cleanly.
    sent = []
    io = SimpleNamespace(latched=False, measured=lambda: q0.copy(), execute=lambda t: sent.append(t) or ("ok", None, ""))
    args = SimpleNamespace(rest=True, speed=0.3, arm="xarm")
    assert client._rest(io, kin, args, guard=guard, used=used, motion=motion) is None
    assert len(sent) == 1
    assert np.allclose(sent[0].q[-1], rest)
    assert client._rest_traj_refusal(kin, sent[0].q, used, "xarm", guard) is None
    assert guard.refusal("xarm", sent[0].q, check_tool=True) is None


def test_real_kinematics_rest_clears_raised_and_tilted_dome_pages(tmp_path):
    """B1 real-kinematics regression: a raised (+30 mm) or tilted (-10 deg) curved dome page whose parked `rest` pose
    lies below the page's infinite plane still reaches `rest` cleanly without striking the dome."""
    from tatbot_motion import load_motion
    from tatbot_motion.surface import PageSurface
    from tatbot_session import geometry

    kin, guard = _real_xarm_kin_and_guard(tmp_path)
    motion = load_motion()
    rest = np.array(kin.arm_model.rest, float)
    rest_tip = kin.fk(rest)[:3, 3]

    # Build a realistic 83 mm radius scalp dome height field over a ~100x100 mm patch.
    radius = 0.083
    dome_hf = _dome_page_surface(radius)

    base_page = np.eye(4)
    base_page[:3, 3] = [0.358, 0.047, 0.080]
    base_heading = ready.pen_heading(kin, base_page, [0.09, 0.134], 0.010,
                                     ready.default_seed(kin), lean_rad=ready.LEAN_RAD)
    assert base_heading is not None

    for dz, tilt_deg in ((0.030, 0.0), (0.0, -10.0)):
        a = np.radians(tilt_deg)
        rot = np.eye(4)
        rot[:3, :3] = [[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]]
        o = base_page[:3, 3]
        shift_to = np.eye(4)
        shift_to[:3, 3] = o + [0.0, 0.0, dz]
        shift_from = np.eye(4)
        shift_from[:3, 3] = -o
        delta = shift_to @ rot @ shift_from
        used = delta @ base_page
        skin = PageSurface(used, dome_hf)
        dome_centre = (used @ np.array([0.0, 0.0, -radius, 1.0]))[:3]

        # Confirm the B1 trigger: the parked rest tip stands below the infinite page plane (< 8 mm floor).
        assert float((rest_tip - used[:3, 3]) @ used[:3, 2]) < client.REST_TIP_CLEARANCE_M

        q0 = ready.solve_ik_seeded(kin, geometry.tool_down_pose(used, (0.0, 0.0), 0.040, delta @ base_heading),
                                   ready.default_seed(kin))
        sent = []
        io = SimpleNamespace(latched=False, measured=lambda q0=q0: q0.copy(),
                             execute=lambda t, sent=sent: sent.append(t) or ("ok", None, ""))
        args = SimpleNamespace(rest=True, speed=0.3, arm="xarm")
        refused = client._rest(io, kin, args, guard=guard, used=used, skin=skin, motion=motion)
        assert refused is None, f"dz={dz} tilt={tilt_deg} unexpectedly refused: {refused}"
        assert len(sent) == 1 and np.allclose(sent[0].q[-1], rest)
        assert guard.refusal("xarm", sent[0].q, check_tool=True) is None
        min_scalp_gap = float(np.min(np.linalg.norm(sent[0].tip - dome_centre, axis=1) - radius))
        assert min_scalp_gap >= 0.015


def test_skin_escape_allows_monotonic_lift_from_low_start_and_refuses_worsening():
    """NB1: starting below the clearance floor permits a non-worsening escape that clears the floor, while refusing
    moves that approach skin, stay below the floor, or dip back below after clearing."""
    used = np.eye(4)
    skin = _forearm(crest_m=0.002)  # crest at +2 mm over plane

    def _kin_for_zs(zs):
        def _fk(q):
            pose = np.eye(4)
            pose[:3, 3] = [0.0, 0.0, float(zs[int(round(q[0]))])]
            return pose
        return SimpleNamespace(fk=_fk)

    def _rows(n):
        arr = np.zeros((n, 7))
        arr[:, 0] = np.arange(n, dtype=float)
        return arr

    # Start at 4 mm over crest (z=6 mm), monotonically lift to 42 mm -> allowed with allow_escape=True.
    zs_escape = [0.006, 0.008, 0.012, 0.025, 0.044]
    assert client._path_skin_refusal(_kin_for_zs(zs_escape), _rows(len(zs_escape)), used,
                                     tip_clearance_m=0.008, body_clearance_m=0.070, skin=skin,
                                     allow_escape=True) is None
    assert client._closeup_traj_refusal(_kin_for_zs(zs_escape), SimpleNamespace(q=_rows(len(zs_escape))),
                                        used, 0.012, "xarm", None, skin=skin) is None

    # Start at 5 mm over crest (z=7 mm, < 8 mm over plane too), dip closer to 3 mm before lifting -> refused.
    zs_worsen = [0.007, 0.005, 0.015, 0.044]
    why_worsen = client._path_skin_refusal(_kin_for_zs(zs_worsen), _rows(len(zs_worsen)), used,
                                           tip_clearance_m=0.008, body_clearance_m=0.070, skin=skin,
                                           allow_escape=True)
    assert why_worsen is not None and "worsens" in why_worsen

    # Start at 5 mm over crest (z=7 mm), stay flat at 5 mm -> refused (does not clear floor).
    zs_flat = [0.007, 0.007, 0.007]
    why_flat = client._path_skin_refusal(_kin_for_zs(zs_flat), _rows(len(zs_flat)), used,
                                         tip_clearance_m=0.008, body_clearance_m=0.070, skin=skin,
                                         allow_escape=True)
    assert why_flat is not None and "stays" in why_flat

    # Start at 5 mm (z=7 mm), lift past 8 mm, then dip back to 4 mm before ending high -> refused.
    zs_reenter = [0.007, 0.020, 0.006, 0.044]
    why_reenter = client._path_skin_refusal(_kin_for_zs(zs_reenter), _rows(len(zs_reenter)), used,
                                            tip_clearance_m=0.008, body_clearance_m=0.070, skin=skin,
                                            allow_escape=True)
    assert why_reenter is not None and "dips" in why_reenter

    # Clear start (12 mm over crest), dip to 6 mm -> still refused even with allow_escape=True.
    zs_clear_dip = [0.014, 0.008, 0.044]
    why_dip = client._path_skin_refusal(_kin_for_zs(zs_clear_dip), _rows(len(zs_clear_dip)), used,
                                        tip_clearance_m=0.008, body_clearance_m=0.070, skin=skin,
                                        allow_escape=True)
    assert why_dip is not None and "dips" in why_dip


def test_closeup_traj_refusal_enforces_wrist_range_and_missing_q():
    """Mutant pin + NB4: `_closeup_traj_refusal` refuses trajectories with missing `q` or any wrist pose outside
    `wrist_range_rad` even when skin clearance and guard pass."""
    model = arm_model.load("ufactory-xarm7")
    q_ok = np.array(model.rest, float)
    q_bad_wrist = np.array([0.0, 0.0, 0.0, -0.7, -0.6, -1.8, 0.0])
    tcp_high = np.eye(4)
    tcp_high[2, 3] = 0.052
    kin = SimpleNamespace(arm_model=model, joint_names=[f"xarm/joint{i}" for i in range(1, 8)],
                          fk=lambda q: tcp_high)
    passing_guard = SimpleNamespace(refusal=lambda arm, rows, *, check_tool=False: None)

    # NB4: missing `.q` must refuse rather than silently returning None.
    why_missing = client._closeup_traj_refusal(kin, SimpleNamespace(), np.eye(4), 0.012, "xarm", passing_guard)
    assert why_missing is not None and "no joint" in why_missing

    # Mutant pin: wrist_range_rad violation on a trajectory that otherwise clears skin & guard must refuse.
    assert client._closeup_traj_refusal(kin, SimpleNamespace(q=np.array([q_ok, q_ok])),
                                        np.eye(4), 0.012, "xarm", passing_guard) is None
    why_wrist = client._closeup_traj_refusal(kin, SimpleNamespace(q=np.array([q_ok, q_bad_wrist])),
                                             np.eye(4), 0.012, "xarm", passing_guard)
    assert why_wrist is not None and "wrist_range_rad" in why_wrist


def test_rest_exit_helpers_narrow_exception_handling(monkeypatch):
    """NB3: `_rest_plan_lift_exit` catches `(PlanError, ValueError)` only and `_rest_lift_solutions` catches
    `ValueError` only; unexpected programming errors propagate rather than masquerading as 'no safe exit'."""
    from tatbot_motion import PlanError

    q = np.zeros(7)
    rest = np.zeros(7)
    kin_full = SimpleNamespace(fk=lambda v: np.eye(4), jacobian=lambda v: np.zeros((6, 7)),
                               revolute=slice(None), lower=np.full(7, -3.0), upper=np.full(7, 3.0))

    # _rest_plan_lift_exit swallows PlanError/ValueError cleanly...
    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kw: (_ for _ in ()).throw(PlanError("clik stalled")))
    assert client._rest_plan_lift_exit(kin_full, q, rest, 0.3, "xarm", None, np.eye(4), None, {}) is None

    # ...but propagates unexpected TypeError.
    monkeypatch.setattr(tatbot_motion, "plan_lift", lambda **kw: (_ for _ in ()).throw(TypeError("bug")))
    with pytest.raises(TypeError, match="bug"):
        client._rest_plan_lift_exit(kin_full, q, rest, 0.3, "xarm", None, np.eye(4), None, {})

    # _rest_lift_solutions swallows ValueError cleanly...
    monkeypatch.setattr(ready, "solve_ik_5dof_seeded", lambda *a, **k: (_ for _ in ()).throw(ValueError("no ik")))
    monkeypatch.setattr(ready, "solve_ik_seeded", lambda *a, **k: (_ for _ in ()).throw(ValueError("no ik")))
    assert list(client._rest_lift_solutions(kin_full, np.eye(4), q, rest)) == []

    # ...but propagates AttributeError instead of swallowing it.
    monkeypatch.setattr(ready, "solve_ik_5dof_seeded", lambda *a, **k: (_ for _ in ()).throw(AttributeError("typo")))
    with pytest.raises(AttributeError, match="typo"):
        list(client._rest_lift_solutions(kin_full, np.eye(4), q, rest))


def test_inspect_returns_nonzero_when_rest_refuses(tmp_path, monkeypatch, capsys):
    """B1 visibility: `_inspect` returns non-zero (and reports `ok: False`, `rest_refused`) when `_rest` refuses."""
    import tatbot_description
    from tatbot_session import arm as arm_mod
    from tatbot_session import gauge

    used = np.eye(4)
    (tmp_path / "page.json").write_text(json.dumps({"used": used.tolist()}))
    (tmp_path / "program.json").write_text(json.dumps({"ops": [{"op": "stroke", "points_m": [[0.0, 0.0], [0.01, 0.0]]}]}))
    fake_cam = SimpleNamespace(serial="S", k=np.eye(3), dist=np.zeros(5), model="d405", close=lambda: None)

    class FakeArmIO:
        def __init__(self, node, arm, group):
            self.safety = {"ok": True}
            self.latched = False

        def on_joint_state(self, msg):
            pass

        def measured(self):
            return np.zeros(7)

        def wait(self, pred, timeout=2.0):
            return True

    class FakeExecutor:
        def __init__(self, num_threads=4):
            pass

        def add_node(self, node):
            pass

        def spin(self):
            pass

        def shutdown(self, timeout_sec=1.0):
            pass

    monkeypatch.setattr(inspect, "newest_run", lambda root, name: tmp_path)
    monkeypatch.setattr(config, "load_stack", lambda path=None: {"page": {"clear_m": [0.09, 0.13], "size_m": [0.1, 0.14]}})
    monkeypatch.setattr(client, "_goal_running", lambda node, arm: False)
    monkeypatch.setattr(arm_mod, "ArmIO", FakeArmIO)
    monkeypatch.setattr(client.rclpy.executors, "MultiThreadedExecutor", FakeExecutor, raising=False)
    monkeypatch.setattr(tatbot_description, "robot_description", lambda root, arms: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda xml, arm: SimpleNamespace(arm_model=arm_model.load("ufactory-xarm7")))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    monkeypatch.setattr(inspect, "camera_frame", lambda arm: "cam")
    monkeypatch.setattr(inspect, "open_wrist_camera", lambda serial: fake_cam)
    monkeypatch.setattr(gauge, "calibration_path", lambda arm: tmp_path / "missing.json")
    monkeypatch.setattr(client, "_inspect_self_gap", lambda arm, motion=None: None)
    monkeypatch.setattr(client, "_inspect_lift", lambda *a, **k: None)
    monkeypatch.setattr(client, "_inspect_views", lambda *a, **k: ([], []))
    monkeypatch.setattr(client, "_closeup", lambda *a, **k: {"resources": {}, "best_shift_m": [0.0, 0.0]})
    monkeypatch.setattr(client, "_rest", lambda *a, **k: "guard refused (keepout)")

    fake_node = SimpleNamespace(create_subscription=lambda *a, **k: None)
    args = SimpleNamespace(logs=str(tmp_path), run="", arm="xarm", serial="", poses=1, clearance=0.015, lift=0.04,
                           side_margin=None, frames=1, settle=0.0, speed=0.3, px_per_mm=10.0, rest=True, closeup=False)
    rc = client._inspect(fake_node, args)
    assert rc == 1
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["ok"] is False and "keepout" in out["rest_refused"]


def test_views_wrist_plumbs_rest_guard_skin_and_returns_nonzero_on_refusal_and_cleans_up(tmp_path, monkeypatch):
    """Mutant pin + B1 visibility + NB5: `_views_wrist` passes `guard`, `used`, `skin`, and `motion` to `_rest`,
    returns non-zero when `_rest` refuses, and shuts down its executor even if page skin parsing raises."""
    import sys

    import tatbot_description
    from tatbot_session import arm as arm_mod
    from tatbot_session import views

    skin = _forearm(crest_m=0.008)
    used = np.eye(4)
    page_rec = {"used": used.tolist(), "surface": {"field": skin.height.as_dict()}}
    fake_guard = SimpleNamespace(refusal=lambda a, r, *, check_tool=False: None, self_gap=lambda a, q: 0.05)
    fake_self_gap = lambda q: 0.05  # noqa: E731
    fake_self_gap.guard = fake_guard
    fake_motion = {"marker": "views-motion"}
    fake_cam = SimpleNamespace(serial="S", k=np.eye(3), dist=np.zeros(5), close=lambda: None)
    shutdowns = []

    class FakeArmIO:
        def __init__(self, node, arm, group):
            self.safety = {"ok": True}
            self.latched = False

        def on_joint_state(self, msg):
            pass

        def measured(self):
            return np.zeros(7)

        def wait(self, pred, timeout=2.0):
            return True

    class FakeExecutor:
        def __init__(self, num_threads=4):
            pass

        def add_node(self, node):
            pass

        def spin(self):
            pass

        def shutdown(self, timeout_sec=1.0):
            shutdowns.append(timeout_sec)

    monkeypatch.setitem(sys.modules, "wrist_cameras",
                        SimpleNamespace(mounted_for_arm=lambda root, arm: [{"role": "wrist_1", "serial": "S"}]))
    monkeypatch.setattr(client, "_goal_running", lambda node, arm: False)
    monkeypatch.setattr(arm_mod, "ArmIO", FakeArmIO)
    monkeypatch.setattr(client.rclpy.executors, "MultiThreadedExecutor", FakeExecutor, raising=False)
    monkeypatch.setattr(tatbot_description, "repo_root", lambda p=None: tmp_path)
    monkeypatch.setattr(tatbot_description, "robot_description", lambda root, arms: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics",
                        lambda xml, arm: SimpleNamespace(arm_model=arm_model.load("ufactory-xarm7"),
                                                         fk=lambda q: np.eye(4)))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: fake_motion)
    monkeypatch.setattr(config, "load_stack", lambda path=None: {"page": {"inspect": {}}})
    monkeypatch.setattr(inspect, "open_wrist_camera", lambda serial, *, depth, profile: fake_cam)
    monkeypatch.setattr(views, "plan", lambda *a, **k: [np.zeros(7)])
    monkeypatch.setattr(views, "capture", lambda *a, **k: [{"view": 0}])
    monkeypatch.setattr(client, "_inspect_self_gap", lambda arm, motion=None: fake_self_gap)
    monkeypatch.setattr(client, "_inspect_lift", lambda *a, **k: None)

    seen_rest = {}
    rest_result = [None]

    def fake_rest(*a, **k):
        seen_rest.clear()
        seen_rest.update(k)
        return rest_result[0]

    monkeypatch.setattr(client, "_rest", fake_rest)
    fake_node = SimpleNamespace(create_subscription=lambda *a, **k: None)
    args = SimpleNamespace(arm="xarm", hover=None, depth=False, frames=1, settle=0.0, speed=0.3, rest=True,
                           lift=0.04, wrist_profile="live")
    aim = {"pages": [used], "points": [(0.0, 0.0)], "run": None, "page": page_rec}

    # Case 1: `_rest` succeeds -> returns 0 and received guard, used, skin, and motion.
    meta = {}
    assert client._views_wrist(fake_node, args, aim, tmp_path, lambda p, img: None, meta) == 0
    assert seen_rest.get("guard") is fake_guard
    assert seen_rest.get("motion") is fake_motion
    assert np.allclose(seen_rest.get("used"), used)
    assert seen_rest.get("skin") is not None
    assert seen_rest["skin"].heights_over(np.array([[0.0, 0.0, 0.008]]))[0] == pytest.approx(0.0, abs=2e-4)

    # Case 2: `_rest` refuses -> `_views_wrist` returns non-zero (1).
    rest_result[0] = "guard refused (keepout)"
    assert client._views_wrist(fake_node, args, aim, tmp_path, lambda p, img: None, {}) == 1

    # Case 3 (NB5): malformed page surface field raises inside `try:` -> executor still shuts down cleanly.
    shutdowns.clear()
    bad_aim = {"pages": [used], "points": [(0.0, 0.0)], "run": None, "page": {"surface": {"field": {"bad": True}}}}
    with pytest.raises(KeyError):
        client._views_wrist(fake_node, args, bad_aim, tmp_path, lambda p, img: None, {})
    assert len(shutdowns) == 1


def test_rest_pins_lateral_margin_size_allow_escape_and_execute_failure():
    """N4 mutant pins: `REST_LATERAL_MARGIN_M` (80 mm vs 40/0 mm), `allow_escape` in `_rest_traj_refusal`, and
    `_rest` returning a non-None error string when `io.execute` fails."""
    model = arm_model.load("ufactory-xarm7")
    skin = _forearm(crest_m=0.002)  # extent +-25 mm in page x, y
    used = np.eye(4)
    args = SimpleNamespace(rest=True, speed=0.3, arm="xarm")

    # 60 mm outside +-25 mm extent -> y = -85 mm (inside 80 mm margin, outside 40 mm / 0 mm mutants) -> MUST refuse.
    tcp_60mm_out = np.eye(4)
    tcp_60mm_out[:3, 3] = [0.0, -0.085, -0.010]
    kin_60 = SimpleNamespace(arm_model=model, joint_names=[f"xarm/joint{i}" for i in range(1, 8)],
                             fk=lambda q: tcp_60mm_out)
    assert client._rest_traj_refusal(kin_60, np.zeros((3, 7)), used, "xarm", None, skin=skin) is not None
    sent = []
    io_60 = SimpleNamespace(latched=False, measured=lambda: np.zeros(7),
                            execute=lambda t: sent.append(t) or ("ok", None, ""))
    assert client._rest(io_60, kin_60, args, guard=None, used=used, skin=skin) is not None
    assert sent == []

    # allow_escape in _rest_traj_refusal: straight vertical lift from 4 mm over crest (z=6 mm) to 40 mm MUST pass.
    zs = [0.006, 0.008, 0.014, 0.028, 0.042]

    def _fk_z(q):
        pose = np.eye(4)
        pose[:3, 3] = [0.0, 0.0, float(zs[int(round(q[0]))])]
        return pose

    rows = np.zeros((len(zs), 7))
    rows[:, 0] = np.arange(len(zs), dtype=float)
    assert client._rest_traj_refusal(SimpleNamespace(fk=_fk_z), rows, used, "xarm", None, skin=skin) is None

    # Failed io.execute in _rest MUST return a non-None error string.
    tcp_high = np.eye(4)
    tcp_high[:3, 3] = [0.0, 0.0, 0.10]
    kin_hi = SimpleNamespace(arm_model=model, joint_names=[f"xarm/joint{i}" for i in range(1, 8)],
                             fk=lambda q: tcp_high)
    io_fail = SimpleNamespace(latched=False, measured=lambda: np.zeros(7),
                              execute=lambda t: ("aborted", None, "controller fault"))
    err = client._rest(io_fail, kin_hi, args, guard=None, used=used, skin=skin)
    assert err is not None and "aborted" in err


def test_views_writes_views_json_even_when_rest_refuses(tmp_path, monkeypatch, capsys):
    """N3: when `_views_wrist` captures frames and `_rest` refuses, `_views` still writes `views.json` (with
    captured poses, cameras, and `rest_refused`) before returning non-zero."""
    import sys

    import tatbot_description
    from tatbot_session import arm as arm_mod
    from tatbot_session import views

    used = np.eye(4)
    fake_cam = SimpleNamespace(serial="S1", k=np.eye(3), dist=np.zeros(5), close=lambda: None)

    class FakeArmIO:
        def __init__(self, node, arm, group):
            self.safety = {"ok": True}
            self.latched = False

        def on_joint_state(self, msg):
            pass

        def measured(self):
            return np.zeros(7)

        def wait(self, pred, timeout=2.0):
            return True

    class FakeExecutor:
        def __init__(self, num_threads=4):
            pass

        def add_node(self, node):
            pass

        def spin(self):
            pass

        def shutdown(self, timeout_sec=1.0):
            pass

    out_dir = tmp_path / "cap1"
    monkeypatch.setattr(client, "_views_page",
                        lambda a: {"points": [(0.0, 0.0)], "pages": [used], "run": tmp_path / "R1", "page": {}})
    monkeypatch.setitem(sys.modules, "wrist_cameras",
                        SimpleNamespace(mounted_for_arm=lambda root, arm: [{"role": "wrist_1", "serial": "S1"}]))
    monkeypatch.setattr(client, "_goal_running", lambda node, arm: False)
    monkeypatch.setattr(arm_mod, "ArmIO", FakeArmIO)
    monkeypatch.setattr(client.rclpy.executors, "MultiThreadedExecutor", FakeExecutor, raising=False)
    monkeypatch.setattr(tatbot_description, "repo_root", lambda p=None: tmp_path)
    monkeypatch.setattr(tatbot_description, "robot_description", lambda root, arms: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics",
                        lambda xml, arm: SimpleNamespace(arm_model=arm_model.load("ufactory-xarm7"),
                                                         fk=lambda q: np.eye(4)))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    monkeypatch.setattr(config, "load_stack", lambda path=None: {"page": {"inspect": {}}})
    monkeypatch.setattr(inspect, "open_wrist_camera", lambda serial, depth=False, **kw: fake_cam)
    monkeypatch.setattr(views, "plan", lambda *a, **k: [np.zeros(7)])
    monkeypatch.setattr(views, "capture", lambda *a, **k: [{"view": 0, "xy_m": [0.0, 0.0]}])
    monkeypatch.setattr(client, "_inspect_self_gap", lambda arm, motion=None: None)
    monkeypatch.setattr(client, "_inspect_lift", lambda *a, **k: None)
    monkeypatch.setattr(client, "_rest", lambda *a, **k: "guard refused (keepout)")

    fake_node = SimpleNamespace(create_subscription=lambda *a, **k: None)
    args = SimpleNamespace(out=str(out_dir), points="0,0", run="", logs=str(tmp_path), arm="xarm", frames=1,
                           settle=0.0, speed=0.3, lift=0.04, rest=True, hover=None, overhead=False,
                           wrist=True, depth=False, wrist_profile="precision")
    rc = client._views(fake_node, args)
    assert rc == 1
    written = json.loads((out_dir / "views.json").read_text())
    assert written["views"] == [{"view": 0, "xy_m": [0.0, 0.0]}]
    assert "wrist_1" in written["cameras"] and written["wrist_profile"] == "precision"
    assert "keepout" in written["rest_refused"]
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["ok"] is False and "keepout" in summary["rest_refused"]


def test_real_kinematics_rest_low_start_lifts_vertically_without_sideways_drag(tmp_path):
    """N1 real-kinematics regression: starting near/touching skin (<= 4 mm) lifts straight vertically first
    (< 1 mm sideways travel before 8 mm clear) rather than dragging sideways on the direct joint move."""
    from tatbot_motion import load_motion
    from tatbot_motion.surface import PageSurface
    from tatbot_session import curved, geometry

    kin, guard = _real_xarm_kin_and_guard(tmp_path)
    motion = load_motion()
    rest = np.array(kin.arm_model.rest, float)

    radius = 0.083
    used = np.eye(4)
    used[:3, 3] = [0.358, 0.047, 0.080]
    skin = PageSurface(used, _dome_page_surface(radius))
    base = ready.pen_heading(kin, used, [0.09, 0.134], 0.010, ready.default_seed(kin), lean_rad=ready.LEAN_RAD)
    assert base is not None

    for start_gap_m in (0.0, 0.004):
        stand = curved.over_field(skin, used, (0.0, 0.0), start_gap_m)
        q0 = ready.solve_ik_seeded(kin, geometry.tool_down_pose(used, (0.0, 0.0), stand, base),
                                   ready.default_seed(kin))
        # Direct joint move drags sideways across skin and MUST be refused by _rest_traj_refusal.
        direct = ready.joint_move(kin.joint_names, q0, rest, max_rad_s=0.3, rate_hz=100.0, kin=kin)
        direct_why = client._rest_traj_refusal(kin, direct.q, used, "xarm", guard, skin=skin)
        assert direct_why is not None and "slides" in direct_why

        sent = []
        io = SimpleNamespace(latched=False, measured=lambda q0=q0: q0.copy(),
                             execute=lambda t, sent=sent: sent.append(t) or ("ok", None, ""))
        args = SimpleNamespace(rest=True, speed=0.3, arm="xarm")
        assert client._rest(io, kin, args, guard=guard, used=used, skin=skin, motion=motion) is None
        assert len(sent) == 1 and np.allclose(sent[0].q[-1], rest)
        h = skin.heights_over(sent[0].tip)
        k = int(np.argmax(h >= client.REST_TIP_CLEARANCE_M))
        lateral_mm = float(np.max(np.linalg.norm(((sent[0].tip[:k + 1] - sent[0].tip[0]) @ used[:3, :3])[:, :2],
                                                 axis=1)) * 1e3)
        assert lateral_mm < 1.0, f"start_gap={start_gap_m * 1e3:.1f} mm dragged {lateral_mm:.2f} mm sideways"
        assert guard.refusal("xarm", sent[0].q, check_tool=True) is None


@pytest.mark.parametrize("tilt_deg", [-20.0, 0.0])
def test_real_kinematics_rest_clears_continuing_limb_past_page_via_bridge_exit(tmp_path, tilt_deg):
    """N2 real-kinematics regression: a 45 mm radius limb continuing +-200 mm past the page along page y
    (where the old bounded exit clipped up to -43 mm) is cleared by the lifted/bridge or elevated-rest exit,
    including under the overhead boom (`d555_housing`) at -20 deg."""
    from tatbot_motion import load_motion
    from tatbot_session import geometry

    kin, guard = _real_xarm_kin_and_guard(tmp_path)
    motion = load_motion()
    rest = np.array(kin.arm_model.rest, float)

    a = np.radians(tilt_deg)
    used = np.eye(4)
    used[:3, :3] = [[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]]
    used[:3, 3] = [0.36, 0.08, 0.11]
    base = ready.pen_heading(kin, used, [0.09, 0.134], 0.010, ready.default_seed(kin), lean_rad=ready.LEAN_RAD)
    assert base is not None
    q0 = ready.solve_ik_seeded(kin, geometry.tool_down_pose(used, (0.0, 0.0), 0.040, base), ready.default_seed(kin))

    sent = []
    io = SimpleNamespace(latched=False, measured=lambda: q0.copy(), execute=lambda t: sent.append(t) or ("ok", None, ""))
    args = SimpleNamespace(rest=True, speed=0.3, arm="xarm")
    assert client._rest(io, kin, args, guard=guard, used=used, skin=None, motion=motion) is None
    assert len(sent) == 1 and np.allclose(sent[0].q[-1], rest)
    assert guard.refusal("xarm", sent[0].q, check_tool=True) is None
    local = (sent[0].tip - used[:3, 3]) @ used[:3, :3]
    axis_pts = np.zeros_like(local)
    axis_pts[:, 1] = np.clip(local[:, 1], -0.20, 0.20)
    axis_pts[:, 2] = -0.045
    min_limb_gap_mm = float((np.linalg.norm(local - axis_pts, axis=1) - 0.045).min() * 1e3)
    assert min_limb_gap_mm >= 10.0, f"tilt={tilt_deg} clipped limb: min gap {min_limb_gap_mm:.1f} mm"


def test_real_kinematics_rest_under_boom_elevated_rest_and_base_swing_exits(tmp_path):
    """Under the boom camera (`d555_housing`): (a) the -20 deg tilted-page hold exits cleanly via an elevated rest
    waypoint over `rest`'s xy and higher than `rest`'s z, and (b) a far-branch hold whose elevated rest is skipped by
    `transit.needs_tuck` exits cleanly via a pure base-joint swing toward `rest`'s azimuth before finishing at `rest`."""
    from tatbot_motion import load_motion
    from tatbot_session import geometry, transit

    kin, guard = _real_xarm_kin_and_guard(tmp_path)
    motion = load_motion()
    rest = np.array(kin.arm_model.rest, float)
    rest_tip = kin.fk(rest)[:3, 3]
    args = SimpleNamespace(rest=True, speed=0.3, arm="xarm")

    # (a) The panel blocks the preferred extended-limb route. The fallback clears the actual page.
    # Requiring clearance across the extended region must refuse the fallback.
    a = np.radians(-20.0)
    used = np.eye(4)
    used[:3, :3] = [[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]]
    used[:3, 3] = [0.36, 0.08, 0.11]
    base = ready.pen_heading(kin, used, [0.09, 0.134], 0.010, ready.default_seed(kin), lean_rad=ready.LEAN_RAD)
    q0 = ready.solve_ik_seeded(kin, geometry.tool_down_pose(used, (0.0, 0.0), 0.040, base), ready.default_seed(kin))

    way_elev = client._rest_elevated_rest_exit(kin, q0, rest, 0.3, "xarm", guard, used, None, prefer_extended=True)
    assert way_elev is not None
    assert np.allclose(way_elev.q[-1], rest)
    assert guard.refusal("xarm", way_elev.q, check_tool=True) is None
    assert not client._rest_extended_clear(kin, way_elev.q, used, rest)
    assert client._rest_elevated_rest_exit(kin, q0, rest, 0.3, "xarm", guard, used, None, require_extended=True) is None
    over_rest_xy = np.linalg.norm(way_elev.tip[:, :2] - rest_tip[:2], axis=1) < 0.010
    assert float(np.max(way_elev.tip[over_rest_xy, 2])) > float(rest_tip[2]) + 0.080

    # (b) Far-branch hold under d555_housing: elevated rest skips branch flip, base swing exits cleanly to rest.
    raised_far = np.array([2.528546, -1.306324, -1.427481, 1.359505, 1.840748, -1.659619, 1.035101])
    assert client._rest_elevated_rest_exit(kin, raised_far, rest, 0.3, "xarm", guard, None, None) is None
    # This historical start is inside the camera allowance and the proposed sweep penetrates it further.
    assert client._rest_base_swing_exit(kin, raised_far, rest, 0.3, "xarm", guard, None, None) is None
    # Test the same branch starting clear of the camera.
    raised_far[0] -= 0.5
    way_swing = client._rest_base_swing_exit(kin, raised_far, rest, 0.3, "xarm", guard, None, None)
    assert way_swing is not None
    assert np.allclose(way_swing.q[-1], rest)
    assert guard.refusal("xarm", way_swing.q, check_tool=True) is None
    base_j = list(kin.arm_model.of_roles("base"))[0]
    other_j = [j for j in range(kin.n) if j != base_j]
    # First leg moves only the base joint (pure base-joint yaw swing).
    moved_base = np.abs(way_swing.q[:, base_j] - raised_far[base_j]) > 0.2
    pure_swing_rows = moved_base & np.all(np.abs(way_swing.q[:, other_j] - raised_far[other_j]) < 1e-4, axis=1)
    assert bool(np.any(pure_swing_rows))
    assert transit.needs_tuck(kin, raised_far, rest) is not None

    sent = []
    io = SimpleNamespace(latched=False, measured=lambda: raised_far.copy(),
                         execute=lambda t: sent.append(t) or ("ok", None, ""))
    assert client._rest(io, kin, args, guard=guard, used=None, skin=None, motion=motion) is None
    assert len(sent) == 1 and np.allclose(sent[0].q[-1], rest)
    assert guard.refusal("xarm", sent[0].q, check_tool=True) is None


def test_rest_elevated_and_base_swing_refuse_on_obstacle_and_low_start_lateral_drag(tmp_path, monkeypatch):
    """Safety/refusal pins: (a) when an obstacle blocks existing, elevated-rest, base-swing, and tucked exits,
    `_rest` refuses and holds in place; (b) from a low start (`<= 4 mm` over skin) whose vertical lifts are blocked,
    elevated-rest and base-swing are refused for sideways drag (`REST_ESCAPE_MAX_LATERAL_M`) and `_rest` holds;
    (c) `transit.elevated_rest_candidates` swallows `ValueError` only and propagates `AttributeError`."""
    from tatbot_motion import load_motion
    from tatbot_motion.surface import PageSurface
    from tatbot_session import curved, geometry, transit

    kin, guard = _real_xarm_kin_and_guard(tmp_path)
    motion = load_motion()
    rest = np.array(kin.arm_model.rest, float)
    args = SimpleNamespace(rest=True, speed=0.3, arm="xarm")

    # (a) Guard blocking every trajectory refuses cleanly with zero motion.
    a = np.radians(-20.0)
    used = np.eye(4)
    used[:3, :3] = [[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]]
    used[:3, 3] = [0.36, 0.08, 0.11]
    base = ready.pen_heading(kin, used, [0.09, 0.134], 0.010, ready.default_seed(kin), lean_rad=ready.LEAN_RAD)
    q0 = ready.solve_ik_seeded(kin, geometry.tool_down_pose(used, (0.0, 0.0), 0.040, base), ready.default_seed(kin))

    blocking_guard = SimpleNamespace(refusal=lambda arm, rows, *, check_tool=False: "blocked by obstacle")
    sent = []
    io = SimpleNamespace(latched=False, measured=lambda: q0.copy(), execute=lambda t: sent.append(t) or ("ok", None, ""))
    err = client._rest(io, kin, args, guard=blocking_guard, used=used, skin=None, motion=motion)
    assert err is not None and "blocked by obstacle" in err
    assert sent == []

    # (b) Low start over curved dome skin with vertical lifts blocked: elevated-rest and base-swing MUST be refused
    #     by REST_ESCAPE_MAX_LATERAL_M rather than dragging sideways across skin.
    used_dome = np.eye(4)
    used_dome[:3, 3] = [0.358, 0.047, 0.080]
    skin = PageSurface(used_dome, _dome_page_surface(0.083))
    base_dome = ready.pen_heading(kin, used_dome, [0.09, 0.134], 0.010,
                                  ready.default_seed(kin), lean_rad=ready.LEAN_RAD)
    stand = curved.over_field(skin, used_dome, (0.0, 0.0), 0.002)
    q_low = ready.solve_ik_seeded(kin, geometry.tool_down_pose(used_dome, (0.0, 0.0), stand, base_dome),
                                  ready.default_seed(kin))
    # Refuse any trajectory that rises above start_z + 15 mm while staying over the page (blocking all vertical lifts
    # and folded-tuck lifts so only lateral-escape candidates remain).
    start_tip = kin.fk(q_low)[:3, 3]

    def ceiling_over_page(arm, rows, *, check_tool=False):
        if (why := guard.refusal(arm, rows, check_tool=check_tool)) is not None:
            return why
        for q_row in client._stride_joint_rows(rows):
            tip = kin.fk(q_row)[:3, 3]
            if np.linalg.norm(tip[:2] - start_tip[:2]) < 0.030 and tip[2] > start_tip[2] + 0.015:
                return "ceiling over page"
        return None

    ceil_guard = SimpleNamespace(refusal=ceiling_over_page)
    assert client._rest_elevated_rest_exit(kin, q_low, rest, 0.3, "xarm", ceil_guard, used_dome, skin) is None
    assert client._rest_base_swing_exit(kin, q_low, rest, 0.3, "xarm", ceil_guard, used_dome, skin) is None
    sent.clear()
    io_low = SimpleNamespace(latched=False, measured=lambda: q_low.copy(),
                             execute=lambda t: sent.append(t) or ("ok", None, ""))
    err_low = client._rest(io_low, kin, args, guard=ceil_guard, used=used_dome, skin=skin, motion=motion)
    assert err_low is not None and "slides" in err_low
    assert sent == []

    # (c) Narrow exception handling in transit.elevated_rest_candidates.
    monkeypatch.setattr(ready, "solve_ik_seeded", lambda *a, **k: (_ for _ in ()).throw(ValueError("no ik")))
    assert list(transit.elevated_rest_candidates(kin, q0, rest, (0.0, 0.05), five_dof=False)) == []
    monkeypatch.setattr(ready, "solve_ik_seeded", lambda *a, **k: (_ for _ in ()).throw(AttributeError("typo")))
    with pytest.raises(AttributeError, match="typo"):
        list(transit.elevated_rest_candidates(kin, q0, rest, (0.0, 0.05), five_dof=False))


class _StubLandExecutor:
    def __init__(self, num_threads=4):
        pass

    def add_node(self, node):
        pass

    def remove_node(self, node):
        pass

    def spin(self):
        pass

    def shutdown(self, timeout_sec=1.0):
        pass


def _make_stub_land_io(cur_q, events):
    class _StubLandArmIO:
        def __init__(self, node, arm, group):
            self.safety = {"ok": True}
            self.latched = False

        def on_joint_state(self, msg):
            pass

        def measured(self):
            return cur_q[0].copy()

        def wait(self, pred, timeout=2.0):
            return True

        def execute(self, traj):
            events.append(("execute", traj))
            cur_q[0] = np.array(traj.q[-1], float)
            return "ok", None, ""

    return _StubLandArmIO


def _patch_land_harness(monkeypatch, kin, motion, guard, cur_q, safety_state, events):
    """Patch ROS plumbing for `client._land` tests; records `('execute', traj)` and `('hw_land', goal)` in `events`."""
    import tatbot_description
    from tatbot_session import arm as arm_mod

    sg = lambda q: guard.self_gap("xarm", q) if hasattr(guard, "self_gap") else 0.05  # noqa: E731
    sg.guard = guard
    monkeypatch.setattr(client, "_goal_running", lambda node, arm: False)
    monkeypatch.setattr(client, "_safety", lambda node, arm, timeout_s=2.0: safety_state[0])
    monkeypatch.setattr(arm_mod, "ArmIO", _make_stub_land_io(cur_q, events))
    monkeypatch.setattr(client.rclpy.executors, "MultiThreadedExecutor", _StubLandExecutor, raising=False)
    monkeypatch.setattr(tatbot_description, "robot_description", lambda root, arms: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics", lambda xml, arm: kin)
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: motion)
    monkeypatch.setattr(client, "_inspect_self_gap", lambda arm, m=None: sg)
    monkeypatch.setattr(client, "Land",
                        SimpleNamespace(Goal=lambda arms=(), clear_of_skin=False: SimpleNamespace(
                            arms=list(arms), clear_of_skin=bool(clear_of_skin))))
    monkeypatch.setattr(client, "_run_goal",
                        lambda node, kind, name, goal, fb=None: (
                            events.append(("hw_land", goal)),
                            (True, SimpleNamespace(landed=[True], message="xarm: landed"), False),
                        )[1])
    return SimpleNamespace(create_subscription=lambda *a, **k: "sub", destroy_subscription=lambda s: None)


def test_client_land_guards_exit_refuses_without_hw_land_and_skips_when_at_rest(tmp_path, monkeypatch, capsys):
    """NB2 unit pins for guarded `client land`: skips pre-move when already at rest or landed/latched,
    refuses without calling hardware `Land` when `_rest` refuses or explicit `--run` is missing, and runs
    guarded `_rest` before hardware `Land(clear_of_skin=True)` when away from rest."""
    model = arm_model.load("ufactory-xarm7")
    rest = np.array(model.rest, float)
    away = rest + np.array([0.3, 0.2, 0.0, -0.1, 0.0, 0.0, 0.0])
    cur_q = [rest.copy()]
    safety_state = [SimpleNamespace(landed=False, latched=False, controller_error=False)]
    events, rest_calls, rest_answer = [], [], [None]
    fake_guard = SimpleNamespace(refusal=lambda *a, **k: None)
    kin = SimpleNamespace(arm_model=model, fk=lambda q: np.eye(4))
    fake_node = _patch_land_harness(monkeypatch, kin, {"marker": "m"}, fake_guard, cur_q, safety_state, events)
    monkeypatch.setattr(client, "_rest", lambda *a, **k: rest_calls.append(k) or rest_answer[0])
    base_args = SimpleNamespace(arm="xarm", run="", logs=str(tmp_path), speed=0.3)

    # (a) Already at rest -> invokes hardware Land directly with clear_of_skin=True, no _rest call.
    assert client._land(fake_node, base_args) == 0
    assert rest_calls == []
    assert [e[0] for e in events] == ["hw_land"]
    assert events[0][1].clear_of_skin is True

    # (b) Away from rest, no page.json under logs (B1) -> skips pre-move, delegates Land(clear_of_skin=False).
    events.clear()
    cur_q[0] = away.copy()
    assert client._land(fake_node, base_args) == 0
    assert rest_calls == []
    assert [e[0] for e in events] == ["hw_land"]
    assert events[0][1].clear_of_skin is False

    # (b2) Away from rest with usable page.json and guard -> runs _rest, verifies rest, sends clear_of_skin=True.
    run_dir = tmp_path / "ros-draw" / "20261215T000000Z-n-aaaa"
    run_dir.mkdir(parents=True)
    (run_dir / "page.json").write_text(json.dumps({"used": np.eye(4).tolist()}))

    def fake_rest_move(*a, **k):
        rest_calls.append(k)
        if rest_answer[0] is None:
            cur_q[0] = rest.copy()
        return rest_answer[0]

    monkeypatch.setattr(client, "_rest", fake_rest_move)
    events.clear()
    cur_q[0] = away.copy()
    assert client._land(fake_node, base_args) == 0
    assert len(rest_calls) == 1
    assert rest_calls[0]["guard"] is fake_guard
    assert rest_calls[0]["used"] is not None
    assert [e[0] for e in events] == ["hw_land"]
    assert events[0][1].clear_of_skin is True

    # (c) Away from rest, newest page.json present, _rest refuses -> returns 1 and NEVER calls hardware Land.
    events.clear()
    rest_calls.clear()
    cur_q[0] = away.copy()
    rest_answer[0] = "tip dips below page plane"
    assert client._land(fake_node, base_args) == 1
    assert len(rest_calls) == 1
    assert rest_calls[0]["used"] is not None
    assert events == []
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["ok"] is False
    assert "page plane" in out["refused"]

    # (d) Explicit --run missing -> refuses cleanly and NEVER calls hardware Land.
    events.clear()
    rest_calls.clear()
    rest_answer[0] = None
    bad_run_args = SimpleNamespace(arm="xarm", run="missing-run", logs=str(tmp_path), speed=0.3)
    assert client._land(fake_node, bad_run_args) == 1
    assert rest_calls == []
    assert events == []

    # (e) Latched arm -> delegates to hardware/session Land with clear_of_skin=False (preserves snag recovery).
    events.clear()
    safety_state[0] = SimpleNamespace(landed=False, latched=True, controller_error=False)
    assert client._land(fake_node, base_args) == 0
    assert rest_calls == []
    assert [e[0] for e in events] == ["hw_land"]
    assert events[0][1].clear_of_skin is False

    # (f) Already landed -> skips pre-move and calls hardware Land directly.
    events.clear()
    safety_state[0] = SimpleNamespace(landed=True, latched=False, controller_error=False)
    assert client._land(fake_node, base_args) == 0
    assert rest_calls == []
    assert [e[0] for e in events] == ["hw_land"]


def _dome_page_surface(radius: float = 0.083, n: int = 9):
    from tatbot_motion.surface import fit_height

    xs = np.linspace(-0.048, 0.048, n)
    grid = np.stack(np.meshgrid(xs, xs), -1).reshape(-1, 2)
    heights = np.sqrt(np.maximum(radius ** 2 - np.sum(grid ** 2, axis=1), 1e-6)) - radius
    return fit_height(np.c_[grid, heights], np.ones(len(grid)))


def _shift_tilt_page(base_page, dz: float, tilt_deg: float):
    a = np.radians(tilt_deg)
    rot = np.eye(4)
    rot[:3, :3] = [[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]]
    o = base_page[:3, 3]
    s_to, s_from = np.eye(4), np.eye(4)
    s_to[:3, 3], s_from[:3, 3] = o + [0.0, 0.0, dz], -o
    delta = s_to @ rot @ s_from
    return delta, delta @ base_page


def test_real_kinematics_client_land_avoids_scalp_strike_and_clears_raised_tilted_domes(tmp_path, monkeypatch):
    """NB2 real-kinematics regression: `client land` executes a safe lifted exit to `rest` before calling
    hardware `Land` on (a) a shifted-dome lift pose where direct lift->rest strikes the scalp and (b) raised
    (+30 mm) and tilted (-10 deg) 83 mm scalp dome pages."""
    from tatbot_motion import load_motion
    from tatbot_motion.surface import PageSurface
    from tatbot_session import geometry

    kin, guard = _real_xarm_kin_and_guard(tmp_path)
    motion = load_motion()
    rest = np.array(kin.arm_model.rest, float)
    events, cur_q = [], [rest.copy()]
    safety_state = [SimpleNamespace(landed=False, latched=False, controller_error=False)]
    fake_node = _patch_land_harness(monkeypatch, kin, motion, guard, cur_q, safety_state, events)

    # (a) Shifted dome lift pose where direct lift -> rest dives > 50 mm below the page plane.
    used_shift = np.eye(4)
    used_shift[:3, 3] = [0.24, 0.14, 0.06]
    base_shift = ready.pen_heading(kin, used_shift, [0.09, 0.134], 0.010,
                                   ready.default_seed(kin), lean_rad=ready.LEAN_RAD)
    q_shift = ready.solve_ik_seeded(kin, geometry.tool_down_pose(used_shift, (0.0, 0.0), 0.040, base_shift),
                                    ready.default_seed(kin))
    direct_shift = ready.joint_move(kin.joint_names, q_shift, rest, max_rad_s=0.3, rate_hz=100.0, kin=kin)
    assert float(np.min((direct_shift.tip - used_shift[:3, 3]) @ used_shift[:3, 2])) < -0.050

    log_a = tmp_path / "logs_a"
    run_a = log_a / "ros-draw" / "20261215T010000Z-n-aaaa"
    run_a.mkdir(parents=True)
    (run_a / "page.json").write_text(json.dumps({"used": used_shift.tolist()}))
    cur_q[0] = q_shift.copy()
    events.clear()
    assert client._land(fake_node, SimpleNamespace(arm="xarm", run="", logs=str(log_a), speed=0.3)) == 0
    assert [e[0] for e in events] == ["execute", "hw_land"]
    traj_a = events[0][1]
    assert np.allclose(traj_a.q[-1], rest)
    assert client._rest_traj_refusal(kin, traj_a.q, used_shift, "xarm", guard) is None
    assert guard.refusal("xarm", traj_a.q, check_tool=True) is None
    assert events[1][1].clear_of_skin is True

    # (b) Raised (+30 mm) and tilted (-10 deg) 83 mm scalp dome pages.
    radius = 0.083
    dome_hf = _dome_page_surface(radius)
    base_page = np.eye(4)
    base_page[:3, 3] = [0.358, 0.047, 0.080]
    base_heading = ready.pen_heading(kin, base_page, [0.09, 0.134], 0.010,
                                     ready.default_seed(kin), lean_rad=ready.LEAN_RAD)
    for idx, (dz, tilt_deg) in enumerate(((0.030, 0.0), (0.0, -10.0))):
        delta, used = _shift_tilt_page(base_page, dz, tilt_deg)
        skin = PageSurface(used, dome_hf)
        dome_centre = (used @ np.array([0.0, 0.0, -radius, 1.0]))[:3]
        log_b = tmp_path / f"logs_b_{idx}"
        run_b = log_b / "ros-draw" / f"20261215T02000{idx}Z-n-bbbb"
        run_b.mkdir(parents=True)
        (run_b / "page.json").write_text(json.dumps({"used": used.tolist(),
                                                     "surface": {"field": skin.height.as_dict()}}))
        cur_q[0] = ready.solve_ik_seeded(kin, geometry.tool_down_pose(used, (0.0, 0.0), 0.040, delta @ base_heading),
                                         ready.default_seed(kin))
        events.clear()
        assert client._land(fake_node, SimpleNamespace(arm="xarm", run="", logs=str(log_b), speed=0.3)) == 0
        assert [e[0] for e in events] == ["execute", "hw_land"]
        assert np.allclose(events[0][1].q[-1], rest)
        assert float(np.min(np.linalg.norm(events[0][1].tip - dome_centre, axis=1) - radius)) >= 0.015
        assert guard.refusal("xarm", events[0][1].q, check_tool=True) is None
        assert events[1][1].clear_of_skin is True


def _setup_land_unit(tmp_path, monkeypatch):
    """Lightweight harness for B1-B4 and mutant-pin unit tests on `client._land`."""
    from tatbot_session import lease

    monkeypatch.setattr(lease, "IN_CAP_DIR", tmp_path / "cap_state")
    model = arm_model.load("ufactory-xarm7")
    rest = np.array(model.rest, float)
    away = rest + np.array([0.3, 0.2, 0.0, -0.1, 0.0, 0.0, 0.0])
    cur_q = [away.copy()]
    safety_state = [SimpleNamespace(landed=False, latched=False, controller_error=False)]
    events, rest_calls = [], []
    guard = SimpleNamespace(refusal=lambda *a, **k: None)
    kin = SimpleNamespace(arm_model=model, fk=lambda q: np.eye(4))
    node = _patch_land_harness(monkeypatch, kin, {"marker": "m"}, guard, cur_q, safety_state, events)
    monkeypatch.setattr(client, "_rest", lambda *a, **k: (rest_calls.append(k), cur_q.__setitem__(0, rest.copy()))[0])
    return rest, away, cur_q, safety_state, events, rest_calls, node


def _write_page(logs, wf, rid, rec, mtime_s=None):
    import os

    run_dir = logs / wf / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    pfile = run_dir / "page.json"
    pfile.write_text(json.dumps(rec))
    if mtime_s is not None:
        os.utime(pfile, (mtime_s, mtime_s))
    return run_dir


def test_client_land_b1_stale_missing_page_missing_guard_and_resumed_recency(tmp_path, monkeypatch, capsys):
    """B1 + R2 + mutant pins: pre-move runs ONLY with both loaded guard and usable latest closed page;
    stale/incomplete/running newest run never falls back to older run; startup prune bumping old meta.json/dir
    mtime never outranks newer runs; resumed run beats newer-named run; ros-touch runs are considered."""
    import os

    _, away, cur_q, _, events, rest_calls, node = _setup_land_unit(tmp_path, monkeypatch)
    old_used, new_used = np.eye(4), np.eye(4)
    old_used[:3, 3] = [0.36, 0.08, 0.07]
    new_used[:3, 3] = [0.36, 0.08, 0.11]

    # (1) Newest run has incomplete page.json ({}) while older run has valid `used` -> delegate clear_of_skin=False.
    logs1 = tmp_path / "stale"
    _write_page(logs1, "ros-draw", "20261214T010000Z-n-aaaa", {"used": old_used.tolist()}, mtime_s=1_797_210_100)
    _write_page(logs1, "ros-draw", "20261215T010000Z-n-bbbb", {}, mtime_s=1_797_296_500)
    assert client._land(node, SimpleNamespace(arm="xarm", run="", logs=str(logs1), speed=0.3)) == 0
    assert rest_calls == [] and [e[0] for e in events] == ["hw_land"] and events[0][1].clear_of_skin is False

    # (2) Both runs have usable `used`: newest wins (kills oldest-page mutant).
    logs2 = tmp_path / "two_valid"
    _write_page(logs2, "ros-draw", "20261214T010000Z-n-aaaa", {"used": old_used.tolist()}, mtime_s=1_797_210_100)
    _write_page(logs2, "ros-draw", "20261215T010000Z-n-bbbb", {"used": new_used.tolist()}, mtime_s=1_797_296_500)
    events.clear()
    cur_q[0] = away.copy()
    assert client._land(node, SimpleNamespace(arm="xarm", run="", logs=str(logs2), speed=0.3)) == 0
    assert len(rest_calls) == 1 and np.allclose(rest_calls[0]["used"], new_used)
    assert events[0][1].clear_of_skin is True

    # (3) Resumed older-named run with newer activity mtime beats newer-named run (kills name-only mutant).
    logs3 = tmp_path / "resumed"
    _write_page(logs3, "ros-draw", "20261214T010000Z-n-aaaa", {"used": old_used.tolist()}, mtime_s=1_797_300_500)
    _write_page(logs3, "ros-draw", "20261215T010000Z-n-bbbb", {"used": new_used.tolist()}, mtime_s=1_797_296_500)
    events.clear()
    rest_calls.clear()
    cur_q[0] = away.copy()
    assert client._land(node, SimpleNamespace(arm="xarm", run="", logs=str(logs3), speed=0.3)) == 0
    assert len(rest_calls) == 1 and np.allclose(rest_calls[0]["used"], old_used)

    # (4) Missing guard even with valid latest page -> delegate clear_of_skin=False, zero pre-move.
    orig_sg = client._inspect_self_gap
    monkeypatch.setattr(client, "_inspect_self_gap", lambda arm, m=None: None)
    events.clear()
    rest_calls.clear()
    cur_q[0] = away.copy()
    assert client._land(node, SimpleNamespace(arm="xarm", run="", logs=str(logs2), speed=0.3)) == 0
    assert rest_calls == [] and [e[0] for e in events] == ["hw_land"] and events[0][1].clear_of_skin is False
    monkeypatch.setattr(client, "_inspect_self_gap", orig_sg)

    # (5) Explicit --run pointing to incomplete page.json fails closed (exit 1, no Land).
    events.clear()
    cur_q[0] = away.copy()
    assert client._land(node, SimpleNamespace(arm="xarm", run="20261215T010000Z-n-bbbb",
                                              logs=str(logs1), speed=0.3)) == 1
    assert rest_calls == [] and events == []

    # (6) ros-touch runs are considered alongside ros-draw (kills ros-touch ignored mutant).
    logs_touch = tmp_path / "touch_newer"
    _write_page(logs_touch, "ros-draw", "20261214T010000Z-n-aaaa", {"used": old_used.tolist()}, mtime_s=1_797_210_100)
    _write_page(logs_touch, "ros-touch", "20261215T010000Z-n-tttt", {"used": new_used.tolist()}, mtime_s=1_797_296_500)
    events.clear()
    rest_calls.clear()
    cur_q[0] = away.copy()
    assert client._land(node, SimpleNamespace(arm="xarm", run="", logs=str(logs_touch), speed=0.3)) == 0
    assert len(rest_calls) == 1 and np.allclose(rest_calls[0]["used"], new_used)

    # (7) R2a: old run whose meta.json and directory mtime were bumped by startup prune stays older than newer runs,
    #     including a brand-new incomplete run that crashed before writing run.jsonl/ledger.jsonl/page.json.
    logs_prune = tmp_path / "pruned"
    old_dir = _write_page(logs_prune, "ros-draw", "20261130T010000Z-n-0000", {"used": old_used.tolist()},
                          mtime_s=1_796_000_400)
    for fname in ("run.jsonl", "ledger.jsonl"):
        f = old_dir / fname
        f.write_text("{}\n")
        os.utime(f, (1_796_000_400, 1_796_000_400))
    # Simulate startup prune rewriting meta.json + bumping dir mtime to a future timestamp (1_800_000_000).
    meta_old = old_dir / "meta.json"
    meta_old.write_text(json.dumps({"status": "ok", "pruned_media": True}))
    os.utime(meta_old, (1_800_000_000, 1_800_000_000))
    os.utime(old_dir, (1_800_000_000, 1_800_000_000))
    # Newer incomplete run with ONLY meta.json (crashed before run.jsonl/ledger.jsonl/page.json): beats pruned old run.
    new_inc = logs_prune / "ros-draw" / "20261215T020000Z-n-eeee"
    new_inc.mkdir(parents=True)
    (new_inc / "meta.json").write_text(json.dumps({"status": "running"}))
    events.clear()
    rest_calls.clear()
    cur_q[0] = away.copy()
    assert client._land(node, SimpleNamespace(arm="xarm", run="", logs=str(logs_prune), speed=0.3)) == 0
    assert rest_calls == [] and [e[0] for e in events] == ["hw_land"] and events[0][1].clear_of_skin is False

    # (8) R2b: resumed run with meta.json status=="running" (or corrupt/non-dict meta.json) and leftover page.json
    #     delegates when --run is omitted and refuses cleanly when --run is explicit; closed meta.json still pre-moves.
    for tag, meta_text in (("running", json.dumps({"status": "running"})), ("corrupt", "{bad"), ("list", "[1]")):
        logs_meta = tmp_path / f"meta_{tag}"
        rdir = _write_page(logs_meta, "ros-draw", "20261215T010000Z-n-rrrr", {"used": new_used.tolist()})
        (rdir / "meta.json").write_text(meta_text)
        events.clear()
        rest_calls.clear()
        cur_q[0] = away.copy()
        assert client._land(node, SimpleNamespace(arm="xarm", run="", logs=str(logs_meta), speed=0.3)) == 0
        assert rest_calls == [] and [e[0] for e in events] == ["hw_land"] and events[0][1].clear_of_skin is False
        events.clear()
        cur_q[0] = away.copy()
        assert client._land(node, SimpleNamespace(arm="xarm", run=rdir.name, logs=str(logs_meta), speed=0.3)) == 1
        assert rest_calls == [] and events == []
        assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["ok"] is False

    logs_ok = tmp_path / "meta_ok"
    rdir_ok = _write_page(logs_ok, "ros-draw", "20261215T010000Z-n-oooo", {"used": new_used.tolist()})
    (rdir_ok / "meta.json").write_text(json.dumps({"status": "ok"}))
    events.clear()
    rest_calls.clear()
    cur_q[0] = away.copy()
    assert client._land(node, SimpleNamespace(arm="xarm", run="", logs=str(logs_ok), speed=0.3)) == 0
    assert len(rest_calls) == 1 and events[0][1].clear_of_skin is True


def test_client_land_nb1_malformed_used_and_surface_delegate_or_refuse(tmp_path, monkeypatch, capsys):
    """NB1 + mutant pins: non-finite, wrong-shape, non-rigid (zeros/scaled/reflection/bad bottom row) `used`,
    non-dict `page.json`, and wrong-type `surface`/`field` delegate when `--run` is omitted and refuse exit 1
    with JSON when `--run` is explicit."""
    _, away, cur_q, _, events, rest_calls, node = _setup_land_unit(tmp_path, monkeypatch)
    valid = np.eye(4).tolist()
    nan_trans = np.eye(4)
    nan_trans[2, 3] = float("nan")
    shear_det1 = np.eye(4)
    shear_det1[0, 1] = 1.0
    bad_bottom = np.eye(4)
    bad_bottom[3, 3] = 0.0
    reflection = np.diag([1.0, 1.0, -1.0, 1.0])
    bad_cases = {
        "nan_used": {"used": [[float("nan")] * 4] * 4},
        "nan_translation": {"used": nan_trans.tolist()},
        "inf_used": {"used": [[float("inf")] * 4] * 4},
        "shape_3x4": {"used": np.eye(4)[:3].tolist()},
        "zeros_4x4": {"used": np.zeros((4, 4)).tolist()},
        "scaled_4x4": {"used": (2.0 * np.eye(4)).tolist()},
        "shear_det1": {"used": shear_det1.tolist()},
        "reflection_4x4": {"used": reflection.tolist()},
        "bad_bottom_row": {"used": bad_bottom.tolist()},
        "page_list": [1],
        "surface_list": {"used": valid, "surface": [1]},
        "surface_empty_list": {"used": valid, "surface": []},
        "surface_str": {"used": valid, "surface": "x"},
        "field_list": {"used": valid, "surface": {"field": [1]}},
        "field_missing_keys": {"used": valid, "surface": {"field": {"a": 1}}},
    }
    for name, rec in bad_cases.items():
        logs = tmp_path / name
        rdir = _write_page(logs, "ros-draw", "20261215T010000Z-n-aaaa", rec)
        events.clear()
        rest_calls.clear()
        cur_q[0] = away.copy()
        assert client._land(node, SimpleNamespace(arm="xarm", run="", logs=str(logs), speed=0.3)) == 0, name
        assert rest_calls == [] and [e[0] for e in events] == ["hw_land"] and events[0][1].clear_of_skin is False, name

        events.clear()
        cur_q[0] = away.copy()
        assert client._land(node, SimpleNamespace(arm="xarm", run=rdir.name, logs=str(logs), speed=0.3)) == 1, name
        assert rest_calls == [] and events == [], name
        payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert payload["ok"] is False and payload["landed"] == [False], name


def test_client_land_b2_in_cap_refuses_idle_and_corrupt_but_delegates_active_goal(tmp_path, monkeypatch, capsys):
    """B2 + R1 + mutant pins: idle in-cap marker and corrupt/unreadable marker refuse with exit 1, --progress JSON,
    zero motion, and zero Land; an active goal with the in-cap marker held delegates Land(clear_of_skin=False)."""
    from tatbot_session import lease

    _, _, _, _, events, rest_calls, node = _setup_land_unit(tmp_path, monkeypatch)
    _write_page(tmp_path / "logs", "ros-draw", "20261215T010000Z-n-aaaa", {"used": np.eye(4).tolist()})
    args = SimpleNamespace(arm="xarm", run="", logs=str(tmp_path / "logs"), speed=0.3)

    # (1) Idle arm with in-cap marker -> refuses exit 1, zero motion, zero Land.
    lease.mark_in_cap("xarm", {"slot": "S1", "run": "r1", "op": "dip"})
    rc = client._land(node, args)
    assert rc == 1 and events == [] and rest_calls == []
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert line.startswith('{"ok": ') and '"landed": [' in line
    payload = json.loads(line)
    assert payload["ok"] is False and payload["landed"] == [False] and "S1" in payload["message"]

    # (2) R1: Active goal while in-cap marker is held -> delegates Land(clear_of_skin=False) so executor withdraws.
    monkeypatch.setattr(client, "_goal_running", lambda n, a: True)
    assert client._land(node, args) == 0
    assert rest_calls == [] and [e[0] for e in events] == ["hw_land"] and events[0][1].clear_of_skin is False
    monkeypatch.setattr(client, "_goal_running", lambda n, a: False)

    # (3) Corrupt in-cap marker fails closed (kills corrupt-marker-fails-open mutant).
    events.clear()
    cap_path = tmp_path / "cap_state" / "in-cap-xarm.json"
    cap_path.write_text("{corrupt-json")
    rc = client._land(node, args)
    assert rc == 1 and events == [] and rest_calls == []
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["ok"] is False and payload["landed"] == [False] and "in-cap" in payload["message"]


def test_client_land_b3_active_draw_touch_or_jtc_delegates_without_pre_move(tmp_path, monkeypatch):
    """B3 + NB3 + mutant pins: `_goal_running` watches JTC, Draw, and Touch status topics with TRANSIENT_LOCAL QoS,
    treats ACCEPTED/EXECUTING/CANCELING as active, and `_land_pre_rest` re-checks live status before `_rest` moves."""
    from rclpy import qos as rclpy_qos
    from tatbot_description import names

    monkeypatch.setattr(
        client, "GoalStatus",
        SimpleNamespace(STATUS_ACCEPTED=1, STATUS_EXECUTING=2, STATUS_CANCELING=3, STATUS_SUCCEEDED=4),
    )
    monkeypatch.setattr(rclpy_qos, "DurabilityPolicy",
                        SimpleNamespace(TRANSIENT_LOCAL="TRANSIENT_LOCAL", VOLATILE="VOLATILE"))
    monkeypatch.setattr(rclpy_qos, "QoSProfile", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(client.rclpy, "spin_once", lambda *a, **k: None)

    def _run_status(status_by_topic):
        seen_topics, seen_qos = [], []

        def _sub(_msg_t, topic, cb, qos):
            seen_topics.append(topic)
            seen_qos.append(qos)
            if topic in status_by_topic:
                cb(SimpleNamespace(status_list=[SimpleNamespace(status=s) for s in status_by_topic[topic]]))
            return topic

        stub_node = SimpleNamespace(create_subscription=_sub, destroy_subscription=lambda s: None)
        return client._goal_running(stub_node, "xarm"), seen_topics, seen_qos

    jtc_topic = f"{names.follow_joint_trajectory('xarm')}/_action/status"
    draw_topic = f"{names.DRAW_ACTION}/_action/status"
    touch_topic = f"{names.TOUCH_ACTION}/_action/status"

    # Paused/planning Draw with finished JTC -> active, and TRANSIENT_LOCAL durability asserted (kills volatile mutant).
    running, topics, qos_list = _run_status({jtc_topic: [4], draw_topic: [2], touch_topic: [4]})
    assert running is True and set(topics) == {jtc_topic, draw_topic, touch_topic}
    assert all(q.durability == "TRANSIENT_LOCAL" for q in qos_list)
    # Accepted Touch with finished JTC -> active.
    assert _run_status({jtc_topic: [4], draw_topic: [4], touch_topic: [1]})[0] is True
    # CANCELING Draw -> active (kills CANCELING mutant).
    assert _run_status({jtc_topic: [4], draw_topic: [3], touch_topic: [4]})[0] is True
    # All finished -> idle.
    assert _run_status({jtc_topic: [4], draw_topic: [4], touch_topic: [4]})[0] is False

    # End-to-end `_land` when `_goal_running` is True -> delegates Land(clear_of_skin=False), zero pre-move.
    _, away, cur_q, _, events, rest_calls, node = _setup_land_unit(tmp_path, monkeypatch)
    _write_page(tmp_path / "logs", "ros-draw", "20261215T010000Z-n-aaaa", {"used": np.eye(4).tolist()})
    monkeypatch.setattr(client, "_goal_running", lambda n, a: True)
    assert client._land(node, SimpleNamespace(arm="xarm", run="", logs=str(tmp_path / "logs"), speed=0.3)) == 0
    assert rest_calls == [] and [e[0] for e in events] == ["hw_land"] and events[0][1].clear_of_skin is False

    # NB3 TOCTOU: Draw accepted while guard loads inside `_land_pre_rest` -> delegates without calling `_rest`.
    goal_cbs = {}

    def _capture_sub(_msg_t, topic, cb, _qos, **kw):
        goal_cbs[topic] = cb
        return topic

    watch_node = SimpleNamespace(create_subscription=_capture_sub, destroy_subscription=lambda s: None)
    orig_sg = client._inspect_self_gap

    def _sg_and_start_draw(arm, m=None):
        goal_cbs[draw_topic](SimpleNamespace(status_list=[SimpleNamespace(status=2)]))
        return orig_sg(arm, m)

    monkeypatch.setattr(client, "_goal_running", lambda n, a: False)
    monkeypatch.setattr(client, "_inspect_self_gap", _sg_and_start_draw)
    events.clear()
    rest_calls.clear()
    cur_q[0] = away.copy()
    assert client._land(watch_node, SimpleNamespace(arm="xarm", run="", logs=str(tmp_path / "logs"), speed=0.3)) == 0
    assert rest_calls == [] and [e[0] for e in events] == ["hw_land"] and events[0][1].clear_of_skin is False


def test_client_land_b4_safety_skin_latch_and_post_rest_checks(tmp_path, monkeypatch, capsys):
    """B4 + NB4 + mutant pins: missing `/tatbot/safety` refuses; curved `skin` is passed to `_rest`; pre-check
    and `_io_faulted` latch/`controller_error` and missing `io.safety` delegate `clear_of_skin=False`; post-rest
    latch, `controller_error`, missing `/tatbot/safety`, and unlatched away-from-rest behave fail-closed."""
    from tatbot_session import arm as arm_mod

    rest, away, cur_q, safety_state, events, rest_calls, node = _setup_land_unit(tmp_path, monkeypatch)
    skin = _forearm(crest_m=0.008)
    logs = tmp_path / "logs"
    _write_page(logs, "ros-draw", "20261215T010000Z-n-aaaa",
                {"used": np.eye(4).tolist(), "surface": {"field": skin.height.as_dict()}})
    args = SimpleNamespace(arm="xarm", run="", logs=str(logs), speed=0.3)

    # (1) Curved skin plumbed to `_rest` (kills skin-dropped mutant).
    assert client._land(node, args) == 0
    assert len(rest_calls) == 1 and rest_calls[0]["skin"] is not None
    assert rest_calls[0]["skin"].heights_over(np.array([[0.0, 0.0, 0.008]]))[0] == pytest.approx(0.0, abs=2e-4)

    # (2) Missing `/tatbot/safety` fails closed (kills missing-safety mutant).
    events.clear()
    rest_calls.clear()
    safety_state[0] = None
    assert client._land(node, args) == 1 and events == [] and rest_calls == []
    assert "safety" in json.loads(capsys.readouterr().out.strip().splitlines()[-1])["message"]

    # (3) Pre-check `controller_error=True` in `_land_prepare` delegates without pre-move (kills pre-check mutant).
    safety_state[0] = SimpleNamespace(landed=False, latched=False, controller_error=True)
    events.clear()
    rest_calls.clear()
    cur_q[0] = away.copy()
    assert client._land(node, args) == 0
    assert rest_calls == [] and [e[0] for e in events] == ["hw_land"] and events[0][1].clear_of_skin is False

    # (4) Initial latch and controller_error (both `flag` and `safety` dict) inside `_land_pre_rest` delegate.
    safety_state[0] = SimpleNamespace(landed=False, latched=False, controller_error=False)
    base_io = arm_mod.ArmIO

    class _LatchedIO(base_io):
        def __init__(self, *a):
            super().__init__(*a)
            self.latched = True

    class _FlagErrIO(base_io):
        def flag(self, key):
            return key == "controller_error"

    class _DictErrIO(base_io):
        def __init__(self, *a):
            super().__init__(*a)
            self.safety = {"controller_error": 1.0}

    class _NoSafetyIO(base_io):
        def __init__(self, *a):
            super().__init__(*a)
            self.safety = {}

        def wait(self, pred, timeout=2.0):
            return False

    assert client._io_faulted(SimpleNamespace(latched=False, safety={"controller_error": 0.0})) is False
    assert client._io_faulted(SimpleNamespace(latched=False, safety={"controller_error": float("nan")})) is False
    for io_cls, q_start in ((_LatchedIO, rest), (_FlagErrIO, away), (_DictErrIO, away), (_NoSafetyIO, away)):
        monkeypatch.setattr(arm_mod, "ArmIO", io_cls)
        events.clear()
        rest_calls.clear()
        cur_q[0] = q_start.copy()
        assert client._land(node, args) == 0, io_cls.__name__
        assert rest_calls == [] and [e[0] for e in events] == ["hw_land"], io_cls.__name__
        assert events[0][1].clear_of_skin is False, io_cls.__name__

    # (5) Late latch arriving during `_rest` -> delegates clear_of_skin=False even if `_rest` returned None.
    ios = []

    class _TrackIO(base_io):
        def __init__(self, *a):
            super().__init__(*a)
            ios.append(self)

    monkeypatch.setattr(arm_mod, "ArmIO", _TrackIO)
    monkeypatch.setattr(client, "_rest", lambda *a, **k: setattr(ios[-1], "latched", True))
    events.clear()
    cur_q[0] = away.copy()
    assert client._land(node, args) == 0
    assert [e[0] for e in events] == ["hw_land"] and events[0][1].clear_of_skin is False

    # (6) Post-`_rest` `/tatbot/safety` reports controller_error or latched -> downgrades clear_of_skin to False.
    for attr in ("controller_error", "latched"):
        safety_state[0] = SimpleNamespace(landed=False, latched=False, controller_error=False)
        monkeypatch.setattr(client, "_rest", lambda *a, attr=attr, **k: (
            cur_q.__setitem__(0, rest.copy()),
            setattr(safety_state[0], attr, True),
        )[1] and None)
        events.clear()
        cur_q[0] = away.copy()
        assert client._land(node, args) == 0, attr
        assert [e[0] for e in events] == ["hw_land"] and events[0][1].clear_of_skin is False, attr

    # (7) Post-`_rest` `/tatbot/safety` returns None -> fails closed (exit 1, zero Land).
    safety_state[0] = SimpleNamespace(landed=False, latched=False, controller_error=False)
    monkeypatch.setattr(client, "_rest", lambda *a, **k: (
        cur_q.__setitem__(0, rest.copy()),
        safety_state.__setitem__(0, None),
    )[1] and None)
    events.clear()
    cur_q[0] = away.copy()
    assert client._land(node, args) == 1 and events == []
    assert "safety" in json.loads(capsys.readouterr().out.strip().splitlines()[-1])["message"]

    # (8) Unlatched arm still away from rest after `_rest` returns None -> fails closed (no Land).
    safety_state[0] = SimpleNamespace(landed=False, latched=False, controller_error=False)
    monkeypatch.setattr(client, "_rest", lambda *a, **k: None)
    events.clear()
    cur_q[0] = away.copy()
    assert client._land(node, args) == 1 and events == []
    assert "from rest" in json.loads(capsys.readouterr().out.strip().splitlines()[-1])["message"]


def test_client_land_unexpected_exception_emits_progress_json_and_fails_closed(tmp_path, monkeypatch, capsys):
    """Non-blocking #2: unexpected exceptions in `_land_pre_rest` emit --progress JSON and fail closed (no Land)."""
    _, _, _, _, events, _, node = _setup_land_unit(tmp_path, monkeypatch)
    _write_page(tmp_path / "logs", "ros-draw", "20261215T010000Z-n-aaaa", {"used": np.eye(4).tolist()})
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: (_ for _ in ()).throw(OSError("disk gone")))
    rc = client._land(node, SimpleNamespace(arm="xarm", run="", logs=str(tmp_path / "logs"), speed=0.3))
    assert rc == 1 and events == []
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert line.startswith('{"ok": ') and '"landed": [' in line
    assert "disk gone" in json.loads(line)["message"]


def test_views_writes_views_json_with_rest_refused_when_capture_fails(tmp_path, monkeypatch, capsys):
    """Non-blocking #4: even when capture raises in `_views_wrist`, a `_rest` refusal still persists `views.json`."""
    import sys

    import tatbot_description
    from tatbot_session import arm as arm_mod
    from tatbot_session import views

    used = np.eye(4)
    fake_cam = SimpleNamespace(serial="S1", k=np.eye(3), dist=np.zeros(5), close=lambda: None)

    class _FakeIO:
        def __init__(self, node, arm, group):
            self.safety, self.latched = {"ok": True}, False

        def on_joint_state(self, msg):
            pass

        def measured(self):
            return np.zeros(7)

        def wait(self, pred, timeout=2.0):
            return True

    out_dir = tmp_path / "cap_fail"
    monkeypatch.setattr(client, "_views_page",
                        lambda a: {"points": [(0.0, 0.0)], "pages": [used], "run": tmp_path / "R1", "page": {}})
    monkeypatch.setitem(sys.modules, "wrist_cameras",
                        SimpleNamespace(mounted_for_arm=lambda root, arm: [{"role": "wrist_1", "serial": "S1"}]))
    monkeypatch.setattr(client, "_goal_running", lambda node, arm: False)
    monkeypatch.setattr(arm_mod, "ArmIO", _FakeIO)
    monkeypatch.setattr(client.rclpy.executors, "MultiThreadedExecutor", _StubLandExecutor, raising=False)
    monkeypatch.setattr(tatbot_description, "repo_root", lambda p=None: tmp_path)
    monkeypatch.setattr(tatbot_description, "robot_description", lambda root, arms: "")
    monkeypatch.setattr(tatbot_motion, "Kinematics",
                        lambda xml, arm: SimpleNamespace(arm_model=arm_model.load("ufactory-xarm7"),
                                                         fk=lambda q: np.eye(4)))
    monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
    monkeypatch.setattr(config, "load_stack", lambda path=None: {"page": {"inspect": {}}})
    monkeypatch.setattr(inspect, "open_wrist_camera", lambda serial, depth=False, **kw: fake_cam)
    monkeypatch.setattr(views, "plan", lambda *a, **k: [np.zeros(7)])
    monkeypatch.setattr(views, "capture", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("camera dropped")))
    monkeypatch.setattr(client, "_inspect_self_gap", lambda arm, motion=None: None)
    monkeypatch.setattr(client, "_inspect_lift", lambda *a, **k: None)
    monkeypatch.setattr(client, "_rest", lambda *a, **k: "guard refused (keepout)")

    fake_node = SimpleNamespace(create_subscription=lambda *a, **k: None)
    args = SimpleNamespace(out=str(out_dir), points="0,0", run="", logs=str(tmp_path), arm="xarm", frames=1,
                           settle=0.0, speed=0.3, lift=0.04, rest=True, hover=None, overhead=False,
                           wrist=True, depth=False, wrist_profile="precision")
    assert client._views(fake_node, args) == 1
    written = json.loads((out_dir / "views.json").read_text())
    assert "keepout" in written["rest_refused"]
    assert "keepout" in json.loads(capsys.readouterr().out.strip().splitlines()[-1])["rest_refused"]


def test_escape_and_lateral_refusal_reject_non_finite_gaps_and_points():
    """Non-blocking #6: NaN and -inf gaps/points are rejected while +inf outside-zone sentinel remains valid."""
    used = np.eye(4)
    pts = np.array([[0.0, 0.0, 0.004], [0.0, 0.0, 0.010], [0.0, 0.0, 0.020]])
    assert client._escape_refusal([0.004, float("nan"), 0.020], 0.008, "tip", "skin") is not None
    assert client._escape_refusal([0.004, 0.010, float("nan")], 0.008, "tip", "skin") is not None
    assert client._escape_refusal([0.004, -float("inf"), 0.020], 0.008, "tip", "skin") is not None
    assert client._sequence_clearance_refusal([0.004, float("nan"), 0.020], 0.008, "tip", "skin",
                                              allow_escape=True) is not None
    assert client._escape_lateral_refusal(pts, used, [0.004, float("nan"), 0.020], 0.008, 0.005,
                                          "tip", "skin") is not None
    assert client._escape_lateral_refusal(pts, used, [0.004, -float("inf"), 0.020], 0.008, 0.005,
                                          "tip", "skin") is not None
    pts_nan = np.array([[0.0, 0.0, 0.004], [float("nan"), 0.0, 0.010]])
    assert client._escape_lateral_refusal(pts_nan, used, [0.004, 0.010], 0.008, 0.005, "tip", "skin") is not None
    # Outside-bounded-zone sentinel (+inf): allowed within 5 mm lateral, refused past 5 mm.
    assert client._escape_refusal([0.004, float("inf")], 0.008, "tip", "skin") is None
    assert client._escape_lateral_refusal(np.array([[0.0, 0.0, 0.004], [0.002, 0.0, 0.004]]),
                                          used, [0.004, float("inf")], 0.008, 0.005, "tip", "skin") is None
    assert client._escape_lateral_refusal(np.array([[0.0, 0.0, 0.004], [0.060, 0.0, 0.004]]),
                                          used, [0.004, float("inf")], 0.008, 0.005, "tip", "skin") is not None


def _run_real_rclpy_land_scenario(monkeypatch, tmp_path):
    """Execute real-rclpy node reuse (MultiThreadedExecutor -> _run_goal) and paused Draw status check."""
    import os
    import threading

    import rclpy
    from rclpy.action import ActionClient, ActionServer, GoalResponse
    from rclpy.executors import MultiThreadedExecutor
    from tatbot_description import names
    from tatbot_interfaces.action import Draw, Land
    from tatbot_session import arm as arm_mod
    from tatbot_session import lease

    pid = os.getpid()
    draw_name, touch_name, land_name = f"/test_draw_{pid}", f"/test_touch_{pid}", f"/test_land_{pid}"
    monkeypatch.setattr(names, "DRAW_ACTION", draw_name)
    monkeypatch.setattr(names, "TOUCH_ACTION", touch_name)
    monkeypatch.setattr(names, "LAND_ACTION", land_name)
    monkeypatch.setattr(lease, "IN_CAP_DIR", tmp_path / "cap_state")

    draw_hold, draw_started, land_goals = threading.Event(), threading.Event(), []
    srv_node = rclpy.create_node(f"test_land_srv_{pid}")
    cli_node = rclpy.create_node(f"test_land_cli_{pid}")
    srv_exec = MultiThreadedExecutor(num_threads=4)
    srv_exec.add_node(srv_node)

    def _exec_draw(gh):
        draw_started.set()
        draw_hold.wait(timeout=5.0)
        gh.succeed()
        return Draw.Result()

    def _exec_land(gh):
        land_goals.append(bool(gh.request.clear_of_skin))
        gh.succeed()
        return Land.Result(landed=[True], message="xarm: landed")

    draw_srv = ActionServer(srv_node, Draw, draw_name, _exec_draw, goal_callback=lambda _: GoalResponse.ACCEPT)
    land_srv = ActionServer(srv_node, Land, land_name, _exec_land, goal_callback=lambda _: GoalResponse.ACCEPT)
    srv_thread = threading.Thread(target=srv_exec.spin, daemon=True)
    srv_thread.start()
    draw_cli = None
    try:
        # 1. Verify B3 against a real rclpy Draw ActionServer paused mid-goal (no JTC goal active).
        draw_cli = ActionClient(srv_node, Draw, draw_name)
        assert draw_cli.wait_for_server(timeout_sec=3.0)
        send_done = threading.Event()
        send_fut = draw_cli.send_goal_async(Draw.Goal())
        send_fut.add_done_callback(lambda _: send_done.set())
        assert draw_started.wait(timeout=3.0)
        assert send_done.wait(timeout=3.0)
        assert client._goal_running(cli_node, "xarm") is True
        draw_hold.set()
        res_fut = send_fut.result().get_result_async()
        deadline = threading.Event()
        res_fut.add_done_callback(lambda _: deadline.set())
        assert deadline.wait(timeout=3.0)
        assert client._goal_running(cli_node, "xarm") is False

        # 2. Verify NB1 node reuse: `_land_pre_rest` spins `cli_node` in real MultiThreadedExecutor, removes it,
        #    and `_land` immediately reuses the exact same `cli_node` in `_run_goal` for Land.
        model = arm_model.load("ufactory-xarm7")
        rest = np.array(model.rest, float)
        monkeypatch.setattr(client, "_safety",
                            lambda n, a, timeout_s=2.0: SimpleNamespace(landed=False, latched=False,
                                                                        controller_error=False))
        monkeypatch.setattr(arm_mod, "ArmIO", _make_stub_land_io([rest.copy()], []))
        monkeypatch.setattr(tatbot_motion, "Kinematics", lambda xml, arm: SimpleNamespace(arm_model=model))
        rc = client._land(cli_node, SimpleNamespace(arm="xarm", run="", logs=str(tmp_path), speed=0.3))
        assert rc == 0 and land_goals == [True]

        # 3. Verify NB3 live goal watch with real rclpy MultiThreadedExecutor: a Draw accepted while guard loads
        #    inside `_land_pre_rest` delegates Land(clear_of_skin=False) without calling `_rest` or deadlocking.
        import time

        away = rest + np.array([0.3, 0.2, 0.0, -0.1, 0.0, 0.0, 0.0])
        draw_hold.clear()
        draw_started.clear()
        land_goals.clear()
        rest_called = []
        second_send = []
        second_done = threading.Event()
        _write_page(tmp_path / "nb3_logs", "ros-draw", "20261215T010000Z-n-aaaa", {"used": np.eye(4).tolist()})
        monkeypatch.setattr(arm_mod, "ArmIO", _make_stub_land_io([away.copy()], []))
        monkeypatch.setattr(tatbot_motion, "load_motion", lambda: {})
        monkeypatch.setattr(client, "_rest", lambda *a, **k: rest_called.append(True) or None)
        fake_sg = lambda q: 0.05  # noqa: E731
        fake_sg.guard = SimpleNamespace(refusal=lambda *a, **k: None)

        def _sg_triggers_draw(arm, m=None):
            fut = draw_cli.send_goal_async(Draw.Goal())
            fut.add_done_callback(lambda _: second_done.set())
            second_send.append(fut)
            assert draw_started.wait(timeout=3.0)
            assert second_done.wait(timeout=3.0)
            time.sleep(0.15)  # allow TRANSIENT_LOCAL GoalStatusArray delivery to cli_node's spinning executor
            return fake_sg

        monkeypatch.setattr(client, "_inspect_self_gap", _sg_triggers_draw)
        rc = client._land(cli_node, SimpleNamespace(arm="xarm", run="", logs=str(tmp_path / "nb3_logs"), speed=0.3))
        assert rc == 0 and rest_called == [] and land_goals == [False]
        draw_hold.set()
        if second_send and second_send[0].result() is not None:
            end2 = threading.Event()
            second_send[0].result().get_result_async().add_done_callback(lambda _: end2.set())
            end2.wait(timeout=3.0)
    finally:
        draw_hold.set()
        srv_exec.shutdown(timeout_sec=1.0)
        srv_thread.join(timeout=2.0)
        srv_exec.remove_node(srv_node)
        if draw_cli is not None:
            draw_cli.destroy()
        draw_srv.destroy()
        land_srv.destroy()
        srv_node.destroy_node()
        cli_node.destroy_node()


def test_real_rclpy_land_node_reuse_and_active_draw_status(tmp_path, monkeypatch):
    """NB1 + B3 real-rclpy pin: verifies `client._land` reuses one real `rclpy` node across `MultiThreadedExecutor`
    and `_run_goal`, and `_goal_running` sees a real paused `Draw` `ActionServer` goal."""
    import rclpy

    if not getattr(rclpy, "__file__", None):
        pytest.skip("requires real rclpy (stubbed in offline run)")
    need_init = not rclpy.ok()
    if need_init:
        rclpy.init()
    try:
        _run_real_rclpy_land_scenario(monkeypatch, tmp_path)
    finally:
        if need_init:
            rclpy.shutdown()

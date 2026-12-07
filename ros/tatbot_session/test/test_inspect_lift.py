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

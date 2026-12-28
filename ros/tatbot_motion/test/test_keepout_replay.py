"""Deterministic unit tests for offline calibrated workspace keep-out replay (`tatbot_motion.keepout_replay`).

No ROS 2 daemon or bag packages required: tests evaluate synthetic trajectories and `goals.jsonl` files against
the checkout's calibrated `config/sim2/rig-scene-obstacles.yaml`.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("coal")
from tatbot_description import arm_model, repo_root
from tatbot_description.transforms import rpy_matrix
from tatbot_motion import Kinematics
from tatbot_motion.keepout_replay import (
    DEFAULT_KEEPOUTS,
    TrajectorySegment,
    build_guard,
    evaluate_segment,
    evaluate_segments,
    format_summary_table,
    load_bag_goals,
    load_bag_joint_states,
    load_goals_jsonl,
    load_run_segments,
    load_station_obstacles,
    main,
    replay_run,
    validate_trajectory,
)
from test_workspace_keepouts import CLAMP_WAY, pen_toward_the_overhead

pytestmark = pytest.mark.usefixtures("marker_in_v8", "use_capped_palette")   # V8 marker; 17-cap v9 station

REST = np.array(arm_model.for_arm("xarm").rest, float)
DROPPED = np.array([2.557846, -1.667713, -1.897979, 1.319231, 1.391374, -1.259567, -0.976047])
FAR_READY = np.array([1.665771, 1.859717, -1.354722, 0.914022, 1.927297, 1.562172, 0.289434])
PALETTE = rpy_matrix([0.437172, -0.202965, -0.195669], [0.0, 0.0, np.arctan2(-0.155813, -0.987787)])
# Along the straight sweep from rest to FAR_READY the hub's V8 marker holder passes the palette's tag 18 mm off at
# PALETTE and 15 mm off at the later fix, past the guard's 10: a station fix this much higher stands the tag in its way.
RAISE_M = 0.040


def _straight(a: np.ndarray, b: np.ndarray, step_rad: float = 0.01) -> np.ndarray:
    n = int(np.ceil(np.max(np.abs(np.asarray(b) - np.asarray(a))) / step_rad)) + 1
    return np.linspace(a, b, max(n, 2))


def _tucked(a: np.ndarray, b: np.ndarray, share: float = 1.0) -> np.ndarray:
    pitch = [1, 3, 5]
    fold_a, fold_b = np.array(a, float), np.array(b, float)
    fold_a[pitch] = share * REST[pitch]
    fold_b[pitch] = share * REST[pitch]
    return np.vstack([_straight(a, fold_a), _straight(fold_a, fold_b), _straight(fold_b, b)])


def _write_goals_jsonl(path, entries: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def guards():
    return {
        False: build_guard(keepouts_path=DEFAULT_KEEPOUTS, inflate=False),
        True: build_guard(keepouts_path=DEFAULT_KEEPOUTS, inflate=True),
    }


@pytest.fixture(scope="module")
def kin():
    return Kinematics.from_repo(repo_root())


def test_clear_trajectory_passes_measured_and_inflated(guards):
    seg = TrajectorySegment(index=0, label="tucked", source="array", q=_tucked(DROPPED, REST), duration_s=8.0)
    for inflate in (False, True):
        guard, groups = guards[inflate]
        rep = evaluate_segment(guard, "xarm", seg, groups)
        assert rep.refusal is None
        assert rep.min_clearance is not None
        assert rep.min_clearance.distance_m > 0.010
        assert set(rep.group_min) >= {"table", "desk", "electronics", "gantry"}


def test_colliding_trajectory_is_refused_and_names_obstacle(kin, guards):
    """Swinging the pen 80 mm toward the overhead enters the panel's guard before the old housing."""
    q = _straight(REST, pen_toward_the_overhead(kin, 0.080))
    seg = TrajectorySegment(index=0, label="toward_the_overhead", source="array", q=q, duration_s=6.0)
    guard, groups = guards[False]
    rep = evaluate_segment(guard, "xarm", seg, groups)
    assert rep.refusal is not None
    assert "overhead/panel_back" in rep.refusal
    assert rep.min_clearance is not None
    assert rep.min_clearance.part == "overhead/panel_back"
    assert rep.min_clearance.group == "gantry"
    assert rep.min_clearance.body == "link6_0"
    assert rep.min_clearance.distance_m == pytest.approx(-0.097, abs=0.001)


def test_inflate_false_passes_the_way_that_met_the_desk_clamp_while_inflate_true_refuses(guards):
    """The wristcam way that met the desk clamp (test_workspace_keepouts) keeps D405-1's case 13 mm off it as measured,
    over the guard's 10, and 1 mm inflated by the clamp's 12 mm margin: refused. The rig's rinse dip at -45 deg, which
    this replayed, passes both: the R7 cube's box came 23 mm from the touchscreen, inside its 25 mm margin, and the
    hub keeps 53 mm off every keep-out there, 19 mm inflated."""
    seg = TrajectorySegment(index=0, label="clamp_way", source="array", q=CLAMP_WAY)
    g_meas, grp_meas = guards[False]
    g_inf, grp_inf = guards[True]
    measured = evaluate_segment(g_meas, "xarm", seg, grp_meas)
    inflated = evaluate_segment(g_inf, "xarm", seg, grp_inf)
    assert measured.refusal is None
    assert inflated.refusal is not None and "realsense1" in inflated.refusal and "desk_clamp_neg_y" in inflated.refusal
    assert measured.min_clearance.part == inflated.min_clearance.part == "desk_clamp_neg_y"
    assert measured.min_clearance.distance_m == pytest.approx(0.0128, abs=0.001)
    assert inflated.min_clearance.distance_m < measured.min_clearance.distance_m


def test_goals_jsonl_replay_stride_and_cli(tmp_path, kin, guards, capsys):
    run_dir = tmp_path / "synthetic-run"
    run_dir.mkdir()
    clear_q = _tucked(DROPPED, REST)
    collide_q = _straight(REST, pen_toward_the_overhead(kin, 0.080))
    _write_goals_jsonl(
        run_dir / "goals.jsonl",
        [
            {"op": "s0001", "tag": json.dumps({"op": "s0001", "phases": [[0.0, 2], [2.0, 5]]}),
             "t": np.linspace(0.0, 4.0, len(clear_q)).tolist(), "q": clear_q.tolist()},
            {"op": "", "tag": json.dumps({"op": "", "phases": [[0.0, 2]]}),
             "t": np.linspace(0.0, 6.0, len(collide_q)).tolist(), "q": collide_q.tolist()},
        ],
    )
    # Stride decimation keeps endpoints intact
    segs = load_goals_jsonl(run_dir / "goals.jsonl", dof=7, stride=5)
    assert len(segs) == 2
    assert np.allclose(segs[0].q[0], clear_q[0]) and np.allclose(segs[0].q[-1], clear_q[-1])
    assert segs[0].op == "s0001" and "travel->draw" in segs[0].label

    report = replay_run(run_dir, modes=(False, True), guards=guards)
    assert report.source == "goals.jsonl"
    assert report.segment_count == 2
    assert report.modes["measured"].refusal_count == 1
    assert report.modes["inflated"].refusal_count == 1
    table = format_summary_table([report], verbose=True)
    assert "overhead/panel_back" in table
    assert "REFUSED" in table

    rc = main([str(run_dir), "--mode", "measured", "--fail-on-refusal", "--json"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["modes"]["measured"]["refusal_count"] == 1


def test_station_obstacles_included_when_provided(tmp_path):
    """With a station fix JSON supplied, station parts (the palette's tag) are checked beside workspace keep-outs: the
    2026-12-08 fix raised RAISE_M takes the hub's V8 marker holder 19 mm into the tag's envelope, and the Pi enclosure
    keeps 28 mm off it."""
    fix_path = tmp_path / "station-fix.json"
    measured = rpy_matrix([0.4239, -0.2040, -0.19409 + RAISE_M], [0, 0, -3.0129])
    fix_path.write_text(
        json.dumps(
            {
                "schema": "tatbot.station-fix/1",
                "arm": "xarm",
                "base_from_palette": measured.tolist(),
                "ball": (measured @ [0, 0, 0.0556, 1])[:3].tolist(),
                "measured_utc": "2026-12-08T20:15:00Z",
                "source": "overhead_tag",
            }
        ),
        encoding="utf-8",
    )
    guard, groups = build_guard(keepouts_path=DEFAULT_KEEPOUTS, inflate=False, station_path=fix_path)
    seg = TrajectorySegment(index=0, label="far_ready", source="array", q=_straight(REST, FAR_READY))
    rep = evaluate_segment(guard, "xarm", seg, groups)
    assert "station" in rep.group_min
    assert rep.refusal is not None and "hub_module_0" in rep.refusal and "from palette_tag" in rep.refusal
    assert rep.part_min["palette_tag"].distance_m == pytest.approx(-0.0188, abs=0.002)
    assert rep.part_min["palette_pi_box"].distance_m == pytest.approx(0.0275, abs=0.0002)


def test_station_parts_in_the_guards_own_slot_are_reported_beside_its_refusal(tmp_path):
    """A guard given the station's parts by Guard.set_station (the session's draw goals) names them in part_min as
    refusal checks them, so a refusal by a station part is never missing from its clearances. PALETTE raised RAISE_M:
    the hub's V8 marker holder goes 14 mm into its tag's envelope."""
    raised = PALETTE.copy()
    raised[2, 3] += RAISE_M
    fix_path = tmp_path / "station-fix.json"
    fix_path.write_text(json.dumps({"schema": "tatbot.station-fix/1", "arm": "xarm", "base_from_palette": raised.tolist(),
                                    "ball": [0.437, -0.203, -0.140 + RAISE_M], "measured_utc": "2026-12-05T02:19:33Z",
                                    "source": "overhead_tag"}), encoding="utf-8")
    guard, groups = build_guard(keepouts_path=DEFAULT_KEEPOUTS, inflate=False)
    guard.set_station(load_station_obstacles(fix_path, guard.scene.base_pose("xarm"), repo=repo_root()))
    seg = TrajectorySegment(index=0, label="far_ready", source="array", q=_straight(REST, FAR_READY))
    rep = evaluate_segment(guard, "xarm", seg, groups)
    assert rep.refusal is not None and "palette_tag" in rep.refusal
    assert rep.part_min["palette_tag"].distance_m < -0.01


def test_station_posts_stand_from_the_palettes_base_height(tmp_path):
    """As the dip and the calibration place them (station_world_parts at base_from_palette[2, 3]), not at the keep-out
    spec's table top: a post's height is its centre over the palette's base."""
    fix_path = tmp_path / "station-fix.json"
    fix_path.write_text(json.dumps({"schema": "tatbot.station-fix/1", "arm": "xarm", "base_from_palette": PALETTE.tolist(),
                                    "ball": [0.437, -0.203, -0.140], "measured_utc": "2026-12-05T02:19:33Z",
                                    "source": "overhead_tag"}), encoding="utf-8")
    posts = [part for part in load_station_obstacles(fix_path, np.eye(4)) if part[1] == "post"]
    assert posts
    for _name, _kind, centre, _radius, height, _up in posts:
        assert height == pytest.approx(max(centre[2] - PALETTE[2, 3], 1e-3))


@pytest.mark.parametrize("flag", ["--stride", "--joint-state-stride"])
@pytest.mark.parametrize("value", ["0", "-3"])
def test_a_stride_not_positive_is_refused(tmp_path, flag, value, capsys):
    with pytest.raises(SystemExit) as stop:
        main([str(tmp_path), flag, value])
    assert stop.value.code == 2 and f"{flag} must be a positive integer" in capsys.readouterr().err


@pytest.mark.parametrize("value", [0, -3, True, 2.0])
def test_a_python_caller_is_refused_a_stride_not_a_positive_integer_before_anything_is_read(tmp_path, value):
    """As the CLI refuses one: load_goals_jsonl, the bag readers, load_run_segments and replay_run raise ValueError
    naming the stride, before they open the path (none exists here), rather than read every row as if it were 1."""
    missing = tmp_path / "missing"
    calls = [
        (lambda: load_goals_jsonl(missing / "goals.jsonl", dof=7, stride=value), "stride"),
        (lambda: load_bag_goals(missing, ["j"] * 7, stride=value), "stride"),
        (lambda: load_bag_joint_states(missing, ["j"] * 7, stride=value), "stride"),
        (lambda: load_run_segments(missing, goal_stride=value), "goal_stride"),
        (lambda: load_run_segments(missing, joint_state_stride=value), "joint_state_stride"),
        (lambda: replay_run(missing, goal_stride=value), "goal_stride"),
        (lambda: replay_run(missing, joint_state_stride=value), "joint_state_stride"),
    ]
    for call, name in calls:
        with pytest.raises(ValueError, match=f"^{name} must be a positive integer, not {value!r}$"):
            call()


def test_a_stride_of_one_or_more_reads_as_before(tmp_path):
    rows = _tucked(DROPPED, REST)
    _write_goals_jsonl(tmp_path / "goals.jsonl", [{"q": rows.tolist()}])
    assert np.array_equal(load_goals_jsonl(tmp_path / "goals.jsonl", dof=7, stride=1)[0].q, rows)
    assert len(load_goals_jsonl(tmp_path / "goals.jsonl", dof=7, stride=np.int64(len(rows)))[0].q) == 2


@pytest.mark.parametrize(
    "bad_rows, match",
    [
        ([], "expected 2-D"),
        (np.empty((0, 7)), "empty"),
        (np.zeros((7,)), "expected 2-D"),
        (np.zeros((4, 6)), "expected 7 joints"),
        (np.array([[0.0, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0]]), "non-finite"),
        (np.array([[0.0, np.inf, 0.0, 0.0, 0.0, 0.0, 0.0]]), "non-finite"),
        (["not", "numbers"], "not numeric"),
    ],
)

def test_malformed_or_empty_trajectories_raise(bad_rows, match):
    with pytest.raises(ValueError, match=match):
        validate_trajectory(bad_rows, dof=7)


def test_empty_and_malformed_run_inputs_raise(tmp_path, guards):
    guard, groups = guards[False]
    with pytest.raises(ValueError, match="no trajectory segments"):
        evaluate_segments(guard, "xarm", [], groups, inflate=False, include_station=False)

    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no goals recorded"):
        load_goals_jsonl(empty_jsonl, dof=7)

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSON"):
        load_goals_jsonl(bad_json, dof=7)

    missing_q = tmp_path / "missing_q.jsonl"
    missing_q.write_text('{"op": "s0001"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing 'q'"):
        load_goals_jsonl(missing_q, dof=7)

    with pytest.raises(FileNotFoundError, match="no goals.jsonl or MCAP bag"):
        load_run_segments(tmp_path / "no-such-dir")

    with pytest.raises(ValueError, match="unsupported source"):
        load_run_segments(tmp_path, source="bogus")

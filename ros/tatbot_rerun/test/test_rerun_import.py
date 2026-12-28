"""The Rerun bridge's display-handler wrapper, run-following and draw-blanking logic. Its scene and status models are
tatbot_contracts.ros_scene and tatbot_contracts.ros_status. The callback tests use a test clock and record
Rerun log calls in memory."""
import json
import os
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from tatbot_motion.surface import HeightField, PageSurface
from tatbot_rerun import node


def test_a_display_handler_takes_keywords_and_swallows_its_error():
    """_on_event calls _follow(run_id, clear_tips=...): a wrapper without **kwargs turned every run start into a
    swallowed TypeError, and the bridge never followed a new draw."""
    class Bridge:
        failed: set = set()

        def get_logger(self):
            return type("Logger", (), {"warning": lambda self, text: None})()

    @node.shown
    def follow(self, run_id, clear_tips=False):
        if run_id is None:
            raise ValueError("no run")
        return run_id, clear_tips

    bridge = Bridge()
    assert follow(bridge, "a-run", clear_tips=True) == ("a-run", True)
    assert follow(bridge, None) is None and bridge.failed == {"follow"}


def _log_into(rows: dict, statics: set | None = None):
    """An rr.log stand-in: the last value per entity in rows, and the entities logged static in statics."""
    def log(entity, value, static=False):
        rows[entity] = value
        if static and statics is not None:
            statics.add(entity)
    return log


# What blanking logs, in order: (entity, Clear(recursive), static)
BLANK = [*((f"draw/ros/{entity}", ("clear", False), True) for entity in node.PLAN_STATIC),
         ("draw/ros/strokes", ("clear", True), False), ("draw/ros/design", ("clear", True), False)]


def test_the_design_map_and_strokes_are_blank_between_draws():
    """2026-11-09: a bridge started a day after a hover heart's run still drew it on the station's design map. A run
    that has ended is cleared once (the hub keeps what an earlier bridge logged); one that draws is logged again.

    The plan is logged static, and Rerun ranks a static row above every time: a static Clear on draw/ros/strokes or
    draw/ros/design outranked each later done and current stroke under it, which never showed again. Each static plan
    entity gets its own static Clear and nothing else under those layers is cleared static."""
    class Run:
        def __init__(self, drawing):
            self.drawing = lambda now: drawing

    class Bridge:
        _blank_between_draws = node.RerunBridge._blank_between_draws
        _clear_run_layers = node.RerunBridge._clear_run_layers

        def __init__(self, run):
            logged = []
            self.rr = SimpleNamespace(Clear=lambda recursive: ("clear", recursive), logged=logged,
                                      log=lambda entity, value, static=False: logged.append((entity, value, static)))
            self.run, self.dirty, self.drawing = run, set(), None
            self.frame, self.tip_mm, self.logged = [[0.0, 0.0]], [[0.0, 0.0]], {}

    ended = Bridge(Run(False))
    ended._blank_between_draws(0.0)
    assert ended.rr.logged == BLANK
    assert not [row for row in ended.rr.logged if row[1] == ("clear", True) and row[2]]   # no static recursive Clear
    assert ended.frame is None and ended.tip_mm is None and ended.drawing is False
    ended._blank_between_draws(1.0)
    assert len(ended.rr.logged) == len(BLANK)                  # once, not every tick
    ended.run = Run(True)                                      # the next draw starts
    ended._blank_between_draws(2.0)
    assert ended.drawing and ended.dirty == set(node.RUN_LAYERS) and len(ended.rr.logged) == len(BLANK)
    idle = Bridge(None)                                        # no run at all
    idle._blank_between_draws(0.0)
    assert idle.drawing is False and idle.rr.logged == BLANK


def _noop(*_args, **_kwargs):
    pass


class _TickBridge:
    _on_tick = node.RerunBridge._on_tick
    _blank_between_draws = node.RerunBridge._blank_between_draws
    _clear_run_layers = node.RerunBridge._clear_run_layers
    _is_constellation = node.RerunBridge._is_constellation
    _constellation_ref_and_frame = node.RerunBridge._constellation_ref_and_frame
    _log_design_constellation = node.RerunBridge._log_design_constellation
    _log_page_constellation = node.RerunBridge._log_page_constellation
    _now = _log_status = _log_plan = _log_design = _log_planned = _log_done = _log_page = _log_table = _noop
    _publish_kiosk_plan = _publish_kiosk_frame = _noop

    def __init__(self, run):
        self.run, self.feedback, self.highlight, self.drawing = run, None, None, None
        self.followed, self.keyframe, self.dirty = True, 0.0, {"palette"}
        self.failed, self.poses, self.board, self.logged = set(), {}, {}, {}
        self.frame = self.tip_mm = None
        self.logged_highlights = []
        self.rr = SimpleNamespace(Clear=lambda recursive: ("clear", recursive), log=_noop)
        self.now = 10.0

    def _now_s(self):
        return self.now

    def _log_palette(self):
        self.logged_highlights.append(self.highlight)


class _CallbackBridge(_TickBridge):
    _on_event = node.RerunBridge._on_event
    _follow = node.RerunBridge._follow
    _on_feedback = node.RerunBridge._on_feedback
    _log_current_world = node.RerunBridge._log_current_world
    _on_tip = node.RerunBridge._on_tip
    _design_tip = node.RerunBridge._design_tip

    def __init__(self, log_root):
        super().__init__(None)
        self.log_root, self.followed, self.fitted = log_root, False, False
        self.surface, self.size, self.paths = None, [0.1, 0.1], {}
        self.keyframe = self.now = 1800000000.0
        self.events, self.static_rows = [], []
        self.rr.TextLog = lambda text: ("text", text)
        self.rr.LineStrips3D = lambda strips, **kw: ("3d", len(strips))
        self.rr.LineStrips2D = lambda strips, **kw: ("2d", len(strips))
        self.rr.log = self._record

    def _record(self, entity, value, static=False):
        self.events.append((entity, value))
        if static:
            self.static_rows.append(entity)

    def _page_pose(self):
        return np.eye(4)

    def get_logger(self):
        return SimpleNamespace(warning=lambda text: None)


def _stroke_run(tmp_path, draw_id):
    """Write a single 20 mm stroke program. Each test supplies its own metadata and ledger."""
    run_dir = tmp_path / "ros-draw" / draw_id
    run_dir.mkdir(parents=True)
    (run_dir / "program.json").write_text(json.dumps({
        "arm": "xarm", "resources": [],
        "ops": [{"id": "s1", "op": "stroke", "points_m": [[0.0, 0.0], [0.02, 0.0]]}],
    }))
    return run_dir


def _curved_page_run(tmp_path, draw_id, meta):
    run_dir = tmp_path / "ros-draw" / draw_id
    run_dir.mkdir(parents=True)
    (run_dir / "program.json").write_text(json.dumps({"arm": "xarm", "ops": [], "resources": []}))
    (run_dir / "meta.json").write_text(json.dumps(meta))
    run_pose = np.eye(4)
    run_pose[0, 3] = 0.30
    field = HeightField(extent=(-0.1, -0.1, 0.1, 0.1), coeffs=np.full((4, 4), 0.02)).as_dict()
    (run_dir / "ledger.jsonl").write_text(json.dumps({
        "t": 1800000000.0, "arm": "xarm", "event": "page",
        "page": {"used": run_pose.tolist(), "surface": {"field": field}},
    }) + "\n")
    return run_dir


class _PageBridge(_CallbackBridge):
    _run_page = node.RerunBridge._run_page
    _page_pose = node.RerunBridge._page_pose
    _on_page = node.RerunBridge._on_page
    _log_page = node.RerunBridge._log_page

    def __init__(self, log_root):
        super().__init__(log_root)
        self.fitted, self.clear, self.page_msg = True, [0.08, 0.08], None
        self.dirty = set(node.LAYERS)
        live_pose = np.eye(4)
        live_pose[0, 3] = 0.75
        self.frames = {"xarm/base_link": np.eye(4), "page/fixed": live_pose}
        self.page_logs = []
        self.rr.LineStrips3D = lambda strips, **kw: ("strips", strips, kw)
        self.rr.log = self._record_page

    def _lookup(self, target, stamp=None):
        return self.frames.get(target)

    def _record_page(self, entity, value, static=False):
        if entity == "draw/ros/page":
            self.page_logs.append((entity, value))


def test_planned_stroke_shows_its_closing_edge_in_both_views(tmp_path):
    vertices = [[0.0, 0.0], [0.012, 0.0], [0.012, 0.005]]
    loop = [*vertices, vertices[0]]
    ops = [{"id": "open", "op": "stroke", "closed": False, "points_m": vertices},
           {"id": "loop", "op": "stroke", "closed": True, "points_m": vertices},
           {"id": "explicit", "op": "stroke", "closed": True, "points_m": loop}]
    bridge = _CallbackBridge(tmp_path)
    bridge.stack = {"page": {"source": "fixed"}}
    bridge.run = node.scene.DrawState(tmp_path, {"ops": ops}, "xarm")
    bridge.drawing, bridge.clear = True, bridge.size
    logged, statics = {}, set()
    bridge.rr.log = _log_into(logged, statics)
    bridge.rr.LineStrips2D = bridge.rr.LineStrips3D = lambda strips, **kw: strips

    node.RerunBridge._log_plan(bridge)
    node.RerunBridge._log_planned(bridge)
    assert not bridge.failed
    plan = {f"draw/ros/{entity}" for entity in node.PLAN_STATIC} - {
        "draw/ros/design/constellation", "draw/ros/design/constellation/id"
    }   # no constellation here
    assert statics == plan                                     # each one blanking clears static
    for world, design, expected in zip(logged["draw/ros/strokes/planned"], logged["draw/ros/design/planned"],
                                       [vertices, loop, loop], strict=True):
        np.testing.assert_allclose(world[:, :2], expected)
        np.testing.assert_allclose(design, node.scene.design_mm(expected, bridge.size))


def test_log_plan_and_clear_for_constellation_run(tmp_path):
    bridge = _CallbackBridge(tmp_path)
    bridge.drawing, bridge.clear = True, bridge.size
    bridge.stack = {"page": {"source": "constellation"}}
    corners_base = {
        "7": [[-0.015, -0.005, 0.0], [-0.005, -0.005, 0.0], [-0.005, 0.005, 0.0], [-0.015, 0.005, 0.0]],
        "99": [[0.090, -0.005, 0.0], [0.100, -0.005, 0.0], [0.100, 0.005, 0.0], [0.090, 0.005, 0.0]],
    }
    program = {
        "arm": "xarm",
        "page": {
            "kind": "constellation",
            "constellation": {
                "reference": {"corners_base": corners_base},
                "frame": np.eye(4).tolist(),
            },
        },
        "ops": [{"id": "s1", "op": "stroke", "points_m": [[-0.005, 0.0], [0.005, 0.0]]}],
    }
    bridge.run = node.scene.DrawState(tmp_path, program, "xarm")
    bridge.rr.LineStrips2D = lambda strips, **kw: ("strips2d", len(strips))
    bridge.rr.Points2D = lambda points, **kw: ("points2d", kw.get("labels"))
    bridge.rr.LineStrips3D = lambda strips, **kw: ("strips3d", len(strips))
    bridge._lookup = lambda frame: np.eye(4)

    node.RerunBridge._log_plan(bridge)
    assert not bridge.failed
    logged = dict(bridge.events)
    assert logged["draw/ros/design/constellation"] == ("strips2d", 1)
    assert logged["draw/ros/design/constellation/id"] == ("points2d", ["7"])

    bridge.events.clear()
    node.RerunBridge._clear_run_layers(bridge)
    cleared = [entity for entity, _ in bridge.events]
    assert "draw/ros/design/constellation" in cleared
    assert "draw/ros/design/constellation/id" in cleared

    bridge.events.clear()
    node.RerunBridge._log_page_constellation(bridge)
    assert bridge.events == [("draw/ros/page/constellation", ("strips3d", 2))]


def test_design_constellation_updates_from_live_page_json_with_wide_forearm_stickers(tmp_path):
    """Live runs carry no reference in program.json; once page.json arrives with wide forearm stickers
    (50-100 mm from a 15 mm design), _log_design_constellation renders them on the Design map."""
    bridge = _CallbackBridge(tmp_path)
    bridge.drawing, bridge.clear = True, bridge.size
    bridge.stack = {"page": {"source": "constellation"}}
    program = {
        "arm": "xarm",
        "page": {"kind": "constellation", "constellation": {"profile": "forearm_medium"}},
        "ops": [{"id": "s1", "op": "stroke", "points_m": [[-0.005, 0.0], [0.005, 0.0]]}],
    }
    bridge.run = node.scene.DrawState(tmp_path, program, "xarm")
    bridge.rr.LineStrips2D = lambda strips, **kw: ("strips2d", len(strips))
    bridge.rr.Points2D = lambda points, **kw: ("points2d", kw.get("labels"))
    node.RerunBridge._log_plan(bridge)
    assert "draw/ros/design/constellation" not in dict(bridge.events)

    # Simulate page.json arriving after 3-view constellation setup with stickers at -55 mm and +85 mm.
    bridge.run.page = {
        "used": np.eye(4).tolist(),
        "constellation": {
            "frame": np.eye(4).tolist(),
            "reference": {
                "corners_base": {
                    "415": [[-0.060, 0.0, 0.0], [-0.048, 0.0, 0.0], [-0.048, 0.012, 0.0], [-0.060, 0.012, 0.0]],
                    "471": [[0.080, -0.020, 0.0], [0.092, -0.020, 0.0], [0.092, -0.008, 0.0], [0.080, -0.008, 0.0]],
                },
            },
        },
    }
    bridge.events.clear()
    node.RerunBridge._log_design_constellation(bridge)
    logged = dict(bridge.events)
    assert logged["draw/ros/design/constellation"] == ("strips2d", 2)
    assert logged["draw/ros/design/constellation/id"] == ("points2d", ["415", "471"])


def test_stationary_tip_follows_the_page_on_the_design_map(tmp_path):
    bridge = _CallbackBridge(tmp_path)
    bridge.run = node.scene.DrawState(tmp_path, {}, "xarm")
    bridge.paths = {"xarm": node.scene.TipPath()}
    bridge._lookup = lambda frame: np.eye(4)
    page = np.eye(4)
    bridge._page_pose = lambda: page
    bridge.rr.Points2D = bridge.rr.Points3D = lambda points, **kw: tuple(points[0])

    def tick():
        bridge.events.clear()
        bridge._on_tip()
        return bridge.events.copy()

    assert [entity for entity, _ in tick()] == ["draw/ros/xarm/tip/00000", "draw/ros/xarm/tcp"]
    bridge.frame = node.scene.design_frame([np.array([[45, 45], [55, 55]])])
    assert tick() == [("draw/ros/design/tip", (50.0, 50.0))]
    page[0, 3] = 0.005
    assert tick() == [("draw/ros/design/tip", pytest.approx((45.0, 50.0)))]
    bridge.run.print_from_page = np.array([[1, 0, 0.002], [0, 1, 0]])
    assert tick() == [("draw/ros/design/tip", pytest.approx((47.0, 50.0)))]
    page[0, 3] += 0.00005
    assert tick() == []
    page[0, 3] = 0.020
    assert tick() == [("draw/ros/design/tip", ("clear", False))]
    assert tick() == []


def test_design_tip_meets_the_planned_endpoint_on_a_fitted_page(tmp_path):
    bridge = _CallbackBridge(tmp_path)
    stroke = {"id": "s1", "op": "stroke", "points_m": [[0.0, 0.0], [0.012, 0.004]]}
    bridge.run = node.scene.DrawState(tmp_path, {"ops": [stroke]}, "xarm")
    bridge.run.print_from_page = np.array([[1, 0, 0.002], [0, 1, 0]])
    field = HeightField(extent=(-0.015, -0.005, 0.015, 0.005), coeffs=np.tile([0.0, 0.0, 0.018, 0.054], (4, 1)))
    bridge.surface = PageSurface(np.eye(4), field)
    bridge.drawing = True
    bridge.frame = node.scene.design_frame([node.scene.design_mm(stroke["points_m"], bridge.size)])
    bridge.paths = {"xarm": node.scene.TipPath()}
    bridge.rr.LineStrips3D = lambda strips, **kw: strips
    bridge.rr.Points2D = bridge.rr.Points3D = lambda points, **kw: points

    assert node.RerunBridge._log_planned(bridge)
    entity, strips = bridge.events[-1]
    assert entity == "draw/ros/strokes/planned"
    tcp = np.eye(4)
    tcp[:3, 3] = strips[0][-1]
    bridge._lookup = lambda frame: tcp
    bridge._on_tip()
    entity, points = bridge.events[-1]
    assert entity == "draw/ros/design/tip"
    np.testing.assert_allclose(points, [[62.0, 46.0]], atol=1e-4)


def test_the_palette_drops_its_next_dip_highlight_when_a_run_ends():
    """An interrupted or failed run still has unfinished ops (dip_slot returns the next dip), so the bridge must clear
    the palette's cyan next-dip highlight once the run is no longer drawing, and never set it on an ended run."""
    def make_run(drawing):
        run = SimpleNamespace(is_drawing=drawing, page=None, poll=lambda now: set(), next_op=lambda: 1,
                              dip_slot=lambda index: "inkcap_large_1" if index is not None else None)
        run.drawing = lambda now: run.is_drawing
        return run

    run = make_run(drawing=True)
    bridge = _TickBridge(run)
    bridge._on_tick()
    assert bridge.highlight == "inkcap_large_1" and bridge.logged_highlights == ["inkcap_large_1"]

    run.is_drawing = False                                     # interrupted before the remaining dip
    bridge._on_tick()
    assert bridge.highlight is None and bridge.logged_highlights == ["inkcap_large_1", None]

    restarted = _TickBridge(make_run(drawing=False))          # bridge started after an interrupted run
    restarted._on_tick()
    assert restarted.highlight is None and restarted.logged_highlights == [None]


def test_a_palette_only_fix_keeps_the_rinse_cup_at_its_last_pose_with_its_current_state(tmp_path, monkeypatch):
    import ink_spec

    fix = {"base_from_palette": np.eye(4), "base_from_rinse": None}
    monkeypatch.setattr(node.scene, "palette_fix_path", lambda *args: tmp_path / "station.json")
    monkeypatch.setattr(node.scene, "palette_pose", lambda *args: fix)
    cup = ink_spec.SlotLoad("rinse_cup", "water", cap_present=True, level_lower_bound_m=0.020)
    monkeypatch.setattr(ink_spec, "load_palette_load", lambda repo: {"rinse_cup": cup})

    rows = {}
    bridge = _CallbackBridge(tmp_path)
    bridge.repo, bridge.config_dir = node.repo_root(), tmp_path
    bridge.run = SimpleNamespace(arm="xarm", run_dir=tmp_path, dips=Counter())
    bridge.base_from_rinse, bridge.highlight = None, "rinse_cup"
    bridge._meshes = Mock()
    bridge._lookup = lambda frame: np.eye(4)
    bridge._pose = rows.__setitem__
    bridge.rr = SimpleNamespace(Cylinders3D=dict, Points3D=dict, LineStrips3D=dict, log=rows.__setitem__)

    def refresh():
        rows.clear()
        assert node.RerunBridge._log_palette(bridge)

    refresh()
    assert "draw/ros/rinse" not in rows and all(cap["slot"] != "rinse_cup" for cap in bridge.caps)
    holder = np.eye(4)
    holder[0, 3] = 0.20
    fix["base_from_rinse"] = holder
    refresh()
    assert rows["draw/ros/rinse/label"]["labels"][0].startswith("next: CUP water")

    fix["base_from_rinse"] = None
    fix["base_from_palette"][0, 3] += 0.05
    bridge.run.dips["rinse_cup"] += 1
    bridge.highlight = None
    refresh()
    assert node.status.caps_item(bridge.caps)[0].startswith("loaded CUP water")
    np.testing.assert_allclose(rows["draw/ros/rinse"], holder)
    assert rows["draw/ros/rinse/label"]["labels"] == [bridge.caps[-1]["text"]]
    assert bridge.caps[-1]["text"].endswith("1 dip")
    bridge._meshes.assert_called_once()


def test_a_non_draw_event_before_the_first_tick_still_follows_the_newest_draw_run(tmp_path):
    """A touch event arriving before the first tick passes a non-draw run id to _follow; leaving self.followed False
    until a draw run loads or _follow(None) scans ensures the first tick still picks up an existing ros-draw run."""
    draw_id = "20261121T120000Z-node-draw"
    run_dir = tmp_path / "ros-draw" / draw_id
    run_dir.mkdir(parents=True)
    (run_dir / "program.json").write_text(json.dumps({"arm": "xarm", "ops": [], "resources": []}))

    bridge = _CallbackBridge(tmp_path)
    bridge._follow("20261121T120100Z-node-touch")              # another workflow's run id
    assert bridge.run is None and bridge.followed is False
    bridge._follow(None)                                       # the first tick's scan
    assert bridge.run is not None and bridge.run.run_dir.name == draw_id and bridge.followed is True

    empty = _CallbackBridge(tmp_path / "empty")               # no ros-draw runs at all: scan once, not every tick
    empty._follow(None)
    assert empty.run is None and empty.followed is True


def test_follow_and_blank_clear_cached_design_frame_tip_and_current_stroke(tmp_path):
    """Clearing draw/ros/strokes and draw/ros/design must also drop the cached frame, tip and current stroke so a new or resumed
    run neither places a tip in the previous run's frame nor suppresses its first PHASE_DRAW feedback. A Clear now
    leaves static rows standing, so following a new run clears the previous run's static plan as blanking does."""
    draw_id = "20261121T120500Z-node-draw"
    run_dir = tmp_path / "ros-draw" / draw_id
    run_dir.mkdir(parents=True)
    (run_dir / "program.json").write_text(json.dumps({
        "arm": "xarm", "resources": [],
        "ops": [{"id": "s1", "op": "stroke", "points_m": [[0.0, 0.0], [0.01, 0.0]]}],
    }))

    bridge = _CallbackBridge(tmp_path)
    bridge.followed = True
    bridge.frame, bridge.tip_mm = [[0.0, 0.0]], [[0.0, 0.0]]
    bridge.logged["current"] = ("s1", 0.0)                     # leftover from a prior run aborted at stroke start
    bridge._follow(draw_id, clear_tips=True)
    assert bridge.frame is None and bridge.tip_mm is None and "current" not in bridge.logged
    assert bridge.static_rows == [f"draw/ros/{entity}" for entity in node.PLAN_STATIC]

    bridge.events.clear()
    fb = SimpleNamespace(feedback=SimpleNamespace(
        arm="xarm", op_id="s1", index=0, total=1, phase=node.Draw.Feedback.PHASE_DRAW, arc_m=0.0))
    bridge._on_feedback(fb)
    assert [entity for entity, _ in bridge.events] == ["draw/ros/strokes/current", "draw/ros/design/current"]

    bridge.run.drawing = lambda now: False
    bridge._blank_between_draws(1.0)
    assert bridge.frame is None and bridge.tip_mm is None and "current" not in bridge.logged


def test_a_truncated_program_is_parsed_once_and_named_start_loads_when_complete(tmp_path, monkeypatch):
    """A truncated program.json during startup discovery must be parsed at most once across repeated ticks,
    and a later named draw start must still load once the file is complete."""
    draw_id = "20261121T121000Z-node-draw"
    run_dir = tmp_path / "ros-draw" / draw_id
    run_dir.mkdir(parents=True)
    program = json.dumps({"arm": "xarm", "ops": [], "resources": []})
    (run_dir / "program.json").write_text("{")

    parses = []
    real_load = node.scene.DrawState.load

    def tracked_load(path):
        parses.append(path)
        return real_load(path)

    monkeypatch.setattr(node.scene.DrawState, "load", staticmethod(tracked_load))

    bridge = _CallbackBridge(tmp_path)
    bridge._on_tick()
    bridge._on_tick()
    bridge._on_tick()
    assert len(parses) == 1 and bridge.run is None and bridge.followed is True

    (run_dir / "program.json").write_text(program)
    bridge._on_event(SimpleNamespace(
        arm="xarm", kind=node.Event.KIND_RUN_START, run_id=draw_id, op_id="", text=""))
    assert len(parses) == 2 and bridge.run is not None and bridge.run.run_dir == run_dir and bridge.followed is True


def test_feedback_after_blanking_is_ignored_and_resumed_feedback_draws_before_tick(tmp_path):
    """A duplicate PHASE_DRAW feedback after blanking must emit nothing at strokes/current and design/current,
    while the same feedback immediately after a valid resume, before its first tick, must still draw."""
    run_dir = _stroke_run(tmp_path, "20261121T121500Z-node-draw")
    bridge = _CallbackBridge(tmp_path)
    start = SimpleNamespace(arm="xarm", kind=node.Event.KIND_RUN_START, run_id=run_dir.name, op_id="", text="")
    fb = SimpleNamespace(feedback=SimpleNamespace(
        arm="xarm", op_id="s1", index=0, total=1, phase=node.Draw.Feedback.PHASE_DRAW, arc_m=0.008))
    current = [("draw/ros/strokes/current", ("3d", 1)), ("draw/ros/design/current", ("2d", 1))]

    bridge._on_event(start)
    bridge._on_tick()
    bridge.events.clear()
    bridge._on_feedback(fb)
    assert bridge.events == current

    (run_dir / "meta.json").write_text(json.dumps({"status": "interrupted", "ended_at": "2026-11-21T12:01:00"}))
    bridge._on_tick()
    assert bridge.drawing is False
    assert bridge.events[-2:] == [("draw/ros/strokes", ("clear", True)), ("draw/ros/design", ("clear", True))]

    bridge.events.clear()
    bridge._on_feedback(fb)
    bridge._on_tick()
    assert bridge.events == []

    (run_dir / "meta.json").write_text(json.dumps({"status": "running"}))
    bridge._on_event(start)
    assert bridge.drawing is False
    bridge.events.clear()
    bridge._on_feedback(fb)
    assert bridge.events == current
    bridge._on_tick()
    assert bridge.drawing is True


def test_page_follows_live_topic_between_draws_and_when_ledger_page_has_no_used_pose(tmp_path):
    """Between draws (or after restarting on an ended run), draw/ros/page must follow live /tatbot/page on a flat
    plane and turn grey on SOURCE_LOST rather than staying frozen on the ended run's ledger pose and fitted surface;
    a ledger page row without `used` must also stay on live /tatbot/page."""
    run_dir = _curved_page_run(tmp_path, "20261121T122000Z-node-draw", {"status": "running"})
    moved_pose = np.eye(4)
    moved_pose[0, 3] = 0.90

    bridge = _PageBridge(tmp_path)
    lost_msg = SimpleNamespace(pattern_id="fixed", source=node.Page.SOURCE_LOST)
    bridge._on_page(lost_msg)
    bridge._on_tick()
    assert len(bridge.page_logs) == 1
    strips, kw = bridge.page_logs[-1][1][1], bridge.page_logs[-1][1][2]
    assert np.isclose(strips[0][:-1, 0].mean(), 0.30)
    assert np.allclose(strips[0][:, 2], 0.02)
    assert kw["colors"] == [node.scene.PAGE_RGB]

    bridge.dirty.clear()
    bridge._on_page(lost_msg)
    assert "page" not in bridge.dirty                          # active draw keeps its ledger page

    (run_dir / "meta.json").write_text(json.dumps({"status": "ok", "ended_at": "2026-11-21T12:25:00Z"}))
    bridge._on_tick()                                          # draw ends -> switches back to live /tatbot/page
    assert len(bridge.page_logs) == 2
    strips, kw = bridge.page_logs[-1][1][1], bridge.page_logs[-1][1][2]
    assert np.isclose(strips[0][:-1, 0].mean(), 0.75)
    assert np.allclose(strips[0][:, 2], 0.0)
    assert kw["colors"] == [node.scene.LOST_RGB]

    bridge.frames["page/fixed"] = moved_pose
    bridge._on_page(SimpleNamespace(pattern_id="fixed", source=node.Page.SOURCE_FIXED))
    assert "page" in bridge.dirty
    bridge._on_tick()
    strips, kw = bridge.page_logs[-1][1][1], bridge.page_logs[-1][1][2]
    assert np.isclose(strips[0][:-1, 0].mean(), 0.90)
    assert kw["colors"] == [node.scene.PAGE_RGB]

    restarted = _PageBridge(tmp_path)                         # fresh bridge started after the run ended
    restarted._on_page(lost_msg)
    restarted._on_tick()
    strips, kw = restarted.page_logs[-1][1][1], restarted.page_logs[-1][1][2]
    assert np.isclose(strips[0][:-1, 0].mean(), 0.75)
    assert np.allclose(strips[0][:, 2], 0.0)
    assert kw["colors"] == [node.scene.LOST_RGB]

    # Ledger page row lacking `used` while drawing still uses live /tatbot/page and honours SOURCE_LOST
    bridge.drawing = True
    bridge.run.page = {"source": "pending"}
    bridge.dirty.clear()
    bridge._on_page(lost_msg)
    assert "page" in bridge.dirty
    bridge._log_page()
    assert bridge.page_logs[-1][1][2]["colors"] == [node.scene.LOST_RGB]


def test_resuming_before_run_start_restores_the_ledger_page_and_surface(tmp_path):
    """When a paused or interrupted run's meta.json flips back to running before KIND_RUN_START arrives (or if that
    event is missed), _blank_between_draws must dirty `page` so draw/ros/page switches back from live /tatbot/page to
    the run's ledger pose and fitted surface alongside strokes/planned and strokes/done."""
    run_dir = _curved_page_run(tmp_path, "20261121T122500Z-node-draw",
                               {"status": "interrupted", "ended_at": "2026-11-21T12:26:00Z"})
    bridge = _PageBridge(tmp_path)
    bridge._on_page(SimpleNamespace(pattern_id="fixed", source=node.Page.SOURCE_LOST))
    bridge._on_tick()
    assert bridge.drawing is False and len(bridge.page_logs) == 1
    assert np.isclose(bridge.page_logs[-1][1][1][0][:-1, 0].mean(), 0.75)
    assert bridge.page_logs[-1][1][2]["colors"] == [node.scene.LOST_RGB]

    # Resume writes status="running" to meta.json before bag startup and KIND_RUN_START.
    meta = run_dir / "meta.json"
    meta.write_text(json.dumps({"status": "running", "ended_at": "2026-11-21T12:26:00Z"}))
    mtime = meta.stat().st_mtime + 1.0
    os.utime(meta, (mtime, mtime))
    bridge._on_tick()
    assert bridge.drawing is True and len(bridge.page_logs) == 2
    strips, kw = bridge.page_logs[-1][1][1], bridge.page_logs[-1][1][2]
    assert np.isclose(strips[0][:-1, 0].mean(), 0.30)
    assert np.allclose(strips[0][:, 2], 0.02)
    assert kw["colors"] == [node.scene.PAGE_RGB]


def test_blanking_an_ended_run_clears_fresh_feedback_on_the_status_board(tmp_path):
    """If a run finalizes without a run_end event arriving first, blanking must clear cached Draw feedback so the
    status board does not report `phase DRAW` and `op 1/1` OK beside an ended run."""
    run_dir = _stroke_run(tmp_path, "20261121T123000Z-node-draw")
    (run_dir / "meta.json").write_text(json.dumps({"status": "running"}))

    class StatusBridge(_CallbackBridge):
        _log_status = node.RerunBridge._log_status

    bridge = StatusBridge(tmp_path)
    bridge.arms, bridge.stack = ["xarm"], {}
    bridge.safety, bridge.wrist, bridge.caps, bridge.palette = {}, {}, None, None
    bridge.rr.Boxes2D = dict
    bridge.rr.TextDocument = lambda text, **kw: text
    bridge.rr.MediaType = SimpleNamespace(MARKDOWN="text/markdown")
    bridge._on_tick()
    fb = SimpleNamespace(feedback=SimpleNamespace(
        arm="xarm", op_id="s1", index=0, total=1, phase=node.Draw.Feedback.PHASE_DRAW, arc_m=0.008))
    bridge._on_feedback(fb)
    bridge._on_tick()
    assert bridge.board["phase"][0].startswith("phase DRAW") and bridge.board["op"] == ("op 1/1", "ok")

    (run_dir / "meta.json").write_text(json.dumps({"status": "interrupted", "ended_at": "2027-01-15T08:00:00Z"}))
    bridge.now = 1800000000.5                                  # within FRESH_S (2.0 s) of the last feedback
    bridge._on_tick()
    assert bridge.feedback is None
    assert bridge.board["run"][1] == "off"
    assert bridge.board["op"] == ("done 0/1", "off")
    assert bridge.board["phase"] == ("phase -", "off")


def test_live_page_updates_move_planned_and_done_strokes_before_ledger_page(tmp_path):
    """While drawing without a ledger page `used` pose, strokes/planned and strokes/done sit on live /tatbot/page,
    so a live /tatbot/page update must dirty planned and done alongside page instead of leaving them at the old pose."""
    run_dir = _stroke_run(tmp_path, "20261121T123500Z-node-draw")
    (run_dir / "meta.json").write_text(json.dumps({"status": "running"}))
    (run_dir / "ledger.jsonl").write_text(json.dumps({
        "t": 1800000000.0, "arm": "xarm", "event": "done", "op": "s1", "line": [[0.0, 0.0], [0.02, 0.0]],
    }) + "\n")

    logged = {}

    class Bridge(_PageBridge):
        _log_planned = node.RerunBridge._log_planned
        _log_done = node.RerunBridge._log_done
        _drawn = node.RerunBridge._drawn

        def __init__(self):
            super().__init__(tmp_path)
            self.rr.log = _log_into(logged)

    bridge = Bridge()
    msg = SimpleNamespace(pattern_id="fixed", source=node.Page.SOURCE_FIXED)
    bridge._on_page(msg)
    bridge._on_tick()
    assert np.isclose(logged["draw/ros/strokes/planned"][1][0][0, 0], 0.75)
    assert np.isclose(logged["draw/ros/strokes/done"][1][0][0, 0], 0.75)

    moved_pose = np.eye(4)
    moved_pose[0, 3] = 0.90
    bridge.frames["page/fixed"] = moved_pose
    logged.clear()
    bridge._on_page(msg)
    assert {"page", "planned", "done"} <= bridge.dirty
    bridge._on_tick()
    assert np.isclose(logged["draw/ros/page"][1][0][:-1, 0].mean(), 0.90)
    assert np.isclose(logged["draw/ros/strokes/planned"][1][0][0, 0], 0.90)
    assert np.isclose(logged["draw/ros/strokes/done"][1][0][0, 0], 0.90)

    bridge.drawing = False
    bridge.dirty.clear()
    bridge._on_page(msg)
    assert bridge.dirty == {"page"}


@pytest.mark.parametrize("tf_pending", [False, True], ids=["moved-page", "late-tf"])
def test_current_stroke_follows_page_pose_without_more_draw_feedback(tmp_path, tf_pending):
    class Bridge(_PageBridge):
        _log_planned = node.RerunBridge._log_planned

    _stroke_run(tmp_path, "draw")
    bridge = Bridge(tmp_path)
    bridge._follow("draw")
    logged = {}
    bridge.rr.log = _log_into(logged)
    page = SimpleNamespace(pattern_id="fixed", source=node.Page.SOURCE_FIXED)
    bridge._on_page(page)
    bridge._on_tick()

    if tf_pending:
        del bridge.frames["page/fixed"]
    fb = SimpleNamespace(arm="xarm", op_id="s1", index=0, total=1, phase=node.Draw.Feedback.PHASE_DRAW, arc_m=0.008)
    bridge._on_feedback(SimpleNamespace(feedback=fb))
    entity = "draw/ros/strokes/current"
    if tf_pending:
        assert logged[entity][1] == []
    else:
        np.testing.assert_allclose(logged[entity][1][0][:, 0], [0.75, 0.758])
        bridge._on_page(page)

    pose = np.eye(4)
    pose[0, 3] = 0.90
    bridge.frames["page/fixed"] = pose
    bridge._on_tick()
    strips = logged[entity][1]
    assert len(strips) == 1
    np.testing.assert_allclose(strips[0][:, 0], [0.90, 0.908])


def test_startup_discovery_skips_draw_dirs_without_program_json(tmp_path):
    """A newer ros-draw directory lacking program.json must not hide an older complete draw run during startup scan."""
    good_id = "20261121T120000Z-node-good"
    good_dir = tmp_path / "ros-draw" / good_id
    good_dir.mkdir(parents=True)
    (good_dir / "program.json").write_text(json.dumps({"arm": "xarm", "ops": [], "resources": []}))
    (tmp_path / "ros-draw" / "20261121T120500Z-node-empty").mkdir(parents=True)

    bridge = _CallbackBridge(tmp_path)
    bridge._on_tick()
    assert bridge.run is not None and bridge.run.run_dir.name == good_id and bridge.followed is True


def test_meshes_the_hub_holds_are_not_sent_again(tmp_path):
    """A bridge restart used to log every mesh static again into a hub that keeps every copy."""
    path = tmp_path / "link.stl"
    path.write_bytes(b"solid link")
    visual = {"link": "xarm/link1", "name": "visual_0", "kind": "mesh", "path": path, "rgba": None,
              "scale": [1.0, 1.0, 1.0], "link_from_visual": np.eye(4)}

    class Statics(dict):
        def holds(self, name, digest):
            return self.get(name) == digest

        def note(self, name, digest, recording):
            self[name] = digest

    class Bridge:
        _meshes = node.RerunBridge._meshes

        def __init__(self, statics):
            self.statics, self.sent, self.failed = statics, [], set()
            self.rr = SimpleNamespace(
                Clear=lambda recursive: "clear", Asset3D=lambda **kw: ("asset", kw), Cylinders3D=dict,
                get_global_data_recording=lambda: None, log=lambda entity, value, static: self.sent.append(entity))
            self._pose = lambda *args, **kwargs: None

        def get_logger(self):
            return SimpleNamespace(warning=lambda text: pytest.fail(text))

    statics = Statics()
    first = Bridge(statics)
    assert first._meshes("draw/ros/robot", lambda: [visual]) == ["xarm/link1"]
    assert first.sent == ["draw/ros/robot", "draw/ros/robot/xarm/link1/visual_0"]   # what stood there before goes
    again = Bridge(statics)
    assert again._meshes("draw/ros/robot", lambda: [visual]) == ["xarm/link1"] and again.sent == []
    path.write_bytes(b"solid other")
    changed = Bridge(statics)
    changed._meshes("draw/ros/robot", lambda: [visual])
    assert len(changed.sent) == 2


def test_wrist_state_persists_across_bridge_restarts_for_same_hub(tmp_path):
    """A restarted bridge against the same hub keeps the last wrist timestamp instead of reporting 'no frame yet'."""
    state_path = tmp_path / "rerun-wrist.json"
    connect = "rerun+http://127.0.0.1:9876/proxy"
    hub = "boot1:1234:5678"
    node._save_wrist_state(state_path, connect, hub, {"xarm": {"t": 1000.0, "latest": False}})

    restored = node._load_wrist_state(state_path, connect, hub, now_s=1030.0)
    assert restored == {"xarm": {"t": 1000.0, "latest": False}}
    # Different hub instance (hub restarted): do not carry stale wrist state
    assert node._load_wrist_state(state_path, connect, "boot1:9999:0000", now_s=1030.0) == {}
    # Expired (> 24 h): ignored
    assert node._load_wrist_state(state_path, connect, hub, now_s=1000.0 + node.WRIST_STATE_MAX_AGE_S + 1.0) == {}
    # Offline file sink (connect is None): never reads or writes
    file_path = tmp_path / "file-wrist.json"
    node._save_wrist_state(file_path, None, None, {"xarm": {"t": 1000.0, "latest": False}})
    assert not file_path.exists()
    assert node._load_wrist_state(state_path, None, hub, now_s=1030.0) == {}


def test_overhead_follows_registration_in_level_without_a_second_viewer():
    rows, statics = {}, set()
    rr = SimpleNamespace(log=_log_into(rows, statics), Clear=dict, Boxes3D=dict, Cylinders3D=dict)
    bridge = SimpleNamespace(repo=node.repo_root(), rr=rr, stack={"hardware": "real"})
    bridge._measured_table = lambda: node.RerunBridge._measured_table(bridge)
    reg = json.loads((bridge.repo / "config/studio-scene.json").read_text())["rig"]["overhead"]
    base = np.array(reg["optical_from_base"])
    node.RerunBridge._log_overhead(bridge, base)
    root = "draw/ros/level/overhead/"
    assert set(rows) == statics
    assert {root + name for name in ("lower_table_top", "hero_elbow", "panel_diffuser", "d555_rgb")} <= statics
    middle, height, depth = rows[root + "d555_body"]["sizes"][0]
    radius = rows[root + "d555_end_left"]["radii"][0]
    assert (middle + 2 * radius, height, depth) == pytest.approx((0.167, 0.042, 0.048))
    first = rows[root + "hero_socket"]["centers"][0]
    base[0, 3] += 0.01
    node.RerunBridge._log_overhead(bridge, base)
    np.testing.assert_allclose(rows[root + "hero_socket"]["centers"][0], first)
    rgb = base @ [*rows[root + "d555_rgb"]["centers"][0], 1]
    np.testing.assert_allclose(rgb[:3], [0, 0, 0.006], atol=1e-7)

    for link, start, end in (("lower", "shoulder", "elbow"), ("upper", "elbow", "pivot")):
        a, b = (rows[root + "hero_" + key]["centers"][0] for key in (start, end))
        rod = rows[root + "hero_" + link]
        assert np.linalg.norm(b - a) == pytest.approx(rod["lengths"][0])
        np.testing.assert_allclose(rod["centers"][0], (a + b) / 2)

    rows.clear()
    bridge.stack = {"hardware": "sim"}
    node.RerunBridge._log_overhead(bridge, np.eye(4))
    assert root + "hero_socket" not in rows
    rgb = np.array(reg["optical_from_base"]) @ [*rows[root + "d555_rgb"]["centers"][0], 1]
    np.testing.assert_allclose(rgb[:3], [0, 0, 0.006], atol=1e-7)

"""Forearm designs stay clear of stickers and the skin's edge, or are refused in plain words."""

from __future__ import annotations

import json
from pathlib import Path

from tatbot_mcp.backends.mock import MockBackend
from tatbot_mcp.backends.real import CmdResult, RealBackend
from tatbot_mcp.backends.sim2 import Sim2Backend
from tatbot_mcp.models import DesignEntry
from tatbot_mcp.placement import (
    FOREARM_LAYOUT_FILE,
    MARGIN_MM,
    QUIET_SCALE,
    check_centred_placement,
    corridor_from_layout,
    layout_from_mapping,
    load_design_strokes,
    save_limb_layout,
    sticker_box,
)

REPO_ROOT = Path(__file__).resolve().parents[3]

# Realistic forearm stickers sitting near the page centre, so a centred design overlaps them.
NEAR_CENTRE_STICKERS = [
    {"id": 1, "center_mm": [-9.4, -20.5], "side_mm": 12.0},
    {"id": 2, "center_mm": [-2.9, -10.3], "side_mm": 12.0},
]
END_PATCH_STICKERS = [
    {"id": 11, "center_mm": [0.0, -80.0], "side_mm": 15.0},
    {"id": 12, "center_mm": [8.0, -78.0], "side_mm": 12.0},
    {"id": 13, "center_mm": [0.0, 80.0], "side_mm": 15.0},
    {"id": 14, "center_mm": [-6.0, 78.0], "side_mm": 12.0},
]


def _square(width_mm: float) -> list[list[tuple[float, float]]]:
    h = width_mm / 2.0
    return [[(-h, -h), (h, -h), (h, h), (-h, h), (-h, -h)]]


def test_a_design_between_two_end_patches_fits():
    corridor = corridor_from_layout(END_PATCH_STICKERS, patches=[[11, 12], [13, 14]])
    assert check_centred_placement(_square(20.0), END_PATCH_STICKERS, corridor, width_mm=20.0).ok
    box = sticker_box(center_mm=[-9.4, -20.5], side_mm=12.0)
    assert abs(box.half_u - (6.0 * QUIET_SCALE + MARGIN_MM)) < 1e-9


def test_a_design_that_covers_a_central_sticker_at_every_turn_is_refused():
    corridor = corridor_from_layout(NEAR_CENTRE_STICKERS, forearm_width_mm=70.0)
    strokes = [[(x, y) for y in (-15.0, 15.0)] for x in range(-15, 16, 2)]
    placed = check_centred_placement(strokes, NEAR_CENTRE_STICKERS, corridor, width_mm=30.0)
    assert not placed.ok and "30 mm" in placed.message


def test_a_design_wider_than_the_forearm_is_refused_with_a_width_that_fits():
    corridor = corridor_from_layout([], forearm_width_mm=55.0)
    assert check_centred_placement(_square(30.0), [], corridor, width_mm=30.0).ok
    wide = check_centred_placement(_square(50.0), [], corridor, width_mm=50.0)
    assert not wide.ok
    assert "50 mm" in wide.message and "stickers" in wide.message and "forearm" in wide.message
    assert wide.max_width_mm == 45.0 and "45 mm" in wide.message
    assert "[" not in wide.message and "obb" not in wide.message.lower()


def _limb_layout(x_shift_m: float = 0.0) -> dict[str, list[list[float]]]:
    """The limb watch's `layout`: each sticker's corners in the limb's frame, in metres."""
    def square(cx: float, cy: float, h: float = 0.0075) -> list[list[float]]:
        return [[cx + x_shift_m + sx * h, cy + sy * h, 0.0] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return {"101": square(-0.070, 0.0), "102": square(-0.040, 0.010), "201": square(0.070, 0.0), "202": square(0.055, -0.010)}


def test_the_check_is_made_about_the_pages_centre_at_any_turn_of_the_arm():
    """The session's page has its centre midway between the inner sticker edges, not at the limb frame's origin, and
    its x along the robot base's, so a design that fits only along or only across the arm is not refused."""
    layout = layout_from_mapping({"site": "forearm:left", "patches": [[101, 102], [201, 202]], "layout": _limb_layout()})
    assert layout is not None
    corridor = corridor_from_layout(layout["stickers"], patches=layout["patches"])
    for w, h in ((60.0, 20.0), (20.0, 60.0)):
        bar = [[(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2), (-w / 2, -h / 2)]]
        assert check_centred_placement(bar, layout["stickers"], corridor, width_mm=w).ok
    assert not check_centred_placement(_square(60.0), layout["stickers"], corridor, width_mm=60.0).ok


def test_artwork_polylines_are_read_centred_on_the_canvas(tmp_path: Path):
    design = tmp_path / "sun-1"
    (design / "acq").mkdir(parents=True)
    artwork = {
        "program": {
            "canvas_m": {"width": 0.030, "height": 0.030},
            "layers": [{"elements": [{"closed": False, "points_m": [[0.0, 0.0], [0.030, 0.030]]}]}],
        }
    }
    (design / "acq" / "artwork.json").write_text(json.dumps(artwork))
    (design / "job.json").write_text(json.dumps({"size_mm": [30]}))
    strokes, width = load_design_strokes(design)
    assert width == 30.0
    assert strokes[0][0] == (-15.0, -15.0) and strokes[0][-1] == (15.0, 15.0)


def _write_station_design(root: Path, name: str, width_mm: int) -> Path:
    design = root / "designs" / name
    (design / "acq").mkdir(parents=True)
    artwork = {
        "content_sha256": "abc",
        "program": {
            "canvas_m": {"width": width_mm / 1000.0, "height": width_mm / 1000.0},
            "layers": [{"elements": [{
                "closed": True,
                "points_m": [[0.0, 0.0], [width_mm / 1000.0, 0.0],
                             [width_mm / 1000.0, width_mm / 1000.0], [0.0, width_mm / 1000.0]],
            }]}],
        },
    }
    (design / "acq" / "artwork.json").write_text(json.dumps(artwork))
    (design / "job.json").write_text(json.dumps({"size_mm": [width_mm], "drawing_set": {"pens": [{"id": "pen0"}]}}))
    return design


def _real_runner(seen: list[list[str]], tool: str = "lutin-3rl-bugpin"):
    def run(argv: list[str], _timeout: float) -> CmdResult:
        seen.append(argv)
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": tool}))
        if "compile" in argv:
            out = Path(argv[argv.index("-o") + 1])
            out.mkdir(parents=True, exist_ok=True)
            at = next(a.split("=", 1)[1] for a in argv if a.startswith("--at="))
            x_mm, y_mm = (float(v) for v in at.split(","))
            (out / "program.json").write_text(json.dumps({
                "resources": [{"tool": {"id": tool}}],
                "placement": {"site": "forearm:left"},
                "at_m": [x_mm / 1000.0, y_mm / 1000.0],
            }))
            return CmdResult(0, json.dumps({"est_s": 60.0, "strokes": 4, "dips": 0}))
        return CmdResult(0, json.dumps({"status": "no_run"}))
    return run


def _forearm_station(tmp_path: Path, tool: str = "kasimir-felt-marker") -> tuple[RealBackend, list[list[str]]]:
    from tatbot_mcp.ui.scene import SITE_STATE_FILE, save_site_state

    save_site_state(tmp_path / SITE_STATE_FILE, "forearm:left", False)
    seen: list[list[str]] = []
    return RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=_real_runner(seen, tool)), seen


def test_the_limb_the_watch_learned_refuses_an_oversize_design_before_anything_moves(tmp_path: Path):
    real, seen = _forearm_station(tmp_path)
    _write_station_design(tmp_path, "sun-1", 35)
    _write_station_design(tmp_path, "wide-1", 60)
    save_limb_layout(tmp_path / FOREARM_LAYOUT_FILE, {
        "site": "forearm:left", "state": "ready", "patches": [[101, 102], [201, 202]], "layout": _limb_layout()})
    early, _, plan = real.prepare_draw("sun-1")
    assert early is None and plan is not None
    # Drawn at the page's centre: an offset found in the limb's frame lands elsewhere on the page.
    assert "--at=0,0" in next(cmd for cmd in seen if "compile" in cmd)

    seen.clear()
    refused, _, plan = real.prepare_draw("wide-1")
    assert refused is not None and refused.status == "refused" and plan is None
    assert "does not fit clear of the stickers" in refused.message
    assert not any("compile" in cmd or cmd[1:3] == ["ros", "draw"] for cmd in seen)


def test_a_rehearsal_is_compiled_for_the_site_and_tool_now_not_an_earlier_visitors(tmp_path: Path):
    from tatbot_mcp.ui.scene import SITE_STATE_FILE, save_site_state

    real, seen = _forearm_station(tmp_path)
    _write_station_design(tmp_path, "sun-1", 30)
    assert real.prepare_draw("sun-1")[2] is not None
    save_site_state(tmp_path / SITE_STATE_FILE, "forearm:right", False)
    seen.clear()
    assert real.prepare_draw("sun-1", in_air=True)[2] is not None
    compile_cmd = next(cmd for cmd in seen if "compile" in cmd)
    assert compile_cmd[compile_cmd.index("--site") + 1] == "forearm:right"


def test_real_backend_keeps_origin_when_no_forearm_layout_is_enrolled(tmp_path: Path):
    from tatbot_mcp.ui.scene import SITE_STATE_FILE, save_site_state

    save_site_state(tmp_path / SITE_STATE_FILE, "forearm:left", False)
    _write_station_design(tmp_path, "plain-1", 25)
    seen: list[list[str]] = []
    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=_real_runner(seen))
    early, _, plan = real.prepare_draw("plain-1")
    assert early is None and plan is not None
    compile_cmd = next(cmd for cmd in seen if "compile" in cmd)
    assert "--at=0,0" in compile_cmd


def _mock_with_layout(backend: MockBackend, width_mm: int = 30) -> MockBackend:
    backend.station_designs.append(DesignEntry(name="sun-1", kind="station", minutes=4, inks=["true_black"]))
    backend.design_width_mm = float(width_mm)
    backend.forearm_stickers = list(NEAR_CENTRE_STICKERS)
    backend.forearm_width_mm = 70.0
    return backend


def test_mock_and_sim2_prepare_draw_refuse_before_motion():
    for make in (MockBackend, lambda: Sim2Backend(repo_root=REPO_ROOT)):
        fits = _mock_with_layout(make())
        fits.forearm_stickers = list(END_PATCH_STICKERS)
        early, _, plan = fits.prepare_draw("sun-1")
        assert early is None and plan is not None
        assert fits.execute_draw("sun-1", plan=plan).ok

        blocked = _mock_with_layout(make(), width_mm=55)
        blocked.forearm_width_mm = 55.0
        refused, _, plan = blocked.prepare_draw("sun-1")
        assert refused is not None and refused.status == "refused" and plan is None
        assert "does not fit clear of the stickers" in refused.message
        assert blocked.active_draw is None


def test_sub_millimetre_center_mm_is_not_scaled_as_metres():
    layout = layout_from_mapping({"stickers": [{"id": 1, "center_mm": [0.5, -0.25], "side_mm": 12.0}]})
    assert layout is not None
    assert layout["stickers"][0]["center_mm"] == [0.5, -0.25]


def test_real_backend_draws_on_the_bare_skin_the_overhead_finds_on_a_scalp(tmp_path: Path):
    from tatbot_mcp.backends.real import HEAD_PAGE_FILE
    from tatbot_mcp.ui.scene import SITE_STATE_FILE, save_site_state

    save_site_state(tmp_path / SITE_STATE_FILE, "scalp", False)
    design = _write_station_design(tmp_path, "star-1", 18)
    seen: list[list[str]] = []
    room, compiled = [True], _real_runner(seen, "kasimir-felt-marker")

    def runner(argv: list[str], timeout: float) -> CmdResult:
        if "patch" not in argv:
            result = compiled(argv, timeout)
            if "compile" in argv:
                program = Path(argv[argv.index("-o") + 1]) / "program.json"
                program.write_text(program.read_text().replace("forearm:left", "scalp"))
            return result
        seen.append(argv)
        if not room[0]:
            return CmdResult(3, "", "no bare patch of 18 by 18 mm is left near the top of the head")
        return CmdResult(0, json.dumps({"ok": True, "frame": [[1, 0, 0, 0.3]], "at_mm": [39.0, -21.0], "profile": "p",
                                        "size_m": [0.2, 0.2], "clear_m": [0.18, 0.18], "tilt_deg": 30.8}))

    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=runner)
    early, _, plan = real.prepare_draw("star-1")
    assert early is None and plan is not None
    compile_cmd = next(cmd for cmd in seen if "compile" in cmd)
    page = Path(compile_cmd[compile_cmd.index("--constellation") + 1])
    assert "--at=39.0,-21.0" in compile_cmd and set(json.loads(page.read_text())) == {"frame", "profile", "size_m", "clear_m"}
    assert real.execute_draw("star-1", plan=plan).status == "started"
    assert sum("patch" in cmd for cmd in seen) == 1          # approved and sent: one place, one program
    assert not (design / "prepared" / HEAD_PAGE_FILE).exists()   # that skin is drawn on: the next draw looks again

    room[0] = False
    refused, _, _ = real.prepare_draw("star-1")
    assert refused is not None and refused.status == "refused" and "no bare patch" in refused.message


def test_load_design_strokes_reads_multilayer_artwork_directories(tmp_path: Path):
    from tatbot_mcp.placement import design_extent, load_design_strokes

    demo = tmp_path / "demo" / "big-demo"
    layer_acq = demo / "acq" / "layer1-black"
    layer_job = demo / "jobs" / "layer1-black"
    layer_acq.mkdir(parents=True)
    layer_job.mkdir(parents=True)
    (layer_job / "job.json").write_text(json.dumps({"size_mm": 90}))
    (layer_acq / "artwork.json").write_text(json.dumps({
        "canvas_m": {"width": 0.090, "height": 0.134},
        "layers": [{
            "elements": [{
                "points": [[0.005, 0.005], [0.085, 0.005], [0.085, 0.129], [0.005, 0.129]],
            }],
        }],
    }))
    strokes, width = load_design_strokes(demo)
    assert width == 90.0
    assert len(strokes) == 1
    extent_w, extent_h = design_extent(demo)
    assert extent_w >= 79.0 and extent_h >= 123.0


def test_real_forearm_layout_cache_is_scoped_to_active_site(tmp_path: Path):
    from tatbot_mcp.ui.scene import SITE_STATE_FILE, save_site_state

    save_site_state(tmp_path / SITE_STATE_FILE, "forearm:left", False)
    real = RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=lambda _a, _t: CmdResult(0, "{}"))
    record = {
        "site": "forearm:left",
        "stickers": [{"id": 1, "center_mm": [0.0, 0.0], "side_mm": 12.0}],
    }
    real._remember_forearm_layout("measure", "forearm:left", record, ok=True)
    assert real._read_forearm_layout() is not None
    save_site_state(tmp_path / SITE_STATE_FILE, "forearm:right", False)
    assert real._read_forearm_layout() is None
    save_site_state(tmp_path / SITE_STATE_FILE, "forearm:left", False)
    real._remember_forearm_layout("enroll", "forearm:left", {"record": {"patches": [[7], [8]]}}, ok=True)
    assert real._read_forearm_layout() is None   # another person's arm: the last one's stickers are gone


def test_a_clear_drops_the_last_visitors_stickers_and_keeps_the_next_ones(tmp_path: Path):
    from tatbot_mcp.ui import app as kiosk_app
    from tatbot_mcp.ui.live_scene import LiveSceneBridge
    from tatbot_mcp.ui.session import KioskSession

    kept = tmp_path / FOREARM_LAYOUT_FILE
    bridge = LiveSceneBridge(site_id="forearm:left", auto_connect=False)
    h = kiosk_app._UIHandlers(session=KioskSession(mcp_url="http://127.0.0.1:9/mcp", model="mock"),
                              repo_root=REPO_ROOT, backend_kind="real", scene=bridge, station_dir=tmp_path)

    def report(layout: dict) -> None:
        bridge.ingest_limb({"payload": {"site": "forearm:left", "state": "ready", "patches": [[101, 102], [201, 202]],
                                        "layout": layout}})
        h._keep_limb_layout()

    report(_limb_layout())
    assert json.loads(kept.read_text())["layout"] == _limb_layout()
    h._drop_limb_layout()
    assert not kept.exists()
    report(_limb_layout())                 # the watch has not let go of the last visitor yet
    assert not kept.exists()
    report({})
    report(_limb_layout(0.004))
    assert json.loads(kept.read_text())["layout"] == _limb_layout(0.004)
    report({})                             # and it forgets one by itself
    assert not kept.exists()


def test_a_station_nobody_has_tapped_draws_on_the_site_its_screen_shows(tmp_path: Path):
    from tatbot_mcp.ui.live_scene import LiveSceneBridge
    from tatbot_mcp.ui.scene import SITE_STATE_FILE

    shown = LiveSceneBridge(state_path=tmp_path / SITE_STATE_FILE, auto_connect=False).site_id
    assert RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path)._active_site_id() == shown

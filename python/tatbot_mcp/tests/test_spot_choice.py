"""A spot chosen on the 3D limb, or in words, is where the arm's program draws and scans."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tatbot_mcp.backends.real import CmdResult, RealBackend
from tatbot_mcp.placement import FOREARM_LAYOUT_FILE, save_limb_layout
from tatbot_mcp.spots import SPOT_FILE, load_board, read_spots
from tatbot_mcp.ui.scene import SITE_STATE_FILE, save_site_state

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(REPO_ROOT / "python" / "tatbot_contracts" / "src"))
SITE = "forearm:left"
WRIST = (201, 202)


def _limb(tmp_path: Path, *, first_id: int = 101, wrist: tuple[int, ...] = WRIST, lies: float | None = 0.0) -> None:
    """The limb the kiosk's page wrote for the daemon: 110 mm of clear skin between two patches."""
    def square(cx: float, cy: float, h: float = 0.0075) -> list[list[float]]:
        return [[cx + sx * h, cy + sy * h, 0.0] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ids = [first_id, first_id + 1, first_id + 100, first_id + 101]
    at = ((-0.080, 0.0), (-0.065, 0.006), (0.080, 0.0), (0.065, -0.006))
    save_limb_layout(tmp_path / FOREARM_LAYOUT_FILE, {
        "site": SITE, "state": "ready", "patches": [ids[:2], ids[2:]], "lies_deg": lies,
        "layout": {str(m): square(*xy) for m, xy in zip(ids, at, strict=True)}}, wrist)


def _design(root: Path, name: str, width_mm: int) -> None:
    w = width_mm / 1000.0
    design = root / "designs" / name
    (design / "acq").mkdir(parents=True)
    (design / "acq" / "artwork.json").write_text(json.dumps({"content_sha256": "abc", "program": {
        "canvas_m": {"width": w, "height": w},
        "layers": [{"elements": [{"closed": True, "points_m": [[0.0, 0.0], [w, 0.0], [w, w], [0.0, w]]}]}]}}))
    (design / "job.json").write_text(json.dumps({"size_mm": [width_mm], "drawing_set": {"pens": [{"id": "pen0"}]}}))


class Commands:
    """What the `tatbot` commands answer: a compiler that keeps the page it is given, and a draw that starts."""

    def __init__(self, tool: str) -> None:
        self.tool, self.compiles, self.draws, self.measured = tool, [], [], True
        self.stack_up = True
        self.run, self.watch = {"status": "no_run"}, {}

    def __call__(self, argv: list[str], _timeout: float) -> CmdResult:
        if "cartridge" in argv:
            return CmdResult(0, json.dumps({"ok": True, "tool_id": self.tool}))
        if "compile" in argv:
            self.compiles.append(argv)
            page = json.loads(Path(argv[argv.index("--constellation") + 1]).read_text()) if "--constellation" in argv else {}
            out = Path(argv[argv.index("-o") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "program.json").write_text(json.dumps({
                "resources": [{"tool": {"id": self.tool}}], "placement": {"site": SITE}, "page": {"constellation": page}}))
            return CmdResult(0, json.dumps({"est_s": 60.0, "strokes": 4, "dips": 0}))
        if argv[1:3] == ["ros", "draw"]:
            self.draws.append(argv)
            return CmdResult(0, "started")
        if argv[0].endswith("station-progress") and argv[1] == "draw":
            return CmdResult(0, json.dumps(self.run))
        if argv[1:3] == ["ros", "status"]:
            return CmdResult(0, json.dumps({"arm": "xarm", "registration_watch": self.watch, "units": {"session": "active" if self.stack_up else "inactive"}, "page": {"summary": {"measured": 0}},
                                            "stack": {"safety": {"xarm": {"estop_ok": True, "latched": False, "landed": True}}} if self.stack_up else None}))
        if argv[1:4] == ["ros", "constellation", "status"]:
            kept = {"limb_deg": 12.0, "stickers_deg": 12.0, "measured_utc": "now" if self.measured else None}
            return CmdResult(0, json.dumps({"ok": True, "sites": {SITE: kept}, "in_view": [], "watch": {"site": SITE, "running": True}}))
        return CmdResult(0, json.dumps({"status": "no_run"}))


def _station(tmp_path: Path, tool: str = "kasimir-felt-marker") -> tuple[RealBackend, Commands]:
    save_site_state(tmp_path / SITE_STATE_FILE, SITE, False)
    _limb(tmp_path)
    run = Commands(tool)
    return RealBackend(repo_root=REPO_ROOT, station_dir=tmp_path, runner=run,
                       ultrasound_status={"link": "streaming", "contact": 0.0, "source": "probe"}), run


def test_a_tapped_spot_is_the_one_the_program_is_compiled_for(tmp_path: Path):
    from tatbot_contracts import ros_program

    real, run = _station(tmp_path)
    _design(tmp_path, "sun-1", 25)
    said = real.choose_spot(point_mm=(30.0, 4.0))
    assert said.ok and said.message == "The drawing goes 30 mm toward the wrist."
    early, summary, plan = real.prepare_draw("sun-1")
    assert early is None and plan is not None and summary.endswith(", 30 mm toward the wrist")
    [compiled] = run.compiles
    page = json.loads(Path(compiled[compiled.index("--constellation") + 1]).read_text())
    assert page == {"spot": {"toward": [201, 202], "along_m": 0.03, "across_m": 0.004}} and "--at=0,0" in compiled
    assert compiled[compiled.index("--site") + 1] == SITE
    assert ros_program.limb_spot(page) == page["spot"]   # as the program keeps it: the same spot is no new program
    assert real.prepare_draw("sun-1")[2] is not None and len(run.compiles) == 1

    real.choose_spot("middle")
    assert real.prepare_draw("sun-1")[1].endswith("min") and len(run.compiles) == 2
    assert "--constellation" not in run.compiles[-1]


def test_a_drawing_that_never_touched_the_skin_is_not_kept_as_drawn(tmp_path: Path):
    """2026-12-31: stopped before the pen touched, it stood on the 3D arm as drawn, and the next one went beside it."""
    real, run = _station(tmp_path)
    _design(tmp_path, "sun-1", 25)
    for k, (went, kept) in enumerate((({}, 0), ({"drew": True}, 1))):
        assert real.execute_draw("sun-1", plan=real.prepare_draw("sun-1")[2]).ok
        run.run = {"run": f"20270101T00000{k}Z-node-ab12", "status": "running", "program": run.draws[-1][3], "ops": 4}
        real.live_state()
        assert len(load_board(tmp_path / SPOT_FILE).drawn) == 1, "while it goes, it is where the work is"
        run.run |= {"status": "fail", "ended": "cancelled", **went}
        real.live_state()
        assert len(load_board(tmp_path / SPOT_FILE).drawn) == kept


def test_a_camera_that_moved_is_in_the_robot_state_before_a_run_holds_for_it(tmp_path: Path):
    real, run = _station(tmp_path)
    assert not real.live_state().arm.overhead_moved
    run.watch = {"wrist_alert": True, "last": {"high": True, "median_px": 6.0, "limit_px": 4.0}}
    arm = real.live_state(force_ros=True).arm
    assert arm.overhead_moved and not any("camera has moved" in why for why in arm.blockers), "it stops nothing by itself"


def test_a_design_asked_to_be_shown_is_laid_on_the_3d_limb(tmp_path: Path):
    real, _ = _station(tmp_path)   # the kiosk said "on the screen now" over a bare arm, 2026-12-30
    _design(tmp_path, "sun-1", 25)
    assert real.designs("show", "sun-1").ok
    real.show_spot()
    now = read_spots(tmp_path / SPOT_FILE)["now"]
    assert (now["kind"], now["design"]) == ("drawing", "sun-1") and now["lines"]


def test_a_spot_moved_after_the_question_starts_nothing(tmp_path: Path):
    real, run = _station(tmp_path)
    _design(tmp_path, "sun-1", 25)
    real.choose_spot(point_mm=(30.0, 0.0))
    plan = real.prepare_draw("sun-1")[2]
    real.choose_spot(point_mm=(-30.0, 0.0))
    assert not real.execute_draw("sun-1", plan=plan).ok and not run.draws


def test_a_scan_presses_at_the_spot_and_shows_the_skin_its_probe_covers(tmp_path: Path):
    from tatbot_contracts import ros_program

    real, run = _station(tmp_path, "eagleview-dual-convex")
    assert real.choose_spot(point_mm=(12.0, 0.0)).message == "The scan goes 12 mm toward the wrist."
    real.show_spot()
    now = read_spots(tmp_path / SPOT_FILE)["now"]
    assert (now["kind"], now["on_limb"]) == ("scan", True) and len(now["lines"][0]) == 5
    refused, summary, plan = real.prepare_scan(None)
    assert refused is None and plan is not None and "left forearm, 12 mm toward the wrist" in summary
    assert real.execute_scan(plan).ok
    made = json.loads(Path(run.draws[0][3]).read_text())
    assert made["page"]["constellation"]["spot"] == {"toward": [201, 202], "along_m": 0.012, "across_m": 0.0}
    ros_program.validate_for_execution(made)

    real.choose_spot("wrist end")   # as near the stickers as the probe fits: a scan is never refused for its place
    kept = load_board(tmp_path / SPOT_FILE).chosen
    assert kept is not None and 10.0 < kept.along_mm < 25.0

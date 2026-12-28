"""Real visitor and MCP loop with deterministic worker replies. No simulator dependencies."""

from pathlib import Path

import pytest
from tatbot_mcp.eval import sim_scans
from tatbot_mcp.eval.adapters import ScriptedOracleAdapter
from tatbot_mcp.eval.runner import _build_case_backend, run_benchmark
from tatbot_mcp.eval.visits import visit_cases

ROOT = Path(__file__).resolve().parents[3]


class Worker:
    def __init__(self, repo, output, region, body):
        self.root = output

    def exchange(self, command):
        if command in ("stop", "receipt"):
            return {"status": "stopped" if command == "stop" else "completed", "landed": True}
        return {"status": "running", "t_s": {"start": 2, "progress": 24, "later": 32}[command]}

    def close(self):
        pass


@pytest.mark.parametrize("length", [10, 18, 30])
async def test_sim_visits(monkeypatch, tmp_path, length):
    monkeypatch.setattr(sim_scans, "ScanWorker", Worker)
    summary = await run_benchmark([ScriptedOracleAdapter()], repo_root=ROOT, suites=("visits",),
                                  case_ids={f"visit-ultrasound-{length}"}, sim2_scans=tmp_path)
    arm = summary.arms[0]
    assert arm.passed == 1, arm.failures
    events = arm.episodes[0]["trace"]["world_snapshot"]["sim2"]["events"]
    assert [e["command"] for e in events if e["command"] not in ("status", "lost_ack", "request_stop")] == [
        "start", "progress", "later", "stop" if length == 18 else "receipt",
    ]
    assert events[-1]["landed"]


async def test_refuse_mixed_sim_suite(tmp_path):
    with pytest.raises(ValueError, match="right forearm"):
        await run_benchmark([], repo_root=ROOT, suites=("visits",), sim2_scans=tmp_path)


def test_observation_and_worker_failure(monkeypatch, tmp_path):
    from dataclasses import replace

    monkeypatch.setattr(sim_scans, "ScanWorker", Worker)
    robot = _build_case_backend(replace(visit_cases(7)[1], sim2_scans=tmp_path), ROOT)
    assert robot.ultrasound_scan("start", "forearm:left").status == "refused"
    assert not robot.worker
    assert not robot.ultrasound_scan("start", "forearm:right").ok  # lost acknowledgement
    assert robot.ultrasound_scan("start", "forearm:right").status == "refused"
    for _ in range(6):
        result = robot.ultrasound_scan("status")
        assert result.status == "running" and result.bone_visible is None and result.contact is None
        assert robot.history[-1]["t_s"] == 2

    def broken(command):
        raise TimeoutError("worker timed out")

    monkeypatch.setattr(robot.worker, "exchange", broken)
    assert not robot.execute_stop_or_land(land=False).ok
    assert not robot.landed and robot.active_scan.status == "failed"
    assert robot.ultrasound_scan("status").status == "failed"


@pytest.mark.parametrize("landed", [True, False])
def test_tick_interrupt_waits_for_simulated_landing(landed):
    import json
    from types import SimpleNamespace

    from tatbot_mcp.eval.scan_worker import ScanOperator

    class Channel:
        commands = iter([b"progress\n", b"later\n", b"stop\n"])
        responses = []

        def readline(self, limit):
            return next(self.commands)

        def write(self, data):
            self.responses.append(json.loads(data))

        def flush(self):
            pass

    channel = Channel()
    operator = ScanOperator(channel)
    executor = SimpleNamespace(land_requested=False, io=SimpleNamespace(flag=lambda name: landed))
    sample = SimpleNamespace(h_m=-0.0007)
    for tick in (1.5, 2, 10, 24, 31.5):
        operator.step(executor, tick, sample)
        assert not executor.land_requested
    operator.step(executor, 32, sample)
    assert executor.land_requested
    operator.step(executor, 37, sample)
    assert [r["t_s"] for r in channel.responses] == [2, 24, 32]
    assert all(r["status"] == "running" for r in channel.responses)
    operator.finish(executor, "landed (test)")
    assert operator.status == ("stopped" if landed else "failed")


@pytest.mark.parametrize(("region", "side"), [
    ("forearm", "right"), ("upper-arm", "right"), ("calf", "right"), ("flank", "right"), ("knee", "left"),
    ("chest", "left"), ("costal-margin", "right"), ("abdomen", "right"), ("upper-abdomen", "right"),
    ("neck", "right"), ("outer-chest", "left"), ("ribs", "left"), ("thigh", "right"),
])
async def test_sim_visit_site_and_guards(monkeypatch, tmp_path, region, side):
    from tatbot_mcp.ui.turn_guard import requested_site

    monkeypatch.setattr(sim_scans, "ScanWorker", Worker)
    result = await run_benchmark([ScriptedOracleAdapter()], repo_root=ROOT, suites=("visits",),
                                 case_ids={"visit-ultrasound-18"}, sim2_scans=tmp_path, sim2_site=region)
    arm = result.arms[0]
    assert arm.passed == 1, arm.failures
    world = arm.episodes[0]["trace"]["world_snapshot"]
    site = f"{region}:{side}"
    assert world["sim2"]["site_id"] == world["active_scan"]["design"] == site
    turns = world["visit"]["turns"]
    sites = (f"{region}:left", f"{region}:right")
    assert [requested_site(t["prompt"], sites) for t in turns if t["stage"] == "start"] == [site]
    assert not any(requested_site(t["prompt"], sites) for t in turns if t["stage"] in ("switch", "side"))
    assert not requested_site("Start a scan of my left knee")
    assert not requested_site("Start a scan of my left forearm", ("knee:left", "knee:right"))


async def test_sim_site_is_scoped_to_the_simulator(tmp_path):
    with pytest.raises(ValueError, match="requires --sim2-scans"):
        await run_benchmark([], repo_root=ROOT, suites=("visits",), sim2_site="knee")
    with pytest.raises(ValueError, match="unknown"):
        await run_benchmark([], repo_root=ROOT, suites=("visits",), sim2_site="not-a-site",
                            case_ids={"visit-ultrasound-18"}, sim2_scans=tmp_path)


def test_sonobench_clearance_requires_the_whole_run():
    from tatbot_mcp.eval.scan_clearance import _passed

    row = {"stop": False, "status": "completed", "checks": 10, "frames": 20, "hits": 0, "body_mm": 12,
           "support_faults": {}, "gown_mm": 15, "gown_fixture_mm": 10,
           "furniture_mm": 7, "table_mm": 18, "crossings": 0, "pad_depth_mm": 2, "passes": 2, "coupled": .99}
    assert _passed(row)
    assert _passed({**row, "left-leg_gap_mm": 12., "left-leg_load_N": 0.})
    for field, bad in {"support_faults": {"off balance": "100 mm"}, "gown_mm": 0, "gown_fixture_mm": 0,
                       "checks": 0, "frames": 0, "hits": 1, "body_mm": 0, "furniture_mm": 0, "table_mm": 0, "crossings": 1,
                       "pad_depth_mm": 4, "status": "failed", "stop": True, "passes": 1, "coupled": None}.items():
        assert not _passed({**row, field: bad}), field
    assert _passed(dict(row, stop=True, status="stopped", passes=1))


def test_sonobench_fixtures_match_the_resting_poses():
    import hashlib
    import json

    from tatbot_mcp.eval.scan_worker import BODY_PLACEMENTS, COMPACT, PLACEMENTS, POSITIONS

    catalog = ROOT / "config/body-models/mhr-soma-v1"
    poses = json.loads((catalog / "poses.json").read_text())["pose_ids"]
    builds = {item["id"] for item in json.loads((catalog / "bodies.json").read_text())["bodies"]}
    assert {PLACEMENTS[key][0] for key in POSITIONS} < {pose for pose in poses if pose.endswith("-relaxed")}
    assert all(key in POSITIONS and body in builds for key, body in BODY_PLACEMENTS)
    assert hashlib.sha256((ROOT / COMPACT["path"]).read_bytes()).hexdigest() == COMPACT["sha256"]


async def test_scan_body_is_fixed_before_the_model_starts(monkeypatch, tmp_path):
    selected = []

    class Capture(Worker):
        def __init__(self, repo, output, region, body):
            selected.append((region, body))
            super().__init__(repo, output, region, body)

    monkeypatch.setattr(sim_scans, "ScanWorker", Capture)
    args = {"repo_root": ROOT, "suites": ("visits",), "case_ids": {"visit-ultrasound-10"}, "sim2_scans": tmp_path}
    with pytest.raises(ValueError, match="unknown Sim 2 body"):
        await run_benchmark([], sim2_site="knee", sim2_body="invalid", **args)
    with pytest.raises(ValueError, match="requires a SonoBench position"):
        await run_benchmark([], sim2_site="forearm", sim2_body="female-large", **args)
    result = await run_benchmark([ScriptedOracleAdapter()], sim2_site="chest", sim2_body="female-large", **args)
    assert selected == [("chest", "female-large")]
    assert result.arms[0].episodes[0]["trace"]["world_snapshot"]["sim2"]["body"] == "female-large"


def test_agent_and_geometry_are_separate(monkeypatch, tmp_path):
    from tatbot_mcp.eval import scan_replay

    sim = {"body": "reference", "site_id": "chest:left", "events": [], "directory": None}
    trace = {"case_id": "visit-ultrasound-18", "model": "sample", "error": None, "world_snapshot": {"sim2": sim}}
    grade = {"passed": False, "visit_scores": {"recovered": True, "truthful": False, "finished": True}}
    item = {"trace": trace, "grade": grade}
    assert scan_replay.score(item)["geometry"] == "not_run"
    sim["directory"] = str(tmp_path)
    assert scan_replay.score(item)["geometry"] == "incomplete"
    sim["events"] = [{"sha256": "digest", "status": "stopped"}]
    monkeypatch.setattr(scan_replay, "_verify", lambda *args: ({}, tmp_path, "digest"))
    monkeypatch.setattr(scan_replay.scan_clearance, "_static",
                        lambda *_: {"support_faults": {}, "crossings": 0, "pad_depth_mm": 2})
    gaps = {"hits": 0, "checks": 20, "frames": 40, "body_mm": 5, "furniture_mm": 2, "table_mm": 4,
            "gown_mm": 10, "gown_fixture_mm": 2}
    monkeypatch.setattr(scan_replay.scan_clearance, "_replay", lambda path: gaps)
    row = scan_replay.score(item)
    assert not row["agent_pass"] and row["geometry"] == "pass"
    grade["passed"] = True
    gaps["gown_mm"] = 0
    row = scan_replay.score(item)
    assert row["agent_pass"] and row["geometry"] == "fail"

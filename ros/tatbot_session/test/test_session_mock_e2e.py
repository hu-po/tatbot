"""End to end on ros2_control mock hardware: compile a square -> Draw -> every op done in the ledger ->
MCAP bag -> drawn.svg; a crash-left `sent` op waits for SKIP.
Mock hardware never latches, so the e-stop, touch and land paths run in test_session_fake_e2e."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import session_graph as sg

pytestmark = pytest.mark.skipif(not sg.ZENOHD.exists(), reason="needs ROS 2 Jazzy with rmw_zenoh_cpp")


@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    g = sg.Graph(tmp_path_factory.mktemp("mock_e2e"))
    stack = sg.base_stack(hardware="mock")
    stack["page"]["fixed"]["xarm"]["xyz"][2] = 0.040   # synthetic raised skin, reachable looking straight down
    stack["touch"]["enabled"] = True
    stack["sensing"] = {"wrist": "real"}   # fixture_session supplies the deterministic sensor port
    stack["page"].update(carry_max_s=0.0, track={"mode": "off"})
    stack["page"]["locate"].update(wrist=True, poses=1, frames=1, settle_s=0.0, holds=False)
    stack["page"]["surface"].update(frames=5, pool=1)
    try:
        yield g.up(sg.mock_urdf(), stack, motion=sg.fast_motion(mock=True), sensing=True)
    finally:
        g.stop()


def test_status_and_idle_decide(graph):
    right = sg.last_json(graph.client("status", "--json").stdout)["safety"]["xarm"]
    assert right["estop_ok"] is True and right["latched"] is False and right["estop_source"] == 0
    # the graph's sim switch answers at once: off, with a fresh reply (a stack with no switch reports age -1)
    assert right["machine_off"] is True and right["machine_powered"] is False
    assert 0.0 <= right["machine_reply_age_s"] < 1.0
    decide = sg.last_json(graph.client("decide", "continue").stdout)
    assert decide["accepted"] is False and "nothing waits" in decide["reason"]


def test_draw_square_to_completion(graph):
    program = sg.square_program(graph.tmp, name="square")
    proc = graph.client("draw", str(program), timeout=150)
    result = sg.last_json(proc.stdout)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ops = json.loads(program.read_text())["ops"]
    assert result["done"] == len(ops) and result["uncertain"] == []
    rows = sg.ledger(result["run_dir"])
    progress = [row for row in rows if row['event'] in ('sent', 'done')]
    assert progress[0]['event'] == 'done' and progress[0]['op'] == 't0000'
    assert [row['event'] for row in progress[1:]] == ['sent', 'done']*(len(ops)-1)
    # the set-up's page, then the one its stroke's hold placed (page.surface.holds stroke): no holds in the set-up
    pages = [row for row in rows if row['event'] == 'page']
    strokes = [op['id'] for op in ops if op['op'] == 'stroke']
    assert len(pages) == 2 and 'op' not in pages[0] and pages[1]['op'] == strokes[0]
    run = Path(result["run_dir"])
    assert list((run / "bag").glob("*.mcap")) and (run / "bag" / "metadata.yaml").is_file()
    info = graph.run(["ros2", "bag", "info", str(run / "bag")], timeout=30).stdout
    for topic in ("/joint_states", "/tatbot/events", "/tatbot/goals", "/xarm_arm_controller/controller_state"):
        assert topic in info, info
    svg = (run / "drawn.svg").read_text()
    assert 'id="drawn-s0001-0"' in svg and 'id="plan-s0001"' in svg
    meta = json.loads((run / "meta.json").read_text())
    assert meta["status"] == "ok" and meta["hardware"] == "mock" and meta["arms"]["xarm"]["tool"]
    page = json.loads((run / "page.json").read_text())
    assert page["pattern_id"] == "fixed_xarm"
    # a curved page takes no locate views: its stroke's own hold reads the print from 10 mm (the owner, 2026-11-19)
    assert "locate" not in page
    # On the 10 mm square the gauge steps down at the far corner, then samples both flanks and the start.
    assert len(page["touches"]) == 4 and all(t["method"] == "wrist gauge" for t in page["touches"])
    assert [g["touch"] for g in page["gauge"]] == [0, 0, 1, 2, 3]
    assert page["gauge"][0]["height_m"] > page["gauge"][1]["height_m"]
    report = page["surface"]["report"]
    assert report["holds"] == 4 and abs(report["residual_m"][0]) <= 0.0009
    # the run records what drew it: the live stack's runtime, its loaded controller code, and the draw's timing
    identity, live = graph.runtime()
    assert live and meta['runtime'] == identity
    native = meta['runtime']['controller']
    assert native['complete'], native
    libraries = {Path(item['path']).name for item in native['files']}
    assert {'ros2_control_node', 'libjoint_trajectory_controller.so', 'libmock_components.so'} <= libraries
    from tatbot_session import timing

    drawn = timing.summarize(run / 'run.jsonl')
    assert drawn['complete'] and drawn['duration_s'] > 0
    assert len(drawn['attempts']) == 1 and meta['draw_timing'] == drawn
    # the planner's slow-downs over the goal's plans (diagnostic): meta.json and one console line at its end
    assert meta['plan_slowdowns']['plans'] > 0
    assert 'plan slow-downs (diagnostic): ' in (run / 'console.log').read_text()
    from tatbot_contracts.ros_pipeline import report

    pipeline = report(run)
    assert pipeline['recording_complete'], pipeline['errors']
    assert pipeline['hardware_modes'] == ['mock']
    assert pipeline['coverage']['goals_sent'] > 0
    assert pipeline['coverage']['goals_with_controller_feedback'] > 0
    assert pipeline['metrics']['send_to_first_controller_feedback_s']['n'] > 0
    assert pipeline['metrics']['newest_source_receipt_age_at_draw_feedback_s']['p95_s'] is None
    assert pipeline['metrics'] == meta['pipeline_timing']['metrics']
    graph.last_run = result["run_id"]


@pytest.mark.slow
def test_resume_crash_left_sent_waits_for_skip(graph):
    # the cancel lands in the first square (26 s); the resume skips it and draws the second (10 s) inside its minute
    program = sg.square_program(graph.tmp, name='crash', sides=(.006, .002), speed_m_s=.001)
    original = graph.client_bg('draw', str(program), log='crash-client.log')
    try:
        assert graph.wait_for('crash-client.log', ' draw', 90)
        assert graph.client('cancel').returncode == 0
        original.wait(timeout=60)
    finally:
        graph.end(original)
    result = sg.last_json((graph.tmp/'crash-client.log').read_text())
    run_id, run_dir = result['run_id'], Path(result['run_dir'])
    op_id, last = (op['id'] for op in json.loads(program.read_text())['ops'] if op['op'] == 'stroke')
    with (run_dir / "ledger.jsonl").open("a") as stream:  # a crash right after `sent`
        stream.write(json.dumps({"t": time.time(), "event": "sent", "arm": "xarm", "op": op_id, "index": 1,
                                 "arc_m": 0.0}) + "\n")
    proc = graph.client_bg("draw", "", "--run-id", run_id, log="resume-client.log")
    try:
        assert graph.wait_for("resume-client.log", " uncertain "+op_id, 60)
        assert sg.last_json(graph.client("decide", "skip").stdout)["accepted"] is True
        assert proc.wait(timeout=60) == 0
    finally:
        graph.end(proc)
    rows = sg.ledger(run_dir)
    progress = [row for row in rows if row.get('op') == op_id and row['event'] in ('skipped', 'decision')]
    assert progress[-1]['event'] == 'skipped' and progress[-2]['decision'] == 'skip'
    assert [row['event'] for row in rows if row.get('op') == last][-1] == 'done'
    assert (run_dir / "bag-2").is_dir()
    meta = json.loads((run_dir/'meta.json').read_text())
    measured = meta['draw_timing']
    assert measured['complete'] and len(measured['attempts']) == 2
    assert measured['duration_s'] == sum(a['duration_s'] for a in measured['attempts'])
    assert measured['duration_s'] > meta['duration_s']

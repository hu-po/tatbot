"""The pipeline report is an offline CLI, including unknown historical evidence."""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def call(*args):
    return subprocess.run([str(ROOT / 'scripts/tatbot'), 'ros', 'timing', *map(str, args)],
                          cwd=ROOT, env={**os.environ, 'TATBOT_CLI_NO_AUDIT': '1'},
                          capture_output=True, text=True)


def test_missing_timing_is_unknown_json_and_never_filled_from_run_duration(tmp_path):
    (tmp_path / 'meta.json').write_text(json.dumps({'duration_s': 123.}))
    result = call(tmp_path, '--json')
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report['schema'] == 'tatbot.pipeline-timing/1'
    assert not report['recording_complete']
    assert report['metrics']['plan_to_send_s']['p95_s'] is None
    assert 'sdk_command_application_s' in report['unmeasured']


def test_dry_run_is_read_only_and_does_not_create_reports(tmp_path):
    result = call(tmp_path, '--write', '--dry-run', '--json')
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.iterdir())
    assert 'ros_pipeline.py' in result.stdout


def test_historical_report_can_be_regenerated_without_ros(tmp_path):
    result = call(tmp_path, '--write')
    assert result.returncode == 1
    assert 'unknown' in result.stdout
    assert json.loads((tmp_path / 'pipeline-timing-summary.json').read_text())['recording_complete'] is False
    assert (tmp_path / 'pipeline-timing-report.md').is_file()


def row(i, stage, t, **fields):
    attempt = fields.pop('attempt', 'a')
    return json.dumps({'schema': 'tatbot.pipeline-timing/1', 'id': f'{attempt}:{i}', 'attempt': attempt, 'stage': stage,
                       'clock_domain': 'host_monotonic', 't_s': t, 'host_mono_s': t, **fields})


def test_recorded_resume_cannot_hide_an_uninstrumented_first_attempt(tmp_path):
    from tatbot_contracts.ros_pipeline import report

    events = [{'kind': 'run.start'}, {'kind': 'run.end'}, {'kind': 'run.resume'},
              {'kind': 'draw.attempt.start', 'attempt': 'a'}]
    (tmp_path / 'run.jsonl').write_text('\n'.join(map(json.dumps, events)) + '\n')
    rows = [row(0, 'attempt_start', 10), row(1, 'attempt_end', 13), row(2, 'writer_status', 13, closed=True)]
    (tmp_path / 'pipeline-timing.jsonl').write_text('\n'.join(rows) + '\n')

    summary = report(tmp_path)
    assert not summary['recording_complete']
    assert summary['errors'] and summary['wall']['wall_s'] == 3


def test_oldest_camera_ages_are_unknown_when_a_snapshot_measurement_is_missing(tmp_path):
    from tatbot_contracts.ros_pipeline import report

    first = row(1, 'measurement', 2, camera=1, frame_receipt_t_s=2, oldest_frame_receipt_t_s=1)
    second = row(2, 'measurement', 3, camera=2, frame_receipt_t_s=1, oldest_frame_receipt_t_s=0)
    path = tmp_path / 'pipeline-timing.jsonl'
    for readings, oldest_camera, oldest_input in [([first, second], 5, 6), ([first], None, None)]:
        rows = [row(0, 'attempt_start', 0), *readings, row(3, 'estimate_snapshot', 4, measurements=['a:1', 'a:2']),
                row(4, 'goal_sent', 5, op='s1', source='a:3'), row(5, 'controller_feedback', 6, phase=5, goal='a:4'),
                row(6, 'attempt_end', 7), row(7, 'writer_status', 7, closed=True)]
        path.write_text('\n'.join(rows) + '\n')
        metrics = report(tmp_path)['metrics']
        assert metrics['newest_source_receipt_age_at_draw_feedback_s']['max_s'] == 4
        assert metrics['oldest_latest_camera_receipt_age_at_draw_feedback_s']['max_s'] == oldest_camera
        assert metrics['oldest_input_frame_receipt_age_at_draw_feedback_s']['max_s'] == oldest_input


def test_the_wall_time_splits_into_goal_phases_ops_and_the_holds_between(tmp_path):
    """A stroke goal's planned phases (its tag), a hover move of no op, and the time between them the arm held."""
    from tatbot_contracts.ros_pipeline import markdown, report

    stroke = json.dumps({'op': 's0003', 'phases': [[0.0, 2], [0.5, 3], [1.5, 5], [3.0, 6]]})
    rows = [row(0, 'attempt_start', 0.0), row(1, 'goal_sent', 1.0, op='s0003', tag=stroke, contains_draw=True),
            row(2, 'goal_result', 5.0, goal='a:1'), row(3, 'goal_sent', 7.0, op='', tag='{"op":"","phases":[[0.0,2]]}'),
            row(4, 'goal_result', 8.0, goal='a:3'), row(5, 'attempt_end', 10.0)]
    (tmp_path / 'pipeline-timing.jsonl').write_text('\n'.join(rows) + '\n')
    wall = report(tmp_path)['wall']
    assert wall == {'wall_s': 10.0, 'in_goals_s': 5.0, 'between_goals_s': 5.0, 'strokes': 1,
                    'by_phase_s': {'travel': 1.5, 'draw': 1.5, 'descend': 1.0, 'lift': 1.0},
                    'by_op_s': {'stroke': 4.0, 'other': 1.0}}
    assert '| goal phase: draw | 0.0 | 15% |' in markdown(report(tmp_path))


def test_rejected_stroke_neither_interrupts_a_running_goal_nor_accrues_draw_time(tmp_path):
    from tatbot_contracts.ros_pipeline import report

    rows = [row(0, 'attempt_start', 0), row(1, 'goal_sent', 1, op='', tag='{"phases":[[0,2]]}'),
            row(2, 'goal_accepted', 1.1, goal='a:1', accepted=True),
            row(3, 'goal_sent', 3, op='s0001', tag='{"phases":[[0,5]]}', contains_draw=True),
            row(4, 'goal_accepted', 3.1, goal='a:3', accepted=False), row(5, 'goal_result', 5, goal='a:1'),
            row(6, 'attempt_end', 10), row(7, 'writer_status', 10, closed=True)]
    (tmp_path / 'pipeline-timing.jsonl').write_text('\n'.join(rows) + '\n')
    summary = report(tmp_path)
    assert summary['coverage']['goals_rejected'] == 1
    assert summary['wall'] == {'wall_s': 10, 'in_goals_s': 4, 'between_goals_s': 6, 'strokes': 0,
                               'by_phase_s': {'travel': 4}, 'by_op_s': {'other': 4}}


def test_historical_wall_rounding_for_stroke_goals(tmp_path):
    from tatbot_contracts.ros_pipeline import markdown, report

    rows = [row(0, 'attempt_start', 0), row(1, 'goal_sent', .01, op='s1'),
            row(2, 'goal_result', .02, goal='a:1'), row(3, 'goal_sent', .04, op='s2'),
            row(4, 'goal_result', 2.98, goal='a:3'), row(5, 'attempt_end', 3)]
    (tmp_path / 'pipeline-timing.jsonl').write_text('\n'.join(rows))
    summary = report(tmp_path)
    assert summary['wall']['by_op_s'] == {'stroke': 3.0}
    assert 'Goals by op: stroke 0.1 min' in markdown(summary)


def test_historical_wall_rounding_across_attempts(tmp_path):
    from tatbot_contracts.ros_pipeline import report

    rows = [row(0, 'goal_sent', 0), row(1, 'goal_result', .01, goal='a:0'),
            row(0, 'goal_sent', 0, attempt='b'), row(1, 'goal_result', .02, attempt='b', goal='b:0'),
            row(2, 'goal_sent', .04, attempt='b'), row(3, 'goal_result', .06, attempt='b', goal='b:2')]
    (tmp_path / 'pipeline-timing.jsonl').write_text('\n'.join(rows))
    assert report(tmp_path)['wall']['in_goals_s'] == .1


def test_replacement_phase_times_follow_the_original_scheduled_start(tmp_path):
    from tatbot_contracts.ros_pipeline import report

    rows = [row(0, 'attempt_start', 0),
            row(1, 'goal_sent', 0.95, op='s0001', scheduled_start_t_s=1, tag='{"phases":[[0,2],[2,5]]}'),
            row(2, 'goal_sent', 3, op='s0001', scheduled_start_t_s=1, replacement_of='a:1',
                tag='{"phases":[[1.9,2],[2,5],[3,6]]}'),
            row(3, 'goal_result', 5, goal='a:2'), row(4, 'attempt_end', 6)]
    (tmp_path / 'pipeline-timing.jsonl').write_text('\n'.join(rows) + '\n')
    assert report(tmp_path)['wall']['by_phase_s'] == {'travel': 2, 'draw': 1, 'lift': 1}


def test_prescheduled_next_goal_does_not_cut_previous_goal_early_and_null_optional_fields_do_not_crash(tmp_path):
    from tatbot_contracts.ros_pipeline import report

    rows = [row(0, 'attempt_start', 0.0),
            row(1, 'measurement_applied', 0.5, applied=True, worker=None),
            row(2, 'estimate_snapshot', 0.6, measurements=None),
            row(3, 'goal_sent', 1.0, op='s0001', scheduled_start_t_s=1.0, tag='{"phases":[[0,5]]}', contains_draw=True),
            row(4, 'goal_sent', 3.0, op='s0002', source='a:2', scheduled_start_t_s=5.0, tag='{"phases":[[0,2]]}'),
            row(5, 'goal_result', 5.0, goal='a:3'),
            row(6, 'goal_result', 7.0, goal='a:4'),
            row(7, 'attempt_end', 7.0),
            row(8, 'writer_status', 7.0, closed=True),
            row(9, 'controller_feedback', 5.1, goal='a:4', phase=5)]
    (tmp_path / 'pipeline-timing.jsonl').write_text('\n'.join(rows) + '\n')
    summary = report(tmp_path)
    assert summary['recording_complete']
    assert summary['wall']['in_goals_s'] == 6.0 and summary['wall']['between_goals_s'] == 1.0
    assert summary['wall']['by_phase_s'] == {'draw': 4.0, 'travel': 2.0}
    assert summary['metrics']['estimator_worker_s']['n'] == 0
    assert summary['metrics']['newest_source_receipt_age_at_draw_feedback_s']['n'] == 0


def test_pending_goal_replaced_before_its_start_does_not_double_count_wall_time(tmp_path):
    from tatbot_contracts.ros_pipeline import report

    rows = [row(0, 'attempt_start', 0), row(1, 'goal_sent', 1, tag='{"phases":[[0,5]]}'),
            row(2, 'goal_sent', 3, scheduled_start_t_s=8, tag='{"phases":[[0,3]]}'),
            row(3, 'goal_sent', 4, tag='{"phases":[[0,2]]}'), row(4, 'attempt_end', 7)]
    (tmp_path / 'pipeline-timing.jsonl').write_text('\n'.join(rows) + '\n')
    wall = report(tmp_path)['wall']
    assert wall['between_goals_s'] == 1 and wall['by_phase_s'] == {'draw': 3, 'travel': 3}


def test_trace_close_is_idempotent_and_does_not_duplicate_writer_status(tmp_path):
    from tatbot_contracts.ros_pipeline import Trace, report

    clock = type('Clock', (), {'now': lambda self: 1.0})()
    trace = Trace(tmp_path, clock, attempt='a')
    first = trace.close()
    second = trace.close()
    assert first == second and first['closed'] is True
    assert report(tmp_path)['recording_complete'] is True


def test_close_can_finish_after_a_writer_timeout_and_records_the_error_once(tmp_path, monkeypatch):
    import threading

    from tatbot_contracts.ros_pipeline import Trace

    resume = threading.Event()
    write = Trace._write

    def delayed_write(trace):
        resume.wait(timeout=5)
        write(trace)

    monkeypatch.setattr(Trace, '_write', delayed_write)
    clock = type('Clock', (), {'now': lambda self: 1.0})()
    trace = Trace(tmp_path, clock)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(trace._thread, 'join', lambda timeout: None)
            first = trace.close()
    finally:
        resume.set()
    second = trace.close()
    assert not first['closed'] and second['closed'] and first['error'] == second['error']
    assert trace.close() == second
    stages = [json.loads(line)['stage'] for line in trace.path.read_text().splitlines()]
    assert stages == ['attempt_start', 'attempt_end', 'writer_status']

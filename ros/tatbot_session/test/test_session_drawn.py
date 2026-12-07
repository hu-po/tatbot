"""drawn.svg renders planned and measured strokes in page millimetres."""
import xml.etree.ElementTree as ET

import pytest
from tatbot_contracts import ros_drawn as drawn


def test_drawn_svg(tmp_path):
    program = {"ops": [{"op": "stroke", "id": "s0000", "closed": True,
                        "points_m": [[-0.01, -0.01], [0.01, -0.01], [0.01, 0.01], [-0.01, 0.01]]},
                       {"op": "pause", "id": "p0001"}]}
    path = drawn.write(tmp_path / "drawn.svg", program, {"s0000": [[[-0.01, -0.01], [0.0, -0.0101]], []]})
    root = ET.parse(path).getroot()
    paths = {p.get("id"): p.get("d") for p in root.iter("{http://www.w3.org/2000/svg}path")}
    assert paths["plan-s0000"].startswith("M 40.000 85.000") and paths["plan-s0000"].endswith("Z")
    assert paths["drawn-s0000-0"] == "M 40.000 85.000 L 50.000 85.100"
    assert root.get("viewBox") == "0 0 100.000 150.000"


@pytest.mark.parametrize('width', [.0004, None])
def test_each_resource_width_and_unknown_evidence_are_rendered(width):
    program = {'resources': [{'id': 'fine', 'tool': {'line_width_m': width}},
                             {'id': 'broad', 'tool': {'line_width_m': .001}}],
               'ops': [{'op': 'stroke', 'id': name, 'resource_id': name, 'closed': False,
                        'points_m': [[0, 0], [.001, 0]], 'generation_width_m': .0002} for name in ('fine', 'broad')]}
    root = ET.fromstring(drawn.render(program, {}))
    paths = {p.get('id'): p.get('stroke-width') for p in root.iter('{http://www.w3.org/2000/svg}path')}
    assert paths == {'plan-fine': '0.400' if width else '0.200', 'plan-broad': '1.000'}
    assert ('Physical width unknown' in ET.tostring(root).decode()) is (width is None)


def test_every_goals_measured_lines_come_back_from_the_ledger():
    rows = [{'arm': 'xarm', 'event': 'aborted', 'op': 's1', 'line': [[0, 0], [.001, 0]]},
            {'arm': 'xarm', 'event': 'sent', 'op': 's1'},
            {'arm': 'xarm', 'event': 'done', 'op': 's1', 'line': [[.001, 0], [.002, 0]]},
            {'arm': 'left', 'event': 'done', 'op': 's1', 'line': [[0, 0], [1, 1]]}]
    assert drawn.from_rows(rows, 'xarm') == {'s1': [rows[0]['line'], rows[2]['line']]}


def test_each_goals_timed_samples_come_back_with_their_commanded_arcs():
    rows = [{'arm': 'xarm', 'event': 'sent', 'op': 's1', 'arc_m': 0.0},
            {'arm': 'xarm', 'event': 'aborted', 'op': 's1', 'arc_m': 0.012, 'line': [[0, 0], [.001, 0]],
             'line_t': [0.0, .05], 'line_arc': [0.0, .001]},
            {'arm': 'xarm', 'event': 'done', 'op': 's1', 'arc_m': 0.02, 'line': [[.012, 0]], 'line_t': [0.0],
             'line_arc': [.012]},
            {'arm': 'xarm', 'event': 'done', 'op': 's2', 'arc_m': 0.01, 'line': [[0, 0]]},      # before line_t
            {'arm': 'left', 'event': 'done', 'op': 's1', 'line': [[0, 0]], 'line_t': [0.0], 'line_arc': [0.0]}]
    assert drawn.timed_from_rows(rows, 'xarm') == {'s1': [
        {'line': rows[1]['line'], 't': [0.0, .05], 'arc': [0.0, .001], 'done': False},
        {'line': rows[2]['line'], 't': [0.0], 'arc': [.012], 'done': True}]}


def test_a_blended_strokes_recorded_page_arcs_give_its_rounded_dose(tmp_path):
    import numpy as np
    from tatbot_ink import dose
    from tatbot_motion import load_motion, plan, timelaw
    from tatbot_session.ledger import Ledger

    op = {"id": "s1", "op": "stroke", "resource_id": "ink", "generation_width_m": .004,
          "points_m": [[0., 0.], [0., 0.], [.010, 0.], [.010, .010], [.020, .010]]}
    program = {"ops": [op], "page": {"clear_m": [.1, .1], "size_m": [.1, .1]}, "draw_speed_m_s": .0035,
               "resources": [{"id": "ink", "tool": {"id": "pen", "line_width_m": .004}}]}
    motion = load_motion()
    motion["corners"]["blend_radius_m"] = .002
    xy, page_arc = plan.blend_corners(np.array(op["points_m"]), .002)
    rounded = timelaw.arc_lengths(xy)
    times = (rounded / program["draw_speed_m_s"]).tolist()
    book = Ledger(tmp_path / "ledger.jsonl")
    book.append("done", "xarm", op="s1", arc_m=page_arc[-1], line=xy.tolist(), line_t=times, line_arc=page_arc.tolist())
    goals = drawn.timed_from_rows(book.rows(), "xarm")
    reference = {"s1": [{"line": xy.tolist(), "arc": rounded.tolist(), "t": times, "done": True}]}
    assert dose.drawn(program, motion, goals) == dose.drawn(program, motion, reference)

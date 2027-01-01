"""The program the ROS session executes: what validate_for_execution refuses before anything moves."""
import copy
import math

import pytest
from ros_program_fixtures import program
from tatbot_contracts.ros_program import started_at, validate_for_execution


@pytest.mark.parametrize('version', [None, '2', 3])
def test_another_version_is_refused(version):
    value = program()
    value['version'] = version
    with pytest.raises(ValueError, match='unsupported.*prepare it again'):
        validate_for_execution(value)


CHANGES = {
    'missing_resource': ('names no resource', lambda value: value.update(resources=[])),
    'first_stroke': ('initial tool change', lambda value: value['ops'].pop(0)),
    'missing_initial': ('initial tool change', lambda value: value['ops'][0].pop('initial')),
    'another_resource': ('names no resource', lambda value: value['ops'][1].update(resource_id='other')),
    'duplicate_op': ('twice', lambda value: value['ops'][1].update(id=value['ops'][0]['id'])),
    'nonfinite': ('finite 2D polyline', lambda value: value['ops'][1]['points_m'][0].__setitem__(0, float('nan'))),
    'off_page': ('clear area', lambda value: value['ops'][1]['points_m'][0].__setitem__(0, 1.)),
    'plane_page': ('constellation', lambda value: value['page'].update(kind='plane')),
    'dip_without_profile': ('dips at no cap', lambda value: value['ops'].insert(
        1, {'op': 'dip', 'id': 'd0001', 'resource_id': 'fitted', 'slot': 'cap'})),
    'pause': ('only tool_change, dip, stroke, stipple', lambda value: value['ops'].insert(
        1, {'op': 'pause', 'id': 'p0001', 'resource_id': 'fitted'})),
    'ride_without_stroke': ("riding tool's stroke_mm", lambda value: value['resources'][0].update(pen_mode='ride')),
    'slot_without_dipping': ('only a dipping tool', lambda value: value['resources'][0].update(slot='inkcap_medium_1')),
}


@pytest.mark.parametrize('change', sorted(CHANGES))
def test_a_program_the_executor_cannot_run_is_refused(change):
    value = program()
    message, edit = CHANGES[change]
    edit(value)
    with pytest.raises(ValueError, match=message):
        validate_for_execution(value)


def test_resume_matches_original_program_after_new_run_cli_options():
    from tatbot_contracts.ros_program import (
        ends_drawn,
        held_first,
        placed_at_site,
        resume_matches,
        with_pace,
        working_on,
    )

    orig = program()
    sent = placed_at_site(with_pace(ends_drawn(held_first(started_at(orig, 0.00375)), "fly"), "balanced"), "forearm:left")
    sent = working_on(sent, "practice")
    assert resume_matches(sent, orig)
    assert resume_matches(sent, sent)
    assert resume_matches({**sent, "rinse_first": True}, orig)
    other = {**orig, "draw_speed_m_s": 0.02}
    assert not resume_matches(sent, other)


def test_a_rehearsal_is_the_same_strokes_in_the_air_with_no_dips(monkeypatch):
    """ros_program.rehearsal: every resource hovers at the given height, its cap and dips gone and
    its rinse a manual change, one tool's resources one ink (no landing between them), the source's digest kept.
    The reported dip count follows the dip ops kept in each rehearsal."""
    from tatbot_contracts.ros_program import program_sha256, rehearsal

    value = program()
    dipping = copy.deepcopy(value['resources'][0])
    dipping['tool'].update(id='needles', ink='dip', stroke_mm=4.0, contact_reference='tube_end')
    dip = {'mm_per_dip': 100.0}
    value['resources'] = [{**dipping, 'id': 'black', 'ink_id': 'black', 'pen_mode': 'ride', 'slot': 'cap1',
                           'dip': dip, 'ride_fraction': 0.875},
                          {**dipping, 'id': 'grey', 'ink_id': 'grey', 'pen_mode': 'ride', 'slot': 'cap2', 'dip': dip}]
    stroke = {**value['ops'][1], 'resource_id': 'black'}
    value['ops'] = [{**value['ops'][0], 'resource_id': 'black'}, {'op': 'dip', 'id': 'd0001', 'resource_id': 'black',
                    'slot': 'cap1'}, stroke, {**value['ops'][0], 'id': 't0002', 'initial': False, 'resource_id': 'grey'},
                    {**stroke, 'id': 's0004', 'resource_id': 'grey'}]
    value['stats'] = {'dips': 1}
    import tatbot_contracts.ros_program as contract
    monkeypatch.setattr(contract, 'validate_dip', lambda dip: None)   # the profile's checks are the dip contract's
    contract.validate_for_execution(value)
    out = rehearsal(value, 0.006)
    assert [op['op'] for op in out['ops']] == ['tool_change', 'stroke', 'tool_change', 'stroke']
    assert out['stats']['dips'] == 0
    assert all(r['pen_mode'] == 'hover' and r['dip'] is None and r['slot'] is None and 'ride_fraction' not in r
               and r['hover_height_m'] == 0.006 and r['ink_id'] == 'black' for r in out['resources'])
    assert out['rehearsal'] == {'of': program_sha256(value), 'height_m': 0.006}
    assert [op['points_m'] for op in out['ops'] if op['op'] == 'stroke'] == [stroke['points_m']] * 2
    assert value['resources'][0]['pen_mode'] == 'ride'                   # the source is untouched
    assert rehearsal(value)['resources'][0].get('hover_height_m') is None
    with pytest.raises(ValueError, match='hover_height_m'):
        rehearsal(value, 0.001)
    dry = rehearsal(value, 0.006, 'cap9')   # dry dips (tatbot_session.cap): the dips kept, all into one empty cap
    assert [op['op'] for op in dry['ops']] == ['tool_change', 'dip', 'stroke', 'tool_change', 'stroke']
    assert [op['slot'] for op in dry['ops'] if op['op'] == 'dip'] == ['cap9']
    assert all(r['pen_mode'] == 'hover' and r['slot'] == 'cap9' and r['dip'] == dip for r in dry['resources'])
    assert dry['rehearsal'] == {'of': program_sha256(value), 'height_m': 0.006, 'dip_slot': 'cap9'}
    assert dry['stats']['dips'] == 1
    real = rehearsal(value, 0.006, real_dips=True)   # the dips practised over empty caps: each into its own
    assert [op['op'] for op in real['ops']] == ['tool_change', 'dip', 'stroke', 'tool_change', 'stroke']
    assert real['stats']['dips'] == 1
    assert [(r['slot'], r['ink_id'], r['dip_in_cap']) for r in real['resources']] == [('cap1', 'black', True),
                                                                                       ('cap2', 'grey', True)]
    assert all(r['pen_mode'] == 'hover' and 'ride_fraction' not in r for r in real['resources'])
    assert real['rehearsal'] == {'of': program_sha256(value), 'height_m': 0.006, 'real_dips': True}
    with pytest.raises(ValueError, match='not both'):
        rehearsal(value, 0.006, 'cap9', real_dips=True)


def test_every_rinse_drains_over_its_cup_whatever_the_datasheet_says():
    from tatbot_contracts.dip import (
        DRAIN_ABOVE_RIM_M,
        RINSE_DRAIN_S,
        resolve_rinse,
        rinse_drain,
        validate_rinse,
    )

    block = {"dwell_s": 0.5, "rinse_dwell_s": 30.0, "rinse_above_ink_m": 0.0}
    standard = {"drain_s": RINSE_DRAIN_S, "drain_above_rim_m": DRAIN_ABOVE_RIM_M}
    for sheet in (block, {**block, "rinse_drain_s": 0.0}, {**block, "rinse_drain_s": 4.0}):   # no key governs it
        rinse = resolve_rinse(sheet, "rinse_cup", "water")
        assert {k: rinse[k] for k in standard} == standard
    old = {k: v for k, v in rinse.items() if not k.startswith("drain")}   # a program compiled before: still drains
    validate_rinse(old)
    assert rinse_drain(old) == standard and rinse_drain({**old, "drain_s": 5.0})["drain_s"] == 5.0
    for bad in ({"drain_s": 10.0}, {"drain_s": 0.0, "drain_above_rim_m": 0.003}, {"drain_above_rim_m": 0.003}):
        with pytest.raises(ValueError, match="a rinse that states its drain"):
            validate_rinse({**old, **bad})


@pytest.mark.parametrize('mutate', [
    lambda p: (p['page'].update(clear_m=[math.nan, math.nan]),
               p['ops'][1].update(points_m=[[10.0, 10.0], [10.01, 10.0]])),
    lambda p: (p['page'].update(size_m=[math.inf, math.inf], clear_m=[math.inf, math.inf]),
               p['ops'][1].update(points_m=[[10.0, 10.0], [10.01, 10.0]])),
    lambda p: (p['resources'][0]['tool'].update(line_width_m=math.nan),
               p['ops'][1].update(points_m=[[10.0, 10.0], [10.01, 10.0]])),
    lambda p: (p['page'].update(size_m=[0.1, 0.15, 0.2], clear_m=[0.062, 0.112, 0.1]), p['ops'].pop(1)),
    lambda p: (p['page'].update(clear_m=[-0.01, 0.1]), p['ops'].pop(1)),
    lambda p: p['resources'][0]['tool'].update(line_width_m=-0.001),
    lambda p: (p['resources'][0]['tool'].update(line_width_m=None), p['ops'][1].update(generation_width_m=math.nan)),
    lambda p: (p['resources'][0]['tool'].update(line_width_m=None), p['ops'][1].update(generation_width_m=-0.001)),
])
def test_nonfinite_or_invalid_page_and_stroke_widths_cannot_bypass_clear_area(mutate):
    value = program()
    mutate(value)
    with pytest.raises(ValueError):
        validate_for_execution(value)


def _probe_op(op_id, **fields):
    return {'op': 'probe_fan', 'id': op_id, 'resource_id': 'fitted', 'points_m': [[0.0, 0.0]], 'motion': 'roll',
            'fan_deg': [0.0, 0.0], 'rock_deg': [0.0, 0.0], **fields}


def test_a_gel_pad_is_admitted_on_the_skin_under_an_ultrasound_probe_that_taps():
    from tatbot_contracts.ros_program import PAD_M, pad_m, rehearsal

    def scan(tool='eagleview-dual-linear', extra_ops=(), **pad):
        value = program()
        value['resources'][0]['tool']['id'] = tool
        value['ops'] = [value['ops'][0], _probe_op('f1'), *extra_ops]
        value['page'] = {'kind': 'constellation', 'size_m': [0.1, 0.15], 'clear_m': [0.062, 0.112],
                         'constellation': {'pad': {'on': 'skin', 'thickness_m': 0.02, **pad}}}
        return value

    assert pad_m(program()) == 0.0                                  # nothing said: none
    value = scan()
    validate_for_execution(value)
    assert pad_m(value) == pad_m(rehearsal(value, 0.006)) == 0.02
    for edge in PAD_M:
        validate_for_execution(scan(thickness_m=edge))
    for refused, why in ((scan(on='probe'), 'Lay the pad on the skin'), (scan(on='bench'), "must be 'skin'"),
                         (scan(thickness_m=0.0), 'thickness_m'), (scan(thickness_m=0.009), '10 to 40 mm'), (scan(thickness_m=0.041), '10 to 40 mm'),
                         (scan(thickness_m=math.nan), 'thickness_m'), (scan(thickness_m='20'), 'thickness_m'),
                         (scan(extra=1), "must be {'on'"), (scan(tool='lutin-7rl'), 'ultrasound probe alone'),
                         (scan(extra_ops=[program()['ops'][1]]), 'a stroke would drag it')):
        with pytest.raises(ValueError, match=why):
            validate_for_execution(refused)

"""The program the ROS session executes: what validate_for_execution refuses before anything moves."""
import copy
import math

import pytest
import tatbot_cli  # noqa: F401 -- shared bare-clone contract source root
from ros_program_fixtures import program
from tatbot_contracts.ros_program import FORMAT, VERSION, started_at, validate_for_execution


def test_a_one_pen_program_with_the_fitted_tool_is_admitted():
    value = program()
    validate_for_execution(value)
    assert (FORMAT, VERSION) == ('tatbot-program', 2)
    assert value['resources'][0]['rgb'] is None


def test_a_program_names_the_xarm():
    arm = "xarm"
    value = program()
    value['arm'] = arm
    validate_for_execution(value)
    value['arm'] = 'unknown'
    with pytest.raises(ValueError, match='names no drawing arm'):
        validate_for_execution(value)


@pytest.mark.parametrize('version', [None, True, '2', 0, 1, 3])
def test_another_version_is_refused(version):
    value = program()
    value['version'] = version
    with pytest.raises(ValueError, match='unsupported.*prepare it again'):
        validate_for_execution(value)


def test_a_fading_stroke_is_drawn_by_a_tool_whose_fade_lift_is_known():
    value = program()
    stroke = next(op for op in value['ops'] if op['op'] == 'stroke')
    stroke['deposition'] = [1.0, 0.0]   # a whip: full at its start, lifted out at its end
    with pytest.raises(ValueError, match='fade_lift_mm'):
        validate_for_execution(value)
    value['resources'][0]['tool']['fade_lift_mm'] = 0.8
    validate_for_execution(value)
    for bad in ([1.0], [1.0, 1.5], [1.0, -0.1], 0.5):
        stroke['deposition'] = bad
        with pytest.raises(ValueError, match='one deposition'):
            validate_for_execution(value)


@pytest.mark.parametrize('value', [None, [], {'format': 'another-program'}])
def test_unknown_format_refused(value):
    with pytest.raises(ValueError, match='expected a tatbot-program'):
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


def test_a_needle_cartridge_rides_on_its_stroke_alone():
    """Its touches and the wrist gauge meet the tube's end, so the ride needs no tip standing out at the top."""
    value = program()
    value['resources'][0]['tool'].update(stroke_mm=4.0, contact_reference='tube_end')
    value['resources'][0]['pen_mode'] = 'ride'
    validate_for_execution(value)
    value['resources'][0]['tool']['contact_reference'] = 'mechanical_nose'
    with pytest.raises(ValueError, match="tip_out_at_top_mm"):
        validate_for_execution(value)


def test_a_rinse_activation_is_admitted_only_whole_and_for_a_resource_that_dips():
    value = program()
    resource = value['resources'][0]
    resource['tool']['ink'] = 'dip'
    resource.update(slot='inkcap_medium_2', dip={'above_ink_m': .0005, 'dwell_s': 1.5, 'hover_m': .008,
                                                 'speed_m_s': .01, 'wall_margin_m': .0015, 'mm_per_dip': 40.})
    resource['activation'] = {'method': 'rinse', 'slot': 'inkcap_large_1', 'ink_id': 'water', 'dwell_s': 10.,
                              'above_ink_m': 0.}
    validate_for_execution(value)
    resource['activation']['dwell_s'] = 0
    with pytest.raises(ValueError, match='rinse dwell_s must be'):
        validate_for_execution(value)
    del resource['activation']['dwell_s']
    with pytest.raises(ValueError, match='exactly'):
        validate_for_execution(value)
    resource.update(slot=None, dip=None, activation={**resource['activation'], 'dwell_s': 10.})
    with pytest.raises(ValueError, match='only a resource that dips'):
        validate_for_execution(value)


def test_a_program_may_start_its_run_at_a_trim_that_is_a_finite_number():
    value = program()
    started = started_at(value, -0.00175)
    assert started["start_trim_m"] == -0.00175 and "start_trim_m" not in value
    validate_for_execution(started)
    with pytest.raises(ValueError, match="start_trim_m must be"):
        validate_for_execution({**value, "start_trim_m": math.nan})
    with pytest.raises(ValueError, match="start_trim_m must be"):
        validate_for_execution({**value, "start_trim_m": "deep"})


def test_a_program_may_say_how_its_runs_stroke_ends_are_drawn():
    from tatbot_contracts.ros_program import ends_drawn

    value = program()
    flown = ends_drawn(value, "fly")
    assert flown["draw_ends"] == "fly" and "draw_ends" not in value and flown["ops"] == value["ops"]
    assert ends_drawn(flown, "stop")["draw_ends"] == "stop"
    with pytest.raises(ValueError, match="draw_ends must be one of stop, fly"):
        ends_drawn(value, "whip")


def test_a_program_may_carry_placement_site_at_draw_time():
    from tatbot_contracts.ros_program import placed_at_site

    value = program()
    placed = placed_at_site(value, "thigh:right")
    assert placed["placement"] == {"site": "thigh:right"} and "placement" not in value
    assert placed_at_site(placed, "  scalp  ")["placement"] == {"site": "scalp"}
    with pytest.raises(ValueError, match="placement.site"):
        placed_at_site(value, "   ")


def test_a_run_says_a_person_or_a_practice_part():
    from tatbot_contracts.ros_program import working_on

    value = working_on(program(), "practice")
    assert value["works_on"] == "practice"
    validate_for_execution(value)
    with pytest.raises(ValueError, match="works_on must be one of person, practice"):
        validate_for_execution({**value, "works_on": "someone"})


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


def test_a_rinse_may_give_the_new_inks_first_dip_its_own_dwell():
    value = program()
    resource = value['resources'][0]
    resource['tool']['ink'] = 'dip'
    resource.update(slot='inkcap_medium_2', dip={'above_ink_m': .0005, 'dwell_s': 1.5, 'hover_m': .008,
                                                 'speed_m_s': .01, 'wall_margin_m': .0015, 'mm_per_dip': 40.})
    resource['activation'] = {'method': 'rinse', 'slot': 'inkcap_large_1', 'ink_id': 'water', 'dwell_s': 30.,
                              'above_ink_m': 0., 'first_dip_dwell_s': 3.}
    validate_for_execution(value)
    resource['activation']['first_dip_dwell_s'] = 0
    with pytest.raises(ValueError, match='first_dip_dwell_s must be'):
        validate_for_execution(value)
    resource['activation'] = {**resource['activation'], 'first_dip_dwell_s': 3., 'second_dip_dwell_s': 2.}
    with pytest.raises(ValueError, match='exactly'):
        validate_for_execution(value)


def _diagnostic(*paths):
    value = program()
    template = value['ops'].pop()
    value['preparation']['adapter'] = 'native-diagnostic-to-ros/2'
    for index, points in enumerate(paths):
        stroke = copy.deepcopy(template)
        stroke.update(id=f's{index:04d}', points_m=points, closed=points[0] == points[-1])
        stroke['src']['arc_m'] = [0., sum(math.dist(a, b) for a, b in zip(points, points[1:], strict=False))]
        value['ops'].append(stroke)
    return value


@pytest.mark.parametrize('points', [
    [[0., 0.], [.004, .005], [.005, 0.]],
    [[0., 0.], [.005, 0.], [.005, .002], [0., .002], [0., 0.]],
])
def test_finished_geometry_cannot_pass_as_a_native_diagnostic(points):
    with pytest.raises(ValueError, match='analytic square, cross, line or ladder'):
        validate_for_execution(_diagnostic(points))


@pytest.mark.parametrize('paths', [
    [[[0., 0.], [.005, 0.]]],
    [[[0., 0.], [.005, 0.], [.005, .005], [0., .005], [0., 0.]]],
    [[[-.005, 0.], [.005, 0.]], [[0., -.005], [0., .005]]],
])
def test_analytic_line_square_and_cross_are_admitted(paths):
    validate_for_execution(_diagnostic(*paths))


def _ladder(fractions=(.9, 1., 1.1)):
    """Equal parallel rungs, each its own resource of the same tool and ink at its own ride fraction."""
    value = _diagnostic(*([[0., .003 * i], [.005, .003 * i]] for i in range(len(fractions))))
    initial, strokes = value['ops'][0], value['ops'][1:]
    value['resources'] = [dict(copy.deepcopy(value['resources'][0]), id=f'h{i}', ride_fraction=f)
                          for i, f in enumerate(fractions)]
    value['ops'] = [dict(initial, resource_id='h0')]
    for i, stroke in enumerate(strokes):
        if i:
            value['ops'].append(dict(initial, id=f't{i:04d}', resource_id=f'h{i}', initial=False))
        value['ops'].append(dict(stroke, resource_id=f'h{i}'))
    return value


def test_a_height_ladder_is_a_native_diagnostic_of_one_tool_and_ink():
    validate_for_execution(_ladder())
    other_ink = _ladder()
    other_ink['resources'][1]['ink_id'] = 'another_ink'
    with pytest.raises(ValueError, match='fitted tool and ink'):
        validate_for_execution(other_ink)
    with pytest.raises(ValueError, match=r'ride_fraction must be in \(0, 2\)'):
        validate_for_execution(_ladder((.9, 2.5, 1.1)))



def test_a_rehearsal_is_the_same_strokes_in_the_air_with_no_dips(monkeypatch):
    """ros_program.rehearsal: every resource hovers (the machine off) at the given height, its cap and dips gone and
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


def test_a_run_may_ask_for_a_depth_hold_and_its_rehearsal_takes_none():
    from tatbot_contracts.ros_program import held_first, rehearsal

    value = program()
    with pytest.raises(ValueError, match="depth_hold is true or absent"):
        validate_for_execution({**value, "depth_hold": False})
    held = held_first(value)
    assert held["depth_hold"] is True and "depth_hold" not in value
    assert "depth_hold" not in rehearsal(held, 0.006)


def test_a_program_may_rinse_its_cartridge_before_its_first_ink_when_that_resource_rinses():
    from tatbot_contracts.ros_program import rinsed_first

    value = program()
    with pytest.raises(ValueError, match="rinse_first"):
        validate_for_execution({**value, "rinse_first": "yes"})
    first = next(op for op in value["ops"] if op["op"] == "tool_change")
    resource = next(r for r in value["resources"] if r["id"] == first["resource_id"])
    if (resource.get("activation") or {}).get("method") == "rinse":
        assert rinsed_first(value)["rinse_first"] is True and "rinse_first" not in value
    else:
        with pytest.raises(ValueError, match="activated by a rinse"):
            rinsed_first(value)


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

def test_a_rehearsal_of_a_wipe_between_two_inks_of_one_tool_drops_the_wipe():
    """One tool's inks become one ink in a rehearsal, so the change between them no longer lands, and a wipe kept
    there made the rehearsal refuse the program it rehearses."""
    from tatbot_contracts.ros_program import rehearsal

    value = program()
    black = value['resources'][0]
    value['resources'] = [{**black, 'id': 'black', 'ink_id': 'black'}, {**black, 'id': 'red', 'ink_id': 'red'}]
    stroke = {**value['ops'][1], 'resource_id': 'black'}
    value['ops'] = [{**value['ops'][0], 'resource_id': 'black'}, stroke,
                    {**value['ops'][0], 'id': 't0002', 'initial': False, 'resource_id': 'red', 'wipe': True},
                    {**stroke, 'id': 's0004', 'resource_id': 'red'}]
    validate_for_execution(value)
    out = rehearsal(value)
    assert not any('wipe' in op for op in out['ops'])
    assert value['ops'][2]['wipe'] is True                              # the source is untouched
    assert rehearsal(value, real_dips=True)['ops'][2]['wipe'] is True   # its own inks: the change still lands


def test_a_rehearsal_drops_rinse_first_when_dry_and_merges_inks_per_tool():
    from tatbot_contracts.ros_program import rehearsal, rinsed_first

    value = program()
    dipping = copy.deepcopy(value['resources'][0])
    dipping['tool'].update(id='needles', ink='dip', stroke_mm=4.0, contact_reference='tube_end')
    dip = {'above_ink_m': .0005, 'dwell_s': 1.5, 'hover_m': .008, 'speed_m_s': .01, 'wall_margin_m': .0015,
           'mm_per_dip': 40.}
    rinse = {'method': 'rinse', 'slot': 'rinse_cup', 'ink_id': 'water', 'dwell_s': 10., 'above_ink_m': 0.}
    second_tool = copy.deepcopy(value['resources'][0])
    second_tool['tool'].update(id='liner-b')
    value['resources'] = [
        {**dipping, 'id': 'black', 'ink_id': 'black', 'pen_mode': 'ride', 'slot': 'cap1', 'dip': dip,
         'activation': copy.deepcopy(rinse)},
        {**second_tool, 'id': 'red', 'ink_id': 'red'},
        {**second_tool, 'id': 'blue', 'ink_id': 'blue'},
    ]
    stroke = value['ops'][1]
    value['ops'] = [
        {**value['ops'][0], 'resource_id': 'black'},
        {'op': 'dip', 'id': 'd0001', 'resource_id': 'black', 'slot': 'cap1'},
        {**stroke, 'id': 's0001', 'resource_id': 'black', 'ink': 'black'},
        {**value['ops'][0], 'id': 't0002', 'initial': False, 'resource_id': 'red'},
        {**stroke, 'id': 's0002', 'resource_id': 'red', 'ink': 'red'},
        {**value['ops'][0], 'id': 't0003', 'initial': False, 'resource_id': 'blue'},
        {**stroke, 'id': 's0003', 'resource_id': 'blue', 'ink': 'blue'},
    ]
    rinsed = rinsed_first(value)
    dry = rehearsal(rinsed)
    assert 'rinse_first' not in dry
    by_id = {r['id']: r for r in dry['resources']}
    assert by_id['red']['ink_id'] == by_id['blue']['ink_id'] == 'red'
    assert [op['ink'] for op in dry['ops'] if op['op'] == 'stroke'] == ['black', 'red', 'red']
    real = rehearsal(rinsed, real_dips=True)
    assert [op['ink'] for op in real['ops'] if op['op'] == 'stroke'] == ['black', 'red', 'blue']
    assert real['rinse_first'] is True and real['resources'][0]['dip_in_cap']
    with pytest.raises(ValueError, match='rinse_first'):
        rehearsal({**rinsed, 'rinse_first': False})

    dry = rehearsal(real, dip_slot='cap2')
    assert [op['ink'] for op in dry['ops'] if op['op'] == 'stroke'] == ['black', 'red', 'red']
    assert dry['ops'][1]['slot'] == dry['resources'][0]['slot'] == 'cap2'
    assert not dry['resources'][0].get('dip_in_cap')
    assert dry['resources'][0]['activation']['method'] == 'manual' and 'rinse_first' not in dry
    assert real['resources'][0]['dip_in_cap'] and real['rinse_first']


def test_rehearsal_without_height_clears_a_saved_rehearsals_hover_height():
    from tatbot_contracts.ros_program import rehearsal

    saved = rehearsal(program(), 0.008)
    assert saved['resources'][0]['hover_height_m'] == 0.008
    default = rehearsal(saved)
    assert default['rehearsal']['height_m'] is None
    assert 'hover_height_m' not in default['resources'][0]
    assert saved['resources'][0]['hover_height_m'] == 0.008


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


def _sample_constellation():
    corners = [[0.0, 0.0, 0.0], [0.012, 0.0, 0.0], [0.012, 0.012, 0.0], [0.0, 0.012, 0.0]]
    frame = [[1.0, 0.0, 0.0, 0.3], [0.0, 1.0, 0.0, 0.1], [0.0, 0.0, 1.0, 0.05], [0.0, 0.0, 0.0, 1.0]]
    return {
        'profile': 'scalp_rigid',
        'frame': frame,
        'reference': {'corners_base': {'414': corners}, 'overhead_bias': {}},
    }


def test_a_constellation_page_and_placement_site_are_admitted_and_preserved_by_rehearsal():
    from tatbot_contracts.ros_program import COMPLIANCE_PROFILES, PAGE_KINDS, rehearsal

    assert PAGE_KINDS == ('constellation',)
    assert COMPLIANCE_PROFILES == ('rigid', 'scalp_rigid', 'forearm_medium', 'abdomen_spongy')

    minimal = program()
    minimal['page'] = {'kind': 'constellation', 'size_m': [0.1, 0.15], 'clear_m': [0.062, 0.112]}
    validate_for_execution(minimal)

    full = program()
    constellation = _sample_constellation()
    constellation['reference']['overhead_bias'] = {'414': [[0.001, 0.0, 0.0]] * 4}
    full['page'] = {
        'kind': 'constellation',
        'size_m': [0.1, 0.15],
        'clear_m': [0.062, 0.112],
        'constellation': constellation,
    }
    full['placement'] = {'site': 'scalp'}
    validate_for_execution(full)

    int_keys = copy.deepcopy(full)
    int_keys['page']['constellation']['reference'] = {
        'corners_base': {414: constellation['reference']['corners_base']['414']},
    }
    validate_for_execution(int_keys)

    rehearsed = rehearsal(full, 0.006)
    assert rehearsed['page'] == full['page']
    assert rehearsed['placement'] == {'site': 'scalp'}


@pytest.mark.parametrize('mutate', [
    lambda p: p['page'].update(kind='stencil', constellation={'profile': 'scalp_rigid'}),
    lambda p: p['page'].update(kind='constellation', constellation={'profile': 'spongy'}),
    lambda p: p['page'].update(kind='constellation', constellation={'extra': 1}),
    lambda p: p['page'].update(kind='constellation', constellation={'frame': [[1.0] * 4] * 3}),
    lambda p: p['page'].update(kind='constellation', constellation={'frame': [[True, 0, 0, 0]] + [[0, 1, 0, 0]] * 3}),
    lambda p: p['page'].update(kind='constellation', constellation={'frame': [[math.nan, 0, 0, 0]] + [[0, 1, 0, 0]] * 3}),
    lambda p: p['page'].update(kind='constellation', constellation={'reference': {}}),
    lambda p: p['page'].update(kind='constellation', constellation={'reference': {'corners_base': {}}}),
    lambda p: p['page'].update(kind='constellation', constellation={'reference': {'corners_base': {'414': [[0, 0, 0]] * 4}, 'extra': {}}}),
    lambda p: p['page'].update(kind='constellation', constellation={'reference': {'corners_base': {'-1': [[0, 0, 0]] * 4}}}),
    lambda p: p['page'].update(kind='constellation', constellation={'reference': {'corners_base': {True: [[0, 0, 0]] * 4}}}),
    lambda p: p['page'].update(kind='constellation', constellation={'reference': {'corners_base': {'414': [[0, 0]] * 4}}}),
    lambda p: p['page'].update(kind='constellation', constellation={'reference': {'corners_base': {'414': [[0, 0, math.inf]] * 4}}}),
    lambda p: p['page'].update(kind='constellation', constellation={'reference': {'corners_base': {'414': [[0, 0, 0]] * 4}, 'overhead_bias': {'abc': [[0, 0, 0]] * 4}}}),
    lambda p: p['page'].update(kind='constellation', constellation={'reference': {'corners_base': {'0100': [[0, 0, 0]] * 4}}}),
    lambda p: p['page'].update(kind='constellation', constellation={'reference': {'corners_base': {'٢': [[0, 0, 0]] * 4}}}),
    lambda p: p['page'].update(kind='constellation', constellation={'reference': {'corners_base': {414: [[0, 0, 0]] * 4, '415': [[0, 0, 0]] * 4}}}),
    lambda p: p['page'].update(kind='constellation', constellation={'reference': {'corners_base': {414: [[0, 0, 0]] * 4, '414': [[0, 0, 0]] * 4}}}),
    lambda p: p.update(placement='scalp'),
    lambda p: p.update(placement={'site': ''}),
    lambda p: p.update(placement={'site': '   '}),
    lambda p: p.update(placement={'site': 42}),
])
def test_invalid_constellation_pages_and_placements_are_refused(mutate):
    value = program()
    mutate(value)
    with pytest.raises(ValueError):
        validate_for_execution(value)


def _stipple_op(**fields):
    op = {
        'op': 'stipple',
        'id': 'smp-1',
        'resource_id': 'fitted',
        'points_m': [[0.0, 0.0], [0.002, 0.0]],
        'dwell_s': 0.06,
        'hop_m': 0.003,
        'generation_width_m': 0.0004,
    }
    op.update(fields)
    return op


def test_a_native_diagnostic_refuses_a_stipple_beside_its_analytic_stroke():
    """Stipple is an executable op, so a diagnostic that is 'strokes only' must refuse it the same way it refuses a dip."""
    value = program()
    value['preparation']['adapter'] = 'native-diagnostic-to-ros/2'
    validate_for_execution(value)
    value['ops'].append(_stipple_op())
    with pytest.raises(ValueError, match='strokes only'):
        validate_for_execution(value)


@pytest.mark.parametrize('field,bad', [
    ('dwell_s', True),
    ('dwell_s', '0.06'),
    ('hop_m', '0.003'),
    ('generation_width_m', '0.0004'),
    ('generation_width_m', math.nan),
])
def test_a_stipple_dwell_hop_and_width_are_finite_numbers(field, bad):
    """JSON true and numeric strings are not dwell, hop or width: float() would turn true into a 1 s hold."""
    value = program()
    value['ops'] = [value['ops'][0], _stipple_op(**{field: bad})]
    with pytest.raises(ValueError):
        validate_for_execution(value)


def test_a_stipple_with_numeric_dwell_hop_and_width_is_admitted():
    value = program()
    value['ops'] = [value['ops'][0], _stipple_op()]
    validate_for_execution(value)


def _probe_op(op_id, **fields):
    return {'op': 'probe_fan', 'id': op_id, 'resource_id': 'fitted', 'points_m': [[0.0, 0.0]], 'motion': 'roll',
            'fan_deg': [0.0, 0.0], 'rock_deg': [0.0, 0.0], **fields}


def test_a_scan_may_look_for_its_best_angle_and_a_later_one_take_it():
    value = program()
    finder = _probe_op('f1', rock_deg=[-20.0, 20.0], find_band_mm=[55, 87])
    value['ops'] = [value['ops'][0], finder, _probe_op('f2', aim_from='f1')]
    validate_for_execution(value)
    auto_finder = _probe_op('f1', rock_deg=[-20.0, 20.0], find_band_mm='auto')
    validate_for_execution({**value, 'ops': [value['ops'][0], auto_finder, _probe_op('f2', aim_from='f1')]})
    sideways = _probe_op('f1', fan_deg=[-20.0, 20.0], find_band_mm=[55, 87])
    validate_for_execution({**value, 'ops': [value['ops'][0], sideways, _probe_op('f2', aim_from='f1')]})
    for ops in ([sideways, _probe_op('f2', aim_from='f1', motion='sweep')],            # neither holds a sideways tilt
                [sideways, _probe_op('f2', aim_from='f1', rock_deg=[-5.0, 5.0])],
                [_probe_op('f2', aim_from='f1'), finder],                              # not yet looked for
                [_probe_op('f1', rock_deg=[-20.0, 20.0]), _probe_op('f2', aim_from='f1')],   # looked for nothing
                [_probe_op('f1', find_band_mm=[55, 87])],                                    # no angles to look through
                [_probe_op('f1', find_band_mm='auto')],                                      # no angles to look through
                [{**finder, 'find_band_mm': 'bad'}],
                [{**finder, 'find_band_mm': [87, 55]}]):
        with pytest.raises(ValueError, match='aim_from|find_band_mm'):
            validate_for_execution({**value, 'ops': [value['ops'][0], *ops]})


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

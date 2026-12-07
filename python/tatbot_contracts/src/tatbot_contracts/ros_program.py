"""tatbot-program version 2: what tatbot_ink prepares and the ROS session executes.

A program is one arm's drawing on one page: its resources (a tool, an ink and how the ink is supplied) and its ordered
ops. `tool_change` puts a resource on the arm (the first, `initial`, is the one the run starts with), `dip` refills a
dipping resource at its palette cap, and `stroke` is one pen-down polyline in page metres with the resource that draws
it and its source in the acquired artwork (src, arc_m), with a `deposition` per point when it fades (a build before
deposition ignores it and draws the stroke at full depth). validate_for_execution refuses what the executor cannot run:
an unknown op or resource, an op whose resource is not the one its tool change fitted, a stroke off the page's clear
area, a dip without its cap and profile, a writing lift over 3 mm. How the compiler got there (bindings, source arcs,
provenance) is tatbot_ink's to test, not the robot's to re-check.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re

from .dip import validate_dip, validate_rinse

FORMAT = 'tatbot-program'
VERSION = 2
OPS = ('tool_change', 'dip', 'stroke', 'stipple')
ARMS = ('xarm',)   # the arms the ROS stack drives (tatbot_description.names.ARMS; a test keeps them equal)
DIAGNOSTIC = 'native-diagnostic-to-ros/2'   # directly authored calibration shapes, not DBV3 artwork
PAGE_KINDS = ('constellation', 'stencil')
COMPLIANCE_PROFILES = ('rigid', 'scalp_rigid', 'forearm_medium', 'abdomen_spongy')


ENDS = ('stop', 'fly')   # how a stroke's ends are drawn (motion.yaml draw.ends; a program's draw_ends over it)


HOVER_M = (0.003, 0.020)   # a rehearsal's hover over the measured page (the session also keeps a needle's reach clear)
NEEDLELESS_HOVER_M = (0.0005, 0.020)   # passive non-needle probes (ultrasound, IPL, laser) may hover down to 0.5 mm


def rehearsal(program, height_m=None, dip_slot=None, real_dips=False):
    """The same program drawn in the air: every resource's pen held `height_m` (else motion.yaml pen.hover.height_m)
    over the measured page with the tattoo machine off (pen_mode hover), no palette cap and no dip op, so the page
    setup, the gauge holds, the hover stops, the stencil's follow and every stroke run as they will with ink, and
    nothing touches the skin. Resources of one tool become one ink (it carries none), so their tool changes go on
    without landing, and no tool change carries a wipe; a writing height reference is dropped. With `dip_slot` (a
    palette cap) every dip op stays and every dipping resource dips at that cap, dry (tatbot_session.cap: to its
    hover and back, the machine off). With `real_dips` every resource keeps its own cap, ink and rinse, and each dip
    and rinse goes into its cap as it will with ink (`dip_in_cap`), the machine off: the dips practised over empty
    caps. The source program's digest is kept as `rehearsal.of`; validated as any program."""
    if real_dips and dip_slot is not None:
        raise ValueError('a rehearsal dips dry at one cap or into each resource\'s own, not both')
    validate_for_execution(program)
    out = copy.deepcopy(program)
    first_ink: dict[str, str] = {}
    for resource in out.get('resources', []):
        _hover(resource, height_m)
        if real_dips:
            resource['dip_in_cap'] = resource.get('dip') is not None
        else:
            _without_ink(resource, first_ink, dip_slot)
    if not real_dips:
        out.pop('rinse_first', None)
    out.pop('writing_height_reference', None)   # a writing reference sets the pen's height from a run: not a hover's
    out['ops'] = _rehearsal_ops(out['ops'], out['resources'], dip_slot=dip_slot, real_dips=real_dips)
    if isinstance(out.get('stats'), dict):
        out['stats'] = {**out['stats'], 'dips': sum(op['op'] == 'dip' for op in out['ops'])}
    out['rehearsal'] = {'of': program_sha256(program), 'height_m': None if height_m is None else float(height_m),
                        **({'dip_slot': dip_slot} if dip_slot is not None else {}),
                        **({'real_dips': True} if real_dips else {})}
    validate_for_execution(out)
    return out


def _rehearsal_ops(ops, resources, *, dip_slot, real_dips):
    by_id = {resource['id']: resource for resource in resources}
    if not real_dips:
        ops = [{**op, 'slot': dip_slot} if op['op'] == 'dip' else op for op in ops
               if op['op'] != 'dip' or dip_slot is not None]
        for op in ops:
            op.pop('wipe', None)   # nothing inked to wipe, and one tool's changes no longer land for it
            if op['op'] == 'stroke' and 'ink' in op:
                op['ink'] = by_id[op['resource_id']]['ink_id']
    for op in ops:
        if op['op'] == 'tool_change' and 'activation' in op:
            op['activation'] = by_id[op['resource_id']]['activation']
    return ops


def _rinse_first(program, resources) -> None:
    """A program's rinse_first: true, and its first resource one a rinse activates."""
    if 'rinse_first' not in program:
        return
    if program['rinse_first'] is not True:
        raise ValueError('rinse_first is true or absent')
    first = next((op for op in program['ops'] if isinstance(op, dict) and op.get('op') == 'tool_change'), None)
    resource = resources.get(first.get('resource_id')) if first else None
    if resource is None or (resource.get('activation') or {}).get('method') != 'rinse':
        raise ValueError("rinse_first needs the run's first resource to be activated by a rinse")


def _with_field(program, key, value):
    out = copy.deepcopy(program)
    out[key] = value
    validate_for_execution(out)
    return out


def rinsed_first(program):
    """The program with its run rinsing the cartridge before its first ink: a cartridge that drew another ink
    before the run, or was inked for its calibration, carries that into the first cap otherwise."""
    return _with_field(program, 'rinse_first', True)


def started_at(program, trim_m):
    """The program with its run starting every cartridge at `trim_m`, the operator's pen trim without the race for the
    keys between the page set-up and the first stroke: the executor writes it as a pen_trim row, which a resume keeps."""
    return _with_field(program, 'start_trim_m', float(trim_m))


def ends_drawn(program, ends):
    """The program with its run drawing every stroke's ends `ends` (ENDS), whatever the stack's motion.yaml draw.ends
    says: `tatbot ros draw --ends`. Its stats, the dose among them, stay as it was prepared."""
    return _with_field(program, 'draw_ends', ends)


def _hover(resource, height_m):
    """A rehearsal's resource: its pen held over the page, at `height_m` when given, the machine off."""
    resource['pen_mode'] = 'hover'
    resource.pop('ride_fraction', None)
    if height_m is None:
        resource.pop('hover_height_m', None)
    else:
        resource['hover_height_m'] = float(height_m)


def _without_ink(resource, first_ink, dip_slot):
    """No cap but `dip_slot`'s (dry dips) and no rinse, and the ink of the first resource on the same tool, so a
    rehearsal's tool changes between them go on without landing."""
    dry = dip_slot is not None and resource.get('dip') is not None
    resource.pop('dip_in_cap', None)
    resource.update(slot=dip_slot if dry else None, dip=resource['dip'] if dry else None)
    if (resource.get('activation') or {}).get('method') == 'rinse':
        resource['activation'] = {'method': 'manual', **resource['tool'].get('cartridge_activation',
                                                                             {'action': 'exchange'})}
    resource['ink_id'] = first_ink.setdefault(resource['tool']['id'], resource['ink_id'])


def cartridge(resource) -> str:
    """The cartridge a resource draws with, which owns the operator's pen trim: its tool. Every colour a rinse takes
    one cartridge to shares it, so a depth trim carries across them (2026-11-02). A resource with no tool
    record is its own."""
    return (resource.get("tool") or {}).get("id") or resource["id"]


def program_sha256(program):
    """The run's program digest; refuses nonfinite values rather than hash them."""
    return hashlib.sha256(json.dumps(program, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_for_execution(program):
    if not isinstance(program, dict) or program.get('format') != FORMAT:
        raise ValueError('expected a tatbot-program')
    if type(program.get('version')) is not int or program['version'] != VERSION:
        raise ValueError(f'unsupported tatbot-program version {program.get("version")!r}; this stack executes '
                         f'version {VERSION}: prepare it again')
    try:
        _validate(program)
    except (KeyError, TypeError, AttributeError, IndexError) as error:
        raise ValueError(f'malformed program ({type(error).__name__}: {error})') from error


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be a finite positive number')
    return value


def _id(value, name):
    if not isinstance(value, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}', value):
        raise ValueError(f'{name} must be an identifier')
    return value


def _finite(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return value


def _matrix_4x4(matrix, name):
    if not isinstance(matrix, (list, tuple)) or len(matrix) != 4 or any(
            not isinstance(row, (list, tuple)) or len(row) != 4 for row in matrix):
        raise ValueError(f'{name} must be a 4x4 matrix of finite numbers')
    for row in matrix:
        for value in row:
            _finite(value, name)


def _corners_4x3(corners, name):
    if not isinstance(corners, (list, tuple)) or len(corners) != 4 or any(
            not isinstance(row, (list, tuple)) or len(row) != 3 for row in corners):
        raise ValueError(f'{name} must be 4x3 finite corner coordinates')
    for row in corners:
        for value in row:
            _finite(value, name)


def _marker_corners_map(mapping, name, *, non_empty):
    if not isinstance(mapping, dict) or (non_empty and not mapping):
        kind = 'non-empty dict' if non_empty else 'dict'
        raise ValueError(f'{name} must be a {kind} of marker corners')
    key_types: set[type] = set()
    seen_ids: set[int] = set()
    for key, corners in mapping.items():
        if type(key) is int and key >= 0:
            key_types.add(int)
            mid = key
        elif isinstance(key, str) and re.fullmatch(r'0|[1-9][0-9]*', key):
            key_types.add(str)
            mid = int(key)
        else:
            raise ValueError(f'{name} marker id {key!r} must be a canonical non-negative integer')
        if len(key_types) > 1:
            raise ValueError(f'{name} cannot mix int and str marker ids')
        if mid in seen_ids:
            raise ValueError(f'{name} has duplicate marker id {mid}')
        seen_ids.add(mid)
        _corners_4x3(corners, f'{name}[{key!r}]')


def _constellation_reference(ref):
    if not isinstance(ref, dict) or 'corners_base' not in ref or not set(ref) <= {'corners_base', 'overhead_bias'}:
        raise ValueError('page.constellation.reference must be a dict with corners_base and optional overhead_bias')
    _marker_corners_map(ref['corners_base'], 'page.constellation.reference.corners_base', non_empty=True)
    if 'overhead_bias' in ref:
        _marker_corners_map(ref['overhead_bias'], 'page.constellation.reference.overhead_bias', non_empty=False)


def _constellation_page(cfg):
    if not isinstance(cfg, dict) or not set(cfg) <= {'frame', 'reference', 'profile'}:
        raise ValueError('page.constellation must be a dict with optional frame, reference and profile')
    if 'profile' in cfg and (not isinstance(cfg['profile'], str) or cfg['profile'] not in COMPLIANCE_PROFILES):
        raise ValueError(f"page.constellation.profile must be one of {', '.join(COMPLIANCE_PROFILES)}")
    if 'frame' in cfg:
        _matrix_4x4(cfg['frame'], 'page.constellation.frame')
    if 'reference' in cfg:
        _constellation_reference(cfg['reference'])


def _placement(program):
    if 'placement' not in program or program['placement'] is None:
        return
    placement = program['placement']
    if not isinstance(placement, dict):
        raise ValueError('placement must be a dict')
    site = placement.get('site')
    if 'site' in placement and site is not None and (not isinstance(site, str) or not site.strip()):
        raise ValueError('placement.site must be a non-empty string')


def _page(page):
    if 'heading_deg' in page:
        angle = page['heading_deg']
        if type(angle) not in (int, float) or not -math.inf < angle < math.inf:
            raise ValueError('page.heading_deg must be a finite angle in degrees')
    clear, size = page['clear_m'], page['size_m']
    valid_seq = isinstance(clear, (list, tuple)) and isinstance(size, (list, tuple)) and len(clear) == len(size) == 2
    if page['kind'] not in PAGE_KINDS or not valid_seq:
        raise ValueError('the page must be a stencil print or constellation with its clear area inside it: prepare it again')
    for value in (*clear, *size):
        _number(value, 'page extent')
    if any(c > s for c, s in zip(clear, size, strict=True)):
        raise ValueError('the page must be a stencil print or constellation with its clear area inside it: prepare it again')
    if page.get('constellation') is not None:
        if page['kind'] != 'constellation':
            raise ValueError('page.constellation is only allowed when page.kind is constellation')
        _constellation_page(page['constellation'])


def _validate(program):
    if program['arm'] not in ARMS:
        raise ValueError('the program names no drawing arm')
    _number(program['draw_speed_m_s'], 'draw_speed_m_s')
    page = program['page']
    _page(page)
    _placement(program)
    resources = _resources(program['resources'])
    _writing_reference(program)
    if 'start_trim_m' in program:
        start = program['start_trim_m']
        if type(start) not in (int, float) or not math.isfinite(start):
            raise ValueError('start_trim_m must be a finite number')
    _rinse_first(program, resources)
    if program.get('draw_ends', ENDS[0]) not in ENDS:
        raise ValueError(f"draw_ends must be one of {', '.join(ENDS)}")
    _ops(program['ops'], resources, page)
    _diagnostic(program, resources)


def _resources(items) -> dict:
    resources = {}
    for resource in items:
        if _id(resource['id'], 'resource id') in resources:
            raise ValueError(f"resource {resource['id']} is declared twice")
        _resource(resource)
        resources[resource['id']] = resource
    return resources


def _diagnostic(program, resources) -> None:
    if program['preparation']['adapter'] != DIAGNOSTIC:
        return
    first = resources[program['ops'][0]['resource_id']]
    expected = (first['tool']['id'], first['ink_id'])
    if any(op['op'] == 'dip' or (resources[op['resource_id']]['tool']['id'], resources[op['resource_id']]['ink_id'])
           != expected for op in program['ops']):
        raise ValueError('a native diagnostic is the fitted tool and ink, and strokes only')
    _diagnostic_shape([op for op in program['ops'] if op['op'] == 'stroke'])


def _check_op(op, resource, page):
    if op['op'] == 'dip':
        if resource['dip'] is None or op['slot'] != resource['slot']:
            raise ValueError(f"dip {op['id']}: {resource['id']} dips at no cap or not at {op['slot']}")
    elif op['op'] == 'stipple':
        _stipple(op, resource, page)
    else:
        _stroke(op, resource, page)


def _ops(ops, resources, page):
    if not ops or ops[0]['op'] != 'tool_change' or not ops[0].get('initial'):
        raise ValueError('a program starts with its initial tool change')
    seen, fitted = set(), None
    for op in ops:
        if _id(op['id'], 'op id') in seen:
            raise ValueError(f"op {op['id']} appears twice")
        seen.add(op['id'])
        if op['op'] not in OPS:
            raise ValueError(f"op {op['id']}: version 2 executes only {', '.join(OPS)} operations")
        if op['resource_id'] not in resources:
            raise ValueError(f"op {op['id']} names no resource of the program")
        resource = resources[op['resource_id']]
        if op['op'] == 'tool_change':
            _wipe(op, resource, None if fitted is None else resources[fitted])
            fitted = resource['id']
        elif resource['id'] != fitted:
            raise ValueError(f"op {op['id']} uses {resource['id']}, but its tool change fitted {fitted}")
        else:
            _check_op(op, resource, page)


def _wipe(op, resource, previous):
    """A tool change may carry `wipe: true`, the operator wiping the print before the resource draws: only where the
    arm lands for it, a manual exchange to another tool or ink."""
    if 'wipe' not in op:
        return
    lands = (previous is not None and (resource.get('activation') or {}).get('method') == 'manual'
             and (previous['tool']['id'], previous['ink_id']) != (resource['tool']['id'], resource['ink_id']))
    if op['wipe'] is not True or not lands:
        raise ValueError(f"tool change {op['id']}: a wipe is `wipe: true` on a manual exchange to another tool or ink, "
                         "where the arm lands")


def riding_keys(tool) -> tuple[str, ...]:
    """The datasheet facts a riding tool needs: its stroke, and how far its tip stands out of its tube at the top of
    the stroke, unless the touches and the wrist gauge meet the tube's end (a needle cartridge)."""
    return ('stroke_mm',) if tool.get('contact_reference') == 'tube_end' else ('stroke_mm', 'tip_out_at_top_mm')


def _resource(resource):
    tool = resource['tool']
    _id(tool['id'], 'tool id')
    if tool.get('line_width_m') is not None:
        _number(tool['line_width_m'], f"{resource['id']}: tool line_width_m")
    if resource['pen_mode'] not in ('press', 'ride', 'hover'):
        raise ValueError(f"{resource['id']}: pen_mode must be press, ride or hover")
    if resource['pen_mode'] == 'ride':
        for key in riding_keys(tool):
            _number(tool[key], f"{resource['id']}: a riding tool's {key}")
    if 'ride_fraction' in resource and not 0 < _number(resource['ride_fraction'], 'ride_fraction') < 2:
        raise ValueError(f"{resource['id']}: ride_fraction must be in (0, 2)")
    hover_span = NEEDLELESS_HOVER_M if (resource.get('needleless') or tool.get('needleless')) else HOVER_M
    if 'hover_height_m' in resource and (resource['pen_mode'] != 'hover' or not
                                         hover_span[0] <= _number(resource['hover_height_m'], 'hover_height_m') <= hover_span[1]):
        raise ValueError(f"{resource['id']}: hover_height_m is a hover resource's, {hover_span[0] * 1e3:g}-"
                         f"{hover_span[1] * 1e3:g} mm")
    _resource_ink(resource, tool)


def _resource_ink(resource, tool):
    if tool['ink'] == 'dip' and (resource['slot'] is not None or resource['dip'] is not None):
        _id(resource['slot'], f"{resource['id']}: palette slot")
        validate_dip(resource['dip'])
    elif resource['slot'] is not None or resource['dip'] is not None:
        raise ValueError(f"{resource['id']}: only a dipping tool takes a palette slot and profile")
    if (resource.get('activation') or {}).get('method') == 'rinse':
        if resource['dip'] is None:
            raise ValueError(f"{resource['id']}: only a resource that dips can rinse into it")
        validate_rinse(resource['activation'])


def _stipple(op, resource, page):
    """A batched stipple/follicle-dot op: >= 1 finite 2D points inside clear_m, with bounded dwell_s and hop_m."""
    points = op.get('points_m')
    if not isinstance(points, list) or len(points) < 1 or any(
            not isinstance(p, list) or len(p) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in p)
            for p in points):
        raise ValueError(f"stipple {op['id']} needs at least one finite 2D point")
    dwell = float(op.get('dwell_s', 0.06))
    if not math.isfinite(dwell) or not 0.01 <= dwell <= 1.0:
        raise ValueError(f"stipple {op['id']}: dwell_s must be in [0.01, 1.0]")
    hop = float(op.get('hop_m', 0.003))
    if not math.isfinite(hop) or not 0.001 <= hop <= 0.015:
        raise ValueError(f"stipple {op['id']}: hop_m must be in [0.001, 0.015]")
    radius = max(resource['tool'].get('line_width_m') or 0., float(op.get('generation_width_m') or 0.)) / 2
    if any(abs(v) + radius > c / 2 + 1e-9 for p in points for v, c in zip(p, page['clear_m'], strict=True)):
        raise ValueError(f"stipple {op['id']}: a dot leaves the page's clear area")


def _stroke(op, resource, page):
    points = op['points_m']
    if len(points) < 2 or any(len(p) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in p)
                              for p in points):
        raise ValueError(f"stroke {op['id']} needs a finite 2D polyline")
    if 'deposition' in op:
        _deposition(op, resource)
    width = _number(op['generation_width_m'], f"stroke {op['id']}: generation_width_m")
    radius = max(resource['tool'].get('line_width_m') or 0., width) / 2
    if any(abs(v) + radius > c / 2 + 1e-9 for p in points for v, c in zip(p, page['clear_m'], strict=True)):
        raise ValueError(f"stroke {op['id']}: its line leaves the page's clear area")


def _deposition(op, resource):
    """A fading stroke: one share of full ink per point, in [0, 1], drawn by a tool whose fade lift is known (its
    datasheet's fade_lift_mm: deposition 0 rides that much higher)."""
    shares = op['deposition']
    if not isinstance(shares, list) or len(shares) != len(op['points_m']) or any(
            type(v) not in (int, float) or not 0 <= v <= 1 for v in shares):
        raise ValueError(f"stroke {op['id']} needs one deposition in [0, 1] per point")
    _number(resource['tool'].get('fade_lift_mm'), f"{resource['id']}: the fade_lift_mm of a tool drawing deposition")


def _writing_reference(program):
    reference = program.get('writing_height_reference')
    if reference is None:
        return
    if set(reference) != {'run_id', 'page_sha256', 'lift_m'} or not re.fullmatch('[0-9a-f]{64}', reference['page_sha256']):
        raise ValueError('writing_height_reference needs run_id, page_sha256 and lift_m')
    _id(reference['run_id'], 'writing reference run')
    if _number(reference['lift_m'], 'writing reference lift') > .003:
        raise ValueError('a writing reference lifts the pen at most 3 mm')


def _edge(start, end) -> tuple[float, float]:
    return end[0] - start[0], end[1] - start[1]


def _perpendicular(first, second, first_len: float, second_len: float) -> bool:
    return abs(first[0] * second[0] + first[1] * second[1]) <= 1e-9 * first_len * second_len


def _is_open_segments(strokes) -> bool:
    return all(len(op['points_m']) == 2 and not op['closed'] for op in strokes)


def _is_ladder(strokes) -> bool:
    if len(strokes) <= 2 or not _is_open_segments(strokes):
        return False
    edges = [_edge(*op['points_m']) for op in strokes]
    length = math.hypot(*edges[0])
    return length > 0 and all(
        math.isclose(math.hypot(*edge), length, rel_tol=0, abs_tol=1e-9)
        and abs(edge[0] * edges[0][1] - edge[1] * edges[0][0]) <= 1e-9 * length ** 2
        for edge in edges
    )


def _is_square(strokes) -> bool:
    if len(strokes) != 1:
        return False
    pts = strokes[0]['points_m']
    if len(pts) != 5 or pts[0] != pts[-1]:
        return False
    edges = [_edge(a, b) for a, b in zip(pts, pts[1:], strict=False)]
    lengths = [math.hypot(*edge) for edge in edges]
    return (lengths[0] > 0
            and all(math.isclose(length, lengths[0], rel_tol=0, abs_tol=1e-9) for length in lengths)
            and all(_perpendicular(edge, edges[(i + 1) % 4], lengths[i], lengths[(i + 1) % 4])
                    for i, edge in enumerate(edges)))


def _is_cross(strokes) -> bool:
    if len(strokes) != 2 or not _is_open_segments(strokes):
        return False
    points = [op['points_m'] for op in strokes]
    centres = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in points]
    edges = [_edge(a, b) for a, b in points]
    lengths = [math.hypot(*edge) for edge in edges]
    return (all(length > 0 for length in lengths)
            and all(abs(a - b) < 1e-9 for a, b in zip(*centres, strict=True))
            and _perpendicular(edges[0], edges[1], lengths[0], lengths[1]))


def _diagnostic_shape(strokes):
    """Only analytic line, square, centred perpendicular cross, or ladder of equal parallel lines; never artwork."""
    is_line = len(strokes) == 1 and _is_open_segments(strokes)
    if is_line or _is_ladder(strokes) or _is_square(strokes) or _is_cross(strokes):
        return
    raise ValueError('native diagnostic accepts only an analytic square, cross, line or ladder; acquire finished '
                     'artwork with DBV3')

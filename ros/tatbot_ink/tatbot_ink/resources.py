"""Acquired Artwork/2 pens bound to physical resources (tatbot-inks/3): which tool and ink draws each pen, and for a
dipping tool its palette cap, the dip settings coming from the tool's datasheet. A resource may set its own
`dip: {mm_per_dip, dwell_s, above_ink_m, drain_s, drain_above_rim_m}` (any of them) over the datasheet's, so a trial
can draw at another dip cadence, dwell, depth in the cap or drain; the rest of the dip stays the
datasheet's. A one-pen drawing needs
no file: the arm's fitted tool draws it (ros_fitted). `wipe_before: true` on a resource has the operator wipe the print
while the arm is landed for its exchange, which lets a lighter ink follow a darker one (tatbot_ink.order)."""
from __future__ import annotations

import functools
import hashlib
import math
import re
from pathlib import Path

import yaml
from tatbot_contracts.dip import DRAIN, resolve_dip, resolve_rinse
from tatbot_contracts.ros_fitted import fitted_resource
from tatbot_contracts.ros_program import riding_keys

from tatbot_ink.errors import CompileError
from tatbot_ink.tools import load_tool


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise CompileError('duplicate mapping key in resource document')
        return mapping


def _read_yaml(raw):
    try:
        return yaml.load(raw, Loader=_UniqueLoader)
    except yaml.YAMLError as error:
        raise CompileError(f'invalid resource document: {error}') from error


def _id(value, name):
    if not isinstance(value, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}', value):
        raise CompileError(f'{name} requires a bounded identifier')
    return value


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise CompileError(f'{name} requires a finite positive value')
    return value


def acquired_pens(design):
    return {(art['content_sha256'], layer['ink_id'])
            for item in design['placements'] for art in [design['artworks'][item['artwork_id']]]
            for layer in art['program']['layers']}


def _check_riding(tool, pen_mode):
    if pen_mode == 'ride':
        for key in riding_keys(tool):
            _number(tool[key], 'riding tool ' + key)


def fitted_bindings(design, *, repo, arm, tool_id, pen_mode):
    """One acquired pen constrains the configured assembly without declaring its pigment. A dipping tool drawn
    this way names no cap, so it never dips: a dry pass (a hover rehearsal, a diagnostic)."""
    pens = acquired_pens(design)
    if len(pens) != 1:
        raise CompileError('multiple acquired pens require explicit tatbot-inks/3 resource bindings')
    tool = load_tool(repo, arm, tool_id)
    tool.pop('dip_block'), tool.pop('kind')
    if pen_mode == 'ride' and tool['ink'] == 'cartridge' and tool['stroke_mm'] is None:
        pen_mode = 'press'
    _check_riding(tool, pen_mode)
    resource = fitted_resource(tool, pen_mode)
    return [resource], {next(iter(pens)): resource['id']}, {'mode': 'owner_fitted', 'file_sha256': None, 'substrate': None}


def _activation(value, tool):
    if not isinstance(value, dict) or value.get('method') != 'manual' or value.get('action') not in ('exchange', 'select'):
        raise CompileError('activation requires a manual exchange or selection')
    expected = {'method', 'action'} | ({'channel'} if value['action'] == 'select' else set())
    if set(value) != expected:
        raise CompileError('manual selection requires a channel; exchange does not take one')
    if 'channel' in value:
        _id(value['channel'], 'selected channel')
    if {key: val for key, val in value.items() if key != 'method'} != tool['cartridge_activation']:
        raise CompileError('activation differs from the selected tool configuration; a channel needs its own datasheet')
    return dict(value)


def _ink(tool, ink_id, catalog):
    ink = {'rgb': [0, 0, 0]} if tool['ink'] == 'none' and ink_id == 'none' else catalog.get(ink_id)
    if not isinstance(ink, dict):
        raise CompileError('physical ink is absent from config/inks.yaml')
    if tool['ink'] == 'none' and ink_id != 'none':
        raise CompileError('a tool without an ink supply cannot bind a physical ink')
    rgb = ink.get('rgb')
    if not isinstance(rgb, list) or len(rgb) != 3 or any(type(n) is not int or not 0 <= n <= 255 for n in rgb):
        raise CompileError('physical ink requires three 8-bit RGB channels')
    return rgb


DIP_OVERRIDES = ('mm_per_dip', 'dwell_s', 'above_ink_m', *DRAIN)


def _dip(block, ink_id, override):
    """The datasheet's dip for the ink, with the resource's own values over it. A drain is resolved with the
    datasheet's: a resource that sets drain_s alone drains at the datasheet's height (or the 3 mm default when
    omitted), and drain_s 0 does not drain."""
    if override is None:
        return resolve_dip(block, ink_id)
    if not isinstance(override, dict) or not override or set(override) - set(DIP_OVERRIDES):
        raise ValueError(f'a resource dip sets any of {", ".join(DIP_OVERRIDES)} over the datasheet')
    if not isinstance(block, dict):
        return resolve_dip(block, ink_id)   # its refusal: the tool declares no dip
    merged = {**block, **override, **({'mm_per_dip_by_ink': {}} if 'mm_per_dip' in override else {})}
    settings = resolve_dip(merged, ink_id)
    if 'drain_above_rim_m' in override and 'drain_s' not in settings:
        raise ValueError('a resource dip sets drain_above_rim_m for a dip that drains: give it a drain_s')
    return settings


def _card(block) -> dict:
    """{'dip_card': 'borrowed'} for a cartridge whose datasheet says its dip values are another's (`dip.card.status:
    borrowed`), until its dip card is read; nothing for one that says `read` or nothing."""
    card = block.get('card')
    if card is None:
        return {}
    if not isinstance(card, dict) or card.get('status') not in ('borrowed', 'read'):
        raise ValueError('the datasheet dip: card.status is borrowed or read')
    return {'dip_card': 'borrowed'} if card['status'] == 'borrowed' else {}


def borrowed_dips(resources, *, allowed: bool = False) -> None:
    """CompileError when a resource dips on values its cartridge borrowed from another, unless `allowed`."""
    borrowed = sorted({row['tool']['id'] for row in resources if row.get('dip_card') == 'borrowed'})
    if borrowed and not allowed:
        raise CompileError(
            f"{', '.join(borrowed)}: the dip values (depth in the cap, dwell, mm_per_dip) are another cartridge's, not "
            "measured on this one. Measure its dip card first "
            "and record it in the datasheet's dip.card, or draw on the borrowed values with --allow-borrowed-dip")


def _supply(identity, value, tool, block, ink_id, palette):
    """Resolve (slot, dip, dip_card) for a dipping resource, or refuse slot/dip on a dry or non-dipping one."""
    slot, dip = value.get('slot'), value.get('dip')
    if tool['ink'] == 'dip' and slot is not None:   # without a cap it draws dry: no dips
        slot = _id(slot, 'canonical palette slot')
        if slot not in (palette.get('slots') or {}):
            raise CompileError('dipping requires a canonical palette slot')
        try:
            return slot, _dip(block, ink_id, dip), _card(block)
        except ValueError as error:
            raise CompileError(f'{identity}: {error}') from error
    if slot is not None or dip is not None:
        raise CompileError('cartridge/none supplies and dry resources cannot declare dips or palette slots')
    return None, None, {}


def _palettes(repo):
    """tool kind -> config/palette.yaml as the palette serving that kind sees it (scripts/lib/palette_fit.py), so a
    program compiles against the caps it will dip in, whichever palette is on the rig now."""
    import tatbot_description  # noqa: F401 - puts scripts/lib on the path

    # isort: split
    import ink_spec

    return functools.cache(lambda kind: ink_spec.palette_doc(repo, kind=kind))


def _resource(value, repo, arm, substrate, catalog, palettes):
    base = {'id', 'tool_id', 'ink_id', 'pen_mode', 'activation'}
    if not isinstance(value, dict) or not base <= value.keys() or value.keys() - base - {'slot', 'dip', 'wipe_before'}:
        raise CompileError('resource requires id, tool_id, ink_id, pen_mode and activation')
    identity = _id(value['id'], 'resource id')
    tool = load_tool(repo, arm, _id(value['tool_id'], 'tool id'))
    palette = palettes(tool.pop('kind'))
    block = tool.pop('dip_block')
    supported = tool['substrates']
    if not isinstance(supported, list) or any(not isinstance(name, str) for name in supported) or substrate not in supported:
        raise CompileError(f'{identity}: tool does not support substrate {substrate}')
    ink_id = _id(value['ink_id'], 'physical ink id')
    rgb = _ink(tool, ink_id, catalog)
    pen_mode = value['pen_mode']
    if pen_mode not in ('press', 'ride', 'hover'):
        raise CompileError('resource pen_mode must be press, ride or hover')
    _check_riding(tool, pen_mode)
    slot, dip, card = _supply(identity, value, tool, block, ink_id, palette)
    activation = value['activation']
    rinse = isinstance(activation, dict) and activation.get('method') == 'rinse'
    resolved_activation = (_rinse(activation, identity, tool, dip, block, catalog, palette) if rinse
                           else _activation(activation, tool))
    wipe = _wipe_before(value, rinse)
    return {'id': identity, 'tool': tool, 'ink_id': ink_id, 'rgb': rgb, 'pen_mode': pen_mode,
            'activation': resolved_activation, 'slot': slot, 'dip': dip, **card, **wipe}


def _wipe_before(value, rinse) -> dict:
    """{'wipe_before': True} for a resource the operator wipes the print before: recorded only where asked, so a
    program without it keeps its digest."""
    asked = value.get('wipe_before', False)
    if type(asked) is not bool:
        raise CompileError('wipe_before is true or false: the operator wipes the print before this resource draws')
    if asked and rinse:
        raise CompileError(f"{value['id']}: a wipe needs the arm landed, and a rinse does not land: wipe_before goes "
                           'with a manual exchange')
    return {'wipe_before': True} if asked else {}


def _rinse(value, identity, tool, dip, block, catalog, palette):
    """A dipping cartridge that takes this ink by rinsing the last one out in the rinse cup: no landing. The cup
    stands in its own holder (config/palette.yaml `station: rinse`), and no palette cap is rinsed in: a cap holds too
    little water to stay clear past a few rinses."""
    if dip is None or set(value) != {'method', 'slot', 'ink_id'}:
        raise CompileError(f'{identity}: a rinse names its cup and liquid (slot, ink_id), for a resource that dips')
    slot = _id(value['slot'], 'rinse slot')
    cups = [name for name, item in (palette.get('slots') or {}).items() if item.get('station') == 'rinse']
    if slot not in cups:
        raise CompileError(f"{identity}: a rinse goes into the rinse cup ({', '.join(cups) or 'none configured'}), "
                           f'not {slot}')
    ink_id = _id(value['ink_id'], 'rinse liquid')
    _ink(tool, ink_id, catalog)
    try:   # the new ink's first dip holds a multiple of the dwell this resource dips with
        return resolve_rinse({**block, 'dwell_s': dip['dwell_s']}, slot, ink_id)
    except ValueError as error:
        raise CompileError(f'{identity}: {error}') from error


def _binding_entry(binding):
    if not isinstance(binding, dict) or set(binding) != {'artwork_sha256', 'pen_id', 'resource_id'}:
        raise CompileError('binding requires artwork_sha256, pen_id and resource_id')
    if not isinstance(binding['artwork_sha256'], str) or not re.fullmatch('[0-9a-f]{64}', binding['artwork_sha256']):
        raise CompileError('binding requires an exact artwork digest')
    if not isinstance(binding['pen_id'], str) or not binding['pen_id']:
        raise CompileError('binding requires an acquired pen identifier')
    resource_id = _id(binding['resource_id'], 'bound resource id')
    return (binding['artwork_sha256'], binding['pen_id']), resource_id


def _bindings(value, pens, resources):
    if not isinstance(value, list):
        raise CompileError('resource bindings must be a list')
    bindings = {}
    for binding in value:
        key, resource_id = _binding_entry(binding)
        if key not in pens or key in bindings or resource_id not in resources:
            raise CompileError('duplicate or unresolved acquired-pen/resource binding')
        bindings[key] = resource_id
    if set(bindings) != pens:
        raise CompileError('every acquired pen requires an exact resource binding')
    return bindings


def bind_resources(path, design, *, repo, arm, speed_m_s):
    """tatbot-inks/3: one substrate, explicit physical resources and exact artwork/pen bindings."""
    raw = Path(path).read_bytes()
    document = _read_yaml(raw)
    if not isinstance(document, dict) or set(document) != {'format', 'version', 'substrate', 'resources', 'bindings'}:
        raise CompileError('expected tatbot-inks/3 with substrate, resources and bindings')
    if document['format'] != 'tatbot-inks' or document['version'] != 3:
        raise CompileError('expected tatbot-inks/3')
    _number(speed_m_s, 'working speed')
    substrate = _id(document['substrate'], 'substrate')
    substrates = yaml.safe_load((repo / 'config/substrates.yaml').read_text())
    if not isinstance(substrates.get(substrate), dict):
        raise CompileError(f'substrate {substrate} is not configured in config/substrates.yaml')
    catalog = yaml.safe_load((repo / 'config/inks.yaml').read_text())
    palettes = _palettes(repo)
    if not isinstance(document['resources'], list) or not 1 <= len(document['resources']) <= 100:
        raise CompileError('expected 1..100 physical resources')
    resources = {}
    for value in document['resources']:
        resource = _resource(value, repo, arm, substrate, catalog, palettes)
        if resource['id'] in resources:
            raise CompileError('resource IDs must be unique')
        resources[resource['id']] = resource
    bindings = _bindings(document['bindings'], acquired_pens(design), resources)
    return list(resources.values()), bindings, {'mode': 'explicit', 'file_sha256': hashlib.sha256(raw).hexdigest(),
                                               'substrate': substrate}

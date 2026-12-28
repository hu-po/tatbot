"""`tatbot ros palette status|load|fit` on the ROS owner: which palette is on the rig (palette_fit: the one serving
the fitted tool's kind, or a `fit` override until the next cartridge fit), and what each of its caps holds and its
measured ink level, in the owner's config/palette_load.yaml (which deploy leaves alone). A dip reads the level to set
its depth; nothing here estimates a volume or moves the arm.

    fit ultrasound_palette_v1                 # this palette is on the rig, whatever the tool
    load M1=nighthawk_black --level-mm M1=6   # an ink cap, its ink this high over the cap's inner floor
    load CUP=water                            # the rinse cup filled to its holder's tag: its standard level
    load CUP=water --level-mm CUP=12          # the rinse cup filled otherwise: a level the water stands over
    load L1=none S1=absent S2=unknown         # an empty cap, no cap, contents not known
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import ink_spec
import palette_fit


def alias(slot: str) -> str:
    """A cap's short name: its size's initial and its number (inkcap_large_1 -> L1, inkcap_small_10 -> S10), as the
    scene labels it. The rinse cup, off the palette, is CUP."""
    if not slot.startswith('inkcap_'):
        return slot.rsplit('_', 1)[-1].upper()
    name = slot.removeprefix('inkcap_')
    return f"{name[0].upper()}{name.rsplit('_', 1)[-1]}"


def aliases(palette) -> dict[str, str]:
    """{short name: slot} for every cap of the installed palette (config/palette.yaml)."""
    return {alias(slot): slot for slot in palette}


def _assignments(values, palette):
    out, names = {}, aliases(palette)
    for value in values:
        slot, separator, content = value.partition('=')
        slot = names.get(slot, slot)
        if not separator or not content or slot not in palette or slot in out:
            raise ValueError(f'{value!r}: use SLOT=VALUE once per slot, SLOT a cap or one of {", ".join(names)}')
        out[slot] = content
    return out


def status(repo):
    return {'ok': True, 'palette': palette_fit.status(repo), 'slots': {key: {'ink_id': value.ink_id, 'cap_present': value.cap_present,
                                        'level_lower_bound_m': value.level_lower_bound_m,
                                        'fill_ul': value.fill_ul if value.fill_known else None}
                                  for key, value in ink_spec.load_palette_load(repo).items()}}


def declare(repo, values, levels):
    palette = ink_spec.load_palette(repo)
    inks = ink_spec.load_inks(repo)
    assigned, measured = _assignments(values, palette), _assignments(levels, palette)
    if not assigned or set(measured) - set(assigned):
        raise ValueError('declare at least one cap; a --level-mm belongs to a cap declared with it')
    load = ink_spec.load_palette_load(repo, palette)
    for slot, ink in assigned.items():
        ink_id = None if ink in ('unknown', 'absent', 'none') else ink
        level = None
        if ink_id is not None:
            standard = palette[slot].size.standard_level_m   # the rinse cup's, filled to its holder's tag
            if ink_id not in inks or (slot not in measured and standard is None):
                raise ValueError(f'{slot}: an ink cap needs a catalog ink and its --level-mm {slot}=HEIGHT')
            level = float(measured[slot]) / 1000 if slot in measured else standard
            if not math.isfinite(level) or not 0 < level < palette[slot].size.depth_m:
                raise ValueError(f'{slot}: the level is the ink\'s height over the inner floor, under the rim')
        elif slot in measured:
            raise ValueError(f'{slot}: an unknown, absent or empty cap has no ink level')
        load[slot] = ink_spec.SlotLoad(slot, ink_id, utc=ink_spec.utc_stamp(),
                                       cap_present=None if ink == 'unknown' else ink != 'absent',
                                       level_lower_bound_m=level, fill_known=ink == 'none')
    ink_spec.write_palette_load(load, repo)
    return status(repo)


def fit(repo, revision):
    """Override the tool's palette with this one until the next cartridge fit: {'before', 'after'} and the status."""
    if len(revision) != 1:
        raise ValueError(f'palette fit names one palette: {", ".join(palette_fit.revisions(repo))}')
    before = palette_fit.fitted(repo)
    palette_fit.fit(repo, revision[0], note='tatbot ros palette fit')
    return {**status(repo), 'before': before, 'after': revision[0]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('status', 'load', 'fit'))
    parser.add_argument('caps', nargs='*', metavar='SLOT=INK')
    parser.add_argument('--level-mm', action='append', default=[], metavar='SLOT=HEIGHT')
    ns = parser.parse_args(argv)
    try:
        repo = Path(os.environ['TATBOT_REPO'])
        if ns.action != 'load' and ns.level_mm or ns.action == 'status' and ns.caps:
            raise ValueError('cap declarations and levels belong to palette load')
        if ns.action == 'fit':
            result = fit(repo, ns.caps)
        else:
            result = declare(repo, ns.caps, ns.level_mm) if ns.action == 'load' else status(repo)
    except (ValueError, KeyError) as error:
        print(json.dumps({'ok': False, 'message': str(error)}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

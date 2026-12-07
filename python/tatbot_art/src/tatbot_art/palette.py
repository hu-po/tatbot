"""The palette optimizer: which inks to load for a piece or a collection, in what order, which two-ink mixes
earn their place, and what a hue the catalogue lacks would be worth.

A load is scored as `separate` would draw it. Every pixel snaps to the nearest colour the load can draw over white,
paper included, a mix having to beat a single ink by `MIX_PENALTY` (`separate.assign`'s rule). The score is the
area-weighted CIEDE2000 of that snap over each piece's artwork (white paper excluded), plus
`MINUTES_WEIGHT` per predicted minute, summed over the pieces.

Minutes are predicted from coverage alone: each ink layer's area times its coverage at `MIN_PER_CM2`, plus a rinse
for every change of ink on the one cartridge (`timing.GAPS_S`). The rate is a 3RL's offset fill at 0.9 mm passes
dipping every 60 mm, the way the two masterwork pictures of 2026-11-14 were compiled: they modelled 2.39 and
2.20 min/cm². It ranks loads; `tatbot art render` times a compiled program.

The search adds the ink that most lowers the score while a cap is free. When an addition cannot improve the load,
it tries dropping or swapping one ink. Once the load settles, it admits only the mixes that earn their second layer.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .color import cielab, delta_e00
from .gamut import LEVELS, mix
from .separate import WHITE, ink_order
from .timing import GAPS_S

MIX_PENALTY = 4.0        # separate.assign's default
PX_PER_MM = 2.0          # nominal sampling density for colour areas
MIN_PER_CM2 = 2.3
MINUTES_WEIGHT = 0.02    # ΔE00 per minute: an hour of drawing is worth about one just-noticeable difference
# Hues the catalogue lacks (docs/art.md), at guessed display colours: what to order is the
# question, so no bottle has been photographed. A greywash ladder is three dilutions of black, each its own cap.
LACKING = {"deep blue": {"deep_blue": (25, 40, 110)}, "teal": {"teal": (0, 128, 128)},
           "greywash ladder": {"greywash_light": (200, 200, 200), "greywash_mid": (150, 150, 150),
                               "greywash_dark": (100, 100, 100)}}


@dataclass
class Piece:
    name: str
    rgb: np.ndarray         # (H, W, 3) sRGB on white, as `image.prepare` leaves it
    px_per_mm: float


@dataclass
class Load:
    order: list[str]                # lightest first, one rinse per change
    score: float
    delta_e: dict[str, float]       # per piece, area-weighted ΔE00 over its artwork
    minutes: dict[str, float]       # per piece, predicted
    mixes: dict[str, dict[str, float]]  # per piece, cm² each two-ink mix draws, largest first
    rinses: int                     # between the load's inks; a piece pays only those between the inks it draws


class _Recipes:
    """Every colour the pool can draw (paper, each ink at each level, each pair at each level pair), and each
    piece's distinct colours' ΔE00 to all of them, computed once."""

    def __init__(self, pieces, looks):
        self.ids = [lk.ink_id for lk in looks]
        rows = [((), WHITE)]
        rows += [(((i, c),), mix(WHITE, [(lk, c)])) for i, lk in enumerate(looks) for c in LEVELS]
        rows += [(((i, a), (j, b)), mix(WHITE, [(looks[i], a), (looks[j], b)]))
                 for i, j in combinations(range(len(looks)), 2) for a in LEVELS for b in LEVELS]
        self.layers = [r[0] for r in rows]
        self.penalty = np.array([MIX_PENALTY * max(0, len(lay) - 1) for lay in self.layers])
        lab = cielab(np.array([r[1] for r in rows]))
        self.pieces = []
        for piece in pieces:
            q = np.clip(np.rint(piece.rgb.reshape(-1, 3) * 63), 0, 63).astype(np.int32)
            uniq, counts = np.unique((q[:, 0] << 12) | (q[:, 1] << 6) | q[:, 2], return_counts=True)
            ulab = cielab(np.stack([(uniq >> 12) & 63, (uniq >> 6) & 63, uniq & 63], axis=-1) / 63.0)
            de = np.concatenate([delta_e00(ulab[s:s + 1024, None], lab[None]) for s in range(0, len(uniq), 1024)])
            cm2 = counts / piece.px_per_mm ** 2 / 100.0   # per distinct colour
            self.pieces.append((piece, de, cm2, np.where(uniq == (1 << 18) - 1, 0.0, cm2)))

    def columns(self, loaded: frozenset[int], barred: frozenset[tuple[int, int]]) -> np.ndarray:
        return np.array([k for k, lay in enumerate(self.layers) if all(i in loaded for i, _ in lay)
                         and tuple(i for i, _ in lay) not in barred])


def _evaluate(rec: _Recipes, loaded: frozenset[int], barred: frozenset[tuple[int, int]] = frozenset()) -> Load:
    cols = rec.columns(loaded, barred)
    delta_e, minutes, mixes = {}, {}, {}
    drawn_across_pieces = set()
    for piece, de, cm2, art in rec.pieces:
        pick = cols[(de[:, cols] + rec.penalty[cols]).argmin(axis=1)]
        err = de[np.arange(len(pick)), pick]
        delta_e[piece.name] = float((err * art).sum() / max(art.sum(), 1e-9))
        inked_cm2 = 0.0
        drawn_inks = set()
        mix_areas = Counter()
        for recipe in np.unique(pick):
            layers = rec.layers[recipe]
            area_cm2 = cm2[pick == recipe].sum()
            inked_cm2 += area_cm2 * sum(coverage for _, coverage in layers)
            drawn_inks.update(ink for ink, _ in layers)
            if len(layers) == 2:
                pair = "+".join(rec.ids[ink] for ink, _ in layers)
                mix_areas[pair] += float(area_cm2)
        drawn_across_pieces.update(drawn_inks)
        rinses = max(0, len(drawn_inks) - 1)
        minutes[piece.name] = float(inked_cm2 * MIN_PER_CM2 + rinses * GAPS_S["rinse"] / 60)
        mixes[piece.name] = dict(mix_areas.most_common())
    score = sum(delta_e.values()) + MINUTES_WEIGHT * sum(minutes.values())
    order = [rec.ids[i] for i in sorted(drawn_across_pieces)]
    return Load(order, score, delta_e, minutes, mixes, max(0, len(order) - 1))


def _drops_and_swaps(loaded, available):
    for out in sorted(loaded):
        remaining = loaded - {out}
        yield remaining
        for into in available:
            yield remaining | {into}


def choose(pieces, looks, max_inks: int) -> Load:
    """The load that scores best over `pieces` together: one piece for a piece's load, all for a collection's."""
    # An opaque overlap depends on which ink is drawn last. Score it in the reported drawing order.
    by_id = {lk.ink_id: lk for lk in looks}
    looks = [by_id[i] for i in ink_order(by_id.values())]
    rec = _Recipes(pieces, looks)
    best = _evaluate(rec, frozenset())
    while True:
        loaded = frozenset(rec.ids.index(i) for i in best.order)
        available = sorted(set(range(len(looks))) - loaded)
        if len(loaded) < max_inks:
            additions = (_evaluate(rec, loaded | {i}) for i in available)
            added = min(additions, key=lambda load: load.score, default=best)
            if added.score < best.score:
                best = added
                continue
        for candidate in _drops_and_swaps(loaded, available):
            trial = _evaluate(rec, candidate)
            if trial.score < best.score - 1e-9:
                best = trial
                break
        else:
            return _admit(rec, best, loaded)


def _admit(rec: _Recipes, best: Load, loaded: frozenset[int]) -> Load:
    """Bar each mix, smallest first, whose pixels score better as single inks or paper: a mix lays two inks."""
    pairs = {f"{rec.ids[i]}+{rec.ids[j]}": (i, j)
             for i, j in combinations(sorted(loaded), 2)}
    used = sum(map(Counter, best.mixes.values()), Counter())
    barred = frozenset(pairs.values()) - {pairs[pair] for pair in used}
    while True:
        for pair, _area in sorted(sum(map(Counter, best.mixes.values()), Counter()).items(), key=lambda kv: kv[1]):
            load = _evaluate(rec, loaded, barred | {pairs[pair]})
            if load.score <= best.score:
                best, barred = load, barred | {pairs[pair]}
                break
        else:
            return best


def marginal(pieces, looks, lacking: dict[str, list], max_inks: int, base: Load) -> list[dict]:
    """For each hue the pool lacks (one ink or a ladder of them), what loading the best set with it allowed gains
    over `base`, the best without: in mean ΔE00 per piece, in minutes, and in score."""
    rows = []
    for hue, extra in lacking.items():
        if not extra:
            continue
        load = choose(pieces, [*looks, *extra], max_inks)
        if base.score <= load.score:
            load = base   # the original load is still available with the extra hue on the shelf
        n = len(pieces)
        rows.append({"hue": hue, "chosen": [i for i in load.order if i in {lk.ink_id for lk in extra}],
                     "delta_e_gain": (sum(base.delta_e.values()) - sum(load.delta_e.values())) / n,
                     "minutes_change": sum(load.minutes.values()) - sum(base.minutes.values()),
                     "score_gain": base.score - load.score, "order": load.order})
    return sorted(rows, key=lambda r: -r["score_gain"])


def tables(loads: dict[str, Load], values: list[dict]) -> str:
    """The two tables: each load (per piece, then the collection's), and the marginal value of each lacking hue."""
    rows = [f"{'load':<14} {'ΔE00':>5} {'min':>5} {'rinses':>6}  inks lightest first / admitted mixes, cm²"]
    for name, ld in loads.items():
        mixes = sum(map(Counter, ld.mixes.values()), Counter()).most_common()
        rows += [f"{name[:14]:<14} {sum(ld.delta_e.values()) / len(ld.delta_e):5.1f} {sum(ld.minutes.values()):5.0f}"
                 f" {ld.rinses:>6}  {', '.join(ld.order)}",
                 f"{'':<35}{', '.join(f'{pair} {a:.1f}' for pair, a in mixes) or 'none'}"]
    rows += ["", f"{'lacking hue':<16} {'ΔE00 gain':>9} {'Δmin':>5} {'score gain':>10}  loaded"]
    rows += [f"{r['hue']:<16} {r['delta_e_gain']:9.2f} {r['minutes_change']:5.0f} {r['score_gain']:10.2f}  "
             f"{', '.join(r['chosen']) or '-'}" for r in values]
    return "\n".join(rows)

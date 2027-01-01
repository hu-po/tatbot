"""Ink, inkcaps, palette, and consumables — the registry and the charge model.

    ink catalog     config/inks.yaml          hand-written
    palette         config/palette.yaml       hand-written, rarely: each palette's caps (palette_fit: which is on)
    palette load    config/palette_load.yaml  written by scripts/ink.py (session fact)
    inventory       config/inventory.yaml     written by scripts/ink.py (bottle/cartridge/caps)
    ledger          ~/tatbot-logs/ink/ledger.jsonl   append-only, every dip/stroke/fill/weigh

Stdlib-only for the same reason ``tool_spec.py`` is: scripts load this
directory on ``sys.path`` and the sim installs it as ``tatbot-scriptlib``.
The tool's ink POLICY lives
in its datasheet as an ``ink:`` block and is read from ``ToolSpec.raw`` here,
so ``tool_spec`` does not import this module and nothing is circular.

Design:

The volume model below belongs to the simulator and `tatbot ink`. ROS dipping
uses a cap's measured ink level (`tatbot ros palette load`) and the tool's
measured contact length per dip, never these uptake or volume guesses. Both
record in the same palette_load.yaml.

* The tool carries a CHARGE in microlitres. Contact debits it —
  ``deposit_ul_per_mm * contact_mm + bleed_ul_per_s * contact_s``, where
  contact time counts whether or not the tip is moving, because a needle
  parked on skin still loses ink. A dip credits it and debits the cap.
* A dip is planned when the next stroke's need exceeds the charge, on colour
  change, or at session start, and the plan says WHY.
* ``mode`` decides what the same arithmetic touches: ``real`` debits caps and
  stock; ``rehearsal`` runs the identical path with every event tagged and
  nothing real mutated, dry caps allowed; ``none`` (a non-inking tool) refuses
  to plan a dip at all; ``cartridge`` (a self-inking refill, exchanged by hand)
  carries no charge and never dips.
* Dip depth follows the cap's fill level, so an emptying cap gets a deeper
  plunge rather than a fixed one.
"""

from __future__ import annotations

import json
import math
import os
import socket
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

# A plain sibling import: scripts put scripts/lib on sys.path, and the sim
# installs this directory as tatbot-scriptlib. Both reach the same file.
import palette_fit
import tool_spec as _tool_spec

parse_simple_yaml = _tool_spec.parse_simple_yaml
REPO = _tool_spec.REPO

SCHEMA_VERSION = 1
INKS_RELPATH = "config/inks.yaml"
PALETTE_RELPATH = "config/palette.yaml"
LOAD_RELPATH = "config/palette_load.yaml"
INVENTORY_RELPATH = "config/inventory.yaml"
MODES = ("real", "rehearsal", "none", "cartridge")
NO_INK = "none"


def utc_stamp() -> str:
    """Second-resolution UTC stamp the ink records share (`2026-09-15T13:00:00Z`)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _node() -> str:
    return os.environ.get("TATBOT_NODE") or socket.gethostname().split(".")[0]


def _read(relpath: str, repo: Path | str) -> dict:
    path = Path(repo) / relpath
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    data = parse_simple_yaml(path.read_text())
    version = data.get("schema_version", SCHEMA_VERSION)
    if version != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version {version}, this code reads {SCHEMA_VERSION}")
    return data


# --- the registries -------------------------------------------------------------

@dataclass(frozen=True)
class Ink:
    ink_id: str
    display_name: str
    rgb: tuple[int, int, int]
    prompt_phrase: str
    viscosity: str | None = None


@dataclass(frozen=True)
class CapSize:
    """A cap as sold: OUTER diameter and OUTER height, plus its wall thickness.

    The outside is what the product is specified by and what rests in the
    palette pocket; the inside is what the tool enters and what holds ink.
    Keeping both, rather than one set of "the" dimensions, is the difference
    between a rim height and a plunge limit — they are 0.5 mm apart and the
    error runs toward the cap floor.
    """

    size_id: str
    diameter_m: float        # outer, across the rim
    height_m: float          # outer, rim top to cap bottom
    wall_m: float            # rim, wall and base thickness
    capacity_ul: float
    usable_frac: float = 0.7
    product: str | None = None
    standard_level_m: float | None = None   # the level `palette load` declares when none is given
    seat_m: float = 0.0                     # cap base height above the pocket floor (matches tatbot_motion.dip)

    @property
    def bore_diameter_m(self) -> float:
        """Inside the walls — what the tool has to fit through."""
        return self.diameter_m - 2 * self.wall_m

    @property
    def depth_m(self) -> float:
        """Rim down to the inside bottom: how deep a tool may go."""
        return self.height_m - self.wall_m

    @property
    def area_m2(self) -> float:
        return math.pi * (self.bore_diameter_m / 2) ** 2

    def surface_depth_m(self, fill_ul: float) -> float:
        """How far below the rim the ink surface sits for a given fill."""
        fill_m3 = max(0.0, fill_ul) * 1e-9
        return max(0.0, self.depth_m - fill_m3 / self.area_m2)


@dataclass(frozen=True)
class PaletteSlot:
    slot_id: str      # == URDF frame name
    size: CapSize
    station: str = "palette"   # what the slot stands on: the palette, or the rinse holder (urdf/rinse.urdf)


@dataclass(frozen=True)
class SlotLoad:
    slot_id: str
    ink_id: str | None       # None = dry cap
    fill_ul: float = 0.0
    bottle: str | None = None
    utc: str | None = None
    cap_present: bool | None = None
    level_lower_bound_m: float | None = None  # measured ink height above the cap's inner floor (ROS dips)
    fill_known: bool = True  # False: a `tatbot ros palette load` declaration, which records no volume

    @property
    def dry(self) -> bool:
        return self.ink_id is None or (self.fill_known and self.fill_ul <= 0)


@dataclass(frozen=True)
class InkPolicy:
    """The ``ink:`` block of a tool datasheet."""

    mode: str = "none"
    charge_capacity_ul: float = 0.0
    uptake_ul: float = 0.0
    deposit_ul_per_mm: float = 0.0
    bleed_ul_per_s: float = 0.0
    dip_depth_m: float = 0.0
    dip_dwell_s: float = 0.0
    min_fill_frac: float = 0.0

    @property
    def dips(self) -> bool:
        return self.mode in ("real", "rehearsal")

    @property
    def touches_stock(self) -> bool:
        return self.mode == "real"

    def stroke_ul(self, contact_mm: float, contact_s: float) -> float:
        return self.deposit_ul_per_mm * max(0.0, contact_mm) + self.bleed_ul_per_s * max(0.0, contact_s)


def load_inks(repo: Path | str = REPO) -> dict[str, Ink]:
    data = _read(INKS_RELPATH, repo)
    out = {}
    for ink_id, d in data.items():
        if not isinstance(d, dict):
            continue
        rgb = d.get("rgb")
        if not (isinstance(rgb, list) and len(rgb) == 3):
            raise ValueError(f"{INKS_RELPATH}: {ink_id}: rgb must be [r, g, b]")
        out[ink_id] = Ink(
            ink_id=ink_id,
            display_name=d.get("display_name") or ink_id,
            rgb=(int(rgb[0]), int(rgb[1]), int(rgb[2])),
            prompt_phrase=d.get("prompt_phrase") or "with ink",
            viscosity=d.get("viscosity"),
        )
    if NO_INK in out:
        raise ValueError(f"{INKS_RELPATH}: {NO_INK!r} is reserved for a dry cap")
    return out


def _parse_cap_sizes(raw_sizes: dict) -> dict[str, CapSize]:
    sizes: dict[str, CapSize] = {}
    for size_id, d in raw_sizes.items():
        cs = CapSize(
            size_id=size_id,
            diameter_m=float(d["diameter_m"]),
            height_m=float(d["height_m"]),
            wall_m=float(d["wall_m"]),
            capacity_ul=float(d["capacity_ul"]),
            usable_frac=float(d.get("usable_frac", 0.7)),
            product=d.get("product"),
            standard_level_m=None if d.get("standard_level_m") is None else float(d["standard_level_m"]),
            seat_m=float(d.get("seat_m", 0.0)),
        )
        if not 0.0 < cs.wall_m < cs.height_m / 2 or cs.bore_diameter_m <= 0.0:
            raise ValueError(
                f"{PALETTE_RELPATH}: size {size_id}: wall_m {cs.wall_m} leaves no cap")
        # the ink volume is the BORE, not the outer envelope
        geometric = cs.area_m2 * cs.depth_m * 1e9
        if abs(geometric - cs.capacity_ul) / geometric > 0.05:
            raise ValueError(
                f"{PALETTE_RELPATH}: size {size_id}: capacity_ul {cs.capacity_ul:.0f} disagrees "
                f"with pi r^2 h = {geometric:.0f} uL by more than 5%")
        sizes[size_id] = cs
    return sizes


def palette_doc(repo: Path | str = REPO, revision: str | None = None, *, kind: str | None = None) -> dict:
    """config/palette.yaml as one palette sees it: `sizes`, and `slots` the palette's caps beside the slots every
    palette shares (the rinse cup). The palette is `revision`, else the one serving the tool kind `kind`, else the
    fitted one (palette_fit); a file that lists no palette's caps needs none of them."""
    data = _read(PALETTE_RELPATH, repo)
    palettes, own = data.get("palettes") or {}, {}
    if palettes:
        revision = revision or (palette_fit.serving(repo, kind) if kind else None) or palette_fit.fitted(repo)
        own = (palettes.get(revision) or {}).get("slots") or {}
    return {"sizes": data.get("sizes") or {}, "slots": {**own, **(data.get("slots") or {})}}


def other_palettes_slots(repo: Path | str = REPO) -> set[str]:
    """The caps of every palette but the fitted one: a load may still name them, from while one was on."""
    palettes = _read(PALETTE_RELPATH, repo).get("palettes") or {}
    fitted = palette_fit.fitted(repo) if palettes else None
    return {slot for revision, entry in palettes.items() if revision != fitted
            for slot in (entry or {}).get("slots") or {}}


def load_palette(repo: Path | str = REPO, revision: str | None = None) -> dict[str, PaletteSlot]:
    data = palette_doc(repo, revision)
    sizes = _parse_cap_sizes(data["sizes"])
    slots: dict[str, PaletteSlot] = {}
    for slot_id, d in data["slots"].items():
        size = sizes.get(d.get("size"))
        if size is None:
            raise ValueError(f"{PALETTE_RELPATH}: slot {slot_id}: unknown size {d.get('size')!r}")
        station = d.get("station", "palette")
        if station not in ("palette", "rinse"):
            raise ValueError(f"{PALETTE_RELPATH}: slot {slot_id}: station {station!r} is not palette or rinse")
        slots[slot_id] = PaletteSlot(slot_id=slot_id, size=size, station=station)
    if not slots:
        raise ValueError(f"{PALETTE_RELPATH}: no slots")
    return slots


def cap_alias(slot: str) -> str:
    """A cap's short name: its size's initial and its number (inkcap_large_1 -> L1, inkcap_small_10 -> S10), as the
    scene labels it. The rinse cup, off the palette, is CUP."""
    if not slot.startswith("inkcap_"):
        return slot.rsplit("_", 1)[-1].upper()
    name = slot.removeprefix("inkcap_")
    return f"{name[0].upper()}{name.rsplit('_', 1)[-1]}"


def cap_aliases(palette: dict[str, PaletteSlot]) -> dict[str, str]:
    """{short name: slot} for every cap of the installed palette (config/palette.yaml)."""
    return {cap_alias(slot): slot for slot in palette}


def load_palette_load(repo: Path | str = REPO,
                      palette: dict[str, PaletteSlot] | None = None) -> dict[str, SlotLoad]:
    """The fitted palette's slots as recorded. A slot of another palette is left out (write_palette_load keeps it, so
    its caps' contents are still known when that palette goes back on)."""
    data = _read(LOAD_RELPATH, repo)
    palette = palette or load_palette(repo)
    out = {}
    others = other_palettes_slots(repo)
    for slot_id, d in (data.get("slots") or {}).items():
        if slot_id in others and slot_id not in palette:
            continue
        if slot_id not in palette:
            raise ValueError(f"{LOAD_RELPATH}: {slot_id} is not a slot in {PALETTE_RELPATH}")
        ink = d.get("ink")
        ink_id = None if ink in (None, NO_INK, "") else str(ink)
        fill_ul = d.get("fill_ul")
        out[slot_id] = SlotLoad(
            slot_id=slot_id,
            ink_id=ink_id,
            fill_ul=float(fill_ul or 0.0),
            bottle=d.get("bottle"),
            utc=d.get("utc"),
            cap_present=d.get("cap_present"),
            level_lower_bound_m=d.get("level_lower_bound_m"),
            fill_known=d.get("fill_known", ink_id is None or fill_ul is not None),
        )
    for slot_id in palette:
        out.setdefault(slot_id, SlotLoad(slot_id=slot_id, ink_id=None, fill_known=False))
    return out


def load_inventory(repo: Path | str = REPO) -> dict:
    """Bottles, cartridges, caps — as nested dicts. Human-scale; see reconcile."""
    data = _read(INVENTORY_RELPATH, repo)
    return {k: (data.get(k) or {}) for k in ("bottles", "cartridges", "caps")} | {
        "utc": data.get("utc")}


def policy_for(tool) -> InkPolicy:
    """The ink policy of a loaded ToolSpec (or anything with ``.raw``/``.tool_id``)."""
    block = (getattr(tool, "raw", None) or {}).get("ink") or {}
    mode = block.get("mode", "none")
    if mode not in MODES:
        raise ValueError(f"{getattr(tool, 'tool_id', tool)}: ink.mode {mode!r} not one of {MODES}")
    pol = InkPolicy(
        mode=mode,
        charge_capacity_ul=float(block.get("charge_capacity_ul") or 0.0),
        uptake_ul=float(block.get("uptake_ul") or 0.0),
        deposit_ul_per_mm=float(block.get("deposit_ul_per_mm") or 0.0),
        bleed_ul_per_s=float(block.get("bleed_ul_per_s") or 0.0),
        dip_depth_m=float(block.get("dip_depth_m") or 0.0),
        dip_dwell_s=float(block.get("dip_dwell_s") or 0.0),
        min_fill_frac=float(block.get("min_fill_frac") or 0.0),
    )
    if pol.dips:
        for name in ("charge_capacity_ul", "uptake_ul", "dip_depth_m"):
            if getattr(pol, name) <= 0:
                raise ValueError(
                    f"{getattr(tool, 'tool_id', tool)}: ink.mode {mode} needs ink.{name} > 0")
        if pol.uptake_ul > pol.charge_capacity_ul:
            raise ValueError(
                f"{getattr(tool, 'tool_id', tool)}: ink.uptake_ul exceeds charge_capacity_ul")
    if mode == "cartridge" and any(getattr(pol, name) != 0.0 for name in (
            "charge_capacity_ul", "uptake_ul", "deposit_ul_per_mm", "bleed_ul_per_s",
            "dip_depth_m", "dip_dwell_s", "min_fill_frac")):
        raise ValueError("cartridge policy cannot declare volumetric charge or dipping")
    if mode == "cartridge" and any(block.get(name) is not None for name in ("strokes_per_dip", "mm_per_dip")):
        raise ValueError("cartridge policy cannot declare dip maintenance limits")
    return pol


# --- validation: the fourth leg of (task, tool, substrate, ink) -------------------

class InkSupplyError(ValueError):
    """The fitted tool and the palette load cannot supply what the task needs."""


def _usable_ul(slot: PaletteSlot) -> float:
    return slot.size.capacity_ul * slot.size.usable_frac


def usable_slots(policy: InkPolicy, palette: dict[str, PaletteSlot],
                 load: dict[str, SlotLoad],
                 ink_id: str | None = None) -> list[SlotLoad]:
    """Slots this tool may dip in, in palette order. Rehearsal accepts dry caps
    (and ignores ink identity, since a dry cap has none); real needs the ink and
    a fill above ``min_fill_frac`` of the cap's usable volume."""
    out = []
    for slot_id, slot in palette.items():
        sl = load[slot_id]
        if policy.mode == "rehearsal":
            if sl.ink_id is None or ink_id is None or sl.ink_id == ink_id:
                out.append(sl)
            continue
        if policy.mode != "real":
            continue
        if sl.dry or (ink_id is not None and sl.ink_id != ink_id):
            continue
        if sl.fill_ul < policy.min_fill_frac * _usable_ul(slot):
            continue
        out.append(sl)
    return out


def require_supply(policy: InkPolicy, palette: dict[str, PaletteSlot],
                   load: dict[str, SlotLoad], needs_ink: bool,
                   ink_id: str | None = None, tool_id: str = "tool") -> None:
    """Refuse a run whose ink story cannot be true. Raises InkSupplyError."""
    if not needs_ink:
        return
    if policy.mode == "none":
        raise InkSupplyError(
            f"this task needs an ink supply and {tool_id!r} has ink.mode none — fit a "
            "tool that dips (lutin-3rl-bugpin, or a `rehearsal` tool to rehearse)")
    if not usable_slots(policy, palette, load, ink_id):
        want = f" of {ink_id}" if ink_id else ""
        raise InkSupplyError(
            f"{tool_id!r} ({policy.mode}) has no usable cap{want} in "
            f"{LOAD_RELPATH}: fill one with `scripts/ink.py load <slot> <ink> --ul <n>`")


# --- the charge model and dip planner --------------------------------------------

@dataclass(frozen=True)
class StrokeNeed:
    """What one planned stroke will cost, before it is drawn."""
    contact_mm: float
    contact_s: float
    ink_id: str | None = None


@dataclass(frozen=True)
class DipPlan:
    before_stroke: int     # index into the stroke list; len(strokes) never happens
    slot_id: str
    reason: str
    charge_before_ul: float
    charge_after_ul: float
    ink_id: str | None
    cap_fill_ul: float = 0.0   # what the cap holds as this dip begins (real: drains dip by dip)
    why_slot: str = ""         # select_slot's reason


@dataclass
class Charge:
    """Mutable ink on the tool. One per tool per session."""
    ul: float
    capacity_ul: float
    ink_id: str | None = None

    def debit(self, ul: float) -> float:
        """Take ink off the tool; returns what was actually available."""
        taken = min(self.ul, max(0.0, ul))
        self.ul -= taken
        return taken

    def credit(self, ul: float, ink_id: str | None = None) -> float:
        room = max(0.0, self.capacity_ul - self.ul)
        added = min(room, max(0.0, ul))
        self.ul += added
        if ink_id is not None:
            self.ink_id = ink_id
        return added


# Which cap size an ink wants, best first. Small caps are narrow enough that
# the robot's needle sometimes misses them (operator, 2026-08-28), so they are
# the last resort for every viscosity, even a liner that needs little volume.
# Opaque inks are poured for fills and prefer large first; lining, colour and
# unknown viscosities prefer medium first.
CAP_SIZE_PREFERENCE: dict[str | None, tuple[str, ...]] = {
    "lining": ("medium", "large", "small"),
    "color": ("medium", "large", "small"),
    "opaque": ("large", "medium", "small"),
    None: ("medium", "large", "small"),
}


def _size_preference(viscosity: str | None) -> tuple[str, ...]:
    return CAP_SIZE_PREFERENCE.get(viscosity, CAP_SIZE_PREFERENCE[None])


def _size_rank(size_id: str, pref: tuple[str, ...]) -> int:
    return pref.index(size_id) if size_id in pref else len(pref)


@dataclass(frozen=True)
class SlotChoice:
    slot_id: str
    reason: str


def select_slot(policy: InkPolicy, palette: dict[str, PaletteSlot], load: dict[str, SlotLoad],
                ink_id: str | None, inks: dict[str, Ink] | None = None,
                fills: dict[str, float] | None = None,
                need_ul: float | None = None) -> SlotChoice | None:
    """Which cap to dip in, and why. The rules, in order:

    1. only usable caps: this ink, above ``min_fill_frac`` (``usable_slots``);
       ``fills`` is a planner's running view after the dips it already placed,
       so a cap drained mid-plan stops being offered;
    2. rehearsal: the first usable cap — the choreography is the point;
    3. a cap that can cover ``need_ul`` (the rest of the session) beats one
       that cannot, so a session does not hop caps mid-way if one will do;
    4. the ink's preferred cap size (CAP_SIZE_PREFERENCE by viscosity);
    5. the fullest.
    """
    fills = fills or {}
    current = {s: replace(sl, fill_ul=fills.get(s, sl.fill_ul)) for s, sl in load.items()}
    cands = usable_slots(policy, palette, current, ink_id)
    if not cands:
        return None
    if policy.mode == "rehearsal":
        return SlotChoice(cands[0].slot_id, "rehearsal: first usable cap")
    target_ink_id = cands[0].ink_id if ink_id is None else ink_id
    ink = (inks or {}).get(target_ink_id) if target_ink_id else None
    viscosity = ink.viscosity if ink is not None else None
    pref = _size_preference(viscosity)
    reasons = []
    pool = cands
    if need_ul is not None:
        enough = [c for c in pool if c.fill_ul >= need_ul]
        if enough:
            pool = enough
            reasons.append(f"covers the remaining {need_ul:.1f} uL")
        else:
            reasons.append(f"no cap covers the remaining {need_ul:.1f} uL")
    # Keep the historical sort order when a saved fill is NaN.
    best = sorted(pool, key=lambda c: (_size_rank(palette[c.slot_id].size.size_id, pref), -c.fill_ul))[0]
    size = palette[best.slot_id].size.size_id
    reasons.append(f"{viscosity or 'ink'} prefers {pref[0]}; took {size}")
    same = [c for c in pool if palette[c.slot_id].size.size_id == size]
    if len(same) > 1:
        reasons.append(f"fullest of {len(same)} {size} caps")
    return SlotChoice(best.slot_id, "; ".join(reasons))


# --- what a planned program will cost ---------------------------------------------------

def need_from_polylines(polylines_m, policy: InkPolicy, speed_m_s: float,
                        settle_s: float = 0.2) -> float:
    """Microlitres a planned program spends: every stroke's length in contact
    and its time on the surface (the draw plus the settle before the lift),
    through the same stroke_ul the ledger uses. ``polylines_m`` is a list of
    strokes, each a list of [x, y] canvas points in metres — the shape
    run_meta's ``strokes_canvas_m`` / ``path_canvas_m`` and a language
    program's strokes already have."""
    total = 0.0
    for pts in polylines_m:
        length = 0.0
        for a, b in zip(pts, pts[1:], strict=False):
            length += math.dist(a[:2], b[:2])
        total += policy.stroke_ul(length * 1000.0, length / max(speed_m_s, 1e-6) + settle_s)
    return total


def program_polylines(doc) -> list:
    """Pull stroke polylines out of the JSON shapes a program comes in: a bare
    list of polylines; a run_meta.json (every episode's strokes); a single
    episode entry; or a language program dict with ``strokes``."""
    if isinstance(doc, list):
        if doc and isinstance(doc[0], dict):
            out = []
            for ep in doc:
                out += program_polylines(ep)
            return out
        if doc and doc[0] and isinstance(doc[0][0], (int, float)):
            return [doc]  # one polyline
        return doc
    if isinstance(doc, dict):
        if "episodes" in doc:
            return program_polylines(doc["episodes"])
        for key in ("strokes_canvas_m", "strokes", "polylines"):
            if key in doc:
                return program_polylines(doc[key])
        if "path_canvas_m" in doc:
            return [doc["path_canvas_m"]]
    return []


# --- mise en place: what a human sets up before a session ---------------------------

@dataclass(frozen=True)
class Prep:
    kind: str       # fill | refill | dump | cartridge | bottle | weigh | ok | info
    text: str
    slot_id: str | None = None
    ink_id: str | None = None
    ul: float | None = None


def _open_bottle(inventory: dict, ink_id: str) -> str | None:
    """A bottle of this ink to pour from: the first opened one that still holds
    some, else the first bottle. An empty opened bottle is not taken while a
    later opened one still has ink."""
    best = None
    for bid, b in (inventory.get("bottles") or {}).items():
        if b.get("ink") != ink_id or b.get("retired"):
            continue
        if b.get("opened") and (b.get("remaining_ml") or 0) > 0:
            return bid
        best = best or bid
    return best


def _cartridge_prep(inventory: dict, tool_id: str) -> Prep:
    """The fresh cartridge to fit: the first unretired box that fits the tool."""
    for cid, c in (inventory.get("cartridges") or {}).items():
        if c.get("fits") == tool_id and not c.get("retired"):
            n = c.get("count")
            if n is None:
                return Prep("cartridge", f"count the {c.get('needle_code')} box {cid} (never counted)")
            if n <= 0:
                return Prep("cartridge", f"{cid} is empty — no fresh {c.get('needle_code')} to fit")
            return Prep("cartridge", f"fit a fresh {c.get('needle_code')} from {cid} ({n} left)")
    return Prep("cartridge", f"no cartridge box in inventory fits {tool_id}")


def _ink_preps(ink_id: str, need: float, policy: InkPolicy, palette: dict[str, PaletteSlot],
               load: dict[str, SlotLoad], ink: Ink, inventory: dict, taken: set[str]) -> list[Prep]:
    """Refills and fills that load ``need`` uL of one ink, claiming the caps they use in ``taken``."""
    out: list[Prep] = []
    pref = _size_preference(ink.viscosity)
    have = 0.0
    for s, sl in load.items():
        if sl.ink_id != ink_id:
            continue
        usable = _usable_ul(palette[s])
        if sl.fill_ul >= policy.min_fill_frac * usable:
            have += sl.fill_ul
        else:
            top = usable - sl.fill_ul
            out.append(Prep("refill", f"top up {s} with {ink_id}: {top:.0f} uL (below the floor)",
                            slot_id=s, ink_id=ink_id, ul=top))
            have += usable
        taken.add(s)
    # the uptake per dip is the unit the caps are spent in; ask for a
    # little more than the need so the last dip is not refused
    want = need * 1.15 + policy.uptake_ul
    while have < want:
        dry = [s for s, sl in load.items() if sl.dry and s not in taken]
        if not dry:
            out.append(Prep("info", f"{ink_id}: {want - have:.0f} uL short and no dry cap left to fill"))
            break
        s = min(dry, key=lambda slot_id: _size_rank(palette[slot_id].size.size_id, pref))
        usable = _usable_ul(palette[s])
        ul = min(usable, max(want - have, policy.min_fill_frac * usable + policy.uptake_ul * 2))
        bottle = _open_bottle(inventory, ink_id)
        src = f" from {bottle}" if bottle else " — no bottle of it in inventory.yaml"
        out.append(Prep("fill", f"fill {s} ({palette[s].size.size_id}) with {ink_id}: {ul:.0f} uL{src}",
                        slot_id=s, ink_id=ink_id, ul=ul))
        have += ul
        taken.add(s)
    if have >= want and not out:
        out.append(Prep("ok", f"{ink_id}: {have:.0f} uL loaded covers {need:.0f} uL", ink_id=ink_id))
    return out


def mise_en_place(policy: InkPolicy, palette: dict[str, PaletteSlot], load: dict[str, SlotLoad],
                  inks: dict[str, Ink], inventory: dict, needs: dict[str, float],
                  tool_id: str = "tool") -> list[Prep]:
    """The checklist for a session that will spend ``needs`` (ink_id -> uL).

    Pure: reads state, proposes actions, changes nothing. Fills are proposed
    on dry caps of the ink's preferred size, largest need first; a cap below
    the floor with the right ink is a refill; caps holding inks the session
    does not need are pointed out, not dumped."""
    out: list[Prep] = []
    if policy.mode == "none":
        return [Prep("ok", f"{tool_id} carries no ink — nothing to pour")]
    if policy.mode == "rehearsal":
        out.append(Prep("info", f"{tool_id} rehearses: leave every cap DRY (water and ink are messy)"))
        wet = [s for s, sl in load.items() if not sl.dry]
        for s in wet:
            out.append(Prep("dump", f"{s} holds {load[s].ink_id}; dump it or the rehearsal dips into pigment",
                            slot_id=s, ink_id=load[s].ink_id))
        return out

    out.append(_cartridge_prep(inventory, tool_id))
    taken: set[str] = set()
    for ink_id, need in sorted(needs.items(), key=lambda kv: -kv[1]):
        if ink_id not in inks:
            out.append(Prep("info", f"{ink_id} is not in config/inks.yaml"))
            continue
        out += _ink_preps(ink_id, need, policy, palette, load, inks[ink_id], inventory, taken)
    for s, sl in load.items():
        if not sl.dry and sl.ink_id not in needs:
            out.append(Prep("info", f"{s} holds {sl.ink_id}, which this session does not use",
                            slot_id=s, ink_id=sl.ink_id))
    out.append(Prep("weigh", "weigh each filled cap: `ink.py weigh <slot> <g> --when before`"))
    return out


def _dip_reason(index: int, need: StrokeNeed, stroke_cost: float, charge: Charge) -> str | None:
    if index == 0 and charge.ul <= 0:
        return "session_start"
    if need.ink_id is not None and charge.ink_id is not None and need.ink_id != charge.ink_id:
        return "color_change"
    if stroke_cost > charge.ul:
        return "low_charge"
    return None


def plan_dips(strokes: list[StrokeNeed], policy: InkPolicy, palette: dict[str, PaletteSlot],
              load: dict[str, SlotLoad],
              initial_charge_ul: float = 0.0, initial_ink: str | None = None,
              tool_id: str = "tool", inks: dict[str, Ink] | None = None) -> list[DipPlan]:
    """Where dips go and why. Pure: touches nothing.

    A stroke that costs more than a full charge gets one dip before it and is
    drawn on what it has — a mid-stroke dip is a different stroke, which the
    planner that made the stroke list should have produced.
    """
    if not policy.dips or not strokes:
        return []
    charge = Charge(ul=min(initial_charge_ul, policy.charge_capacity_ul),
                    capacity_ul=policy.charge_capacity_ul, ink_id=initial_ink)
    fills = {s: load[s].fill_ul for s in load}
    plans: list[DipPlan] = []
    for i, need in enumerate(strokes):
        want = need.ink_id
        cost = policy.stroke_ul(need.contact_mm, need.contact_s)
        reason = _dip_reason(i, need, cost, charge)
        if reason is not None:
            remaining = sum(policy.stroke_ul(n.contact_mm, n.contact_s) for n in strokes[i:])
            choice = select_slot(policy, palette, load, want, inks, fills, need_ul=remaining)
            if choice is None:
                raise InkSupplyError(
                    f"stroke {i} needs {want or 'ink'} and {tool_id!r} has no usable cap for it")
            slot_id = choice.slot_id
            before = charge.ul
            if reason == "color_change":
                charge.ul = 0.0  # a colour change starts from a wiped needle
                before = 0.0
            fill_before = fills[slot_id]
            taken = charge.credit(policy.uptake_ul, load[slot_id].ink_id or want)
            if policy.touches_stock:
                fills[slot_id] = max(0.0, fills[slot_id] - taken)
            plans.append(DipPlan(i, slot_id, reason, before, charge.ul, charge.ink_id,
                                 cap_fill_ul=fill_before, why_slot=choice.reason))
        charge.debit(cost)
    return plans


def dip_plunge_m(policy: InkPolicy, slot: PaletteSlot, fill_ul: float) -> float:
    """How far below the cap RIM the tip goes: the ink surface plus dip_depth_m,
    never past the floor. A dry cap (rehearsal) plunges to dip_depth_m below the
    rim, which is the same choreography without the pigment."""
    surface = slot.size.surface_depth_m(fill_ul) if fill_ul > 0 else 0.0
    return min(slot.size.depth_m, surface + policy.dip_depth_m)


# --- where the caps are ----------------------------------------------------------------


def palette_layout_from_urdf(repo: Path | str = REPO,
                             revision: str | None = None) -> dict[str, tuple[float, float, float]]:
    """Cap support-floor offsets in metres from the fitted (or named) palette's URDF.
    Use palette_rim_layout for dipping; these are not seated cap rims.
    """
    import xml.etree.ElementTree as ET

    relpath = palette_geometry(repo, revision)["urdf"]
    root = ET.parse(Path(repo) / relpath).getroot()
    if root.find("link[@name='palette_root']") is None:
        raise ValueError(f"{relpath}: no palette_root link")
    out = {}
    for joint in root.findall("joint"):
        child = joint.find("child")
        parent = joint.find("parent")
        if child is None or parent is None:
            continue
        name = child.get("link", "")
        if not name.startswith("inkcap_") or parent.get("link") != "palette_root":
            continue
        origin = joint.find("origin")
        raw_xyz = origin.get("xyz") if origin is not None else None
        xyz = [float(v) for v in (raw_xyz or "0 0 0").split()]
        out[name] = (xyz[0], xyz[1], xyz[2])
    return out   # empty on a palette with no caps


def palette_geometry(repo: Path | str = REPO, revision: str | None = None) -> dict:
    """The fitted (or named) palette's entry in config/palette_geometry.json, with its `revision`; measurement fields
    must never be inferred from CAD."""
    revision = revision or palette_fit.fitted(repo)
    return {"revision": revision, **palette_fit.registry(repo)["palettes"][revision]}


def palette_rim_layout(repo: Path | str = REPO, revision: str | None = None) -> dict:
    """CAD XY plus the rim Z of each cap in the palette_root frame (the fitted palette's, or `revision`'s).

    Rim Z is the pocket floor plus the cap's OUTER height — the outside is what
    rests in the pocket, so using the bore depth would sit every rim a wall
    thickness low. An explicit entry in palette_geometry.json's rim_z_m
    overrides the computed value for that cap.
    """
    layout = palette_layout_from_urdf(repo, revision)
    geometry = palette_geometry(repo, revision)
    rims = geometry.get("rim_z_m", {})
    slots = load_palette(repo, revision)
    out = {}
    for name, (x, y, floor) in layout.items():
        z = rims.get(name, floor + slots[name].size.height_m + slots[name].size.seat_m)
        if not math.isfinite(float(z)) or not floor < float(z) < floor + 0.05:
            raise ValueError(f"{name}: invalid rim height {z}")
        out[name] = (x, y, float(z))
    return out


# --- the ledger ---------------------------------------------------------------------

def ledger_path() -> Path:
    override = os.environ.get("TATBOT_INK_LEDGER")
    if override:
        return Path(override).expanduser()
    root = os.environ.get("TATBOT_LOG_ROOT")
    if not root:
        try:
            import tatbot_runlog  # scripts/lib sibling
            root = str(tatbot_runlog.log_root())
        except Exception:
            root = "~/tatbot-logs"
    return Path(root).expanduser() / "ink" / "ledger.jsonl"


def remote_ledger_dir(path: Path | None = None) -> Path:
    """Copies of OTHER nodes' ledgers (``ink.py sync``), one file per node,
    read alongside the local one. Sessions dip on the ROS node while the
    console runs elsewhere; without this the shared truth was only the committed
    palette_load.yaml after a by-hand reconcile."""
    return (path or ledger_path()).parent / "remote"


def append_event(kind: str, mode: str, path: Path | None = None,
                 mirror: Path | None = None, **fields) -> dict:
    """Append one event. Every event carries an ``id`` so the same event read
    from a synced copy and the local file is counted once. ``mirror`` is a
    second file to write the same line to — a run directory's ``ink.jsonl``,
    so the run carries its own ink story next to its flight log."""
    if mode not in ("real", "rehearsal", "sim"):
        raise ValueError(f"ledger mode {mode!r} must be real|rehearsal|sim")
    ev = {"id": uuid.uuid4().hex, "utc": utc_stamp(), "node": _node(), "kind": kind, "mode": mode,
          **fields}
    path = path or ledger_path()
    line = json.dumps(ev, sort_keys=True) + "\n"
    for target in (path, mirror):
        if target is None:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a") as f:
            f.write(line)
    return ev


def _read_lines(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def read_events(path: Path | None = None, since: str | None = None,
                mode: str | None = None, include_remote: bool = True) -> list[dict]:
    """The ledger, oldest first: the local file plus every synced remote copy,
    de-duplicated by event ``id`` (events older than ids fall back to their
    whole line)."""
    path = path or ledger_path()
    files = [path] if path.is_file() else []
    if include_remote:
        rdir = remote_ledger_dir(path)
        if rdir.is_dir():
            files += sorted(rdir.glob("*.jsonl"))
    seen: set[str] = set()
    out = []
    for f in files:
        for ev in _read_lines(f):
            key = ev.get("id") or json.dumps(ev, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            if since and ev.get("utc", "") < since:
                continue
            if mode and ev.get("mode") != mode:
                continue
            out.append(ev)
    out.sort(key=lambda e: e.get("utc", ""))
    return out


@dataclass
class Replay:
    """What the REAL events say happened to caps and stock. Rehearsal and sim
    events are counted but never applied."""
    cap_fill_ul: dict[str, float] = field(default_factory=dict)
    cap_ink: dict[str, str | None] = field(default_factory=dict)
    bottle_used_ul: dict[str, float] = field(default_factory=dict)
    cartridge_used: dict[str, int] = field(default_factory=dict)
    caps_used: dict[str, int] = field(default_factory=dict)
    stroke_ul: float = 0.0
    contact_mm: float = 0.0
    contact_s: float = 0.0
    dips: int = 0
    ignored: dict[str, int] = field(default_factory=dict)
    weighs: list[dict] = field(default_factory=list)


def _apply_cap_fill(r: Replay, ev: dict) -> None:
    slot = ev["slot"]
    previous_ul = r.cap_fill_ul.get(slot, 0.0)
    ul = float(ev.get("ul", 0))
    r.cap_fill_ul[slot] = previous_ul + ul
    r.cap_ink[slot] = ev.get("ink_id")
    bottle = ev.get("bottle")
    if isinstance(bottle, str):
        r.bottle_used_ul[bottle] = r.bottle_used_ul.get(bottle, 0.0) + ul
    if cap_stock := ev.get("cap_stock"):
        r.caps_used[cap_stock] = r.caps_used.get(cap_stock, 0) + 1


def _apply_real_event(r: Replay, ev: dict) -> None:
    kind = ev.get("kind")
    if kind == "cap.fill":
        _apply_cap_fill(r, ev)
    elif kind == "cap.dump":
        r.cap_fill_ul[ev["slot"]] = 0.0
        r.cap_ink[ev["slot"]] = None
    elif kind == "dip":
        slot = ev["slot"]
        r.cap_fill_ul[slot] = max(0.0, r.cap_fill_ul.get(slot, 0.0) - float(ev.get("uptake_ul", 0)))
        r.dips += 1
    elif kind == "stroke":
        r.stroke_ul += float(ev.get("ul", 0))
        r.contact_mm += float(ev.get("contact_mm", 0))
        r.contact_s += float(ev.get("contact_s", 0))
    elif kind == "cartridge.fit":
        cid = ev["cartridge_id"]
        r.cartridge_used[cid] = r.cartridge_used.get(cid, 0) + int(ev.get("n", 1))
    elif kind == "weigh":
        r.weighs.append(ev)


def replay(events: list[dict]) -> Replay:
    r = Replay()
    for ev in events:
        mode = ev.get("mode")
        if not isinstance(mode, str) or mode != "real":
            if isinstance(mode, str):
                r.ignored[mode] = r.ignored.get(mode, 0) + 1
            continue
        _apply_real_event(r, ev)
    return r


# --- writers for the two script-owned files ------------------------------------------

def _yaml_scalar(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v) if isinstance(v, float) else str(v)
    s = str(v)
    if (s and not s[0].isdigit() and all(c.isalnum() or c in "_-." for c in s)
            and _tool_spec.parse_yaml_scalar(s) == s):
        return s
    return json.dumps(s)


def _emit(d: dict, indent: int = 0) -> list[str]:
    pad = "  " * indent
    out = []
    for k, v in d.items():
        if isinstance(v, dict):
            out.append(f"{pad}{k}:")
            out.extend(_emit(v, indent + 1))
        elif isinstance(v, (list, tuple)):
            out.append(f"{pad}{k}: {json.dumps(list(v))}")
        else:
            out.append(f"{pad}{k}: {_yaml_scalar(v)}")
    return out


def _preserve_header(path: Path) -> str:
    """The leading comment block of a file we are about to rewrite."""
    if not path.is_file():
        return ""
    head = []
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            head.append(line)
        else:
            break
    return "\n".join(head).rstrip("\n") + "\n\n" if head else ""


def _existing_note(path: Path) -> str | None:
    try:
        return parse_simple_yaml(path.read_text()).get("note")
    except Exception:
        return None


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_palette_load(load: dict[str, SlotLoad], repo: Path | str = REPO,
                       note: str | None = None) -> Path:
    path = Path(repo) / LOAD_RELPATH
    kept = _other_palettes_load(path, repo, set(load))
    body = {
        "schema_version": SCHEMA_VERSION,
        "utc": utc_stamp(),
        "note": note if note is not None else _existing_note(path),
        "slots": kept | {
            s.slot_id: {
                "ink": s.ink_id or NO_INK,
                "fill_ul": round(s.fill_ul, 1),
                "bottle": s.bottle,
                "utc": s.utc,
                "cap_present": s.cap_present,
                "level_lower_bound_m": s.level_lower_bound_m,
                "fill_known": s.fill_known,
            } for s in load.values()
        },
    }
    _write_atomic(path, _preserve_header(path) + "\n".join(_emit(body)) + "\n")
    return path


def _other_palettes_load(path: Path, repo: Path | str, written: set[str]) -> dict:
    """The recorded contents of caps on palettes not fitted now, which a write of the fitted one's keeps."""
    if not path.is_file():
        return {}
    others = other_palettes_slots(repo) - written
    return {slot: d for slot, d in (_read(LOAD_RELPATH, repo).get("slots") or {}).items() if slot in others}


def write_inventory(inv: dict, repo: Path | str = REPO) -> Path:
    path = Path(repo) / INVENTORY_RELPATH
    body = {"schema_version": SCHEMA_VERSION, "utc": utc_stamp()}
    for section in ("bottles", "cartridges", "caps"):
        body[section] = inv.get(section) or {}
    _write_atomic(path, _preserve_header(path) + "\n".join(_emit(body)) + "\n")
    return path

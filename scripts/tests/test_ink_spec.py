"""Pin the ink registry and the charge model.

    uvx --with pytest --with numpy pytest -q scripts/tests/test_ink_spec.py

Tools without ink are refused for tasks that need it; an explicit rehearsal policy uses dry caps with
the same plan a real needle would make on full ones; the planner's dips are
exactly what the charge arithmetic predicts; the ledger replays
deterministically and rehearsal/sim events never move real stock; the two
script-owned YAML files survive a write/read round-trip through the strict
parser.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]

import ink_spec  # noqa: E402
import tool_spec  # noqa: E402


@pytest.fixture
def palette():
    return ink_spec.load_palette(REPO)


@pytest.fixture
def dry(palette):
    return {s: ink_spec.SlotLoad(s, None) for s in palette}


@pytest.fixture
def full(palette):
    return {s: ink_spec.SlotLoad(s, "nighthawk_black", palette[s].size.capacity_ul * 0.7) for s in palette}


def pol(tool_id):
    return ink_spec.policy_for(tool_spec.load_tool(tool_id, REPO))


def dry_tool():
    return ink_spec.policy_for(SimpleNamespace(tool_id="probe", raw={"ink": {"mode": "none"}}))


def rehearsal():
    # Rehearsal behavior is a test policy, independent of the fitted cartridge.
    return replace(pol("lutin-3rl-bugpin"), mode="rehearsal")


def refill(tmp_path):
    """A self-inking cartridge (ink.mode cartridge), which no shipped datasheet declares."""
    (tmp_path / "config/tools").mkdir(parents=True, exist_ok=True)
    (tmp_path / "config/tools/refill.yaml").write_text(
        "schema_version: 2\ntool_id: refill\nkind: rotary_pen\n"
        'display_name: "Refill"\nprompt_phrase: "x"\n'
        "profile: [[-0.04, 0.010], [0.01, 0.010], [0.05, 0.001]]\n"
        "ink:\n  mode: cartridge\n")
    return tool_spec.load_tool("refill", tmp_path)


# --- registries ------------------------------------------------------------------

def test_registries_load_and_agree(palette):
    inks = ink_spec.load_inks(REPO)
    load = ink_spec.load_palette_load(REPO, palette)
    assert set(load) == set(palette)
    assert "nighthawk_black" in inks and inks["true_blue"].rgb == (0, 0, 255)
    # every URDF inkcap frame is a slot, and every slot is a frame of the URDF it stands on: the palette's, or the
    # rinse holder's for the one cup off the palette
    urdf = {"palette": (REPO / "urdf" / "palette.urdf").read_text(), "rinse": (REPO / "urdf" / "rinse.urdf").read_text()}
    for slot_id, slot in palette.items():
        assert f'<link name="{slot_id}"' in urdf[slot.station], slot_id
    assert [slot_id for slot_id, slot in palette.items() if slot.station == "rinse"] == ["rinse_cup"]
    assert urdf["palette"].count('<link name="inkcap_') == len(palette) - 1


def test_cap_geometry_is_self_consistent(palette):
    large = palette["inkcap_large_1"].size
    assert large.surface_depth_m(0) == pytest.approx(large.depth_m)
    assert large.surface_depth_m(large.capacity_ul) == pytest.approx(0.0, abs=1e-6)
    assert 0 < large.surface_depth_m(large.capacity_ul / 2) < large.depth_m


def test_palette_layout_from_urdf():
    layout = ink_spec.palette_layout_from_urdf(REPO)
    assert len(layout) == 17
    for slot_id, xyz in layout.items():
        assert slot_id.startswith("inkcap_")
        assert len(xyz) == 3
        assert all(isinstance(v, float) for v in xyz)
    # merged palette v9: the large caps' column front to rear, the last small cap at the rear of the fourth column
    assert layout["inkcap_large_1"] == pytest.approx((-0.007, -0.132, -0.007))
    assert layout["inkcap_large_3"] == pytest.approx((-0.007, -0.076, -0.007))
    assert layout["inkcap_small_10"] == pytest.approx((0.052, -0.072, -0.004))


def test_palette_urdf_error_handling(tmp_path):
    # test palette_layout_from_urdf with no inkcap joints
    urdf_dir = tmp_path / "urdf"
    urdf_dir.mkdir()
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "palette_geometry.json").write_text('{"urdf": "urdf/palette.urdf"}')
    (urdf_dir / "palette.urdf").write_text("<robot name=\"test\"><link name=\"root\"/></robot>")
    with pytest.raises(ValueError, match=r"no inkcap_\* joints"):
        ink_spec.palette_layout_from_urdf(tmp_path)


def test_three_tools_three_modes(tmp_path):
    assert pol("lutin-3rl-bugpin").mode == "real"
    cartridge = ink_spec.policy_for(refill(tmp_path))
    assert cartridge.mode == "cartridge"
    assert not cartridge.dips
    assert cartridge.charge_capacity_ul == 0
    assert dry_tool().mode == "none"
    assert not dry_tool().dips
    # rehearsal mirrors real so it plans the same dips
    r, b = pol("lutin-3rl-bugpin"), rehearsal()
    assert (r.uptake_ul, r.deposit_ul_per_mm, r.bleed_ul_per_s) == (b.uptake_ul, b.deposit_ul_per_mm, b.bleed_ul_per_s)


def test_bad_policy_refused():
    class Fake:
        tool_id = "fake"
        raw = {"ink": {"mode": "real", "charge_capacity_ul": 1.0, "uptake_ul": 2.0, "dip_depth_m": 0.003}}
    with pytest.raises(ValueError, match="uptake_ul exceeds"):
        ink_spec.policy_for(Fake())
    Fake.raw = {"ink": {"mode": "wet"}}
    with pytest.raises(ValueError, match="ink.mode"):
        ink_spec.policy_for(Fake())


# --- supply validation ---------------------------------------------------------------

def test_dry_tool_refused_for_ink_tasks(palette, full):
    with pytest.raises(ink_spec.InkSupplyError, match="ink.mode none"):
        ink_spec.require_supply(dry_tool(), palette, full, needs_ink=True)
    ink_spec.require_supply(dry_tool(), palette, full, needs_ink=False)


def test_real_refuses_dry_and_low_caps(palette, dry, full):
    real = pol("lutin-3rl-bugpin")
    with pytest.raises(ink_spec.InkSupplyError, match="no usable cap"):
        ink_spec.require_supply(real, palette, dry, needs_ink=True)
    ink_spec.require_supply(real, palette, full, needs_ink=True)
    low = {s: ink_spec.SlotLoad(s, "nighthawk_black", 1.0) for s in palette}  # 1 uL: below min_fill_frac
    with pytest.raises(ink_spec.InkSupplyError):
        ink_spec.require_supply(real, palette, low, needs_ink=True)
    # wrong colour is no supply either
    with pytest.raises(ink_spec.InkSupplyError, match="of true_blue"):
        ink_spec.require_supply(real, palette, full, needs_ink=True, ink_id="true_blue")


def test_rehearsal_accepts_dry_caps(palette, dry):
    ink_spec.require_supply(rehearsal(), palette, dry, needs_ink=True)
    assert [s.slot_id for s in ink_spec.usable_slots(rehearsal(), palette, dry)] == list(palette)


# --- charge model and planner ------------------------------------------------------------

def test_stroke_cost_counts_time_on_skin():
    p = pol("lutin-3rl-bugpin")
    moving = p.stroke_ul(100.0, 10.0)
    parked = p.stroke_ul(0.0, 10.0)
    assert parked > 0, "a parked needle still bleeds"
    assert moving == pytest.approx(100 * p.deposit_ul_per_mm + 10 * p.bleed_ul_per_s)


def test_planner_matches_the_arithmetic(palette, full):
    p = pol("lutin-3rl-bugpin")
    per = p.stroke_ul(60.0, 5.0)
    strokes = [ink_spec.StrokeNeed(60.0, 5.0)] * 20
    plans = ink_spec.plan_dips(strokes, p, palette, full)
    assert plans[0].before_stroke == 0 and plans[0].reason == "session_start"
    # after a dip the needle holds uptake_ul; it lasts floor(uptake/per) strokes
    # before the next stroke's need exceeds what is left
    stride = int(p.uptake_ul // per) if per > 0 else len(strokes)
    expect = [0]
    while expect[-1] + stride < len(strokes):
        expect.append(expect[-1] + stride)
    assert [d.before_stroke for d in plans] == expect
    assert all(d.reason == "low_charge" for d in plans[1:])
    assert all(d.charge_after_ul <= p.charge_capacity_ul for d in plans)


def test_colour_change_forces_a_dip(palette):
    p = pol("lutin-3rl-bugpin")
    load = {s: ink_spec.SlotLoad(s, None) for s in palette}
    load["inkcap_large_1"] = ink_spec.SlotLoad("inkcap_large_1", "nighthawk_black", 1000.0)
    load["inkcap_medium_1"] = ink_spec.SlotLoad("inkcap_medium_1", "true_blue", 500.0)
    strokes = [ink_spec.StrokeNeed(5, 0.5, "nighthawk_black"), ink_spec.StrokeNeed(5, 0.5, "true_blue"),
               ink_spec.StrokeNeed(5, 0.5, "true_blue")]
    plans = ink_spec.plan_dips(strokes, p, palette, load)
    assert [(d.before_stroke, d.reason, d.slot_id) for d in plans] == [
        (0, "session_start", "inkcap_large_1"),
        (1, "color_change", "inkcap_medium_1"),
    ]
    assert plans[1].charge_before_ul == 0.0, "a colour change starts from a wiped needle"


def test_none_never_dips_and_rehearsal_equals_real(palette, dry, full):
    strokes = [ink_spec.StrokeNeed(40, 4)] * 12
    assert ink_spec.plan_dips(strokes, dry_tool(), palette, full) == []
    real = ink_spec.plan_dips(strokes, pol("lutin-3rl-bugpin"), palette, full)
    reh = ink_spec.plan_dips(strokes, rehearsal(), palette, dry)
    assert [(d.before_stroke, d.reason) for d in real] == [(d.before_stroke, d.reason) for d in reh]


def test_real_planner_drains_the_cap(palette):
    p = pol("lutin-3rl-bugpin")
    load = {s: ink_spec.SlotLoad(s, None) for s in palette}
    # a small cap sitting 1.5 dips above the min_fill_frac floor: the first
    # dip fits, the second lands on the floor, the third has no usable cap
    size = palette["inkcap_small_1"].size
    floor = p.min_fill_frac * size.capacity_ul * size.usable_frac
    load["inkcap_small_1"] = ink_spec.SlotLoad("inkcap_small_1", "nighthawk_black", floor + 1.5 * p.uptake_ul)
    strokes = [ink_spec.StrokeNeed(1000, 100)] * 3
    with pytest.raises(ink_spec.InkSupplyError, match="stroke 2"):
        ink_spec.plan_dips(strokes, p, palette, load)


def test_dip_depth_follows_fill(palette):
    p = pol("lutin-3rl-bugpin")
    slot = palette["inkcap_large_1"]
    assert ink_spec.dip_plunge_m(p, slot, 0.0) == pytest.approx(p.dip_depth_m)
    half = ink_spec.dip_plunge_m(p, slot, slot.size.capacity_ul / 2)
    assert half > ink_spec.dip_plunge_m(p, slot, slot.size.capacity_ul * 0.7)
    assert ink_spec.dip_plunge_m(p, slot, 1.0) <= slot.size.depth_m


# --- ledger -------------------------------------------------------------------------------

def test_ledger_replay_ignores_rehearsal_and_sim(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ink_spec.append_event("cap.fill", "real", path=path, slot="inkcap_large_1", ink_id="nighthawk_black", ul=500, bottle="b1")
    ink_spec.append_event("dip", "real", path=path, slot="inkcap_large_1", uptake_ul=1.5)
    ink_spec.append_event("dip", "rehearsal", path=path, slot="inkcap_large_1", uptake_ul=1.5)
    ink_spec.append_event("dip", "sim", path=path, slot="inkcap_large_1", uptake_ul=1.5)
    ink_spec.append_event("stroke", "real", path=path, contact_mm=30, contact_s=3, ul=0.15)
    ink_spec.append_event("stroke", "rehearsal", path=path, contact_mm=30, contact_s=3, ul=0.15)
    r = ink_spec.replay(ink_spec.read_events(path))
    assert r.cap_fill_ul["inkcap_large_1"] == pytest.approx(498.5)
    assert r.dips == 1 and r.stroke_ul == pytest.approx(0.15)
    assert r.bottle_used_ul["b1"] == 500
    assert r.ignored == {"rehearsal": 2, "sim": 1}
    with pytest.raises(ValueError):
        ink_spec.append_event("dip", "wet", path=path)
    # every line is one JSON object with the common keys
    for line in path.read_text().splitlines():
        ev = json.loads(line)
        assert {"utc", "node", "kind", "mode"} <= set(ev)


def test_replay_reports_invalid_fill_slot_before_invalid_volume():
    event = {"mode": "real", "kind": "cap.fill", "slot": [], "ul": "bad"}
    with pytest.raises(TypeError, match="unhashable"):
        ink_spec.replay([event])


# --- script-owned files round-trip ------------------------------------------------------

def _copy_repo_configs(tmp_path):
    (tmp_path / "config" / "tools").mkdir(parents=True)
    for rel in (ink_spec.INKS_RELPATH, ink_spec.PALETTE_RELPATH, ink_spec.LOAD_RELPATH, ink_spec.INVENTORY_RELPATH):
        shutil.copy(REPO / rel, tmp_path / rel)
    shutil.copy(REPO/'config/arms.json', tmp_path/'config/arms.json')
    return tmp_path


def test_palette_load_round_trip(tmp_path, palette):
    repo = _copy_repo_configs(tmp_path)
    load = ink_spec.load_palette_load(repo, palette)
    load["inkcap_large_1"] = ink_spec.SlotLoad("inkcap_large_1", "nighthawk_black", 1200.0, "kuro_sumi_black_01", "2026-08-28T00:00:00Z")
    ink_spec.write_palette_load(load, repo, note="test")
    back = ink_spec.load_palette_load(repo, palette)
    assert back["inkcap_large_1"] == load["inkcap_large_1"]
    assert back["inkcap_small_2"].dry
    text = (repo / ink_spec.LOAD_RELPATH).read_text()
    assert text.startswith("# palette_load.yaml"), "header comment preserved"
    assert "note: test" in text


def test_inventory_round_trip(tmp_path):
    repo = _copy_repo_configs(tmp_path)
    inv = ink_spec.load_inventory(repo)
    inv["cartridges"]["quelle_1003rl_box01"]["count"] = 37
    inv["bottles"]["kuro_sumi_black_01"]["remaining_ml"] = 300.5
    ink_spec.write_inventory(inv, repo)
    back = ink_spec.load_inventory(repo)
    assert back["cartridges"]["quelle_1003rl_box01"]["count"] == 37
    assert back["bottles"]["kuro_sumi_black_01"]["remaining_ml"] == 300.5
    assert back["cartridges"]["quelle_1003rl_box01"]["opened"] == "2025-02-25", "dates stay strings"
    assert back["caps"] == inv["caps"]


# --- cap selection and mise en place -----------------------------------------------------

def test_select_slot_prefers_the_inks_cap_size_and_says_why(palette):
    real = pol("lutin-3rl-bugpin")
    inks = ink_spec.load_inks(REPO)
    load = {s: ink_spec.SlotLoad(s, "nighthawk_black", 200.0) for s in palette}
    load["inkcap_large_1"] = ink_spec.SlotLoad("inkcap_large_1", "nighthawk_black", 1500.0)
    c = ink_spec.select_slot(real, palette, load, "nighthawk_black", inks)
    assert palette[c.slot_id].size.size_id == "medium", c   # small caps are narrow; the needle misses
    assert "lining prefers medium" in c.reason
    # a session need larger than any small cap holds moves it to a cap that covers it
    c = ink_spec.select_slot(real, palette, load, "nighthawk_black", inks, need_ul=900.0)
    assert c.slot_id == "inkcap_large_1" and "covers the remaining 900.0" in c.reason
    # colour ink prefers medium
    load2 = {s: ink_spec.SlotLoad(s, "true_blue", 200.0) for s in palette}
    c = ink_spec.select_slot(real, palette, load2, "true_blue", inks)
    assert palette[c.slot_id].size.size_id == "medium"
    # rehearsal: first usable cap, no ink reasoning
    c = ink_spec.select_slot(rehearsal(), palette,
                             {s: ink_spec.SlotLoad(s, None) for s in palette}, None, inks)
    assert c.reason.startswith("rehearsal")


def test_select_slot_preserves_order_with_an_unordered_fill(palette, dry):
    # A quoted "nan" in a saved load can reach the planner as a float.
    slots = ["inkcap_large_1", "inkcap_large_2", "inkcap_large_3"]
    for slot, fill in zip(slots, [600.0, float("nan"), 900.0], strict=True):
        dry[slot] = ink_spec.SlotLoad(slot, "nighthawk_black", fill)
    choice = ink_spec.select_slot(pol("lutin-3rl-bugpin"), palette, dry, None)
    assert choice.slot_id == slots[0]


def test_mise_en_place_fills_dry_caps_and_flags_stock(palette):
    real = pol("lutin-3rl-bugpin")
    inks = ink_spec.load_inks(REPO)
    inv = ink_spec.load_inventory(REPO)
    dry = {s: ink_spec.SlotLoad(s, None) for s in palette}
    items = ink_spec.mise_en_place(real, palette, dry, inks, inv, {"nighthawk_black": 300.0},
                                   tool_id="lutin-3rl-bugpin")
    kinds = [i.kind for i in items]
    assert "fill" in kinds and "cartridge" in kinds and kinds[-1] == "weigh"
    fills = [i for i in items if i.kind == "fill"]
    assert all(i.ink_id == "nighthawk_black" and "nighthawk_black_01" in i.text for i in fills)
    assert sum(i.ul for i in fills) >= 300.0 * 1.15
    # a cap below the floor is a refill, not a new fill; an unused ink is noted
    low = dict(dry)
    low["inkcap_small_1"] = ink_spec.SlotLoad("inkcap_small_1", "nighthawk_black", 5.0)
    low["inkcap_large_1"] = ink_spec.SlotLoad("inkcap_large_1", "true_blue", 900.0)
    items = ink_spec.mise_en_place(real, palette, low, inks, inv, {"nighthawk_black": 100.0},
                                   tool_id="lutin-3rl-bugpin")
    assert any(i.kind == "refill" and i.slot_id == "inkcap_small_1" for i in items)
    assert any(i.kind == "info" and i.slot_id == "inkcap_large_1" for i in items)
    # rehearsal wants dry caps; a wet one is a dump
    items = ink_spec.mise_en_place(rehearsal(), palette, low, inks, inv, {},
                                   tool_id="lutin-3rl-bugpin")
    assert any(i.kind == "dump" for i in items)
    assert ink_spec.mise_en_place(dry_tool(), palette, dry, inks, inv, {})[0].kind == "ok"


def test_need_from_a_program_matches_the_stroke_arithmetic():
    p = pol("lutin-3rl-bugpin")
    square = [[0, 0], [0.04, 0], [0.04, 0.04], [0, 0.04], [0, 0]]   # 160 mm
    need = ink_spec.need_from_polylines([square], p, 0.03, settle_s=0.2)
    assert need == pytest.approx(p.stroke_ul(160.0, 0.16 / 0.03 + 0.2))
    # every shape a program comes in
    run_meta = {"episodes": [{"strokes_canvas_m": [square]}, {"path_canvas_m": square}]}
    assert ink_spec.program_polylines(run_meta) == [square, square]
    assert ink_spec.program_polylines({"strokes": [square]}) == [square]
    assert ink_spec.program_polylines([square]) == [square]
    assert ink_spec.program_polylines(square) == [square]


def test_dip_plan_carries_the_draining_cap_fill(palette):
    p = pol("lutin-3rl-bugpin")
    load = {s: ink_spec.SlotLoad(s, None) for s in palette}
    load["inkcap_medium_1"] = ink_spec.SlotLoad("inkcap_medium_1", "nighthawk_black", 400.0)
    plans = ink_spec.plan_dips([ink_spec.StrokeNeed(400, 40)] * 4, p, palette, load)
    assert len(plans) >= 2 and plans[0].cap_fill_ul == 400.0
    assert plans[1].cap_fill_ul == pytest.approx(400.0 - p.uptake_ul)
    assert plans[0].why_slot


# --- 2026-08-29: synced ledgers --------------------------------------------

def test_synced_ledgers_are_read_once(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setenv("TATBOT_INK_LEDGER", str(ledger))
    a = ink_spec.append_event("dip", "rehearsal", slot="inkcap_medium_1")
    b = ink_spec.append_event("dip", "rehearsal", slot="inkcap_medium_2")
    assert a["id"] != b["id"]
    remote = ink_spec.remote_ledger_dir()
    remote.mkdir()
    # nodea's copy holds one of ours (synced back) and one of its own
    (remote / "nodea.jsonl").write_text(
        json.dumps(a, sort_keys=True) + "\n" +
        json.dumps({**b, "id": "ffff", "node": "nodea", "utc": "2026-01-01T00:00:00Z"}, sort_keys=True) + "\n")
    evs = ink_spec.read_events()
    assert [e["id"] for e in evs] == ["ffff", a["id"], b["id"]], "deduped by id, oldest first"
    assert len(ink_spec.read_events(include_remote=False)) == 2


# --- scripts/ink.py coverage -------------------------------------------------------------

import ink  # noqa: E402


@pytest.fixture
def ink_repo(tmp_path, monkeypatch):
    """Isolated REPO fixture for ink.py testing."""
    (tmp_path / "config" / "tools").mkdir(parents=True)
    for rel in (ink_spec.INKS_RELPATH, ink_spec.PALETTE_RELPATH, ink_spec.LOAD_RELPATH, ink_spec.INVENTORY_RELPATH):
        shutil.copy(REPO / rel, tmp_path / rel)
    shutil.copy(REPO / 'config/arms.json', tmp_path / 'config/arms.json')
    if (REPO / "config" / "workspace.yaml").exists():
        shutil.copy(REPO / "config" / "workspace.yaml", tmp_path / "config" / "workspace.yaml")
    for f in (REPO / "config" / "tools").glob("*.yaml"):
        shutil.copy(f, tmp_path / "config" / "tools" / f.name)

    monkeypatch.setattr(ink, "REPO", tmp_path)
    monkeypatch.setenv("TATBOT_INK_LEDGER", str(tmp_path / "ledger.jsonl"))
    return tmp_path


def test_ink_cmd_mise_strokes_mm_alone_is_refused(ink_repo):
    """Without --ink or --need there is nothing to attribute the volume to."""
    assert ink.main([
        "mise-en-place", "--ee-tool", "lutin-3rl-bugpin", "--strokes-mm", "100"
    ]) == 2


@pytest.mark.parametrize("note", ['Café "lot #4" on shelf A\\B', "null", "-2.5", "NaN"])
def test_bottle_note_survives_inventory_edits(ink_repo, note):
    assert ink.main(["bottle", "add", "sample", "--ink", "nighthawk_black", "--ml", "30",
                     "--note", note]) == 0
    assert ink.main(["bottle", "open", "sample"]) == 0
    assert ink_spec.load_inventory(ink_repo)["bottles"]["sample"]["note"] == note


@pytest.mark.parametrize("ml", ["nan", "1e999", "-30"])
def test_invalid_bottle_volume_leaves_inventory_and_ledger_intact(ink_repo, ml):
    inventory = ink_repo / ink_spec.INVENTORY_RELPATH
    before = inventory.read_bytes()
    assert ink.main(["bottle", "add", "sample", "--ink", "nighthawk_black", "--ml", ml]) == 2
    assert inventory.read_bytes() == before
    assert ink_spec.read_events() == []


def test_volume_top_up_preserves_cap_declared_by_level_alone(ink_repo):
    path = ink_repo / ink_spec.LOAD_RELPATH
    path.write_text("schema_version: 1\nslots:\n  inkcap_medium_1:\n"
                    "    ink: nighthawk_black\n    cap_present: true\n    level_lower_bound_m: 0.006\n")
    before = path.read_bytes()
    assert ink.main(["load", "inkcap_medium_1", "nighthawk_black", "--ul", "100"]) == 2
    assert path.read_bytes() == before
    assert ink_spec.read_events() == []


@pytest.mark.parametrize("top_up", ["200", "nan"])
def test_ink_load_refuses_invalid_top_up_without_recording_it(ink_repo, top_up):
    load = ["load", "inkcap_medium_1", "nighthawk_black", "--ul"]
    assert ink.main(["dump", "inkcap_medium_1"]) == 0
    assert ink.main([*load, "400"]) == 0
    assert ink.main([*load, "100"]) == 0
    palette_path = ink_repo / ink_spec.LOAD_RELPATH
    before = palette_path.read_bytes()
    events = ink_spec.read_events()

    assert ink.main([*load, top_up]) == 2
    assert palette_path.read_bytes() == before
    assert ink_spec.read_events() == events


def test_ink_sync_names_each_copy_after_its_node():
    nmap = {"arm": {"ssh": "u@198.51.100.7", "ssh_lan": "u@203.0.113.7", "lan": "203.0.113.7"}}
    assert ink.sync_source(nmap, "arm") == ("u@198.51.100.7", "arm")
    assert ink.sync_source(nmap, "u@203.0.113.7") == ("u@203.0.113.7", "arm")
    assert ink.sync_source(nmap, "v@198.51.100.7") == ("v@198.51.100.7", "arm")
    # Two addresses sharing a first octet no longer share (and overwrite) one copy.
    assert ink.sync_source(nmap, "u@192.0.2.10") == ("u@192.0.2.10", "192.0.2.10")
    assert ink.sync_source(nmap, "u@192.0.2.20") == ("u@192.0.2.20", "192.0.2.20")
    assert ink.sync_source({}, "u@box.example.org") == ("u@box.example.org", "box")


@pytest.mark.parametrize(("payload", "status"), [("", 1), ('{"id":', 0), ("null", 0)])
def test_ink_sync_preserves_previous_ledger_on_failed_or_unreadable_copy(ink_repo, monkeypatch, payload, status):
    remote = ink_spec.remote_ledger_dir()
    remote.mkdir()
    previous = remote / "first.jsonl"
    previous.write_text('{"id":"previous"}\n')

    def copy(argv, **kwargs):
        first = argv[-2].startswith("first:")
        Path(argv[-1]).write_text(payload if first else '{"id":"next"}\n')
        return subprocess.CompletedProcess(argv, status if first else 0, "", "")

    monkeypatch.setattr(subprocess, "run", copy)
    assert ink.main(["sync", "first", "second"]) == 1
    assert previous.read_text() == '{"id":"previous"}\n'
    assert {e["id"] for e in ink_spec.read_events()} == {"previous", "next"}


def test_ink_arg_parsing_validation():
    assert ink.main(["bottle", "add", "b1"]) == 2  # missing --ink and --ml
    assert ink.main(["cartridge", "add", "c1"]) == 2  # missing args


def test_ink_plan_uses_draining_cap_fill_and_viscosity_preference(ink_repo, capsys):
    """`ink.py plan` must honour ink viscosity cap preference and report deeper plunges as the cap drains."""
    palette = ink_spec.load_palette(ink_repo)
    load = {s: ink_spec.SlotLoad(s, None) for s in palette}
    load["inkcap_medium_1"] = ink_spec.SlotLoad("inkcap_medium_1", "snow_white", 400.0)
    load["inkcap_large_1"] = ink_spec.SlotLoad("inkcap_large_1", "snow_white", 400.0)
    ink_spec.write_palette_load(load, ink_repo)

    assert ink.main(["plan", "--ee-tool", "lutin-3rl-bugpin", "--strokes", "400,20,snow_white"]) == 0
    out = capsys.readouterr().out
    assert "inkcap_large_1" in out

    load = {s: ink_spec.SlotLoad(s, None) for s in palette}
    load["inkcap_small_1"] = ink_spec.SlotLoad("inkcap_small_1", "nighthawk_black", 200.0)
    ink_spec.write_palette_load(load, ink_repo)
    strokes = ["400,20,nighthawk_black"] * 12
    assert ink.main(["plan", "--ee-tool", "lutin-3rl-bugpin", "--strokes", *strokes]) == 0
    plunges = [float(line.split("plunge ")[1].split(" mm")[0])
               for line in capsys.readouterr().out.splitlines() if "plunge " in line]
    assert len(plunges) >= 2 and plunges[-1] > plunges[0]


def test_ink_mise_accumulates_strokes_mm_and_refuses_unattributed_strokes_mm(ink_repo, capsys):
    """--strokes-mm must require --ink even when --need is present, and add to --need rather than overwrite it."""
    assert ink.main(["mise-en-place", "--ee-tool", "lutin-3rl-bugpin",
                     "--need", "nighthawk_black=100", "--strokes-mm", "1000"]) == 2
    capsys.readouterr()

    assert ink.main(["mise-en-place", "--ee-tool", "lutin-3rl-bugpin",
                     "--need", "nighthawk_black=100", "--ink", "nighthawk_black", "--strokes-mm", "1000"]) == 0
    header = capsys.readouterr().out.splitlines()[0]
    assert "nighthawk_black 104 uL" in header


def test_ink_cartridge_count_requires_explicit_n(ink_repo):
    """Omitting <n> in `cartridge count <id>` must fail rather than silently overwriting the shelf count to 1."""
    assert ink.main(["cartridge", "add", "box1", "--spec", "3RL", "--needle-code", "1003RL", "--count", "10"]) == 0
    assert ink.main(["cartridge", "count", "box1"]) == 2
    assert ink_spec.load_inventory(ink_repo)["cartridges"]["box1"]["count"] == 10


def test_load_different_ink_into_drained_cap_clears_previous_bottle(ink_repo):
    """Loading a new ink into a cap drained to 0 uL must not inherit the previous ink's bottle."""
    palette = ink_spec.load_palette(ink_repo)
    load = ink_spec.load_palette_load(ink_repo, palette)
    load["inkcap_medium_1"] = ink_spec.SlotLoad("inkcap_medium_1", "kuro_sumi_black", 0.0, "kuro_sumi_black_01")
    ink_spec.write_palette_load(load, ink_repo)

    assert ink.main(["load", "inkcap_medium_1", "true_blue", "--ul", "300"]) == 0
    updated = ink_spec.load_palette_load(ink_repo, palette)["inkcap_medium_1"]
    assert updated.ink_id == "true_blue"
    assert updated.fill_ul == pytest.approx(300.0)
    assert updated.bottle is None

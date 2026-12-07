"""python/tatbot_lab: studies, trials, cells on a dense tag print, test patterns and plans compiled into programs.

The print here is the silicone tile's real layout (stencil_tile.places) written as a generated print's tile.json and
tracking.json; the compile is tatbot_ink's own, against the repo's tool datasheets and palette."""
import json
from pathlib import Path

import numpy as np
import pytest
import stencil_tile
import yaml
from tatbot_contracts import lab
from tatbot_lab import patterns, plan, propose, space, store, tile

PATTERN = "stencil-" + "ab" * 32


def _print(directory, layout="silicone", pattern=PATTERN):
    """A generated print's records for `layout`: its markers where stencil_tile.build puts them."""
    spec = stencil_tile.LAYOUTS[layout]
    marks = stencil_tile.places(spec)
    cell, pitch = spec["cell_mm"], spec["pitch_mm"]
    tw, th = spec["tile_mm"]
    ox, oy = (tw - ((spec["cols"] - 1) * pitch + 6 * cell)) / 2, (th - ((spec["rows"] - 1) * pitch + 6 * cell)) / 2
    markers = [{"id": k, "role": role, "row": r, "col": c, "side_mm": side,
                "corners_mm": [[ox + x, oy + y], [ox + x + side, oy + y], [ox + x + side, oy + y + side],
                               [ox + x, oy + y + side]]}
               for k, (role, r, c, x, y, side) in enumerate(marks)]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "tile.json").write_text(json.dumps({"layout": layout, "tile_mm": [tw, th], "pitch_mm": pitch,
                                                     "markers": markers}))
    (directory / "tracking.json").write_text(json.dumps({"pattern_id": pattern, "page_mm": [tw, th],
                                                         "clear_center_uv": [0, 0, 1, 1]}))
    return directory


@pytest.fixture()
def lab_root(tmp_path, monkeypatch):
    monkeypatch.setenv("TATBOT_LAB_ROOT", str(tmp_path / "lab"))
    return tmp_path / "lab"


@pytest.fixture()
def study(tmp_path, lab_root):
    record = {"schema": lab.STUDY, "id": "card", "created": "2026-11-08T00:00:00Z", "question": "What does it lay?",
              "arm": "xarm", "stencil": {"pattern_id": PATTERN, "layout": "silicone", "tile_mm": [111.0, 157.5]},
              "cell_mm": 16.0, "constants": {"battery_v": 6.0, "machine_hz": 51.0, "stroke_mm": 4.0},
              "cartridges": ["lutin-3rl-bugpin"], "inks": ["true_black", "bright_red"],
              "palette": {"true_black": "inkcap_large_2", "bright_red": "inkcap_medium_1", "water": "inkcap_large_1"},
              "techniques": list(space.TECHNIQUES), "bounds": {"trim_mm": [-2.5, -1.0], "speed_mm_s": [2.5, 6.0]}}
    store.create(record)
    return record


def test_status_json_is_one_document_for_empty_and_populated_labs(study, tmp_path, monkeypatch, capsys):
    from tatbot_lab import cli

    assert cli.main(["status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == [
        {"study": study["id"], "question": study["question"], "trials": {}, "sheets": {}, "plans": []}
    ]
    monkeypatch.setenv("TATBOT_LAB_ROOT", str(tmp_path / "empty"))
    assert cli.main(["status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []


def _catalog():
    return yaml.safe_load((Path(__file__).resolve().parents[2] / "config/inks.yaml").read_text())


def _proposal(technique="line", ink="true_black", **settings):
    return {"technique": technique, "cartridge": "lutin-3rl-bugpin", "inks": [ink],
            "settings": {"trim_mm": -2.0, "speed_mm_s": 4.0, **settings}}


def test_a_study_names_a_cap_for_every_ink_and_rinses_in_the_rinse_cup(study):
    with pytest.raises(ValueError, match="a cap for every ink"):
        lab.study({**study, "id": "other", "palette": {"true_black": "inkcap_large_2"}})
    # water is not the study's to place; one written before the rinse cup still names a cap for it
    inks_only = {ink: cap for ink, cap in study["palette"].items() if ink != "water"}
    assert lab.study({**study, "id": "other", "palette": inks_only})["palette"] == inks_only
    with pytest.raises(ValueError, match="two liquids in one cap"):
        lab.study({**study, "palette": {**study["palette"], "bright_red": "inkcap_large_2"}})


def test_a_trial_stays_inside_its_study(study):
    with pytest.raises(ValueError, match="outside the study's bounds"):
        propose.add(study, [_proposal(trim_mm=-3.0)])
    with pytest.raises(ValueError, match="holds pitch_mm fixed"):
        propose.add(study, [_proposal(pitch_mm=1.0)])
    with pytest.raises(ValueError, match="not the study's"):
        propose.add(study, [_proposal(ink="golden_yellow")])
    assert store.trials("card") == {}   # nothing of a refused batch is written


def test_depth_and_speed_are_never_defaulted():
    with pytest.raises(ValueError, match="never defaulted"):
        space.resolve("line", {"trim_mm": -2.0})
    with pytest.raises(ValueError, match="does not use deposition"):
        space.resolve("line", {"trim_mm": -2.0, "speed_mm_s": 4.0, "deposition": 0.5})
    assert space.resolve("whip", {"trim_mm": -2.0, "speed_mm_s": 4.0})["deposition"] == 0.0


def test_one_cell_sits_on_each_grid_marker_and_costs_only_it(tmp_path):
    p = tile.load(_print(tmp_path / "print"))
    cells = tile.cells(p, 16.0)
    grid = [i for i, role in p.roles.items() if role == "marker"]
    assert len(cells) == len(grid) == 19
    for cell in cells:
        assert tile.covered(p, cell.box_mm) == [int(cell.id[1:])]
    with pytest.raises(ValueError, match="overlaps its neighbours"):
        tile.cells(p, 23.0)


def test_the_fill_order_starts_at_the_edge_and_spreads(tmp_path):
    p = tile.load(_print(tmp_path / "print"))
    cells = tile.cells(p, 16.0)
    order = tile.fill_order(cells)
    centres = np.array([c.centre for c in order])
    assert np.linalg.norm(centres[0]) == pytest.approx(max(np.linalg.norm(c.centre) for c in cells))
    # the first four drawn are farther apart than any four neighbours
    first = centres[:4]
    gaps = [np.linalg.norm(a - b) for i, a in enumerate(first) for b in first[i + 1:]]
    assert min(gaps) > 2 * p.pitch_mm
    assert [c.id for c in tile.fill_order(cells, {order[0].id})] == [c.id for c in order[1:]]


def test_patterns_fit_their_cell_or_are_refused():
    box = (-8.0, -8.0, 8.0, 8.0)
    line = patterns.place("line", {"trim_mm": -2, "speed_mm_s": 4, "passes": 2}, box)
    assert len(line) == 10 and all(dep is None for _, dep in line)
    np.testing.assert_allclose(line[0][0], line[1][0])   # a pass repeats its stroke in place
    whip = patterns.place("whip", {"trim_mm": -2, "speed_mm_s": 4, "deposition": 0.2}, box)
    assert whip[0][1][0] == 1.0 and whip[0][1][-1] == pytest.approx(0.2)
    carry = patterns.place("carry", {"trim_mm": -2, "speed_mm_s": 4}, box)
    assert carry[0][0][0, 0] < carry[0][0][-1, 0] and carry[1][0][0, 0] > carry[1][0][-1, 0]   # serpentine
    with pytest.raises(ValueError, match="more than"):
        patterns.place("line", {"trim_mm": -2, "speed_mm_s": 4, "length_mm": 20.0}, box)


def test_the_card_fills_one_silicone_sheet_in_few_runs(study):
    records = propose.add_card(study, "lutin-3rl-bugpin", ["true_black", "bright_red"])
    assert len(records) == 19
    assert len({space.run_key(r) for r in records}) == 6
    repeats = [r for r in records if r.get("repeat_of")]
    assert len(repeats) == 2
    by_id = {r["id"]: r for r in records}
    for r in repeats:
        original = by_id[r["repeat_of"]]
        assert original["settings"] == r["settings"] and original["inks"] == r["inks"]


def test_a_plan_draws_light_to_dark_one_cell_a_trial(tmp_path, study):
    p = tile.load(_print(tmp_path / "print"))
    propose.add_card(study, "lutin-3rl-bugpin", ["true_black", "bright_red"])
    result = plan.plan(study, store.trials("card"), p, "sheet-a", _catalog())
    runs = result["runs"]
    assert [r["trim_mm"] for r in runs] == sorted((r["trim_mm"] for r in runs), reverse=True)   # shallow first
    assert all(r["inks"] in (["bright_red", "true_black"], ["true_black"]) for r in runs)      # black last
    assert sum(len(r["cells"]) for r in runs) == 19 and not result["unplaced"]
    trials = store.trials("card")
    assert {t["status"] for t in trials.values()} == {"planned"}
    run_dir = store.plans_dir("card") / result["plan"] / "run-01"
    cells = lab.cells(json.loads((run_dir / "cells.json").read_text()))
    program = json.loads((run_dir / "program" / "program.json").read_text())
    # every trial is its own resource, starting on a fresh dip; inks lightest first
    changes = [op["resource_id"] for op in program["ops"] if op["op"] == "tool_change"]
    assert changes == runs[0]["trials"]
    inks = {r["id"]: r["ink_id"] for r in program["resources"]}
    assert list(dict.fromkeys(inks[c] for c in changes)) == runs[0]["inks"]
    assert all(c["dips_mm"][0] == 0.0 for c in cells["cells"])
    strokes = np.vstack([np.array(op["points_m"])[:, :2] * 1000 for op in program["ops"] if op["op"] == "stroke"])
    boxes = np.array([c["box_mm"] for c in cells["cells"]])
    inside = [((boxes[:, 0] <= x) & (x <= boxes[:, 2]) & (boxes[:, 1] <= y) & (y <= boxes[:, 3])).any()
              for x, y in strokes]
    assert all(inside)   # every point the program draws lies in a cell of this run


def test_a_trial_dips_at_its_own_cadence_or_the_datasheets(tmp_path, study, lab_root):
    """Two 168 mm carry cells in red: one at the cadence the 3RL's datasheet gives red, one at its own 400 mm, a
    single dip; its resource carries its own dwell and depth in the cap too."""
    record = {**study, "id": "dips", "bounds": {**study["bounds"], "mm_per_dip": [40.0, 400.0],
                                                "dip_dwell_s": [0.5, 4.0], "dip_above_ink_mm": [0.0, 3.0]}}
    store.create(record)
    p = tile.load(_print(tmp_path / "print"))
    propose.add(record, [_proposal("carry", ink="bright_red"),
                         _proposal("carry", ink="bright_red", mm_per_dip=400.0, dip_dwell_s=2.0, dip_above_ink_mm=1.5)])
    result = plan.plan(record, store.trials("dips"), p, "sheet-a", _catalog())
    run_dir = store.plans_dir("dips") / result["plan"] / "run-01"
    cells = {c["trial"]: c for c in json.loads((run_dir / "cells.json").read_text())["cells"]}
    tool = yaml.safe_load((Path(__file__).resolve().parents[2] / "config/tools/lutin-3rl-bugpin.yaml").read_text())
    per_dip = tool["dip"]["mm_per_dip_by_ink"].get("bright_red", tool["dip"]["mm_per_dip"])
    assert cells["t0001"]["dips_mm"] == pytest.approx(list(np.arange(0.0, 14 * 12.0, per_dip)), abs=0.01)
    assert cells["t0002"]["dips_mm"] == [0.0]
    program = json.loads((run_dir / "program" / "program.json").read_text())
    dips = {r["id"]: r["dip"] for r in program["resources"]}
    assert dips["t0001"]["mm_per_dip"] == per_dip and dips["t0001"]["dwell_s"] == tool["dip"]["dwell_s"]
    assert (dips["t0002"]["mm_per_dip"], dips["t0002"]["dwell_s"], dips["t0002"]["above_ink_m"]) == (400.0, 2.0,
                                                                                                    0.0015)
    assert not {"drain_s", "drain_above_rim_m"} & (set(dips["t0001"]) | set(dips["t0002"]))


def test_a_trial_drains_its_dips_over_the_cap(tmp_path, study, lab_root):
    """The drain is a resource setting: one cell at the datasheet's dip, which does not drain, one holding 1.5 s
    over the rim at the datasheet's height, one at its own height."""
    record = {**study, "id": "drain", "bounds": {**study["bounds"], "dip_drain_s": [0.0, 3.0],
                                                 "dip_drain_above_rim_mm": [1.0, 5.0]}}
    store.create(record)
    propose.add(record, [_proposal("line", ink="bright_red"), _proposal("line", ink="bright_red", dip_drain_s=1.5),
                         _proposal("line", ink="bright_red", dip_drain_s=3.0, dip_drain_above_rim_mm=5.0)])
    result = plan.plan(record, store.trials("drain"), tile.load(_print(tmp_path / "print")), "sheet-a", _catalog())
    program = json.loads((store.plans_dir("drain") / result["plan"] / "run-01/program/program.json").read_text())
    dips = {r["id"]: r["dip"] for r in program["resources"]}
    assert "drain_s" not in dips["t0001"]
    assert (dips["t0002"]["drain_s"], dips["t0002"]["drain_above_rim_m"]) == (1.5, 0.003)
    assert (dips["t0003"]["drain_s"], dips["t0003"]["drain_above_rim_m"]) == (3.0, 0.005)
    assert program["stats"]["time_estimate"]["components_s"]["drain"] == 4.5


def test_the_cards_carry_cells_dip_once_when_the_study_bounds_the_cadence(study, lab_root):
    record = {**study, "id": "once", "bounds": {**study["bounds"], "mm_per_dip": [40.0, 400.0]}}
    store.create(record)
    records = propose.add_card(record, "lutin-3rl-bugpin", ["true_black", "bright_red"])
    assert {r["settings"].get("mm_per_dip") for r in records if r["technique"] == "carry"} == {400.0}
    assert all("mm_per_dip" not in r["settings"] for r in records if r["technique"] != "carry")


def test_the_dip_card_is_one_run_of_the_mark_the_carry_and_a_ladder_of_each_dip_setting(tmp_path, study, lab_root):
    """The 1007RL's card in red: its datasheet's dip is borrowed, which the lab may still draw with."""
    bounds = {**study["bounds"], "mm_per_dip": [40.0, 300.0], "dip_dwell_s": [0.25, 1.5],
              "dip_above_ink_mm": [0.5, 3.0], "dip_drain_s": [0.0, 3.0]}
    record = {**study, "id": "dip-7rl", "cartridges": ["lutin-7rl"], "bounds": bounds}
    store.create(record)
    records = propose.add_dip_card(record, "lutin-7rl", "bright_red")
    assert [r["technique"] for r in records] == ["line", "line", "carry"] + ["line"] * 8
    assert {(r["settings"]["trim_mm"], r["settings"]["speed_mm_s"]) for r in records} == {(-2.0, 4.25)}
    assert records[1]["repeat_of"] == records[0]["id"] and set(records[0]["settings"]) == {"trim_mm", "speed_mm_s"}
    assert records[2]["settings"]["mm_per_dip"] == 300.0

    def ladder(name):
        return [r["settings"][name] for r in records if name in r["settings"]]
    assert ladder("dip_dwell_s") == [0.25, 0.875, 1.5] and ladder("dip_above_ink_mm") == [0.5, 1.75, 3.0]
    assert ladder("dip_drain_s") == [1.5, 3.0]   # no drain is the first two cells' dip
    result = plan.plan(record, store.trials("dip-7rl"), tile.load(_print(tmp_path / "print")), "sheet-a", _catalog())
    assert len(result["runs"]) == 1 and not result["unplaced"]
    run_dir = store.plans_dir("dip-7rl") / result["plan"] / "run-01"
    program = json.loads((run_dir / "program" / "program.json").read_text())
    assert {r["dip_card"] for r in program["resources"]} == {"borrowed"}
    cells = json.loads((run_dir / "cells.json").read_text())["cells"]
    assert all(c["dips_mm"] == [0.0] for c in cells)   # every cell on one fresh dip, the carry too
    with pytest.raises(ValueError, match="bound mm_per_dip or any of"):
        propose.dip_card(study, "lutin-3rl-bugpin", "true_black")


def test_a_sheet_once_spent_sends_trials_to_the_next(tmp_path, study):
    p = tile.load(_print(tmp_path / "print"))
    propose.add_card(study, "lutin-3rl-bugpin", ["true_black", "bright_red"])
    plan.plan(study, store.trials("card"), p, "sheet-a", _catalog())
    propose.add(study, [_proposal()])
    with pytest.raises(ValueError, match="no free cell"):
        plan.plan(study, store.trials("card"), p, "sheet-a", _catalog())
    result = plan.plan(study, store.trials("card"), p, "sheet-b", _catalog())
    assert result["runs"][0]["cells"] == [tile.fill_order(tile.cells(p, 16.0))[0].id]


def test_a_sheet_is_one_skin_whichever_study_drew_on_it(tmp_path, study):
    """A study made for new bounds on the same print starts where the other left the sheet; a dropped trial frees its
    cell; another print's study shares nothing."""
    p = tile.load(_print(tmp_path / "print"))
    propose.add(study, [_proposal(), _proposal(trim_mm=-1.5)])
    first = plan.plan(study, store.trials("card"), p, "sheet-a", _catalog())
    taken = {c for r in first["runs"] for c in r["cells"]}
    deep = {**study, "id": "deep", "bounds": {"trim_mm": [-4.0, -1.75], "speed_mm_s": [2.5, 6.0]}}
    store.create(deep)
    propose.add(deep, [_proposal(trim_mm=-3.0)])
    second = plan.plan(deep, store.trials("deep"), p, "sheet-a", _catalog())
    assert not taken & {c for r in second["runs"] for c in r["cells"]}
    dropped = [dict(t, status="dropped") for t in store.trials("card").values()]
    store.append("card", dropped)
    assert plan.spent(deep, store.trials("deep"), "sheet-a") == {c for r in second["runs"] for c in r["cells"]}
    store.create({**study, "id": "other-print", "stencil": {**study["stencil"], "pattern_id": "stencil-" + "cd" * 32}})
    assert plan.spent(store.load("other-print"), {}, "sheet-a") == set()


def test_a_plan_that_fails_leaves_nothing(tmp_path, study):
    p = tile.load(_print(tmp_path / "print"))
    propose.add(study, [_proposal(), _proposal(trim_mm=-1.0)])

    def fails(*args):
        raise ValueError("no compile today")
    with pytest.raises(ValueError, match="no compile today"):
        plan.plan(study, store.trials("card"), p, "sheet-a", _catalog(), compile_program=fails)
    assert not list(store.plans_dir("card").iterdir())
    assert {t["status"] for t in store.trials("card").values()} == {"proposed"}


def test_a_plan_refuses_another_print(tmp_path, study):
    p = tile.load(_print(tmp_path / "print", pattern="stencil-" + "cd" * 32))
    propose.add(study, [_proposal()])
    with pytest.raises(ValueError, match="the study's is"):
        plan.plan(study, store.trials("card"), p, "sheet-a", _catalog())


def _planned(tmp_path, study):
    p = tile.load(_print(tmp_path / "print"))
    propose.add(study, [_proposal(), _proposal(ink="bright_red")])
    return plan.plan(study, store.trials("card"), p, "sheet-a", _catalog())


def test_capture_photographs_every_cell_and_after_aims_by_the_before_page(tmp_path, study, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    from tatbot_lab import cli

    result = _planned(tmp_path, study)
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda argv: calls.append(argv) or SimpleNamespace(returncode=0))
    args = SimpleNamespace(study="card", plan=result["plan"], run="run-01", rest_view=False, overhead=True,
                           overhead_only=False, sheet_at=None)
    assert cli.cmd_capture(SimpleNamespace(**vars(args), side="before")) == 0
    before = calls[0]
    assert before[1:3] == ["ros", "views"] and "--hold" in before and "--overhead" in before
    points = next(a for a in before if a.startswith("--points="))[len("--points="):].split(";")
    assert len(points) == 2
    with pytest.raises(ValueError, match="no held before views"):
        cli.cmd_capture(SimpleNamespace(**vars(args), side="after"))
    seen = store.plans_dir("card") / result["plan"] / "run-01" / "views" / "before"
    seen.mkdir(parents=True)
    (seen / "views.json").write_text(json.dumps({"page_run": "20261108T100000Z-ros-aaaa"}))
    assert cli.cmd_capture(SimpleNamespace(**vars(args), side="after")) == 0
    after = calls[-1]
    assert after[after.index("--run") + 1] == "20261108T100000Z-ros-aaaa" and "--hold" not in after
    assert {t["status"] for t in store.trials("card").values()} == {"drawn"}


def test_a_capture_at_a_chosen_sheet_aims_by_the_overhead_and_after_keeps_that_sheet(tmp_path, study, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    from tatbot_lab import cli

    result = _planned(tmp_path, study)
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda argv: calls.append(argv) or SimpleNamespace(returncode=0))
    args = {"study": "card", "plan": result["plan"], "run": "run-01", "rest_view": False, "overhead": True,
            "overhead_only": False}
    assert cli.cmd_capture(SimpleNamespace(**args, side="before", sheet_at="400,-100")) == 0
    pattern = json.loads((store.plans_dir("card") / result["plan"] / "run-01" / "cells.json").read_text())["pattern_id"]
    assert {f"--overhead-pages={pattern}", "--sheet-at=400,-100", "--hover-mm=12", "--seconds=20"} <= set(calls[0])
    assert "--run" not in calls[0]
    seen = store.plans_dir("card") / result["plan"] / "run-01" / "views" / "before"
    seen.mkdir(parents=True)
    (seen / "views.json").write_text(json.dumps({"page_run": None, "sheet_at": "400,-100"}))
    assert cli.cmd_capture(SimpleNamespace(**args, side="after", sheet_at=None)) == 0
    assert "--sheet-at=400,-100" in calls[-1] and "--run" not in calls[-1]


def test_a_rest_view_capture_sends_no_points(tmp_path, study, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    from tatbot_lab import cli

    result = _planned(tmp_path, study)
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda argv: calls.append(argv) or SimpleNamespace(returncode=0))
    assert cli.cmd_capture(SimpleNamespace(study="card", plan=result["plan"], run="run-01", side="after",
                                           rest_view=True, overhead=False, overhead_only=False, sheet_at=None)) == 0
    assert not any(a.startswith("--points") or a in ("--run", "--overhead") for a in calls[0])


def test_an_overhead_only_capture_touches_no_arm_and_a_dry_one_changes_no_trial(tmp_path, study, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    from tatbot_lab import cli

    result = _planned(tmp_path, study)
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda argv: calls.append(argv) or SimpleNamespace(returncode=0))
    assert cli.cmd_capture(SimpleNamespace(study="card", plan=result["plan"], run="run-01", side="dry",
                                           rest_view=False, overhead=True, overhead_only=True, sheet_at=None)) == 0
    assert "--no-wrist" in calls[0] and "--overhead" in calls[0]
    assert not any(a.startswith("--points") or a in ("--run", "--hold") for a in calls[0])
    assert {t["status"] for t in store.trials("card").values()} == {"planned"}


def test_an_overhead_read_takes_the_chosen_sheets_region_unless_given_one(tmp_path):
    from types import SimpleNamespace

    pytest.importorskip("cv2")   # the region projects through tatbot_lab.read, which reads with OpenCV
    from tatbot_lab import cli

    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = [0.1, 0.0, 0.9]
    optics = {"fx": 640.0, "fy": 640.0, "ppx": 640.0, "ppy": 360.0, "width": 1280, "height": 720,
              "distortion_coefficients": [0.0] * 5}
    (tmp_path / "views.json").write_text(json.dumps({"sheet_at": "400,-100", "overhead": {"intrinsics": optics},
                                                     "sheets": [{"world_from_page": pose.tolist()}]}))
    p = SimpleNamespace(tile_mm=(40.0, 62.0))
    roi, how = cli._region(SimpleNamespace(roi=None, instrument="overhead"), tmp_path, p)
    assert how == "sheet" and roi[0] < 640 + 0.1 * 640 / 0.9 < roi[2] and roi[1] < 360 < roi[3]
    assert cli._region(SimpleNamespace(roi=None, instrument="wrist"), tmp_path, p) == (None, None)
    assert cli._region(SimpleNamespace(roi="1,2,3,4", instrument="overhead"), tmp_path, p) == ([1.0, 2.0, 3.0, 4.0],
                                                                                              "given")
    assert cli._region(SimpleNamespace(roi=None, instrument="overhead"), tmp_path / "none", p) == (None, None)


@pytest.mark.parametrize("missing", ["intrinsics", "world_from_page"])
def test_an_overhead_read_cannot_use_the_whole_frame_for_a_selected_sheet(tmp_path, missing):
    from types import SimpleNamespace

    from tatbot_lab import cli

    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = [0.1, 0.0, 0.9]
    sheet = {"world_from_page": pose.tolist()}
    overhead = {"intrinsics": {"fx": 640, "fy": 640, "ppx": 640, "ppy": 360, "width": 1280, "height": 720}}
    if missing == "intrinsics":
        overhead["intrinsics"] = None
    else:
        del sheet["world_from_page"]
    (tmp_path / "views.json").write_text(json.dumps({"sheet_at": "400,-100", "sheets": [sheet], "overhead": overhead}))
    p = SimpleNamespace(tile_mm=(40.0, 62.0))
    with pytest.raises(ValueError, match="--roi"):
        cli._region(SimpleNamespace(roi=None, instrument="overhead"), tmp_path, p)
    assert cli._region(SimpleNamespace(roi="10,20,30,40", instrument="overhead"), tmp_path, p) == (
        [10, 20, 30, 40], "given")


def _planned_run(tmp_path, study):
    result = _planned(tmp_path, study)
    return result, result["runs"][0]


@pytest.mark.parametrize("bad_input", ["unpaired", "corrupt"])
def test_read_refuses_incomplete_frame_pairs_before_recording_a_cell(tmp_path, study, capsys, bad_input):
    cv2 = pytest.importorskip("cv2")
    from tatbot_lab import cli

    directory = _print(tmp_path / "print")
    image, layout = stencil_tile.build("silicone", 0)
    (directory / "tile.json").write_text(json.dumps(layout))
    assert cv2.imwrite(str(directory / "stencil.png"), image)
    propose.add(study, [_proposal()])
    result = plan.plan(study, store.trials("card"), tile.load(directory), "sheet-a", _catalog())
    run_dir = store.plans_dir("card") / result["plan"] / "run-01"
    before, after = (run_dir / "views" / side for side in ("before", "after"))
    image = cv2.resize(image, None, fx=4 / stencil_tile.PPM, fy=4 / stencil_tile.PPM, interpolation=cv2.INTER_AREA)
    for side in (before, after):
        side.mkdir(parents=True)
        assert cv2.imwrite(str(side / "v01-wrist.png"), image)
    (after / "overhead.png").touch()  # only wrist views participate in this read
    if bad_input == "unpaired":
        bad_frame = before / "v02-wrist.png"
        assert cv2.imwrite(str(after / bad_frame.name), image)
    else:
        bad_frame = before / "v01-wrist.png"
        bad_frame.write_bytes(b"truncated PNG")

    args = ["read", "card", "--plan", result["plan"], "--run", "run-01", "--stencil", str(directory)]
    assert cli.main(args) == 2
    assert str(bad_frame) in capsys.readouterr().err
    assert store.trials("card")["t0001"]["status"] == "planned"
    assert not (run_dir / "reads.json").exists()
    assert cv2.imwrite(str(bad_frame), image)
    assert cli.main(args) == 0
    assert store.trials("card")["t0001"]["metrics"]["views"] == (2 if bad_input == "unpaired" else 1)


def test_a_lab_run_photographs_draws_with_its_cartridge_stated_photographs_again_and_reads(tmp_path, study,
                                                                                          monkeypatch):
    from types import SimpleNamespace

    from tatbot_lab import cli

    result, run = _planned_run(tmp_path, study)
    steps = []
    monkeypatch.setattr(cli, "cmd_capture", lambda ns: steps.append(("capture", ns.side, ns.sheet_at)) or 0)
    monkeypatch.setattr(cli, "cmd_read", lambda ns: steps.append(("read", ns.instrument, ns.run_id)) or 0)

    class Draw:
        def __init__(self, argv, **kw):
            steps.append(("draw", argv))
            self.stdout, self.returncode = iter(['{"ok": true, "run_id": "20261109T010000Z-ros-abcd"}\n']), 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr("subprocess.Popen", Draw)
    ns = SimpleNamespace(study="card", plan=result["plan"], run=run["run"], stencil="/print", sheet_at="400,-100",
                         start="before")
    assert cli.cmd_run(ns) == 0
    assert [s[:2] for s in steps] == [("capture", "before"), ("draw", steps[1][1]), ("capture", "after"),
                                      ("read", "wrist"), ("read", "overhead")]
    argv = steps[1][1]
    assert argv[1:3] == ["--ee-tool", "lutin-3rl-bugpin"] and "--hold" not in argv and "--no-inspect" in argv
    assert f"--trim-mm={run['trim_mm']:g}" in argv and "--sheet-at=400,-100" in argv
    assert steps[0][2] == "400,-100" and steps[-1][2] == "20261109T010000Z-ros-abcd"
    record = json.loads((store.plans_dir("card") / result["plan"] / run["run"] / "lab-run.json").read_text())
    assert [record["steps"][s]["exit"] for s in cli.RUN_STEPS] == [0, 0, 0, 0]
    assert record["steps"]["draw"] == {"at": record["steps"]["draw"]["at"], "exit": 0,
                                       "ros_run_id": "20261109T010000Z-ros-abcd"} and "--ends=fly" not in argv
    # the same run with its stroke ends drawn moving: the draw is told, and the run's record keeps it
    assert cli.cmd_run(SimpleNamespace(**{**vars(ns), "start": "draw", "ends": "fly"})) == 0
    assert "--ends=fly" in steps[-4][1]
    record = json.loads((store.plans_dir("card") / result["plan"] / run["run"] / "lab-run.json").read_text())
    assert record["steps"]["draw"]["ends"] == "fly"


def test_a_failed_step_stops_the_run_and_from_resumes_it_with_what_came_before(tmp_path, study, monkeypatch, capsys):
    from types import SimpleNamespace

    from tatbot_lab import cli

    result, run = _planned_run(tmp_path, study)
    after = iter([5, 0])
    steps = []
    monkeypatch.setattr(cli, "cmd_capture", lambda ns: steps.append(ns.side) or (0 if ns.side == "before" else next(after)))
    monkeypatch.setattr(cli, "_draw", lambda summary, sheet_at, ends=None: (steps.append("draw") or 0,
                                                                            {"ros_run_id": "r1"}))
    monkeypatch.setattr(cli, "cmd_read", lambda ns: steps.append(f"read:{ns.run_id}") or 0)
    ns = SimpleNamespace(study="card", plan=result["plan"], run=run["run"], stencil="/print", sheet_at=None,
                         start="before")
    assert cli.cmd_run(ns) == 5 and steps == ["before", "draw", "after"]
    assert "--from after" in capsys.readouterr().out
    steps.clear()
    assert cli.cmd_run(SimpleNamespace(**{**vars(ns), "start": "after"})) == 0
    assert steps == ["after", "read:r1", "read:r1"]   # the draw's run id kept from the first attempt


def test_draw_retry_command_keeps_the_sheet_stroke_ends_and_stencil(tmp_path, study, monkeypatch, capsys):
    import shlex

    from tatbot_lab import cli

    result, run = _planned_run(tmp_path, study)
    attempts = []

    def refused(summary, sheet_at, ends):
        attempts.append((sheet_at, ends))
        return 3, {}

    monkeypatch.setattr(cli, "_draw", refused)
    monkeypatch.setattr(cli, "cmd_capture", lambda ns: pytest.fail("a draw retry must start at draw"))
    stencil = str(tmp_path / "my print")
    args = ["run", "card", "--plan", result["plan"], "--run", run["run"], "--stencil", stencil, "--from", "draw",
            "--sheet-at=-100,400", "--ends=fly"]
    assert cli.main(args) == 3
    retry = shlex.split(capsys.readouterr().out.splitlines()[-1])
    assert retry[:2] == ["tatbot", "lab"]
    assert cli.parser().parse_args(retry[2:]).stencil == stencil
    assert cli.main(retry[2:]) == 3
    assert attempts == [("-100,400", "fly"), ("-100,400", "fly")]


def test_missing_before_views_records_the_failed_after_step(tmp_path, study, monkeypatch, capsys):
    from tatbot_lab import cli

    result, run = _planned_run(tmp_path, study)
    monkeypatch.setattr("subprocess.run", lambda *a, **kw: pytest.fail("missing before views should stop capture"))
    args = ["run", "card", "--plan", result["plan"], "--run", run["run"], "--stencil", "/print", "--from", "after"]
    assert cli.main(args) == 2
    output = capsys.readouterr()
    assert "no held before views" in output.err
    path = store.plans_dir("card") / result["plan"] / run["run"] / "lab-run.json"
    steps = json.loads(path.read_text())["steps"]
    assert set(steps) == {"after"} and steps["after"]["exit"] == 2
    assert "no held before views" in steps["after"]["error"]
    assert "--from after" in output.out


def test_draw_exception_preserves_recorded_draw_and_omits_retry_command(tmp_path, study, monkeypatch, capsys):
    from tatbot_lab import cli

    result, run = _planned_run(tmp_path, study)
    path = store.plans_dir("card") / result["plan"] / run["run"] / "lab-run.json"
    prior = {"plan": result["plan"], "run": run["run"],
             "steps": {"draw": {"at": "2026-11-23T00:00:00Z", "exit": 0, "ros_run_id": "r1", "ends": "fly"}}}
    path.write_text(json.dumps(prior, indent=1) + "\n")

    def boom(summary, sheet_at, ends):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid byte after draw")

    monkeypatch.setattr(cli, "_draw", boom)
    args = ["run", "card", "--plan", result["plan"], "--run", run["run"], "--stencil", "/print", "--from", "draw",
            "--sheet-at=-100,400", "--ends=fly"]
    assert cli.main(args) == 2
    output = capsys.readouterr()
    assert "invalid byte after draw" in output.err
    assert "--from draw" not in output.out
    assert json.loads(path.read_text()) == prior


def test_a_trial_is_judged_by_its_wrist_read_whatever_the_overhead_read_after():
    from tatbot_lab import cli

    wrist, overhead = {"dL_mean": 5.1, "ink_width_mm": [0.4]}, {"dL_mean": 8.1}
    fresh = {"reads": []}
    assert cli._trial_metrics(fresh, "overhead", overhead) == overhead   # nothing better yet
    read = {"reads": [{"instrument": "wrist"}], "metrics": wrist}
    assert cli._trial_metrics(read, "overhead", overhead) == wrist       # lab run reads the overhead second
    assert cli._trial_metrics({"reads": [{"instrument": "overhead"}], "metrics": overhead}, "wrist", wrist) == wrist


def test_a_study_may_bound_the_dose_in_place_of_the_speed(study):
    """Needle pokes per millimetre in a stroke's middle are the machine's rate over the speed: a dose bound is
    stored as the speed bound that gives it, the most pokes the slowest, and every trial's dose reads back."""
    assert space.speed_bounds([10.2, 25.5], 51.0) == [2.0, 5.0]
    assert space.dose_per_mm(study, {"speed_mm_s": 3.5}) == pytest.approx(14.571, abs=1e-3)
    with pytest.raises(ValueError, match="positive"):
        space.speed_bounds([0.0, 20.0], 51.0)
    ladder = [p for p in propose.card(study, "lutin-3rl-bugpin", ["true_black"]) if "speed ladder" in p["hypothesis"]]
    assert ladder and all(f"{51.0 / p['settings']['speed_mm_s']:.1f} pokes/mm" in p["hypothesis"] for p in ladder)


def _drawn(study_id, n, technique, settings, wrist, overhead, *, status="read", day="2026-11-09"):
    """A trial as `tatbot lab run` leaves it: placed, drawn by a ros-draw run, read by the wrist and the overhead."""
    run_id = f"draw-{n}"
    reads = [{"at": f"{day}T23:{n:02d}:00Z", "views": 2, "instrument": "wrist", "side": "after", "run_id": run_id,
              "metrics": wrist},
             {"at": f"{day}T23:{n:02d}:01Z", "views": 1, "instrument": "overhead", "side": "after", "run_id": run_id,
              "metrics": overhead}] if status == "read" else []
    return {"schema": lab.TRIAL, "study": study_id, "id": f"t{n:04d}", "created": f"{day}T22:00:00Z", "status": status,
            "technique": technique, "cartridge": {"type": "lutin-3rl-bugpin"}, "inks": ["true_black"],
            "settings": settings, "hypothesis": f"{technique} at trim {settings['trim_mm']}",
            "placement": {"plan": "p0001", "run": f"run-{n:02d}", "sheet": "f18-a", "cell": f"m{n}"},
            "run": {"program_sha256": "ab" * 32, **({"run_id": run_id} if status == "read" else {})},
            "reads": reads, **({"metrics": wrist} if status == "read" else {})}


@pytest.fixture()
def repo_name(monkeypatch):
    """The record names the repository it runs from by its origin remote; a fresh export has none."""
    from tatbot_lab import record

    monkeypatch.setattr(record, "owner_repo", lambda url=None: "someone/some-repo")


def test_a_study_writes_its_wiki_experiment_as_the_first_lab_day_was_written_by_hand(study, lab_root, repo_name):
    """The 2026-11-09 card (card-3rl-xarm-f18-deep, re-read with today's readers): every number of the hand-written
    record's results table comes back from the ledger, and the record is one the wiki's schema takes as current."""
    from tatbot_lab import record

    deep = {**study, "id": "card-deep", "question": "Where does the 3RL start to mark on the xArm?",
            "bounds": {"trim_mm": [-4.0, -0.75], "speed_mm_s": [2.5, 6.0]}}
    store.create(deep)
    ends = {"starts": 6.8, "stops": 4.3, "turns": 5.7, "middles": 6.5, "starts_over_middles": 1.05,
            "stops_over_middles": 0.67, "turns_over_middles": 0.88}
    bands = [{"quarter": [0, 0.25], "periods_mm": [2.03, 1.22, 1.02], "amplitude_dL": [4.5, 2.9, 2.0]},
             {"quarter": [0.75, 1.0], "periods_mm": [6.1, 3.05, 1.53], "amplitude_dL": [12.58, 4.5, 2.94]}]
    carry = [{"peak": 23.7, "strong_mm": 120.0, "visible_mm": 120.0, "outlasted": True},
             {"peak": 5.9, "strong_mm": 34.0, "visible_mm": 20.0, "outlasted": False}]
    store.append("card-deep", [
        _drawn("card-deep", 1, "line", {"trim_mm": -0.75, "speed_mm_s": 4.25},
               {"noise_dL": 0.98, "dL_mean": -0.1, "ink_width_mm": [0.01], "speckle": {"share": 0.0}},
               {"noise_dL": 1.2, "dL_mean": -0.7}),
        _drawn("card-deep", 2, "line", {"trim_mm": -2.5, "speed_mm_s": 4.25},
               {"noise_dL": 1.45, "dL_mean": 9.6, "ink_width_mm": [0.982, 0.957, 0.945, 0.807, 0.713],
                "speckle": {"share": 0.014}}, {"noise_dL": 1.1, "dL_mean": 11.1}),
        _drawn("card-deep", 3, "carry", {"trim_mm": -2.5, "speed_mm_s": 4.25},
               {"noise_dL": 2.45, "dL_mean": 11.7, "carry": carry}, {"noise_dL": 1.3, "dL_mean": 12.3}),
        _drawn("card-deep", 4, "solid", {"trim_mm": -2.5, "speed_mm_s": 4.25},
               {"noise_dL": 2.22, "dL_mean": 17.9, "bands": bands, "speckle": {"share": 0.024}},
               {"noise_dL": 1.3, "dL_mean": 17.5}),
        _drawn("card-deep", 5, "corners", {"trim_mm": -2.5, "speed_mm_s": 4.25},
               {"noise_dL": 2.05, "dL_mean": 5.1, "stroke_ends": ends}, {"noise_dL": 1.3, "dL_mean": 7.0}),
        _drawn("card-deep", 6, "line", {"trim_mm": -4.0, "speed_mm_s": 4.25}, None, None, status="dropped")])

    text = record.experiment(["card-deep"], "2026-11-09-xarm-lab-first-day")
    front, body = text.removeprefix("---\n").split("\n---\n", 1)
    meta = yaml.safe_load(front)
    assert meta["id"] == "experiments.2026-11-09-xarm-lab-first-day" and meta["kind"] == "experiment"
    assert meta["status"] == "current" and meta["updated"] == "2026-11-09" and meta["owner_repo"] == "someone/some-repo"
    assert "Where does the 3RL start to mark" in meta["question"] and meta["summary"]
    assert "draw-2" in meta["implementation"]   # each trial's ros-draw run, for the record's provenance
    rows = {line.split("|")[1].strip(): [c.strip() for c in line.split("|")[2:-1]]
            for line in body.splitlines() if line.startswith("| t0")}
    # trial: cell, technique, ink, trim, speed, other settings, wrist dL (floor), overhead dL, width, speckle, notes
    assert rows["t0001"][3:9] == ["-0.75", "4.25", "", "-0.1 (0.98)", "-0.7", "0.01"]
    assert rows["t0002"][6:10] == ["9.6 (1.45)", "11.1", "0.88", "1.4%"]   # the record's ~0.88 mm: the strokes' mean
    assert "first dip strong over 120 mm and still going" in rows["t0003"][10]
    assert "strongest band 6.1 mm, 12.6 L*" in rows["t0004"][10]
    assert "ends over the middles: starts 1.05, stops 0.67, turns 0.88" in rows["t0005"][10]
    assert "t0006" not in rows and "t0006 line at trim -4 (dropped)" in body


def test_a_record_names_its_repository_by_the_origin_remote():
    from tatbot_lab import record

    assert record.owner_repo("git@github.com:someone/some-repo.git\n") == "someone/some-repo"
    assert record.owner_repo("https://github.com/someone/some-repo") == "someone/some-repo"


def test_a_record_takes_the_unreadable_values_a_read_leaves_and_never_writes_over_a_record(study, lab_root, tmp_path,
                                                                                            repo_name):
    """A read leaves None where it could not measure (a stroke's width, an empty cell, a carry with no level); the
    record leaves those blank. A record exists once: a hand-written one under the same id is never replaced."""
    from types import SimpleNamespace

    from tatbot_lab import cli, record

    deep = {**study, "id": "deep", "bounds": {"trim_mm": [-4.0, -0.75], "speed_mm_s": [2.5, 6.0]}}
    store.create(deep)
    store.append("deep", [
        _drawn("deep", 1, "line", {"trim_mm": -2.5, "speed_mm_s": 4.25},
               {"noise_dL": 1.0, "dL_mean": None, "ink_width_mm": [0.9, None, 0.7]}, {"noise_dL": 1.0, "dL_mean": -0.0}),
        _drawn("deep", 2, "carry", {"trim_mm": -2.5, "speed_mm_s": 4.25},
               {"noise_dL": 1.0, "dL_mean": 3.0, "carry": [{"strong_mm": None, "outlasted": False}]},
               {"noise_dL": 1.0, "dL_mean": None})])
    rows = {line.split("|")[1].strip(): [c.strip() for c in line.split("|")[2:-1]]
            for line in record.experiment(["deep"], "x").splitlines() if line.startswith("| t0")}
    assert rows["t0001"][6:9] == ["(1)", "0", "0.80"] and rows["t0002"][7] == ""
    out = tmp_path / "experiments"
    (out / "taken").mkdir(parents=True)
    (out / "taken" / "README.md").write_text("by hand\n")
    ns = SimpleNamespace(studies=["deep"], id="taken", out=str(out))
    assert cli.main(["record", "deep", "--id", "taken", "--out", str(out)]) == 2
    assert (out / "taken" / "README.md").read_text() == "by hand\n"
    assert cli.main(["record", "deep", "--id", "../escape", "--out", str(out)]) == 2 and not (tmp_path / "escape").exists()
    assert cli.cmd_record(SimpleNamespace(**{**vars(ns), "id": "fresh"})) == 0 and (out / "fresh" / "README.md").exists()


def test_propose_cli_refuses_empty_file_and_nonpositive_search_cleanly(study, tmp_path, capsys):
    from tatbot_lab import cli

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n")
    assert cli.main(["propose", "card", "--file", str(empty)]) == 2
    assert "no proposals" in capsys.readouterr().err
    assert cli.main(["propose", "card", "--search", "0", "--technique", "line"]) == 2
    assert "batch size" in capsys.readouterr().err
    assert cli.main(["propose", "card", "--search", "-1", "--technique", "line"]) == 2
    assert "batch size" in capsys.readouterr().err


@pytest.fixture()
def volts_study(study, lab_root):
    record = {**study, "id": "volts", "bounds": {**study["bounds"], "machine_v": [5.0, 10.0]}}
    store.create(record)
    return record


def test_a_voltage_is_stated_by_every_trial_of_a_study_that_bounds_it_and_by_no_other(study, volts_study):
    with pytest.raises(ValueError, match="every trial states it"):
        propose.add(volts_study, [_proposal()])
    with pytest.raises(ValueError, match="holds machine_v fixed"):
        propose.add(study, [_proposal(machine_v=8.0)])
    with pytest.raises(ValueError, match="outside the study's bounds"):
        propose.add(volts_study, [_proposal(machine_v=11.0)])
    assert space.dose_per_mm(study, {"speed_mm_s": 3.0}) == pytest.approx(17.0)
    assert space.dose_per_mm(volts_study, {"speed_mm_s": 3.0, "machine_v": 8.0}) is None


def test_trials_at_different_voltages_are_different_runs_each_setting_its_supply(tmp_path, volts_study):
    p = tile.load(_print(tmp_path / "print"))
    propose.add(volts_study, [_proposal(machine_v=8.0), _proposal("wave", machine_v=8.0), _proposal(machine_v=5.5)])
    result = plan.plan(volts_study, store.trials("volts"), p, "sheet-a", _catalog())
    assert [(r["machine_v"], len(r["cells"])) for r in result["runs"]] == [(5.5, 1), (8.0, 2)]
    assert result["runs"][0]["draw"].startswith("tatbot ros supply on --volts 5.5 && tatbot ros draw ")


def _volts_run(tmp_path, volts_study, monkeypatch, draw_exit=0, supply_exits=(0, 0)):
    from types import SimpleNamespace

    from tatbot_lab import cli

    p = tile.load(_print(tmp_path / "print"))
    propose.add(volts_study, [_proposal(machine_v=8.5)])
    result = plan.plan(volts_study, store.trials("volts"), p, "sheet-a", _catalog())
    calls, exits = [], iter(supply_exits)
    monkeypatch.setattr(cli, "cmd_capture", lambda ns: 0)
    monkeypatch.setattr(cli, "cmd_read", lambda ns: 0)
    monkeypatch.setattr(cli, "_draw", lambda summary, sheet_at, ends=None: (calls.append("draw") or draw_exit,
                                                                            {"ros_run_id": "r"}))
    monkeypatch.setattr("subprocess.run", lambda argv, **kw: (calls.append(" ".join(argv[1:])),
                                                              SimpleNamespace(returncode=next(exits)))[1])
    ns = SimpleNamespace(study="volts", plan=result["plan"], run="run-01", stencil="/print", sheet_at=None,
                         start="before")
    code = cli.cmd_run(ns)
    record = json.loads((store.plans_dir("volts") / result["plan"] / "run-01" / "lab-run.json").read_text())
    return code, calls, record["steps"].get("draw")


def test_a_lab_run_sets_its_voltage_before_the_draw_and_puts_the_studys_back_after(tmp_path, volts_study, monkeypatch):
    code, calls, draw = _volts_run(tmp_path, volts_study, monkeypatch)
    assert code == 0 and calls == ["ros supply on --volts 8.5", "draw", "ros supply on --volts 6"]
    assert draw["machine_v"] == 8.5 and draw["exit"] == 0


def test_a_failed_draw_still_puts_the_voltage_back(tmp_path, volts_study, monkeypatch):
    code, calls, draw = _volts_run(tmp_path, volts_study, monkeypatch, draw_exit=3)
    assert code == 3 and calls[-1] == "ros supply on --volts 6" and draw["exit"] == 3


def test_a_supply_that_cannot_be_set_stops_the_run_before_any_ink(tmp_path, volts_study, monkeypatch):
    code, calls, draw = _volts_run(tmp_path, volts_study, monkeypatch, supply_exits=(5,))
    assert code == 5 and calls == ["ros supply on --volts 8.5"] and "not set to 8.5 V" in draw["error"]


def test_a_wave_swings_about_its_line_and_ends_on_it():
    wave = patterns.place("wave", {"trim_mm": -2, "speed_mm_s": 4}, (-8.0, -8.0, 8.0, 8.0))
    assert len(wave) == 3
    top = wave[0][0]
    assert top[0, 1] == pytest.approx(3.5) and top[-1, 1] == pytest.approx(3.5)        # starts and ends on its line
    assert top[:, 1].max() - 3.5 == pytest.approx(1.0, abs=0.02) and 3.5 - top[:, 1].min() == pytest.approx(1.0, abs=0.02)
    assert np.all(np.diff(top[:, 0]) > 0) and np.linalg.norm(np.diff(top, axis=0), axis=1).max() < 0.5
    with pytest.raises(ValueError, match="more than"):
        patterns.place("wave", {"trim_mm": -2, "speed_mm_s": 4, "amplitude_mm": 4.0}, (-8.0, -8.0, 8.0, 8.0))


def test_a_print_that_states_no_pitch_gives_cells_the_room_between_its_closest_grid_markers(tmp_path):
    directory = _print(tmp_path / "print")
    layout = json.loads((directory / "tile.json").read_text())
    stated = layout["pitch_mm"]
    (directory / "tile.json").write_text(json.dumps({**layout, "pitch_mm": None}))
    p = tile.load(directory)
    assert p.pitch_mm == pytest.approx(stated)
    with pytest.raises(ValueError, match="overlaps its neighbours"):
        tile.cells(p, stated)


def test_a_run_goes_on_when_only_the_overheads_read_fails(monkeypatch, capsys):
    """The wrist's read is the run's; the overhead's failing is said, with the command that reads it again."""
    from types import SimpleNamespace

    from tatbot_lab import cli

    ns = SimpleNamespace(study="card", plan="p0001", run="run-01", stencil="/s")
    monkeypatch.setattr(cli, "cmd_read", lambda args: 2 if args.instrument == "overhead" else 0)
    assert cli._read_both(ns, "r1") == 0
    assert "--instrument overhead" in capsys.readouterr().out

    def raises(args):
        if args.instrument == "overhead":
            raise ValueError("cell m114: no view places it")
        return 0

    monkeypatch.setattr(cli, "cmd_read", raises)
    assert cli._read_both(ns, "r1") == 0
    monkeypatch.setattr(cli, "cmd_read", lambda args: 2)
    assert cli._read_both(ns, "r1") == 2

"""python/tatbot_lab search: the archive of marks a study's read trials reached, the surrogate over its settings, and
batches aimed at what is not yet known, on a synthetic rig whose darkness and line width follow depth and speed."""
import numpy as np
import pytest
import yaml
from tatbot_contracts import lab
from tatbot_ink.resources import _dip
from tatbot_lab import propose, search, space, store

CARTRIDGE, INK = "lutin-3rl-bugpin", "true_black"


@pytest.fixture()
def study(tmp_path, monkeypatch):
    monkeypatch.setenv("TATBOT_LAB_ROOT", str(tmp_path / "lab"))
    record = {"schema": lab.STUDY, "id": "depth", "created": "2026-11-09T00:00:00Z", "question": "What lines?",
              "arm": "xarm", "stencil": {"pattern_id": "stencil-" + "ab" * 32, "layout": "silicone",
                                         "tile_mm": [111.0, 157.5]},
              "cell_mm": 16.0, "constants": {"battery_v": 6.0, "machine_hz": 51.0, "stroke_mm": 4.0},
              "cartridges": [CARTRIDGE], "inks": [INK], "palette": {INK: "inkcap_large_2", "water": "inkcap_large_1"},
              "techniques": list(space.TECHNIQUES),
              "bounds": {"trim_mm": [-3.0, -1.0], "speed_mm_s": [2.0, 8.0], "pitch_mm": [1.5, 1.5]}}
    store.create(record)
    return record


def world(settings: dict) -> dict:
    """The synthetic rig: deeper and slower is darker and wider, and deep and slow blows out."""
    depth, speed = -settings["trim_mm"], settings["speed_mm_s"]
    dark = 60.0 * (depth - 0.8) / speed
    width = 0.15 + 0.22 * depth / np.sqrt(speed)
    return {"dL_mean": round(dark, 2), "ink_width_mm": [round(width, 3)] * 5,
            "speckle": {"share": round(max(0.0, dark - 30.0) / 200.0, 3), "mean": 0.0}}


def drawn(study: dict, settings_list, metrics=world) -> dict:
    records = propose.add(study, [{"technique": "line", "cartridge": CARTRIDGE, "inks": [INK], "settings": s}
                                  for s in settings_list])
    store.append(study["id"], [{**r, "status": "read", "metrics": metrics(r["settings"])} for r in records])
    return store.trials(study["id"])


def test_every_technique_has_its_descriptors_and_bins_name_themselves():
    assert set(search.AXES) == set(space.TECHNIQUES)
    darkness = search.DARKNESS
    assert [darkness.bin(v) for v in (None, 1.0, 3.0, 12.0, 99.0)] == [None, 0, 1, 2, 5]
    assert [darkness.label(k) for k in (0, 2, 5)] == ["<3", "8-15", ">40"]


def test_the_surrogate_learns_a_smooth_response_and_says_what_it_would_have_predicted_without_each_point():
    rng = np.random.default_rng(1)
    x = rng.random((30, 2))
    y = 10 * x[:, 0] + 4 * np.sin(3 * x[:, 1])
    model = search.Surrogate(x, y)
    q = rng.random((50, 2))
    mean, sd = model.predict(q)
    assert np.sqrt(np.mean((mean - (10 * q[:, 0] + 4 * np.sin(3 * q[:, 1]))) ** 2)) < 0.6
    assert np.all(sd > 0)
    loo_mean, loo_sd = model.held_out()
    assert loo_mean[0] == pytest.approx(search.Surrogate(x[1:], y[1:]).predict(x[:1])[0][0])
    assert np.sqrt(np.mean((loo_mean - y) ** 2)) < 1.0 and np.all(loo_sd > 0)


def test_a_bins_elite_is_its_cleanest_trial_and_of_two_as_clean_the_faster(study):
    trials = drawn(study, [{"trim_mm": -2.0, "speed_mm_s": 4.0}, {"trim_mm": -2.0, "speed_mm_s": 4.5}])
    elites = search.archive(search.members(trials, "line", CARTRIDGE, INK))
    assert len(elites) == 1 and next(iter(elites.values()))["settings"]["speed_mm_s"] == 4.5


def test_a_trial_whose_speckle_ring_read_nothing_is_no_cleaner_than_one_read(study):
    def unread_when_fast(settings):
        m = world(settings)
        return {**m, "speckle": {"share": None, "mean": None}} if settings["speed_mm_s"] > 4.2 else m
    trials = drawn(study, [{"trim_mm": -2.0, "speed_mm_s": 4.0}, {"trim_mm": -2.0, "speed_mm_s": 4.5}],
                   metrics=unread_when_fast)
    elites = search.archive(search.members(trials, "line", CARTRIDGE, INK))
    assert len(elites) == 1 and next(iter(elites.values()))["settings"]["speed_mm_s"] == 4.0


def test_quality_pick_targets_the_elite_with_unmeasured_speckle(study):
    def ring_read(settings):
        m = world(settings)
        return {**m, "speckle": {"share": None if settings["trim_mm"] == -1.0 else 0.1}}

    trials = drawn(study, [{"trim_mm": -1.0, "speed_mm_s": 5.0}, {"trim_mm": -2.5, "speed_mm_s": 5.0}],
                   metrics=ring_read)
    proposals = search.batch(study, trials, "line", CARTRIDGE, INK, 3)
    [reason] = [p["hypothesis"] for p in proposals if p["hypothesis"].startswith("quality:")]
    assert "t0001" in reason and "unmeasured" in reason


def test_with_nothing_read_a_batch_spreads_over_the_bounds_in_few_runs(study):
    proposals = search.batch(study, {}, "line", CARTRIDGE, INK, 8, max_runs=2)
    assert len(proposals) == 8 and proposals[0]["hypothesis"].startswith("novelty: as far")
    runs = {space.run_key({"cartridge": {"type": CARTRIDGE}, "settings": p["settings"]}) for p in proposals}
    assert len(runs) <= 2
    for p in proposals:
        assert -3.0 <= p["settings"]["trim_mm"] <= -1.0 and (p["settings"]["trim_mm"] / 0.25).is_integer()
        assert p["settings"]["pitch_mm"] == 1.5   # held at its bound
    records = propose.add(study, proposals)   # every one inside the study
    assert len(records) == 8


@pytest.mark.parametrize(("name", "bounds", "expected"), [
    ("lines", [5.0, 5.0], {5}),
    ("passes", [1.1, 3.9], {2, 3}),
])
def test_search_writes_whole_stroke_counts_inside_the_study_bounds(study, name, bounds, expected):
    study = {**study, "id": "counts", "bounds": {**study["bounds"], name: bounds}}
    store.create(study)
    proposals = search.batch(study, {}, "line", CARTRIDGE, INK, 8, max_runs=1)
    records = propose.add(study, proposals)
    assert {r["settings"][name] for r in records} == expected


def test_search_refuses_a_stroke_count_range_with_no_possible_count(study):
    study["bounds"]["passes"] = [1.1, 1.9]
    with pytest.raises(ValueError, match="passes"):
        search.batch(study, {}, "line", CARTRIDGE, INK, 1)


@pytest.mark.parametrize("setting", ["lines", "passes"])
def test_novelty_tries_each_stroke_count_before_repeating_one(study, setting):
    study["bounds"] = {"trim_mm": [-2, -2], "speed_mm_s": [4, 4], setting: [1, 6]}
    picks = search.batch(study, {}, "line", CARTRIDGE, INK, 6, seed=0)
    assert sorted(p["settings"][setting] for p in picks) == list(range(1, 7))


def test_novelty_aims_at_bins_no_trial_holds_and_reaches_new_marks(study):
    grid_settings = [{"trim_mm": t, "speed_mm_s": s} for t in (-1.5, -2.0) for s in (5.0, 6.5, 8.0)]
    trials = drawn(study, grid_settings)
    before = set(search.archive(search.members(trials, "line", CARTRIDGE, INK)))
    proposals = search.batch(study, trials, "line", CARTRIDGE, INK, 6, seed=3, max_runs=3)
    assert not any(p.get("repeat_of") for p in proposals)   # six clean trials: nothing to doubt yet
    assert any("a bin no trial holds" in p["hypothesis"] for p in proposals)
    reached = set(search.archive([{**p, "id": f"p{k}", "metrics": world(p["settings"])}
                                  for k, p in enumerate(proposals)]))
    assert reached - before   # the batch draws marks the study has not made yet


def test_a_trial_the_others_predict_badly_is_repeated(study):
    settings = [{"trim_mm": t, "speed_mm_s": s} for t in (-1.5, -2.0, -2.5) for s in (3.0, 5.0, 7.0)]
    odd = {"trim_mm": -2.0, "speed_mm_s": 5.0}

    def glitch(s):   # one cell read far off its neighbours: a smeared before frame, a bad dip
        m = world(s)
        return {**m, "dL_mean": m["dL_mean"] + 40.0} if s == odd else m

    trials = drawn(study, settings, glitch)
    proposals = search.batch(study, trials, "line", CARTRIDGE, INK, 5, max_runs=3)
    repeat = [p for p in proposals if p.get("repeat_of")]
    assert len(repeat) == 1 and repeat[0]["settings"] == odd and repeat[0]["hypothesis"].startswith("surprise")
    assert trials[repeat[0]["repeat_of"]]["settings"] == odd


def test_a_batch_whose_runs_are_all_it_may_vary_repeats_its_picks_for_their_floor(study):
    proposals = search.batch(study, {}, "line", CARTRIDGE, INK, 5, max_runs=2)
    assert len({tuple(sorted(p["settings"].items())) for p in proposals}) == 2
    assert sum(p["hypothesis"].startswith("repeat of this batch's pick") for p in proposals) == 3


def test_the_map_is_each_archives_elites_by_bin(study):
    trials = drawn(study, [{"trim_mm": -2.0, "speed_mm_s": 4.0}, {"trim_mm": -1.0, "speed_mm_s": 8.0}])
    [group] = search.groups(trials)
    table = search.grid(group)
    assert table["axes"] == ["darkness", "width_mm"] and table["read"] == 2 and len(table["elites"]) == 2
    assert table["bins"] == 36 and table["rows"][0] == "<3"


def test_a_search_needs_the_study_to_bound_a_depth_and_a_speed(study):
    with pytest.raises(ValueError, match="bounds no speed_mm_s"):
        search.batch({**study, "bounds": {"trim_mm": [-3.0, -1.0]}}, {}, "line", CARTRIDGE, INK, 2)


def test_search_resolves_datasheet_dip_defaults_for_trials_that_leave_them_unset(study):
    """A card or dip-card study bounds dip settings while trials leave unset ones to the cartridge datasheet."""
    bounds = {**study["bounds"], "mm_per_dip": [40.0, 400.0], "dip_dwell_s": [0.25, 2.5],
              "dip_above_ink_mm": [0.0, 3.0], "dip_drain_s": [0.0, 3.0], "dip_drain_above_rim_mm": [1.0, 5.0]}
    dip_study = {**study, "id": "dip-search", "bounds": bounds}
    store.create(dip_study)
    # trials from a dip card: the first leaves all dip settings unset; each ladder sets only one
    records = propose.add_dip_card(dip_study, CARTRIDGE, INK)
    store.append("dip-search", [{**r, "status": "read", "metrics": world(r["settings"])} for r in records])
    proposals = search.batch(dip_study, store.trials("dip-search"), "line", CARTRIDGE, INK, 4, seed=1, max_runs=2)
    assert len(proposals) == 4
    added = propose.add(dip_study, proposals)
    assert len(added) == 4


def test_search_omits_drain_height_when_it_proposes_no_drain(study):
    """tatbot_ink refuses drain_above_rim_m on a resource with drain_s 0."""
    bounds = {**study["bounds"], "dip_drain_s": [0.0, 0.0], "dip_drain_above_rim_mm": [1.0, 5.0]}
    no_drain = {**study, "id": "no-drain", "bounds": bounds}
    store.create(no_drain)
    proposals = search.batch(no_drain, {}, "line", CARTRIDGE, INK, 2, seed=0, max_runs=1)
    assert all("dip_drain_above_rim_mm" not in p["settings"] for p in proposals)
    assert all(p["settings"]["dip_drain_s"] == 0.0 for p in proposals)


def test_search_caps_surprise_repeats_to_max_runs_and_skips_trials_already_repeated(study):
    settings = [{"trim_mm": t, "speed_mm_s": s} for t in (-1.5, -2.0, -2.5) for s in (3.0, 5.0, 7.0)]
    glitches = ({"trim_mm": -1.5, "speed_mm_s": 3.0}, {"trim_mm": -2.5, "speed_mm_s": 7.0})

    def bad(s):
        m = world(s)
        return {**m, "dL_mean": m["dL_mean"] + 45.0} if s in glitches else m

    trials = drawn(study, settings, bad)
    proposals = search.batch(study, trials, "line", CARTRIDGE, INK, 10, max_runs=1)
    runs = {space.run_key({"cartridge": {"type": CARTRIDGE}, "settings": p["settings"]}) for p in proposals}
    assert len(runs) == 1
    repeats = [p for p in proposals if p.get("repeat_of")]
    assert len(repeats) == 1
    # once repeated cleanly, neither the original nor its repeat is endlessly repeated in the next batch
    rep_record = propose.add(study, [repeats[0]])[0]
    store.append(study["id"], [{**rep_record, "status": "read", "metrics": world(rep_record["settings"])}])
    again = search.batch(study, store.trials(study["id"]), "line", CARTRIDGE, INK, 10, max_runs=3)
    assert all(p.get("repeat_of") not in {repeats[0]["repeat_of"], rep_record["id"]} for p in again)


@pytest.mark.parametrize("status", ["dropped", "failed"])
def test_search_and_map_ignore_dropped_and_failed_trials(study, status):
    trials = drawn(study, [{"trim_mm": -2.0, "speed_mm_s": 4.0}, {"trim_mm": -2.0, "speed_mm_s": 4.5}])
    faster = next(t for t in trials.values() if t["settings"]["speed_mm_s"] == 4.5)
    store.append(study["id"], [{**faster, "status": status}])
    updated = store.trials(study["id"])
    [group] = search.groups(updated)
    table = search.grid(group)
    assert table["read"] == 1
    assert [e["trial"] for e in table["elites"].values()] == [
        next(t["id"] for t in updated.values() if t["status"] == "read")
    ]
    [elite] = search.archive(group).values()
    assert elite["status"] == "read" and table["trials"] == 2
    live = {tid: t for tid, t in updated.items() if t["status"] == "read"}
    assert search.batch(study, updated, "line", CARTRIDGE, INK, 2) == search.batch(study, live, "line", CARTRIDGE, INK, 2)


def test_search_refuses_nonpositive_batch_size_or_max_runs(study):
    with pytest.raises(ValueError, match="batch size"):
        search.batch(study, {}, "line", CARTRIDGE, INK, 0)
    with pytest.raises(ValueError, match="max_runs"):
        search.batch(study, {}, "line", CARTRIDGE, INK, 2, max_runs=0)


@pytest.mark.parametrize(("duration", "height_bounds"), [(0, [4, 4]), (0, [1, 5]), (2, [1, 5])])
def test_search_height_uses_the_effective_datasheet_drain(study, tmp_path, monkeypatch, duration, height_bounds):
    block = {"dwell_s": 2, "above_ink_m": 0.001, "hover_m": 0.008, "speed_m_s": 0.01, "wall_margin_m": 0.001,
             "mm_per_dip": 60, "mm_per_dip_by_ink": {INK: 120}, "drain_s": duration, "drain_above_rim_m": 0.004}
    directory = tmp_path / "config/tools"
    directory.mkdir(parents=True)
    (directory / f"{CARTRIDGE}.yaml").write_text(yaml.safe_dump({"dip": block}))
    monkeypatch.setattr(space, "REPO", tmp_path)
    bounded = {**study, "bounds": {**study["bounds"], "dip_drain_above_rim_mm": height_bounds}}
    [p] = search.batch(bounded, {}, "line", CARTRIDGE, INK, 1)
    override = space.dip_override(p["settings"])
    resolved = _dip(block, INK, override or None)
    assert resolved.get("drain_s", 0) == duration
    assert ("drain_above_rim_m" in override) == bool(duration)
    assert space.dip_defaults(CARTRIDGE, INK) == {
        "mm_per_dip": 120, "dip_dwell_s": 2, "dip_above_ink_mm": 1, "dip_drain_s": duration, "dip_drain_above_rim_mm": 4,
    }


def test_a_surprise_shares_its_exact_run_with_the_remaining_picks(study):
    odd = {"trim_mm": -2.0, "speed_mm_s": 5.12345678}
    settings = [{"trim_mm": t, "speed_mm_s": s} for t in (-1.5, -2.0, -2.5) for s in (3.0, odd["speed_mm_s"], 7.0)]

    def glitch(values):
        m = world(values)
        return {**m, "dL_mean": m["dL_mean"] + 40} if values == odd else m

    trials = drawn(study, settings, glitch)
    records = propose.add(study, search.batch(study, trials, "line", CARTRIDGE, INK, 5, max_runs=1))
    assert records[0]["repeat_of"] == "t0005" and records[0]["settings"] == odd
    assert {space.run_key(r) for r in records} == {(CARTRIDGE, -2.0, 5.12345678, None)}


def test_rounded_proposals_stay_inside_narrow_continuous_bounds(study):
    study["bounds"]["trim_mm"] = [-1.11119, -1.11112]
    [p] = search.batch(study, {}, "line", CARTRIDGE, INK, 1)
    assert -1.11119 <= p["settings"]["trim_mm"] <= -1.11112


def test_a_study_that_bounds_the_voltage_searches_it_as_a_run_setting(study):
    volts = {**study, "id": "volts", "bounds": {**study["bounds"], "machine_v": [5.0, 10.0]}}
    store.create(volts)
    records = propose.add(volts, search.batch(volts, {}, "line", CARTRIDGE, INK, 6, max_runs=2))
    runs = {space.run_key(r) for r in records}
    assert len(runs) == 2 and all(5.0 <= run[3] <= 10.0 and run[3] * 2 == round(run[3] * 2) for run in runs)

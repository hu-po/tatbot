"""The tracker catalogue says only what was measured, and its fused entries say what the page filter runs."""
import importlib.util
import inspect
import json
from dataclasses import replace
from pathlib import Path

import pytest
import tracker_catalogue as catalogue
import yaml
from tatbot_cli import cli
from tracker_catalogue import Context

REPO = Path(__file__).resolve().parents[2]
FOREARM_HOVER = Context("human_skin", "forearm", "hover")
DEFAULT_MODES = {
    "wrist_tags": "fused", "overhead_tags": "fused", "body_pose": "shadow", "head_pose": "shadow",
    "constellation": "shadow",
    "skin_dense": "off", "tattoo_ink_dense": "off", "skin_sift": "off",
}
DEFAULT_RULE = {"name": "default", "match": {}, "modes": DEFAULT_MODES}
CONSTELLATION_SCALP_RULE = {
    "name": "constellation_scalp",
    "match": {"surface": "silicon_skin", "site": "scalp", "stencil": "none"},
    "modes": {
        **dict.fromkeys(DEFAULT_MODES, "off"),
        "body_pose": "shadow",
        "head_pose": "shadow",
        "constellation": "fused",
    },
}


def _page_filter():
    path = REPO / "ros/tatbot_session/tatbot_session/page_filter.py"
    spec = importlib.util.spec_from_file_location("page_filter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PageFilter


def test_the_catalogue_loads_and_every_entry_is_measured_somewhere():
    trackers = catalogue.load()
    assert set(trackers) == set(DEFAULT_MODES)
    for name, tracker in trackers.items():
        assert tracker.measured_on
        assert tracker.wrong_when.strip() and tracker.gate.strip()
        kind = "rig" if name in {"wrist_tags", "overhead_tags", "constellation"} else "replay"
        assert tracker.evidence_in == dict.fromkeys(tracker.measured_on, kind)


def test_status_evidence_prefers_specific_rows_and_needs_an_unambiguous_source():
    generic = FOREARM_HOVER
    layout = replace(generic, stencil="mini-36h11")
    pen = replace(generic, tool="rotary_pen")
    both = replace(layout, tool=pen.tool)
    rows = {generic: "replay", layout: "rig", pen: "sim", both: "sim"}
    tracker = replace(catalogue.load()["wrist_tags"], evidence_in=rows)
    assert tracker.evidence_for(both) == "sim"
    assert tracker.evidence_for(replace(both, tool="other")) == "rig"
    assert tracker.evidence_for(replace(both, stencil="other")) == "sim"
    assert tracker.evidence_for(replace(both, stencil="other", tool="other")) == "replay"
    assert tracker.evidence_for(replace(both, stencil="none")) is None
    del rows[both]
    assert tracker.evidence_for(both) is None
    rows[pen] = "rig"
    assert tracker.evidence_for(both) == "rig"


@pytest.mark.parametrize("fields", [
    {"surface": "silicon_skin"}, {"site": "mount"}, {"contact": "probe"},
])
def test_status_evidence_requires_surface_site_and_contact_on_one_row(fields):
    context = replace(FOREARM_HOVER, stencil="mini-36h11", tool="rotary_pen", **fields)
    assert catalogue.load()["wrist_tags"].evidence_for(context) is None


def test_track_status_reports_workspace_evidence_in_text_and_json(tmp_path, monkeypatch, capsys):
    config = tmp_path / "config"
    tools = config / "tools"
    tools.mkdir(parents=True)
    (config / "workspace.yaml").write_text("page: {substrate: human_skin}\nxarm: {tool_id: test-pen}\n")
    (tools / "test-pen.yaml").write_text("kind: rotary_pen\n")
    bringup = tmp_path / "ros/tatbot_bringup/config"
    bringup.mkdir(parents=True)
    (bringup / "stack.yaml").write_text("page: {pattern_id: test-layout}\n")
    monkeypatch.setenv("TATBOT_REPO", str(tmp_path))

    for args, expected in [([], "rig"), (["--site", "unknown"], None)]:
        command = ["track", "status", *args]
        assert cli.main(command) == 0
        lines = capsys.readouterr().out.splitlines()
        assert cli.main([*command, "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["context"]["stencil"] == "test-layout"
        assert payload["context"]["tool"] == "rotary_pen"
        for name in ("wrist_tags", "overhead_tags"):
            line = next(line for line in lines if line.lstrip().startswith(name))
            assert line.endswith(f"evidence={expected or 'baseline/none'})")
            assert payload["modes"][name]["evidence"] == expected


def test_a_fused_entry_carries_the_page_filters_own_defaults():
    defaults = {name: p.default for name, p in inspect.signature(_page_filter().__init__).parameters.items()}
    fused = [t for t in catalogue.load().values() if t.status == "fused"]
    assert fused
    for tracker in fused:
        for name, value in tracker.filter.items():
            assert defaults[name] == pytest.approx(value), f"{tracker.id}.filter.{name}"


def test_an_unmeasured_context_gets_no_error():
    skin = catalogue.load()["skin_dense"]
    assert skin.sigma_m(FOREARM_HOVER, count=700) == pytest.approx(0.0002)
    assert skin.sigma_m(Context("human_skin", "forearm", "probe")) is None    # never measured under a probe
    assert skin.sigma_m(Context("silicon_skin", "mount", "hover")) is None
    assert skin.sigma_m(FOREARM_HOVER, count=40) is None                      # under the count it holds from


def test_a_context_measured_differently_carries_its_own_sigma():
    skin = catalogue.load()["skin_dense"]
    assert skin.sigma_m(Context("human_skin", "forearm", "ink"), count=700) == pytest.approx(0.0006)
    assert skin.sigma_m(FOREARM_HOVER, count=700) == pytest.approx(0.0002)


def test_a_median_is_not_offered_as_a_sigma():
    assert catalogue.load()["body_pose"].sigma_m(FOREARM_HOVER) is None


def test_a_markless_session_is_offered_no_tracker_that_needs_a_print():
    offered = catalogue.offered(FOREARM_HOVER, print_allowed=False)
    assert "wrist_tags" not in offered and "overhead_tags" not in offered
    assert offered["skin_dense"] == pytest.approx(0.0002)


@pytest.mark.parametrize("edit, why", [
    (lambda e: e.update(measured_on=[]), "no context"),
    (lambda e: e["error"].update(median_m=0.001), "exactly one"),
    (lambda e: e.update(status="fused"), "fused tracker"),
    (lambda e: e["measured_on"][0].update(surface="paper"), "surface"),
    (lambda e: e["measured_on"][0].pop("evidence"), "evidence"),
    (lambda e: e["measured_on"][0].update(evidence="assumed"), "evidence"),
    (lambda e: e["measured_on"][0].pop("site"), "invalid measured context fields"),
    (lambda e: e["measured_on"][0].update(layout="mini-36h11"), "invalid measured context fields"),
    (lambda e: e["measured_on"][0].update(site=None), "invalid measured context values"),
    (lambda e: e["measured_on"][0].update(site="   "), "invalid measured context values"),
    (lambda e: e["measured_on"][0].update(contact="laser"), "invalid measured context values"),
    (lambda e: e["measured_on"][0].update(tool=42), "invalid measured context values"),
    (lambda e: e["measured_on"].append(e["measured_on"][0]), "duplicate measured context"),
    (lambda e: e.update(confidence="high"), "unknown keys"),
], ids=[
    "no-context", "two-error-models", "missing-filter", "unknown-surface",
    "missing-evidence", "unknown-evidence", "missing-site", "extra-context-field",
    "none-site", "blank-site", "invalid-contact", "invalid-tool",
    "duplicate-context", "unknown-key",
])
def test_an_entry_that_claims_more_than_the_schema_allows_is_refused(tmp_path, edit, why):
    raw = yaml.safe_load(catalogue.PATH.read_text())
    edit(raw["skin_dense"])
    path = tmp_path / "trackers.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=why):
        catalogue.load(path)


def test_load_refuses_stencil_none_measurement_for_print_tracker(tmp_path):
    raw = yaml.safe_load(catalogue.PATH.read_text())
    raw["wrist_tags"]["measured_on"].append({
        "surface": "human_skin", "site": "forearm", "contact": "hover",
        "stencil": "none", "tool": "rotary_pen", "evidence": "rig",
    })
    path = tmp_path / "trackers.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=r"needs a print"):
        catalogue.load(path)


def _profile_file(tmp_path, *rules):
    path = tmp_path / "tracking-profiles.yaml"
    path.write_text(yaml.safe_dump({"schema_version": 1, "rules": [CONSTELLATION_SCALP_RULE, *rules]}))
    return path


def test_shipped_default_resolves_every_catalogue_context():
    trackers = catalogue.load()
    profiles = catalogue.load_profiles(trackers=trackers)
    contexts = {context for tracker in trackers.values() for context in tracker.measured_on}
    for context in contexts:
        modes, rule = profiles.resolve(context)
        if context.surface == "silicon_skin" and context.site == "scalp" and context.stencil == "none":
            assert rule.name == "constellation_scalp"
            assert modes == {
                **dict.fromkeys(DEFAULT_MODES, "off"),
                "body_pose": "shadow",
                "head_pose": "shadow",
                "constellation": "fused",
            }
        else:
            assert rule is profiles.rules[-1]
            assert rule.match == {}
            assert modes == DEFAULT_MODES


def test_constellation_scalp_profile_fuses_without_a_stencil_for_concrete_tools():
    profiles = catalogue.load_profiles()
    modes, rule = profiles.resolve(Context("silicon_skin", "scalp", "ink", "none", "rotary_pen"))
    assert rule.name == "constellation_scalp"
    assert modes["constellation"] == "fused"
    assert modes["wrist_tags"] == "off"
    assert modes["overhead_tags"] == "off"


def test_first_matching_rule_can_fuse_replay_evidence(tmp_path):
    hover = {
        "name": "hover", "match": {"site": "forearm", "contact": "hover"},
        "modes": {**DEFAULT_MODES, "skin_dense": "fused"},
    }
    profiles = catalogue.load_profiles(_profile_file(tmp_path, hover, DEFAULT_RULE))
    modes, rule = profiles.resolve(FOREARM_HOVER)
    assert rule.name == "hover"
    assert modes == hover["modes"]
    assert profiles.resolve(Context("human_skin", "forearm", "ink"))[0] == DEFAULT_MODES


def test_load_refuses_fusion_rule_for_unmeasured_probe(tmp_path):
    probe = {
        "name": "probe", "match": {"surface": "human_skin", "site": "forearm", "contact": "probe"},
        "modes": {**dict.fromkeys(DEFAULT_MODES, "off"), "skin_dense": "fused"},
    }
    with pytest.raises(ValueError, match=r"probe: no measured context .*skin_dense"):
        catalogue.load_profiles(_profile_file(tmp_path, probe, DEFAULT_RULE))


def test_load_refuses_fusion_when_the_context_has_only_other_trackers_evidence(tmp_path):
    too_broad = {**DEFAULT_RULE, "modes": {**DEFAULT_MODES, "skin_dense": "fused"}}
    with pytest.raises(ValueError, match=r"skin_dense has no measurement .*mount"):
        catalogue.load_profiles(_profile_file(tmp_path, too_broad))


def test_resolve_refuses_fusion_for_unprinted_or_unmeasured_baseline_context():
    profiles = catalogue.load_profiles()
    with pytest.raises(ValueError, match=r"wrist_tags needs a print"):
        profiles.resolve(Context("human_skin", "forearm", "probe", "none", "ultrasound_probe"))
    with pytest.raises(ValueError, match=r"wrist_tags needs a print"):
        profiles.resolve(Context("human_skin", "forearm", "hover", "none", "rotary_pen"))
    with pytest.raises(ValueError, match=r"wrist_tags has no measurement .*probe"):
        profiles.resolve(Context("human_skin", "forearm", "probe", "mini-36h11", "ultrasound_probe"))
    with pytest.raises(ValueError, match=r"wrist_tags has no measurement .*paper"):
        profiles.resolve(Context("paper", "mount", "hover", "mini-36h11", "rotary_pen"))


@pytest.mark.parametrize("context", [
    Context("human_skin", "forearm", "hover", "mini-36h11", "rotary_pen"),
    Context("human_skin", "forearm", "ink", "mini-36h11", "rotary_pen"),
    Context("silicon_skin", "mount", "hover", "mini-36h11", "rotary_pen"),
    Context("silicon_skin", "mount", "ink", "silicone", "rotary_pen"),
    Context("silicon_skin", "bottle", "hover", "mini-36h11", "rotary_pen"),
    Context("human_skin", "forearm", "hover", "mini-36h11", "ipl_handpiece"),
    Context("human_skin", "unknown", "hover", "mini-36h11", "rotary_pen"),
], ids=[
    "forearm-hover", "forearm-ink", "mount-hover", "mount-ink",
    "bottle-hover", "contour-handpiece", "unknown-site",
])
def test_default_resolves_concrete_printed_session_contexts_without_inventing_sigma(context):
    trackers = catalogue.load()
    profiles = catalogue.load_profiles(trackers=trackers)
    modes, rule = profiles.resolve(context)
    assert rule.name == "default"
    assert modes == DEFAULT_MODES
    assert trackers["wrist_tags"].sigma_m(context) is None


def test_load_refuses_shadowed_fusing_rule(tmp_path):
    shadowed = {
        "name": "shadowed_mount_skin", "match": {"site": "mount"},
        "modes": {**dict.fromkeys(DEFAULT_MODES, "off"), "skin_dense": "fused"},
    }
    with pytest.raises(ValueError, match=r"shadowed_mount_skin: no measured context .*skin_dense"):
        catalogue.load_profiles(_profile_file(tmp_path, DEFAULT_RULE, shadowed))


def test_concrete_candidate_measurement_does_not_break_default_profile(tmp_path):
    raw = yaml.safe_load(catalogue.PATH.read_text())
    raw["skin_dense"]["measured_on"].append({
        "surface": "human_skin", "site": "forearm", "contact": "hover",
        "stencil": "mini-36h11", "tool": "rotary_pen", "evidence": "replay",
    })
    path = tmp_path / "trackers.yaml"
    path.write_text(yaml.safe_dump(raw))
    trackers = catalogue.load(path)
    modes, rule = catalogue.load_profiles(trackers=trackers).resolve(
        Context("human_skin", "forearm", "hover", "mini-36h11", "rotary_pen"),
    )
    assert rule.name == "default"
    assert modes == DEFAULT_MODES


def test_baseline_sim_only_tracker_still_requires_simulator_opt_in(tmp_path):
    raw = yaml.safe_load(catalogue.PATH.read_text())
    for row in raw["wrist_tags"]["measured_on"]:
        row["evidence"] = "sim"
    path = tmp_path / "trackers.yaml"
    path.write_text(yaml.safe_dump(raw))
    trackers = catalogue.load(path)
    with pytest.raises(ValueError, match=r"wrist_tags has only sim evidence"):
        catalogue.load_profiles(trackers=trackers)
    modes, _ = catalogue.load_profiles(trackers=trackers, simulator=True).resolve(
        Context("silicon_skin", "mount", "hover", "mini-36h11", "rotary_pen"),
    )
    assert modes["wrist_tags"] == "fused"


def test_baseline_sim_only_contact_does_not_carry_over_to_rig(tmp_path):
    raw = yaml.safe_load(catalogue.PATH.read_text())
    raw["wrist_tags"]["measured_on"].append({
        "surface": "human_skin", "site": "forearm", "contact": "probe",
        "stencil": "mini-36h11", "tool": "ultrasound_probe", "evidence": "sim",
    })
    path = tmp_path / "trackers.yaml"
    path.write_text(yaml.safe_dump(raw))
    trackers = catalogue.load(path)
    probe_shadow = {
        "name": "probe_shadow", "match": {"contact": "probe", "stencil": "mini-36h11"},
        "modes": {**dict.fromkeys(DEFAULT_MODES, "off"), "wrist_tags": "shadow"},
    }
    probe_fuse = {
        "name": "probe_fuse", "match": {"contact": "probe"},
        "modes": {**dict.fromkeys(DEFAULT_MODES, "off"), "wrist_tags": "fused"},
    }
    wrist_only_default = {
        "name": "default", "match": {},
        "modes": {**dict.fromkeys(DEFAULT_MODES, "off"), "wrist_tags": "fused"},
    }
    rig_profiles = catalogue.load_profiles(
        _profile_file(tmp_path, probe_shadow, wrist_only_default), trackers=trackers,
    )
    assert rig_profiles.resolve(
        Context("human_skin", "forearm", "probe", "mini-36h11", "ultrasound_probe"),
    )[0]["wrist_tags"] == "shadow"
    with pytest.raises(ValueError, match=r"wrist_tags has no measurement"):
        rig_profiles.resolve(Context("human_skin", "forearm", "probe", "forearm-36h11", "ultrasound_probe"))
    with pytest.raises(ValueError, match=r"wrist_tags has only sim evidence"):
        catalogue.load_profiles(_profile_file(tmp_path, probe_fuse, DEFAULT_RULE), trackers=trackers)
    sim_profiles = catalogue.load_profiles(
        _profile_file(tmp_path, probe_fuse, DEFAULT_RULE), trackers=trackers, simulator=True,
    )
    assert sim_profiles.resolve(Context("human_skin", "forearm", "probe", "forearm-36h11", "ultrasound_probe"))[0]["wrist_tags"] == "fused"


def test_load_refuses_a_catalogue_context_with_no_matching_rule(tmp_path):
    forearm = {**DEFAULT_RULE, "match": {"site": "forearm"}}
    with pytest.raises(ValueError, match=r"no rule matches .*mount"):
        catalogue.load_profiles(_profile_file(tmp_path, forearm))


def test_resolve_refuses_a_requested_context_with_no_matching_rule(tmp_path):
    ink = {**DEFAULT_RULE, "name": "ink", "match": {"contact": "ink"}}
    hover = {**DEFAULT_RULE, "name": "hover", "match": {"contact": "hover"}}
    profiles = catalogue.load_profiles(_profile_file(tmp_path, ink, hover))
    with pytest.raises(ValueError, match=r"no rule matches .*probe"):
        profiles.resolve(Context("human_skin", "forearm", "probe"))


def test_shadow_needs_no_measurement(tmp_path):
    probe = {
        "name": "probe", "match": {"contact": "probe", "stencil": "none", "tool": "ultrasound_probe"},
        "modes": {**dict.fromkeys(DEFAULT_MODES, "off"), "skin_dense": "shadow"},
    }
    profiles = catalogue.load_profiles(_profile_file(tmp_path, probe, DEFAULT_RULE))
    modes, rule = profiles.resolve(Context("human_skin", "forearm", "probe", "none", "ultrasound_probe"))
    assert rule.name == "probe"
    assert modes == probe["modes"]


@pytest.mark.parametrize("edit, why", [
    ({"match": {"substrate": "human_skin"}}, "match must map context fields"),
    ({"match": {"tool": []}}, "invalid context pattern value"),
    ({"match": {"site": None}}, "invalid context pattern value"),
    ({"match": {"site": "   "}}, "invalid context pattern value"),
    ({"match": {"contact": "laser"}}, "invalid context pattern value"),
    ({"match": {"surface": "paper"}}, "unknown surface"),
    ({"modes": {"skin_dense": "shadow"}}, "modes must name every catalogue tracker"),
    ({"modes": {**DEFAULT_MODES, "unknown_tracker": "off"}}, "modes must name every catalogue tracker"),
    ({"modes": {**DEFAULT_MODES, "skin_dense": "enabled"}}, "each mode must be"),
    ({"name": ""}, "needs a nonempty name"),
    ({"unexpected": 42}, "each rule needs name, match and modes"),
], ids=[
    "field", "value", "none-site", "blank-site", "invalid-contact", "unknown-surface",
    "missing-tracker", "unknown-tracker", "mode", "name", "rule-shape",
])
def test_load_refuses_invalid_rule(tmp_path, edit, why):
    with pytest.raises(ValueError, match=why):
        catalogue.load_profiles(_profile_file(tmp_path, {**DEFAULT_RULE, **edit}))


@pytest.mark.parametrize("raw, why", [
    ({"schema_version": 2, "rules": [DEFAULT_RULE]}, "expected schema_version"),
    ({"schema_version": 1, "rules": []}, "expected an ordered, nonempty list"),
], ids=["version", "empty"])
def test_load_refuses_invalid_profile_document(tmp_path, raw, why):
    path = tmp_path / "tracking-profiles.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=why):
        catalogue.load_profiles(path)


@pytest.fixture
def measured_probe(tmp_path):
    raw = yaml.safe_load(catalogue.PATH.read_text())
    raw["skin_dense"]["measured_on"].append({
        "surface": "human_skin", "site": "forearm", "contact": "probe",
        "stencil": "none", "tool": "ultrasound_probe", "evidence": "sim",
    })
    path = tmp_path / "trackers.yaml"
    path.write_text(yaml.safe_dump(raw))
    probe = {
        "name": "probe", "match": {"contact": "probe"},
        "modes": {**dict.fromkeys(DEFAULT_MODES, "off"), "skin_dense": "fused"},
    }
    return catalogue.load(path), _profile_file(tmp_path, probe, DEFAULT_RULE)


def test_sim_measurement_requires_simulator_opt_in(measured_probe):
    trackers, path = measured_probe
    with pytest.raises(ValueError, match=r"skin_dense has only sim evidence"):
        catalogue.load_profiles(path, trackers=trackers)
    modes, rule = catalogue.load_profiles(path, trackers=trackers, simulator=True).resolve(
        Context("human_skin", "forearm", "probe", "none", "ultrasound_probe"),
    )
    assert rule.name == "probe"
    assert modes["skin_dense"] == "fused"


@pytest.mark.parametrize("stencil, tool", [
    ("mini-36h11", "ultrasound_probe"),
    ("none", "rotary_pen"),
])
def test_fusion_matches_the_measured_stencil_and_tool(measured_probe, stencil, tool):
    trackers, path = measured_probe
    profiles = catalogue.load_profiles(path, trackers=trackers, simulator=True)
    with pytest.raises(ValueError, match=r"skin_dense has no measurement"):
        profiles.resolve(Context("human_skin", "forearm", "probe", stencil, tool))


@pytest.mark.parametrize("extra", [
    {"stencil": "none"},
    {"tool": "rotary_pen"},
    {"stencil": "mini-36h11", "tool": "rotary_pen"},
], ids=["stencil-none", "tool-rotary-pen", "concrete-pair"])
def test_unspecified_evidence_does_not_authorize_new_tracker_on_concrete_fields(tmp_path, extra):
    hover_skin = {
        "name": "hover_skin", "match": {"site": "forearm", "contact": "hover"},
        "modes": {**dict.fromkeys(DEFAULT_MODES, "off"), "skin_dense": "fused"},
    }
    profiles = catalogue.load_profiles(_profile_file(tmp_path, hover_skin, DEFAULT_RULE))
    context = Context("human_skin", "forearm", "hover", **extra)
    with pytest.raises(ValueError, match=r"skin_dense has no measurement"):
        profiles.resolve(context)

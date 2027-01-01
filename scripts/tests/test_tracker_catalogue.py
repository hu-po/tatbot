"""The tracker catalogue says only what was measured, and its fused entries say what the page filter runs."""

import pytest
import tracker_catalogue as catalogue
import yaml
from tracker_catalogue import Context

DEFAULT_MODES = {
    "wrist_tags": "off", "overhead_tags": "off", "body_pose": "shadow", "head_pose": "shadow",
    "constellation": "fused",
    "skin_dense": "off", "tattoo_ink_dense": "off", "skin_sift": "off",
}
HUMAN_SKIN_MODES = {**DEFAULT_MODES, "constellation": "shadow"}
HUMAN_SKIN_RULE = {"name": "human_skin", "match": {"surface": "human_skin"}, "modes": HUMAN_SKIN_MODES}
DEFAULT_RULE = {"name": "default", "match": {}, "modes": DEFAULT_MODES}


def _profile_file(tmp_path, *rules):
    path = tmp_path / "tracking-profiles.yaml"
    path.write_text(yaml.safe_dump({"schema_version": 1, "rules": list(rules)}))
    return path


def test_load_refuses_fusion_rule_for_unmeasured_probe(tmp_path):
    probe = {
        "name": "probe", "match": {"surface": "human_skin", "site": "forearm", "contact": "probe"},
        "modes": {**dict.fromkeys(DEFAULT_MODES, "off"), "skin_dense": "fused"},
    }
    with pytest.raises(ValueError, match=r"probe: no measured context .*skin_dense"):
        catalogue.load_profiles(_profile_file(tmp_path, probe, HUMAN_SKIN_RULE, DEFAULT_RULE))


def test_baseline_sim_only_contact_does_not_carry_over_to_rig(tmp_path):
    raw = yaml.safe_load(catalogue.PATH.read_text())
    raw["wrist_tags"]["measured_on"].append({
        "surface": "human_skin", "site": "forearm", "contact": "probe",
        "tool": "ultrasound_probe", "evidence": "sim",
    })
    path = tmp_path / "trackers.yaml"
    path.write_text(yaml.safe_dump(raw))
    trackers = catalogue.load(path)
    probe_shadow = {
        "name": "probe_shadow", "match": {"contact": "probe", "site": "forearm"},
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
        Context("human_skin", "forearm", "probe", "ultrasound_probe"),
    )[0]["wrist_tags"] == "shadow"
    with pytest.raises(ValueError, match=r"wrist_tags has no measurement"):
        rig_profiles.resolve(Context("human_skin", "scalp", "probe", "ultrasound_probe"))
    with pytest.raises(ValueError, match=r"wrist_tags has only sim evidence"):
        catalogue.load_profiles(_profile_file(tmp_path, probe_fuse, HUMAN_SKIN_RULE, DEFAULT_RULE), trackers=trackers)
    sim_profiles = catalogue.load_profiles(
        _profile_file(tmp_path, probe_fuse, HUMAN_SKIN_RULE, DEFAULT_RULE), trackers=trackers, simulator=True,
    )
    assert sim_profiles.resolve(Context("human_skin", "scalp", "probe", "ultrasound_probe"))[0]["wrist_tags"] == "fused"

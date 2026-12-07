"""The v7 placement reader and the source art it embeds, read with no Node bridge."""

from __future__ import annotations

import copy
import json

import pytest
from tatbot_contracts.canonical import canonical_digest
from tatbot_surface.contracts import (
    ContractError,
    load_placement,
    validate_placement,
)
from tatbot_surface.repo import repo_root

EXAMPLES = repo_root() / "config" / "inkmap" / "examples"
DESIGNS = repo_root() / "config" / "sim2" / "acquired"


def _design(name: str) -> dict:
    return json.loads((DESIGNS / name / "artwork.json").read_text())


def test_v7_placement_loads_and_old_schemas_are_generically_unsupported():
    placement = load_placement(EXAMPLES / "forearm-placement-v7.json")
    assert placement["placements"][0]["anchor"]["face"] == 7753
    for version in (1, 2, 3, 4, 5, 6):
        old = copy.deepcopy(placement)
        old["schema_version"] = version
        with pytest.raises(ContractError, match="unsupported schema/model"):
            validate_placement(old)
    broken = copy.deepcopy(placement)
    broken["body"]["topology_sha256"] = "0" * 64
    with pytest.raises(ContractError, match="unsupported schema/model"):
        validate_placement(broken)
    off_body = copy.deepcopy(placement)
    off_body["placements"][0]["anchor"]["face"] = 36_108
    with pytest.raises(ContractError, match=r"anchor.face must be in \[0,36108\)"):
        validate_placement(off_body)


def test_reader_refuses_two_placements_with_the_same_id():
    document = load_placement(EXAMPLES / "forearm-placement-v7.json")
    first = document["placements"][0]
    document["placements"] = [first, {**first, "mirror": not first["mirror"]}]
    with pytest.raises(ContractError, match="duplicate placement id"):
        validate_placement(document)


def test_one_design_can_be_placed_100_times_but_not_101():
    document = load_placement(EXAMPLES / "forearm-placement-v7.json")
    first = document["placements"][0]
    document["placements"] = [{**first, "id": str(index)} for index in range(100)]
    assert validate_placement(document) is document
    document["placements"].append({**first, "id": "one-more"})
    with pytest.raises(ContractError, match="100 placements"):
        validate_placement(document)


@pytest.fixture
def resolved_placement():
    resolved = load_placement(EXAMPLES / "forearm-placement-v7.json")
    item = resolved["placements"][0]
    corpus = json.loads((EXAMPLES / "inklang" / "corpus-v1.json").read_text())
    resolution = next(
        case["expected"] for case in corpus["cases"]
        if case["id"] == "mhr-soma-v1:leaf:left:forearm"
    )
    item["anchor"] = copy.deepcopy(resolution["anchor"])
    item["language"] = {
        "sentence": "a line on the left forearm",
        "program": {},
        "resolution": copy.deepcopy(resolution),
    }
    return resolved


def test_placement_resolution_provenance_must_match_anchor_and_body(resolved_placement):
    assert validate_placement(resolved_placement) is resolved_placement
    item = resolved_placement["placements"][0]
    item["language"]["resolution"]["anchor"]["face"] += 1
    with pytest.raises(ContractError, match="resolution is inconsistent"):
        validate_placement(resolved_placement)


def test_resolved_face_accepts_equal_integral_float(resolved_placement):
    item = resolved_placement["placements"][0]
    item["anchor"]["face"] = 1
    item["language"]["resolution"]["anchor"]["face"] = 1.0
    assert validate_placement(resolved_placement) is resolved_placement


@pytest.mark.parametrize(("key", "value"), [
    ("face", True),
    ("barycentric", [True, 0, 0]),
    pytest.param("barycentric", [10**400, 0, 0], id="oversized-weight"),
])
def test_resolved_anchor_refuses_invalid_components(resolved_placement, key, value):
    item = resolved_placement["placements"][0]
    item["anchor"] = {"face": 1, "barycentric": [1, 0, 0]}
    item["language"]["resolution"]["anchor"] = {**item["anchor"], key: value}
    with pytest.raises(ContractError, match="placement file:"):
        validate_placement(resolved_placement)


def test_site_uv_refuses_oversized_integer():
    doc = load_placement(EXAMPLES / "forearm-placement-v7.json")
    doc["placements"][0]["site"] = {"id": "forearm", "lexicon": "0.4", "uv": [10**400, 0]}
    with pytest.raises(ContractError, match=r"site\.uv"):
        validate_placement(doc)


@pytest.mark.parametrize(("field", "value", "pattern"), [
    pytest.param("rotation_rad", 10**400, r"rotation_rad", id="rotation-rad"),
    pytest.param("size_mm", [10**400, 10], r"size_mm", id="size-mm"),
])
def test_placement_numeric_fields_refuse_oversized_integers_as_contract_error(field, value, pattern):
    doc = load_placement(EXAMPLES / "forearm-placement-v7.json")
    doc["placements"][0][field] = value
    with pytest.raises(ContractError, match=pattern):
        validate_placement(doc)


@pytest.mark.skipif(not DESIGNS.is_dir(), reason="needs the simulator's acquired artwork")
def test_embedded_generated_designs_must_be_present_and_valid():
    placement = load_placement(EXAMPLES / "forearm-placement-v7.json")
    placement["placements"][0]["design_id"] = "gen-orbit"
    with pytest.raises(ContractError, match="gen-orbit is not embedded"):
        validate_placement(placement)
    placement["designs"]["gen-orbit"] = copy.deepcopy(placement["designs"]["ring"])
    assert validate_placement(placement) is placement
    placement["designs"]["gen-orbit"]["art_px"][2] += 1
    with pytest.raises(ContractError, match="content digest differs"):
        validate_placement(placement)
    stroke = copy.deepcopy(placement)
    stroke["designs"]["gen-orbit"] = _design("triskele")
    with pytest.raises(ContractError, match="expected fields"):
        validate_placement(stroke)
    bad_base64 = copy.deepcopy(placement)
    bad_base64["designs"]["ring"]["image"]["data_base64"] = 123
    bad_base64["designs"]["ring"]["content_sha256"] = canonical_digest(bad_base64["designs"]["ring"])
    with pytest.raises(ContractError, match=r"designs\[ring\]"):
        validate_placement(bad_base64)


def test_placement_refuses_null_or_malformed_optional_fields():
    base = load_placement(EXAMPLES / "forearm-placement-v7.json")

    null_designs = copy.deepcopy(base)
    null_designs["designs"] = None
    with pytest.raises(ContractError, match="designs must be an object"):
        validate_placement(null_designs)

    bad_languages = [
        None,
        {"sentence": "", "program": {}},
        {"sentence": "on the forearm", "program": {}, "resolution": None},
        {"sentence": "on the forearm", "program": {}, "extra": 1},
        {"sentence": "on the forearm", "program": {}, "intent": "bad"},
        {"sentence": "on the forearm", "program": {}, "consumer_policy": ""},
    ]
    for language in bad_languages:
        doc = copy.deepcopy(base)
        doc["placements"][0]["language"] = language
        with pytest.raises(ContractError):
            validate_placement(doc)

    valid_site = copy.deepcopy(base)
    valid_site["placements"][0]["site"] = {
        "id": "forearm", "lexicon": "0.4", "laterality": "left",
        "aspect": None, "level": "mid", "uv": [0.5, 0.5],
    }
    assert validate_placement(valid_site) is valid_site

    bad_sites = [
        None,
        {},
        {"id": "", "lexicon": "0.4"},
        {"id": "forearm", "lexicon": "0.4", "laterality": "up"},
        {"id": "forearm", "lexicon": "0.4", "aspect": 1},
        {"id": "forearm", "lexicon": "0.4", "level": "top"},
        {"id": "forearm", "lexicon": "0.4", "uv": [1.5, 0.5]},
        {"id": "forearm", "lexicon": "0.4", "uv": [True, 0.5]},
        {"id": "forearm", "lexicon": "0.4", "unknown": 1},
    ]
    for site in bad_sites:
        doc = copy.deepcopy(base)
        doc["placements"][0]["site"] = site
        with pytest.raises(ContractError):
            validate_placement(doc)

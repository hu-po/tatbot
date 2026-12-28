"""Passive contact uses the usual op planner, including its guarded joint and depth limits."""
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_motion import contact
from tatbot_motion.clik import JointLimitError


def test_fan_preflight_keeps_ready_branch_and_stops_at_first_refusal(monkeypatch):
    kin = SimpleNamespace(n=2, lower=np.array([-1., -1.]), upper=np.ones(2), joint_names=["a", "b"])
    seen = []

    def check(op, *, q_seed, **kwargs):
        seen.append(q_seed.tolist())
        if op["id"] == "c":
            raise JointLimitError("guarded b")
        return SimpleNamespace(q=np.array([q_seed, q_seed + .1]), duration_s=1.)

    monkeypatch.setattr(contact.plan, "plan_op", check)
    ops = [{"op": "probe_fan", "id": key} for key in "abcd"]
    setup = {"q_seed": [.2, .6], "kin": kin, "motion": {}, "base_from_page": np.eye(4),
             "heading_rad": .5, "speed_m_s": .006}
    result = contact.preflight_fans(ops, **setup)
    np.testing.assert_allclose(seen, [[.2, .6], [.3, .7], [.4, .8]])
    assert not result["complete"] and result["refused"] == "c" and result["reason"] == "guarded b"
    assert result["rows"][-1]["urdf_margin_rad"] == pytest.approx(.2)
    assert contact.preflight_fans(ops[:2], **setup)["complete"]
    for unsupported in ([], [dict(ops[0], aim_from="x")], [ops[0], dict(ops[1], resource_id="other")]):
        with pytest.raises(ValueError, match="fixed probe"):
            contact.preflight_fans(unsupported, **setup)


def test_recession_retains_gaps_missing_samples_and_real_time():
    trace = [[0, 0, 1], [1, 2, 0], [2, 2, 0]]
    rows = [[10, 0], [10.01, None], [11, -.5]]
    score = contact.stress_contact(rows, 2, trace)
    assert score["windows"] == 2
    assert score["held"] == pytest.approx(.5)
    assert score["worst"] == pytest.approx(1/3)
    assert score["per_pass"] == pytest.approx(2/3)
    assert score["during_fade"] == pytest.approx(2/4.01)
    assert rows[-1][-1] == -.5
    # Motion toward the probe must respect penetration tolerance too.
    tight = contact.stress_contact([[0, -1], [.01, -1]], 2, [[0, 0, 1], [.01, -2, 1]])
    assert tight["during_fade"] == tight["held"] == tight["per_pass"] == .5
    with pytest.raises(ValueError, match="shorter"):
        contact.stress_contact([[0, 0], [3, 0]], 2, trace)


@pytest.mark.parametrize("rows", [[], [[0, 1, 1]], [[0, 1, 1], [0, 2, 1]], [[0, 0, 1], [1, np.nan, .2]],
                                  [[0, 0, 1], [1, 2, 2]]])
def test_reject_bad_contact_traces(rows):
    with pytest.raises(ValueError, match="observations"):
        contact.contact_trace(rows)

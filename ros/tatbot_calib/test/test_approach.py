"""Offline checks for the matched-return experiment."""
from types import SimpleNamespace

import numpy as np
import pytest
from tatbot_calib import approach, program
from tatbot_calib import approach_plan as plan


def test_live_step_rechecks_before_sending_and_logs_a_tripped_move(monkeypatch):
    q = np.zeros(7)
    calls = []
    logged = []

    def goal(pose, view):
        assert view
        calls.append(pose)
        return {"tripped": True}

    rig = SimpleNamespace(joints=lambda: q, safety=SimpleNamespace(machine_off=True), goal=goal)
    cal = SimpleNamespace(rig=rig, log=lambda name, entry: logged.append(entry))
    step = plan.Step(np.eye(4), q, 0)
    monkeypatch.setattr(plan, "checked", lambda *a: q + 0.05)
    with pytest.raises(ValueError, match="departed"):
        approach._move(cal, step, 0)
    assert not calls
    monkeypatch.setattr(plan, "checked", lambda *a: q)
    with pytest.raises(RuntimeError, match="tripped"):
        approach._move(cal, step, 1)
    assert len(calls) == 1 and logged[0]["step"] == 1 and rig.joint_trace is None
    monkeypatch.setattr(program, "_latched", lambda cal: True)
    with pytest.raises(RuntimeError, match="interrupted"):
        approach._land(cal)

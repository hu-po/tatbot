"""`client draw` at a cartridge swap: it waits for the keypad's enter with the new cartridge in, then hands the swap to
its caller (EXIT_SWAPPED, the swap beside the program) instead of drawing with a cartridge nothing measured."""
import json
from types import SimpleNamespace

from tatbot_session import client


def _stopped_at_swap(tmp_path):
    """A run directory whose next op is the 5RL's tool change, left `sent` (the arm landed for it)."""
    run = tmp_path / "run"
    run.mkdir()
    program = {"arm": "xarm", "resources": [{"id": "black_3rl", "tool": {"id": "lutin-3rl-bugpin"}},
                                            {"id": "black_5rl", "tool": {"id": "lutin-5rl-mast"}}],
               "ops": [{"op": "tool_change", "id": "t0000", "resource_id": "black_3rl"},
                       {"op": "stroke", "id": "s0001", "resource_id": "black_3rl", "points_m": [[0, 0], [0.01, 0]]},
                       {"op": "tool_change", "id": "t0002", "resource_id": "black_5rl"}]}
    (run / "program.json").write_text(json.dumps(program))
    rows = [{"t": 1.0 + i, "event": event, "arm": "xarm", "op": op, "index": i} for i, (op, event) in
            enumerate((("t0000", "done"), ("s0001", "done"), ("t0002", "sent")))]
    (run / "ledger.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return run, program


def test_a_draw_landed_for_another_cartridge_hands_the_swap_back_after_enter(tmp_path, monkeypatch):
    run, program = _stopped_at_swap(tmp_path)
    monkeypatch.setattr(client.config, "load_stack", lambda: {"keypad": {"port": 7644}})
    result = SimpleNamespace(done=2, skipped=0, uncertain=[], run_id="R1", run_dir=str(run), message="landed")
    goals = []
    monkeypatch.setattr(client, "_run_goal", lambda node, kind, name, goal, feedback: goals.append(goal)
                        or (False, result, False))
    entered = []
    monkeypatch.setattr(client, "_enter", lambda node, arm: entered.append(arm) or True)
    sent = tmp_path / "program-20261120T000000Z.json"
    sent.write_text(json.dumps(program))
    args = SimpleNamespace(program=str(sent), arm="", from_op="", run_id="", sheet_at="")
    assert client._draw(None, args) == client.EXIT_SWAPPED
    assert entered == ["xarm"] and len(goals) == 1   # no resume here: the caller measures the cartridge first
    swap = json.loads(sent.with_suffix(".swap.json").read_text())
    assert swap == {"arm": "xarm", "op": "t0002", "resource_id": "black_5rl", "tool": "lutin-5rl-mast", "run_id": "R1"}
    monkeypatch.setattr(client, "_enter", lambda node, arm: False)   # Ctrl-C at the wait: resumed by hand
    assert client._draw(None, args) == 1


def test_a_rinse_cut_short_is_no_swap_and_the_arm_is_not_held_for_the_keypad(tmp_path, monkeypatch):
    """2026-11-21: a controller trip in the rinse cup ended the run at its rinse-first tool change, left `sent`; the
    client asked for the 7RL already in the mount and held the arm in the cup for Fn+Enter."""
    run, program = _stopped_at_swap(tmp_path)
    program["resources"][1]["activation"] = {"method": "rinse", "slot": "rinse_cup", "ink_id": "water"}
    (run / "program.json").write_text(json.dumps(program))
    monkeypatch.setattr(client.config, "load_stack", lambda: {"keypad": {"port": 7644}})
    assert client._swap(str(run)) is None
    result = SimpleNamespace(done=2, skipped=0, uncertain=[], run_id="R1", run_dir=str(run),
                             message="xarm: error: cap withdrawal needs the arm unlatched")
    monkeypatch.setattr(client, "_run_goal", lambda node, kind, name, goal, feedback: (False, result, False))
    monkeypatch.setattr(client, "_enter", lambda node, arm: (_ for _ in ()).throw(AssertionError("waited for enter")))
    args = SimpleNamespace(program="", arm="", from_op="", run_id="", sheet_at="")
    assert client._draw(None, args) == 1

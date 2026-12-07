import base64
import copy
import json
import math
import sys

import numpy as np
import pytest
from tatbot_surface.pose_replay import (
    BodyReplay,
    catalogue_forearm,
    demo_messages,
    main,
    prepare,
    read_body_replay,
)
from tatbot_surface.tracked import read_body_pose


def test_sparse_replay_preserves_face_order_and_clears_losses():
    messages = list(demo_messages())
    frames = prepare(messages, 100)["frames"]
    assert [(f["time_ms"], f["state"]) for f in frames[4:]] == [
        (400, "gap"),
        (600, "measured"),
        (700, "lost"),
        (800, "measured"),
    ]
    assert frames[0]["roll"]["LeftForeArm"].startswith("landmarks:")
    assert "LeftForeArm" in frames[5]["lost_joints"]
    assert "LeftForeArm" not in frames[7]["lost_joints"]
    assert frames[5]["roll"]["LeftForeArm"] == "lost"
    assert frames[6]["faces"] == frames[6]["xyz"] == ""
    assert frames[7]["roll"]["LeftForeArm"] == "model-start"
    for frame, msg in zip((f for f in frames if f["state"] != "gap"), messages, strict=True):
        truth = read_body_pose(msg)
        np.testing.assert_array_equal(np.frombuffer(base64.b64decode(frame["faces"]), "<u2"), truth.face_ids)
        np.testing.assert_allclose(
            np.frombuffer(base64.b64decode(frame["xyz"]), "<f4").reshape(-1, 3, 3),
            truth.triangles_m,
            atol=1e-7,
        )


def test_sequence_gap_and_long_interval_fail_visible():
    a, b = list(demo_messages())[:2]
    b["seq"] = 2
    assert prepare([a, b], 100)["frames"][1] == {"state": "gap", "time_ms": 50}
    b["seq"] = 1
    b["stamp"]["wall_ns"] *= 5
    assert prepare([a, b], 100)["frames"][1] == {"state": "gap", "time_ms": 100}
    with pytest.raises(ValueError, match="ordered"):
        prepare([b, a], 100)


def test_malformed_envelopes_bool_frame_ms_and_tight_gap_timestamps(tmp_path, monkeypatch):
    msgs = list(demo_messages())
    with pytest.raises(ValueError, match="positive"):
        prepare(msgs[:1], True)
    with pytest.raises(ValueError, match="envelope"):
        prepare([{"stamp": {"wall_ns": 0}, "seq": 0, "payload": None}], 100)

    # CLI exits cleanly with code 2 on non-object payload instead of crashing with AttributeError.
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"stamp": {"wall_ns": 0}, "seq": 0, "payload": None}) + "\n")
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["pose_replay", "--input", str(bad), "--output", str(out)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and not out.exists()

    # Large elapsed time with a tiny delta and huge sequence jump must still emit strictly increasing times.
    m0, m1, m2 = (copy.deepcopy(m) for m in msgs[:3])
    m0["stamp"]["wall_ns"] = 0
    m1["stamp"]["wall_ns"] = 100_000_000_000
    m2["stamp"]["wall_ns"] = 100_000_000_001
    m2["seq"] = 1_000_000_000
    times = [f["time_ms"] for f in prepare([m0, m1, m2], 100)["frames"]]
    assert times == sorted(times) and len(times) == len(set(times))

    # Reuses BODY6 rules: motion_authority=True refuses, and missing v2 start rotation never falls back to landmarks.
    auth = copy.deepcopy(msgs[0])
    auth["payload"]["motion_authority"] = True
    with pytest.raises(ValueError, match="SOMA77"):
        prepare([auth], 100)
    v2 = copy.deepcopy(msgs[1])
    v2["payload"]["joint_rotations_camera_xyzw"][v2["payload"]["joint_names"].index("LeftForeArm")] = None
    assert prepare([v2], 100)["frames"][0]["roll"]["LeftForeArm"] == "lost"

    # Output file is created 0600 and refuses to overwrite an existing file.
    demo_out = tmp_path / "demo.json"
    monkeypatch.setattr(sys, "argv", ["pose_replay", "--demo", "--output", str(demo_out)])
    main()
    assert (demo_out.stat().st_mode & 0o777) == 0o600
    with pytest.raises(SystemExit) as exc2:
        main()
    assert exc2.value.code == 2


def test_body_replay_aligns_clock_and_holds_gaps_and_losses_without_interpolation(tmp_path):
    messages = catalogue_forearm()
    for msg in messages:
        msg["stamp"]["wall_ns"] += 1_800_000_000_500_000_000
    recording = tmp_path / "bodies.jsonl"
    recording.write_text("\n".join(json.dumps(m) for m in messages) + "\n", encoding="utf-8")
    replay = read_body_replay(recording)
    assert (replay.count, replay.calibration_id, replay.observer_epoch, replay.model, replay.synthetic) == (
        5, "catalogue-cal", "synth-1", "catalogue", True
    )
    assert replay.duration_s == pytest.approx(1.6)
    truth = [read_body_pose(m) for m in messages]
    assert (replay.at(-0.25).state, replay.at(-0.25).held, replay.at(-0.25).surface) == ("gap", True, None)
    for at_s, idx in [(0.0, 0), (0.25, 1), (0.6, 2), (1.65, 4)]:
        pose = replay.at(at_s)
        assert (pose.state, pose.held) == ("measured", False)
        np.testing.assert_array_equal(pose.surface.face_ids, truth[idx].face_ids)
        np.testing.assert_array_equal(pose.surface.triangles_m, truth[idx].triangles_m)
    # Sequence gap (seq 1 -> 3), time gap (>0.5 s), and lost turn hold the prior pose without interpolating.
    seq_gap, time_gap, lost_pose = replay.at(0.45), replay.at(1.15), replay.at(1.45)
    assert (seq_gap.state, seq_gap.held) == ("gap", True)
    assert (time_gap.state, time_gap.held) == ("gap", True)
    assert (lost_pose.state, lost_pose.held, lost_pose.reason) == ("lost", True, "arm occludes view")
    np.testing.assert_array_equal(seq_gap.surface.triangles_m, truth[1].triangles_m)
    np.testing.assert_array_equal(time_gap.surface.triangles_m, truth[2].triangles_m)
    np.testing.assert_array_equal(lost_pose.surface.triangles_m, truth[2].triangles_m)
    assert not np.allclose(truth[2].triangles_m, truth[4].triangles_m)
    # Past recording end (>0.5 s after last message) holds the last measured pose.
    tail = replay.at(2.15)
    assert (tail.state, tail.held) == ("gap", True)
    np.testing.assert_array_equal(tail.surface.triangles_m, truth[4].triangles_m)


def test_body_replay_leading_loss_and_validation():
    messages = catalogue_forearm()
    malformed = copy.deepcopy(messages)
    malformed[1]["payload"]["visible"] = []
    with pytest.raises(ValueError, match="visibility"):
        BodyReplay(malformed)
    leading = BodyReplay([messages[3], messages[4]])
    assert (leading.at(0.05).state, leading.at(0.05).held, leading.at(0.05).surface) == ("lost", True, None)
    assert leading.at(0.2).state == "measured" and leading.at(0.2).surface is not None
    with pytest.raises(ValueError, match="empty"):
        BodyReplay([])
    with pytest.raises(ValueError, match="finite"):
        leading.at(True)
    mixed = [copy.deepcopy(messages[0]), copy.deepcopy(messages[1])]
    mixed[1]["payload"]["model"] = "other-model"
    with pytest.raises(ValueError, match="ordered"):
        BodyReplay(mixed)


def test_body_replay_float_boundaries_and_unsupported_measured_turn():
    # Consecutive turns (seq 1 -> 2, 10 ms apart): float roundoff in a + (b - a) < b must not trigger a gap.
    dense = copy.deepcopy(catalogue_forearm()[:3])
    for msg, seq, ns in zip(dense, (0, 1, 2), (0, 3_000_000, 13_000_000), strict=True):
        msg["seq"], msg["stamp"]["wall_ns"] = seq, ns
    rounded = 0.003 + (0.013 - 0.003)
    assert rounded < 0.013
    assert (BodyReplay(dense).at(rounded).state, BodyReplay(dense).at(rounded).held) == ("measured", False)

    # A huge sequence jump over a tiny interval must still treat the sample's own exact timestamp as measured.
    jump = copy.deepcopy(catalogue_forearm()[:3])
    for msg, seq, ns in zip(jump, (0, 1, 1_000_000_000), (0, 100_000_000_000, 100_000_000_001), strict=True):
        msg["seq"], msg["stamp"]["wall_ns"] = seq, ns
    replay = BodyReplay(jump)
    assert (replay.at(100.0).state, replay.at(100.0).held) == ("measured", False)
    assert (replay.at(math.nextafter(100.0, math.inf)).state, replay.at(math.nextafter(100.0, math.inf)).held) == (
        "gap", True
    )

    # A measured turn with no supported forearm replaces the previous limb rather than holding it.
    unseen = copy.deepcopy(catalogue_forearm()[:2])
    unseen[1]["payload"]["visible"] = [False] * 77
    pose = BodyReplay(unseen).at(0.25)
    assert (pose.state, pose.held, pose.surface.face_ids.size) == ("measured", False, 0)

    # Non-catalogue recordings from non-synthetic producers are not marked synthetic.
    recorded = copy.deepcopy(catalogue_forearm()[:1])
    recorded[0]["payload"]["model"] = "gem-x-v1"
    recorded[0]["producer"]["node"] = "observer"
    assert BodyReplay(recorded).synthetic is False

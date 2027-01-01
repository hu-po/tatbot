"""The arm state the fleet bus carries, in the envelope a bus consumer decodes."""
import json

import numpy as np
from tatbot_bridge import arm_state

WANTED = ("xarm/joint_a", "xarm/joint_b")


def test_the_message_is_a_bus_envelope_that_grants_nothing():
    joints = arm_state.arm_joints(list(WANTED), [0.1, 0.2], [0.0, 0.0], WANTED)
    pose = np.eye(4)
    pose[:3, 3] = [0.1, 0.2, 0.3]
    body = arm_state.payload("xarm", joints, [{"frame": "xarm/link1", "parent": "xarm/base_link", "pose": pose}],
                             "world", None)
    data = arm_state.message(body, {"node": "n", "pid": 1, "run_id": "r", "sha": "s"}, 7, 1_790_000_000_000_000_001)
    envelope = json.loads(data)
    assert set(envelope) == {"schema", "producer", "seq", "stamp", "payload"}       # tatbot_bus::Envelope, no more
    assert envelope["schema"] == arm_state.SCHEMA and envelope["seq"] == 7
    assert envelope["stamp"] == {"mono_ns": 0, "wall_ns": 1_790_000_000_000_000_001, "basis": arm_state.BASIS}
    payload = envelope["payload"]
    assert payload["motion_authority"] is False and payload["frame"] == "world" and payload["safety"] is None
    assert payload["links"] == [{"frame": "xarm/link1", "parent": "xarm/base_link",
                                 "pose": [[1, 0, 0, 0.1], [0, 1, 0, 0.2], [0, 0, 1, 0.3], [0, 0, 0, 1]]}]
    assert arm_state.topic("xarm") == "tatbot/arm/xarm/state"

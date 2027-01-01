"""The shared reading format used by session, stream, replay and simulator trackers."""
import io
import json
from dataclasses import asdict

import pytest
import schemas
import track_reading as reading
import tracker_catalogue as catalogue

MATRIX = [[0, -1, 0, 0.01], [1, 0, 0, -0.02], [0, 0, 1, 0.03], [0, 0, 0, 1]]
CONTEXT = catalogue.Context("silicon_skin", "mount", "hover", "rotary_pen")
POSE = {"frame": "wrist_1", "matrix": MATRIX}
INTERVAL = {"frame": "base", "t0": 0.5, "t1": 2.75}
PLANAR = {**INTERVAL, "slide_m": [0.004, -0.002], "turn_rad": 0.03}
SPATIAL = {**INTERVAL, "matrix": MATRIX}
JOINTS = {"joint_set": "soma", "t": 2.75}


@pytest.fixture(scope="module")
def trackers():
    return catalogue.load()


def row(**updates):
    return {
        "schema": schemas.TRACK_READING, "t": 2.75, "tracker": "wrist_tags", "mode": "fused",
        "measures": "print_pose", "reference": "absolute", "value": POSE,
        "sigma_m": 0.0003, "count": 6, "context": asdict(CONTEXT), "ran": "session", **updates,
    }


@pytest.mark.parametrize("tracker,measures,reference,value,mode,ran", [
    ("wrist_tags", "print_pose", "absolute", POSE, "fused", "session"),
    ("overhead_tags", "print_motion", "since_setup", PLANAR, "fused", "session"),
    ("skin_dense", "skin_motion", "between_frames", SPATIAL, "shadow", "post_run"),
    ("body_pose", "limb_pose", "absolute", JOINTS, "shadow", "stream"),
])
def test_round_trip(trackers, tracker, measures, reference, value, mode, ran):
    expected = row(tracker=tracker, measures=measures, reference=reference, value=value, mode=mode, ran=ran)
    assert trackers[tracker].sigma_m(CONTEXT) is None  # a concrete context without an exact measurement
    if ran in ("post_run", "stream"):
        expected["context"] = asdict(catalogue.Context("human_skin", "forearm", "hover"))
    if tracker == "overhead_tags":
        expected["sigma_rad"] = 0.005
    if tracker == "body_pose":
        expected["sigma_m"] = None
    stream = io.StringIO()
    reading.write_reading(stream, {k: v for k, v in expected.items() if k != "schema"}, trackers)
    assert stream.getvalue().endswith("\n")
    assert stream.getvalue().count("\n") == 1
    assert json.loads(stream.getvalue()) == expected
    stream.seek(0)
    assert list(reading.read_readings(stream, trackers)) == [expected]
    assert schemas.is_schema(expected, schemas.TRACK_READING, measures)
    assert schemas.stamp(schemas.TRACK_READING, measures) == {"schema": expected["schema"], "measures": measures}


def test_truncated_tail_and_bad_lines(trackers):
    good = json.dumps(row()) + "\n"
    bad_schema = json.dumps({k: v for k, v in row().items() if k != "schema"})
    # Valid rows yield lazily before a schema error on line 2.
    rows = reading.read_readings([good, bad_schema], trackers)
    assert next(rows) == row()
    with pytest.raises(ValueError, match="reading line 2: .*schema"):
        next(rows)
    # A crashed run's partial last line without a trailing newline is skipped by default.
    assert list(reading.read_readings(io.StringIO(good + '{"schema":"tatbot'), trackers)) == [row()]
    assert list(reading.read_readings(io.StringIO('{"partial'), trackers)) == []
    assert list(reading.read_readings(io.StringIO(""), trackers)) == []
    # Strict mode rejects the truncated tail.
    with pytest.raises(ValueError, match="reading line 2:"):
        list(reading.read_readings(io.StringIO(good + "{"), trackers, allow_truncated_tail=False))
    # A newline-terminated malformed line at EOF or a malformed line in the middle is always refused.
    with pytest.raises(ValueError, match="reading line 2:"):
        list(reading.read_readings(io.StringIO(good + "{\n"), trackers))
    with pytest.raises(ValueError, match="reading line 2:"):
        list(reading.read_readings([good, "{", good], trackers))
    # Non-finite JSON constants at EOF are never mistaken for a truncated tail.
    nan_tail = json.dumps(row(t=float("nan")))
    with pytest.raises(ValueError, match="reading line 2: .*non-finite JSON constant"):
        list(reading.read_readings([good, nan_tail], trackers))

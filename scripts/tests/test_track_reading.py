"""The shared reading format used by session, stream, replay and simulator trackers."""
import io
import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import schemas
import track_reading as reading
import tracker_catalogue as catalogue

MATRIX = [[0, -1, 0, 0.01], [1, 0, 0, -0.02], [0, 0, 1, 0.03], [0, 0, 0, 1]]
CONTEXT = catalogue.Context("silicon_skin", "mount", "hover", "mini-36h11", "rotary_pen")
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
    ("overhead_tags", "print_motion", "since_setup", SPATIAL, "shadow", "stream"),
    ("skin_dense", "skin_motion", "between_frames", SPATIAL, "shadow", "post_run"),
    ("tattoo_ink_dense", "skin_motion", "between_frames", PLANAR, "off", "post_run"),
    ("skin_sift", "skin_motion", "between_frames", PLANAR, "shadow", "sim_model"),
    ("body_pose", "limb_pose", "absolute", JOINTS, "shadow", "stream"),
    ("head_pose", "head_pose", "absolute", {"frame": "camera", "matrix": MATRIX}, "shadow", "stream"),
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


def test_readings_follow_the_source_order_and_accept_optional_fields(trackers):
    # Slightly rounded SE(3) rotation (4-decimal rounding) and unknown stencil/tool in session rows are accepted.
    c, s = round(math.cos(0.3), 4), round(math.sin(0.3), 4)
    rounded = [[c, -s, 0.0, 0.01], [s, c, 0.0, -0.02], [0.0, 0.0, 1.0, 0.03], [0, 0, 0, 1]]
    stream = io.StringIO()
    rows = [
        row(t=2.75, sigma_rad=0.03, value={"frame": "wrist_1", "matrix": rounded}),
        row(t=2.0, sigma_m=None, sigma_rad=None, context=asdict(catalogue.Context("human_skin", "forearm", "hover"))),
    ]
    for item in rows:
        reading.write_reading(stream, item, trackers)
    stream.seek(0)
    assert list(reading.read_readings(stream, trackers)) == rows


def refused(item, trackers, message, *, read_message=None):
    stream = io.StringIO()
    with pytest.raises(ValueError, match=message):
        reading.write_reading(stream, item, trackers)
    assert stream.getvalue() == ""
    with pytest.raises(ValueError, match=f"reading line 1: .*{read_message or message}"):
        list(reading.read_readings([json.dumps(item) + "\n"], trackers))


@pytest.mark.parametrize("updates,message,read_message", [
    ({"schema": "unsupported"}, "schema", None),
    ({"extra": 1}, "reading", None),
    ({"tracker": "absent"}, "unknown tracker", None),
    ({"tracker": "   "}, "tracker", None),
    ({"tracker": []}, "tracker", None),
    ({"measures": "skin_motion"}, "measures", None),
    ({"reference": "between_frames"}, "reference", None),
    ({"ran": "replay"}, "ran", None),
    ({"mode": "published"}, "mode", None),
    ({"mode": []}, "mode", None),
    ({"sigma_m": -0.001}, "sigma_m", None),
    ({"sigma_m": True}, "sigma_m", None),
    ({"sigma_rad": -0.01}, "sigma_rad", None),
    ({"sigma_rad": False}, "sigma_rad", None),
    ({"count": -1}, "count", None),
    ({"count": 1.5}, "count", None),
    ({"count": False}, "count", None),
    ({"t": float("nan")}, "finite", "non-finite JSON constant"),
    ({"t": 10**400}, "finite", None),
    ({"value": []}, "print_pose", None),
    ({"value": {"matrix": MATRIX}}, "frame", None),
    ({"value": {**POSE, "frame": ""}}, "frame", None),
    ({"value": {**POSE, "frame": "   "}}, "frame", None),
    ({"value": {**POSE, "matrix": MATRIX[:3]}}, "four rows", None),
    ({"value": {**POSE, "matrix": "abcd"}}, "four rows", None),
    ({"value": {**POSE, "matrix": [MATRIX[0][:3], *MATRIX[1:]]}}, "length 4", None),
    ({"value": {**POSE, "matrix": ["abcd", *MATRIX[1:]]}}, "length 4", None),
    ({"value": {**POSE, "matrix": [*MATRIX[:3], [1, 0, 0, 0]]}}, "homogeneous", None),
    ({"value": {**POSE, "matrix": [[0, False, 0, 1], *MATRIX[1:]]}}, "finite", None),
    ({"value": {**POSE, "matrix": [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]]}}, "orthonormal", None),
    ({"value": {**POSE, "matrix": [[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}}, "orthonormal", None),
    ({"value": {**POSE, "matrix": [[1, 0.2, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}}, "orthonormal", None),
    ({"value": {**POSE, "matrix": [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}}, "proper rotation", None),
    ({"value": PLANAR}, "matrix", None),
    ({"context": []}, "context", None),
    ({"context": {"surface": "silicon_skin"}}, "context", None),
    ({"context": {**asdict(CONTEXT), "evidence": "rig"}}, "context", None),
    ({"context": {**asdict(CONTEXT), "surface": None}}, "context.surface", None),
    ({"context": {**asdict(CONTEXT), "site": " "}}, "context.site", None),
    ({"context": {**asdict(CONTEXT), "contact": "lift"}}, "context.contact", None),
])
def test_invalid_rows_refused_on_both_paths(trackers, updates, message, read_message):
    refused(row(**updates), trackers, message, read_message=read_message)


def test_non_list_containers_and_unsupported_measures_refused(trackers):
    stream = io.StringIO()
    with pytest.raises(ValueError, match="length 2"):
        reading.write_reading(
            stream,
            row(tracker="skin_dense", measures="skin_motion", reference="between_frames",
                value={**PLANAR, "slide_m": (0.0, 0.0)}),
            trackers,
        )
    with pytest.raises(ValueError, match="four rows"):
        reading.write_reading(stream, row(value={**POSE, "matrix": tuple(MATRIX)}), trackers)
    custom = {"other": SimpleNamespace(measures="height_map", reference="absolute")}
    with pytest.raises(ValueError, match="unsupported measures"):
        reading.write_reading(stream, row(tracker="other", measures="height_map", reference="absolute"), custom)
    with pytest.raises(ValueError, match="reading line 1: reading must have fields"):
        list(reading.read_readings(["[]\n"], trackers))


@pytest.mark.parametrize("t,value,message,read_message", [
    (2.75, {**PLANAR, "matrix": MATRIX}, "motion", None),
    (2.75, {k: v for k, v in SPATIAL.items() if k != "t0"}, "t0", None),
    (2.75, {**PLANAR, "slide_m": [0]}, "slide_m", None),
    (2.75, {**PLANAR, "turn_rad": float("inf")}, "turn_rad", "non-finite JSON constant"),
    (2.75, {**SPATIAL, "t0": 4}, "precedes", None),
    (0.25, PLANAR, "outside motion interval", None),
    (3.0, SPATIAL, "outside motion interval", None),
])
def test_motion_shapes_refused(trackers, t, value, message, read_message):
    refused(row(t=t, tracker="skin_dense", measures="skin_motion", reference="between_frames", value=value),
            trackers, message, read_message=read_message)


@pytest.mark.parametrize("value,message", [
    ({"t": 2.75}, "joint_set"),
    ({**JOINTS, "joint_set": []}, "joint_set"),
    ({**JOINTS, "joint_set": "  "}, "joint_set"),
    ({**JOINTS, "t": "2.75"}, "finite"),
])
def test_limb_sample_requires_id_and_time(trackers, value, message):
    refused(row(tracker="body_pose", measures="limb_pose", value=value), trackers, message)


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


def test_schemas_keyed_by_preserves_existing_families_and_refuses_wrong_key():
    assert schemas.stamp(schemas.SURFACE, "live-capture") == {"schema": schemas.SURFACE, "kind": "live-capture"}
    assert schemas.stamp(schemas.RECEIPT, "deployment") == {"schema": schemas.RECEIPT, "kind": "deployment"}
    assert schemas.stamp(schemas.TRACK_READING, "print_pose") == {
        "schema": schemas.TRACK_READING, "measures": "print_pose",
    }
    assert schemas.is_schema({"schema": schemas.SURFACE, "kind": "live-capture"}, schemas.SURFACE, "live-capture")
    assert schemas.is_schema({"schema": schemas.RECEIPT, "kind": "deployment"}, schemas.RECEIPT, "deployment")
    assert not schemas.is_schema({"schema": schemas.TRACK_READING, "kind": "print_pose"},
                                 schemas.TRACK_READING, "print_pose")
    assert not schemas.is_schema({"schema": schemas.SURFACE, "measures": "live-capture"},
                                 schemas.SURFACE, "live-capture")
    assert not schemas.is_schema({"schema": schemas.TRACK_READING, "measures": "unknown"},
                                 schemas.TRACK_READING, "unknown")
    assert not schemas.is_schema(["not", "a", "dict"], schemas.TRACK_READING, "print_pose")
    assert not schemas.is_schema({"schema": 123, "measures": "print_pose"}, schemas.TRACK_READING, "print_pose")
    assert schemas.resolve(schemas.TRACK_READING, "print_pose") == (schemas.TRACK_READING, "print_pose")
    assert schemas.resolve(schemas.TRACK_READING, "unknown") is None
    assert schemas.resolve(schemas.SURFACE, "live-capture") == (schemas.SURFACE, "live-capture")
    assert schemas.resolve(schemas.SURFACE, "unknown") is None


def test_io_with_only_stdlib_and_the_callers_catalogue():
    # -I -S excludes site packages and inherited import paths, as on a bare node.
    program = """
import io, json, sys
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
from track_reading import read_readings, write_reading
row = json.load(sys.stdin)
trackers = {row["tracker"]: SimpleNamespace(measures="print_pose", reference="absolute")}
stream = io.StringIO()
write_reading(stream, row, trackers)
stream.seek(0)
assert list(read_readings(stream, trackers)) == [row]
assert "tracker_catalogue" not in sys.modules
"""
    lib = Path(reading.__file__).parent
    subprocess.run([sys.executable, "-I", "-S", "-c", program, str(lib)], check=True,
                   input=json.dumps(row(tracker="test_tracker")), text=True)

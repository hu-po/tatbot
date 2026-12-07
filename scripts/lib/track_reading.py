"""One JSON line per tracker observation. Both I/O paths validate the same contract.

Readers can rely on schema, t (the observation's own time in seconds), tracker
(catalogue ID), mode, measures, reference, value, sigma_m (per-axis metres or
None), optional sigma_rad (angular uncertainty in radians or None), count
(nonnegative integer), context (all five Context fields; stencil and tool may
be None when unknown) and ran (session, stream, post_run or sim_model). The
caller supplies the catalogue as an ID -> entry mapping with measures and
reference attributes. Uncertainty is the tracker's own statement for this
observation.

print_pose carries {frame, matrix}, mapping print coordinates into frame.
print_motion and skin_motion carry {frame, t0, t1, slide_m, turn_rad} or
{frame, t0, t1, matrix}. Both map a point at t0 to its position at t1, in
the named frame at each time, with t within [t0, t1]. The planar form rotates
about +Z at the origin then adds the XY slide. Matrices are rigid SE(3)
transforms, row-major, acting on column vectors, with translations in metres.
limb_pose carries {joint_set, t}, identifying the joint set and sample time in
its source stream. All times in one row use the same run clock.
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from typing import TextIO

from schemas import TRACK_READING
from tracker_context import CONTEXT_FIELDS, MODES, valid_context_value

_FIELDS = {"schema", "t", "tracker", "mode", "measures", "reference", "value", "sigma_m", "count", "context", "ran"}
_OPTIONAL_FIELDS = {"sigma_rad"}
_RAN = ("session", "stream", "post_run", "sim_model")
_RIGID_TOL = 1e-3


def _fields(name, obj, keys, optional=()):
    if not isinstance(obj, dict):
        raise ValueError(f"{name} must have fields {', '.join(sorted(keys))}")
    present = obj.keys()
    if not keys.issubset(present) or present - keys - set(optional):
        raise ValueError(f"{name} must have fields {', '.join(sorted(keys))}")


def _name(key, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty name")


def _number(key, value):
    if type(value) not in (int, float):
        raise ValueError(f"{key} must be a finite number")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(f"{key} must be a finite number") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{key} must be a finite number")


def _sigma(key, value):
    if value is not None:
        _number(key, value)
        if value < 0:
            raise ValueError(f"{key} must be nonnegative")


def _vector(key, value, length):
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{key} must be an array of length {length}")
    for item in value:
        _number(key, item)


def _check_rigid(value):
    rot = [[float(value[i][j]) for j in range(3)] for i in range(3)]
    for i in range(3):
        for j in range(3):
            dot = sum(rot[k][i] * rot[k][j] for k in range(3))
            if abs(dot - (1.0 if i == j else 0.0)) > _RIGID_TOL:
                raise ValueError("matrix rotation block must be orthonormal")
    det = (
        rot[0][0] * (rot[1][1] * rot[2][2] - rot[1][2] * rot[2][1])
        - rot[0][1] * (rot[1][0] * rot[2][2] - rot[1][2] * rot[2][0])
        + rot[0][2] * (rot[1][0] * rot[2][1] - rot[1][1] * rot[2][0])
    )
    if det <= 0.0:
        raise ValueError("matrix rotation block must be a proper rotation")


def _matrix(value):
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError("matrix must have four rows")
    for row in value:
        _vector("matrix row", row, 4)
    if value[-1] != [0, 0, 0, 1]:
        raise ValueError("matrix must have homogeneous last row [0, 0, 0, 1]")
    _check_rigid(value)


def _motion(value, t):
    keys = {"frame", "t0", "t1"}
    if isinstance(value, dict) and "matrix" in value:
        _fields("motion", value, keys | {"matrix"})
        _matrix(value["matrix"])
    else:
        _fields("motion", value, keys | {"slide_m", "turn_rad"})
        _vector("slide_m", value["slide_m"], 2)
        _number("turn_rad", value["turn_rad"])
    _name("frame", value["frame"])
    _number("t0", value["t0"])
    _number("t1", value["t1"])
    if value["t1"] < value["t0"]:
        raise ValueError("motion t1 precedes t0")
    if not (value["t0"] <= t <= value["t1"]):
        raise ValueError("reading t outside motion interval [t0, t1]")


def _value(measures, value, t):
    if measures in ("print_pose", "head_pose"):
        _fields(measures, value, {"frame", "matrix"})
        _name("frame", value["frame"])
        _matrix(value["matrix"])
    elif measures in ("print_motion", "skin_motion"):
        _motion(value, t)
    elif measures == "limb_pose":
        _fields(measures, value, {"joint_set", "t"})
        _name("joint_set", value["joint_set"])
        _number("joint set t", value["t"])
    else:
        raise ValueError(f"unsupported measures {measures!r}")


def _context(context):
    _fields("context", context, CONTEXT_FIELDS)
    for key, value in context.items():
        if not valid_context_value(key, value):
            raise ValueError(f"invalid context.{key}: {value!r}")


def _check_tracker(row, trackers):
    _name("tracker", row["tracker"])
    tracker = trackers.get(row["tracker"])
    if tracker is None:
        raise ValueError(f"unknown tracker {row['tracker']!r}")
    for key in ("measures", "reference"):
        if row[key] != getattr(tracker, key):
            raise ValueError(f"{row['tracker']}: {key} differs from its catalogue entry")


def _validate(row, trackers):
    _fields("reading", row, _FIELDS, _OPTIONAL_FIELDS)
    if row["schema"] != TRACK_READING:
        raise ValueError(f"expected schema {TRACK_READING}")
    _check_tracker(row, trackers)
    if not isinstance(row["mode"], str) or row["mode"] not in MODES:
        raise ValueError("mode must be off, shadow or fused")
    if row["ran"] not in _RAN:
        raise ValueError(f"ran must be one of {_RAN}")
    _number("t", row["t"])
    _sigma("sigma_m", row["sigma_m"])
    if "sigma_rad" in row:
        _sigma("sigma_rad", row["sigma_rad"])
    if type(row["count"]) is not int or row["count"] < 0:
        raise ValueError("count must be a nonnegative integer")
    _context(row["context"])
    _value(row["measures"], row["value"], row["t"])


def write_reading(stream: TextIO, row: dict, trackers) -> None:
    """Validate and write one row to an open text stream, adding schema if omitted."""
    stamped = {"schema": TRACK_READING, **row}
    _validate(stamped, trackers)
    stream.write(json.dumps(stamped, allow_nan=False, separators=(",", ":")) + "\n")


def _reject_constant(token: str):
    raise ValueError(f"non-finite JSON constant {token!r}")


def read_readings(lines: Iterable[str], trackers, *, allow_truncated_tail: bool = True) -> Iterator[dict]:
    """Yield validated rows in source order. ValueError identifies the first bad line.

    With allow_truncated_tail (the default), a partial final line without a trailing
    newline that fails JSON decoding is skipped so a crashed run's preceding rows remain
    readable.
    """
    iterator = iter(lines)
    try:
        current = next(iterator)
    except StopIteration:
        return
    number = 1
    while True:
        try:
            upcoming = next(iterator)
            has_more = True
        except StopIteration:
            upcoming = None
            has_more = False
        try:
            row = json.loads(current, parse_constant=_reject_constant)
        except json.JSONDecodeError as exc:
            if allow_truncated_tail and not has_more and not current.endswith(("\n", "\r")):
                return
            raise ValueError(f"reading line {number}: {exc}") from exc
        except ValueError as exc:
            raise ValueError(f"reading line {number}: {exc}") from exc
        try:
            _validate(row, trackers)
        except ValueError as exc:
            raise ValueError(f"reading line {number}: {exc}") from exc
        yield row
        if not has_more:
            return
        current = upcoming
        number += 1

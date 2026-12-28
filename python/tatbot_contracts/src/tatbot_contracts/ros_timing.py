"""Measured draw-action attempt durations, including interrupted and resumed attempts.

The existing run event log owns the record. `begin` and `finish` bracket one
attempt on the monotonic clock. The session opens that span with the run and
closes it after `end_goal`, so bag shutdown and a landing accepted during the
goal and carried out on release are inside it. Rows written after `finish`
(plan slow-downs, posture, wrist decode and depth) are not, and neither is the
idle gap before the next attempt. `summarize` adds the recorded durations and
does not infer a phase or a contact time.
"""
from __future__ import annotations

import json
import math
import time
import uuid
from pathlib import Path

SCHEMA = 'tatbot.draw-timing/1'


def begin(run) -> tuple[str, float]:
    attempt = (uuid.uuid4().hex, time.monotonic())
    run.event('draw.attempt.start', attempt=attempt[0])
    return attempt


def finish(run, attempt: tuple[str, float]) -> None:
    run.event('draw.attempt.end', attempt=attempt[0], duration_s=time.monotonic()-attempt[1])


def summarize(path: Path) -> dict:
    """A missing or damaged attempt makes the full duration unknown, never a partial sum."""
    result = {'schema': SCHEMA, 'complete': False, 'duration_s': None, 'attempts': [], 'reason': None}
    try:
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        result['attempts'] = _attempts(rows)
        result.update(complete=True, duration_s=sum(a['duration_s'] for a in result['attempts']))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        result['reason'] = str(error)
    return result


def _attempts(rows: list[dict]) -> list[dict]:
    expected = sum(row.get('kind') in ('run.start', 'run.resume') for row in rows)
    durations = {}
    for row in rows:
        kind = row.get('kind')
        if kind not in ('draw.attempt.start', 'draw.attempt.end'):
            continue
        attempt_id = row['attempt']
        if not isinstance(attempt_id, str) or not attempt_id:
            raise ValueError('invalid draw timing attempt identity')
        if kind == 'draw.attempt.start':
            if attempt_id in durations:
                raise ValueError('duplicate draw timing start')
            durations[attempt_id] = None
            continue

        if attempt_id not in durations or durations[attempt_id] is not None:
            raise ValueError('unmatched or duplicate draw timing end')
        seconds = row['duration_s']
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError('invalid measured draw duration')
        durations[attempt_id] = seconds

    if not durations or len(durations) != expected:
        raise ValueError('draw timing is missing for one or more action attempts')
    if None in durations.values():
        raise ValueError('an unfinished action attempt has unknown duration')
    return [{'id': attempt_id, 'duration_s': seconds} for attempt_id, seconds in durations.items()]

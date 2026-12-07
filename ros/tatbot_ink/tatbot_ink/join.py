"""Paths of one ink drawn one after another, with an endpoint of the next within `join_m` of where the last one ended,
drawn as one pen-down path, the gap between them drawn too (`--join-mm`; off unless asked for).

On the arm every path is a touch of its own: a descent and a lift, a hover over its start, a reading of the print
after it and the travel between. On 2026-11-16 that was about 11.5 s a touch against 0.8 s of drawing: a flow fill
clipped to colour bands under 2 mm wide drew 1,527 strokes of 1.7 mm (median), each beginning 0.7 mm (median) from
where the one before it ended. Joined at the 3RL's 0.9 mm mark the same picture drew in 506 touches, the connectors
running along the bands' edges and adding 0.7% to its inked area.

Only paths that already follow each other in the drawn order are joined, never reordered: the same resource, artwork,
pen, placement and layer, open, with scalar full deposition (`deposition` is None) and of one generation width. The next path is turned around when its far
end is the nearer. A joined path keeps its first path's source address; `src.joined` names the others in drawn
order, and its `src.arc_m` runs along the joined line (tatbot_session.charge follows its sections across dips by
it). The connector is a straight segment at most `join_m` long: the time law slows into its corners as at any
other turn of a path.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from tatbot_ink.errors import CompileError

MAX_JOIN_M = 0.003   # a longer connector is a line of its own, not a gap inside a mark


def _same(a, b) -> bool:
    return (not (a.closed or b.closed) and a.deposition is None and b.deposition is None
            and a.generation_width_m == b.generation_width_m
            and all(a.src[k] == b.src[k] for k in ("placement", "layer", "artwork_sha256", "pen")))


def join_paths(strokes, join_m):
    """Return the joined strokes and their preparation.join record, or None for the record when joining is off."""
    if join_m is None:
        return strokes, None
    if not (math.isfinite(join_m) and 0 < join_m <= MAX_JOIN_M):
        raise CompileError(f"join_m must be over 0 and at most {MAX_JOIN_M * 1000:g} mm: a longer connector draws a "
                           "line of its own")
    out, joins, drawn_m = [], 0, 0.0
    for stroke in strokes:
        last = out[-1] if out else None
        if last is not None and _same(last, stroke):
            end = last.points_m[-1]
            gaps = [float(np.linalg.norm(stroke.points_m[0] - end)), float(np.linalg.norm(stroke.points_m[-1] - end))]
            turned = gaps[1] < gaps[0]
            if gaps[turned] <= join_m:
                points = stroke.points_m[::-1] if turned else stroke.points_m
                joined = [*last.src.get("joined", []), {"path": stroke.src["path"], "reversed": bool(turned)}]
                out[-1] = replace(last, points_m=np.vstack([last.points_m, points[1:] if gaps[turned] == 0 else points]),
                                  src={**last.src, "joined": joined})
                joins, drawn_m = joins + 1, drawn_m + gaps[turned]
                continue
        out.append(stroke)
    return out, {"join_m": join_m, "paths_joined": joins, "connectors_m": round(drawn_m, 9)}

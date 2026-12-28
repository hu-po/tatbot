"""Multi-pass bare-stretch redraw generator and pre-flight surface fit check.

Pure numpy (no ROS import). Turns an ink read (`closeup.json` from `tatbot_session.closeup.coverage`
or a per-tile `ink.json` with per-sample widths) into a validated next-pass program containing only
the bare stretches, ordered from the pass's median radius outward so a single `--depth-hold` touch
lands near the middle of the dome rather than at the crown or rim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _contiguous_runs(flags: np.ndarray) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(list(flags) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            out.append((start, i))
            start = None
    return out


def _cut_polyline(xy: np.ndarray, f0: float, f1: float) -> tuple[list[list[float]], float]:
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(arc[-1])
    if total <= 0.0:
        return xy.tolist(), 0.0
    s0, s1 = max(0.0, f0) * total, min(1.0, f1) * total
    inner = [i for i in range(len(arc)) if s0 < arc[i] < s1]
    cut = (
        [[float(np.interp(s0, arc, xy[:, 0])), float(np.interp(s0, arc, xy[:, 1]))]]
        + [xy[i].tolist() for i in inner]
        + [[float(np.interp(s1, arc, xy[:, 0])), float(np.interp(s1, arc, xy[:, 1]))]]
    )
    length = float(sum(math.dist(p, q) for p, q in zip(cut, cut[1:], strict=False)))
    return cut, length


def _bare_from_closeup(
    ink_read: dict[str, Any],
    src: dict[str, dict[str, Any]],
    *,
    min_seen: float,
    min_bare_mm: float,
    keep_ink_mm: float,
    lap_mm: float,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    redo: list[dict[str, Any]] = []
    left: list[tuple[str, str]] = []
    for row in ink_read.get("strokes", []):
        sid = row.get("id")
        if sid not in src:
            continue
        if float(row.get("seen", 0.0)) < min_seen:
            left.append((sid, "unseen"))
            continue
        op = src[sid]
        xy = np.asarray(op["points_m"], float)
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        total_mm = float(seg.sum()) * 1000.0
        if total_mm <= 0.0:
            continue
        fracs = list(row.get("bare_fracs") or [])
        if not fracs:
            continue
        # Merge bare intervals separated by short inked islands (< keep_ink_mm).
        merged = [list(fracs[0])]
        for f0, f1 in fracs[1:]:
            if (f0 - merged[-1][1]) * total_mm < keep_ink_mm:
                merged[-1][1] = max(merged[-1][1], f1)
            else:
                merged.append([f0, f1])
        lap_f = lap_mm / total_mm
        for f0, f1 in merged:
            if (f1 - f0) * total_mm < min_bare_mm:
                continue
            a, b = max(0.0, f0 - lap_f), min(1.0, f1 + lap_f)
            cut, length = _cut_polyline(xy, a, b)
            redo.append({
                "of": sid,
                "from_mm": round(a * total_mm, 1),
                "to_mm": round(b * total_mm, 1),
                "whole": a <= 0.0 and b >= 1.0,
                "points": cut,
                "length_m": length,
            })
    return redo, left


def _tile_stroke_pieces(
    sid: str,
    s: dict[str, Any],
    tile_id: int,
    op: dict[str, Any],
    *,
    step_mm: float,
    inked_mm: float,
    min_bare_mm: float,
    keep_ink_mm: float,
    lap_mm: float,
    heavy_share_thresh: float,
    heavy_min_bare_mm: float,
) -> list[dict[str, Any]]:
    w = np.asarray(s.get("w") or [], float)
    n = len(w)
    if n == 0:
        return []
    bare = w < inked_mm
    for a, b in _contiguous_runs(~bare):
        if (b - a) * step_mm < keep_ink_mm and a > 0 and b < n:
            bare[a:b] = True
    least = heavy_min_bare_mm if float(s.get("heavy_share", 0.0)) >= heavy_share_thresh else min_bare_mm
    pieces = [(a, b) for a, b in _contiguous_runs(bare) if (b - a) * step_mm >= least]
    if not pieces:
        return []
    xy = np.asarray(op["points_m"], float)
    total_mm = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) * 1000.0
    lap_f = lap_mm / (n * step_mm)
    out = []
    for a, b in pieces:
        f0, f1 = max(0.0, a / n - lap_f), min(1.0, b / n + lap_f)
        cut, length = _cut_polyline(xy, f0, f1)
        out.append({
            "of": sid,
            "tile": tile_id,
            "from_mm": round(f0 * total_mm, 1),
            "to_mm": round(f1 * total_mm, 1),
            "whole": f0 <= 0.0 and f1 >= 1.0,
            "points": cut,
            "length_m": length,
        })
    return out


def _bare_from_tile_ink(
    ink_read: dict[str, Any],
    src: dict[str, dict[str, Any]],
    *,
    step_mm: float,
    inked_mm: float,
    min_seen: float,
    min_px_per_mm: float,
    min_bare_mm: float,
    keep_ink_mm: float,
    lap_mm: float,
    heavy_share_thresh: float,
    heavy_min_bare_mm: float,
    only_tiles: set[int] | None,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    redo: list[dict[str, Any]] = []
    left: list[tuple[str, str]] = []
    for k, tile in sorted(ink_read.items(), key=lambda kv: int(kv[0])):
        if only_tiles and int(k) not in only_tiles:
            continue
        readable = float(tile.get("seen", 0.0)) >= min_seen and float(tile.get("px_per_mm", 0.0)) >= min_px_per_mm
        for sid, s in (tile.get("strokes") or {}).items():
            if sid not in src:
                continue
            if not readable:
                left.append((sid, "not graded"))
                continue
            redo.extend(_tile_stroke_pieces(
                sid, s, int(k), src[sid], step_mm=step_mm, inked_mm=inked_mm, min_bare_mm=min_bare_mm,
                keep_ink_mm=keep_ink_mm, lap_mm=lap_mm, heavy_share_thresh=heavy_share_thresh,
                heavy_min_bare_mm=heavy_min_bare_mm,
            ))
    return redo, left


def _end_dist(r: dict[str, Any], cur: np.ndarray) -> float:
    p0, p1 = np.asarray(r["points"][0], float), np.asarray(r["points"][-1], float)
    return min(float(np.linalg.norm(p0 - cur)), float(np.linalg.norm(p1 - cur)))


def _order_from_median_radius(redo: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
    if not redo:
        return [], 0.0
    all_pts = np.concatenate([np.asarray(r["points"], float) for r in redo])
    mid_r = float(np.median(np.linalg.norm(all_pts, axis=1)))
    ends = [
        (abs(float(np.linalg.norm(np.asarray(r["points"][e], float))) - mid_r), i, e)
        for i, r in enumerate(redo)
        for e in (0, -1)
    ]
    _, first, end = min(ends)
    at = np.asarray(redo[first]["points"][end], float)
    order: list[dict[str, Any]] = []
    rest = [dict(r) for r in redo]
    while rest:
        chosen = min(rest, key=lambda r, cur=at: _end_dist(r, cur))
        rest.remove(chosen)
        if np.linalg.norm(np.asarray(chosen["points"][-1], float) - at) < np.linalg.norm(
            np.asarray(chosen["points"][0], float) - at
        ):
            chosen["points"] = list(reversed(chosen["points"]))
        order.append(chosen)
        at = np.asarray(chosen["points"][-1], float)
    return order, mid_r


def build_repass_program(
    program: dict[str, Any],
    ink_read: dict[str, Any],
    *,
    source_name: str = "program.json",
    step_mm: float = 0.25,
    inked_mm: float = 0.15,
    min_seen: float = 0.90,
    min_px_per_mm: float = 1.5,
    min_bare_mm: float = 2.5,
    keep_ink_mm: float = 1.5,
    lap_mm: float = 0.75,
    heavy_share_thresh: float = 0.12,
    heavy_min_bare_mm: float = 6.0,
    only_tiles: set[int] | None = None,
    validate: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Build a next-pass program from `program` and either a `closeup.json` or per-tile `ink.json` read.

    Returns `(next_program, pieces, summary)`. Raises ValueError if no bare stretches remain.
    """
    src = {op["id"]: op for op in program.get("ops", []) if op.get("op") == "stroke"}
    speed = float(program.get("draw_speed_m_s", 0.02))
    if isinstance(ink_read.get("strokes"), list):
        redo, left = _bare_from_closeup(
            ink_read, src, min_seen=min_seen, min_bare_mm=min_bare_mm, keep_ink_mm=keep_ink_mm, lap_mm=lap_mm
        )
    else:
        redo, left = _bare_from_tile_ink(
            ink_read, src, step_mm=step_mm, inked_mm=inked_mm, min_seen=min_seen, min_px_per_mm=min_px_per_mm,
            min_bare_mm=min_bare_mm, keep_ink_mm=keep_ink_mm, lap_mm=lap_mm,
            heavy_share_thresh=heavy_share_thresh, heavy_min_bare_mm=heavy_min_bare_mm, only_tiles=only_tiles,
        )
    if not redo:
        raise ValueError("no bare stretches found to redraw")
    order, mid_r = _order_from_median_radius(redo)
    change = next((op for op in program.get("ops", []) if op.get("op") == "tool_change"), None)
    ops: list[dict[str, Any]] = ([{**change, "initial": True}] if change is not None else [])
    for i, r in enumerate(order, 1):
        op = dict(src[r["of"]])
        op.update(
            id=f"s{i:04d}",
            points_m=[[round(float(x), 6), round(float(y), 6)] for x, y in r["points"]],
            closed=False,
            planned_drawing_s=round(r["length_m"] / speed, 3),
        )
        op.pop("continues", None)
        ops.append(op)
    strip_keys = {"ops", "stats", "rehearsal", "depth_hold", "start_trim_m", "draw_ends"}
    repass = {k: v for k, v in program.items() if k not in strip_keys}
    repass["ops"] = ops
    contact = sum(r["length_m"] for r in order)
    src_hash = hashlib.sha256(json.dumps(program, sort_keys=True).encode()).hexdigest()[:16]
    repass["stats"] = {
        "strokes": len(order),
        "paths": len(order),
        "dips": 0,
        "tool_changes": 1 if change is not None else 0,
        "contact_m": round(contact, 6),
        "est_s": round(contact / speed, 1),
        "notes": [f"repass over {source_name} (sha256 {src_hash}): {len(order)} bare stretches"],
    }
    if validate:
        try:
            from tatbot_contracts.ros_program import validate_for_execution
        except ImportError:
            pass
        else:
            validate_for_execution(repass)
    pieces = [{k: v for k, v in r.items() if k != "points"} | {"id": f"s{i:04d}"} for i, r in enumerate(order, 1)]
    summary = {
        "strokes": len(order),
        "whole": sum(1 for r in order if r["whole"]),
        "partial": sum(1 for r in order if not r["whole"]),
        "contact_mm": round(contact * 1000.0, 1),
        "est_s": round(contact / speed, 1),
        "touch_start_mm": [round(order[0]["points"][0][0] * 1000.0, 1), round(order[0]["points"][0][1] * 1000.0, 1)],
        "median_radius_mm": round(mid_r * 1000.0, 1),
        "left_out": left,
    }
    return repass, pieces, summary


def preflight_surface(
    page: dict[str, Any],
    program: dict[str, Any],
    sphere_centre_m: np.ndarray | list[float],
    sphere_radius_m: float,
    *,
    max_spread_mm: float = 2.0,
    max_normal_deg: float = 10.0,
    max_stroke_err_mm: float = 1.0,
    trim_step_mm: float = 0.25,
) -> dict[str, Any]:
    """Evaluate a fitted `page` (`used` + `surface.field`) against a reference sphere along `program`'s strokes.

    Returns a structured verdict with height spread, normal errors, touch-point bias, and flagged strokes.
    """
    from tatbot_motion.surface import HeightField, PageSurface

    field = (page.get("surface") or {}).get("field")
    if not field or "used" not in page:
        raise ValueError("page carries no fitted surface.field")
    surf = PageSurface(np.asarray(page["used"], float), HeightField.from_dict(field))
    centre = np.asarray(sphere_centre_m, float).reshape(3)
    radius = float(sphere_radius_m)
    strokes = [(op["id"], np.asarray(op["points_m"], float)) for op in program.get("ops", []) if op.get("op") == "stroke"]
    if not strokes:
        raise ValueError("program has no strokes")

    errs, angs, per = [], [], []
    for sid, xy in strokes:
        pts, normals = surf.lift(xy, 0.0)
        d = np.asarray(pts, float) - centre
        dist = np.linalg.norm(d, axis=1)
        e_mm = (dist - radius) * 1000.0
        ang_deg = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", np.asarray(normals, float), d / dist[:, None]), -1.0, 1.0)))
        errs.append(e_mm)
        angs.append(ang_deg)
        per.append((sid, float(np.median(e_mm)), float(np.median(ang_deg)), (xy.mean(axis=0) * 1000.0).tolist()))

    all_e = np.concatenate(errs)
    all_a = np.concatenate(angs)
    mid = float(np.median(all_e))
    p10 = float(np.percentile(all_e, 10))
    p90 = float(np.percentile(all_e, 90))
    spread = p90 - p10
    norm_med = float(np.median(all_a))
    norm_p90 = float(np.percentile(all_a, 90))
    norm_max = float(np.max(all_a))

    t_pts, _ = surf.lift(strokes[0][1][:1], 0.0)
    e_touch = (float(np.linalg.norm(np.asarray(t_pts, float)[0] - centre)) - radius) * 1000.0
    touch_off = e_touch - mid
    flagged = [
        {"id": sid, "rel_err_mm": round(e - mid, 2), "normal_deg": round(a, 1), "centre_mm": [round(c[0], 1), round(c[1], 1)]}
        for sid, e, a, c in per
        if abs(e - mid) > max_stroke_err_mm or a > max_normal_deg
    ]
    sat = [float(g.get("skin_saturated_share") or 0.0) for g in page.get("gauge") or []]
    go = spread <= max_spread_mm and norm_p90 <= max_normal_deg
    return {
        "go": go,
        "strokes": len(strokes),
        "median_err_mm": round(mid, 2),
        "p10_rel_mm": round(p10 - mid, 2),
        "p90_rel_mm": round(p90 - mid, 2),
        "spread_mm": round(spread, 2),
        "normal_median_deg": round(norm_med, 1),
        "normal_p90_deg": round(norm_p90, 1),
        "normal_max_deg": round(norm_max, 1),
        "touch_offset_mm": round(touch_off, 2),
        "touch_presses": int(round(abs(touch_off) / trim_step_mm)),
        "touch_direction": "down" if touch_off < 0 else "up",
        "max_saturated_share": round(max(sat, default=0.0), 4),
        "flagged": flagged,
    }


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tatbot_session.repass", description="Multi-pass redraw and pre-flight tools")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rep = sub.add_parser("repass", help="Build a next-pass program from closeup.json or ink.json")
    p_rep.add_argument("program", type=Path)
    p_rep.add_argument("ink_read", type=Path)
    p_rep.add_argument("out", type=Path)
    p_rep.add_argument("--min-seen", type=float, default=0.90)
    p_rep.add_argument("--min-bare-mm", type=float, default=2.5)
    p_rep.add_argument("--no-validate", action="store_true")

    p_pre = sub.add_parser("preflight", help="Check a ledger's latest fitted surface against a reference sphere")
    p_pre.add_argument("ledger", type=Path)
    p_pre.add_argument("program", type=Path)
    p_pre.add_argument("sphere", type=Path, help="JSON with base_frame.{centre_m,radius_m} or sphere_base.{centre,R}")

    ns = parser.parse_args(argv)
    if ns.cmd == "repass":
        prog = json.loads(ns.program.read_text())
        ink = json.loads(ns.ink_read.read_text())
        repass, pieces, summary = build_repass_program(
            prog, ink, source_name=ns.program.name, min_seen=ns.min_seen,
            min_bare_mm=ns.min_bare_mm, validate=not ns.no_validate,
        )
        ns.out.parent.mkdir(parents=True, exist_ok=True)
        ns.out.write_text(json.dumps(repass, indent=1) + "\n")
        ns.out.with_suffix(".pieces.json").write_text(json.dumps(pieces, indent=1) + "\n")
        print(json.dumps(summary, indent=2))
        return 0

    rows = [json.loads(line) for line in ns.ledger.read_text().splitlines() if line.strip()]
    pages = [r["page"] for r in rows if r.get("event") == "page" and (r.get("page", {}).get("surface") or {}).get("field")]
    if not pages:
        print("no fitted surface in ledger", file=sys.stderr)
        return 1
    sp = json.loads(ns.sphere.read_text())
    if "base_frame" in sp:
        centre, radius = sp["base_frame"]["centre_m"], sp["base_frame"]["radius_m"]
    else:
        centre, radius = sp["sphere_base"]["centre"], sp["sphere_base"]["R"]
    verdict = preflight_surface(pages[-1], json.loads(ns.program.read_text()), centre, radius)
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["go"] else 2


if __name__ == "__main__":
    raise SystemExit(_cli())

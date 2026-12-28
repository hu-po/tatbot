"""Unified, tool-agnostic surface task contract (`tatbot.surface-task/1`).

Bridges designer-facing placement (Inkmap `tatbot.inkmap-brief/1` or scan/cover
region specs), the shared site-setup optimizer (`config/body-site-setup-index.json`),
and operator execution (`tatbot_mcp` / `web/kiosk`).

Supports both point-contact tattoo drawing (`line_draw`) and area-footprint
sweeps (`fill_cover`, `ultrasound_scan`) using the same body-site identity,
clear-zone envelope, and curvature/rim-fit geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tatbot_contracts import body_sites

SCHEMA = "tatbot.surface-task/1"
TASK_MODES: tuple[str, ...] = ("line_draw", "fill_cover", "ultrasound_scan")
FOOTPRINT_KINDS: tuple[str, ...] = ("point", "rectangle", "disk")
SCAN_PATTERNS: tuple[str, ...] = (
    "boustrophedon",
    "longitudinal_sweep",
    "transverse_sweep",
    "cross_orthogonal",
    "radial_star",
    "step_and_fan",
)


@dataclass(frozen=True)
class ToolFootprint:
    """Contact footprint geometry of an end-effector tool on skin."""

    kind: str = "point"
    length_mm: float = 0.0
    width_mm: float = 0.0
    max_gap_mm: float | None = None
    align_lower_curvature: bool = True
    tool_id: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in FOOTPRINT_KINDS:
            raise ValueError(f"unsupported footprint kind: {self.kind!r}")
        if not math.isfinite(self.length_mm) or self.length_mm < 0.0:
            raise ValueError(f"length_mm must be finite and >= 0, got {self.length_mm!r}")
        if not math.isfinite(self.width_mm) or self.width_mm < 0.0:
            raise ValueError(f"width_mm must be finite and >= 0, got {self.width_mm!r}")
        if self.kind != "point" and (self.length_mm <= 0.0 or self.width_mm <= 0.0):
            raise ValueError(f"{self.kind} footprint requires positive length_mm and width_mm")
        if self.max_gap_mm is not None and (not math.isfinite(self.max_gap_mm) or self.max_gap_mm <= 0.0):
            raise ValueError(f"max_gap_mm must be positive or None, got {self.max_gap_mm!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "length_mm": round(float(self.length_mm), 3),
            "width_mm": round(float(self.width_mm), 3),
            "max_gap_mm": None if self.max_gap_mm is None else round(float(self.max_gap_mm), 3),
            "align_lower_curvature": bool(self.align_lower_curvature),
            "tool_id": self.tool_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ToolFootprint:
        if not isinstance(raw, dict):
            raise ValueError("tool footprint must be a dict")
        return cls(
            kind=str(raw.get("kind", "point")),
            length_mm=float(raw.get("length_mm", 0.0)),
            width_mm=float(raw.get("width_mm", 0.0)),
            max_gap_mm=None if raw.get("max_gap_mm") is None else float(raw["max_gap_mm"]),
            align_lower_curvature=bool(raw.get("align_lower_curvature", True)),
            tool_id=None if raw.get("tool_id") is None else str(raw["tool_id"]),
        )


TOOL_FOOTPRINT_PRESETS: dict[str, ToolFootprint] = {
    "needle_point": ToolFootprint(
        kind="point",
        length_mm=0.0,
        width_mm=0.0,
        max_gap_mm=None,
        align_lower_curvature=False,
        tool_id="lutin-3rl-bugpin",
    ),
    "ultrasound_linear_20x5": ToolFootprint(
        kind="rectangle",
        length_mm=20.0,
        width_mm=5.0,
        max_gap_mm=1.0,
        align_lower_curvature=True,
        tool_id="ultrasound-linear-20x5",
    ),
    "ultrasound_linear_40x12": ToolFootprint(
        kind="rectangle",
        length_mm=40.0,
        width_mm=12.0,
        max_gap_mm=1.2,
        align_lower_curvature=True,
        tool_id="ultrasound-linear-40x12",
    ),
    "eagleview_dual_linear": ToolFootprint(
        kind="rectangle",
        length_mm=40.0,
        width_mm=8.0,
        max_gap_mm=1.2,
        align_lower_curvature=True,
        tool_id="eagleview-dual-linear",
    ),
    "eagleview_dual_convex": ToolFootprint(
        kind="rectangle",
        length_mm=38.0,
        width_mm=8.0,
        max_gap_mm=2.0,
        align_lower_curvature=True,
        tool_id="eagleview-dual-convex",
    ),
    "qc_02_face": ToolFootprint(
        kind="disk",
        length_mm=15.4,
        width_mm=15.4,
        max_gap_mm=1.0,
        align_lower_curvature=False,
        tool_id="qc-02",
    ),
    "pl7_rim": ToolFootprint(
        kind="rectangle",
        length_mm=70.0,
        width_mm=50.0,
        max_gap_mm=1.5,
        align_lower_curvature=True,
        tool_id="pl7",
    ),
}


def resolve_tool_footprint(tool: str | dict[str, Any] | ToolFootprint | None) -> ToolFootprint:
    """Resolve a preset name, dict, or ToolFootprint instance."""
    if tool is None:
        return TOOL_FOOTPRINT_PRESETS["needle_point"]
    if isinstance(tool, ToolFootprint):
        return tool
    if isinstance(tool, str):
        key = tool.strip().lower().replace("-", "_")
        if key in TOOL_FOOTPRINT_PRESETS:
            return TOOL_FOOTPRINT_PRESETS[key]
        raise ValueError(f"unknown tool footprint preset: {tool!r}")
    if isinstance(tool, dict):
        return ToolFootprint.from_dict(tool)
    raise ValueError(f"unsupported tool footprint value: {type(tool).__name__}")


def cylinder_rim_contact(radius_mm: float, chord_mm: float) -> tuple[float, float]:
    """Analytic tangent edge gap (mm) and edge tilt (deg) for a rigid chord on a cylinder.

    Matches SKIN1/C3: gap = R - sqrt(R^2 - (W/2)^2), tilt = asin(W / (2*R)).
    If the chord spans or exceeds the cylinder diameter, returns (radius_mm, 90.0).
    """
    if not math.isfinite(radius_mm) or radius_mm <= 0.0:
        raise ValueError(f"radius_mm must be positive, got {radius_mm!r}")
    if not math.isfinite(chord_mm) or chord_mm <= 0.0:
        return 0.0, 0.0
    half = chord_mm * 0.5
    if half >= radius_mm:
        return float(radius_mm), 90.0
    gap = radius_mm - math.sqrt(radius_mm * radius_mm - half * half)
    tilt = math.degrees(math.asin(half / radius_mm))
    return gap, tilt


def _across_limb_mm(footprint: ToolFootprint) -> tuple[float, float]:
    """(aligned, quarter-turn) chords across the limb.

    A rectangle's ``width_mm`` spans the limb when aligned to its lower curvature,
    and its ``length_mm`` spans it when turned. A disk meets the limb on its longer
    side in either orientation. Which number is larger does not choose the axis.
    """
    if footprint.kind == "disk":
        diameter = max(footprint.length_mm, footprint.width_mm)
        return diameter, diameter
    if footprint.align_lower_curvature:
        return footprint.width_mm, footprint.length_mm
    return footprint.length_mm, footprint.width_mm


def evaluate_footprint_curvature(
    footprint: ToolFootprint,
    limb_radius_mm: float | None,
) -> dict[str, Any]:
    """Evaluate rigid-rim contact fit on a curved limb surface.

    When ``align_lower_curvature`` is True on a rectangle, ``length_mm`` lies
    along the limb (no axial gap) and ``width_mm`` spans the transverse curvature,
    including when ``width_mm`` is the longer side. Turned the other way, those
    sides swap. A disk meets the limb on its longer side either way.
    """
    if footprint.kind == "point" or limb_radius_mm is None or limb_radius_mm <= 0.0:
        return {
            "applicable": False,
            "aligned_gap_mm": 0.0,
            "aligned_tilt_deg": 0.0,
            "quarter_turn_gap_mm": 0.0,
            "quarter_turn_tilt_deg": 0.0,
            "alignment_gain_mm": 0.0,
            "within_max_gap": True,
        }

    aligned_chord, quarter_chord = _across_limb_mm(footprint)

    aligned_gap, aligned_tilt = cylinder_rim_contact(limb_radius_mm, aligned_chord)
    quarter_gap, quarter_tilt = cylinder_rim_contact(limb_radius_mm, quarter_chord)
    within = footprint.max_gap_mm is None or aligned_gap <= footprint.max_gap_mm

    return {
        "applicable": True,
        "limb_radius_mm": round(float(limb_radius_mm), 2),
        "aligned_chord_mm": round(float(aligned_chord), 3),
        "aligned_gap_mm": round(aligned_gap, 3),
        "aligned_tilt_deg": round(aligned_tilt, 2),
        "quarter_turn_gap_mm": round(quarter_gap, 3),
        "quarter_turn_tilt_deg": round(quarter_tilt, 2),
        "alignment_gain_mm": round(max(0.0, quarter_gap - aligned_gap), 3),
        "max_gap_mm": footprint.max_gap_mm,
        "within_max_gap": bool(within),
    }


@dataclass(frozen=True)
class SurfaceTaskSpec:
    """Canonical task spec shared across design, optimization, and execution."""

    task_id: str
    name: str
    site_id: str
    task_mode: str = "line_draw"
    width_mm: float = 60.0
    height_mm: float = 60.0
    rotation_rad: float = 0.0
    mirror: bool = False
    tool: ToolFootprint = TOOL_FOOTPRINT_PRESETS["needle_point"]
    kiosk_site_id: str | None = None
    pose_override: str | None = None
    anchor: dict[str, Any] | None = None
    source_brief_sha256: str | None = None
    sentence: str | None = None
    scan_pattern: str | None = None
    schema: str = SCHEMA

    def __post_init__(self) -> None:
        if self.schema != SCHEMA:
            raise ValueError(f"expected schema {SCHEMA!r}, got {self.schema!r}")
        if not self.task_id or not self.task_id.strip():
            raise ValueError("task_id must be non-empty")
        if self.task_mode not in TASK_MODES:
            raise ValueError(f"unsupported task_mode: {self.task_mode!r}")
        if self.scan_pattern is not None and self.scan_pattern not in SCAN_PATTERNS:
            raise ValueError(f"unsupported scan_pattern: {self.scan_pattern!r}")
        if not math.isfinite(self.width_mm) or self.width_mm <= 0.0:
            raise ValueError(f"width_mm must be positive, got {self.width_mm!r}")
        if not math.isfinite(self.height_mm) or self.height_mm <= 0.0:
            raise ValueError(f"height_mm must be positive, got {self.height_mm!r}")
        if not math.isfinite(self.rotation_rad):
            raise ValueError(f"rotation_rad must be finite, got {self.rotation_rad!r}")

    def to_dict(self) -> dict[str, Any]:
        out = {
            "schema": self.schema,
            "task_id": self.task_id,
            "name": self.name,
            "site_id": self.site_id,
            "kiosk_site_id": self.kiosk_site_id,
            "task_mode": self.task_mode,
            "width_mm": round(float(self.width_mm), 3),
            "height_mm": round(float(self.height_mm), 3),
            "rotation_rad": round(float(self.rotation_rad), 6),
            "mirror": bool(self.mirror),
            "tool": self.tool.to_dict(),
            "pose_override": self.pose_override,
            "anchor": self.anchor,
            "source_brief_sha256": self.source_brief_sha256,
            "sentence": self.sentence,
        }
        if self.scan_pattern is not None:
            out["scan_pattern"] = self.scan_pattern
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, repo: Path | str | None = None) -> SurfaceTaskSpec:
        if not isinstance(raw, dict):
            raise ValueError("surface task must be a dict")
        schema = str(raw.get("schema", SCHEMA))
        if schema != SCHEMA:
            raise ValueError(f"expected schema {SCHEMA!r}, got {schema!r}")
        raw_site = str(raw.get("site_id") or "").strip()
        site_id = body_sites.canonical_site_id(raw_site, repo=repo) or raw_site
        if not site_id:
            raise ValueError("surface task requires a valid site_id")
        kiosk_id = raw.get("kiosk_site_id") or body_sites.resolve_kiosk_site(site_id, repo=repo)
        return cls(
            schema=schema,
            task_id=str(raw.get("task_id") or "task-1"),
            name=str(raw.get("name") or site_id),
            site_id=site_id,
            kiosk_site_id=None if kiosk_id is None else str(kiosk_id),
            task_mode=str(raw.get("task_mode", "line_draw")),
            width_mm=float(raw.get("width_mm", 60.0)),
            height_mm=float(raw.get("height_mm", 60.0)),
            rotation_rad=float(raw.get("rotation_rad", 0.0)),
            mirror=bool(raw.get("mirror", False)),
            tool=resolve_tool_footprint(raw.get("tool")),
            pose_override=None if raw.get("pose_override") is None else str(raw["pose_override"]),
            anchor=raw.get("anchor") if isinstance(raw.get("anchor"), dict) else None,
            source_brief_sha256=(
                None if raw.get("source_brief_sha256") is None else str(raw["source_brief_sha256"])
            ),
            sentence=None if raw.get("sentence") is None else str(raw["sentence"]),
            scan_pattern=None if raw.get("scan_pattern") is None else str(raw["scan_pattern"]),
        )


def _site_from_brief_placement(placement: dict[str, Any], repo: Path | str | None) -> str | None:
    site_obj = placement.get("site")
    candidates: list[str] = []
    if isinstance(site_obj, dict):
        sid = str(site_obj.get("site_id") or site_obj.get("id") or "").strip()
        lat = str(site_obj.get("laterality") or "").strip().lower()
        if sid and lat in ("left", "right"):
            candidates.append(f"{sid}:{lat}")
            candidates.append(f"{sid}.{lat}")
        if sid:
            candidates.append(sid)
    elif isinstance(site_obj, str) and site_obj.strip():
        candidates.append(site_obj.strip())
    sentence = placement.get("sentence")
    if isinstance(sentence, str) and sentence.strip():
        candidates.append(sentence.strip())

    for cand in candidates:
        resolved = body_sites.canonical_site_id(cand, repo=repo)
        if resolved:
            return resolved
    return None


def from_inkmap_brief(
    brief: dict[str, Any],
    *,
    placement_index: int = 0,
    tool: str | dict[str, Any] | ToolFootprint | None = None,
    task_mode: str = "line_draw",
    repo: Path | str | None = None,
) -> SurfaceTaskSpec:
    """Convert an Inkmap `tatbot.inkmap-brief/1` dict into a canonical SurfaceTaskSpec."""
    if not isinstance(brief, dict):
        raise ValueError("brief must be a dict")
    if brief.get("schema") != "tatbot.inkmap-brief/1":
        raise ValueError(f"unsupported brief schema: {brief.get('schema')!r}")
    placements = brief.get("placements")
    if not isinstance(placements, list) or not placements:
        raise ValueError("brief has no placements")
    if placement_index < 0 or placement_index >= len(placements):
        raise IndexError(f"placement_index {placement_index} out of range for {len(placements)} placements")

    placement = placements[placement_index]
    site_id = _site_from_brief_placement(placement, repo=repo)
    if not site_id:
        raise ValueError("could not resolve a canonical body site from brief placement")

    return SurfaceTaskSpec(
        task_id=str(placement.get("id") or f"brief-{placement_index}"),
        name=str(brief.get("name") or f"{site_id} brief"),
        site_id=site_id,
        kiosk_site_id=body_sites.resolve_kiosk_site(site_id, repo=repo),
        task_mode=task_mode,
        width_mm=float(placement["width_mm"]),
        height_mm=float(placement["height_mm"]),
        rotation_rad=float(placement.get("rotation_rad", 0.0)),
        mirror=bool(placement.get("mirror", False)),
        tool=resolve_tool_footprint(tool),
        anchor=placement.get("anchor") if isinstance(placement.get("anchor"), dict) else None,
        source_brief_sha256=(
            None if not brief.get("content_sha256") else str(brief["content_sha256"])
        ),
        sentence=None if placement.get("sentence") is None else str(placement["sentence"]),
    )


def make_surface_task(
    site: str,
    *,
    width_mm: float = 60.0,
    height_mm: float = 60.0,
    task_mode: str = "line_draw",
    tool: str | dict[str, Any] | ToolFootprint | None = None,
    name: str | None = None,
    task_id: str | None = None,
    pose_override: str | None = None,
    scan_pattern: str | None = None,
    repo: Path | str | None = None,
) -> SurfaceTaskSpec:
    """Build a validated SurfaceTaskSpec from any canonical site ID, kiosk ID, or alias."""
    site_id = body_sites.canonical_site_id(site, repo=repo)
    if not site_id:
        raise ValueError(f"unknown body site: {site!r}")
    if tool is None and task_mode == "ultrasound_scan":
        resolved_tool = TOOL_FOOTPRINT_PRESETS["ultrasound_linear_20x5"]
    else:
        resolved_tool = resolve_tool_footprint(tool)
    return SurfaceTaskSpec(
        task_id=task_id or f"{site_id}:{task_mode}",
        name=name or f"{site_id} ({task_mode})",
        site_id=site_id,
        kiosk_site_id=body_sites.resolve_kiosk_site(site_id, repo=repo),
        task_mode=task_mode,
        width_mm=width_mm,
        height_mm=height_mm,
        tool=resolved_tool,
        pose_override=pose_override,
        scan_pattern=scan_pattern,
    )


def _limb_radius_mm(task: SurfaceTaskSpec, repo: Path | str | None) -> float | None:
    if not task.kiosk_site_id:
        return None
    kiosk = (body_sites.load_catalog(repo).get("kiosk_sites") or {}).get(task.kiosk_site_id)
    if not isinstance(kiosk, dict) or kiosk.get("radius_m") is None:
        return None
    radius_m = float(kiosk["radius_m"])
    return round(radius_m * 1000.0, 2) if radius_m > 0.0 else None


def _evaluate_clear_zone(spec: SurfaceTaskSpec, setup: dict[str, Any]) -> dict[str, Any]:
    constellation = setup.get("constellation") or {}
    clear_uv = constellation.get("clear_zone_uv_m") or [0.0, 0.0]
    clear_u_mm = round(float(clear_uv[0]) * 2000.0, 1)
    clear_v_mm = round(float(clear_uv[1]) * 2000.0, 1)

    pad_u_mm = spec.tool.length_mm if spec.tool.kind != "point" else 0.0
    pad_v_mm = spec.tool.width_mm if spec.tool.kind != "point" else 0.0
    if spec.tool.kind == "rectangle" and not spec.tool.align_lower_curvature:
        pad_u_mm, pad_v_mm = pad_v_mm, pad_u_mm
    eff_u_mm = round(spec.height_mm + pad_u_mm, 1)
    eff_v_mm = round(spec.width_mm + pad_v_mm, 1)
    margin_u_mm = round(clear_u_mm - eff_u_mm, 1)
    margin_v_mm = round(clear_v_mm - eff_v_mm, 1)
    fits = clear_u_mm > 0.0 and clear_v_mm > 0.0 and margin_u_mm >= 0.0 and margin_v_mm >= 0.0
    return {
        "clear_width_mm": clear_v_mm,
        "clear_height_mm": clear_u_mm,
        "effective_width_mm": eff_v_mm,
        "effective_height_mm": eff_u_mm,
        "margin_width_mm": margin_v_mm,
        "margin_height_mm": margin_u_mm,
        "fits": fits,
    }


def choose_ultrasound_pattern(spec: SurfaceTaskSpec, curvature: dict[str, Any]) -> tuple[str, str]:
    """Select an ultrasound sweep pattern from ROI dimensions, probe array width, and curvature fit."""
    if spec.scan_pattern is not None:
        return spec.scan_pattern, "explicit_request"
    array_span_mm = max(spec.tool.length_mm, spec.tool.width_mm)
    quarter_gap = curvature.get("quarter_turn_gap_mm")
    quarter_ok = (
        not curvature.get("applicable")
        or spec.tool.max_gap_mm is None
        or (quarter_gap is not None and float(quarter_gap) <= spec.tool.max_gap_mm)
    )
    if spec.width_mm <= array_span_mm * 1.05:
        if spec.height_mm <= array_span_mm * 1.35 and quarter_ok:
            return "cross_orthogonal", "compact_roi_supports_biplane_cross"
        pattern = "longitudinal_sweep" if spec.tool.align_lower_curvature else "transverse_sweep"
        return pattern, "single_swath_covers_roi_width"
    return "boustrophedon", "multi_pass_overlap_for_wide_roi"


def _estimate_coverage(spec: SurfaceTaskSpec, curvature: dict[str, Any]) -> dict[str, Any] | None:
    if spec.task_mode not in ("fill_cover", "ultrasound_scan") or spec.tool.kind == "point":
        return None
    recorded = curvature.get("aligned_chord_mm")
    swath = _across_limb_mm(spec.tool)[0] if recorded is None else recorded
    swath_mm = max(1.0, float(swath))
    step_mm = max(1.0, swath_mm * 0.85)
    passes = max(1, math.ceil(spec.width_mm / step_mm))
    out: dict[str, Any] = {
        "scan_axis": "along_limb_lower_curvature" if spec.tool.align_lower_curvature else "transverse",
        "swath_mm": round(swath_mm, 2),
        "step_mm": round(step_mm, 2),
        "estimated_passes": int(passes),
        "estimated_path_length_mm": round(passes * spec.height_mm, 1),
    }
    if spec.task_mode == "ultrasound_scan":
        pattern, reason = choose_ultrasound_pattern(spec, curvature)
        out["pattern"] = pattern
        out["pattern_reason"] = reason
        if pattern == "cross_orthogonal":
            out["estimated_passes"] = 2
            out["estimated_path_length_mm"] = round(spec.height_mm + spec.width_mm, 1)
        elif pattern == "radial_star":
            out["estimated_passes"] = 3
            out["estimated_path_length_mm"] = round(3.0 * min(spec.width_mm, spec.height_mm), 1)
        elif pattern == "step_and_fan":
            out["estimated_passes"] = max(1, math.ceil(max(spec.width_mm, spec.height_mm) / 25.0))
            out["estimated_path_length_mm"] = 0.0
    return out


def _collect_feedback(
    spec: SurfaceTaskSpec,
    setup: dict[str, Any],
    clear_zone: dict[str, Any],
    curvature: dict[str, Any],
    empirical_site: dict[str, Any] | None,
) -> tuple[list[str], list[str], list[str]]:
    base_grade = str((setup.get("feasibility") or {}).get("grade") or "marginal")
    warnings: list[str] = []
    blockers: list[str] = []
    recommendations: list[str] = []

    if base_grade == "needs_pose_variant":
        blockers.append("site_needs_pose_variant")
        recommendations.append(f"Author or select an alternate pose variant for {spec.site_id}.")
    elif base_grade == "marginal":
        warnings.append("site_setup_marginal")

    if not clear_zone["fits"]:
        warnings.append("task_exceeds_clear_zone")
        recommendations.append(
            f"Keep effective footprint within {clear_zone['clear_width_mm']:.0f}x{clear_zone['clear_height_mm']:.0f} mm "
            f"(currently {clear_zone['effective_width_mm']:.0f}x{clear_zone['effective_height_mm']:.0f} mm) "
            "or widen the sticker constellation."
        )

    if curvature["applicable"] and not curvature["within_max_gap"]:
        blockers.append("footprint_rim_gap_exceeded")
        recommendations.append(
            f"Rim edge gap {curvature['aligned_gap_mm']:.2f} mm exceeds {curvature['max_gap_mm']:.2f} mm "
            f"on R={curvature['limb_radius_mm']:.0f} mm limb; use a narrower probe or flatter site/pose."
        )
    elif curvature["applicable"] and curvature["alignment_gain_mm"] >= 0.5:
        recommendations.append(
            "Keep probe major axis aligned along the lower-curvature limb axis "
            f"(saves {curvature['alignment_gain_mm']:.2f} mm rim gap vs quarter-turn)."
        )

    if spec.pose_override and spec.pose_override != setup.get("recommended_pose"):
        warnings.append("pose_override_unverified")
    if empirical_site is None:
        warnings.append("sim_only_no_empirical_runs")
    return warnings, blockers, recommendations


def _score_and_grade(
    base_grade: str,
    clear_zone: dict[str, Any],
    curvature: dict[str, Any],
    blockers: list[str],
) -> tuple[str, float]:
    if blockers:
        overall_grade = "blocked"
    elif base_grade == "marginal" or not clear_zone["fits"]:
        overall_grade = "marginal"
    else:
        overall_grade = "feasible"

    penalties = {"marginal": 20.0, "needs_pose_variant": 55.0}
    score = 100.0 - penalties.get(base_grade, 0.0)
    if not clear_zone["fits"]:
        overflow = max(0.0, -clear_zone["margin_height_mm"]) + max(0.0, -clear_zone["margin_width_mm"])
        score -= min(30.0, 10.0 + overflow * 0.4)
    if curvature["applicable"]:
        gap_penalty = 35.0 if not curvature["within_max_gap"] else min(10.0, float(curvature["aligned_gap_mm"]) * 5.0)
        score -= gap_penalty
    return overall_grade, round(max(0.0, min(100.0, score)), 2)


def evaluate_surface_task(
    task: SurfaceTaskSpec | dict[str, Any],
    *,
    repo: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate a SurfaceTaskSpec against the body-site setup index, curvature fit, and empirical runs.

    Returns a single bidirectional evaluation payload usable by offline hill-climbing,
    `tatbot_mcp` / Kiosk Setup Guide, and Inkmap feasibility feedback.
    """
    if isinstance(task, dict):
        spec = from_inkmap_brief(task, repo=repo) if task.get("schema") == "tatbot.inkmap-brief/1" else SurfaceTaskSpec.from_dict(task, repo=repo)
    else:
        spec = task

    setup = body_sites.lookup_site_setup(spec.site_id, repo=repo)
    if setup is None:
        raise ValueError(f"unknown body site in setup index: {spec.site_id!r}")

    empirical_doc = body_sites.load_site_empirical(repo=repo)
    empirical_site = body_sites.lookup_site_empirical(spec.site_id, repo=repo)
    clear_zone = _evaluate_clear_zone(spec, setup)
    curvature = evaluate_footprint_curvature(spec.tool, _limb_radius_mm(spec, repo=repo))
    coverage = _estimate_coverage(spec, curvature)
    warnings, blockers, recommendations = _collect_feedback(spec, setup, clear_zone, curvature, empirical_site)
    base_grade = str((setup.get("feasibility") or {}).get("grade") or "marginal")
    overall_grade, score = _score_and_grade(base_grade, clear_zone, curvature, blockers)

    return {
        "schema": "tatbot.surface-task-eval/1",
        "task": spec.to_dict(),
        "site_id": spec.site_id,
        "kiosk_site_id": spec.kiosk_site_id,
        "overall_grade": overall_grade,
        "composite_score": score,
        "recommended_pose": spec.pose_override or str(setup.get("recommended_pose") or ""),
        "recommended_support": setup.get("recommended_support"),
        "recommended_pole": setup.get("recommended_pole"),
        "fallback_poses": list(setup.get("fallback_poses") or []),
        "fallback_poles": list(setup.get("fallback_poles") or []),
        "clear_zone": clear_zone,
        "curvature": curvature,
        "coverage": coverage,
        "base_feasibility": {"grade": base_grade, "reasons": list((setup.get("feasibility") or {}).get("reasons") or [])},
        "empirical": {
            "evidence_id": empirical_doc.get("evidence_id"),
            "runs_scanned": int(empirical_doc.get("runs_scanned") or 0),
            "site": empirical_site,
        },
        "warnings": warnings,
        "blockers": blockers,
        "recommendations": recommendations,
        "setup": setup,
    }

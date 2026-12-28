/** Shared TypeScript mirror of `tatbot.surface-task/1` for bidirectional Inkmap <-> Kiosk evaluation. */
import { getSiteLimbRadiusMm, resolveSiteSetup, type SharedSiteSetup } from "./site-setup.ts";

export const SURFACE_TASK_SCHEMA = "tatbot.surface-task/1" as const;
export type SurfaceTaskMode = "line_draw" | "fill_cover" | "ultrasound_scan";
export type FootprintKind = "point" | "rectangle" | "disk";

export interface ToolFootprint {
  kind: FootprintKind;
  length_mm: number;
  width_mm: number;
  max_gap_mm: number | null;
  align_lower_curvature: boolean;
  tool_id: string | null;
}

export const TOOL_FOOTPRINT_PRESETS: Record<string, ToolFootprint> = {
  needle_point: {
    kind: "point",
    length_mm: 0,
    width_mm: 0,
    max_gap_mm: null,
    align_lower_curvature: false,
    tool_id: "lutin-3rl-bugpin",
  },
  ultrasound_linear_20x5: {
    kind: "rectangle",
    length_mm: 20,
    width_mm: 5,
    max_gap_mm: 1.0,
    align_lower_curvature: true,
    tool_id: "ultrasound-linear-20x5",
  },
  ultrasound_linear_40x12: {
    kind: "rectangle",
    length_mm: 40,
    width_mm: 12,
    max_gap_mm: 1.2,
    align_lower_curvature: true,
    tool_id: "ultrasound-linear-40x12",
  },
  qc_02_face: {
    kind: "disk",
    length_mm: 15.4,
    width_mm: 15.4,
    max_gap_mm: 1.0,
    align_lower_curvature: false,
    tool_id: "qc-02",
  },
  pl7_rim: {
    kind: "rectangle",
    length_mm: 70,
    width_mm: 50,
    max_gap_mm: 1.5,
    align_lower_curvature: true,
    tool_id: "pl7",
  },
};

export interface SurfaceTaskSpec {
  schema: typeof SURFACE_TASK_SCHEMA;
  task_id: string;
  name: string;
  site_id: string;
  kiosk_site_id?: string | null;
  task_mode: SurfaceTaskMode;
  width_mm: number;
  height_mm: number;
  rotation_rad?: number;
  mirror?: boolean;
  tool: ToolFootprint;
  pose_override?: string | null;
  source_brief_sha256?: string | null;
  sentence?: string | null;
}

export interface FootprintCurvatureResult {
  applicable: boolean;
  limb_radius_mm?: number;
  aligned_chord_mm?: number;
  aligned_gap_mm: number;
  aligned_tilt_deg: number;
  quarter_turn_gap_mm: number;
  quarter_turn_tilt_deg: number;
  alignment_gain_mm: number;
  max_gap_mm?: number | null;
  within_max_gap: boolean;
}

export interface SurfaceTaskEval {
  schema: "tatbot.surface-task-eval/1";
  task: SurfaceTaskSpec;
  site_id: string;
  overall_grade: "feasible" | "marginal" | "blocked";
  composite_score: number;
  recommended_pose: string;
  recommended_support: string;
  recommended_pole: string;
  clear_zone: {
    clear_width_mm: number;
    clear_height_mm: number;
    effective_width_mm: number;
    effective_height_mm: number;
    margin_width_mm: number;
    margin_height_mm: number;
    fits: boolean;
  };
  curvature: FootprintCurvatureResult;
  coverage: {
    scan_axis: "along_limb_lower_curvature" | "transverse";
    swath_mm: number;
    step_mm: number;
    estimated_passes: number;
    estimated_path_length_mm: number;
  } | null;
  warnings: string[];
  blockers: string[];
  recommendations: string[];
  setup: SharedSiteSetup;
}

/** Analytic SKIN1/C3 tangent edge gap (mm) and edge tilt (deg) on a cylinder of radius R. */
export function cylinderRimContact(radiusMm: number, chordMm: number): { gapMm: number; tiltDeg: number } {
  if (!(radiusMm > 0) || !(chordMm > 0)) return { gapMm: 0, tiltDeg: 0 };
  const half = chordMm * 0.5;
  if (half >= radiusMm) return { gapMm: radiusMm, tiltDeg: 90 };
  const gapMm = radiusMm - Math.sqrt(radiusMm * radiusMm - half * half);
  const tiltDeg = (Math.asin(half / radiusMm) * 180) / Math.PI;
  return { gapMm, tiltDeg };
}

export function evaluateFootprintCurvature(
  footprint: ToolFootprint,
  limbRadiusMm: number | null,
): FootprintCurvatureResult {
  if (footprint.kind === "point" || limbRadiusMm === null || limbRadiusMm <= 0) {
    return {
      applicable: false,
      aligned_gap_mm: 0,
      aligned_tilt_deg: 0,
      quarter_turn_gap_mm: 0,
      quarter_turn_tilt_deg: 0,
      alignment_gain_mm: 0,
      within_max_gap: true,
    };
  }
  const minor = Math.min(footprint.length_mm, footprint.width_mm);
  const major = Math.max(footprint.length_mm, footprint.width_mm);
  const alignedChord = footprint.kind === "disk" ? major : footprint.align_lower_curvature ? minor : major;
  const quarterChord = footprint.kind === "disk" ? major : footprint.align_lower_curvature ? major : minor;
  const aligned = cylinderRimContact(limbRadiusMm, alignedChord);
  const quarter = cylinderRimContact(limbRadiusMm, quarterChord);
  const within = footprint.max_gap_mm === null || aligned.gapMm <= footprint.max_gap_mm;
  return {
    applicable: true,
    limb_radius_mm: Math.round(limbRadiusMm * 100) / 100,
    aligned_chord_mm: Math.round(alignedChord * 1000) / 1000,
    aligned_gap_mm: Math.round(aligned.gapMm * 1000) / 1000,
    aligned_tilt_deg: Math.round(aligned.tiltDeg * 100) / 100,
    quarter_turn_gap_mm: Math.round(quarter.gapMm * 1000) / 1000,
    quarter_turn_tilt_deg: Math.round(quarter.tiltDeg * 100) / 100,
    alignment_gain_mm: Math.round(Math.max(0, quarter.gapMm - aligned.gapMm) * 1000) / 1000,
    max_gap_mm: footprint.max_gap_mm,
    within_max_gap: within,
  };
}

/** Local browser-side evaluator matching `tatbot_contracts.surface_task.evaluate_surface_task`. */
export function evaluateSurfaceTaskLocal(task: SurfaceTaskSpec): SurfaceTaskEval | null {
  const setup = resolveSiteSetup(task.site_id);
  if (!setup) return null;

  const [uM, vM] = setup.constellation?.clear_zone_uv_m ?? [0, 0];
  const clearUMm = Math.round(uM * 20000) / 10;
  const clearVMm = Math.round(vM * 20000) / 10;

  let padU = task.tool.kind === "point" ? 0 : task.tool.length_mm;
  let padV = task.tool.kind === "point" ? 0 : task.tool.width_mm;
  if (task.tool.kind === "rectangle" && !task.tool.align_lower_curvature) {
    [padU, padV] = [padV, padU];
  }
  const effU = Math.round((task.height_mm + padU) * 10) / 10;
  const effV = Math.round((task.width_mm + padV) * 10) / 10;
  const marginU = Math.round((clearUMm - effU) * 10) / 10;
  const marginV = Math.round((clearVMm - effV) * 10) / 10;
  const fits = clearUMm > 0 && clearVMm > 0 && marginU >= 0 && marginV >= 0;

  const curvature = evaluateFootprintCurvature(task.tool, getSiteLimbRadiusMm(setup.site_id));
  let coverage: SurfaceTaskEval["coverage"] = null;
  if ((task.task_mode === "fill_cover" || task.task_mode === "ultrasound_scan") && task.tool.kind !== "point") {
    const swathMm = Math.max(1, curvature.aligned_chord_mm ?? task.tool.width_mm);
    const stepMm = Math.max(1, swathMm * 0.85);
    const passes = Math.max(1, Math.ceil(task.width_mm / stepMm));
    coverage = {
      scan_axis: task.tool.align_lower_curvature ? "along_limb_lower_curvature" : "transverse",
      swath_mm: Math.round(swathMm * 100) / 100,
      step_mm: Math.round(stepMm * 100) / 100,
      estimated_passes: passes,
      estimated_path_length_mm: Math.round(passes * task.height_mm * 10) / 10,
    };
  }

  const baseGrade = setup.feasibility?.grade ?? "marginal";
  const warnings: string[] = [];
  const blockers: string[] = [];
  const recommendations: string[] = [];

  if (baseGrade === "needs_pose_variant") blockers.push("site_needs_pose_variant");
  else if (baseGrade === "marginal") warnings.push("site_setup_marginal");
  if (!fits) warnings.push("task_exceeds_clear_zone");
  if (curvature.applicable && !curvature.within_max_gap) blockers.push("footprint_rim_gap_exceeded");
  else if (curvature.applicable && curvature.alignment_gain_mm >= 0.5) {
    recommendations.push(
      `Align probe major axis along lower-curvature limb axis (saves ${curvature.alignment_gain_mm.toFixed(2)} mm gap).`,
    );
  }

  const overall_grade: SurfaceTaskEval["overall_grade"] = blockers.length
    ? "blocked"
    : baseGrade === "marginal" || !fits
      ? "marginal"
      : "feasible";

  let score = 100 - (baseGrade === "marginal" ? 20 : baseGrade === "needs_pose_variant" ? 55 : 0);
  if (!fits) score -= Math.min(30, 10 + (Math.max(0, -marginU) + Math.max(0, -marginV)) * 0.4);
  if (curvature.applicable) {
    score -= curvature.within_max_gap ? Math.min(10, curvature.aligned_gap_mm * 5) : 35;
  }

  return {
    schema: "tatbot.surface-task-eval/1",
    task: { ...task, site_id: setup.site_id },
    site_id: setup.site_id,
    overall_grade,
    composite_score: Math.round(Math.max(0, Math.min(100, score)) * 100) / 100,
    recommended_pose: task.pose_override ?? setup.recommended_pose,
    recommended_support: setup.recommended_support,
    recommended_pole: setup.recommended_pole,
    clear_zone: {
      clear_width_mm: clearVMm,
      clear_height_mm: clearUMm,
      effective_width_mm: effV,
      effective_height_mm: effU,
      margin_width_mm: marginV,
      margin_height_mm: marginU,
      fits,
    },
    curvature,
    coverage,
    warnings,
    blockers,
    recommendations,
    setup,
  };
}

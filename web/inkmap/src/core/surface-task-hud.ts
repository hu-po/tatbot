import {
  evaluateSurfaceTaskLocal,
  SURFACE_TASK_SCHEMA,
  TOOL_FOOTPRINT_PRESETS,
  type SurfaceTaskMode,
  type ToolFootprint,
} from "../../../shared/studio-scene/surface-task.ts";
import type { AtlasIndex } from "./atlas.ts";
import type { Placement } from "./schema.ts";
import { lookupSiteSetup } from "./site-setup.ts";

export const STUDIO_TASKS = {
  line_draw: { label: "Tattoo line", tool: TOOL_FOOTPRINT_PRESETS.needle_point },
  fill_cover: { label: "Tattoo fill", tool: TOOL_FOOTPRINT_PRESETS.needle_point },
  ultrasound_scan: { label: "Ultrasound 20×5", tool: TOOL_FOOTPRINT_PRESETS.ultrasound_linear_20x5 },
} satisfies Record<SurfaceTaskMode, { label: string; tool: ToolFootprint }>;

export function evaluateStudioSurfaceTask(
  mode: SurfaceTaskMode,
  placement: Placement | null,
  poseId: string,
  atlas?: Pick<AtlasIndex, "describe"> | null,
) {
  const site = placement ? placement.site ?? atlas?.describe(placement.anchor) : "forearm.inner";
  const setup = lookupSiteSetup(site);
  if (!setup) return null;
  const [width, height] = placement?.size_mm ?? [32, 40];
  const preset = STUDIO_TASKS[mode];
  return evaluateSurfaceTaskLocal({
    schema: SURFACE_TASK_SCHEMA,
    task_id: placement?.id ?? "studio-preview",
    name: preset.label,
    site_id: setup.site_id,
    task_mode: mode,
    width_mm: width,
    height_mm: height,
    rotation_rad: placement?.rotation_rad ?? 0,
    mirror: placement?.mirror ?? false,
    pose_override: poseId,
    tool: preset.tool,
  });
}

/** Thin Inkmap adapter around the shared `web/shared/studio-scene/contract.ts`. */
import { poseRecord } from "./pose.ts";
import {
  resolveStudioLayout,
  type SharedStudioLayout,
  type StudioBounds,
  type StudioLightingPreset,
} from "../../../shared/studio-scene/contract.ts";

export {
  lookupSupportSpec,
  resolveStudioLayout,
  STUDIO_SCENE,
  type SharedStudioLayout,
  type StudioBounds,
  type StudioLightingPreset,
} from "../../../shared/studio-scene/contract.ts";

export type SupportKind = "floor" | "bed" | "chair";

export function supportIdForPose(poseId: string): string | null {
  try {
    return poseRecord(poseId).support_id || null;
  } catch {
    return null;
  }
}

export function supportKindForPose(poseId: string): SupportKind {
  return computeStudioLayout(poseId, { min: [0, 0, 0], max: [0.5, 0.5, 1.5] }).supportKind;
}

export function computeStudioLayout(poseId: string, bounds: StudioBounds): SharedStudioLayout {
  return resolveStudioLayout(supportIdForPose(poseId), bounds, undefined, poseId);
}

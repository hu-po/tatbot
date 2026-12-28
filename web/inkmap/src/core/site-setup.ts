/** 40-site body setup index loader, empirical rig telemetry, and clear-canvas helper. */
import type { StudioSetupOverlaySpec } from "../../../shared/studio-scene/contract.ts";
import type { RigQaEntry } from "../../../shared/studio-scene/rig-qa.ts";
import {
  buildSharedSiteSetupOverlay,
  resolveSiteEmpirical,
  resolveSiteSetup,
  SITE_SETUP_LIST,
  type SharedSiteSetup,
} from "../../../shared/studio-scene/site-setup.ts";
import type { PlacementSite } from "./schema.ts";

export type AspectRatio = "1:1" | "3:4" | "4:3" | "9:16" | "16:9";
export type SiteSetupEntry = SharedSiteSetup;
export const SITE_SETUPS: SiteSetupEntry[] = SITE_SETUP_LIST;

const SUPPORTED_ASPECTS: readonly [AspectRatio, number][] = [
  ["9:16", 9 / 16],
  ["3:4", 3 / 4],
  ["1:1", 1],
  ["4:3", 4 / 3],
  ["16:9", 16 / 9],
];

/** Resolve an Inkmap PlacementSite or site ID string to its 40-site setup entry. */
export function lookupSiteSetup(
  site: Pick<PlacementSite, "id" | "laterality" | "aspect"> | string | null | undefined,
): SiteSetupEntry | null {
  return resolveSiteSetup(site);
}

/** Map a site's clear-canvas (u_m, v_m) envelope to the closest NB3 aspect ratio and full mm extents. */
export function clearCanvasAspect(entry: SiteSetupEntry | null): { aspectRatio: AspectRatio; widthMm: number; heightMm: number } {
  const uv = entry?.constellation?.clear_zone_uv_m;
  if (!uv || uv.length !== 2 || uv[0] <= 0 || uv[1] <= 0) {
    return { aspectRatio: "1:1", widthMm: 50, heightMm: 50 };
  }
  const [uM, vM] = uv;
  const ratio = vM / uM;
  let best: AspectRatio = "1:1";
  let bestErr = Infinity;
  for (const [name, target] of SUPPORTED_ASPECTS) {
    const err = Math.abs(Math.log(ratio / target));
    if (err < bestErr) {
      bestErr = err;
      best = name;
    }
  }
  return { aspectRatio: best, widthMm: Math.round(vM * 2000), heightMm: Math.round(uM * 2000) };
}

/** Build the human-readable studio resting pose context string for `POST /api/preview-skin`. */
export function formatPoseContext(entry: SiteSetupEntry | null): string {
  if (!entry) return "";
  const parts = [`site ${entry.label}`];
  if (entry.recommended_pose) parts.push(`resting pose '${entry.recommended_pose.replace(/-/g, " ")}'`);
  if (entry.recommended_support) parts.push(`supported on ${entry.recommended_support.replace(/-/g, " ")}`);
  if (entry.recommended_pole) parts.push(`viewed from ${entry.recommended_pole.replace(/-/g, " ")} camera angle`);
  return parts.join(", ");
}

/** Look up empirical ros-draw rig verification metrics for a body site (or `null` if sim-only). */
export function lookupSiteEmpirical(
  site: Pick<PlacementSite, "id" | "laterality" | "aspect"> | SiteSetupEntry | string | null | undefined,
): RigQaEntry | null {
  return resolveSiteEmpirical(site);
}

/** Build a `<TatbotStudioScene />` QA/Setup overlay spec from a 40-site setup entry + empirical status. */
export function buildSiteSetupOverlay(entry: SiteSetupEntry | null, poseId: string): StudioSetupOverlaySpec | null {
  // Coordinates belong to a posed mesh. Another library pose needs its own camera and dock fit.
  return entry?.recommended_pose === poseId ? buildSharedSiteSetupOverlay(entry) : null;
}

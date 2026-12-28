/** Shared 40-site body-setup index loader and resolver for Inkmap and Kiosk. */
import bodySitesJson from "../../../config/body-sites.json" with { type: "json" };
import setupIndexJson from "../../../config/body-site-setup-index.json" with { type: "json" };
import type { SetupOverlaySlot, SiteRigGeometry, StudioSetupOverlaySpec } from "./contract.ts";
import { rigQaForSite, type RigQaEntry } from "./rig-qa.ts";

export interface SharedSiteSetup {
  site_id: string;
  label: string;
  group: string;
  compliance_profile: string;
  recommended_pose: string;
  recommended_support: string;
  recommended_pole: string;
  pole_graze_deg: number;
  fallback_poses?: string[];
  fallback_poles?: string[];
  feasibility: { grade: "feasible" | "marginal" | "needs_pose_variant"; reasons: string[] };
  conditioning: { roll_std_deg: number; slide_std_mm: number; roll_slide_corr: number; pos_rms_mm: number };
  constellation: {
    sticker_count: number;
    clear_zone_uv_m: [number, number];
    overhead_vis_mean: number;
    protocol: {
      schema: "tatbot.constellation-protocol/1";
      id: string;
      site_id: string;
      label: string;
      coordinate_frame?: "geodesic_arc_m" | "tangent_xy_m";
      anchor_size_threshold_m: number;
      valid_edge_range_m: [number, number];
      slots: SetupOverlaySlot[];
      optimization?: Record<string, unknown>;
    };
  };
  arm_feasibility?: {
    reachable_frac: number;
    max_pos_err_mm: number;
    mean_pos_err_mm: number;
    support_clear: boolean;
    arm_occluded_frac: number;
    arm_reachable: boolean;
  };
  rig_geometry?: SiteRigGeometry;
}

export const SITE_SETUP_MAP = (
  setupIndexJson as unknown as { sites: Record<string, SharedSiteSetup> }
).sites;

export const SITE_SETUP_LIST: SharedSiteSetup[] = Object.values(SITE_SETUP_MAP).sort((a, b) =>
  a.label.localeCompare(b.label),
);

interface RawBodySitesCatalog {
  kiosk_sites?: Record<
    string,
    { id?: string; label?: string; radius_m?: number; setup_site?: string; setup_pose?: string; poses?: string[] }
  >;
  sim_sites?: Record<string, { kiosk_site_id?: string }>;
}

const CATALOG = bodySitesJson as unknown as RawBodySitesCatalog;

/** Kiosk site ID (or a bare word) -> the setup-index site it is set up as. Kiosk sites name it as `setup_site`. */
export const KIOSK_TO_INDEX_SITE: Record<string, string> = {
  forearm: "forearm.inner",
  thigh: "thigh.front",
  abdomen: "stomach",
  ...Object.fromEntries(
    Object.entries(CATALOG.kiosk_sites ?? {}).flatMap(([id, entry]) => (entry.setup_site ? [[id, entry.setup_site]] : [])),
  ),
};

/**
 * A kiosk site's setup. The index solved one pose per site with its stickers, camera and arm; a kiosk site that is used
 * in another pose (`setup_pose`: a neck is tattooed lying on the side and scanned lying on the back) shows that pose
 * and none of the solved rig, which holds only in the pose it was solved for.
 */
function kioskSetup(siteId: string, entry: SharedSiteSetup): SharedSiteSetup {
  const site = CATALOG.kiosk_sites?.[siteId];
  if (!site?.setup_pose) return entry;
  const { rig_geometry: _rig, arm_feasibility: _arm, ...rest } = entry;
  return {
    ...rest,
    label: site.label ?? entry.label,
    recommended_pose: site.setup_pose,
    fallback_poses: site.poses?.filter((pose) => pose !== site.setup_pose),
  };
}

/** Resolve a canonical 40-site ID, kiosk site ID, or structured site descriptor to its setup entry. */
export function resolveSiteSetup(
  site: { id: string; laterality?: string | null; aspect?: string | null } | string | null | undefined,
): SharedSiteSetup | null {
  if (!site) return null;
  if (typeof site === "string") {
    const key = site.trim().toLowerCase();
    if (!key) return null;
    if (SITE_SETUP_MAP[key]) return SITE_SETUP_MAP[key];
    const mapped = KIOSK_TO_INDEX_SITE[key];
    if (mapped && SITE_SETUP_MAP[mapped]) return kioskSetup(key, SITE_SETUP_MAP[mapped]);
    return SITE_SETUP_LIST.find((s) => s.label.toLowerCase().includes(key)) ?? null;
  }
  const base = site.id.toLowerCase().replace(/_/g, ".");
  const lat = site.laterality?.toLowerCase();
  const asp = site.aspect?.toLowerCase();
  const candidates = [
    lat === "left" && asp ? `${base}.${asp}.left` : "",
    lat === "left" ? `${base}.left` : "",
    asp ? `${base}.${asp}` : "",
    base,
    site.id.toLowerCase(),
    lat ? `${site.id.toLowerCase()}:${lat}` : "",
  ].filter(Boolean);
  for (const c of candidates) {
    if (SITE_SETUP_MAP[c]) return SITE_SETUP_MAP[c];
    const mapped = KIOSK_TO_INDEX_SITE[c];
    if (mapped && SITE_SETUP_MAP[mapped]) return kioskSetup(c, SITE_SETUP_MAP[mapped]);
  }
  return null;
}

/** Look up aggregated empirical ros-draw rig metrics for any site ID or alias. */
export function resolveSiteEmpirical(
  site: { id: string; laterality?: string | null; aspect?: string | null } | SharedSiteSetup | string | null | undefined,
): RigQaEntry | null {
  if (!site) return null;
  const setup = typeof site === "object" && "site_id" in site ? site : resolveSiteSetup(site);
  const id = setup?.site_id ?? (typeof site === "string" ? site.trim().toLowerCase() : "");
  return rigQaForSite(id) ?? rigQaForSite(KIOSK_TO_INDEX_SITE[id] ?? "");
}

/** Look up the nominal limb curvature radius (mm) for a site from `config/body-sites.json`. */
export function getSiteLimbRadiusMm(siteId: string | null | undefined): number | null {
  if (!siteId) return null;
  const setup = resolveSiteSetup(siteId);
  const canonical = setup?.site_id ?? siteId.trim().toLowerCase();
  const kioskId = CATALOG.sim_sites?.[canonical]?.kiosk_site_id ?? siteId.trim().toLowerCase();
  const rM = CATALOG.kiosk_sites?.[kioskId]?.radius_m;
  return typeof rM === "number" && rM > 0 ? Math.round(rM * 100000) / 100 : null;
}

/** Build a `<TatbotStudioScene />` QA/Setup overlay spec from a 40-site setup entry + empirical status. */
export function buildSharedSiteSetupOverlay(entry: SharedSiteSetup | null): StudioSetupOverlaySpec | null {
  if (!entry?.rig_geometry) return null;
  const emp = resolveSiteEmpirical(entry);
  const uv = entry.constellation?.clear_zone_uv_m;
  return {
    rigGeometry: entry.rig_geometry,
    clearZoneUvM: uv && uv.length === 2 ? [uv[0], uv[1]] : undefined,
    slots: entry.constellation?.protocol?.slots ?? [],
    poleLabel: entry.recommended_pole,
    feasibilityGrade: entry.feasibility?.grade,
    empiricalStatus: emp?.status,
  };
}

import empiricalJson from "../../../config/body-site-empirical.json" with { type: "json" };

export type RigQaStatus = "rig_verified" | "real_regression" | "insufficient";

export interface RigQaEntry {
  site_id: string;
  status: RigQaStatus;
  evidence_id: string;
  ok_count: number;
  run_count: number;
  fail_count: number;
  refused_count: number;
  incomplete_count: number;
  reasons: string[];
}

interface RigQaSummary {
  schema: string;
  evidence_id: string | null;
  sites: Record<string, Omit<RigQaEntry, "evidence_id" | "status"> & { status: string }>;
}

export function rigQaForSite(siteId: string, summary: RigQaSummary = empiricalJson): RigQaEntry | null {
  const { schema, evidence_id, sites } = summary;
  if (schema !== "tatbot.body-site-empirical/2" || !evidence_id || !/^[0-9a-f]{64}$/.test(evidence_id)) return null;
  if (!Object.hasOwn(sites, siteId)) return null;
  const entry = sites[siteId];
  const { status } = entry;
  if (status !== "rig_verified" && status !== "real_regression" && status !== "insufficient") return null;
  return { ...entry, status, evidence_id };
}

export function rigQaLabel(entry: RigQaEntry): string {
  const label = {
    rig_verified: "Rig draws completed",
    real_regression: "Rig QA flagged",
    insufficient: "Rig evidence incomplete",
  }[entry.status];
  return `${label} · ${entry.ok_count}/${entry.run_count} practice-skin draws complete`;
}

const QA_REASONS: Record<string, string> = {
  clear_zone_refusals: "Sticker clearance refusal",
  median_reproj_rms_px: "High marker reprojection error",
  track_accept_rate: "Low tracking acceptance",
};

export function rigQaReasons(entry: RigQaEntry): string[] {
  return entry.reasons.map((reason) => QA_REASONS[reason.split("=")[0]]).filter(Boolean);
}

/** Atlas pose catalog and lookup backed directly by `config/body-site-setup-index.json`
 *  (the same 40-site setup index rendered in `body_site_qa_atlas.html`) and `config/inkmap/body-poses.json`. */
import { POSE_SUPPORTS } from "../../../shared/studio-scene/contract.ts";
import bodyPosesJson from "../../../../config/inkmap/body-poses.json" with { type: "json" };
import viewsJson from "../../../../config/inkmap/body-poses.views.json" with { type: "json" };
import setupIndexJson from "../../../../config/body-site-setup-index.json" with { type: "json" };

export interface AtlasPoseEntry {
  id: string;
  label: string;
  supportId: string;
  supportKind: "bed" | "chair" | "floor";
  views: string[];
  primarySites: string[];
  fallbackSites: string[];
}

interface RawSite {
  label?: string;
  recommended_pose?: string;
  recommended_support?: string;
  fallback_poses?: string[];
}

const rawSites = (setupIndexJson.sites ?? {}) as Record<string, RawSite>;
const rawPoses = (bodyPosesJson.poses ?? {}) as Record<string, { label?: string; support_id?: string }>;

/** The views each pose presents. A paired view lists its poses by examined side. */
const VIEWS_BY_POSE = new Map<string, string[]>();
for (const [name, { poses }] of Object.entries(viewsJson)) {
  const bySide: [string, string[]][] = Array.isArray(poses)
    ? [[name, poses]]
    : Object.entries(poses).map(([side, ids]) => [`${name}.${side}`, ids]);
  for (const [view, ids] of bySide)
    for (const id of ids) VIEWS_BY_POSE.set(id, [...(VIEWS_BY_POSE.get(id) ?? []), view]);
}

function prettyPoseLabel(id: string): string {
  const fromMeta = rawPoses[id]?.label;
  if (fromMeta) {
    return fromMeta.charAt(0).toUpperCase() + fromMeta.slice(1);
  }
  return id
    .split("-")
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

/** The catalog owns pose availability. Site recommendations only annotate it. */
export const ATLAS_POSES: readonly AtlasPoseEntry[] = (() => {
  const map = new Map<string, AtlasPoseEntry>();
  const ensure = (poseId: string, fallbackSupport?: string): AtlasPoseEntry => {
    let entry = map.get(poseId);
    if (!entry) {
      const sup = rawPoses[poseId]?.support_id ?? fallbackSupport ?? "tattoo-bed-v1";
      entry = {
        id: poseId,
        label: prettyPoseLabel(poseId),
        supportId: sup,
        supportKind: POSE_SUPPORTS[poseId].support_kind,
        views: VIEWS_BY_POSE.get(poseId) ?? [],
        primarySites: [],
        fallbackSites: [],
      };
      map.set(poseId, entry);
    }
    return entry;
  };

  for (const id of bodyPosesJson.pose_ids) if (POSE_SUPPORTS[id]) ensure(id);
  for (const [siteId, site] of Object.entries(rawSites)) {
    const label = site.label ?? siteId;
    if (site.recommended_pose) {
      ensure(site.recommended_pose, site.recommended_support).primarySites.push(label);
    }
    for (const fb of site.fallback_poses ?? []) {
      ensure(fb).fallbackSites.push(label);
    }
  }
  return [...map.values()].sort((a, b) => a.id.localeCompare(b.id));
})();

const POSE_BY_ID = new Map(ATLAS_POSES.map((p) => [p.id, p]));

const POSE_SYNONYMS: Record<string, string> = {
  "on back": "supine",
  "lying on back": "supine",
  "face up": "supine",
  "on stomach": "prone",
  "lying on stomach": "prone",
  "face down": "prone",
  "left side": "side-lying-left",
  "right side": "side-lying-right",
  "reclined": "reclined-seated",
  "recline": "reclined-seated",
  "sit upright": "seated-upright-arm-table",
  "sitting upright": "seated-upright-arm-table",
  "arm table": "seated-upright-arm-table",
  "sit forward": "seated-forward",
  "leaning forward": "seated-forward",
  "knee bent": "supine-knee-bent",
  "knee bolster": "supine-knee-bolster",
};

function norm(s: string): string {
  return s.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

/** Find a matching 40-site atlas entry by site id or label fragment. */
function matchAtlasSite(query: string): { id: string; site: RawSite } | null {
  const q = norm(query);
  if (!q) return null;
  for (const [id, site] of Object.entries(rawSites)) {
    const idNorm = norm(id);
    const labelNorm = norm(site.label ?? id);
    if (q === idNorm || q === labelNorm) return { id, site };
  }
  for (const [id, site] of Object.entries(rawSites)) {
    const idNorm = norm(id);
    const labelNorm = norm(site.label ?? id);
    if (labelNorm.includes(q) || q.includes(labelNorm) || q.includes(idNorm)) {
      return { id, site };
    }
  }
  return null;
}

/** Resolve a natural user query (pose id, label, colloquial phrase, or body site) to an atlas pose. */
export function resolveAtlasPose(query: string): {
  pose: AtlasPoseEntry;
  alternatives: AtlasPoseEntry[];
  matchedSiteLabel?: string;
} | null {
  const q = norm(query);
  if (!q) return null;
  const slug = q.replace(/\s+/g, "-");
  const exact = POSE_BY_ID.get(slug);
  if (exact) return { pose: exact, alternatives: [] };
  const [pose, ...alternatives] = ATLAS_POSES.filter(p => p.views.some(view => norm(view) === q));
  if (pose) return { pose, alternatives };

  for (const [phrase, targetId] of Object.entries(POSE_SYNONYMS)) {
    if (q.includes(phrase)) {
      const p = POSE_BY_ID.get(targetId);
      if (p) return { pose: p, alternatives: [] };
    }
  }

  // Token overlap against pose id + label
  const tokens = q.split(" ").filter((t) => t.length > 1);
  let best: { pose: AtlasPoseEntry; score: number } | null = null;
  for (const p of ATLAS_POSES) {
    const hay = `${norm(p.id)} ${norm(p.label)}`;
    const hits = tokens.filter((t) => hay.includes(t)).length;
    if (hits > 0) {
      const score = hits * 10 - Math.abs(hay.split(" ").length - tokens.length);
      if (!best || score > best.score) best = { pose: p, score };
    }
  }
  if (best && best.score >= 8) {
    return { pose: best.pose, alternatives: [] };
  }

  // Fall back to matching a body site from the 40-site atlas
  const siteMatch = matchAtlasSite(q);
  if (siteMatch?.site.recommended_pose) {
    const primary = POSE_BY_ID.get(siteMatch.site.recommended_pose);
    if (primary) {
      const alts = (siteMatch.site.fallback_poses ?? [])
        .map((id) => POSE_BY_ID.get(id))
        .filter((p): p is AtlasPoseEntry => Boolean(p && p.id !== primary.id));
      return { pose: primary, alternatives: alts, matchedSiteLabel: siteMatch.site.label ?? siteMatch.id };
    }
  }
  return null;
}

/** List atlas poses, optionally filtered by a body site or support/pose keyword. */
export function listAtlasPoses(filter?: string): {
  heading: string;
  poses: AtlasPoseEntry[];
} {
  const q = norm(filter ?? "");
  if (!q) {
    return {
      heading: `Here are all ${ATLAS_POSES.length} supported studio poses — click one to switch:`,
      poses: [...ATLAS_POSES],
    };
  }
  const views = ATLAS_POSES.filter(p => p.views.some(view => norm(view) === q || norm(view).startsWith(q + " ")));
  if (views.length) return { heading: `Poses for ${filter?.trim()}`, poses: views };
  const siteMatch = matchAtlasSite(q);
  if (siteMatch?.site.recommended_pose) {
    const ids = [siteMatch.site.recommended_pose, ...(siteMatch.site.fallback_poses ?? [])];
    const seen = new Set<string>();
    const poses = ids
      .filter((id) => !seen.has(id) && (seen.add(id), true))
      .map((id) => POSE_BY_ID.get(id))
      .filter((p): p is AtlasPoseEntry => Boolean(p));
    if (poses.length) {
      return {
        heading: `Atlas poses for ${siteMatch.site.label ?? siteMatch.id} (recommended first):`,
        poses,
      };
    }
  }
  const filtered = ATLAS_POSES.filter((p) => {
    const hay = `${norm(p.id)} ${norm(p.label)} ${p.supportKind}`;
    return hay.includes(q);
  });
  if (filtered.length) {
    return { heading: `Matching atlas poses for "${filter?.trim()}":`, poses: filtered };
  }
  return {
    heading: `All ${ATLAS_POSES.length} supported studio poses:`,
    poses: [...ATLAS_POSES],
  };
}

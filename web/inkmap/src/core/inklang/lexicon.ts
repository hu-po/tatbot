import sitesJson from "../../../../../config/inkmap/sites.json" with { type: "json" };
import { InkLangError } from "./errors.ts";
import type { Laterality, Level, SitePhrase } from "./types.ts";

export interface SiteEntry {
  name: string;
  group: string;
  laterality: "sided" | "midline" | "any";
  geometry: "flat" | "wrap" | "crease";
  ncic_site: string;
  aspects?: string[];
  aliases?: string[];
  plural?: boolean;
  fma?: string;
  uberon?: string;
  parent?: string;
  anchor?: string;
}

export interface ZoneEntry {
  name: string;
  laterality: "sided" | "midline";
  members: string[];
  aliases?: string[];
}

interface SiteHit {
  id: string;
  aspect: string | null;
  level: Level | null;
}

interface CompoundAlias {
  site: string;
  aspect?: string;
  level?: Level;
  canonical?: boolean;
}

export interface RawLexiconData {
  inklang: string;
  sites: Record<string, SiteEntry>;
  zones: Record<string, ZoneEntry>;
  compound_aliases: Record<string, CompoundAlias>;
  aspects: Record<string, string[]>;
  laterality_words: Record<string, string[]>;
  levels: Record<string, string[]>;
}

export interface InkLangLexicon {
  readonly version: string;
  readonly sites: Record<string, SiteEntry>;
  readonly zones: Record<string, ZoneEntry>;
  readonly siteMap: Map<string, SiteHit>;
  readonly canonicalPhrase: Map<string, string>;
  readonly aspectWords: Map<string, string>;
  readonly lateralityWords: Map<string, Laterality>;
  readonly levelWords: Map<string, Level>;
}

export function normalizeWords(value: string): string[] {
  return value
    .toLowerCase()
    .split(/[\s,!?;:()"-]+|\.(?!\d)/)
    .filter((token) => token.length > 0);
}

export const wordKey = (words: string[]): string => words.join(" ");

function buildWordMap<T extends string>(entries: Record<string, string[]>): Map<string, T> {
  const map = new Map<string, T>();
  for (const [id, aliases] of Object.entries(entries)) {
    map.set(id, id as T);
    for (const alias of aliases) map.set(alias, id as T);
  }
  return map;
}

export function createLexicon(raw: RawLexiconData): InkLangLexicon {
  const siteMap = new Map<string, SiteHit>();
  const canonicalPhrase = new Map<string, string>();
  for (const [id, entry] of Object.entries(raw.sites)) {
    for (const phrase of [id, entry.name, ...(entry.aliases ?? [])]) {
      siteMap.set(wordKey(normalizeWords(phrase)), { id, aspect: null, level: null });
    }
  }
  for (const [id, entry] of Object.entries(raw.zones)) {
    for (const phrase of [id, entry.name, ...(entry.aliases ?? [])]) {
      siteMap.set(wordKey(normalizeWords(phrase)), { id, aspect: null, level: null });
    }
  }
  for (const [phrase, target] of Object.entries(raw.compound_aliases)) {
    siteMap.set(wordKey(normalizeWords(phrase)), {
      id: target.site,
      aspect: target.aspect ?? null,
      level: target.level ?? null,
    });
    if (target.canonical) {
      canonicalPhrase.set(`${target.site}|${target.aspect ?? ""}|${target.level ?? ""}`, phrase);
    }
  }
  return {
    version: raw.inklang,
    sites: raw.sites,
    zones: raw.zones,
    siteMap,
    canonicalPhrase,
    aspectWords: buildWordMap<string>(raw.aspects),
    lateralityWords: buildWordMap<Laterality>(raw.laterality_words),
    levelWords: buildWordMap<Level>(raw.levels),
  };
}

export const DEFAULT_LEXICON = createLexicon(sitesJson as unknown as RawLexiconData);
export const INKLANG_VERSION: string = DEFAULT_LEXICON.version;
export const SITES = DEFAULT_LEXICON.sites;
export const ZONES = DEFAULT_LEXICON.zones;
export const ASPECT_WORDS = DEFAULT_LEXICON.aspectWords;
export const LATERALITY_WORDS = DEFAULT_LEXICON.lateralityWords;
export const LEVEL_WORDS = DEFAULT_LEXICON.levelWords;

export function isZone(id: string, lexicon: InkLangLexicon = DEFAULT_LEXICON): boolean {
  return id in lexicon.zones;
}

export function findSiteSuffix(
  tokens: string[],
  from = 0,
  lexicon: InkLangLexicon = DEFAULT_LEXICON,
): { hit: SiteHit; start: number } | null {
  for (let start = from; start < tokens.length; start++) {
    const hit = lexicon.siteMap.get(wordKey(tokens.slice(start)));
    if (hit) return { hit, start };
  }
  return null;
}

export function exactSiteHit(tokens: string[], lexicon: InkLangLexicon = DEFAULT_LEXICON): SiteHit | null {
  return lexicon.siteMap.get(wordKey(tokens)) ?? null;
}

export function preferredSiteWords(
  site: Pick<SitePhrase, "id" | "laterality" | "aspect" | "level">,
  lexicon: InkLangLexicon = DEFAULT_LEXICON,
): string {
  const spec = lexicon.sites[site.id] ?? lexicon.zones[site.id];
  if (!spec) throw new InkLangError("INKLANG_UNKNOWN_SITE", `unknown site "${site.id}"`, "site.id");
  const parts: string[] = [];
  if (site.laterality !== null) parts.push(site.laterality);
  const compound = lexicon.canonicalPhrase.get(`${site.id}|${site.aspect ?? ""}|${site.level ?? ""}`);
  if (compound) {
    parts.push(compound);
  } else {
    if (site.level !== null) parts.push(site.level);
    if (site.aspect !== null) parts.push(site.aspect);
    parts.push(spec.name);
  }
  return parts.join(" ");
}

export function validateSitePhrase(sitePhrase: SitePhrase, lexicon: InkLangLexicon = DEFAULT_LEXICON): void {
  const site = lexicon.sites[sitePhrase.id];
  const zone = lexicon.zones[sitePhrase.id];
  if (!site && !zone) {
    throw new InkLangError("INKLANG_UNKNOWN_SITE", `unknown site "${sitePhrase.id}"`, "site.id");
  }
  const lateralityRule = (site ?? zone).laterality;
  if (sitePhrase.laterality === "center" && lateralityRule === "sided") {
    throw new InkLangError(
      "INKLANG_INVALID_LATERALITY",
      `${sitePhrase.id} is a sided site; center does not apply`,
      "site.laterality",
    );
  }
  if (
    (sitePhrase.laterality === "left" || sitePhrase.laterality === "right")
    && lateralityRule === "midline"
  ) {
    throw new InkLangError(
      "INKLANG_INVALID_LATERALITY",
      `${sitePhrase.id} is a midline site; left/right do not apply`,
      "site.laterality",
    );
  }
  if (sitePhrase.aspect !== null) {
    if (zone) {
      throw new InkLangError(
        "INKLANG_INVALID_ASPECT",
        `zones take no aspect ("${sitePhrase.aspect}" on ${sitePhrase.id})`,
        "site.aspect",
      );
    }
    if (!(site.aspects ?? []).includes(sitePhrase.aspect)) {
      throw new InkLangError(
        "INKLANG_INVALID_ASPECT",
        `aspect "${sitePhrase.aspect}" not allowed on ${sitePhrase.id}`,
        "site.aspect",
      );
    }
  }
  if (sitePhrase.level !== null && zone) {
    throw new InkLangError(
      "INKLANG_INVALID_LEVEL",
      `zones take no level ("${sitePhrase.level}" on ${sitePhrase.id})`,
      "site.level",
    );
  }
  if (sitePhrase.region_uv) {
    if (
      sitePhrase.region_uv.length !== 2
      || sitePhrase.region_uv.some((value) => !Number.isFinite(value) || value < 0 || value > 1)
    ) {
      throw new InkLangError("INKLANG_PARSE_SYNTAX", "region_uv must contain two values in [0,1]", "site.region_uv");
    }
  }
  const relation = sitePhrase.relation;
  if (!relation) return;
  if (relation.kind === "between") {
    if (!relation.other || !(relation.other.id in lexicon.sites)) {
      throw new InkLangError(
        "INKLANG_INVALID_RELATION",
        "between needs a second known leaf site",
        "site.relation.other",
      );
    }
    validateSitePhrase({
      id: relation.other.id,
      laterality: relation.other.laterality,
      aspect: null,
      level: null,
    }, lexicon);
  } else if (
    typeof relation.offset_m !== "number"
    || !(relation.offset_m > 0)
    || relation.offset_m > 0.5
  ) {
    throw new InkLangError(
      "INKLANG_INVALID_RELATION",
      "relation offset must be in (0, 0.5] m",
      "site.relation.offset_m",
    );
  }
}

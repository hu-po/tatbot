import { DEFAULT_LEXICON, type InkLangLexicon, preferredSiteWords, validateSitePhrase } from "./lexicon.ts";
import type { RelKind, SitePhrase } from "./types.ts";

const RELATION_WORD: Record<Exclude<RelKind, "between">, string> = {
  above: "above",
  below: "below",
  behind: "behind",
  in_front: "in front of",
  beside: "beside",
};

export function realizePlacement(site: SitePhrase, lexicon: InkLangLexicon = DEFAULT_LEXICON): string {
  validateSitePhrase(site, lexicon);
  const relation = site.relation;
  if (!relation) return `on the ${preferredSiteWords(site, lexicon)}`;
  if (relation.kind === "between") {
    const other = relation.other!;
    return `between the ${preferredSiteWords(site, lexicon)} and the ${preferredSiteWords({
      id: other.id,
      laterality: other.laterality,
      aspect: null,
      level: null,
    }, lexicon)}`;
  }
  const measure = relation.render ? `${relation.render} ` : "";
  return `${measure}${RELATION_WORD[relation.kind]} the ${preferredSiteWords(site, lexicon)}`;
}

export { preferredSiteWords as realizeSiteWords } from "./lexicon.ts";

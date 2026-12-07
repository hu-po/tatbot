import { before, test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import type { BufferGeometry } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { anchorToPoint } from "../src/core/anchor.ts";
import { AtlasIndex, parseAtlas } from "../src/core/atlas.ts";
import {
  BODY_SPEC,
  MODEL_SPEC_ID,
  REST_SURFACE_SHA256,
  buildSkin,
  canonicalSurfaceBytes,
} from "../src/core/body.ts";
import {
  DEFAULT_LEXICON,
  SITES,
  acceptResolutionCandidate,
  createLexicon,
  intentFromSite,
  parsePlacement,
  realizePlacement,
  resolveIntent,
  type RawLexiconData,
  type SitePhrase,
} from "../src/core/inklang/index.ts";
import { parseSentence } from "../src/core/lang.ts";
import { sha256Hex } from "../src/core/sha256.ts";
import { canonicalJson, resolvePrompt } from "../tools/resolve.ts";

let index: AtlasIndex;
let rest: BufferGeometry;

before(async () => {
  const bytes = readFileSync(new URL(`../public/${BODY_SPEC.path}`, import.meta.url));
  const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const gltf = await new GLTFLoader().parseAsync(buffer, "");
  const skin = buildSkin(gltf.scene);
  rest = skin.geometry;
  const raw = JSON.parse(readFileSync(
    new URL(`../public/bodies/${MODEL_SPEC_ID}.regions.json`, import.meta.url),
    "utf8",
  ));
  index = new AtlasIndex(parseAtlas(raw, skin.centroids.length / 3), skin.geometry, skin.centroids);
  assert.equal(await sha256Hex(canonicalSurfaceBytes(skin.geometry)), REST_SURFACE_SHA256);
});

test("InkLang parses placement descriptions independently of design wording", () => {
  const refined = parsePlacement("left upper inner forearm");
  assert.equal(refined.canonical_phrase, "on the left upper inner forearm");
  assert.deepEqual(refined.site, {
    id: "forearm", laterality: "left", aspect: "inner", level: "upper",
  });
  assert.deepEqual(
    parsePlacement("two inches below the left forearm").site?.relation,
    { kind: "below", offset_m: 0.0508, render: "two inches" },
  );
  assert.equal(parsePlacement("popliteal fossa").site?.id, "knee_ditch");
  assert.equal(parsePlacement("a fine line octopus on the left knee ditch").site, null);
  assert.equal(realizePlacement(parseSentence("a fine line octopus on the left knee ditch").site), "on the left knee ditch");
});

test("ordinary determiners work in direct, refined and relative placement phrases", async () => {
  for (const [prompt, canonical] of [
    ["on my left forearm", "on the left forearm"],
    ["on your right forearm", "on the right forearm"],
    ["on left forearm", "on the left forearm"],
    ["my left forearm", "on the left forearm"],
    ["on the inside of my left forearm", "on the left inner forearm"],
    ["on the outside of your right forearm", "on the right outer forearm"],
    ["two inches below my left collarbone", "two inches below the left collarbone"],
    ["behind my left ear", "behind the left ear"],
    ["between my shoulders", "between the shoulders"],
  ]) {
    const expected = await resolvePrompt({ prompt: canonical });
    const actual = await resolvePrompt({ prompt });
    assert.equal(actual.status, expected.status, prompt);
    assert.deepEqual(actual.intent.site, expected.intent.site, prompt);
    assert.deepEqual(actual.anchor, expected.anchor, prompt);
  }
  assert.equal(parseSentence("a koi on my left forearm").motif, "koi");
});

test("placement vetoes cannot become artwork through the compatibility adapter", async () => {
  for (const prompt of [
    "not on the left forearm", "not on my left forearm", "a rose not on my left forearm",
    "never on my left forearm", "don't put it on my left forearm", "don’t place it on my left forearm",
    "do not draw a rose on my left forearm", "avoid placing a rose on my left forearm",
    "no tattoo on my left forearm", "a rose not two inches below my left collarbone",
  ]) {
    assert.equal((await resolvePrompt({ prompt })).status, "rejected", prompt);
    assert.throws(() => parseSentence(prompt), /where the tattoo should not go/, prompt);
  }
});

test("negation inside artwork remains distinct from a placement veto", async () => {
  for (const [motif, prompt] of [
    ["forget me not", "a forget me not on my left forearm"],
    ["forget me not", "a forget-me-not on the left forearm"],
    ["flower without leaves", "a flower without leaves on my left forearm"],
    ["no regrets", "no regrets on my left forearm"],
  ]) {
    assert.equal(parseSentence(prompt).motif, motif);
    assert.equal((await resolvePrompt({ prompt })).status, "resolved", prompt);
  }
});

test("interactive resolution exposes eligible laterality choices", () => {
  const result = resolveIntent(parsePlacement("forearm"), index);
  assert.equal(result.status, "needs_choice");
  assert.deepEqual(result.candidates.map((candidate) => candidate.laterality).sort(), ["left", "right"]);
  const accepted = acceptResolutionCandidate(result, 1, index);
  assert.equal(accepted.status, "resolved");
  assert.equal(accepted.choice?.laterality, "right");
  assert.ok(index.isValidAnchor(accepted.anchor!));
});

for (const site of ["sternum", "center chest"]) {
  test(`beside the ${site} offers each label on that side of the body`, () => {
    const reference = resolveIntent(parsePlacement(site), index);
    const result = resolveIntent(parsePlacement(`beside the ${site}`), index);
    assert.equal(reference.status, "resolved");
    assert.equal(result.status, "needs_choice");
    const referenceX = anchorToPoint(rest, reference.anchor!).p.x;
    for (const side of ["left", "right"]) {
      const i = result.candidates.findIndex(candidate => candidate.label === `${side} of ${site}`);
      const chosen = acceptResolutionCandidate(result, i, index);
      assert.equal(chosen.status, "resolved");
      const dx = anchorToPoint(rest, chosen.anchor!).p.x - referenceX;
      assert.ok(side === "left" ? dx > 0 : dx < 0, `${side} of ${site} moved ${dx * 1000} mm along body x`);
    }
  });
}

test("between phrases with an unsided second site expose laterality choices instead of rejecting", () => {
  for (const [prompt, expectedCount] of [
    ["between the left elbow and the wrist", 2],
    ["between the sternum and the elbow", 2],
    ["between the elbow and the wrist", 4],
  ] as const) {
    const intent = parsePlacement(prompt);
    assert.ok(intent.ambiguities.some((item) => item.field === "laterality"), prompt);
    const interactive = resolveIntent(intent, index);
    assert.equal(interactive.status, "needs_choice", prompt);
    assert.equal(interactive.candidates.length, expectedCount, prompt);
    for (const candidate of interactive.candidates) assert.ok(index.isValidAnchor(candidate.anchor), candidate.label);
    const chosen = acceptResolutionCandidate(interactive, 0, index);
    assert.equal(chosen.status, "resolved", prompt);
    assert.ok(index.isValidAnchor(chosen.anchor!), prompt);
    const seeded = resolveIntent(intent, index, { id: "seeded-v1", seed: 7 });
    assert.equal(seeded.status, "resolved", prompt);
    assert.ok(index.isValidAnchor(seeded.anchor!), prompt);
  }
});

test("between preserves the two independent side choices even when their midpoints coincide", () => {
  const sides = ["left", "right"];
  const pairs = sides.flatMap(first => sides.map(second => `${first}:${second}`));
  for (const [first, second] of [["elbow", "wrist"], ["ankle", "cheek"], ["arm", "wrist"]]) {
    const prompt = `between the ${first} and the ${second}`;
    const intent = parsePlacement(prompt);
    assert.deepEqual(intent.ambiguities.find(item => item.field === "laterality")?.candidates, pairs);
    const result = resolveIntent(intent, index);
    assert.equal(result.status, "needs_choice");
    const members = first === "arm" ? ["bicep", "tricep", "forearm"] : [first];
    const labels = sides.flatMap(a => members.flatMap(member => sides.map(b => `between the ${a} ${member} and the ${b} ${second}`)));
    assert.deepEqual(result.candidates.map(candidate => candidate.label), labels);
    for (const [i, label] of labels.entries()) {
      const explicit = resolveIntent(parsePlacement(label), index);
      assert.equal(explicit.status, "resolved", label);
      const chosen = acceptResolutionCandidate(result, i, index);
      assert.equal(chosen.actual?.canonical_phrase, label);
      assert.deepEqual(chosen.anchor, explicit.anchor, label);
    }
  }
});

test("seeded resolution is deterministic and records the full body binding", () => {
  const first = resolveIntent(parsePlacement("forearm"), index, { id: "seeded-v1", seed: 712 });
  const second = resolveIntent(parsePlacement("forearm"), index, { id: "seeded-v1", seed: 712 });
  assert.equal(first.status, "resolved");
  assert.equal(canonicalJson(first), canonicalJson(second));
  assert.equal(first.body.model_spec_id, MODEL_SPEC_ID);
  assert.equal(first.body.rest_surface_sha256, REST_SURFACE_SHA256);
  assert.match(first.body.identity_sha256!, /^[0-9a-f]{64}$/);
  assert.match(first.body.topology_sha256!, /^[0-9a-f]{64}$/);
  assert.match(first.body.asset_sha256!, /^[0-9a-f]{64}$/);
});

test("eligible sites resolve while named unsupported anatomy rejects explicitly", () => {
  // Every mapped skin site is eligible; only sites with no SOMA faces after the
  // not-skin exclusions (armpit, ear_lobe, shoulder_blade) reject.
  for (const [id, site] of Object.entries(SITES)) {
    const laterality = site.laterality === "sided" ? "left" as const : null;
    const phrase: SitePhrase = { id, laterality, aspect: null, level: null };
    const result = resolveIntent(intentFromSite(realizePlacement(phrase), phrase), index);
    if (index.facesOf(id, laterality).length > 0) {
      assert.equal(result.status, "resolved", id);
      assert.ok(index.isValidAnchor(result.anchor!), id);
    } else {
      assert.equal(result.status, "rejected", id);
      assert.equal(result.issues[0].code, "INKLANG_NO_REGION", id);
      assert.match(result.issues[0].message, /reviewed eligible surface|no faces/, id);
    }
  }
});

test("zones consider only eligible members and never select an unsupported face", () => {
  for (const prompt of ["quarter sleeve", "half sleeve", "full sleeve", "leg sleeve"]) {
    const interactive = resolveIntent(parsePlacement(prompt), index);
    assert.ok(["needs_choice", "resolved"].includes(interactive.status), prompt);
    for (const candidate of interactive.candidates) assert.ok(index.isValidAnchor(candidate.anchor), prompt);
    const seeded = resolveIntent(parsePlacement(prompt), index, { id: "seeded-v1", seed: 903 });
    assert.equal(seeded.status, "resolved", prompt);
    assert.ok(index.isValidAnchor(seeded.anchor!), prompt);
  }
  assert.equal(resolveIntent(parsePlacement("bodysuit"), index).status, "rejected");
});

test("levels, aspects, and relative walks remain within the eligible forearm", () => {
  const phrases: SitePhrase[] = [
    { id: "forearm", laterality: "left", aspect: "inner", level: null },
    { id: "forearm", laterality: "left", aspect: "outer", level: null },
    { id: "forearm", laterality: "left", aspect: null, level: "upper" },
    { id: "forearm", laterality: "left", aspect: null, level: "mid" },
    { id: "forearm", laterality: "left", aspect: null, level: "lower" },
    {
      id: "forearm", laterality: "left", aspect: null, level: null,
      relation: { kind: "below", offset_m: 0.02, render: "2 cm" },
    },
  ];
  for (const phrase of phrases) {
    const result = resolveIntent(intentFromSite(realizePlacement(phrase), phrase), index);
    assert.equal(result.status, "resolved", realizePlacement(phrase));
    assert.ok(index.isValidAnchor(result.anchor!), realizePlacement(phrase));
  }
  const relative = resolveIntent(intentFromSite(realizePlacement(phrases.at(-1)!), phrases.at(-1)!), index);
  assert.ok(relative.relative);
  assert.ok(relative.relative!.achieved_m > 0);
});

test("unknown anatomy, invalid combinations, and old body ids fail closed", async () => {
  const unknown = resolveIntent(parsePlacement("flux capacitor"), index);
  assert.equal(unknown.status, "rejected");
  assert.equal(unknown.issues[0].code, "INKLANG_UNKNOWN_SITE");
  const impossible = resolveIntent(parsePlacement("left sternum"), index);
  assert.equal(impossible.status, "rejected");
  assert.equal(impossible.issues[0].code, "INKLANG_INVALID_LATERALITY");
  const oldBody = await resolvePrompt({ body: "legacy-body", prompt: "left forearm" } as any);
  assert.equal(oldBody.status, "rejected");
  assert.equal(oldBody.issues[0].code, "INKLANG_UNKNOWN_BODY");
  assert.match(oldBody.issues[0].message, /unsupported schema\/model/);
});

test("the checked-in normative corpus is complete and byte-stable", async () => {
  const corpus = JSON.parse(readFileSync(
    new URL("../../../config/inkmap/examples/inklang/corpus-v1.json", import.meta.url),
    "utf8",
  )) as {
    corpus_schema_version: number;
    cases: { id: string; request: Parameters<typeof resolvePrompt>[0]; expected: unknown }[];
  };
  assert.equal(corpus.corpus_schema_version, 1);
  assert.ok(corpus.cases.length >= 100, `only ${corpus.cases.length} cases`);
  assert.ok(corpus.cases.every((item) => !("body" in item.request)));
  for (const siteId of Object.keys(SITES)) {
    assert.ok(corpus.cases.some((item) => item.id.startsWith(`${MODEL_SPEC_ID}:leaf:`) && item.id.endsWith(`:${siteId}`)), siteId);
  }
  for (const item of corpus.cases) {
    assert.equal(canonicalJson(await resolvePrompt(item.request)), canonicalJson(item.expected), item.id);
  }
});

test("structured consumers resolve through the same core", async () => {
  const request = {
    site: { id: "forearm", laterality: "left" as const, aspect: "inner", level: "upper" as const },
    description: "left upper inner forearm",
    policy: "seeded-v1" as const,
    seed: 41,
  };
  const structured = await resolvePrompt(request);
  assert.equal(structured.status, "resolved", "two refusals would agree too");
  assert.equal(
    canonicalJson(structured),
    canonicalJson(await resolvePrompt({
      prompt: "left upper inner forearm",
      policy: request.policy,
      seed: request.seed,
    })),
  );
});

test("people's words for the arm reach it", async () => {
  const site = async (prompt: string) => (await resolvePrompt({ prompt })).actual;
  assert.equal((await site("on the outer left biceps"))?.canonical_phrase, "on the left outer bicep");
  assert.equal((await site("left inner bicep"))?.aspect, "inner");
  assert.equal((await site("left upper outer bicep"))?.level, "upper");
  for (const prompt of ["outside of my left arm", "side of my left arm", "on the left outer arm"]) {
    assert.deepEqual([(await site(prompt))?.site_id, (await site(prompt))?.aspect, (await site(prompt))?.laterality], ["bicep", "outer", "left"], prompt);
  }
  assert.equal((await site("on the back of the left arm"))?.site_id, "tricep");
  const arm = await resolvePrompt({ prompt: "left arm" });
  assert.equal(arm.status, "needs_choice");
  assert.deepEqual(arm.candidates.map((candidate) => candidate.site_id), ["bicep", "tricep", "forearm"]);
});

test("clinical and ontology aliases resolve cleanly without colliding or losing laterality", async () => {
  const resolveSite = async (prompt: string) => (await resolvePrompt({ prompt })).actual;
  assert.deepEqual(
    [(await resolveSite("left volar forearm"))?.site_id, (await resolveSite("left volar forearm"))?.aspect, (await resolveSite("left volar forearm"))?.laterality],
    ["forearm", "inner", "left"],
  );
  assert.deepEqual(
    [(await resolveSite("left upper volar forearm"))?.site_id, (await resolveSite("left upper volar forearm"))?.aspect, (await resolveSite("left upper volar forearm"))?.level],
    ["forearm", "inner", "upper"],
  );
  assert.deepEqual(
    [(await resolveSite("right dorsal forearm"))?.site_id, (await resolveSite("right dorsal forearm"))?.aspect, (await resolveSite("right dorsal forearm"))?.laterality],
    ["forearm", "outer", "right"],
  );
  assert.deepEqual(
    [(await resolveSite("on the dorsum of the left hand"))?.site_id, (await resolveSite("on the dorsum of the left hand"))?.aspect, (await resolveSite("on the dorsum of the left hand"))?.laterality],
    ["hand", "top", "left"],
  );
  assert.equal((await resolveSite("left cubital fossa"))?.site_id, "elbow_ditch");
  assert.equal((await resolveSite("left mcp joints"))?.site_id, "knuckles");
  assert.equal((await resolveSite("right olecranon"))?.site_id, "elbow");
  assert.equal((await resolveSite("left carpus"))?.site_id, "wrist");
  assert.equal((await resolveSite("left anterior thigh"))?.aspect, "front");
  assert.equal((await resolveSite("right posterior thigh"))?.aspect, "back");
  assert.equal((await resolveSite("lumbar region"))?.site_id, "lower_back");
  assert.equal((await resolveSite("umbilicus"))?.site_id, "navel");
  assert.equal((await resolveSite("right dorsum of the foot"))?.site_id, "foot_top");
  assert.equal(parsePlacement("volar forearm").ambiguities[0]?.field, "laterality");
  assert.equal(parsePlacement("cubital fossa").ambiguities[0]?.field, "laterality");
  // Neck and arm phrase consistency: front/anterior neck stay on neck/front,
  // back of (the) neck both reach nape, lower arm reaches forearm, and coccyx is not sacrum.
  for (const prompt of ["front of the neck", "front of neck", "anterior neck"]) {
    assert.deepEqual(
      [(await resolveSite(prompt))?.site_id, (await resolveSite(prompt))?.aspect],
      ["neck", "front"],
      prompt,
    );
  }
  assert.deepEqual(
    parsePlacement("front of the left neck").site,
    { id: "neck", laterality: "left", aspect: "front", level: null },
  );
  assert.deepEqual(
    [(await resolveSite("front of the left neck"))?.site_id, (await resolveSite("front of the left neck"))?.aspect],
    ["neck", "front"],
  );
  for (const prompt of ["back of the neck", "back of neck"]) {
    assert.equal((await resolveSite(prompt))?.site_id, "nape", prompt);
  }
  assert.deepEqual(
    [(await resolveSite("left lower arm"))?.site_id, (await resolveSite("left lower arm"))?.laterality],
    ["forearm", "left"],
  );
  assert.equal(parsePlacement("lower arm").site?.id, "forearm");
  assert.equal(parsePlacement("lower arm").ambiguities[0]?.field, "laterality");
  assert.equal(parsePlacement("coccyx").issues[0]?.code, "INKLANG_UNKNOWN_SITE");
});

test("every '<aspect> of (the) <site>' and modifier phrase matches the v0.4 baseline unless allow-listed", () => {
  const baselineRaw = JSON.parse(readFileSync(
    new URL("./fixtures/sites-v0.4-baseline.json", import.meta.url),
    "utf8",
  )) as RawLexiconData;
  const baselineLex = createLexicon(baselineRaw);
  const sig = (phrase: string, lex = DEFAULT_LEXICON): string => {
    const intent = parsePlacement(phrase, lex);
    if (intent.site) {
      return `${intent.site.id}:${intent.site.laterality ?? ""}:${intent.site.aspect ?? ""}:${intent.site.level ?? ""}`;
    }
    return `ERR:${intent.issues[0]?.code ?? ""}`;
  };

  // Explicit allow-list of intentional changes from the v0.4 baseline lexicon.
  // Only one previously-valid resolution changes ("back of neck" -> nape,
  // matching the pre-existing "back of the neck" -> nape).
  const ALLOWED_PHRASE_CHANGES: Record<string, { before: string; after: string }> = {
    "back of neck": { before: "neck::back:", after: "nape:::" },
    "back of arm": { before: "ERR:INKLANG_INVALID_ASPECT", after: "tricep:::" },
    "back of hand": { before: "ERR:INKLANG_INVALID_ASPECT", after: "hand::top:" },
    "back of knee": { before: "ERR:INKLANG_INVALID_ASPECT", after: "knee_ditch:::" },
    "top of the head": { before: "ERR:INKLANG_INVALID_ASPECT", after: "scalp:::" },
    "lateral abdomen": { before: "ERR:INKLANG_INVALID_ASPECT", after: "obliques:::" },
    "lateral neck": { before: "ERR:INKLANG_INVALID_ASPECT", after: "neck::side:" },
    "outer ear": { before: "ERR:INKLANG_INVALID_ASPECT", after: "ear:::" },
    "lower arm": { before: "ERR:INKLANG_INVALID_LEVEL", after: "forearm:::" },
  };

  const sitePhrases = new Set<string>();
  for (const [id, entry] of Object.entries(baselineRaw.sites)) {
    for (const phrase of [id, entry.name, ...(entry.aliases ?? [])]) sitePhrases.add(phrase);
  }
  for (const [id, entry] of Object.entries(baselineRaw.zones)) {
    for (const phrase of [id, entry.name, ...(entry.aliases ?? [])]) sitePhrases.add(phrase);
  }
  const aspectWords = [...new Set(
    Object.entries(baselineRaw.aspects).flatMap(([id, aliases]) => [id, ...aliases]),
  )];
  const levelWords = [...new Set(
    Object.entries(baselineRaw.levels).flatMap(([id, aliases]) => [id, ...aliases]),
  )];

  const observedChanges = new Map<string, { before: string; after: string }>();
  for (const sitePhrase of sitePhrases) {
    for (const aspect of aspectWords) {
      for (const phrase of [`${aspect} of ${sitePhrase}`, `${aspect} of the ${sitePhrase}`, `${aspect} ${sitePhrase}`]) {
        const before = sig(phrase, baselineLex);
        const after = sig(phrase, DEFAULT_LEXICON);
        if (before !== after) observedChanges.set(phrase, { before, after });
      }
    }
    for (const level of levelWords) {
      const phrase = `${level} ${sitePhrase}`;
      const before = sig(phrase, baselineLex);
      const after = sig(phrase, DEFAULT_LEXICON);
      if (before !== after) observedChanges.set(phrase, { before, after });
    }
  }

  for (const [phrase, change] of observedChanges) {
    const allowed = ALLOWED_PHRASE_CHANGES[phrase];
    assert.ok(allowed, `unexpected phrase resolution change for "${phrase}": ${change.before} -> ${change.after}`);
    assert.deepEqual(change, allowed, `allow-list mismatch for "${phrase}"`);
  }
  for (const phrase of Object.keys(ALLOWED_PHRASE_CHANGES)) {
    assert.ok(observedChanges.has(phrase), `stale allow-list entry "${phrase}" no longer differs from baseline`);
  }
});

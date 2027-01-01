import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { MODEL_SPEC_ID } from "../src/core/body.ts";
import { SITES } from "../src/core/inklang/index.ts";
import { canonicalJson, resolvePrompt } from "../tools/resolve.ts";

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

import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { test } from "node:test"

import {
  ContractError,
  canonicalDigest,
  canonicalJson,
  parseJsonStrict,
  readContractJson,
} from "../src/core/human-representation/schema.ts"

const root = new URL("../../../config/human-representation/examples/", import.meta.url)
const fixture = JSON.parse(readFileSync(new URL("fixture-set.json", root), "utf8"))
const topology = "e0ca7ee25dc0b4c8d841bb2626e364bb88b7af7fae037e30854728842e320a18"

test("the complete fixture chain matches the Python canonical digest goldens", async () => {
  for (const entry of fixture.files) {
    const source = readFileSync(new URL(entry.path, root), "utf8")
    const parsed = await readContractJson(source, {
      expectedSchema: entry.schema,
      expectedTopologySha256: topology,
    })
    assert.equal(await canonicalDigest(parsed), entry.content_sha256)
    assert.deepEqual(
      await readContractJson(canonicalJson(parsed), {
        expectedSchema: entry.schema,
        expectedTopologySha256: topology,
      }),
      parsed,
    )
  }

  const artwork = JSON.parse(readFileSync(new URL("artwork-matrix.json", root), "utf8"))
  const elements = artwork.layers.flatMap((layer: { elements: Record<string, unknown>[] }) => layer.elements)
  assert.deepEqual(
    new Set(elements.map((element: { kind: string }) => element.kind)),
    new Set(["path", "cubic_bezier", "region", "stipple"]),
  )
  const cubic = elements.find((element: { kind: string }) => element.kind === "cubic_bezier") as {
    control_points_m: unknown[]
  } | undefined
  assert.equal(cubic?.control_points_m.length, 4)
  assert.ok(artwork.negative_space_masks.length)
  assert.ok(artwork.inks.length > 1)
})

test("canonical numbers have one cross-language spelling", () => {
  for (const [value, canonical] of [
    [1.0, "1"],
    [1e-7, "1e-7"],
    [1e-6, "0.000001"],
    [1e20, "100000000000000000000"],
    [1e21, "1e+21"],
  ] as const) {
    assert.equal(canonicalJson(value), canonical)
  }
  assert.throws(
    () => parseJsonStrict('{"value":9007199254740992}'),
    (error: unknown) => error instanceof ContractError && error.code === "unsafe_integer",
  )
})

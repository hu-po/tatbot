import test from "node:test";
import assert from "node:assert/strict";
import { buildPaletteStyle, generateFlash, inkHex, previewOnSkin } from "../src/core/nb3-client.ts";

test("buildPaletteStyle packs calibrated HEX codes within 160 chars", () => {
  assert.equal(inkHex("dynamic_black"), "#0C0C0E");
  assert.equal(inkHex("dynamic_fire_red"), "#E02620");
  const style = buildPaletteStyle(["dynamic_black", "dynamic_fire_red", "dynamic_canary_yellow", "dynamic_blue"]);
  assert.ok(style.length <= 160);
  assert.match(style, /#0C0C0E/);
  assert.match(style, /#E02620/);
});

test("generateFlash and previewOnSkin send expected wire payloads and X-Provider-Key", async () => {
  const seen: { url: string; headers: Record<string, string>; body: Record<string, unknown> }[] = [];
  const fakeFetch = (async (url: string | URL | Request, init?: RequestInit) => {
    seen.push({
      url: String(url),
      headers: (init?.headers ?? {}) as Record<string, string>,
      body: JSON.parse(String(init?.body ?? "{}")),
    });
    return new Response(JSON.stringify({ png_base64: "AAAA", model: "gemini-nano-banana-3", seconds: 1.2 }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }) as typeof fetch;

  await generateFlash(
    { baseUrl: "http://127.0.0.1:8600/", apiKey: "test-key" },
    { subject: "Scythian stag", inkIds: ["dynamic_black", "dynamic_fire_red"], aspectRatio: "3:4" },
    fakeFetch,
  );
  assert.equal(seen[0].url, "http://127.0.0.1:8600/api/generate");
  assert.equal(seen[0].headers["X-Provider-Key"], "test-key");
  assert.equal(seen[0].body.aspect_ratio, "3:4");
  assert.equal(seen[0].body.transparent, true);

  await previewOnSkin(
    { baseUrl: "http://127.0.0.1:8600" },
    {
      designImageBase64: "BBBB",
      skinImageBase64: "CCCC",
      somaRender: true,
      widthMm: 55,
      placement: "Forearm (Inner R)",
      poseContext: "site Forearm (Inner R), resting pose 'supine'",
    },
    fakeFetch,
  );
  assert.equal(seen[1].url, "http://127.0.0.1:8600/api/preview-skin");
  assert.equal(seen[1].body.soma_render, true);
  assert.equal(seen[1].body.width_mm, 55);
  assert.equal(seen[1].headers["X-Provider-Key"], undefined);
});

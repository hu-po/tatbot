import assert from "node:assert/strict";
import test from "node:test";
import { DEFAULT_KIOSK_URL, normalizeKioskUrl, resolveKioskUrl, sendSurfaceTaskToKiosk } from "../src/core/kiosk-handoff.ts";
import { evaluateStudioSurfaceTask } from "../src/core/surface-task-hud.ts";

test("Kiosk URL precedence is query, saved setting, then loopback default", () => {
  assert.equal(resolveKioskUrl("", null), DEFAULT_KIOSK_URL);
  assert.equal(resolveKioskUrl("?kiosk=", "http://localhost:9000"), "http://localhost:9000");
  const query = new URLSearchParams({ kiosk: "https://example.test/kiosk/" });
  assert.equal(normalizeKioskUrl(resolveKioskUrl(query.toString(), "http://localhost:9000")), "https://example.test/kiosk");
  assert.equal(normalizeKioskUrl("  http://localhost:8780/// "), "http://localhost:8780");
  for (const invalid of ["localhost:8780", "/kiosk", "file:///tmp", "https://user@host/", "http://host/?secret=x"]) {
    assert.throws(() => normalizeKioskUrl(invalid), /Kiosk URL/);
  }
});

const { task } = evaluateStudioSurfaceTask("ultrasound_scan", null, "standing-neutral")!;

test("handoff posts the evaluated spec and reports the server's loaded result", async () => {
  const receipt = await sendSurfaceTaskToKiosk("http://localhost:1234/", task, async (url, init) => {
    assert.equal(url, "http://localhost:1234/api/surface-task/load");
    assert.equal(init?.method, "POST");
    assert.equal(new Headers(init.headers).get("Content-Type"), "application/json");
    assert.deepEqual(JSON.parse(String(init.body)), task);
    assert.ok(init.signal instanceof AbortSignal);
    return Response.json({ ok: true, active: { site_id: "forearm.inner", overall_grade: "marginal", composite_score: 72 } });
  });
  assert.equal(receipt, "Loaded forearm.inner on Kiosk · marginal · 72/100");
});

test("offline, refused, non-JSON and incomplete Kiosk responses have readable errors", async () => {
  const send = (request: typeof fetch) => sendSurfaceTaskToKiosk(DEFAULT_KIOSK_URL, task, request);
  await assert.rejects(send(async () => { throw new TypeError("Failed to fetch"); }), /Cannot reach Kiosk/);
  await assert.rejects(send(async () => Response.json({ error: "unknown site" }, { status: 400 })), /unknown site/);
  await assert.rejects(send(async () => new Response("offline", { status: 503 })), /HTTP 503/);
  await assert.rejects(send(async () => Response.json({ ok: true })), /unreadable load result/);
});

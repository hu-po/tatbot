import type { SurfaceTaskSpec } from "../../../shared/studio-scene/surface-task.ts";

export const KIOSK_URL_KEY = "tatbot.inkmap.kiosk-url";
export const DEFAULT_KIOSK_URL = "http://127.0.0.1:8780";

export function resolveKioskUrl(search: string, saved: string | null): string {
  return new URLSearchParams(search).get("kiosk")?.trim() || saved?.trim() || DEFAULT_KIOSK_URL;
}

export function normalizeKioskUrl(value: string): string {
  const url = URL.canParse(value) ? new URL(value) : null;
  if (!url || !["http:", "https:"].includes(url.protocol) || url.username || url.password || url.search || url.hash) {
    throw new Error("Enter an HTTP or HTTPS Kiosk URL in Settings.");
  }
  return url.href.replace(/\/+$/, "");
}

export async function sendSurfaceTaskToKiosk(kioskUrl: string, task: SurfaceTaskSpec, request = fetch): Promise<string> {
  const base = normalizeKioskUrl(kioskUrl);
  const signal = AbortSignal.timeout(8000);
  let response;
  let body;
  try {
    response = await request(`${base}/api/surface-task/load`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(task),
      signal,
    });
    body = await response.json().catch(() => null);
  } catch {
    if (signal.aborted) throw new Error("Kiosk timed out. Check the active task before retrying.");
    throw new Error(`Cannot reach Kiosk at ${base}. Check the server and Kiosk URL.`);
  }
  if (!response.ok) {
    throw new Error(`Kiosk refused the task: ${typeof body?.error === "string" ? body.error.slice(0, 160) : `HTTP ${response.status}`}`);
  }
  const active = body?.active;
  if (body?.ok !== true || typeof active?.site_id !== "string" ||
      typeof active.overall_grade !== "string" || !Number.isFinite(active.composite_score)) {
    throw new Error("Kiosk returned an unreadable load result.");
  }
  return `Loaded ${active.site_id} on Kiosk · ${active.overall_grade} · ${active.composite_score}/100`;
}

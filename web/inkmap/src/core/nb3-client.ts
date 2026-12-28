/** Browser client for Tatbot's Nano Banana 3 endpoints served by `web/inkgen`.
 *
 *  API keys stay strictly in memory (sent only in the `X-Provider-Key` header) and are never
 *  written to localStorage, IndexedDB, project exports, or URLs. */
import { inkById } from "./inks.ts";
import type { AspectRatio } from "./site-setup.ts";

export const DEFAULT_INKGEN_URL =
  (typeof import.meta !== "undefined" && (import.meta as { env?: Record<string, string> }).env?.VITE_INKGEN_URL) ||
  "http://127.0.0.1:8600";

export const NB3_MODEL = "gemini-nano-banana-3";

export interface Nb3Connection {
  baseUrl: string;
  apiKey?: string;
}

export interface Nb3ImageResult {
  png_base64: string;
  model: string;
  seconds?: number;
  usage?: Record<string, number>;
  advisory_only?: boolean;
}

export interface Nb3LayerImage {
  ink_id: string;
  png_base64: string;
}

export interface Nb3DecomposeResult {
  model: string;
  seconds?: number;
  usage?: Record<string, number>;
  layer_images: Nb3LayerImage[];
}

export function inkHex(inkId: string): string {
  const ink = inkById.get(inkId);
  if (!ink) return "#0C0C0E";
  const [r, g, b] = ink.rgb;
  return `#${r.toString(16).padStart(2, "0")}${g.toString(16).padStart(2, "0")}${b.toString(16).padStart(2, "0")}`.toUpperCase();
}

export function inkWord(inkId: string): string {
  return inkId.replace(/^(dynamic|mix)_/, "").replace(/_/g, " ");
}

/** Build a <=160 char calibrated HEX palette style string for `POST /api/generate`. */
export function buildPaletteStyle(inkIds: string[]): string {
  const blacks = inkIds.filter((id) => id.endsWith("_black"));
  const colours = inkIds.filter((id) => !id.endsWith("_black"));
  const blackHex = inkHex(blacks[0] ?? "dynamic_black");
  if (!colours.length) {
    return `minimal bold black (${blackHex}) outline, very few lines, simple shapes, no shading, no texture, no border`;
  }
  if (colours.length > 4) {
    const names = colours.map((id) => inkWord(id)).join(", ");
    return `minimal bold black (${blackHex}) outline, flat solid colours (${names}), no shading, no texture, no border`.slice(0, 160);
  }
  const specs = colours.map((id) => `${inkWord(id)} (${inkHex(id)})`);
  while (specs.length > 0) {
    const named = specs.length === 1 ? specs[0] : `${specs.slice(0, -1).join(", ")} or ${specs[specs.length - 1]}`;
    const style = `minimal bold black (${blackHex}) outline, flat ${named}, no shading, no texture, no border`;
    if (style.length <= 160 || specs.length === 1) return style.slice(0, 160);
    specs.pop();
  }
  return `minimal bold black (${blackHex}) outline, no shading, no texture, no border`;
}

export function dataUrlToBase64(dataUrl: string): string {
  const idx = dataUrl.indexOf(",");
  return idx >= 0 ? dataUrl.slice(idx + 1) : dataUrl;
}

export function base64ToPngFile(b64: string, filename: string): File {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new File([bytes], filename, { type: "image/png" });
}

async function postJson<T>(conn: Nb3Connection, path: string, payload: Record<string, unknown>, fetchImpl = fetch): Promise<T> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const key = conn.apiKey?.trim();
  if (key) headers["X-Provider-Key"] = key;
  const url = `${conn.baseUrl.replace(/\/+$/, "")}${path}`;
  const res = await fetchImpl(url, { method: "POST", headers, body: JSON.stringify(payload) });
  const body = (await res.json().catch(() => ({}))) as { error?: string } & T;
  if (!res.ok) {
    throw new Error(body.error || `Inkgen request failed (HTTP ${res.status})`);
  }
  return body;
}

export function generateFlash(
  conn: Nb3Connection,
  opts: { subject: string; inkIds: string[]; aspectRatio: AspectRatio; transparent?: boolean },
  fetchImpl = fetch,
): Promise<Nb3ImageResult> {
  return postJson<Nb3ImageResult>(
    conn,
    "/api/generate",
    {
      provider: "gemini",
      model: NB3_MODEL,
      subject: opts.subject.trim().slice(0, 120),
      style: buildPaletteStyle(opts.inkIds),
      transparent: opts.transparent ?? true,
      aspect_ratio: opts.aspectRatio,
    },
    fetchImpl,
  );
}

export function editFlash(
  conn: Nb3Connection,
  opts: { imageBase64: string; instruction: string; aspectRatio: AspectRatio; transparent?: boolean },
  fetchImpl = fetch,
): Promise<Nb3ImageResult> {
  return postJson<Nb3ImageResult>(
    conn,
    "/api/edit",
    {
      provider: "gemini",
      model: NB3_MODEL,
      image_base64: opts.imageBase64,
      instruction: opts.instruction.trim().slice(0, 400),
      transparent: opts.transparent ?? true,
      aspect_ratio: opts.aspectRatio,
    },
    fetchImpl,
  );
}

export function decomposeFlash(
  conn: Nb3Connection,
  opts: { imageBase64: string; inkIds: string[] },
  fetchImpl = fetch,
): Promise<Nb3DecomposeResult> {
  const inks = opts.inkIds.map((id) => ({
    id,
    hex: inkHex(id),
    role: id.endsWith("_black") ? "outline" : "fill",
  }));
  return postJson<Nb3DecomposeResult>(
    conn,
    "/api/decompose",
    {
      provider: "gemini",
      model: NB3_MODEL,
      image_base64: opts.imageBase64,
      inks,
    },
    fetchImpl,
  );
}

export function previewOnSkin(
  conn: Nb3Connection,
  opts: {
    designImageBase64: string;
    skinImageBase64?: string;
    somaRender?: boolean;
    widthMm: number;
    placement: string;
    poseContext?: string;
    imageSize?: "1K" | "2K";
  },
  fetchImpl = fetch,
): Promise<Nb3ImageResult> {
  const payload: Record<string, unknown> = {
    provider: "gemini",
    model: NB3_MODEL,
    design_image_base64: opts.designImageBase64,
    width_mm: Math.max(10, Math.min(200, Math.round(opts.widthMm))),
    placement: opts.placement,
    image_size: opts.imageSize ?? "1K",
  };
  if (opts.poseContext) payload.pose_context = opts.poseContext;
  if (opts.skinImageBase64) {
    payload.skin_image_base64 = opts.skinImageBase64;
    if (opts.somaRender) payload.soma_render = true;
  }
  return postJson<Nb3ImageResult>(conn, "/api/preview-skin", payload, fetchImpl);
}

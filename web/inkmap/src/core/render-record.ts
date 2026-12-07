/** A robot render (`tatbot.inkmap-render/1`, config/inkmap/render.schema.json): what `tatbot art separate --brief`
 *  gives back, the predicted ink of one placement as a picture on white, with what it measured.
 *
 * It is a picture, never strokes: Inkmap shows it on the body so the client approves what will be drawn, not the source
 * image. Strokes are made at one size, so a render holds only for its art, width and mirror. Python's half is
 * `tatbot_contracts.art`. */
import Ajv2020 from "ajv/dist/2020.js";
import renderSchema from "../../../../config/inkmap/render.schema.json" with { type: "json" };
import { base64ToBytes, imageDimensions, sha256Bytes } from "./art.ts";
import { canonicalDigest } from "./human-representation/schema.ts";

export const RENDER_SCHEMA = "tatbot.inkmap-render/1";
/** Renders kept in this browser: each is a picture of up to a few hundred kilobytes. */
export const MAX_RENDERS = 24;

export interface InkmapRender {
  schema: typeof RENDER_SCHEMA;
  content_sha256: string;
  art_sha256: string;
  width_mm: number;
  height_mm: number;
  /** The placement was mirrored, and so already is this picture. */
  mirror: boolean;
  image: { media_type: "image/png"; sha256: string; width_px: number; height_px: number; data_base64: string };
  minutes: number;
  dips: number;
  rinses: number;
  lost_inks: string[];
  weakest_source: string;
}

const ajv = new Ajv2020();
const checkRender = ajv.compile<InkmapRender>(renderSchema);
const fail = (detail: string): never => { throw new Error(`render_invalid: ${detail}`); };

export async function validateRender(render: unknown): Promise<InkmapRender> {
  if (!render || typeof render !== "object") return fail("not an object");
  if (!("schema" in render) || render.schema !== RENDER_SCHEMA) return fail("this is not a robot render");
  if (!checkRender(render)) return fail(`invalid or unknown fields: ${ajv.errorsText(checkRender.errors)}`);
  if (render.content_sha256 !== await canonicalDigest(render)) fail("content digest differs");
  const bytes = base64ToBytes(render.image.data_base64);
  if (await sha256Bytes(bytes) !== render.image.sha256) fail("image bytes differ from their digest");
  const [width, height] = imageDimensions(bytes, "image/png");
  if (width !== render.image.width_px || height !== render.image.height_px) fail("image size differs from the record");
  return structuredClone(render);
}

const sameWidth = (a: number, b: number) => Math.abs(a - b) < 0.05;

/** The render of exactly this art at this size and mirror. The art's digest covers its inks, so new inks need a new one. */
export function findRender(renders: readonly InkmapRender[], artSha: string | undefined, widthMm: number, mirror: boolean): InkmapRender | null {
  return renders.find((render) => render.art_sha256 === artSha && render.mirror === mirror && sameWidth(render.width_mm, widthMm)) ?? null;
}

/** The nearest render of this art at another width, to say why none is showing. */
export function renderAtOtherWidth(renders: readonly InkmapRender[], artSha: string | undefined, widthMm: number, mirror: boolean): InkmapRender | null {
  const others = renders.filter((render) => render.art_sha256 === artSha && render.mirror === mirror && !sameWidth(render.width_mm, widthMm));
  return others.sort((a, b) => Math.abs(a.width_mm - widthMm) - Math.abs(b.width_mm - widthMm))[0] ?? null;
}

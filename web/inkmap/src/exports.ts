/** Files in and out for Chat Studio: brief export, mockup snapshot, and art import. */
import { captureView } from "./capture.ts";
import { artFromFile, importNotes } from "./core/art-image.ts";
import { libraryEntry } from "./core/design-assets.ts";
import { downloadJson } from "./core/download.ts";
import { parseJsonStrict } from "./core/human-representation/schema.ts";
import { useStore } from "./store.ts";

const report = (action: string, error: unknown) => {
  const msg = error instanceof Error ? error.message : String(error);
  useStore.getState().setToast(`${action}: ${msg}`);
};

/** The accepted placements as a tattoo brief, for `tatbot art separate --brief`. */
export async function exportBrief(): Promise<void> {
  try { downloadJson(await useStore.getState().toBrief(), "inkmap-brief.json"); }
  catch (error) { report("Tattoo brief", error); }
}

/** The current view of the body, as a picture to share. */
export function exportMockup(): void {
  try { Object.assign(document.createElement("a"), { href: captureView(), download: "inkmap-mockup.jpg" }).click(); }
  catch (error) { report("Mockup image", error); }
}

/** Import source art: PNG or JPEG images, each with its generation sidecar (`<image stem>.json`) when that is
 *  selected too. Returns the first new entry's id, to place next. */
export async function importArt(input: FileList | readonly File[] | File | null | undefined): Promise<string | null> {
  const files = !input ? [] : input instanceof File ? [input] : [...input];
  if (!files.length) return null;
  try {
    const stem = (file: File) => file.name.replace(/\.[^.]+$/, "");
    const sidecars = new Map<string, unknown>();
    for (const file of files.filter(f => /\.json$/i.test(f.name))) {
      if (file.size > 1_000_000) throw new Error(`${file.name} is too large for a generation sidecar`);
      const value = parseJsonStrict(await file.text()) as { schema?: unknown } | null;
      if (typeof value?.schema === "string" && /^tatbot\.inkmap-(artwork|design)\//.test(value.schema)) {
        throw new Error(`${file.name} is DBV3 stroke artwork. Inkmap places the source image; the art pipeline makes the strokes.`);
      }
      sidecars.set(stem(file), value);
    }
    const images = files.filter(f => !/\.json$/i.test(f.name));
    if (!images.length) throw new Error("Choose a PNG or JPEG image of the design (a generation sidecar alone is not art).");
    const ids: string[] = [], notes: string[] = [];
    for (const file of images) {
      const record = await artFromFile(file, sidecars.get(stem(file)));
      const entry = await libraryEntry(`art-${record.content_sha256}`, record);
      useStore.getState().addDesign(entry);
      ids.push(entry.id);
      notes.push(...await importNotes(record));
    }
    if (notes.length) useStore.getState().setToast(notes.join(" "));
    return ids[0];
  } catch (error) { report("Import art", error); return null; }
}

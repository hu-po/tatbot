// The body's files, each downloaded once and kept while the page is open.
import { sha256Hex } from "./sha256.ts";
import { MID_VERTEX_COUNT } from "./body.ts";
import { poseCorners, poseFile } from "./pose-file.ts";
import { poseRecord } from "./pose.ts";

type Fetch = (url: string) => Promise<Response>;
const POSE_FILE_BYTES = MID_VERTEX_COUNT * 3 * Float32Array.BYTES_PER_ELEMENT;

const kept = new Map<string, Promise<ArrayBuffer>>();

/** A body file, downloaded the first time it is asked for. `check` refuses the wrong bytes. */
export function bodyFile(
  path: string,
  get: Fetch = (url) => fetch(url),
  check: (bytes: ArrayBuffer) => Promise<void> = async () => {},
): Promise<ArrayBuffer> {
  let file = kept.get(path);
  if (!file) {
    file = (async () => {
      const response = await get(path);
      if (!response.ok) throw new Error(`body_asset_missing: ${path} HTTP ${response.status}`);
      const bytes = await response.arrayBuffer();
      await check(bytes);
      return bytes;
    })();
    kept.set(path, file);
    file.catch(() => kept.delete(path));   // the next try asks again
  }
  return file;
}

/** One pose's triangle corners, checked against the catalog. `vertices` is the body's `vertexOfCorner`. */
export async function poseChunk(poseId: string, vertices: ArrayLike<number>, get?: Fetch): Promise<ArrayBuffer> {
  const { chunk_sha256: expected } = poseRecord(poseId);
  const points = await bodyFile(poseFile(expected), get, async (bytes) => {
    if (bytes.byteLength !== POSE_FILE_BYTES || await sha256Hex(poseCorners(bytes, vertices)) !== expected) {
      throw new Error(`body_asset_hash_mismatch: pose ${poseId}`);
    }
  });
  return poseCorners(points, vertices);
}

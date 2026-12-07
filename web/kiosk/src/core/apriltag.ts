import * as THREE from "three";

const cache = new Map<string, THREE.CanvasTexture>();

const STATUS_ACCENT: Record<"used" | "rejected" | "occluded", string> = {
  used: "#34d399",
  rejected: "#fbbf24",
  occluded: "#f87171",
};

/** Generate a clean, understated AprilTag 36h11 texture with subtle corner ID. */
export function aprilTagTexture(id: number, status: "used" | "rejected" | "occluded" = "used"): THREE.CanvasTexture {
  const key = `${id}:${status}`;
  const hit = cache.get(key);
  if (hit) return hit;

  const size = 144;
  const cells = 10;
  const cell = size / cells;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;

  // Quiet off-white tag border
  ctx.fillStyle = "#e2e8f0";
  ctx.fillRect(0, 0, size, size);

  // Thin status hair-line
  ctx.strokeStyle = STATUS_ACCENT[status];
  ctx.lineWidth = 4;
  ctx.strokeRect(2, 2, size - 4, size - 4);

  // Outer black 8x8 AprilTag frame
  ctx.fillStyle = "#0f172a";
  ctx.fillRect(cell, cell, size - 2 * cell, size - 2 * cell);

  // Deterministic 6x6 payload pattern per tag ID
  let seed = (id * 2654435761) >>> 0;
  for (let row = 0; row < 6; row++) {
    for (let col = 0; col < 6; col++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const bit = ((seed >>> 24) + (row === col ? 1 : 0)) & 1;
      if (bit) {
        ctx.fillStyle = "#f1f5f9";
        ctx.fillRect((col + 2) * cell, (row + 2) * cell, cell, cell);
      }
    }
  }

  // Quiet corner ID
  ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
  ctx.fillRect(size - 44, size - 26, 38, 20);
  ctx.fillStyle = "#cbd5e1";
  ctx.font = "600 13px ui-monospace, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(`${id}`, size - 25, size - 16);

  const tex = new THREE.CanvasTexture(canvas);
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  cache.set(key, tex);
  return tex;
}

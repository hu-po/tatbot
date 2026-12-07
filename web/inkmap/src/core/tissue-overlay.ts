import { BufferAttribute, BufferGeometry, Color } from "three";
import { BACKING, type AnatomyField } from "./anatomy.ts";
import { buildSkinOverlay, disposeSkinOverlay, MID_VERTEX_COUNT } from "./body.ts";
import { backingColors } from "../components/tissue-colors.ts";

export interface TissueLayers {
  surface: BufferGeometry;
  outline: BufferGeometry;
}

/** Draw only the boundary of the union of flagged faces. SOMA corners carry their
 * canonical vertex index even where they are duplicated for face coloring. */
export function buildTissueLayers(skin: BufferGeometry, field: AnatomyField): TissueLayers {
  const position = skin.getAttribute("position"), source = skin.getAttribute("_soma_vertex");
  const colors = new Float32Array(position.count * 3);
  const palette = Object.fromEntries(BACKING.map(name => [name, new Color(backingColors[name])]));
  const edges = new Map<number, [number, number]>();
  for (let start = 0; start < position.count; start += 3) {
    const row = field(start / 3);
    for (let i = 0; i < 3; i++) {
      palette[row.backing].toArray(colors, (start + i) * 3);
      if (!row.insideCorridor) continue;
      const a = start + i, b = start + (i + 1) % 3;
      const u = source.getX(a), v = source.getX(b);
      const edge = Math.min(u, v) * MID_VERTEX_COUNT + Math.max(u, v);
      if (!edges.delete(edge)) edges.set(edge, [a, b]);
    }
  }
  const surface = buildSkinOverlay(skin, colors);
  // Lift the boundary slightly off the skin while retaining depth testing on the far side.
  const normal = skin.getAttribute("normal");
  const points: number[] = [];
  for (const pair of edges.values()) for (const i of pair) points.push(position.getX(i) + normal.getX(i) * 0.00012,
    position.getY(i) + normal.getY(i) * 0.00012, position.getZ(i) + normal.getZ(i) * 0.00012);
  const outline = new BufferGeometry().setAttribute("position", new BufferAttribute(new Float32Array(points), 3));
  return { surface, outline };
}

/** Release overlay GPU buffers without deleting attributes borrowed from the body mesh. */
export function disposeTissueLayers(layers: TissueLayers): void {
  disposeSkinOverlay(layers.surface);
  layers.outline.dispose();
}

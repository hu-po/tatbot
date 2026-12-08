/** The fiducial page frames a design is sized against (`config/page-frames.json`).
 *  The frame is the drawing window, and the compile centres the design on it without turning it, so a design fits when
 *  its own width and height do. A size that does not fit is advice here: the compile is what refuses it. */
import framesJson from "../../../../config/page-frames.json" with { type: "json" };

export interface PageFrame {
  id: string;
  name: string;
  /** What the layout goes on: `skin`, or `silicone` for the practice pad. */
  for: string;
  size_mm: [number, number];
}

export const PAGE_FRAMES: PageFrame[] = Object.entries(framesJson.frames).map(([id, frame]) =>
  ({ id, name: frame.label, for: frame.for, size_mm: frame.size_mm as [number, number] }));

export const DEFAULT_TILE_ID = "forearm";

/** How far a design passes the frame's width and height, mm; zero where it fits. */
export function overflowMm(tile: PageFrame, size: readonly [number, number]): [number, number] {
  return [Math.max(0, size[0] - tile.size_mm[0]), Math.max(0, size[1] - tile.size_mm[1])];
}

/** The widest a design of this aspect fits the frame, to the 0.1 mm a width is kept to. */
export function fitWidthMm(tile: PageFrame, size: readonly [number, number]): number {
  return Math.floor(10 * Math.min(tile.size_mm[0], tile.size_mm[1] * size[0] / size[1]) + 1e-9) / 10;
}

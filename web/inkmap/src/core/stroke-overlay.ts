import type { BufferGeometry } from "three";
import { anchorToPoint } from "./anchor.ts";
import { unfoldSurfacePatch, mapChartPoints, type Vec2 } from "./unfold.ts";
import type { StrokeEpisode, Deposit } from "./stroke-episode.ts";

/** Same chart walk and 0.45 mm sampling interval as program_traces. */
function chartSamples(points: Vec2[]) {
  const samples = [points[0]], arc = [0];
  let radius = 0;
  for (let i = 0; i < points.length; i++) {
    const [x, y] = points[i];
    radius = Math.max(radius, Math.hypot(x, y));
    if (i === 0) continue;
    const [u, v] = points[i-1];
    const length = Math.hypot(x-u, y-v), steps = Math.ceil(length / 0.00045);
    for (let j = 1; j <= steps; j++) {
      samples.push([u + (x-u)*j/steps, v + (y-v)*j/steps]);
      arc.push(arc[arc.length-1] + length/steps);
    }
  }
  return { samples, arc, radius };
}

export function strokeOverlay(ep: StrokeEpisode, index: number, rest: BufferGeometry, posed: BufferGeometry) {
  const { samples, arc, radius } = chartSamples(ep.strokes[index].points_m);
  const patch = unfoldSurfacePatch(rest, ep.anchor, ep.rotation, radius + 0.002);
  const path = mapChartPoints(rest, patch, samples).map(point => point.anchor);
  const intended = new Set(path.map(a => a.face));
  const deposits = ep.deposits.filter(d => d.stroke === index);
  const landed = new Set(deposits.map(d => d.face));
  const positions = deposits.map(d => anchorToPoint(posed, d).p);
  const strikes = ep.strikes.filter(s => s.stroke === index).map(strike => {
    // The regular tool row at the end of the enclosing tick records the arc.
    // Patch physics can take several predictor steps inside that tick.
    const { arc: at } = strike;
    if (at === null) return { ...strike, target: null, same: undefined, nearest: undefined };
    const after = arc.findIndex(s => s > at + 1e-12);
    const sample = after < 0 ? arc.length - 1 : Math.max(0, after - 1);
    const target = path[sample], p = anchorToPoint(posed, target).p;
    type Match = { deposit: Deposit; mm: number };
    let same: Match | undefined, nearest: Match | undefined;
    for (const [i, deposit] of deposits.entries()) {
      if (deposit.needle !== strike.needle) continue;
      const mm = p.distanceTo(positions[i]) * 1000;
      if (!nearest || mm < nearest.mm) nearest = { deposit, mm };
      if (deposit.cycle === strike.cycle && (!same || mm < same.mm)) same = { deposit, mm };
    }
    return { ...strike, target, same, nearest };
  });
  return { path, intended, landed, deposits, strikes,
    faces: [...new Set([...intended, ...landed])].map(face => ({ face, support: ep.support(face) })) };
}
export type StrokeOverlay = ReturnType<typeof strokeOverlay>;

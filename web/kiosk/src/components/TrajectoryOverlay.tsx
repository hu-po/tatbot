import { useMemo } from "react";
import { Line } from "@react-three/drei";
import * as THREE from "three";
import { evalPatchHeight } from "../core/surface.ts";
import type { PageGrid, PlannedStroke, SceneFrame } from "../types.ts";

interface Props {
  page: PageGrid;
  strokes: PlannedStroke[];
  frame: SceneFrame | null;
}

function drapePolyline(page: PageGrid, pts: [number, number][], closed: boolean, liftM = 0.00042): [number, number, number][] {
  const out: [number, number, number][] = [];
  for (const [x, y] of pts) {
    out.push([x, y, evalPatchHeight(page, x, y) + liftM]);
  }
  if (closed && out.length > 1) {
    const first = out[0];
    const last = out[out.length - 1];
    if (first[0] !== last[0] || first[1] !== last[1]) out.push([...first]);
  }
  return out;
}

function splitAtArc(pts: [number, number, number][], arcM: number): {
  done: [number, number, number][];
  ahead: [number, number, number][];
} {
  if (pts.length < 2) return { done: pts, ahead: [] };
  if (arcM <= 0) return { done: [], ahead: pts };
  let rem = arcM;
  const done: [number, number, number][] = [pts[0]];
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    const seg = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (seg > 1e-9 && rem <= seg) {
      const t = rem / seg;
      const mid: [number, number, number] = [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
      ];
      done.push(mid);
      return { done, ahead: [mid, ...pts.slice(i + 1)] };
    }
    done.push(b);
    rem -= seg;
  }
  return { done, ahead: [] };
}

function buildTravelArc(
  from: [number, number, number],
  to: [number, number, number],
  clearanceM = 0.013,
): [number, number, number][] {
  const pts: [number, number, number][] = [];
  const steps = 16;
  const apexZ = Math.max(from[2], to[2]) + clearanceM;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const arch = Math.sin(t * Math.PI);
    const baseZ = from[2] * (1 - t) + to[2] * t;
    pts.push([
      from[0] + (to[0] - from[0]) * t,
      from[1] + (to[1] - from[1]) * t,
      baseZ + arch * (apexZ - baseZ),
    ]);
  }
  return pts;
}

/**
 * Local end-effector interaction view: renders ONLY the immediate past trajectory,
 * active contact segment, and short upcoming lookahead — never the whole session preview.
 */
export function TrajectoryOverlay({ page, strokes, frame }: Props) {
  const draped = useMemo(
    () => strokes.map((s) => drapePolyline(page, s.points_m, s.closed, 0.00045)),
    [page, strokes],
  );

  const activeIdx = frame?.op_index ?? -1;
  const isActive = frame !== null && frame.phase !== "IDLE" && draped.length > 0;

  // Just the single most recent completed pass for local spatial context.
  const prevPass = useMemo(() => {
    if (!isActive || activeIdx <= 0) return null;
    const pts = draped[activeIdx - 1];
    return pts && pts.length >= 2 ? pts : null;
  }, [isActive, activeIdx, draped]);

  // Active segment split into executed (warm coral) vs remaining (bright cyan).
  const activeSplit = useMemo(() => {
    if (!isActive || activeIdx < 0 || activeIdx >= draped.length) return null;
    return splitAtArc(draped[activeIdx], frame.arc_m);
  }, [isActive, activeIdx, draped, frame?.arc_m]);

  // Short lookahead: ONLY the immediate next pass + connecting travel arc.
  const nextPass = useMemo(() => {
    if (!isActive || draped.length < 2) return null;
    const pts = draped[(activeIdx + 1) % draped.length];
    return pts && pts.length >= 2 ? pts : null;
  }, [isActive, activeIdx, draped]);

  const upcomingTravel = useMemo(() => {
    if (!isActive || !nextPass || activeIdx < 0) return null;
    const currPts = draped[activeIdx];
    if (!currPts?.length) return null;
    return buildTravelArc(currPts[currPts.length - 1], nextPass[0], 0.013);
  }, [isActive, activeIdx, draped, nextPass]);

  // Recent 3D end-effector tip trail (fading path that just occurred).
  const recentTrailPts = useMemo<[number, number, number][]>(() => {
    if (!frame?.trail.length) return [];
    return frame.trail.map(([x, y, z]) => [x, y, z + 0.0005]);
  }, [frame?.trail]);

  const tcp = frame?.tcp ?? null;
  const stylusOrientation = useMemo(() => {
    if (!tcp) return new THREE.Quaternion();
    const n = new THREE.Vector3(...tcp.normal).normalize();
    return new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), n);
  }, [tcp?.normal]);

  const tipPos = tcp?.pos_m ?? null;
  const surfZ = tcp?.surface_z_m ?? 0;
  const trimHeld = Boolean(frame?.trim.held);
  const inContact = Boolean(tcp?.contact);

  return (
    <group name="trajectory-overlay">
      {/* Previous pass (subtle local reference) */}
      {prevPass && (
        <Line points={prevPass} color="#94a3b8" lineWidth={1.6} transparent opacity={0.35} />
      )}

      {/* Active segment: executed so far (coral) + remaining (cyan) */}
      {activeSplit && activeSplit.done.length >= 2 && (
        <Line points={activeSplit.done} color="#fb7185" lineWidth={3.0} />
      )}
      {activeSplit && activeSplit.ahead.length >= 2 && (
        <Line points={activeSplit.ahead} color="#38bdf8" lineWidth={2.2} dashed dashSize={0.0022} gapSize={0.0014} />
      )}

      {/* Short upcoming lookahead: travel arc + immediate next pass */}
      {upcomingTravel && upcomingTravel.length >= 2 && (
        <Line
          points={upcomingTravel}
          color="#22d3ee"
          lineWidth={1.25}
          transparent
          opacity={0.48}
          dashed
          dashSize={0.0024}
          gapSize={0.002}
        />
      )}
      {nextPass && (
        <Line
          points={nextPass}
          color="#22d3ee"
          lineWidth={1.5}
          transparent
          opacity={0.45}
          dashed
          dashSize={0.0025}
          gapSize={0.0018}
        />
      )}

      {/* Recent 3D end-effector trajectory */}
      {recentTrailPts.length >= 2 && (
        <Line points={recentTrailPts} color="#fda4af" lineWidth={1.6} transparent opacity={0.55} />
      )}

      {/* Generic Precision End-Effector Probe (only when live or mock TCP pose is present) */}
      {tipPos && (
        <group position={tipPos}>
          <group quaternion={stylusOrientation}>
            {/* Fine probe tip */}
            <mesh position={[0, 0.003, 0]}>
              <cylinderGeometry args={[0.00035, 0.00014, 0.006, 12]} />
              <meshStandardMaterial color="#e2e8f0" metalness={0.85} roughness={0.18} />
            </mesh>
            {/* Tapered titanium shroud */}
            <mesh position={[0, 0.011, 0]}>
              <cylinderGeometry args={[0.0028, 0.0009, 0.011, 20]} />
              <meshStandardMaterial color="#94a3b8" metalness={0.65} roughness={0.3} />
            </mesh>
            {/* Minimal EE instrument body */}
            <mesh position={[0, 0.023, 0]}>
              <cylinderGeometry args={[0.0038, 0.0032, 0.014, 22]} />
              <meshStandardMaterial color="#1e293b" metalness={0.5} roughness={0.35} />
            </mesh>
            {/* Contact / hold status ring */}
            <mesh position={[0, 0.0168, 0]} rotation={[Math.PI / 2, 0, 0]}>
              <torusGeometry args={[0.0035, 0.00042, 10, 24]} />
              <meshStandardMaterial
                color={trimHeld ? "#f59e0b" : inContact ? "#fb7185" : "#38bdf8"}
                emissive={trimHeld ? "#f59e0b" : inContact ? "#fb7185" : "#38bdf8"}
                emissiveIntensity={0.75}
              />
            </mesh>
          </group>

          {/* Subtle tip contact point */}
          <mesh>
            <sphereGeometry args={[inContact ? 0.0011 : 0.0008, 14, 14]} />
            <meshStandardMaterial
              color={trimHeld ? "#fbbf24" : inContact ? "#fb7185" : "#38bdf8"}
              emissive={trimHeld ? "#f59e0b" : inContact ? "#fb7185" : "#38bdf8"}
              emissiveIntensity={0.95}
            />
          </mesh>
        </group>
      )}

      {/* Surface-to-tip Z standoff / penetration line */}
      {tipPos && Math.abs(tipPos[2] - surfZ) > 0.0003 && (
        <Line
          points={[
            [tipPos[0], tipPos[1], surfZ + 0.0002],
            [tipPos[0], tipPos[1], tipPos[2]],
          ]}
          color={trimHeld ? "#f59e0b" : inContact ? "#fb7185" : "#94a3b8"}
          lineWidth={1.4}
          transparent
          opacity={0.8}
        />
      )}
    </group>
  );
}

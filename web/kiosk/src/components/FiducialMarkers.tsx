import { useEffect, useLayoutEffect, useMemo } from "react";
import * as THREE from "three";
import { aprilTagTexture } from "../core/apriltag.ts";
import type { LiveFiducial, NominalFiducial } from "../types.ts";

interface Props {
  nominal: NominalFiducial[];
  live: LiveFiducial[];
}

interface RenderTag {
  id: number;
  corners_m: [number, number, number][];
  status: LiveFiducial["status"];
}

const STATUS_COLOR: Record<LiveFiducial["status"], string> = {
  used: "#22c55e",
  rejected: "#f59e0b",
  occluded: "#ef4444",
};

function writeQuadBuffers(
  quad: THREE.BufferGeometry,
  border: THREE.BufferGeometry,
  corners: [number, number, number][],
): void {
  const [c0, c1, c2, c3] = corners;
  const quadLift = 0.00025;
  const qAttr = quad.getAttribute("position") as THREE.BufferAttribute;
  qAttr.setXYZ(0, c0[0], c0[1], c0[2] + quadLift);
  qAttr.setXYZ(1, c1[0], c1[1], c1[2] + quadLift);
  qAttr.setXYZ(2, c2[0], c2[1], c2[2] + quadLift);
  qAttr.setXYZ(3, c0[0], c0[1], c0[2] + quadLift);
  qAttr.setXYZ(4, c2[0], c2[1], c2[2] + quadLift);
  qAttr.setXYZ(5, c3[0], c3[1], c3[2] + quadLift);
  qAttr.needsUpdate = true;
  quad.computeVertexNormals();
  quad.computeBoundingSphere();

  const borderLift = 0.00042;
  const bAttr = border.getAttribute("position") as THREE.BufferAttribute;
  const ring = [c0, c1, c2, c3, c0];
  for (let i = 0; i < 5; i++) {
    bAttr.setXYZ(i, ring[i][0], ring[i][1], ring[i][2] + borderLift);
  }
  bAttr.needsUpdate = true;
  border.computeBoundingSphere();
}

function SingleFiducial({ tag }: { tag: RenderTag }) {
  const geom = useMemo(() => {
    const quad = new THREE.BufferGeometry();
    quad.setAttribute("position", new THREE.BufferAttribute(new Float32Array(18), 3));
    quad.setAttribute(
      "uv",
      new THREE.BufferAttribute(new Float32Array([0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0]), 2),
    );
    const border = new THREE.BufferGeometry();
    border.setAttribute("position", new THREE.BufferAttribute(new Float32Array(15), 3));
    return { quad, border };
  }, []);

  useLayoutEffect(() => {
    writeQuadBuffers(geom.quad, geom.border, tag.corners_m);
  }, [geom, tag.corners_m]);

  useEffect(() => {
    return () => {
      geom.quad.dispose();
      geom.border.dispose();
    };
  }, [geom]);

  const tex = useMemo(() => aprilTagTexture(tag.id, tag.status), [tag.id, tag.status]);
  const color = STATUS_COLOR[tag.status];
  const dimmed = tag.status === "occluded";

  return (
    <group>
      <mesh geometry={geom.quad} renderOrder={3}>
        <meshBasicMaterial
          map={tex}
          side={THREE.DoubleSide}
          transparent
          opacity={dimmed ? 0.34 : 0.96}
          polygonOffset
          polygonOffsetFactor={-1}
        />
      </mesh>
      <lineLoop geometry={geom.border} renderOrder={4}>
        <lineBasicMaterial color={color} transparent opacity={dimmed ? 0.65 : 1.0} />
      </lineLoop>
    </group>
  );
}

export function FiducialMarkers({ nominal, live }: Props) {
  const tags = useMemo<RenderTag[]>(() => {
    const out = new Map<number, RenderTag>();
    for (const tag of nominal) {
      if (tag.corners_m.length === 4) {
        out.set(tag.id, { id: tag.id, corners_m: tag.corners_m, status: "used" });
      }
    }
    for (const item of live) {
      const existing = out.get(item.id);
      const corners = item.corners_m && item.corners_m.length === 4 ? item.corners_m : existing?.corners_m;
      if (corners) {
        out.set(item.id, { id: item.id, corners_m: corners, status: item.status });
      }
    }
    return Array.from(out.values()).sort((a, b) => a.id - b.id);
  }, [nominal, live]);

  return (
    <group name="border-fiducials">
      {tags.map((tag) => (
        <SingleFiducial key={tag.id} tag={tag} />
      ))}
    </group>
  );
}

import { useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import { CORRIDOR_COLOR, loadSomaPose, patchFromBodyMatrix, readAnchorPrior, type LoadedSomaPose } from "../core/soma.ts";
import type { FacePrior, SitePreset } from "../types.ts";

interface Props {
  site: SitePreset;
  visible: boolean;
  xray: boolean;
  onPriorLoaded?: (prior: FacePrior | null) => void;
}

export function SomaLimbContext({ site, visible, xray, onPriorLoaded }: Props) {
  const [loaded, setLoaded] = useState<LoadedSomaPose | null>(null);

  useEffect(() => {
    if (!visible || !site.pose_id || !site.anchor) return;
    let cancelled = false;
    loadSomaPose(site.pose_id)
      .then((res) => {
        if (cancelled) return;
        setLoaded(res);
        onPriorLoaded?.(readAnchorPrior(res.anatomy, site.anchor));
      })
      .catch(() => {
        if (!cancelled) onPriorLoaded?.(null);
      });
    return () => {
      cancelled = true;
    };
  }, [visible, site.pose_id, site.anchor, onPriorLoaded]);

  const transform = useMemo(() => {
    if (!loaded || !site.anchor) return null;
    const mat = patchFromBodyMatrix(loaded.geometry, site.anchor);
    // Offset slightly inward (-1.4 mm) so the cutaway skin patch sits cleanly proud on the limb surface.
    const pos = new THREE.Vector3();
    const quat = new THREE.Quaternion();
    const scale = new THREE.Vector3();
    mat.decompose(pos, quat, scale);
    pos.z -= 0.0014;
    return { position: pos.toArray() as [number, number, number], quaternion: quat };
  }, [loaded, site.anchor]);

  if (!visible || !loaded || !transform || !site.anchor) return null;

  return (
    <group name="soma-limb-context" position={transform.position} quaternion={transform.quaternion}>
      {/* Neutral translucent SOMA skin shell */}
      <mesh geometry={loaded.geometry}>
        <meshStandardMaterial
          color="#64748b"
          roughness={0.85}
          metalness={0.05}
          transparent
          opacity={xray ? 0.16 : 0.34}
          depthWrite={false}
        />
      </mesh>
      {/* Real BodyParts3D per-face backing prior overlay (bone/tendon/muscle/fat) */}
      <mesh geometry={loaded.tissueGeometry} renderOrder={1}>
        <meshStandardMaterial
          vertexColors
          roughness={0.88}
          transparent
          opacity={xray ? 0.42 : 0.24}
          depthWrite={false}
          polygonOffset
          polygonOffsetFactor={-1}
          polygonOffsetUnits={-1}
        />
      </mesh>
      {/* Authored cutaneous nerve corridor wireframe */}
      <lineSegments geometry={loaded.corridorLines} renderOrder={2}>
        <lineBasicMaterial color={CORRIDOR_COLOR} transparent opacity={0.48} depthWrite={false} />
      </lineSegments>
    </group>
  );
}

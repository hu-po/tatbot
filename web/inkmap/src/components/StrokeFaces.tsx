import { useEffect, useMemo } from "react";
import { useThree } from "@react-three/fiber";
import { Line } from "@react-three/drei";
import { BufferGeometry, Box3, Vector3 } from "three";
import type { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { faceVertexIndices, anchorToPoint, type Anchor } from "../core/anchor.ts";
import { selectionView } from "../core/selection-view.ts";
import type { StrokeOverlay } from "../core/stroke-overlay.ts";
import { useStore } from "../store.ts";
import { AMBER, DARK_INK, MINT, MINT_LIGHT, PURPLE } from "../../../shared/palette.ts";

const colors = { intended: MINT, deposit: PURPLE, fallback: AMBER };

function Faces({ points, color }: { points: Vector3[]; color: string }) {
  const geom = useMemo(() => new BufferGeometry().setFromPoints(points), [points]);
  useEffect(() => () => geom.dispose(), [geom]);
  return <mesh geometry={geom} raycast={() => null}><meshBasicMaterial color={color}
    toneMapped={false} depthWrite={false} polygonOffset polygonOffsetFactor={-3} polygonOffsetUnits={-3} /></mesh>;
}

export function StrokeFaces({ overlay, selected }: { overlay: StrokeOverlay; selected: number }) {
  const body = useStore(s => s.body)!;
  const geom = body.skin.geometry;
  const { camera, controls, invalidate } = useThree();
  const layers = useMemo(() => {
    const out = { intended: [] as Vector3[], deposit: [] as Vector3[], fallback: [] as Vector3[] };
    for (const { face, support } of overlay.faces) {
      const vertices = faceVertexIndices(geom, face).map(i => new Vector3().fromBufferAttribute(geom.attributes.position, i));
      if (overlay.intended.has(face)) out.intended.push(...vertices);
      if (overlay.landed.has(face)) {
        const center = new Vector3().add(vertices[0]).add(vertices[1]).add(vertices[2]).divideScalar(3);
        out.deposit.push(...(overlay.intended.has(face) ? vertices.map(v => v.clone().lerp(center, 0.28)) : vertices));
      }
      if (support?.fallback) {
        const [a, b, c] = faceVertexIndices(geom, face).map((index, k) => vertices[k].clone()
          .addScaledVector(new Vector3().fromBufferAttribute(geom.attributes.normal, index), 0.00008));
        out.fallback.push(a, b, b, c, c, a);
      }
    }
    // Lift marks clear of the rasterized skin. Measurements use the material addresses.
    const mark = (anchor: Anchor) => {
      const { p, n } = anchorToPoint(geom, anchor);
      return p.addScaledVector(n, 0.0001);
    };
    const spots = new Float32Array(overlay.deposits.length * 3);
    overlay.deposits.forEach((deposit, i) => mark(deposit).toArray(spots, i * 3));
    return { ...out, spots, path: overlay.path.map(mark) };
  }, [overlay, geom]);
  useEffect(() => {
    if (!controls) return;
    const orbit = controls as OrbitControls;
    const box = new Box3().setFromPoints([...layers.intended, ...layers.deposit]);
    const distance = Math.max(0.025, box.getSize(new Vector3()).length() * 1.9);
    const a = overlay.path[Math.floor(overlay.path.length / 2)];
    const { p, n } = anchorToPoint(geom, a);
    const view = selectionView(geom, a, distance) ?? p.clone().addScaledVector(n, distance);
    box.getCenter(orbit.target);
    camera.position.copy(view.sub(p).add(orbit.target));
    orbit.update(); invalidate();
  }, [layers, overlay, geom, camera, controls, invalidate]);

  const strike = overlay.strikes[selected];
  const match = strike?.same ?? strike?.nearest;
  return <>
    <Faces points={layers.intended} color={colors.intended} />
    <Faces points={layers.deposit} color={colors.deposit} />
    {layers.fallback.length > 0 && <Line segments points={layers.fallback} color={colors.fallback} lineWidth={2} renderOrder={1}
      polygonOffset polygonOffsetFactor={-6} polygonOffsetUnits={-6} />}
    <points renderOrder={2} raycast={() => null}>
      <bufferGeometry><bufferAttribute attach="attributes-position" args={[layers.spots, 3]} /></bufferGeometry>
      <pointsMaterial color={DARK_INK} size={3} sizeAttenuation={false} depthWrite={false} toneMapped={false} />
    </points>
    <Line points={layers.path} color={MINT_LIGHT} lineWidth={3} renderOrder={2}
      polygonOffset polygonOffsetFactor={-6} polygonOffsetUnits={-6} />
    {match && strike.target && <Line points={[strike.target, match.deposit].map(a => anchorToPoint(geom, a).p)}
      color="white" lineWidth={2} depthTest={false} renderOrder={4} />}
  </>;
}

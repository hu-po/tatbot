import { useEffect, useMemo } from "react";
import type { AnatomyField } from "../core/anatomy.ts";
import { buildTissueLayers, disposeTissueLayers } from "../core/tissue-overlay.ts";
import { useStore } from "../store.ts";

import { corridorColor } from "./tissue-colors.ts";

export function TissueOverlay({ field }: { field: AnatomyField }) {
  const skin = useStore(s => s.body?.skin.geometry);
  const geometry = useMemo(() => skin && buildTissueLayers(skin, field), [skin, field]);
  useEffect(() => () => { if (geometry) disposeTissueLayers(geometry); }, [geometry]);
  if (!geometry) return null;
  return <>
    <mesh renderOrder={1} geometry={geometry.surface} raycast={() => null}>
      <meshStandardMaterial vertexColors roughness={0.85} depthWrite={false} polygonOffset polygonOffsetFactor={-1} polygonOffsetUnits={-1}/>
    </mesh>
    <lineSegments geometry={geometry.outline} renderOrder={2} raycast={() => null}>
      <lineBasicMaterial color={corridorColor} depthWrite={false}/>
    </lineSegments>
  </>;
}

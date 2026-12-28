import { useMemo } from "react";
import { TatbotStudioScene } from "../../../shared/studio-scene/TatbotStudioScene.tsx";
import type { StudioSetupOverlaySpec } from "../../../shared/studio-scene/contract.ts";
import { supportIdForPose, type StudioLightingPreset } from "../core/environment.ts";
import { useStore } from "../store.ts";

/** Estimate the torso/pelvis support contact Z from posed vertices so the human rests flush
 *  on the bed mattress or chair seat instead of floating above a dangling foot or hand. */
function estimateSupportContactZ(
  positions: ArrayLike<number>,
  min: [number, number, number],
  max: [number, number, number],
  supportId: string | null,
  poseId: string,
): number | undefined {
  if (!supportId) return undefined;
  const cx = (min[0] + max[0]) * 0.5;
  const cy = (min[1] + max[1]) * 0.5;
  const isBed = supportId.includes("bed");
  const isSeated = poseId.startsWith("seated-");
  const xSpan = isBed ? 0.28 : 0.26;
  const ySpan = isBed ? 0.45 : isSeated ? 0.30 : 0.35;
  const zFloorCutoff = isSeated ? min[2] + 0.25 : -Infinity;

  const zs: number[] = [];
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i];
    const y = positions[i + 1];
    const z = positions[i + 2];
    if (Math.abs(x - cx) < xSpan && Math.abs(y - cy) < ySpan && z > zFloorCutoff) {
      zs.push(z);
    }
  }
  if (zs.length < 16) return undefined;
  zs.sort((a, b) => a - b);
  const p05 = zs[Math.floor(zs.length * 0.05)];
  // Small foam sink (1.2–1.5 cm) so the body settles into the cushion with zero air gap
  return p05 + (isSeated ? 0.015 : 0.012);
}

/** Inkmap wrapper around the shared `<TatbotStudioScene />` component (`web/shared/studio-scene/`). */
export function StudioEnvironment({
  lighting = "low-key",
  setupOverlay = null,
  showQa = true,
}: {
  lighting?: StudioLightingPreset;
  setupOverlay?: StudioSetupOverlaySpec | null;
  showQa?: boolean;
}) {
  const body = useStore((s) => s.body);
  const poseId = useStore((s) => s.poseId);
  const supportId = supportIdForPose(poseId);

  const { bounds, contactZ } = useMemo(() => {
    if (!body) return { bounds: null, contactZ: undefined };
    const { min, max } = body.skin.bbox;
    const minArr: [number, number, number] = [min.x, min.y, min.z];
    const maxArr: [number, number, number] = [max.x, max.y, max.z];
    const posAttr = body.skin.geometry.getAttribute("position");
    const cz = posAttr
      ? estimateSupportContactZ(posAttr.array, minArr, maxArr, supportId, poseId)
      : undefined;
    return { bounds: { min: minArr, max: maxArr }, contactZ: cz };
  }, [body, poseId, supportId]);

  if (!bounds) return null;
  return (
    <TatbotStudioScene
      supportId={supportId}
      bounds={bounds}
      contactZ={contactZ}
      poseId={poseId}
      rigGeometry={setupOverlay?.rigGeometry}
      setupOverlay={showQa ? setupOverlay : null}
      lighting={lighting}
      assetBaseUrl={import.meta.env.BASE_URL}
    />
  );
}

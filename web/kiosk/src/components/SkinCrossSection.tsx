import { useEffect, useMemo } from "react";
import * as THREE from "three";
import { buildCutawayBundle, disposeCutawayBundle } from "../core/surface.ts";
import { CORRIDOR_COLOR } from "../core/anatomy.ts";
import type { PageGrid, SitePreset } from "../types.ts";

interface Props {
  page: PageGrid;
  site: SitePreset;
  xray: boolean;
  showLimbContext: boolean;
}

export function SkinCrossSection({ page, site, xray, showLimbContext }: Props) {
  const bundle = useMemo(() => buildCutawayBundle(page, site), [page, site]);

  useEffect(() => {
    return () => disposeCutawayBundle(bundle);
  }, [bundle]);

  const isSilicone = site.authority === "practice_pad";
  const skinOpacity = xray ? 0.24 : showLimbContext ? 0.78 : 0.96;
  const wallOpacityScale = xray ? 0.44 : 1.0;

  return (
    <group name="skin-cross-section">
      {/* Top curved skin surface */}
      <mesh geometry={bundle.topSkin} receiveShadow>
        <meshStandardMaterial
          color={isSilicone ? "#c79f88" : "#d9ae94"}
          roughness={isSilicone ? 0.65 : 0.78}
          metalness={0.02}
          transparent={skinOpacity < 0.99}
          opacity={skinOpacity}
          side={THREE.DoubleSide}
          depthWrite={!xray}
        />
      </mesh>

      {/* Extruded cutaway histological strata along all 4 vertical walls + bottom cap */}
      {bundle.bands.map((band) => (
        <mesh key={band.id} geometry={band.geometry}>
          <meshStandardMaterial
            color={band.color}
            roughness={band.id === "dermis" ? 0.58 : 0.8}
            metalness={0.04}
            transparent={xray || band.opacity < 0.98}
            opacity={band.opacity * wallOpacityScale}
            side={THREE.DoubleSide}
            depthWrite={!xray}
          />
        </mesh>
      ))}

      {/* Subsurface cortical bone ridge / cranial plate + inner cancellous marrow core */}
      {bundle.boneGeometry && (
        <mesh geometry={bundle.boneGeometry} castShadow>
          <meshStandardMaterial
            color="#e8d5ab"
            roughness={0.48}
            metalness={0.06}
            transparent={xray}
            opacity={xray ? 0.9 : 0.98}
            side={THREE.DoubleSide}
          />
        </mesh>
      )}
      {bundle.marrowGeometry && (
        <mesh geometry={bundle.marrowGeometry}>
          <meshStandardMaterial
            color="#9e6d56"
            roughness={0.78}
            metalness={0.02}
          />
        </mesh>
      )}

      {/* Subsurface cutaneous nerve corridor conduit */}
      {bundle.nerveGeometry && (
        <mesh geometry={bundle.nerveGeometry} renderOrder={4}>
          <meshStandardMaterial
            color={CORRIDOR_COLOR}
            emissive={CORRIDOR_COLOR}
            emissiveIntensity={xray ? 0.7 : 0.35}
            roughness={0.25}
            transparent
            opacity={xray ? 0.92 : 0.76}
          />
        </mesh>
      )}

      {/* Stencil clear drawing window outline */}
      <lineLoop geometry={bundle.clearBorder} renderOrder={2}>
        <lineBasicMaterial color="#38bdf8" transparent opacity={0.75} />
      </lineLoop>

      {/* 10 mm reference grid draped on skin surface */}
      <lineSegments geometry={bundle.gridLines} renderOrder={1}>
        <lineBasicMaterial color="#94a3b8" transparent opacity={0.18} />
      </lineSegments>

      {/* Vertical millimeter depth ticks along cutaway corners */}
      <lineSegments geometry={bundle.depthTicks} renderOrder={3}>
        <lineBasicMaterial color="#cbd5e1" transparent opacity={0.75} />
      </lineSegments>
    </group>
  );
}

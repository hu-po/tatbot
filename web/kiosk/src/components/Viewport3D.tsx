import { Component, useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three/examples/jsm/controls/OrbitControls.js";
import { SkinCrossSection } from "./SkinCrossSection.tsx";
import { FiducialMarkers } from "./FiducialMarkers.tsx";
import { TrajectoryOverlay } from "./TrajectoryOverlay.tsx";
import { SomaLimbContext } from "./SomaLimbContext.tsx";
import { LiveAdjustDock } from "./LiveAdjustDock.tsx";
import { useKioskStore } from "../store.ts";
import { setDemoScene, setSceneSite } from "../core/api.ts";
import type { CameraPreset, FacePrior, SimMode } from "../types.ts";

// Generous framing for narrow portrait CSS viewports (e.g. 573x1280 @ 1.5x scaling).
const CAMERA_VIEWS: Record<CameraPreset, { pos: [number, number, number]; target: [number, number, number] }> = {
  iso: { pos: [0.142, -0.175, 0.132], target: [0, -0.006, -0.009] },
  top: { pos: [0, -0.006, 0.195], target: [0, -0.004, 0] },
  slice: { pos: [0.018, -0.205, 0.028], target: [0, 0, -0.011] },
  limb: { pos: [0.24, -0.37, 0.22], target: [0, 0, -0.018] },
};

function CameraRig({ preset, rev }: { preset: CameraPreset; rev: number }) {
  const { camera, controls } = useThree();
  useEffect(() => {
    const view = CAMERA_VIEWS[preset];
    camera.up.set(0, 0, 1);
    camera.position.set(...view.pos);
    const orbit = controls as OrbitControlsImpl | undefined;
    if (orbit) {
      orbit.target.set(...view.target);
      orbit.update();
    } else {
      camera.lookAt(...view.target);
    }
  }, [preset, rev, camera, controls]);
  return null;
}

class ViewportBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    if (this.state.failed) {
      return <div className="viewport-fallback">3D viewport unavailable.</div>;
    }
    return this.props.children;
  }
}

export function Viewport3D() {
  const plan = useKioskStore((s) => s.plan);
  const frame = useKioskStore((s) => s.frame);
  const cameraPreset = useKioskStore((s) => s.cameraPreset);
  const cameraRev = useKioskStore((s) => s.cameraRev);
  const xray = useKioskStore((s) => s.xray);
  const showMarkers = useKioskStore((s) => s.showMarkers);
  const showPath = useKioskStore((s) => s.showPath);
  const showLimbContext = useKioskStore((s) => s.showLimbContext);
  const selectCameraPreset = useKioskStore((s) => s.selectCameraPreset);
  const toggleLayer = useKioskStore((s) => s.toggleLayer);
  const [anchorPrior, setAnchorPrior] = useState<FacePrior | null>(null);
  const [menuOpen, setMenuOpen] = useState(false);

  const onPriorLoaded = useCallback((prior: FacePrior | null) => {
    setAnchorPrior(prior);
  }, []);

  const trackingSummary = useMemo(() => {
    if (!frame?.fiducials.length) return null;
    const used = frame.fiducials.filter((f) => f.status === "used");
    const avgRes = used.length
      ? used.reduce((acc, f) => acc + (f.residual_mm ?? 0), 0) / used.length
      : null;
    return { used: used.length, total: frame.fiducials.length, avgRes };
  }, [frame?.fiducials]);

  const site = plan?.site;
  const isMock = plan?.source === "mock";
  const telemetry = frame?.telemetry;

  const liveSources = useMemo(() => {
    if (!telemetry) return [];
    const list: string[] = [];
    if (telemetry.ros_stream_live) list.push("ROS");
    if (telemetry.constellation_live) list.push("D555");
    if (telemetry.body_joints > 0) list.push(`BODY ${telemetry.body_joints}`);
    if (telemetry.head_tracked) list.push("HEAD");
    return list;
  }, [telemetry]);

  return (
    <section className="viewport-section">
      <ViewportBoundary>
        <Canvas
          camera={{ position: CAMERA_VIEWS.iso.pos, up: [0, 0, 1], fov: 36, near: 0.002, far: 12 }}
          onCreated={({ camera }) => camera.up.set(0, 0, 1)}
          gl={{ antialias: true, powerPreference: "high-performance" }}
          dpr={[1, 1.5]}
        >
          <color attach="background" args={["#080b10"]} />
          <ambientLight intensity={0.78} />
          <hemisphereLight args={["#dbeafe", "#1e293b", 0.62]} />
          <directionalLight position={[0.25, -0.35, 0.45]} intensity={1.32} />
          <directionalLight position={[-0.25, 0.25, 0.2]} intensity={0.42} color="#93c5fd" />

          <gridHelper args={[0.24, 12, "#192231", "#101622"]} rotation={[Math.PI / 2, 0, 0]} position={[0, 0, -0.025]} />

          {plan && (
            <>
              <SkinCrossSection
                page={plan.page}
                site={plan.site}
                xray={xray}
                showLimbContext={showLimbContext}
              />
              <SomaLimbContext
                site={plan.site}
                visible={showLimbContext}
                xray={xray}
                onPriorLoaded={onPriorLoaded}
              />
              {showMarkers && (
                <FiducialMarkers
                  nominal={plan.fiducials_nominal}
                  live={frame?.fiducials ?? []}
                />
              )}
              {showPath && (
                <TrajectoryOverlay
                  page={plan.page}
                  strokes={plan.strokes}
                  frame={frame}
                />
              )}
            </>
          )}

          <CameraRig preset={cameraPreset} rev={cameraRev} />
          <OrbitControls
            makeDefault
            enableDamping
            dampingFactor={0.09}
            minDistance={0.05}
            maxDistance={1.4}
            maxPolarAngle={Math.PI * 0.62}
            touches={{ ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN }}
          />
        </Canvas>
      </ViewportBoundary>

      {/* Calm Single-Row Top HUD */}
      <div className="hud-top-bar">
        <div className="hud-group" role="group" aria-label="Camera view">
          {(["iso", "slice", "limb"] as const).map((preset) => (
            <button
              key={preset}
              type="button"
              className={`hud-btn ${cameraPreset === preset ? "active" : ""}`}
              onClick={() => selectCameraPreset(preset)}
            >
              {preset === "iso" ? "3D" : preset === "slice" ? "Slice" : "Body"}
            </button>
          ))}
          <button
            type="button"
            className={`hud-btn ${xray ? "active cyan" : ""}`}
            onClick={() => toggleLayer("xray")}
          >
            X-Ray
          </button>
        </div>

        <div className="hud-right-compact">
          {trackingSummary ? (
            <div className={`hud-chip ${trackingSummary.used >= 4 ? "ok" : "warn"}`}>
              <span className="dot" />
              <span>
                {trackingSummary.used}/{trackingSummary.total}
                {trackingSummary.avgRes !== null ? ` · ${trackingSummary.avgRes.toFixed(2)}mm` : ""}
              </span>
            </div>
          ) : telemetry ? (
            <div className={`hud-chip ${!telemetry.bus_connected ? "err" : telemetry.ros_stream_live || telemetry.constellation_live ? "ok" : "warn"}`}>
              <span className="dot" />
              <span>{telemetry.bus_connected ? "0 tags" : "bus off"}</span>
            </div>
          ) : null}

          <div className="menu-wrap">
            <button
              type="button"
              className={`hud-btn menu-btn ${menuOpen ? "active" : ""}`}
              onClick={() => setMenuOpen((v) => !v)}
              aria-expanded={menuOpen}
            >
              View ▾
            </button>
            {menuOpen && (
              <div className="view-popover">
                {site && (
                  <div className="prior-summary">
                    <span className="badge-prior">
                      {site.authority === "practice_pad" ? "PAD" : "PRIOR"}
                    </span>
                    <span>
                      {site.label.split(" (")[0]}
                      {site.authority !== "practice_pad" && (
                        <>
                          {" · "}
                          {anchorPrior && anchorPrior.backing !== "unmapped" ? anchorPrior.backing : site.prior.backing}
                          {(anchorPrior?.rayMm ?? site.prior.bone_depth_mm) !== null &&
                            ` ${(anchorPrior?.rayMm ?? site.prior.bone_depth_mm)!.toFixed(1)}mm`}
                        </>
                      )}
                    </span>
                  </div>
                )}

                {telemetry && (
                  <div className="telemetry-summary">
                    <span className={`tel-dot ${telemetry.bus_connected ? "ok" : "err"}`} />
                    <span>
                      {telemetry.bus_connected
                        ? liveSources.length > 0
                          ? `LIVE · ${liveSources.join(" · ")}`
                          : "LIVE · BUS WAITING"
                        : "BUS OFFLINE"}
                    </span>
                  </div>
                )}

                <div className="pop-label">Layers</div>
                <div className="pop-grid">
                  <button type="button" className={`hud-btn ${showMarkers ? "active" : ""}`} onClick={() => toggleLayer("showMarkers")}>
                    Tags
                  </button>
                  <button type="button" className={`hud-btn ${showPath ? "active" : ""}`} onClick={() => toggleLayer("showPath")}>
                    Path
                  </button>
                  <button type="button" className={`hud-btn ${showLimbContext ? "active" : ""}`} onClick={() => toggleLayer("showLimbContext")}>
                    Body Mesh
                  </button>
                  <button type="button" className={`hud-btn ${cameraPreset === "top" ? "active" : ""}`} onClick={() => selectCameraPreset("top")}>
                    Top View
                  </button>
                </div>

                {plan && plan.available_sites.length > 0 && (
                  <>
                    <div className="pop-label">Site</div>
                    <div className="pop-grid">
                      {plan.available_sites.map((s) => (
                        <button
                          key={s.id}
                          type="button"
                          className={`hud-btn ${plan.site.id === s.id ? "active" : ""}`}
                          onClick={() => void setSceneSite(s.id)}
                        >
                          {s.label.split(" (")[0]}
                        </button>
                      ))}
                    </div>
                  </>
                )}

                {isMock && plan && (
                  <>
                    <div className="pop-label">State</div>
                    <div className="pop-grid">
                      {(["drawing", "depth_hold", "paused", "idle"] as SimMode[]).map((mode) => (
                        <button
                          key={mode}
                          type="button"
                          className={`hud-btn ${frame?.sim_mode === mode ? "active cyan" : ""}`}
                          onClick={() => void setDemoScene({ sim_mode: mode })}
                        >
                          {mode === "drawing" ? "active" : mode === "depth_hold" ? "hold" : mode}
                        </button>
                      ))}
                    </div>
                  </>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Slim Bottom Surface-Offset & Hold Controls */}
      <LiveAdjustDock />
    </section>
  );
}

import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { formatFaceShare } from "../core/anatomy.ts";
import { artTexture } from "../core/art-image.ts";
import type { ArtRecord } from "../core/art.ts";
import { bindArtwork, MAX_REPLAY_BYTES, parseReplay, poseArtwork, replayTissuePrior, type ReplayFrame } from "../core/pose-replay.ts";
import type { Placement } from "../core/schema.ts";
import { useStore } from "../store.ts";
import { AMBER_LIGHT, MINT, SURFACE_ELEVATED } from "../../../shared/palette.ts";
import { TissueCredit } from "./TissueCredit.tsx";
import { PriorMetrics, useAnatomyField } from "./TissuePanel.tsx";

function cameraView(frames: ReplayFrame[], placement?: Placement) {
  const centre = new THREE.Vector3(), direction = new THREE.Vector3(0, -1, 0.4);
  const triangle = new THREE.Triangle();
  for (const frame of frames) {
    const i = placement ? frame.faces.indexOf(placement.anchor.face) : -1;
    if (i < 0 || !placement) continue;
    triangle.a.fromArray(frame.xyz, 9 * i);
    triangle.b.fromArray(frame.xyz, 9 * i + 3);
    triangle.c.fromArray(frame.xyz, 9 * i + 6);
    const [a, b, c] = placement.anchor.barycentric;
    centre.addScaledVector(triangle.a, a).addScaledVector(triangle.b, b).addScaledVector(triangle.c, c);
    triangle.getNormal(direction);
    return { centre, eye: centre.clone().addScaledVector(direction, Math.max(0.28, Math.max(...placement.size_mm) / 200)) };
  }
  const box = new THREE.Box3();
  const first = frames.find(f => f.faces.length);
  if (first) box.setFromArray(first.xyz).getCenter(centre);
  return { centre, eye: centre.clone().addScaledVector(direction, Math.max(0.35, box.getSize(new THREE.Vector3()).length() * 1.5)) };
}

function Triangles({ xyz, uv, texture, tone }: {
  xyz: Float32Array | number[]; uv?: number[]; texture?: THREE.Texture | null; tone?: string;
}) {
  const geometry = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(xyz, 3));
    if (uv) g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    g.computeVertexNormals();
    return g;
  }, [xyz, uv]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  if (!xyz.length || (uv && !texture)) return null;
  return <mesh geometry={geometry}>{texture
    ? <meshBasicMaterial map={texture} transparent depthWrite={false} side={THREE.DoubleSide}
        polygonOffset polygonOffsetFactor={-4} polygonOffsetUnits={-4} />
    : <meshStandardMaterial color={tone} side={THREE.DoubleSide} />}</mesh>;
}

function useArtworkTexture(record: ArtRecord | undefined, mirror: boolean, onError: (s: string) => void) {
  const [texture, setTexture] = useState<THREE.Texture | null>(null);
  useEffect(() => {
    let live = true;
    let result: THREE.Texture | undefined;
    setTexture(null);
    if (record) artTexture(record).then(t => {
      if (!live) { t.dispose(); return; }
      result = t;
      if (mirror) { t.repeat.x = -1; t.offset.x = 1; }
      setTexture(t);
    }).catch(e => { if (live) onError(String(e)); });
    return () => { live = false; result?.dispose(); };
  }, [record, mirror, onError]);
  return texture;
}

function usePlayback(frames: ReplayFrame[]) {
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const startIndex = useRef(0);
  useEffect(() => {
    if (!playing) return;
    let next = startIndex.current;
    const origin = performance.now() - frames[next].time;
    let id = 0;
    function tick(now: number) {
      while (next + 1 < frames.length && frames[next + 1].time <= now - origin) next++;
      setIndex(next);
      if (next === frames.length - 1) setPlaying(false);
      else id = requestAnimationFrame(tick);
    }
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, frames]);
  return { index, playing, seek(i: number) { setPlaying(false); setIndex(i); }, toggle() {
    startIndex.current = index === frames.length - 1 ? 0 : index;
    if (!playing) setIndex(startIndex.current);
    setPlaying(!playing);
  } };
}

function ReplayTissuePrior({ frameState, supportedFaces, patchFaces }: {
  frameState: ReplayFrame["state"]; supportedFaces: readonly number[]; patchFaces: number;
}) {
  const { field, error } = useAnatomyField();
  const summary = useMemo(
    () => (field ? replayTissuePrior(field, { state: frameState }, supportedFaces, patchFaces) : null),
    [field, frameState, supportedFaces, patchFaces],
  );
  return <section className="tissue-panel" aria-label="Replay tissue prior">
    <h3>Tissue prior</h3>
    {frameState !== "measured" ? (
      <p role="status">Cleared · {frameState === "gap" ? "sample gap" : "lost frame"}.</p>
    ) : <>
      <p>prior_only, not a measurement of this person</p>
      <p className="muted small">Rest-body SOMA face labels; this prior belongs to the rest body and does not move with the pose. Skin visibility is unknown.</p>
      {summary ? <>
        <p className="muted small">{summary.supportedFaces} of {summary.patchFaces} patch faces under the artwork crop box (including transparent areas) supported by the limb model; {formatFaceShare(summary.unknownFaces, summary.patchFaces)} unknown (unsupported). Each supported face counts once; tissue shares sum over supported faces only.</p>
        {summary.prior ? <dl className="fit-row">
          <dt>Unknown<br/><small>unsupported faces</small></dt>
          <dd>{formatFaceShare(summary.unknownFaces, summary.patchFaces)} of patch</dd>
          <PriorMetrics report={summary.prior} />
        </dl> : <p role="status">No supported patch faces · {formatFaceShare(summary.unknownFaces, summary.patchFaces)} unknown (unsupported).</p>}
      </> : <p role="status">{error || "Loading tissue field…"}</p>}
      <TissueCredit />
    </>}
  </section>;
}

function Player({ frames }: { frames: ReplayFrame[] }) {
  const placements = useStore(s => s.placements), designs = useStore(s => s.designs);
  const rest = useStore(s => s.body?.restSkin.geometry), tone = useStore(s => s.skinTone);
  const [id, setId] = useState(useStore.getState().selected ?? placements[0]?.id);
  const [error, setError] = useState("");
  const placement = placements.find(p => p.id === id);
  const record = designs.find(d => d.id === placement?.design_id)?.embedded;
  const texture = useArtworkTexture(record, !!placement?.mirror, setError);
  const play = usePlayback(frames), frame = frames[play.index];
  const result = useMemo(() => {
    if (!placement || !rest) return {};
    try {
      return { patch: bindArtwork(rest, { anchor: placement.anchor, sizeMm: placement.size_mm, rotationRad: placement.rotation_rad }) };
    } catch (e) { return { error: String(e) }; }
  }, [placement, rest]);
  const art = useMemo(() => result.patch && poseArtwork(result.patch, frame), [result, frame]);
  const view = useMemo(() => cameraView(frames, placement), [frames, placement]);
  const camera = useMemo(() => ({ position: view.eye, up: new THREE.Vector3(0, 0, 1), near: 0.001, far: 100, fov: 40 }), [view]);
  const supported = Object.entries(frame.roll).filter(([, source]) => source !== "lost");
  const lost = Object.entries(frame.roll).filter(([, source]) => source === "lost").map(([name]) => name);
  return <div className="replay-player">
    <div className="replay-stage"><Canvas key={id} frameloop="demand" dpr={1}
      camera={camera}>
      <ambientLight intensity={1.3} /><directionalLight position={[2, -3, 4]} intensity={1.4} />
      <Triangles xyz={frame.xyz} tone={tone} />
      {art && <Triangles xyz={art.positions} uv={art.uvs} texture={texture} />}
      <OrbitControls target={view.centre} makeDefault />
    </Canvas></div>
    <section className="replay-readout">
      <div><button type="button" onClick={play.toggle} disabled={frames.length < 2}>{play.playing ? "Pause" : "Play"}</button>
      <label> Frame {play.index + 1} / {frames.length}<input type="range" aria-label="Replay frame" min={0} max={frames.length - 1}
        value={play.index} onChange={e => play.seek(Number(e.target.value))} /></label></div>
      <p><strong>{frame.state === "gap" ? "Lost · sample gap" : frame.state === "lost" ? "Lost · observer" :
        frame.faces.length ? "Measured" : "Measured · no supported faces"}</strong> · {(frame.time / 1000).toFixed(3)} s · {play.playing ? "playing" : play.index === frames.length - 1 ? "end of track" : "paused"}</p>
      {placements.length > 0 && <label>Placement <select value={id} onChange={e => setId(e.target.value)}>
        {placements.map((p, i) => <option key={p.id} value={p.id}>{i + 1}. {designs.find(d => d.id === p.design_id)?.name ?? p.design_id}</option>)}
      </select></label>}
      {art && result.patch && placement && <>
        <p>Anchor face {placement.anchor.face} · {frame.faces.includes(placement.anchor.face) ? "supported" : "lost"}</p>
        <svg viewBox="0 0 1 1" preserveAspectRatio="none" role="img" aria-label="Patch coverage in artwork coordinates"
          style={{ width: 100, aspectRatio: String(placement.size_mm[0] / placement.size_mm[1]), maxHeight: 120, background: SURFACE_ELEVATED }}>
          <path fill={MINT} d={art.supportedPath} /><path fill={AMBER_LIGHT} d={art.missingPath} /></svg>
        <p>{art.supportedFaces.length} / {result.patch.chartFaces.length} patch faces supported by the limb model. Green shows posed faces, orange shows missing faces.
          Skin visibility is unknown on both.</p>
        <ReplayTissuePrior frameState={frame.state} supportedFaces={art.supportedFaces} patchFaces={result.patch.chartFaces.length} />
      </>}
      <details><summary>Limb roll sources ({supported.length} supported)</summary>
        {supported.map(([name, source]) => <div key={name}>{name} · {source}</div>)}
        <p>Lost · {frame.state === "gap" ? "all segments" : lost.join(", ") || "none"}</p>
      </details>
      <details><summary>Lost joints ({frame.state === "gap" ? "all" : frame.lostJoints.length})</summary>
        {frame.state === "gap" ? "No exposure" : frame.lostJoints.join(", ") || "None"}</details>
      {(error || result.error) && <p role="alert">{error || result.error}</p>}
    </section>
  </div>;
}

export function PoseReplay({ close }: { close: () => void }) {
  const [frames, setFrames] = useState<ReplayFrame[] | null>(null);
  const [error, setError] = useState("");
  const generation = useRef(0);
  async function open(file: File | undefined) {
    const request = ++generation.current;
    setFrames(null); setError("");
    if (!file) return;
    try {
      if (file.size > MAX_REPLAY_BYTES) throw Error("Select a replay under 64 MiB.");
      const data = parseReplay(await file.text());
      if (request === generation.current) setFrames(data);
    } catch (e) { if (request === generation.current) setError(String(e)); }
  }
  return <main className="pose-replay">
    <header><h1>Body pose replay</h1><button type="button" onClick={close}>Back to editor</button></header>
    <label>Local pose track <input type="file" accept=".json" onChange={e => void open(e.target.files?.[0])} /></label>
    {error && <p role="alert">{error}</p>}
    {frames && <Player frames={frames} key={generation.current} />}
  </main>;
}

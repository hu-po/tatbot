import { useEffect, useMemo, useRef, useState } from "react";
import { captureView } from "../capture.ts";
import type { Anchor } from "../core/anchor.ts";
import { intentFromSite, parsePlacement, resolveIntent, type InkLangIntent, type ResolutionCandidate } from "../core/inklang/index.ts";
import { INKS } from "../core/inks.ts";
import { parseSentence, takeWidth, type TattooProgram } from "../core/lang.ts";
import {
  base64ToPngFile,
  dataUrlToBase64,
  decomposeFlash,
  DEFAULT_INKGEN_URL,
  editFlash,
  generateFlash,
  inkHex,
  previewOnSkin,
  type Nb3LayerImage,
} from "../core/nb3-client.ts";
import { listAtlasPoses, resolveAtlasPose, type AtlasPoseEntry } from "../core/atlas-poses.ts";
import {
  buildSiteSetupOverlay,
  clearCanvasAspect,
  formatPoseContext,
  lookupSiteSetup,
  type SiteSetupEntry,
} from "../core/site-setup.ts";
import type { SurfaceTaskMode } from "../../../shared/studio-scene/surface-task.ts";
import { evaluateStudioSurfaceTask } from "../core/surface-task-hud.ts";
import { DEFAULT_KIOSK_URL, KIOSK_URL_KEY, resolveKioskUrl, sendSurfaceTaskToKiosk } from "../core/kiosk-handoff.ts";
import { SurfaceTaskHud } from "./SurfaceTaskHud.tsx";
import { routeStudioMessage } from "../core/studio-agent.ts";
import { exportBrief, exportMockup, importArt } from "../exports.ts";
import { useStore } from "../store.ts";
import { SkinTonePicker } from "./BodyControls.tsx";
import { Scene } from "./Scene.tsx";

const STUDIO_INKS = INKS.filter((i) => i.suggest !== false && !i.id.endsWith("_white"));
const ALL_STUDIO_INK_IDS = STUDIO_INKS.map((i) => i.id);
const DECOMPOSE_DEFAULT_INKS = ["dynamic_black", "dynamic_fire_red", "dynamic_canary_yellow", "dynamic_blue", "dynamic_green"];
const STARTERS = [
  "A Scythian leaping stag on my inner right forearm",
  "A minimalist swallow carrying a rose on my left forearm",
  "A bold geometric dagger on my right calf",
  "List atlas poses",
];

interface ChatMsg {
  id: number;
  role: "user" | "bot";
  text: string;
  imageUrl?: string;
  imageCaption?: string;
  layers?: Nb3LayerImage[];
  choices?: { label: string; candidate: ResolutionCandidate; pendingResolved: NonNullable<ReturnType<typeof resolvePlacementHelper>> }[];
  poseChoices?: AtlasPoseEntry[];
  pendingSubject?: string;
  suggestions?: string[];
}

type ResolvedPending = {
  program: TattooProgram | null;
  intent: InkLangIntent;
  resolution: ReturnType<typeof resolveIntent>;
  widthMm: number | null;
};

function resolvePlacementHelper(
  atlas: NonNullable<ReturnType<typeof useStore.getState>["atlas"]>,
  text: string,
): ResolvedPending | null {
  const { text: place, widthMm } = takeWidth(text);
  let intent: InkLangIntent = parsePlacement(place);
  let program: TattooProgram | null = null;
  if (!intent.site) {
    try {
      program = parseSentence(place);
      intent = intentFromSite(place, program.site);
    } catch {
      return null;
    }
  }
  intent = { ...intent, description: text };
  const resolution = resolveIntent(intent, atlas, { id: "interactive", seed: null });
  return { program, intent, resolution, widthMm };
}

async function designPathToBase64(path: string): Promise<string> {
  if (path.startsWith("data:")) return dataUrlToBase64(path);
  const res = await fetch(path);
  const blob = await res.blob();
  const dataUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("Could not read design image."));
    reader.readAsDataURL(blob);
  });
  return dataUrlToBase64(dataUrl);
}

/** Single-flow Chat-First Studio: unobstructed 3D SOMA stage on the left,
 *  one calm conversational panel on the right, and all expert controls hidden in top-bar menus. */
export function ChatStudio() {
  const atlas = useStore((s) => s.atlas);
  const body = useStore((s) => s.body);
  const placements = useStore((s) => s.placements);
  const selected = useStore((s) => s.selected);
  const placing = useStore((s) => s.placing);
  const designs = useStore((s) => s.designs);
  const placeAt = useStore((s) => s.placeAt);
  const startPlacing = useStore((s) => s.startPlacing);
  const poseId = useStore((s) => s.poseId);
  const setPoseId = useStore((s) => s.setPoseId);
  const requestCamera = useStore((s) => s.requestCamera);
  const setToast = useStore((s) => s.setToast);
  const toast = useStore((s) => s.toast);

  const placement = useMemo(() => placements.find((p) => p.id === selected) ?? placements[placements.length - 1] ?? null, [placements, selected]);
  const activeDesign = useMemo(() => {
    const id = placement?.design_id ?? placing ?? null;
    return id ? designs.find((d) => d.id === id) ?? null : null;
  }, [placement, placing, designs]);

  const [baseUrl, setBaseUrl] = useState(DEFAULT_INKGEN_URL);
  const kioskOverride = new URLSearchParams(window.location.search).get("kiosk")?.trim();
  const [kioskUrl, setKioskUrl] = useState(() => {
    try {
      return resolveKioskUrl(window.location.search, localStorage.getItem(KIOSK_URL_KEY));
    } catch {
      return resolveKioskUrl(window.location.search, null);
    }
  });
  const [sendingTask, setSendingTask] = useState(false);
  const [apiKey, setApiKey] = useState("");
  const [useColour, setUseColour] = useState(true);
  const [showEnvironment, setShowEnvironment] = useState(true);
  const [showQaOverlay, setShowQaOverlay] = useState(() => {
    try {
      const q = new URLSearchParams(window.location.search);
      return q.get("qa") === "1" || q.get("qa") === "true";
    } catch {
      return false;
    }
  });
  const [lighting, setLighting] = useState<"low-key" | "studio">("low-key");
  const [taskMode, setTaskMode] = useState<SurfaceTaskMode>("line_draw");
  const taskResult = useMemo(
    () => evaluateStudioSurfaceTask(taskMode, placement, poseId, atlas),
    [taskMode, placement, poseId, atlas],
  );
  const placedSetup = placement ? taskResult?.setup ?? null : null;
  const activeRig = useMemo(
    () => buildSiteSetupOverlay(placedSetup, poseId),
    [placedSetup, poseId],
  );
  const [configOpen, setConfigOpen] = useState(false);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMsg[]>([
    {
      id: 1,
      role: "bot",
      text: "Tell me what tattoo you'd like and where on your body. I'll generate the artwork, pose the body, place it, and preview it on skin.",
    },
  ]);

  const nextId = useRef(2);
  const endRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages, busy]);
  useEffect(() => {
    if (!configOpen) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setConfigOpen(false); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [configOpen]);

  const activeInks = useColour ? ALL_STUDIO_INK_IDS : ["dynamic_black"];
  const conn = { baseUrl, apiKey };

  const pushMsg = (msg: Omit<ChatMsg, "id">) => {
    const id = nextId.current++;
    setMessages((prev) => [...prev, { id, ...msg }]);
  };

  const resolvePlacementText = (text: string): ResolvedPending | null => {
    if (!atlas) return null;
    return resolvePlacementHelper(atlas, text);
  };

  const placeOnSite = (designId: string, anchor: Anchor, resolved: ResolvedPending, site: SiteSetupEntry | null) => {
    const previous = useStore.getState().placements;
    placeAt(designId, anchor, resolved);
    const current = useStore.getState();
    if (current.placements === previous) throw new Error(current.error ?? "The placement could not be applied.");
    if (site?.recommended_pose) setPoseId(site.recommended_pose);
    requestCamera("selection");
  };

  const generateAndPlace = async (
    subject: string,
    resolved: ReturnType<typeof resolvePlacementText>,
    siteEntry: SiteSetupEntry | null,
  ) => {
    const cc = clearCanvasAspect(siteEntry);
    setBusy("Creating your design…");
    const res = await generateFlash(conn, {
      subject,
      inkIds: activeInks,
      aspectRatio: cc.aspectRatio,
      transparent: true,
    });
    const slug = subject.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 32) || "flash";
    const file = base64ToPngFile(res.png_base64, `${slug}.png`);
    const designId = await importArt([file]);
    if (!designId) throw new Error("Could not import generated image.");

    if (resolved && resolved.resolution.status === "resolved" && resolved.resolution.anchor) {
      placeOnSite(designId, resolved.resolution.anchor, resolved, siteEntry);
      pushMsg({
        role: "bot",
        text: `Placed on ${siteEntry?.label ?? "the body"}${siteEntry ? ` (${siteEntry.recommended_pose} studio pose)` : ""}. Drag on the 3D body to fine-tune, or tell me what to change.`,
        imageUrl: `data:image/png;base64,${res.png_base64}`,
        suggestions: ["Preview on skin", "Show robot ink layers", "Make the lines simpler"],
      });
    } else {
      startPlacing(designId);
      pushMsg({
        role: "bot",
        text: "Here's your design — click anywhere on the 3D body to place it, or tell me where to put it.",
        imageUrl: `data:image/png;base64,${res.png_base64}`,
        suggestions: ["Put it on my inner right forearm", "Preview on skin"],
      });
    }
  };

  const handleChoice = async (msg: ChatMsg, candidate: ResolutionCandidate, base: ResolvedPending) => {
    if (busy) return;
    const resolved: ResolvedPending = {
      ...base,
      resolution: {
        ...base.resolution,
        status: "resolved",
        anchor: candidate.anchor,
        choice: candidate,
      },
    };
    const siteEntry = lookupSiteSetup({
      id: candidate.site_id,
      laterality: candidate.laterality,
      aspect: null,
    }) ?? lookupSiteSetup(candidate.label);
    pushMsg({ role: "user", text: candidate.label });
    try {
      if (msg.pendingSubject) {
        await generateAndPlace(msg.pendingSubject, resolved, siteEntry);
      } else if (activeDesign) {
        placeOnSite(activeDesign.id, candidate.anchor, resolved, siteEntry);
        pushMsg({ role: "bot", text: `Moved to ${siteEntry?.label ?? candidate.label}.`, suggestions: ["Preview on skin"] });
      }
    } catch (e) {
      pushMsg({ role: "bot", text: `Could not complete that: ${e instanceof Error ? e.message : String(e)}` });
    } finally {
      setBusy(null);
    }
  };

  const handlePickPose = (pose: AtlasPoseEntry) => {
    if (busy) return;
    setPoseId(pose.id);
    requestCamera("reset");
    const sitesHint = pose.primarySites.length
      ? ` Best for: ${pose.primarySites.slice(0, 4).join(", ")}${pose.primarySites.length > 4 ? "…" : ""}.`
      : "";
    pushMsg({
      role: "bot",
      text: `Switched to ${pose.label} (${pose.supportKind}).${sitesHint}`,
      suggestions: ["List atlas poses"],
    });
  };

  const handleSend = async (rawText?: string) => {
    const text = (rawText ?? input).trim();
    if (!text || busy) return;
    setInput("");
    pushMsg({ role: "user", text });

    const action = routeStudioMessage(text, Boolean(activeDesign));
    try {
      if (action.kind === "list_poses") {
        const { heading, poses } = listAtlasPoses(action.filter);
        pushMsg({ role: "bot", text: heading, poseChoices: poses });
        return;
      }

      if (action.kind === "set_pose") {
        const match = resolveAtlasPose(action.poseQuery);
        if (!match) {
          const { poses } = listAtlasPoses();
          pushMsg({
            role: "bot",
            text: `I didn't recognize "${action.poseQuery}". Pick any of the ${poses.length} atlas poses below:`,
            poseChoices: poses,
          });
          return;
        }
        setPoseId(match.pose.id);
        requestCamera("reset");
        const sitePrefix = match.matchedSiteLabel ? `Recommended atlas pose for ${match.matchedSiteLabel}: ` : "Switched to ";
        const sitesHint = !match.matchedSiteLabel && match.pose.primarySites.length
          ? ` Best for: ${match.pose.primarySites.slice(0, 4).join(", ")}${match.pose.primarySites.length > 4 ? "…" : ""}.`
          : "";
        pushMsg({
          role: "bot",
          text: `${sitePrefix}${match.pose.label} (${match.pose.supportKind}).${sitesHint}`,
          poseChoices: match.alternatives.length ? match.alternatives : undefined,
          suggestions: ["List atlas poses"],
        });
        return;
      }

      if (action.kind === "preview_skin") {
        if (!activeDesign) {
          pushMsg({ role: "bot", text: "Create or upload a tattoo first, then I can preview it on skin." });
          return;
        }
        setBusy("Rendering on-skin preview…");
        const siteEntry = lookupSiteSetup(placement?.site);
        const designB64 = await designPathToBase64(activeDesign.path);
        let somaB64: string | undefined;
        try { somaB64 = dataUrlToBase64(captureView(placement ?? undefined)); } catch { somaB64 = undefined; }
        const res = await previewOnSkin(conn, {
          designImageBase64: designB64,
          skinImageBase64: somaB64,
          somaRender: Boolean(somaB64),
          widthMm: placement?.size_mm[0] ?? 55,
          placement: siteEntry?.label ?? "center of the inner forearm",
          poseContext: formatPoseContext(siteEntry),
          imageSize: "1K",
        });
        pushMsg({
          role: "bot",
          text: "Here's an AI visual preview on skin.",
          imageUrl: `data:image/png;base64,${res.png_base64}`,
          imageCaption: "Advisory AI visual preview — your 3D placement is what Tatbot reads.",
          suggestions: ["Show robot ink layers", "Make the lines simpler"],
        });
        return;
      }

      if (action.kind === "decompose") {
        if (!activeDesign) {
          pushMsg({ role: "bot", text: "Create or upload a tattoo first, then I can split it into robot ink layers." });
          return;
        }
        setBusy("Splitting into robot ink layers…");
        const inksToSplit = DECOMPOSE_DEFAULT_INKS;
        const designB64 = await designPathToBase64(activeDesign.path);
        const res = await decomposeFlash(conn, { imageBase64: designB64, inkIds: inksToSplit });
        pushMsg({
          role: "bot",
          text: `Split into ${res.layer_images.length} pixel-registered ink plates for the robot arm.`,
          layers: res.layer_images,
          suggestions: ["Preview on skin"],
        });
        return;
      }

      if (action.kind === "move" && activeDesign) {
        const resolved = resolvePlacementText(action.placementText);
        if (resolved && resolved.resolution.status === "needs_choice" && resolved.resolution.candidates.length) {
          pushMsg({
            role: "bot",
            text: "Which side did you mean?",
            choices: resolved.resolution.candidates.map((c) => ({ label: c.label, candidate: c, pendingResolved: resolved })),
          });
          return;
        }
        if (resolved?.resolution.status === "resolved" && resolved.resolution.anchor) {
          const actual = resolved.resolution.actual;
          const siteEntry = actual
            ? lookupSiteSetup({ id: actual.site_id, laterality: actual.laterality, aspect: actual.aspect })
            : null;
          placeOnSite(activeDesign.id, resolved.resolution.anchor, resolved, siteEntry);
          pushMsg({
            role: "bot",
            text: `Moved to ${siteEntry?.label ?? "that spot"}.`,
            suggestions: ["Preview on skin"],
          });
          return;
        }
        pushMsg({ role: "bot", text: "I couldn't tell which body spot you meant — try naming a side like 'inner right forearm' or click directly on the 3D body." });
        return;
      }

      if (action.kind === "edit" && activeDesign) {
        setBusy("Updating your design…");
        const siteEntry = lookupSiteSetup(placement?.site);
        const cc = clearCanvasAspect(siteEntry);
        const srcB64 = await designPathToBase64(activeDesign.path);
        const res = await editFlash(conn, {
          imageBase64: srcB64,
          instruction: `${action.instruction}. Keep all unmentioned parts of the artwork, line weight and colours unchanged on a transparent background.`,
          aspectRatio: cc.aspectRatio,
          transparent: true,
        });
        const slug = action.instruction.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 28) || "edit";
        const file = base64ToPngFile(res.png_base64, `${slug}.png`);
        const newId = await importArt([file]);
        if (newId) {
          if (placement) {
            useStore.setState((s) => ({
              placements: s.placements.map((p) => (p.id === placement.id ? { ...p, design_id: newId } : p)),
            }));
          } else {
            startPlacing(newId);
          }
          pushMsg({
            role: "bot",
            text: "Updated the artwork right on the body.",
            imageUrl: `data:image/png;base64,${res.png_base64}`,
            suggestions: ["Preview on skin", "Show robot ink layers"],
          });
        }
        return;
      }

      if (action.kind !== "create") return;
      // Create new design (+ optional placement via InkLang)
      const resolved = resolvePlacementText(action.placementText);
      if (resolved && resolved.resolution.status === "needs_choice" && resolved.resolution.candidates.length) {
        pushMsg({
          role: "bot",
          text: `Got it — "${action.subject}". Which side should I put it on?`,
          choices: resolved.resolution.candidates.map((c) => ({ label: c.label, candidate: c, pendingResolved: resolved })),
          pendingSubject: action.subject,
        });
        return;
      }
      const actual = resolved?.resolution.status === "resolved" ? resolved.resolution.actual : null;
      const siteEntry = actual
        ? lookupSiteSetup({ id: actual.site_id, laterality: actual.laterality, aspect: actual.aspect })
        : null;
      await generateAndPlace(action.subject, resolved, siteEntry);
    } catch (e) {
      pushMsg({ role: "bot", text: `Something went wrong: ${e instanceof Error ? e.message : String(e)}` });
    } finally {
      setBusy(null);
    }
  };

  const sendToKiosk = async () => {
    if (!taskResult || sendingTask) return;
    setSendingTask(true);
    try {
      setToast(await sendSurfaceTaskToKiosk(kioskUrl.trim() || DEFAULT_KIOSK_URL, taskResult.task));
    } catch (error) {
      setToast(error instanceof Error ? error.message : "Could not send task to Kiosk.");
    } finally {
      setSendingTask(false);
    }
  };

  const handleUpload = async (files: File[]) => {
    if (!files.length) return;
    const id = await importArt(files);
    if (id) {
      startPlacing(id);
      setToast("Imported artwork — click the body to place it");
      pushMsg({
        role: "bot",
        text: "Imported your artwork. Click anywhere on the 3D body to place it, or tell me where to put it (e.g. 'on my inner right forearm').",
        suggestions: ["Put it on my inner right forearm", "Preview on skin"],
      });
    }
  };

  return (
    <div className="app chat-studio">
      <main className="stage" aria-label="Body">
        <div className="studio-viewport">
          <Scene studioFraming environment={showEnvironment} lighting={lighting} setupOverlay={activeRig} showQa={showQaOverlay} />
          {!body && <div className="hud" role="status">Loading body…</div>}
          {toast && <div className="messages"><div className="toast" role="status">{toast}</div></div>}
        </div>
        <SurfaceTaskHud mode={taskMode} onMode={setTaskMode} result={taskResult} preview={!placement} showQa={showQaOverlay}>
          <button type="button" className="config-min" disabled={!taskResult || sendingTask} onClick={sendToKiosk}>
            {sendingTask ? "Sending…" : "Send to Kiosk"}
          </button>
          {selected && (
            <div className="studio-pill" role="toolbar" aria-label="Placement actions">
              <button type="button" className="pill-done" onClick={() => useStore.getState().accept()} title="Keep placement (Enter)">
                ✓ Done
              </button>
              <button type="button" className="pill-cancel" onClick={() => useStore.getState().discard()} title="Cancel (Escape)">
                Cancel
              </button>
              <button type="button" className="pill-del" onClick={() => useStore.getState().remove(selected)} title="Delete tattoo">
                Delete
              </button>
            </div>
          )}
          <button
            type="button"
            className="gear-fab"
            aria-label="Open Inkmap settings"
            aria-expanded={configOpen}
            title="Settings, File & View"
            onClick={() => setConfigOpen(true)}
          >
            ⚙
          </button>
        </SurfaceTaskHud>

        {configOpen && (
          <div className="config-backdrop" onClick={() => setConfigOpen(false)}>
            <section
              className="config-sheet"
              role="dialog"
              aria-label="Inkmap configuration"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="config-head">
                <h2>Inkmap</h2>
                <button type="button" className="config-min" onClick={() => setConfigOpen(false)} title="Minimize to gear">
                  Minimize ✕
                </button>
              </div>

              <div className="config-grid">
                <div className="config-group">
                  <h3>File &amp; Export</h3>
                  <button type="button" onClick={() => { useStore.getState().newProject(); setConfigOpen(false); }}>
                    New session
                  </button>
                  <button type="button" disabled={!placements.length} onClick={() => { void exportBrief(); setConfigOpen(false); }}>
                    Export tattoo brief (JSON)
                  </button>
                  <button type="button" onClick={() => { exportMockup(); setConfigOpen(false); }}>
                    Download 3D mockup (JPEG)
                  </button>
                </div>

                <div className="config-group">
                  <h3>View &amp; Camera</h3>
                  <button type="button" onClick={() => { requestCamera("reset"); setConfigOpen(false); }}>
                    Fit whole body
                  </button>
                  <button type="button" disabled={!selected} onClick={() => { requestCamera("selection"); setConfigOpen(false); }}>
                    Focus on tattoo
                  </button>
                  <button type="button" onClick={() => setShowEnvironment((v) => !v)}>
                    Studio environment: {showEnvironment ? "On" : "Off"}
                  </button>
                  {showEnvironment && (
                    <>
                      <button type="button" onClick={() => setLighting((v) => (v === "low-key" ? "studio" : "low-key"))}>
                        Lighting: {lighting === "low-key" ? "Cinematic" : "Neutral 5600K"}
                      </button>
                      <button type="button" onClick={() => setShowQaOverlay((v) => !v)}>
                        Rig QA overlay: {showQaOverlay ? "On" : "Off"}
                      </button>
                    </>
                  )}
                </div>

                <div className="config-group wide">
                  <h3>Ink Style</h3>
                  <div className="studio-toggle">
                    <button type="button" className={!useColour ? "active" : ""} onClick={() => setUseColour(false)}>Black ink</button>
                    <button type="button" className={useColour ? "active" : ""} onClick={() => setUseColour(true)}>Full colour (all {STUDIO_INKS.length} inks)</button>
                  </div>
                  {useColour && (
                    <div className="studio-inks">
                      {STUDIO_INKS.map((ink) => {
                        const hex = inkHex(ink.id);
                        return (
                          <span key={ink.id} className="ink-chip active" title={`${ink.name} (${hex})`}>
                            <span className="ink-dot" style={{ background: hex }} />
                            {ink.id.replace(/^dynamic_/, "").replace(/_/g, " ")}
                          </span>
                        );
                      })}
                    </div>
                  )}
                </div>

                <div className="config-group wide">
                  <h3>Skin Tone</h3>
                  <SkinTonePicker />
                </div>

                <div className="config-group wide">
                  <h3>Connection &amp; API Key</h3>
                  <label className="studio-label">
                    Kiosk URL{kioskOverride ? " (set by ?kiosk=)" : ""}
                    <input type="url" value={kioskUrl} readOnly={Boolean(kioskOverride)} placeholder={DEFAULT_KIOSK_URL}
                      onKeyDown={(e) => { if (e.key !== "Escape") e.stopPropagation(); }}
                      onChange={(e) => {
                        setKioskUrl(e.target.value);
                        try { localStorage.setItem(KIOSK_URL_KEY, e.target.value); } catch { /* Session only. */ }
                      }} />
                  </label>
                  <label className="studio-label">
                    Inkgen API URL
                    <input type="url" value={baseUrl} onKeyDown={(e) => { if (e.key !== "Escape") e.stopPropagation(); }} onChange={(e) => setBaseUrl(e.target.value)} />
                  </label>
                  <label className="studio-label">
                    Gemini API key (optional, memory-only)
                    <input type="password" value={apiKey} autoComplete="off" placeholder="Blank uses local .env"
                      onKeyDown={(e) => { if (e.key !== "Escape") e.stopPropagation(); }} onChange={(e) => setApiKey(e.target.value)} />
                  </label>
                  {apiKey && <button type="button" className="link" onClick={() => setApiKey("")}>Clear key</button>}
                </div>
              </div>
            </section>
          </div>
        )}
      </main>

      <aside className="chat-panel" aria-label="Tattoo studio chat">
          <div className="chat-feed">
            {messages.map((m) => (
              <div key={m.id} className={`chat-bubble ${m.role}`}>
                <p>{m.text}</p>
                {m.imageUrl && <img className="chat-img" src={m.imageUrl} alt="" />}
                {m.imageCaption && <span className="chat-caption">{m.imageCaption}</span>}
                {m.layers && (
                  <div className="studio-layers">
                    {m.layers.map((l, idx) => (
                      <figure key={`${l.ink_id}-${idx}`} className="studio-layer-card">
                        <img src={`data:image/png;base64,${l.png_base64}`} alt={l.ink_id} />
                        <figcaption>{l.ink_id.replace(/^dynamic_/, "")}</figcaption>
                      </figure>
                    ))}
                  </div>
                )}
                {m.choices && (
                  <div className="chat-pills">
                    {m.choices.map((c) => (
                      <button key={c.label} type="button" disabled={Boolean(busy)} onClick={() => void handleChoice(m, c.candidate, c.pendingResolved)}>
                        {c.label}
                      </button>
                    ))}
                  </div>
                )}
                {m.poseChoices && (
                  <div className="chat-pills">
                    {m.poseChoices.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        disabled={Boolean(busy)}
                        aria-pressed={poseId === p.id}
                        title={`${p.id} (${p.supportId})${p.primarySites.length ? ` — ${p.primarySites.slice(0, 3).join(", ")}` : ""}`}
                        onClick={() => handlePickPose(p)}
                      >
                        {poseId === p.id ? `✓ ${p.label}` : p.label}
                      </button>
                    ))}
                  </div>
                )}
                {m.suggestions && (
                  <div className="chat-pills subtle">
                    {m.suggestions.map((s) => (
                      <button key={s} type="button" disabled={Boolean(busy)} onClick={() => void handleSend(s)}>{s}</button>
                    ))}
                  </div>
                )}
              </div>
            ))}
            {messages.length === 1 && !busy && (
              <div className="chat-starters">
                {STARTERS.map((s) => (
                  <button key={s} type="button" onClick={() => void handleSend(s)}>{s}</button>
                ))}
              </div>
            )}
            {busy && <div className="chat-bubble bot busy">{busy}</div>}
            <div ref={endRef} />
          </div>

          <form className="chat-composer" onSubmit={(e) => { e.preventDefault(); void handleSend(); }}>
            <label className="chat-upload" title="Upload your own PNG or JPEG">
              +
              <input type="file" accept="image/png,image/jpeg,.png,.jpg,.jpeg" onChange={(e) => { const f = [...(e.target.files ?? [])]; e.target.value = ""; void handleUpload(f); }} />
            </label>
            <input
              type="text"
              placeholder="Describe a tattoo, a pose, or where to put it…"
              value={input}
              disabled={Boolean(busy)}
              onKeyDown={(e) => { if (e.key !== "Escape") e.stopPropagation(); }}
              onChange={(e) => setInput(e.target.value)}
            />
            <button type="submit" disabled={Boolean(busy) || !input.trim()}>Send</button>
        </form>
      </aside>
    </div>
  );
}

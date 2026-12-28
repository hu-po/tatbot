import { lazy, Suspense, useEffect, useState } from "react";
import { Scene } from "./components/Scene.tsx";
import { ShowcaseHud, ShowcasePanel } from "./components/Showcase.tsx";
import { ChatStudio } from "./components/ChatStudio.tsx";
import { useStore } from "./store.ts";
import { COLLECTION_SCHEMA, loadStockArt, type StockArt } from "./core/design-assets.ts";
import { startProjectSession } from "./project-session.ts";

const PoseReplay = lazy(async () => ({ default: (await import("./components/PoseReplay.tsx")).PoseReplay }));

export function App() {
  const params = new URLSearchParams(window.location.search);
  const showcase = params.get("showcase") === "1";
  const [replay, setReplay] = useState(() => params.get("replay") === "1");
  const setDesigns = useStore((s) => s.setDesigns);
  const setError = useStore((s) => s.setError);
  const error = useStore((s) => s.error);
  const toast = useStore((s) => s.toast);
  const setToast = useStore((s) => s.setToast);
  const cancelPlacing = useStore((s) => s.cancelPlacing);
  const accept = useStore((s) => s.accept);

  useEffect(() => { if (!showcase) return startProjectSession(); }, [showcase]);

  useEffect(() => {
    document.title = showcase ? "Tatbot — procedural body showcase" : "Inkmap — tattoo studio";
  }, [showcase]);

  useEffect(() => {
    const controller = new AbortController();
    fetch("designs/manifest.json")
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`designs/manifest.json: HTTP ${r.status}`))))
      .then((m: { schema: string; designs: StockArt[] }) => {
        if (m.schema !== COLLECTION_SCHEMA) throw new Error(`designs/manifest.json: expected ${COLLECTION_SCHEMA}`);
        return Promise.all(m.designs.map((entry) => loadStockArt(entry, controller.signal)));
      })
      .then((designs) => { if (!controller.signal.aborted) setDesigns(designs); })
      .catch((e: Error) => { if (!controller.signal.aborted) setError(e.message); });
    return () => controller.abort();
  }, [setDesigns, setError]);

  useEffect(() => {
    if (showcase || replay) return;
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)) return;
      if (e.key === "Escape") { cancelPlacing(); return; }
      const store = useStore.getState();
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) store.redo(); else store.undo();
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "Enter") {
        if (t?.tagName === "BUTTON" || t?.tagName === "A" || t?.tagName === "SUMMARY" || t?.tagName === "LABEL") return;
        accept();
        e.preventDefault();
        return;
      }
      if (e.key === "Delete" || e.key === "Backspace") {
        if (store.selected) store.remove(store.selected);
        e.preventDefault();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [showcase, replay, cancelPlacing, accept]);

  useEffect(() => {
    if (!toast) return;
    const id = window.setTimeout(() => setToast(null), 2200);
    return () => window.clearTimeout(id);
  }, [toast, setToast]);

  if (replay) return <Suspense fallback={null}><PoseReplay close={() => setReplay(false)} /></Suspense>;

  if (showcase) {
    return (
      <div className="app showcase">
        <aside className="sidebar" aria-label="Editor controls"><ShowcasePanel />{error && <p className="error">{error}</p>}</aside>
        <main className="viewport"><Scene /><ShowcaseHud />{toast && <div className="toast" role="status">{toast}</div>}</main>
      </div>
    );
  }

  return <ChatStudio />;
}

import { useEffect, useRef, useState } from "react";
import { TopBar } from "./components/TopBar.tsx";
import { Viewport3D } from "./components/Viewport3D.tsx";
import { TerminalChat } from "./components/TerminalChat.tsx";
import { ApprovalModal } from "./components/ApprovalModal.tsx";
import { ImageLightbox } from "./components/ImageLightbox.tsx";
import { connectSceneStream, fetchApprovals, fetchState } from "./core/api.ts";
import { formatStamp, useKioskStore } from "./store.ts";

export function App() {
  const setStreamConnected = useKioskStore((s) => s.setStreamConnected);
  const setPlan = useKioskStore((s) => s.setPlan);
  const setFrame = useKioskStore((s) => s.setFrame);
  const setLive = useKioskStore((s) => s.setLive);
  const setApprovals = useKioskStore((s) => s.setApprovals);
  const addChat = useKioskStore((s) => s.addChat);

  // Default portrait layout: top ~66% 3D viewport, bottom ~34% terminal chat (draggable).
  const [chatPct, setChatPct] = useState(34);
  const shellRef = useRef<HTMLDivElement>(null);
  const draggingRef = useRef(false);

  useEffect(() => {
    const closeStream = connectSceneStream({
      onPlan: setPlan,
      onFrame: setFrame,
      onStatus: setStreamConnected,
    });

    let alive = true;
    const pollState = async () => {
      try {
        const data = await fetchState();
        if (!alive) return;
        setLive(data.live ?? null, data.model);
        if (data.pending_approvals) setApprovals(data.pending_approvals);
        for (const evt of data.events ?? []) {
          addChat({
            id: `evt-${evt.seq}-${Date.now()}`,
            role: "notice",
            text: evt.message,
            tools: [],
            timestamp: formatStamp(),
          });
        }
      } catch {
        if (alive) setLive(null);
      }
    };

    const pollApprovals = async () => {
      try {
        const items = await fetchApprovals();
        if (alive) setApprovals(items);
      } catch {
        // Ignore transient offline polls.
      }
    };

    void pollState();
    const stateTimer = window.setInterval(() => void pollState(), 4000);
    const approvalTimer = window.setInterval(() => void pollApprovals(), 400);

    return () => {
      alive = false;
      closeStream();
      window.clearInterval(stateTimer);
      window.clearInterval(approvalTimer);
    };
  }, [setPlan, setFrame, setStreamConnected, setLive, setApprovals, addChat]);

  const onSplitPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const onSplitPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current || !shellRef.current) return;
    const rect = shellRef.current.getBoundingClientRect();
    const fromBottom = rect.bottom - e.clientY;
    const pct = Math.max(22, Math.min(56, (fromBottom / rect.height) * 100));
    setChatPct(pct);
  };

  const onSplitPointerUp = () => {
    draggingRef.current = false;
  };

  return (
    <div className="kiosk-shell" ref={shellRef}>
      <TopBar />
      <div className="split-body" style={{ gridTemplateRows: `${100 - chatPct}fr 10px ${chatPct}fr` }}>
        <Viewport3D />
        <div
          className="split-handle"
          role="separator"
          aria-orientation="horizontal"
          aria-label="Resize 3D view and terminal chat"
          onPointerDown={onSplitPointerDown}
          onPointerMove={onSplitPointerMove}
          onPointerUp={onSplitPointerUp}
          onPointerCancel={onSplitPointerUp}
        >
          <span className="split-grip" />
        </div>
        <TerminalChat />
      </div>
      <ApprovalModal />
      <ImageLightbox />
    </div>
  );
}

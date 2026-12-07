import { useState } from "react";
import { stopNow } from "../core/api.ts";
import { formatStamp, useKioskStore } from "../store.ts";

function formatPhase(phase: string): string {
  switch (phase) {
    case "DRAW":
      return "CONTACT";
    case "DEPTH_HOLD":
      return "HOLD";
    case "PAUSED":
      return "PAUSED";
    case "TRAVEL":
    case "APPROACH":
    case "RETRACT":
      return "TRANSIT";
    case "DIP":
      return "SERVICE";
    default:
      return phase;
  }
}

export function TopBar() {
  const streamConnected = useKioskStore((s) => s.streamConnected);
  const live = useKioskStore((s) => s.live);
  const frame = useKioskStore((s) => s.frame);
  const addChat = useKioskStore((s) => s.addChat);
  const [stopping, setStopping] = useState(false);

  const arm = live?.arm;
  const draw = live?.active_draw;
  const runActive =
    draw?.status === "running" ||
    draw?.status === "held" ||
    (frame !== null && frame.phase !== "IDLE" && frame.source === "mock");
  const needsLand = Boolean(arm && !arm.landed && !runActive);
  const blockers = arm?.blockers ?? [];

  const handleStopOrLand = async () => {
    setStopping(true);
    try {
      const res = await stopNow();
      addChat({
        id: `stop-${Date.now()}`,
        role: "notice",
        text: `operator ${runActive ? "stop" : "land"}: ${res.message || res.status || res.error || "sent"}`,
        tools: [],
        timestamp: formatStamp(),
      });
    } catch (err) {
      addChat({
        id: `stop-err-${Date.now()}`,
        role: "error",
        text: `stop failed: ${String(err)}`,
        tools: [],
        timestamp: formatStamp(),
      });
    } finally {
      setStopping(false);
    }
  };

  let primaryBadge: { text: string; tone: string };
  if (!live) {
    primaryBadge = { text: "OFFLINE", tone: "err" };
  } else if (!arm?.estop_ok) {
    primaryBadge = { text: "E-STOP", tone: "err" };
  } else if (arm?.latched) {
    primaryBadge = { text: "LATCHED", tone: "err" };
  } else if (live.rig_asleep) {
    primaryBadge = { text: "ASLEEP", tone: "warn" };
  } else if (!arm?.ready_to_draw) {
    primaryBadge = { text: "BLOCKED", tone: "warn" };
  } else {
    primaryBadge = { text: "READY", tone: "ok" };
  }

  return (
    <>
      <header className="topbar">
        <div className="topbar-left">
          <span
            className={`live-dot ${streamConnected ? "online" : "offline"}`}
            title={streamConnected ? "Telemetry live" : "Reconnecting"}
          />
          <span className="brand">TATBOT</span>
        </div>

        <div className="topbar-pills">
          <span className={`pill ${primaryBadge.tone}`}>{primaryBadge.text}</span>
          {frame && frame.phase !== "IDLE" && (
            <span
              className={`pill ${frame.phase === "PAUSED" || frame.phase === "DEPTH_HOLD" ? "warn" : "cyan"}`}
            >
              {formatPhase(frame.phase)}
            </span>
          )}
        </div>

        <div className="topbar-right">
          {(runActive || needsLand) && (
            <button
              type="button"
              className={`stop-btn ${runActive ? "danger" : "land"}`}
              disabled={stopping}
              onClick={() => void handleStopOrLand()}
            >
              {stopping ? "…" : runActive ? "STOP" : "LAND"}
            </button>
          )}
        </div>
      </header>

      {live && !live.reachable && (
        <div className="blockers-bar err">
          hardware unreachable: {live.unreachable_reason || "ros node offline"}
        </div>
      )}
      {live?.reachable && blockers.length > 0 && (
        <div className="blockers-bar">
          {blockers.join(" · ")}
        </div>
      )}
    </>
  );
}

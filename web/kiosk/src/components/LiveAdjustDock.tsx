import { useCallback, useEffect, useRef, useState } from "react";
import { sendDrawingKey } from "../core/api.ts";
import { useKioskStore } from "../store.ts";
import type { DrawingKey } from "../types.ts";

const HOLD_MS = 650;

interface HoldButtonProps {
  label: string;
  sublabel: string;
  disabled: boolean;
  highlight?: boolean;
  onConfirm: () => void;
}

function HoldButton({ label, sublabel, disabled, highlight, onConfirm }: HoldButtonProps) {
  const [progress, setProgress] = useState(0);
  const rafRef = useRef<number | null>(null);
  const startRef = useRef<number>(0);
  const firedRef = useRef<boolean>(false);

  const cancel = useCallback(() => {
    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    setProgress(0);
  }, []);

  useEffect(() => cancel, [cancel]);

  const startHold = () => {
    if (disabled) return;
    firedRef.current = false;
    startRef.current = performance.now();
    const tick = (now: number) => {
      const pct = Math.min(1, (now - startRef.current) / HOLD_MS);
      setProgress(pct);
      if (pct >= 1 && !firedRef.current) {
        firedRef.current = true;
        rafRef.current = null;
        setProgress(0);
        onConfirm();
        return;
      }
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
  };

  return (
    <button
      type="button"
      className={`adj-btn hold-btn ${highlight ? "highlight" : ""}`}
      disabled={disabled}
      onPointerDown={startHold}
      onPointerUp={cancel}
      onPointerLeave={cancel}
      onPointerCancel={cancel}
      onContextMenu={(e) => e.preventDefault()}
    >
      <span className="hold-fill" style={{ width: `${Math.round(progress * 100)}%` }} />
      <span className="adj-label">{label}</span>
      <span className="adj-sub">{progress > 0 ? "hold…" : sublabel}</span>
    </button>
  );
}

export function LiveAdjustDock() {
  const frame = useKioskStore((s) => s.frame);
  const keyToast = useKioskStore((s) => s.keyToast);
  const setKeyToast = useKioskStore((s) => s.setKeyToast);
  const toastTimer = useRef<number | null>(null);

  const triggerKey = useCallback(
    async (key: DrawingKey) => {
      try {
        const res = await sendDrawingKey(key);
        const msg = res.message || (res.ok ? `${key} sent` : `${key} refused`);
        setKeyToast(msg);
      } catch (err) {
        setKeyToast(`command failed: ${String(err)}`);
      }
      if (toastTimer.current !== null) window.clearTimeout(toastTimer.current);
      toastTimer.current = window.setTimeout(() => setKeyToast(null), 2200);
    },
    [setKeyToast],
  );

  useEffect(() => {
    return () => {
      if (toastTimer.current !== null) window.clearTimeout(toastTimer.current);
    };
  }, []);

  const trim = frame?.trim;
  const ctrl = frame?.controls;
  const active = Boolean(ctrl?.active);
  const trimMm = trim ? trim.m * 1000 : 0;
  const usedMm = trim ? trim.used_m * 1000 : 0;
  const limitMm = trim ? trim.limit_m * 1000 : 4.0;
  const gaugePct = Math.max(0, Math.min(100, ((trimMm + limitMm) / (2 * limitMm)) * 100));
  const isHold = Boolean(trim?.hold);
  const sample = trim?.sample;

  const statusText = !active
    ? "IDLE · LOCKED"
    : isHold && sample
      ? `HOLD ${sample[0]}/${sample[1]} · ${trimMm >= 0 ? "+" : ""}${trimMm.toFixed(2)} mm`
      : trim?.held
        ? `Z ${trimMm >= 0 ? "+" : ""}${trimMm.toFixed(2)} · CLAMPED ${usedMm.toFixed(2)} mm`
        : `Z OFFSET ${trimMm >= 0 ? "+" : ""}${trimMm.toFixed(2)} mm`;

  return (
    <div className={`adjust-dock ${active ? "active" : "locked"}`}>
      <div className="adjust-header">
        <div className="trim-readout">
          <span className={`trim-pill ${!active ? "off" : trim?.held || isHold ? "warn" : "ok"}`}>
            {statusText}
          </span>
          {keyToast && <span className="key-toast">{keyToast}</span>}
        </div>
        <div className="trim-gauge" aria-hidden="true">
          <span className="trim-center" />
          <span className={`trim-marker ${trim?.held ? "warn" : ""}`} style={{ left: `${gaugePct}%` }} />
        </div>
      </div>

      <div className="adjust-buttons">
        <button
          type="button"
          className="adj-btn"
          disabled={!ctrl?.can_trim}
          onClick={() => void triggerKey("up")}
        >
          <span className="adj-label">▲ Up</span>
          <span className="adj-sub">+0.25 mm</span>
        </button>

        <button
          type="button"
          className="adj-btn"
          disabled={!ctrl?.can_trim}
          onClick={() => void triggerKey("down")}
        >
          <span className="adj-label">▼ Down</span>
          <span className="adj-sub">−0.25 mm</span>
        </button>

        <HoldButton
          label="Zero Z"
          sublabel="hold"
          disabled={!ctrl?.can_reset}
          onConfirm={() => void triggerKey("reset")}
        />

        {isHold && sample ? (
          <button
            type="button"
            className="adj-btn highlight"
            disabled={!ctrl?.can_dip}
            onClick={() => void triggerKey("dip")}
          >
            <span className="adj-label">Take {sample[0]}/{sample[1]}</span>
            <span className="adj-sub">confirm</span>
          </button>
        ) : (
          <HoldButton
            label="Continue"
            sublabel="hold"
            disabled={!ctrl?.can_continue}
            highlight={Boolean(ctrl?.can_continue)}
            onConfirm={() => void triggerKey("enter")}
          />
        )}
      </div>
    </div>
  );
}

import type { DrawingKey, LiveState, PendingApproval, SceneFrame, ScenePlan, SimMode } from "../types.ts";

export interface StateResponse {
  live?: LiveState;
  events?: { seq: number; kind: string; message: string }[];
  pending_approvals?: PendingApproval[];
  model?: string;
  error?: string;
}

export interface ChatStreamEvent {
  type: "tool_start" | "tool_done" | "reply" | "error";
  tool?: string;
  arguments?: Record<string, unknown>;
  ok?: boolean;
  status?: string;
  reply?: string;
  tool_calls?: { tool: string; ok: boolean; status?: string; snapshot_url?: string | null }[];
  preview_design?: string | null;
  snapshot_url?: string | null;
  live?: LiveState;
  error?: string;
}

export async function fetchState(): Promise<StateResponse> {
  const res = await fetch("/api/state");
  return (await res.json()) as StateResponse;
}

export async function fetchApprovals(): Promise<PendingApproval[]> {
  const res = await fetch("/api/approvals");
  const data = (await res.json()) as { pending?: PendingApproval[] };
  return data.pending ?? [];
}

export async function decideApproval(id: string, approve: boolean): Promise<boolean> {
  const res = await fetch(`/api/approvals/${encodeURIComponent(id)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ approve }),
  });
  return res.ok;
}

export async function sendDrawingKey(key: DrawingKey): Promise<{ ok: boolean; message?: string; trim_mm?: number }> {
  const res = await fetch("/api/key", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ key }),
  });
  return (await res.json()) as { ok: boolean; message?: string; trim_mm?: number };
}

export async function setSceneSite(siteId: string): Promise<void> {
  await fetch("/api/scene/site", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ site_id: siteId }),
  });
}

export async function setDemoScene(patch: { site_id?: string; sim_mode?: SimMode }): Promise<void> {
  await fetch("/api/scene/demo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
}

export async function stopNow(): Promise<{ ok?: boolean; status?: string; message?: string; error?: string }> {
  const res = await fetch("/api/stop", { method: "POST" });
  return (await res.json()) as { ok?: boolean; status?: string; message?: string; error?: string };
}

export async function resetChat(): Promise<void> {
  await fetch("/api/reset", { method: "POST" });
}

export async function streamChat(message: string, onEvent: (ev: ChatStreamEvent) => void): Promise<void> {
  const res = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message }),
  });
  if (!res.ok || !res.body) {
    const errBody = await res.text().catch(() => `HTTP ${res.status}`);
    onEvent({ type: "error", error: errBody || `HTTP ${res.status}` });
    return;
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let nl = buf.indexOf("\n");
    while (nl !== -1) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (line) {
        try {
          onEvent(JSON.parse(line) as ChatStreamEvent);
        } catch {
          // Ignore partial or malformed lines.
        }
      }
      nl = buf.indexOf("\n");
    }
  }
  const tail = buf.trim();
  if (tail) {
    try {
      onEvent(JSON.parse(tail) as ChatStreamEvent);
    } catch {
      // Ignore trailing fragment.
    }
  }
}

export function connectSceneStream(handlers: {
  onPlan: (plan: ScenePlan) => void;
  onFrame: (frame: SceneFrame) => void;
  onStatus: (connected: boolean) => void;
}): () => void {
  const es = new EventSource("/api/scene/stream");
  es.onopen = () => handlers.onStatus(true);
  es.onerror = () => handlers.onStatus(false);
  es.addEventListener("plan", (ev) => {
    try {
      handlers.onPlan(JSON.parse((ev as MessageEvent).data) as ScenePlan);
      handlers.onStatus(true);
    } catch {
      // Skip malformed event.
    }
  });
  es.addEventListener("frame", (ev) => {
    try {
      handlers.onFrame(JSON.parse((ev as MessageEvent).data) as SceneFrame);
      handlers.onStatus(true);
    } catch {
      // Skip malformed event.
    }
  });
  return () => es.close();
}

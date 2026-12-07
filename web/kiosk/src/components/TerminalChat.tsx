import { useEffect, useRef, useState, type FormEvent } from "react";
import { resetChat, streamChat } from "../core/api.ts";
import { formatStamp, useKioskStore } from "../store.ts";

const QUICK_COMMANDS = [
  { label: "status", prompt: "Is everything working?" },
  { label: "camera", prompt: "Take an overhead camera snapshot." },
  { label: "stop / land", prompt: "Stop and land the arm." },
];

export function TerminalChat() {
  const chat = useKioskStore((s) => s.chat);
  const chatBusy = useKioskStore((s) => s.chatBusy);
  const model = useKioskStore((s) => s.model);
  const live = useKioskStore((s) => s.live);
  const addChat = useKioskStore((s) => s.addChat);
  const updateChat = useKioskStore((s) => s.updateChat);
  const clearChat = useKioskStore((s) => s.clearChat);
  const setChatBusy = useKioskStore((s) => s.setChatBusy);
  const setLive = useKioskStore((s) => s.setLive);
  const setLightboxUrl = useKioskStore((s) => s.setLightboxUrl);

  const [input, setInput] = useState("");
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [chat]);

  const submitPrompt = async (raw: string) => {
    const text = raw.trim();
    if (!text || chatBusy) return;
    setInput("");
    setChatBusy(true);

    const ts = formatStamp();
    addChat({ id: `u-${Date.now()}`, role: "user", text, tools: [], timestamp: ts });

    const botId = `b-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    addChat({ id: botId, role: "bot", text: "", pending: true, tools: [], timestamp: ts });

    try {
      await streamChat(text, (ev) => {
        if (ev.type === "tool_start" && ev.tool) {
          updateChat(botId, (entry) => ({
            ...entry,
            tools: [...entry.tools, { tool: ev.tool!, arguments: ev.arguments, pending: true }],
          }));
        } else if (ev.type === "tool_done" && ev.tool) {
          updateChat(botId, (entry) => {
            let idx = -1;
            for (let i = entry.tools.length - 1; i >= 0; i--) {
              if (entry.tools[i].tool === ev.tool && entry.tools[i].pending) {
                idx = i;
                break;
              }
            }
            const nextTools = [...entry.tools];
            const doneItem = {
              tool: ev.tool!,
              ok: ev.ok,
              status: ev.status,
              pending: false,
              snapshot_url: ev.snapshot_url,
            };
            if (idx >= 0) nextTools[idx] = { ...nextTools[idx], ...doneItem };
            else nextTools.push(doneItem);
            return { ...entry, tools: nextTools };
          });
        } else if (ev.type === "reply") {
          updateChat(botId, (entry) => ({
            ...entry,
            pending: false,
            text: ev.reply || "(no reply)",
            previewDesign: ev.preview_design,
            snapshotUrl: ev.snapshot_url,
          }));
          if (ev.live) setLive(ev.live);
        } else if (ev.type === "error") {
          updateChat(botId, (entry) => ({
            ...entry,
            role: "error",
            pending: false,
            text: `error: ${ev.error || "request failed"}`,
          }));
        }
      });
    } catch (err) {
      updateChat(botId, (entry) => ({
        ...entry,
        role: "error",
        pending: false,
        text: `request failed: ${String(err)}`,
      }));
    } finally {
      setChatBusy(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void submitPrompt(input);
  };

  const handleReset = async () => {
    await resetChat();
    clearChat();
  };

  return (
    <section className="terminal-section" aria-label="Agent terminal">
      <div className="term-header">
        <div className="term-title">
          <span className="term-prompt-sig">tatbot@station</span>
          <span className="term-dim">:~</span>
          <span className="term-meta">
            {live ? `${live.backend}/${live.profile}` : "connecting"}
            {model ? ` · ${model}` : ""}
          </span>
        </div>
        <button type="button" className="term-clear-btn" onClick={() => void handleReset()}>
          clear
        </button>
      </div>

      <div className="term-log" ref={scrollRef}>
        {chat.map((entry) => {
          const previewUrl = entry.previewDesign ? `/api/preview/${encodeURIComponent(entry.previewDesign)}` : null;
          return (
            <div key={entry.id} className={`term-entry role-${entry.role}`}>
              {entry.role === "user" && (
                <div className="term-user-line">
                  <span className="term-ts">{entry.timestamp}</span>
                  <span className="term-caret">›</span>
                  <span className="term-user-text">{entry.text}</span>
                </div>
              )}

              {entry.role === "notice" && (
                <div className="term-notice-line">
                  <span className="term-ts">{entry.timestamp}</span>
                  <span className="term-notice-tag">[robot]</span>
                  <span>{entry.text}</span>
                </div>
              )}

              {entry.role === "error" && (
                <div className="term-error-line">
                  <span className="term-ts">{entry.timestamp}</span>
                  <span>{entry.text}</span>
                </div>
              )}

              {entry.role === "bot" && (
                <div className="term-bot-block">
                  {entry.tools.length > 0 && (
                    <div className="term-tools">
                      {entry.tools.map((tc, i) => (
                        <div key={`${tc.tool}-${i}`} className="term-tool-line">
                          <span className="term-branch">{i === entry.tools.length - 1 ? "└─" : "├─"}</span>
                          <span className="term-tool-name">{tc.tool}</span>
                          {tc.arguments && Object.keys(tc.arguments).length > 0 && (
                            <span className="term-tool-args">({formatArgs(tc.arguments)})</span>
                          )}
                          <span className={`term-tool-status ${tc.pending ? "busy" : tc.ok ? "ok" : "err"}`}>
                            {tc.pending ? "···" : tc.ok ? "✓ ok" : `✗ ${tc.status || "err"}`}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  {entry.pending && !entry.text && (
                    <div className="term-thinking">
                      <span className="cursor-blink">▋</span> thinking…
                    </div>
                  )}

                  {entry.text && <div className="term-bot-text">{entry.text}</div>}

                  {(previewUrl || entry.snapshotUrl) && (
                    <div className="term-media">
                      {previewUrl && (
                        <button type="button" className="thumb-btn" onClick={() => setLightboxUrl(previewUrl)}>
                          <img src={previewUrl} alt={entry.previewDesign || "design preview"} />
                          <span>design preview</span>
                        </button>
                      )}
                      {entry.snapshotUrl && (
                        <button type="button" className="thumb-btn" onClick={() => setLightboxUrl(entry.snapshotUrl!)}>
                          <img src={entry.snapshotUrl} alt="camera snapshot" />
                          <span>camera snapshot</span>
                        </button>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div className="term-chips">
        {QUICK_COMMANDS.map((cmd) => (
          <button
            key={cmd.label}
            type="button"
            className="term-chip"
            disabled={chatBusy}
            onClick={() => void submitPrompt(cmd.prompt)}
          >
            {cmd.label}
          </button>
        ))}
      </div>

      <form className="term-form" onSubmit={handleSubmit}>
        <span className="term-input-caret">›</span>
        <input
          type="text"
          className="term-input"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="command or ask agent…"
          autoComplete="off"
        />
        <button type="submit" className="term-send" disabled={chatBusy || !input.trim()}>
          {chatBusy ? "…" : "SEND"}
        </button>
      </form>
    </section>
  );
}

function formatArgs(args: Record<string, unknown>): string {
  return Object.entries(args)
    .filter(([, v]) => v !== null && v !== undefined && v !== false)
    .map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`)
    .join(", ");
}

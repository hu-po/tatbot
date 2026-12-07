import { useState } from "react";
import { decideApproval } from "../core/api.ts";
import { useKioskStore } from "../store.ts";

export function ApprovalModal() {
  const pending = useKioskStore((s) => s.pendingApprovals);
  const setApprovals = useKioskStore((s) => s.setApprovals);
  const [busy, setBusy] = useState(false);

  if (!pending.length) return null;
  const item = pending[0];

  const handleDecision = async (approve: boolean) => {
    setBusy(true);
    try {
      await decideApproval(item.id, approve);
      setApprovals(pending.slice(1));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="approval-title">
      <div className="modal-card">
        <div className="modal-kicker">SAFETY INTERLOCK · MCP APPROVAL</div>
        <h2 id="approval-title">Operator Confirmation Required</h2>
        {item.client && <div className="modal-client">Requested by: {item.client}</div>}
        <div className="modal-message">{item.message}</div>
        <div className="modal-actions">
          <button
            type="button"
            className="btn-deny"
            disabled={busy}
            onClick={() => void handleDecision(false)}
          >
            DENY
          </button>
          <button
            type="button"
            className="btn-allow"
            disabled={busy}
            onClick={() => void handleDecision(true)}
          >
            ALLOW
          </button>
        </div>
      </div>
    </div>
  );
}

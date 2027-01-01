"""Inspect a simulator GPU lease without running a capability."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tatbot_cli import EXIT_BUSY, EXIT_HW_UNREACHABLE, EXIT_USAGE


def _lease_check(mib: int) -> tuple[int | None, str | None, str]:
    """(exit code, why) when no slot can be granted now, else (None, None); and a
    one-line note on the lease. Read-only: `gpu_lease.py hold` takes the slot,
    and decides whenever the lease cannot be read here."""
    import gpu_lease

    try:
        gpu = gpu_lease.node_gpu()
        if gpu is None:
            return None, None, "gpu lease: none on this node (no gpu record), so no slot is taken"
        state = gpu_lease.status(gpu)
    except gpu_lease.MemoryUnreadableError as exc:
        why = f"host GPU unavailable: {exc}"
        return EXIT_HW_UNREACHABLE, why, f"gpu lease: {why}"
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return None, None, f"gpu lease: unreadable here ({exc}); gpu_lease.py hold decides"
    note = (f"gpu lease: {state['free_slots']}/{gpu['slots']} slots free, {len(state['queued'])} queued, "
            f"{state['grantable_mib']} MiB grantable; this run asks {mib} MiB")
    budget = state["memory"]["total_mib"] - gpu["reserve_mib"]
    if mib > budget:
        return EXIT_USAGE, f"{mib} MiB can never be granted here: the lease hands out at most {budget} MiB", note
    if state["free_slots"] <= len(state["queued"]):
        held = ", ".join(f"pid {h.get('pid')} {h.get('purpose') or '?'}" for h in state["held"])
        return EXIT_BUSY, f"GPU lease busy: {gpu['slots'] - state['free_slots']}/{gpu['slots']} slots held ({held})", note
    why = gpu_lease.refusal(gpu, mib, state["memory"], state["granted_mib"])
    return (EXIT_BUSY if why else None), (f"GPU lease busy: {why}" if why else None), note


if __name__ == "__main__":
    print(json.dumps(_lease_check(int(sys.argv[1]))))

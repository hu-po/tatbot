#!/usr/bin/env python3
"""Hold the tattoo machine's switch on with no session running, so its supply can be read under the pen's load.

    machine_hold.py --addr <the switch's address> --seconds 40

`tatbot ros supply bench` runs it on the ros node, in the stack's environment, while the stack is down. The switch
takes commands from that node alone, and a running session sends it `off` every period: two senders would chatter
the relay. The switch is the session's own (tatbot_session.machine.PiSwitch), so the Pi's rules hold unchanged: the
machine runs only while these commands keep coming and the e-stop reads released.

It prints `powered` once the switch reports the machine running, holds until its stdin closes or --seconds pass,
asks off and prints `off`. A machine that does not start, or stops while held, is exit 3 with the switch's reason.
"""
from __future__ import annotations

import argparse
import select
import sys
import time

EXIT_REFUSED = 3
POLL_S = 0.1
STALE_S = 0.5       # a switch silent this long is no longer known to be running the machine


def hold(switch, *, confirm_s: float, seconds: float, closed=None, clock=time.monotonic, say=print) -> int:
    """Run the machine through `switch` until `closed()` or `seconds` pass; the exit code."""
    closed = closed or stdin_closed
    try:
        if not switch.wait(True, confirm_s):
            say(f"refused: {switch.why_off()}")
            return EXIT_REFUSED
        say("powered")
        deadline = clock() + seconds
        while clock() < deadline and not closed():
            answer = switch.answer
            if answer is None or not answer.powered or clock() - answer.at > STALE_S:
                say(f"stopped: {switch.why_off()}")
                return EXIT_REFUSED
        return 0
    finally:
        switch.close()
        say("off")


def stdin_closed() -> bool:
    """Whether the caller has let go, waiting one poll for it."""
    if not select.select([sys.stdin], [], [], POLL_S)[0]:
        return False
    return not sys.stdin.readline()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--addr", required=True, help="the machine switch's address")
    p.add_argument("--port", type=int, default=7642)
    p.add_argument("--period", type=float, default=0.02, help="seconds between commands (stack.yaml machine.period_s)")
    p.add_argument("--confirm", type=float, default=2.0, help="seconds the machine has to report running")
    p.add_argument("--seconds", type=float, required=True, help="the longest it is held")
    args = p.parse_args(argv)
    from tatbot_session.machine import PiSwitch

    return hold(PiSwitch(args.addr, args.port, args.period), confirm_s=args.confirm, seconds=args.seconds,
                say=lambda text: print(text, flush=True))


if __name__ == "__main__":
    sys.exit(main())

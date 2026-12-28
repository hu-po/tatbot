"""How the stack's Python nodes end.

A stop reaches each node twice: systemd signals every process of the unit, and the launch forwards its own SIGINT.
The second one used to land inside the first one's cleanup and cut it short.
"""
from __future__ import annotations

import contextlib
import signal
import threading
import traceback
from collections.abc import Callable


def run_until_stopped(spin: Callable[[], None], *closers: Callable[[], None]) -> None:
    """Run `spin` until a stop signal, then every closer in order and rclpy's shutdown.

    SIGINT is ignored during the cleanup. SIGTERM, which the launch sends 5 s later, ends a cleanup that hangs: rclpy's
    own handler would only shut the context down again. A closer that fails is reported and the others still run; an
    error out of `spin` is raised after them."""
    import rclpy
    from rclpy.executors import ExternalShutdownException

    try:
        spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():                         # else a callback was publishing when the signal closed its context
            raise
    finally:
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
        for close in closers:
            try:
                close()
            except Exception:
                traceback.print_exc()
        with contextlib.suppress(Exception):   # the signal has already shut the context down: rcl says so by raising
            rclpy.try_shutdown()

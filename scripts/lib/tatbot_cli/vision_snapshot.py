"""Shared options for passive vision snapshots and their CLI previews."""

import argparse
import math


def _timeout(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds):
        raise argparse.ArgumentTypeError("capture wait must be finite")
    return max(0.5, min(15.0, seconds))


def add_arguments(p):
    from tatbot_cli.contracts import install
    install(p, "vision snapshot")

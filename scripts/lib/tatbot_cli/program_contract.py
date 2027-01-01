"""Stream the shared drawing contract to the native client, and validate local hover programs.

No ROS imports, files or equipment.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python/tatbot_contracts/src"))
from tatbot_contracts import ros_program as program
from tatbot_contracts.canonical import parse_json

TRANSFORMS = {
    "rehearse": program.rehearsal,
    "--trim-mm": program.started_at,
    "--depth-hold": program.held_first,
    "--rinse-first": program.rinsed_first,
    "--ends": program.ends_drawn,
    "--pace": program.with_pace,
    "--works-on": program.working_on,
    "--site": program.placed_at_site,
}


def rehearsal_dips(dry_dips: str | None = None, real_dips: bool = False) -> tuple[str | None, bool, str]:
    """Resolve rehearsal dip options (`--dry-dips`, `--real-dips`) against the installed palette caps."""
    import ink_spec

    caps = ink_spec.cap_aliases(ink_spec.load_palette())
    slot = None if dry_dips is None else caps.get(dry_dips.upper(), dry_dips)
    if dry_dips is not None and slot not in caps.values():
        raise ValueError(f"--dry-dips {dry_dips}: a cap, one of {', '.join(caps)}")
    if real_dips and dry_dips is not None:
        raise ValueError("--dry-dips or --real-dips, not both")
    if real_dips:
        phrase = "its dips and rinses into their own caps"
    elif slot is None:
        phrase = "no dips"
    else:
        phrase = f"its dips dry, to {dry_dips.upper()}'s hover and back, not into it"
    return slot, real_dips, phrase


def check_hover_program(asked: dict, *, arm: str | None = None) -> None:
    """Validate a queued hover draw request against local program and rehearsal contracts."""
    from tatbot_cli import stack

    source = Path(asked["program"]).expanduser()
    if not source.is_file():
        raise ValueError(f"no such file: {source}")
    try:
        doc = parse_json(source.read_bytes())
    except ValueError as error:
        raise ValueError(f"{source}: not JSON ({error})") from None
    if not isinstance(doc, dict):
        raise ValueError(f"{source}: expected a JSON object")
    compiled = doc.get("format") == program.FORMAT
    if compiled:
        program.validate_for_execution(doc)
        expected_arm = stack.drawing_arm() if arm is None else arm
        if expected_arm != doc["arm"]:
            raise ValueError(f"the program was prepared for the {doc['arm']} arm")
        if asked.get("at") or asked.get("width") or asked.get("speed") or asked.get("constellation"):
            raise ValueError("--at, --width, --speed and --constellation apply to acquired artwork, "
                             "not a compiled program")
    slot, real, _ = rehearsal_dips(asked.get("dry_dips"), bool(asked.get("real_dips", False)))
    height = None if asked.get("standoff_mm") is None else float(asked["standoff_mm"]) / 1000.0
    if compiled:
        try:
            program.rehearsal(doc, height, slot, real_dips=real)
        except ValueError as error:
            raise ValueError(f"rehearse: {error}") from error


def main():
    try:
        doc = parse_json(sys.stdin.buffer.read())
        if not isinstance(doc, dict):
            raise ValueError("expected a JSON object")
        if doc.get("format") == program.FORMAT:
            program.validate_for_execution(doc)
            for flag, args in json.loads(sys.argv[1]):
                try:
                    doc = TRANSFORMS[flag](doc, *args)
                except ValueError as error:
                    raise ValueError(f"{flag}: {error}") from error
        json.dump(doc, sys.stdout, allow_nan=False)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

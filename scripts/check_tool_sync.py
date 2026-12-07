#!/usr/bin/env python3
"""Verify that the xArm’s fitted tool and measured tip agree.

    check_tool_sync.py [--ee-tool <id>]

Checks:

- The MEASURED TIP in config/workspace.yaml against the fitted tool's
  datasheet nominal, and its lean off the mount's bore axis.

Nothing here moves the arm and nothing writes a file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts/lib"))
from tatbot_paths import bootstrap  # noqa: E402

bootstrap()

import tool_spec  # noqa: E402


def check_tip(spec, workspace, arm: str = "xarm") -> list[str]:
    measured = tool_spec.tip_offset_m(workspace, arm)
    if measured is None:
        print("  --  no measured tip offset yet (run a touch-off)")
        return []
    error_m = tool_spec.tip_offset_error_m(spec, measured)
    lean = tool_spec.axis_lean_deg(measured)
    line = (f"tip offset sits {error_m * 1000:.1f} mm from {spec.tool_id}'s nominal "
            f"{spec.protrusion_m * 1000:.0f} mm protrusion "
            f"(tolerance {spec.tip_tolerance_m * 1000:.0f} mm), leaning {lean:.1f} deg "
            f"off the bore axis (tolerance {spec.seat_tolerance_deg:.0f})")
    if error_m > spec.tip_tolerance_m or lean > spec.seat_tolerance_deg:
        return [f"config/workspace.yaml: {line}"]
    print(f"  ok  {line}")
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ee-tool", "--tool-id", dest="tool_id", default=None, help="override the fitted tool")
    args = ap.parse_args()

    workspace = tool_spec.read_workspace(REPO)
    spec = (tool_spec.load_tool(args.tool_id, REPO) if args.tool_id
            else tool_spec.load_active_tool(REPO, "xarm", workspace))

    print(f"tool {spec.summary()}")
    print(f"  source {spec.source.relative_to(REPO)} ({spec.sha256[:12]})")
    print(f"  mount  {spec.mount or 'NONE — cannot be fitted'}")

    problems = check_tip(spec, workspace, "xarm")
    geometry = tool_spec.resolved_tool_geometry(spec, workspace, "xarm", REPO)
    uncertainty = (f", uncertainty {geometry.contact_uncertainty_m * 1000:.3f} mm"
                   if geometry.contact_uncertainty_m is not None else "")
    print(f"  body   {geometry.source} / {geometry.body_pose_status}; endpoint/TCP error "
          f"{geometry.alignment_error_m * 1000:.3f} mm")
    print(f"  TCP    {geometry.contact_status}{uncertainty}")
    if geometry.contact_qualification_error:
        print(f"  --  contact qualification: {geometry.contact_qualification_error}")
    if not spec.mounted:
        problems.append(f"{spec.source.relative_to(REPO)}: mount is none — this tool has no "
                        "mount on the arm and cannot be fitted, calibrated or flown")
    if not spec.verified:
        print(f"  --  datasheet measurements are {spec.measured.get('status', 'absent')}; "
              "tip agreement is a check against the recorded nominal dimensions")
    if spec.mass_kg is None:
        print("  --  mass_kg not recorded")

    if problems:
        print("\nMISMATCH:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nall tool constants agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Who each command is for, and why — the whole-CLI disposition, in one place.

The full command list is an inventory, not a menu. Ordinary help now shows the commands
an operator or developer reaches for; everything else stays one flag away
(`--help-all`), fully documented in the machine schema and the generated
reference. Nothing was removed to make a shorter list: hiding a command from a
help page is not the same as deleting it, and only the second needs evidence
that nobody calls it.

Five audiences:

  primary       everyday work. Shown in ordinary help.
  advanced      a real command that is simply needed less often — a specialist
                mode, an administration task, a diagnostic.
  compatibility an older spelling retained during a migration. It reaches the
                same handler as the canonical name it points at.
  internal      a protocol another program drives: an operator client, an
                owner-side receiver. Typing it by hand is rarely the point.
  experimental  a benchmark or development probe. Its output is evidence for a
                decision, not an operating instruction.

Every command needs a reason, either below or in its optional noun module.
`scripts/check cli` fails on one that does not, so a new command cannot quietly
inherit a placement, and the generated disposition table cannot go stale.
"""

from __future__ import annotations

PRIMARY = "primary"
ADVANCED = "advanced"
COMPATIBILITY = "compatibility"
INTERNAL = "internal"
EXPERIMENTAL = "experimental"

AUDIENCES = (PRIMARY, ADVANCED, COMPATIBILITY, INTERNAL, EXPERIMENTAL)
# What ordinary `--help` shows. Everything else needs `--help-all`, and every
# command stays in `schema --json` and the full generated reference.
SHOWN_BY_DEFAULT = (PRIMARY,)

# name -> (audience, why). The reason is the audit: it says what the command is
# for, not what it does — the summary already says that.
DISPOSITION: dict[str, tuple[str, str]] = {
    # --- the rig, day to day ---------------------------------------------------
    "status": (PRIMARY, "the first thing to run on any node"),
    "check": (PRIMARY, "the repository's own checks, before pushing"),
    "logs": (PRIMARY, "every workflow writes one; debugging starts here"),
    "estop check": (PRIMARY, "bench-check before an attended session"),
    "tool list": (PRIMARY, "what may be stated as --ee-tool"),
    "tool show": (PRIMARY, "the datasheet the constants come from"),
    "tool sync": (ADVANCED, "a maintenance check on datasheet/code agreement"),
    "tool urdf": (ADVANCED, "regenerates a tracked file after a tool change"),
    "profile show": (PRIMARY, "which hardware profile this node resolved"),
    "profile list": (ADVANCED, "inventory of a checkout's profiles"),
    "profile check": (ADVANCED, "the motion gate's own validation, run early"),
    "deploy": (PRIMARY, "how a pushed commit reaches the fleet's services"),
    # --- rig -------------------------------------------------------------------
    "rig sleep": (PRIMARY, "the end of the day: cameras, trackers and the demo window idle until wake"),
    "rig wake": (PRIMARY, "the start of the day: services on the bus, the demo window open"),
    "rig status": (PRIMARY, "is the rig asleep, and what did sleep actually switch off"),
    "rig off": (PRIMARY, "the end of a demo: arms landed, hosts shut down, strip safe to switch off"),
    "rig check": (PRIMARY, "after the strip comes on: is every host, link, camera, controller and service in place"),
    "rig lan-install": (ADVANCED, "once per rig, and after a node map change: ssh and the clock keep working with no uplink"),
    "rig recover": (PRIMARY, "after a physical interruption or rig shift: gated scan, re-calibration, rehearsal, and safe resume"),
    # --- work ------------------------------------------------------------------
    "work start": (PRIMARY, "the first thing a session does: its own worktree, its own pushed branch"),
    "work status": (PRIMARY, "what is unlanded on this node, and how old it is"),
    "work land": (PRIMARY, "the way work reaches main: rebase, land gate, push, retry"),
    "work park": (PRIMARY, "leave work unlanded on purpose, pushed, with a reason"),
    "work sweep": (ADVANCED, "what the hourly timer runs; by hand when a node was offline"),
    "work init": (ADVANCED, "once per dev machine: mark the mirror, arm the hooks, install the timer"),
    "work hook": (INTERNAL, "invoked by Claude Code and git hooks, never by hand"),
    "node list": (PRIMARY, "the node/role map an operator reads"),
    "node run": (ADVANCED, "arbitrary remote execution; deliberate, not routine"),
    "schema": (ADVANCED, "machine discovery of the command tree"),
    "completion bash": (ADVANCED, "one-time shell setup"),

    # --- ROS 2 drawing stack -----------------------------------------------------
    "ros deploy": (PRIMARY, "how a commit reaches the ROS workspace on the ros node"),
    "ros up": (PRIMARY, "start the drawing stack, choosing hardware and e-stop source"),
    "ros down": (PRIMARY, "stop the drawing stack"),
    "ros page": (PRIMARY, "is the constellation tracked, and did the skin move since the set-up; no arm moves"),
    "ros status": (PRIMARY, "is the stack up, and is an arm holding"),
    "ros compile": (PRIMARY, "a design becomes the program the robot runs"),
    "ros draw": (PRIMARY, "the drawing path: a compiled program on the running stack"),
    "ros touch": (PRIMARY, "measure the page plane by touch before drawing"),
    "ros station": (PRIMARY, "where the palette is now, from its tag; calibration never uses a stored pose"),
    "ros calib": (PRIMARY, "tool-tip, wrist-camera, gauge and overhead calibration after a fresh station fix, plus tip adoption"),
    "ros palette": (PRIMARY, "what each palette cap holds and its measured ink level, which a dip reads"),
    "ros cartridge": (PRIMARY, "which cartridge is in an arm's mount and how its tip stands, recorded on the ROS owner"),
    "ros constellation": (PRIMARY, "a person's limb stickers, enrolled and measured once per sitting so a draw "
                                   "on the limb waits for both end patches and ignores strays"),
    "ros supply": (PRIMARY, "the tattoo machine's voltage, which sets its needle rate, from software"),
    "ros setup": (PRIMARY, "the one step after setting the rig up anywhere: arm, camera, palette and page measured"),
    "ros register": (PRIMARY, "where an arm stands in the overhead camera's world; the constellation page's pose needs it"),
    "ros chain": (ADVANCED, "judging a registration's wrist-tag seat and joint offsets before anyone adopts them"),
    "ros jog": (PRIMARY, "the first real motion of a bench morning: one joint, a few millimetres"),
    "ros inspect": (PRIMARY, "the wrist camera's look at a finished drawing: coverage, placement on the print, then rest"),
    "ros views": (ADVANCED, "the lab's before and after frames; `lab capture` runs it for a planned run"),
    "ros decide": (PRIMARY, "the operator's continue or land after a pause or latch, or skip/redraw after a crash"),
    "ros cancel": (PRIMARY, "stop a running draw or touch from any terminal; the arm holds where it is"),
    "ros turn": (PRIMARY, "whose the rig is when several sessions share one arm, and how one takes it or hands it on"),
    "ros timing": (ADVANCED, "diagnose camera-to-controller age and missing timing evidence in a recorded run"),
    "ros stop-report": (ADVANCED, "replay latch timing and tool travel from local draw and stack logs"),
    "ros logs": (PRIMARY, "debugging a ROS run starts here"),
    "ros replay": (ADVANCED, "watching a past draw or probe pass again in Rerun, from its bag"),
    "ros scan-report": (ADVANCED, "a probe run's scan to look at afterwards, as the kiosk's History shows it"),
    "ros history": (PRIMARY, "which scan, drawing, tattoo or calibration was which, and what each was calibrated with"),
    "ros relay-install": (ADVANCED, "one-time setup of the palette Pi's e-stop, probe and machine relays, or the station keyboard's keys relay"),

    # --- vision ----------------------------------------------------------------
    "vision deploy": (PRIMARY, "build and deploy the Rerun viewer stack"),
    "vision snapshot": (PRIMARY, "passive single-frame camera observation for operators and multimodal agents"),
    "vision capture": (ADVANCED, "the wrist cameras without an executor"),
    "vision tags print": (ADVANCED, "produces a print sheet, occasionally"),
    "vision tags export": (ADVANCED, "publishes the wrist layout to the repo"),
    "vision d": (ADVANCED, "explicit access to the Rust vision binary"),
    "vision track-target": (ADVANCED, "publishes a measured target for an experiment"),
    "vision depth compare": (EXPERIMENTAL, "compares retained depth evidence"),

    # --- track -----------------------------------------------------------------
    "track replay": (EXPERIMENTAL, "replays stored wrist frames through offline trackers to produce reading rows and a scoreboard"),
    "track status": (PRIMARY, "shows the resolved tracking context, profile rule, and per-tracker mode"),

    # --- viewer and panel ------------------------------------------------------
    "live cockpit": (PRIMARY, "every live sensor in one view"),
    "viewer start": (PRIMARY, "bring up the one fleet viewer"),
    "viewer open": (PRIMARY, "attach a window on this node"),
    "viewer status": (PRIMARY, "is the fleet viewer up and reachable"),
    "viewer reset": (PRIMARY, "bring back a pane a tap hid, without a restart"),
    "viewer view": (PRIMARY, "play a recording into the fleet viewer"),
    "viewer stop": (ADVANCED, "buffered data is lost; deliberate"),
    "viewer install": (ADVANCED, "one-time system-unit installation"),
    "viewer station-install": (ADVANCED, "one-time setup of the station's load monitor"),

    # --- ink -------------------------------------------------------------------
    "ink status": (PRIMARY, "palette load, stock and the ledger tail"),
    "ink mise-en-place": (PRIMARY, "the human setup checklist"),
    "ink edit": (ADVANCED, "explicit ledger and inventory edits"),
    "ink sync": (ADVANCED, "collects other nodes' ledgers"),
    "ink": (ADVANCED, "explicit access to the rest of ink.py"),

    # --- body models -------------------------------------------------
    "body bootstrap": (ADVANCED, "one-time body-model cache setup"),
    "body audit": (ADVANCED, "hash audit of that cache"),
    "body gown": (ADVANCED, "remakes the simulated bodies' gowns after a pose or body edit"),

    # --- drawingbot, inkmap, inkgen ------------------------------------
    "drawingbot generate": (PRIMARY, "acquires one drawing at its intended physical size with a recorded recipe"),
    "drawingbot export": (EXPERIMENTAL, "replays native acquisition independently of compilation"),
    "drawingbot container": (EXPERIMENTAL, "packages and verifies the mounted-app acquisition runtime"),
    "inkmap dev": (PRIMARY, "the preview app on this machine"),
    "inkmap replay-prepare": (ADVANCED, "prepares a local offline body replay"),
    "inkmap resolve": (ADVANCED, "resolves placement text to an anchor"),
    "inkmap release-prepare": (ADVANCED, "builds a gated release packet"),
    "inkmap release-audit": (ADVANCED, "verifies one"),
    "inkmap deploy": (ADVANCED, "uploads the built bundle"),
    "inkgen serve": (PRIMARY, "run the generator in the foreground"),
    "inkgen status": (PRIMARY, "is a generator answering"),
    "inkgen ctl": (ADVANCED, "explicit service control"),
    "inkgen deploy": (ADVANCED, "prepares and uploads the Space"),
}


def disposition(name: str) -> tuple[str, str]:
    """(audience, why) for a command. Unlisted defaults to advanced with no
    reason, which `scripts/check cli` reports rather than accepting."""
    return DISPOSITION.get(name, (ADVANCED, ""))


def visible(v, *, show_all: bool = False) -> bool:
    return show_all or v.audience in SHOWN_BY_DEFAULT

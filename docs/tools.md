---
summary: Public tool registry and geometry conventions
tags: [tools, geometry, configuration]
updated: 2026-12-30
audience: [dev, contributor]
---

# Tools

Every end-effector tool used by code should have one versioned datasheet under
`config/tools/`. Simulation geometry, URDF links and calibration
derive from that record instead of repeating dimensions.

## Datasheet contract

- Identify the schema version and coordinate origin.
- State units, mounting frame, tip geometry, and contact assumptions.
- Validate the fitted tool before generating derived geometry.
- Record the datasheet revision with every run or placement artifact.

A datasheet's `calibration:` block declares how the station probe may touch
the tool: `face_kind: halo`, a tube's end, with the ring's outside
(`wall_radius_m`), its hole (`face_radius_m`), where a rim touch puts the ball
(`rim_touch_radius_m`) and how far up the wall a side touch meets it
(`side_touch_height_m`). The needle cartridges declare
one. The probe calibration refuses a tool whose datasheet declares none
(`ros/README.md` §7). `contact_reference: tube_end` makes the planner ride the
tube's end on the surface. `accuracy_profile: needle-tube` tells the probe
calibration that an edge pass will not trip the probe, because a cartridge's
floating needles graze the ball. `face_kind: flat_lens` is a flat, soft
ultrasound face: its array's length (`lens_chord_x_m`) and width
(`lens_width_y_m`) bound the few light touches it gets. `feature` belongs to the retired one-arm
mechanical recipe, and nothing reads it; it stays because a datasheet's bytes
are its tool identity, which the URDF carries. The
touch probe on the installed palette replaces that recipe's pits
([palette](palette.md)).

That identity is the sha256 of the file's bytes, so rewording a comment changes
it. It is a record of which revision made an artifact, not a lock. A compiled
program carries it per resource (`tool.datasheet_sha256`) beside the datasheet
facts it was compiled with, and a draw compares only the tool's id with the
fitted cartridge: a program prepared before a datasheet edit still draws, with
the facts it carries. Simulator scenarios and archived datasets also record it.
The checked-in tool block in `urdf/xarm7.urdf` records the hash prefix of the
datasheet selected by `config/workspace.yaml`. After editing that datasheet,
including its comments, run `tatbot tool urdf` to regenerate the block.
`tatbot tool urdf -- --check` checks it without writing.

`config/workspace.yaml` retains `mechanical_contact_*` as calibration records:
coordinates, contact reference, accuracy profile, fit status and source session.
Motion consumers use `pen_tip_offset_*` and the resolved working TCP; the
historical contact record alone grants no motion or fit qualification.

On an arm's ROS owner the fitted cartridge and its tip are runtime state, not
git: `tatbot ros cartridge fit <tool>` records the cartridge in the
mount and `tatbot ros calib apply` its adopted tip, each in
`~/tatbot-ros/calib/cartridge-<arm>.json` (`scripts/lib/cartridge_fit.py`).
`tool_spec.read_workspace` lays that record over the section's `tool_id` and tip
keys there, so a swap or an adoption needs no commit or deploy. The record keeps
a tip per cartridge type and each type's last whole calibration (its tip and
wrist gauges from `calib cartridge`, tied to its `instance`): fitting that type
again without naming another `--instance` restores that stored calibration
(`restored`), each gauge only to a camera that has not moved. Otherwise it starts from the type's last measured tip, marked
`carried` until a run measures this cartridge's, or from the datasheet's nominal
tip (`nominal`) for a type never measured on the arm. The section in git is the
seed the arm's first fit or adoption copies.

During setup the session camera's gauge is read from
`~/tatbot-ros/calib/wrist-gauge-<arm>-<role>.json` in the home directory where
the stack runs. Setup requests an initial wrist-camera adoption when that file
is missing, including when `TATBOT_ROS_ROOT` selects a different workspace.

For commands that require a tool, the CLI reads `--ee-tool <id>` first, then
`TATBOT_EE_TOOL`. If both are omitted, the execution owner reads its configured
fitted tool. An unknown ID is refused. `tatbot tool list` shows the available IDs.

## Press-mode marker mount

The R7 V8 flexure is the default xArm mount for the UV paint stick
(`uv-paint-stick`) and Kasimir felt-tip marker (`kasimir-felt-marker`). Its
locating cup seats the marker and the replaceable jaw holds the barrel.
Record the fitted marker by its tool ID, then measure it with
`tatbot ros setup --only tool` ([how, on each
palette](palette.md#calibrating-the-rig-with-the-palette)). After a mount
change, measure and adopt the full tip, its length included, with the
contact-free palette-camera sweep (`tatbot ros calib sweep` and `tatbot ros
calib apply`, described in `ros/README.md` §7).

## Payload

A tool that rides its own mount may declare `payload: {mass_kg, com_m}`, the whole load on the arm's flange with
it fitted. The stack sends the fitted tool's to the arm's controller when it starts; a tool that declares none
takes the arm section's in `config/workspace.yaml`.

## The hub module

A tool held on the xArm's hub by a module of its own names it: `hub_module: marker` (the V8 marker flexure) or
`hub_module: probe` (the ultrasound probe module). Its parts go into the tool's URDF block on the hub's tool port, as
`<arm>/hub_module`, a visual and a collision body each, so fitting the tool brings its module into the model and the
collision scene with it. The hub's other ports are the arm's (`scripts/lib/hub_layout.py`).

## Resolved geometry

`tool_urdf.rendered(repo, path)` accepts relative, absolute and `~` paths for
both the checkout and the URDF. Relative paths start at the current working directory.
When the URDF resolves to the configured arm model, it includes the fitted tool.

In `scripts/lib/tool_spec.py`, `resolved_tool_geometry()` returns a
`ResolvedToolGeometry` with the following values in the tool mount frame.

- `body_origin_m` and `body_rpy_rad` place and orient the datasheet's body profile.
- `body_tip_offset_m` is the far end of that profile.
- `touch_offset_m` is the fitted tool's measured touch-off point when available.
  Otherwise it is the datasheet's nominal body tip and `measured` is false.
- `tcp_offset_m` is the working point used by FK and planning.

For a contact tool, the resolver places the body tip and TCP at the touch-off
point. For a standoff tool, the TCP extends along the same axis by the
datasheet's standoff. A qualifying pivot touch-off gives a contact tool
`contact_status: pivot-calibrated`. The body axis follows the measured
mount-to-tip vector (`body_pose_status: axis-inferred`). Rotation about that
axis leaves an axisymmetric profile unchanged.

Contact qualification is evidence-bound by the touch-off's tool/frame identity,
pose count, condition number, rotation spread, residual, datasheet tip range,
and seat-angle range. Held-out and leave-one-out disagreement travel as
uncertainty metadata; they never widen the collision/marking band. Physical
capture procedures and calibration values stay in the private operator
documentation rather than this public contract.

Public examples should use a clearly marked fixture tool. Physical dimensions,
calibration values, and deployment choices that are not needed to build the
software remain private.

## The drawn line

`contact_radius_m` is collision and TCP geometry and `tip_detail` is render
geometry; neither says how wide a line the tool lays. That is the optional
`line:` mapping, recorded like `measured:` and validated at load:

```yaml
line:
  width_mm: 0.3           # in (0.05, 2.0]
  status: assumed         # measured | assumed
  utc: 2026-09-15
  method: "needle grouping's width; swatch not yet measured"
  substrate: silicon_skin
```

It is a deposition measurement on one substrate at one working speed, exposed
as `ToolSpec.line_width_m`; a partial block refuses. The DBV3 recipe records its
acquisition pen width. ROS preparation binds the fitted tool's physical footprint
without editing the acquired geometry. The fill planner's source/fixture tooling
can use the footprint for deduplication; native DBV3 paths retain repeated passes.
A `status: assumed` value is a placeholder for a measurement: draw a short swatch
at the working speed on the substrate, measure the line against a known pitch
(or a loupe), then record `measured` with the UTC and method.

The pen's passes over each spot (`tatbot_ink.passes`: a program's
`stats.passes`, a run's `passes.json`) are counted at `line.width_mm`, else at
each path's generation width; `tatbot ros compile --mark-width-mm` counts at
another width, and `stats.passes.marks` says which. The 3RL datasheet omits
`line.width_mm`, so its counted width can vary from path to path in one program.

## The fade: `fade_lift_mm`

A stroke may fade: its `deposition` per point (a whip from `tatbot art shade`) rides
`(1 - deposition) * fade_lift_mm` higher than the pen's path, so deposition 0 lifts
the mark out (`ros/README.md` §4.2). `fade_lift_mm`, in (0, 4] mm like the pen trim's
reach, is the lift over which the tool's mark goes from full to nothing: read it from
a ride ladder on the tool's substrate. The 3RL records 0.7 mm: a fade ladder on the
silicone skin, five lines rising evenly from a -1.75 mm trim, inked 4-6 mm of each
(2026-11-03). It is measured from that depth, so a deeper ride fades later. The other
cartridges record none yet. A tool without it draws no fading stroke: the
compiler refuses one. On paper a fade is a line breaking
up; whether a lifted needle's gradient survives healing on skin is untested.

## The stroke: press or ride

A rotary machine's installed cam sets its stroke. The fitted tool datasheet
records that machine setting. A page touch trips
only once the tip is pushed up to the top of that stroke, where it stops, so
the touched page is where the tip meets the surface at the top of its stroke,
whether the machine runs or not. Two optional fields place the stroke, and
`ToolSpec.stroke_m` and `ToolSpec.tip_out_at_top_m` validate them at load:

```yaml
stroke_mm: 4.0            # the installed machine cam's stroke, in (0, 6]
tip_out_at_top_mm: -1.0   # the tip out of the cartridge's tube at the top of the stroke; negative: inside it
```

When the needle tip is the contact reference, moving it with the collar
changes the TCP and needs a new touch-off. A tube-end reference locates the
nozzle, while the collar sets the needle reach past it. Each draw reads
`motion.yaml` `pen.mode` and the fitted tool's datasheet to place the path.

- **press:** the machine stays off, the tip stays at the top of its stroke,
  and the path presses `pen.press.lift_m` into the page; the arm's and mount's
  give keeps the tip on the surface.
- **ride:** the drawing stack runs the machine through its switch and the
  path rides `pen.ride.fraction` of `stroke_mm` over the touched page, so the
  running tip meets the surface that far down each stroke and would reach the
  rest past it.

A tool that records neither field, or whose tip sits inside its tube at the
top of the stroke (a touch would meet the tube), cannot ride, unless the
tube's end is its contact reference (`calibration.contact_reference:
tube_end`, a needle cartridge). Its touches and wrist gauge then measure the
tube's end, which is the TCP, so the path is that end's height and riding
needs only `stroke_mm`. `needle_reach_mm` records how far the needles pass the
tube's end at the bottom of the stroke. That reach minus the planned
ride height is how far the fully extended needles pass the modeled surface.

## Cartridge exchanges

The shipped needle cartridges use `ink.mode: real` (`ros/README.md` §6).
A resource for one of these cartridges schedules ink dips when it names a
palette slot and draws dry when it omits the slot.
`ink.mode: cartridge` is for a tool that writes from its own supply and never
dips, such as the felt marker and the UV paint stick.

Bind each acquired DBV3 pen to a resource with `tatbot-inks/3`. A resource may
set its own `dip:` values (`mm_per_dip`, `dwell_s`, `above_ink_m`, `drain_s`,
`drain_above_rim_m`) over the datasheet's. A positive `drain_s` adds a hold
after the ink dwell at `drain_above_rim_m` over the rim (default 3 mm).
The shipped datasheets omit the ink drain. A resource can enable it for a
trial or set `drain_s: 0` to omit it.

Use `dwell_s: 2.0` as the starting value for an untested needle cartridge.
A cartridge fitted on another's dip values says so: `dip.card: {status:
borrowed, from: [...]}`. `tatbot ros compile` refuses it for a design until
its dip card is read and the datasheet says `status: read`
with the study; `--allow-borrowed-dip` draws on the borrowed values anyway,
and the program's resource then carries `dip_card: borrowed`. The 1007RL
(`lutin-7rl`) uses that starting dwell (`2.0 s`), the tube end at the declared
ink level (`above_ink_m: 0.0`), and `mm_per_dip: 50.0` (by-eye adjustments,
still carrying `dip.card: {status: borrowed, ...}` until its dip card is read).

Between resources with the same tool and ink, the session keeps the fitted
cartridge. With a new ink and `activation.method: rinse`, it rinses that
cartridge in the rinse cup and continues. For a manual exchange the arm
lands, the operator swaps the cartridge, and `tatbot ros draw --resume`
goes on (`ros/README.md` §6). On stickers the resumed run finds the same
page and reads the skin's height afresh. A fixed page is touched again
after a change of cartridge or calibration. A fresh
cartridge of the same type can still seat its tube's end millimeters from the
last one's: a new 3RL on the xArm (2026-11-09) put its ink 2-3 mm off the plan.
After one, `tatbot ros calib cartridge` (or `tatbot ros setup --cartridge-only`, which runs detached and
lands after) measures the tip across its axis with
the palette camera (`calib sweep`, adopted `--across-only`) and then pins both
wrist gauges to the pen's end in one pass over the palette (`ros2 run
tatbot_calib swap --keep-tcp`), storing that calibration for the type. Adopting
or remembering a held wrist pass requires its tip to be within 0.01 mm of the
tip recorded for that cartridge type. If the tips differ by more, run
`tatbot ros calib cartridge` with that cartridge fitted. The separate
`tatbot ros calib swap` takes the tip from the wrist cameras. In either
case, the station touch and the cameras' hand-eyes carry while the tip
stays within 5 mm of the touch's. A type never measured on the arm, or a step
that refuses, takes the full chain (`calib sweep`, `apply`, the station touch
and its height, each camera's `calib wristcam`). `tatbot ros cartridge status`
names what to run next.

# Release notes

## 2027-01-01: v0.16.1

### Public Checks Pass

Two MCP tests failed in this repository's checks on v0.16.0, and only there:
they wrote "long ago" as the moment the computer started, which on a hosted
runner is a minute or two back. A `visiond` test that could fail on a busy
computer now gives its reader longer; the camera service itself is unchanged.

### Body Poses

The side-lying view for a kidney scan loses its second poses, which were not
relaxed.

## 2027-01-01: v0.16.0

### One C++ Program Runs the Arm

The Python drawing session is gone. `session` (`ros/tatbot_session/native`)
takes its place: one C++ program that sets the page up, draws, dips, follows
the skin, scans, and lands, with no Python in it. `visiond` (Rust) is now the
only program that opens the overhead and wrist cameras. The planner that writes
ultrasound scan programs is not part of this repository.

General-purpose code we had written ourselves now comes from established
libraries: Eigen, OpenCV, Boost, and OpenSSL in C++, `serde` in Rust, and NumPy
and SciPy in the calibration and ink packages, which are plain Python again.
The ROS packages shrink by about 78,000 lines.

**What has been tried.** On the real arm the new session has run on silicone
and a gel block only: touches, page set-ups on a head and a forearm, four small
marker drawings, and three ultrasound scans. One of the drawings lay 5 to 8 mm
off, because a wrist camera misread the stickers on a steep side. That is
repaired, but the repair has been tested on the simulated arm only. No needle
has been used with it, and it has not run on a person.

### Following the Skin

- Every reading is compared with the page's own set-up, and one picture that
  shows the sheet or the skin somewhere else is enough to lift the pen.
- When the overhead and wrist cameras contradict each other, a sheet the
  overhead sees lying still counts as still.
- The way home keeps clear of skin that no camera measured.
- After an emergency stop in a drawing, releasing the button lifts the pen and
  lands the arm (`session.estop_release` in `stack.yaml`). It never goes on
  with the drawing.

See [tracking](tracking.md) and `ros/README.md`.

### Calibration Notices What Moved

Overhead calibration finds a camera that has been moved before it plans its
tour, calibrates square to a palette that leans, and stops its touches when the
camera or the palette moves.

### The CLI Is Rust

`scripts/tatbot` now runs a native program (`rust/tatbot-cli`) and builds it on
first use, so a fresh clone needs Cargo. The new `tatbot art line` draws each
line of a line drawing once, along its middle, for a marker. `tatbot remote`
and `tatbot track shadow` are gone.

`rust/tatbot-relay` holds the e-stop relay, machine switch, and bench supply
services in Rust. The `tatbot_machine_supply` package is gone.

### MCP Server

- A visitor can choose where on an arm or a leg a drawing goes.
- Stops, refusals, and holds are explained in plain words.

### Look and Language

The docs and Inkmap share one palette and set of typefaces
([brand](brand.md)), and the docs use US English.

### Security

`tiny_http`, `zbus`, and `zvariant` take their advisory fixes, which cleared
four findings in this repository's dependency audit.

## 2026-12-28: v0.15.0

### Ultrasound Probe Support in the ROS 2 Stack

The ROS 2 stack now positions wireless ultrasound probes alongside tattoo
cartridges and markers:

- **Tool datasheets and hub module:** `config/tools/eagleview-dual-linear.yaml`
  and `config/tools/eagleview-dual-convex.yaml` describe the dual-head probe's
  linear and convex faces (`face_kind: flat_lens`, `hub_module: probe`), and
  `urdf/xarm7.urdf` includes the probe module on the four-port wrist hub.
- **Flat-lens calibration:** `tatbot ros setup --tool-only` calibrates a fitted
  probe on the palette touch ball using four light touches sized to the lens
  chord and width, with dual-wrist-camera ball registration.
- **Guarded contact and scanning:** The session supports probe rolls, angle
  search, perpendicular revisits, gel-pad scans, and multi-slice sweeps. A
  probe that loses contact re-touches rather than pressing deeper, and a
  contact scan lifts off if probe frames stop.
- **Person clearance and reach recovery:** During human sessions the planner
  keeps clear of the person observed by the body observer, checks probe
  trajectories for room around the body, and re-plans unreachable segments from
  a fresh stance or heading.

### Four-Port Wrist Hub and Tracking

The xArm's four-port wrist hub replaces the earlier tag cube, with hub-mounted
fiducial tags (`config/xarm_hub_tags.json`) and modular camera, light, marker,
and probe attachments. `trackd` tracks the hub's wrist target directly,
continues a track on a single sticker, and scales pose conditioning to each
layout's tag edge. Constellation solves now weight curved-sticker geometry, and
overhead registration can be verified in a single stationary palette tour.

### Body Sites, Poses, and Studio Scene

Shared body-site catalogs, anatomical surface height-field priors, resting-pose
setups, and studio-scene contracts live under `config/` (`body-sites.json`,
`body-site-priors.json`, `body-site-setup-index.json`, `studio-scene.json`) and
`python/tatbot_surface/`, with an expanded library of SOMA resting poses and
ultrasound view positions.

### MCP Server

`python/tatbot_mcp` gains real-arm ultrasound scan and selective calibration
dispatch (running only calibration steps that are due and reporting an active
e-stop plainly), along with SonoBench evaluation and replay tooling.

### Artwork, Inkgen, and Press-Mode Markers

- `web/inkgen` adds a local `klein` provider (FLUX.2 [klein] 4B), edit,
  decompose, and skin-preview routes, and Turnstile protection on POST routes.
- `python/tatbot_art` refines offset fills, inward spirals, and color-catalog
  shading.
- Press-mode marker datasheets (`uv-paint-stick` and `kasimir-felt-marker`)
  join `config/tools/`.

## 2026-12-08: v0.14.0

### A Smaller Repository

This repository is now a chosen subset of the project: the ROS 2 stack, the
vision services, Inkmap, the art and body-surface packages, the MCP server
and the CLI. Fleet, rig and lab tooling, the kiosk app and the tests that
only run against one deployment are no longer published.

### Dot Stickers Replace the Printed Stencil

The stack now places and follows the page from a constellation of fiducial
dot stickers on the skin. The printed stencil, its observer service and the
Stencils page are retired; a fixed page remains for work without stickers.
Drawing stops when the stickers show the skin tilting out of plane.

### Inks

The ink catalog gains the twelve-color Dynamic OG set.

### Checks

This repository's CI now runs the MCP server's tests. `serde_json` moves to
1.0.157 and `cookie` to 0.18.3 for their security advisories.

## 2026-12-07: v0.13.1

### Public Checks Pass

This repository's own checks failed on v0.13.0. The workflow now uses Python
3.12 and Rust 1.98.1, the versions the release is validated with. Three
body-surface tests skip where the files they compare against are not
published. `filelock` moves to 4.3.2 and `cross-spawn` to 7.1.2 for their
security advisories.

## 2026-12-07: v0.13.0

### One Arm: the UFACTORY xArm 7

The xArm is now the only arm. Both Trossen WXAI arms are gone, along with
everything that existed only for them: teleoperation, the native arm owner,
arm recovery and the imitation-learning pipeline. The ROS 2 stack in `ros/`
remains the only drawing path, and it now tattoos human skin as well as
silicone practice skin, behind the interlocks listed in [Safety](safety.md).

### Tracking

[Vision](vision.md) gains a catalog of tracking methods with their measured
errors, and `tatbot track replay` compares trackers on stored wrist frames.
The stack can also follow a constellation of dot stickers on the skin, and
the overhead camera observes body and head pose.

### Art and Placement

`tatbot art` chooses a palette for each image and can fill solid regions with
offset paths (`--fill offset`). Inkmap shows the tissue under a placement, and
InkLang's lexicon carries FMA and UBERON identifiers.

### Tools for Agents

`tatbot mcp` is a standalone MCP server with mock and real robot
backends, so any agent harness can operate the robot through a small set of
tools.

### Smaller Documentation

The README is badges and links. The documentation is 18 pages; operations
guides and the release notes from before v0.10.0 are no longer published.

## 2026-11-13: v0.12.0

### A Second Drawing Arm: the UFACTORY xArm 7

The ROS 2 stack now drives a UFACTORY xArm 7 as well as the Trossen WXAI. An
arm's joints, rest pose, limits, carriage and command delay come from an arm
model in `config/arm-models/`, and `config/arms.json` names each arm's model;
the description, planner, calibration and orchestrator read the chain from it
instead of assuming seven WXAI joints. `tatbot_hardware` has an `XArmBackend`
that runs the arm in servo mode through UFACTORY's SDK, its own parser for
the controller's report streams, and a fake arm that answers with the real
one's measured delay. CLIK spends the longer chain's self-motion on the
model's posture through the task's null space. The xArm carries a printed end
effector with both wrist D405s, registers to the overhead D555 through its
tag cube, and draws with `tatbot ros draw`.

### Ink: Cartridges, Dose and Order

The fitted cartridge and its measured tip are a record on the drawing arm's
ROS owner (`tatbot ros cartridge fit|status`), and each wrist D405 is
calibrated on its own. A cartridge is rinsed in the water cap between inks,
keeps one pen trim through the rinse, and holds its first dip of a new ink
for twice the dwell. The compile refuses a lighter ink over a darker one's
mark, reports the line each dip draws against the tool's `mm_per_dip`, writes
a dose for every point and shades its preview by it, and budgets how much of
a stencil's markers a design's ink will cover. Stroke ends can be drawn
moving (`--ends fly`), a stroke's deposition can fade by lifting the pen, and
a 7RL datasheet joins the tools. Before a person's first dip the pen holds at
the first stroke so the depth can be set by key; the depth keys trim within
3.3 mm.

### Tracking a Page That Moves

A shoved sheet is read through the pen's descent, a jump that holds stops
the stroke, and a move two wrist readings agree on moves the page. A
reading's markers give the filter the sheet's turn as well as its place.
Several sheets of one print can share the table: the bridge tells the page
from its spares by where it stands. `tatbot ros views` photographs chosen
page points from close-up holds with each wrist camera and the overhead.

### The Lab

`tatbot lab` runs studies of what the rig can tattoo. A study fixes a print
and bounds the settings its trials may vary; a plan lays trials out in cells
and writes the runs `tatbot ros draw` draws; `lab capture` and `lab read`
photograph and measure each cell with the rig's own cameras. A search keeps
an archive of the marks reached and proposes the next batch. It replaces
`tatbot research` (`docs/lab.md`).

### Art Pipeline

`tatbot art` and `python/tatbot_art` take a flat-color image to something
the robot can draw: an ink catalog with swatches and predicted renders,
separation into per-ink DrawingBotV3 layers, offset fills that draw each
region one pass per mark, whip and pendulum shading, bundles that place
several designs on one page with one cap map, and a voting wall for rounds of
proposed designs (`docs/art.md`). The repository ships agent skills for
color, DrawingBotV3 recipes and three tattoo styles under `.claude/skills/`.

### Inkmap and Inkgen

Inkmap places a color design as one layer set, shows the robot's render on
the body before approval, estimates time, dips and lost detail while sizing,
says which stencil a size fits, and exports a tattoo brief that `tatbot art`
separates at its placed width. The paper and cylinder editors are removed.
Inkgen supports bring-your-own-key image providers.

### Simulator

`tatbot_sim2`'s core takes an arm from its arm model, renders the wrist and
overhead cameras as sensors of its scene, and prints the rig's tracking
stencil on a skin that can move, stretch, shear or be shoved while a stroke
draws. The stack's own stencil tracker reads those frames, so a whole
tracked run can be traced offline, with depth noise, dropout and blackouts
as camera faults. Mounts are fixtures of any shape.

### Hardware

The installed palette is a merged print with seventeen caps and its own
fiducial, and the repository carries its CAD along with the xArm end
effector, the dual-D405 bracket and half-skin mounts. `tatbot rig check`
reports each host's CPU governor and whether a wrist D405 may autosuspend.

### Retired

The ballpoint tool and the paper substrates, `tatbot research`, Inkmap's
paper and cylinder editors, the surface-tracing simulator scene and the ROS
stack's line-of-code cap are deleted.

### Security

The plugin's filelock is updated for a published advisory.

## 2026-10-24: v0.11.0

### Drawing on Curved Skin

The ROS 2 stack now draws on a page that bends, such as a forearm or a
silicone practice skin. The wrist gauge reads the skin under the tip, holds
stand along its normals, the pen turns to each point's normal, and each stroke
rides the skin its hover read along its own path. The default stencil is an
AprilTag 16h5 fiducial tile, with forearm and silicone layouts, which the
overhead D555 and the wrist D405 both read by its markers. The stack follows
slow movement of the surface and sets the page up again only for a move that
lasts. The page filter fuses the wrist's fits, including readings taken
while a stroke draws, with the overhead's marker moves in one Kalman filter.

### One Arm, Two Wrist Cameras

The left arm is now only the teleop leader. Its LeRobot follower class,
rollout launcher, travel demo, URDF chain, wrist tags and the cross-arm
collision guard are deleted, and the ROS stack runs one arm. The right arm
carries a second D405 under the first, turned 180°; the locate, the gauge holds
and the page filter read it as a second view.

### Needle Cartridges and Compile

Tool datasheets cover several needle cartridges, each with its own tip length
and ink laid per dip, and a `human_skin` substrate. `tatbot ros compile`
counts how often the pen passes over each spot at the tool's mark width,
drops dot-sized paths that lie on another path's line, splits long paths with
`--max-stroke-mm`, and compiles part of a design in place with
`--keep-region`. The depth keys trim the pen by up to ±4 mm, and
`tatbot ros draw --rehearse` draws the real program in the air.

### Calibration and Firmware

Both arms run controller firmware 1.11 with dated presets, gains and
identified palm loads. The overhead D555 is registered through the wrist D405,
the palette camera's sweep measures the tool tip's length, and the hardware
interface switches between travel and drawing gain sets between goals.
`tatbot ros setup` measures the arm, the D555, the palette and the stencil
afresh, resumes from a failed step, and can run detached. The hardware
interface also has a lockstep simulation backend (`sdk=sim`).

### Demo Viewer

The Rerun viewer opens on a Demo tab: both wrist D405s upright, the overhead
with the fiducials its trackers read, the design map under the strokes, the
ink caps' fill, a status board with the depth trim, and system monitors for
each host. `tatbot rig check` reports whether the demo hardware is up and
`tatbot rig off` lands the arm and shuts the hosts down in order.

### Retired

The ManiSkill simulator (`python/tatbot_sim`) and its pages, the coded
flower-of-life stencil tracker (replaced by the fiducial tile), visiond's PoE
camera path and the left arm's drawing paths are deleted.

### Security

Dependencies with published advisories are updated: rustls, rustls-webpki and
webpki-roots (which drops the compromised emSign roots), tokio, quinn-proto,
aiohttp, urllib3 and multidict, certifi in the plugin, and Pillow 12.3 for
stencil rendering, whose output is unchanged. The docs build installs a
hashed lock. Every GitHub Action in this repository's workflows is pinned to
a commit SHA, tokens are read-only, checkouts keep no credentials, and only
the Pages deploy job may write. `SECURITY.md` describes private vulnerability
reporting, and `scripts/deps_audit.py` checks every locked and pinned
dependency against OSV each week, failing on any advisory not accepted, with a
reason and a review date, in `config/deps-audit-allow.tsv`.

The fleet bus router listens only on its rig address and, once the fleet
holds a bus credential, admits only that credential, by Zenoh user and
password and an access-control list (`docs/fleet.md`). The drawing keys are
taken from the station alone. The inkgen Space moves to gradio 6.30 with exact
pins and takes no uploads.

## 2026-10-06: v0.10.0

### ROS 2 Drawing Stack

`ros/` is now public and is the only drawing path: a ROS 2 Jazzy stack on
`rmw_zenoh` that drives the right arm with a ballpoint. Its C++ ros2_control
interface is the stack's only Trossen SDK client and owns the e-stop reader,
hold latch, carriage trip-retract and stall guards; only named unsafe states
like these block motion. A Python session plans each op from the URDF with
pinocchio for 400 Hz joint trajectory controllers, and every run keeps a
resumable stroke ledger, an MCAP bag and an SVG of the executed tip path.

`tatbot ros deploy` builds the stack on the ROS node and `tatbot ros up` starts
it for a named stencil print. `tatbot ros compile` places acquired DrawingBotV3
artwork or an Inkmap design on that print; `tatbot ros draw` locates the page
from the overhead D555 and wrist D405, measures its height by guarded touches
or a wrist-camera gauge, draws, and images the result against the plan.
Stencil tracking can correct strokes for a moved sheet, a numpad trims pen
depth mid-stroke, and a multi-cartridge program lands the arm for each swap.
The stack also registers arms to the overhead camera, calibrates tool tips on
the palette's probe, checks goals against a two-arm collision model, and can
dip a needle cartridge at the palette caps.

### Retired Paths

The earlier drawing path is deleted: `tatbot draw` and the session layer that
grew behind it (`tatbot session`, `tatbot dip`, a Python orchestrator, a Rust
daemon and state machine). So are the PoE scene cameras' tools, surface
reconstruction and five-camera calibration sweep, the contact-microphone
audio stack, the rig-screen viewer kiosk and LeRobot teleop recording
(`tatbot record`).

### Rig, Artwork and Tools

The left arm runs LeRobot policies; the ROS stack never connects to it.
Each arm has one wrist D405; one overhead D555 belongs to the ROS node. Coded
flower-of-life stencil frames encode the print ID and position in the border.
The printed v11 palette (`urdf/palette.urdf`) holds six caps, a probe, a
camera, an AprilTag and the e-stop; its Raspberry Pi relays that button to both
arms as sequenced UDP frames, and a press or 150 ms of silence holds them.

`tatbot drawingbot generate` acquires DrawingBotV3 drawings as frozen metric
paths at physical size; Inkmap defaults to that artwork, and `tatbot research`
runs paired studies of it through `tatbot ros draw`.

### Release Process

Public releases are now cut by one command in the development repository. It
builds the export of a committed revision, scans it for private identifiers,
checks this repository for edits not yet ported back, shows what changes, and
pushes one export commit and its tag. Tests run in this repository's CI after
the push.

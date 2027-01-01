# Tatbot on ROS 2

Tatbot's autonomous drawing stack on ROS 2 Jazzy (`rmw_zenoh`), the only physical drawing path. It compiles acquired artwork into a robot program, registers the page and tools to the arm (`xarm`, UFACTORY xArm 7), and executes strokes, dips, rinses and cartridge swaps.

## 1. Rules for this folder

1. **One implementation per concern.** One arm-owner process (`tatbot_hardware`), one planner (`tatbot_motion`), one e-stop reader, one kinematics source (URDF via Pinocchio and tf2), one executor (`tatbot_session`), one run format. A replacement for one of them may stand beside it behind a launch switch until it takes over; then the old one is deleted.
2. **Only named unsafe states block motion:** e-stop, controller/joint limits, controller collision trip (C31), plan-time depth bound (`safety.max_depth_below_surface_m`), collision guard, tracking stall, measured over-velocity, a first command stepping away from the measured pose, snag/force/probe-overtravel guards, curved hold quorum/contradiction and wrist-gauge tool-match checks, and live-picture/bare-lens checks on pressed ultrasound probes. Calibration adoption (`tatbot_calib`) gates writing new calibrations; routine calibration residuals, freshness, body-observer clearance, and quality metrics are logged or advisory, never motion gates.
3. **Every tolerance names its bench basis.** Tolerances must stay looser than the arm's measured noise (e.g. 1–2 mrad rest sag, ~95 ms feedback lag).
4. **Fresh page pose and height per run.** Overhead D555 (`constellationd` → `tatbot_bridge`) places the page in `world`; wrist D405s (`tatbot_session`; `tatbot_calib.gauge` in calibration) refine in-plane markers and measure local skin height (`~/tatbot-ros/calib/wrist-gauge-<arm>-<role>.json`). A gauge measured with another tool is refused. A tool that slipped in its holder is not detected.
5. **Joint indexing:** joints come from `arm_model.py`, never hardcoded 6-joint indices; keep custom interfaces typed rather than packing JSON into `std_msgs/String`.
6. **Hardware/sim parity:** `tatbot_ink` and `tatbot_motion` import without ROS so the operator node, the simulator and the arm node run the same compile and planning code.

## 2. Architecture

```
operator node                         ros node (aarch64, real time)
─────────────                         ─────────────────────────────────────────────────
tatbot CLI ── role routing ────────▶  tatbot_session (rclcpp orchestrator)
tatbot_ink compile                      │  program → Cartesian plan → CLIK → FollowJointTrajectory
tatbot_calib solves                     │  stroke ledger (JSONL), in-cap marker, continue/land
                                        ▼
                                      controller_manager @ 400 Hz (SCHED_FIFO, pinned cores)
                                        ├─ joint_trajectory_controller (position + velocity FF)
                                        ├─ joint_state_broadcaster
                                        ├─ <arm>_safety_controller (GPIO: e-stop, probe, latch)
                                        └─ tatbot_hardware::TatbotArm (xarm)
                                             xArm SDK · e-stop/probe reader · hold latch · guards
                                      robot_state_publisher (URDF + calibration static TFs)
                                      rosbag2 → MCAP (every run)
palette RPi:   e-stop NC + probe + machine relay ── UDP (EST1/MCH1), rig LAN ──▶ tatbot_hardware
               palette camera (rpicam-still) ── ssh via CLI ──▶ tatbot_calib
camera owner:  visiond (D555) + constellationd ── zenoh bus ──▶ tatbot_bridge → /tatbot/constellation_overhead
rerun-server:  fleet Rerun hub ◀── tatbot_rerun (via tatbot_rerun.start() only)
tatbot bus:    visiond (wrist D405s) ── tatbot/vision/d405/<camera> ──▶ tatbot_rerun, cockpit
```

### Packages

For offline compilation and simulation, prepare the C++ kernels with
`python3 ros/cmake/build.py`. See [standalone builds](cmake/README.md)
for dependencies, C++ consumers and optional robot model support. ROS
installations use their own extensions and record them at startup.

| Package | Language | Responsibility |
|---|---|---|
| `tatbot_hardware` | C++ | `ros2_control` `SystemInterface` on xArm SDK (`xarm_backend`, `sim_backend`, `fake_backend`); owns e-stop/probe reader, 400 Hz `fast_error()` latch, velocity/stall guards, landing, and flight ring |
| `tatbot_description` | Python/xacro | Generates xArm + tool URDF, `ros2_control` tags, and controller YAML (`urdf/xarm7.urdf`; the palettes' and `urdf/rinse.urdf` are their CAD builds') |
| `tatbot_interfaces` | IDL | Custom ROS 2 actions, services, and messages (§9) |
| `tatbot_ink` | Python (no ROS) | Acquired paths → `program.json`: rigid placement, ink bindings, timed chunks, `preview.svg` |
| `tatbot_motion` | Python + C++17 (`_native`, no ROS) | Station geometry, Cartesian stroke/dip/rinse planning, depth-bound check, GIL-free native Pinocchio/Coal/Eigen kernels (CLIK, collision guard, time-law ramp, `surface.unfold`) with [standalone builds](cmake/README.md), workspace keep-outs |
| `tatbot_session` | C++17 (`rclcpp`) | The session that runs the arm, its client and the keypad: page set-up, wrist holds and the curved skin, following the skin (`native/drift.hpp`), ledger, continue/land. Its one Python binding (`src/native.cpp`) is calibration's |
| `tatbot_calib` | Python | Station fix, arm registration, probe/sweep tool tips, `wristcam` hand-eye, `gauge`, `swap`; candidate → `apply`. Also the wrist camera's `inspect` and `views` (`camera.py`) |
| `tatbot_bridge` | Python + C++17 | Zenoh → ROS bridge for what the overhead sees (stickers with the body beside them, head, end effector; `/tatbot/page` for a fixed page), and where the palette stands (`/tatbot/locate_palette`) |
| `tatbot_bringup` | launch/YAML | Launch files (`stack.launch.py`), `config/stack.yaml`, `rmw_zenoh` config, systemd templates |
| `tatbot_rerun` | Python | ROS → Rerun bridge for the Demo tab (`tatbot_contracts.ros_scene`, `ros_status`); display-only, never gates motion |

## 3. Frames

| Frame | Meaning | Source |
|---|---|---|
| `world` | Overhead D555 color optical frame | Camera calibration bundle (`tatbot ros register`) |
| `<arm>/base_link` | Root of `xarm` subtree | Adopted arm registration (or nominal URDF mount) via `robot_state_publisher` |
| `<arm>/tool_mount` | R7's tool bore face, kept by the wrist hub's ports, on link 7 | `urdf/xarm7.urdf` |
| `<arm>/tcp` | Fitted tool working point (cartridge tube end or tip) | Runtime fitted-cartridge record (§6, §7) |
| `page/fixed_<arm>` | The fixed page; +z out of the surface | `tatbot_bridge` (`/tatbot/page` and tf). A page on stickers has the same axes and no tf frame: the session places it (§4.3) and writes it to `page.json` |
| `<arm>/station` | Palette root (the fitted palette's URDF, `docs/palette.md`): probe axis 55.6 mm below ball center | Seen from above by `tatbot ros station`, and by a drawing before it dips (§6) |
| `rinse_root`, `rinse_cup` | Freestanding rinse holder (`urdf/rinse.urdf`, tag 36h11 ID 0) | Seen beside the palette, in the same look |
| `station/inkcap_<size>_<n>` | merged palette v9's 17 cap floors (`L1`–`L3`, `M1`–`M4`, `S1`–`S10`; `config/palette.yaml`) | `urdf/merged_palette_v9.urdf` |

## 4. From acquired DBV3 artwork to skin

### 4.1 Generate and place
`tatbot drawingbot generate` or `tatbot art separate` produces acquired metric paths (`tatbot.artwork/1`); Inkmap (`docs/inkmap.md`) places source art on a body and exports a brief.

### 4.2 Prepare: `tatbot_ink`
`tatbot ros compile` (`ros/tatbot_ink/`) binds paths to resources/inks, checks light-over-dark ordering and dose stats, and writes a deterministic `program.json` + `preview.svg`.

### 4.3 Register: [page.cpp](tatbot_session/native/page.cpp)

`page.source` in `stack.yaml` says how the session finds the page: `constellation`, by the stickers beside the drawing, or `fixed`, at `page.fixed.<arm>` moved by `page.trim`, which every goal reads afresh from the deployed file. A trim on stickers is refused. The surface is a height field over the page (`page.surface.mode: fitted`); a flat sheet is one without curvature.

**On stickers** each step brings the arm only as near as the one before allows:

1. **Clear view.** The arm lifts along the pen and leaves the overhead camera's sight.
2. **From above ([sheet.cpp](tatbot_session/native/sheet.cpp)).** The newest five exposures that show two or more of the sheet's stickers must agree within 2 mm. The session says what is missing after 3 s and then every 30 s. It refuses after five minutes, and once this run has found the page it waits as long as it takes. A limb measured with two sticker patches needs a sticker of each.
3. **Where the design lies.** The first of these that applies: this run's own first set-up; the stickers or the frame the program names (`page.constellation.reference`, `frame`); the limb as `tatbot ros constellation measure --site` measured it; the stickers in view. Refused: reference stickers that do not lie to each other as they did, and a stroke that runs into the edge kept clear round a sticker.
4. **Over the page**, 60 mm high (45 or 30 where that is out of reach), after one more look from above. A sheet that moved or went out of sight is set up again. It moved when a corner of the drawing would lie over 2 mm elsewhere, and further than the stickers in view can be wrong there (1.5 sigma of the reading's own fit, taken at each corner). Where they cannot tell 3 mm, that is no answer.
5. **From close by.** Both wrist cameras look from 80 mm with the tool turned 0, +25 and -25 degrees. A sticker seen from two places is measured, and the overhead's own error comes off the others. One that lies over 25 mm from where the overhead had it means the sheet moved: set up again. With no wrist view the overhead stands alone, and can have the height 9 mm wrong.
6. **The skin's height.** A tool with a wrist gauge gets holds (below). One without gets three guarded touches: refused where `touch.enabled` is off, or when they lie over `touch.known_band_m` (3 mm) apart in height. A scan's touches are its own (§4.5).
7. **Posture.** The whole drawing must be in reach over the skin as measured. `page.json` and a `page` row in the ledger record every sticker, reading, touch and hold.

**On a fixed page** the arm goes to the nominal place, and touches it three times where `touch.enabled` is on.

**Holds ([skin.cpp](tatbot_session/native/skin.cpp)).** `wrist_1` reads the skin under the tip at up to `page.surface.warmup_holds` places, spread over what is still to draw: from the page's middle outward, the next stroke's start last. At each the pen stands `touch.start_above_m` over the skin while `page.surface.frames` depth frames are read, pooled `page.surface.pool` at a time. Where they show no skin, or disagree by more than `page.height.gauge_spread_m`, it looks 4 mm to one side, then to the other. The fitted curve is the skin the strokes follow: the stickers say how the page lies, the holds how high it is. A stroke that starts over 20 mm from every hold gets one more first (35 mm at the pace `balanced` or `fast`).

The arm hides stickers from the overhead camera while it reads the holds. Where those left in view cannot say whether the sheet lay still, the arm goes up out of the way and they are asked again. A hold's look that reads over 5 mm (12 mm at the pace `balanced` or `fast`) from the one before, while the sheet lay still, counts for nothing.

The holds are thrown away and the page is set up again when the sheet moved meanwhile, when the next stroke's start did not read, or when ([hold_checks.cpp](tatbot_session/src/hold_checks.cpp)):

- too few read: all of one or two are needed, two of three, three of four or five, and 60 % of more;
- those that read lie on one line, where the planned ones did not;
- two of them stand further apart in height than 5 mm plus 1.25 times their distance;
- one lies off the skin through the others by more than 8 mm plus 0.35 times the distance to its nearest.

The gauge has to be measured with the tool that is fitted; another one is refused.

**Heading.** The program's `page.heading_deg`, within `heading_tolerance_deg`, is tried both ways along its axis. Without one the session looks for a heading, first with 15 mm of extra clearance and room left in the last joint, then without. Where something is in the way the tool turns up to 180 degrees.

**Set up again.** The arm lifts, leaves the overhead's sight and waits until the sheet lies still, for as long as that takes, with a line every 30 s; `land` ends it. Every set-up of a run starts from the first one's stickers, so errors do not add up. A stroke that stops more than three times at one place is refused. After five set-ups at one place without the pen going down, a person is asked, and `continue` gives five more.

**Resume.** On stickers the page is found on the same stickers and the height is read afresh. A fixed page is kept for the same tool and calibration, and touched again for another. A run whose page came from another `page.source` is refused.

### Relay installation

`tatbot ros relay-install --machine` installs both the machine switch and the
[DP100 client](../rust/tatbot-relay/src/supply/mod.rs) used by
`tatbot ros supply` and rig sleep/wake. Update this unit before using those
commands with an older installation. Bench control also requires the installed
[machine hold](tatbot_session/src/machine_hold.cpp) on the arm node.

### 4.4 Execute: `tatbot_session`

The session is one C++ program, [native](tatbot_session/native/main.cpp), with no Python in it. It owns one
`rclcpp` node, its threads and shutdown. [app.cpp](tatbot_session/native/app.cpp) takes one Draw or Touch
goal at a time and is the only one that lands. [draw.cpp](tatbot_session/native/draw.cpp) goes through a
program's ops (`stroke`, `stipple`, `probe_fan`, `dip`, `tool_change`), writes the ledger and retries a stroke
from its measured design arc. [arm.cpp](tatbot_session/native/arm.cpp) is the only sender of trajectories: it
asks the driver for a guard before the arm sets off, and reads from the controller's feedback when a
trajectory began. What a program asks for and the session cannot do is refused by name before any motion.

The [C++ client](tatbot_session/src/client_main.cpp) handles draw, touch, land, decide, cancel, wake and
status. `inspect` and `views` start [tatbot_calib.camera](tatbot_calib/tatbot_calib/camera.py), which plans
the views and asks the session for each move. A verb exits 0 when it did its job, 1 when that failed or was
refused, 2 on bad arguments, 5 with no stack, 6 with the arm busy, and 10 when the run waits with another
cartridge fitted.

The [action servers](tatbot_session/src/session_ros.cpp) accept Draw, Touch and Land goals and serve Decide
and machine pulse requests. The [machine link](tatbot_session/src/machine_link.cpp) keeps the command
heartbeat and expires calibration pulses by itself; the arm stays reserved until the machine is off, also when
a renewal is refused. The [bench hold](tatbot_session/src/machine_hold.cpp) uses the same link and stops when
its control pipe closes, its deadline expires, or switch feedback goes stale. Stack and run recordings use the
`rosbag2_transport` recorder directly with the MCAP `zstd_fast` preset.

**What starts it.** The [launch file](tatbot_bringup/launch/stack.launch.py) starts the same stack on
every hardware (mock, fake, sim, real). It lays the operator's arguments over
[stack.yaml](tatbot_bringup/config/stack.yaml), renders the arm's description
and the controllers' parameters, and writes all three into the stack's run:
`stack.yaml`, `robot_description.urdf` and `controllers.yaml`. Every node reads
these copies. The session takes the arm from the description beside its
`stack.yaml`, and its motion settings from the installed `motion.yaml` unless
its `motion` parameter names another file.
The controller manager loads the driver when it takes the arm's description. With
rmw_zenoh before 0.2.11 it can lose a wakeup and sleep for good before that, about
once in 400 starts on an ARM computer. It says every second that it waits, so the launch ends
one that has gone silent and starts a fresh one, once (`manager_stuck` in the
stack's `run.jsonl`, and a line in its journal).
The [C++ startup client](tatbot_bringup/src/activate_controllers.cpp) loads,
configures and activates the joint state broadcaster, trajectory controller
and safety controller in order. Each switch is strict. One executor and four
service clients handle the whole sequence so that the startup process never
tears down a client between requests. If a reply is lost, the client replaces
itself with a fresh process, up to three in all, which goes on
from the states the manager lists. On a refusal, or a third lost reply, it exits
unsuccessfully without starting the next controller. The launch starts the
session only after a successful exit: the trajectory action server can be
visible while configuration is still in progress. If activation fails, the
launch shuts down and reports failure.
The [bridge](tatbot_bridge/src/bridge_main.cpp) and the session are C++ alone.
The palette locator, the optional arm-state and overhead logging, ultrasound and
Rerun are Python nodes of their own.

[mock_check.py](tatbot_bringup/scripts/mock_check.py) brings that launch up on
mock or fake hardware in a graph of its own and checks the controllers, the
joint rate, the safety states and a small trajectory.

Each arm has one C++ [SessionControl](tatbot_session/include/tatbot_session/control.hpp).
It arbitrates Draw and Touch goals, idle actions and Decide requests in ROS and simulation.
A pending Land keeps the arm reserved as the goal finishes. A waiting session takes
a decision only during that wait. Callers can withdraw until the decision is taken,
then wait for its actual outcome.

**A stroke.**

1. A dip, where the needle is dry (§6), and one more hold where the skin is not measured near its start.
2. The pen goes over the start with the machine off. Where the arm cannot follow the way straight over the skin, as from a wrist near its singularity, it goes up, by a joint move to the posture the page was set up in, and down from there. What stands in the way is never gone round like that: refused. On stickers a wrist picture there moves the stroke along with the sheet, or has the page set up again.
3. The machine comes on and the switch confirms it.
4. The stroke is planned over the fitted skin and checked for depth and collisions. A `sent` row is on disk before the pen goes down.
5. The machine goes off. A `done` or `aborted` row says how far the stroke came and holds the line as the encoders measured it.

**Joined strokes.** The arm goes from one stroke into the very next without a stop when both use the same resource, the ink reaches through both and strokes leave the skin moving (`draw.ends: fly`). The next one is planned while the first is drawn, and planned again when the sheet moved more than `page.track.replan_m` meanwhile. On stickers this also takes `page.track.hover_stop` off, as the paces `balanced` and `fast` set it for a program of markers alone. Two parts of a line that the compiler cut are never joined. A next plan that is late or refused leaves the pen up.

**What ends a stroke early.** The arm stops, the machine goes off and the pen lifts.

- **The skin ([follow.cpp](tatbot_session/native/follow.cpp), [docs/tracking.md](../docs/tracking.md)).** The sheet slid past `page.track.stop_m`, turned or jumped, the skin stands past `page.surface.rigid.skin_stop_m` over its fit or `skin_stop_under_m` under it or slopes away from it, or neither is seen for 1.3 s. Every leg of the way to where a stroke starts ends when risen skin comes near the pen, or stands where the way would end. While the pen stands low and waits, for a way to be planned or for a sheet that no way leads clear of, it goes up when the skin comes near. The paces `balanced` and `fast` allow a longer slide and turn. They widen the limits on the skin, and on how long nobody sees it, only for a program of markers alone. One picture that shows skin or sheet away from its place is enough. With the pen up, new ones say whether the stroke goes on where it stopped, or the page is set up again first.
- **The wrist camera.** Its newest picture is 2.5 s old: the pen waits off the skin until pictures come again, and goes on by itself. After a minute and a half a person is asked.
- **The needle.** Ink that runs out, a dip that is asked for with the keys, and a machine that stops running end a stroke too. It goes on from there after the dip, or once the switch answers. What still needles were dragged over does not count as drawn.
- **A snag.** The needle comes out along itself at once. The first time the op begins again, the second time the page is set up again, then a person is asked.
- **Any other latch** waits for a person.

**Depth.** `pen.mode: ride` holds the TCP `pen.ride.fraction` of the stroke over the skin: 0.425, or 1.7 mm on a 4.0 mm stroke. `press` presses the tip on. The keys trim it in steps of `pen.trim.step_m` up to `pen.trim.limit_m` either way, and a needle never more than `page.surface.rigid.trim_stop_m` (2.5 mm) deeper than its plan. The trim belongs to the cartridge: it is kept across set-ups and on resume. `page.surface.rigid.skin_follow_m` lets a marker rise with skin that swells, never under its plan. The pen stays square to the page while the skin's normal is within `page.surface.pen_lean_deg` of it, and leans no further than that takes. Every hold records `skin_saturated_share` and `skin_no_depth_share` in `page.json`: how much of the skin was too bright, and how much gave no depth.

**Depth hold (`pen.trim.hold`).** Once for a cartridge, before its first stroke and its first dip, the pen stands over the next point it will draw until a person has set its depth: Fn+S lowers it, Fn+W lifts it, Fn+X goes back to where the hold began, Fn+E takes the trim, and the strokes draw at it. A needle holds on the substrates `hold.substrates` names, any pen that meets the skin when the run asks (`tatbot ros draw --depth-hold`, the program's `depth_hold`). A rehearsal never holds. It starts at `hold.start_m` unless the run has a trim (`--trim-mm`, or the one a resumed run was left at), and the keys take it as far up as `hold.up_limit_m`.

- A pen with no machine (a felt marker) holds in `touch`: at its own stroke height, so that it is lowered until the tip touches.
- A needle holds in `preview`: the relay has confirmed that the machine is off, and the tube stands `preview_lift_m` (1.0 mm) over where the strokes would ride, never nearer to the fitted skin than the needles reach plus `preview_clearance_m` (2.7 mm): 6.7 mm for a 4.0 mm cartridge. It shows the trim and never touches.
- A `depth_hold` row says `holding`, then `taken` with its trim, or `left` with what moved: then the page is set up again and the hold begins again, at the trim it was left at.

**Waiting for a person.** The machine goes off first. `tatbot ros decide` answers.

- `latched`: the arm stopped by itself. `continue` is taken only with the e-stop released, no controller error, the same tool on and the arm where it stopped. With no answer for `session.resume_timeout_s` (300 s) it lands. After an e-stop it lands at the release, and `continue` is refused, unless `session.estop_release` is `decide`.
- `pause`: something has to be put right first: a machine that does not start, a sheet that is set up again and again, an overhead camera that was moved. For that camera only a typed `tatbot ros decide continue` is an answer, no key. The arm then looks from 300 mm first (200 where it cannot stand higher), no page holds before the wrist cameras have read two of its stickers, and he is asked again when the watch reads its own limit more.
- `uncertain`: the session ended while this op was drawn. Look at the skin, then `redraw` or `skip`.

A cancelled drawing leaves the arm where it is, holding. A Touch goal that latches is refused; with nothing running, `continue` frees the arm and `land` lands it.

**Landing.** The machine goes off, the tip lifts along the skin's normal to at least 40 mm, and the arm goes to its rest. Over a limb that is known all joints swing straight there, when that keeps clear of the skin and the room and takes the tip no lower. Otherwise it goes straight up to where it rests or higher, across, and straight down. After a snag the needle first comes out along itself. A landing is refused while the tool may stand in a cap, with a controller error, and with the e-stop pressed or silent. During a goal, `land` said with the button pressed is done at the release. A tip that could not get 20 mm off the skin holds there, because the way home would sweep it across. After a look at the needle a second `tatbot ros decide land` lands from there. Off the skin, but with no way home that keeps clear of the skin and the room, the arm holds there and says how to go on: clear the way, or take it round with `tatbot ros touch --move`.

**Over a limb ([limb.cpp](tatbot_session/native/limb.cpp), `Moves::clears`).** Skin that nobody measured is not clear: the holds measure a narrow strip, and on a limb's side the crest stands higher beside it. So a way through the air goes straight up from where the tip stands, anywhere at or over a ceiling, down over the arm's own rest, or low over the measured strip and 20 mm beside it. The ceiling is 60 mm over the highest that the limb can be: the highest of the strip, the page and the stickers' corners, and from there on up as round as a limb of 150 mm radius with the slope it has there. A limb also climbs along itself, past what was seen: a way that swings more than 10 cm aside of the line between its ends goes 6 cm higher for every 10 cm more. The way home goes up to it first, and where no limb is known as far up as if the pen stood square on one, 60 mm at least: a lone touch may stand on a limb that nobody told of. A single touch or move whose straight way is not clear goes up, across and down too, and is refused where it would end under the ceiling on skin that nobody measured. Before a page is set up the stickers that the overhead camera saw in the last minute say how high something stands: touches, moves and landings go over that as well, and nothing is refused for where they end. The session keeps where the limb lies until the arm has come to rest, in `limb-<arm>.json` beside the runs: a session that starts with the arm in the air reads it, and lands nothing while that file cannot be read. When no limb lies there any more, remove the file.

**Pen-up ways** are checked against the room's keep-outs, the arm itself and the palette. The palette stands where this goal saw it. Before that it stands where `~/tatbot-ros/calib/station-guard-<arm>.json` puts it, which calibration and `/tatbot/locate_palette` write. Without that file there is no palette. A file that says nothing usable refuses every motion and landing, until `tatbot ros station` writes it anew or a drawing sees the palette. The event `in the way: ...` names what the ways keep clear of, and when the palette was seen there. A way refused for a palette that this goal has not seen says so, and what helps. A dip needs a look of its own goal. The fitted tool counts as capsules, which reach past its end by its radius there. Only against the touch probe's own collar and body, and only under the driver's probe guard, does it end flat, as it really does, because a touch on the palette's ball ends close over them. The clearance is 10 mm either way. On a person (`works_on: person`, else the substrate `human_skin`) a way that would come nearer than 50 mm to their body goes over the top when that leaves more room. The body never stops a way.

### 4.5 Review
Every run writes `~/tatbot-logs/ros-draw/<run-id>/` (`meta.json`, `console.log`, `run.jsonl`, `ledger.jsonl`, `program.json`, `motion.yaml`, `page.json`, an MCAP bag in `bag/`, `track.jsonl` with every reading of the skin on stickers, `imaging.json` for a scan, and `goals.jsonl` where `session.goal_log` asks for it). The launch writes the log root, the node name and the build into `stack.yaml` as `runs`; the session refuses to start without the first two. A Touch goal has its folder under `ros-touch/`, with `touch.json`. Wrist frames are not stored. A resumed drawing goes on in the same folder, with a bag of its own for each resume (`bag-2/`, `bag-3/`). The bag is zstd-compressed and holds the arm at 400 Hz, tf, page, events, goals, the overhead camera's picture at 1 Hz with a lossless depth frame every 10 s (`tatbot_bridge overhead_log`, real hardware only) and the probe's raw lines, not its picture (the scan converter rebuilds it). When a drawing ends, finished or not, `tatbot ros draw` adds what was laid down beside what was sent: `dose.json` (pokes per millimetre), `passes.json` and `drawn.svg`. If that fails, the last line of its own log says why (`tatbot logs last ros-cli`), and `tatbot ros drawn <run-dir>` writes them by hand. `tatbot ros replay <run-id>` plays a run's bag into Rerun in its own ROS domain beside the live stack: `<run>/replay.rrd`, then the fleet viewer as `replay-<run-id>`. `tatbot ros scan-report <run-id>` turns a probe run into a scan under `<run>/scan/`, kept even after the bag is pruned (`scripts/scan_report.py`). It writes `summary.json`, `volume.nrrd` for 3D Slicer and a single-page `report.html` showing a contact verdict, each kept B-mode frame placed in 3D, compounded echoes with cuts, the limb's overhead surface and a timeline. `--list` names the newest probe runs. The CLI copies it here, rate-capped, and refuses while a draw or touch runs. The kiosk's **History** shows the same scans among every run the arm made: `tatbot ros history` lists each scan, drawing, tattoo, calibration and experiment with its site, length, end and the calibrations it used.

**Scans (`native/probe.cpp`).** The lens never goes down without a live picture of the fitted head, nor on one that shows skin
while it hangs in the air. When the pictures stop, the arm lifts off and the scan ends. A pass is a `probe_fan` op: a look round
for the best angle, which goes into the ledger as an `aim` row, or taps at the angle a look found.

- Every pass is planned, and checked for depth and collisions, before the skin is first touched. The depth is that of the lens's
  lowest edge, by the tool's sheet. The lens is turned within the program's tolerance until all passes clear; with no such turn
  the scan is refused.
- The skin is touched before a pass with no touch within 20 mm of its first spot, after a pass that lost the skin or that nobody
  can judge, and where the stickers say that it moved or do not say where it is. The page then lies at the mean height of its
  touches, tilted as it was found.
- The stickers are read once more as the last thing before the lens goes down, because it hides them then. Skin that moved since
  the pass was planned is touched, and the pass planned, again. The first touches take a minute, and a person sinks 2 mm in it:
  skin that moved more than 1.5 mm meanwhile is touched once more at the pass's own spot, whose last touch is then the page's
  height. When it moves that much in a single touch, or stands 5 mm over or 10 mm under where it was last touched, the page is set
  up again.
- A look that found no angle, or one the arm cannot reach, leaves the taps as the program wrote them.
- On a page nobody touched yet, and over a gel pad at every touch, the lens comes down under the tip-lag guard from as high as it
  stood, up to 60 mm, not fast enough to reach the thickest pad (40 mm) before the guard feels. A trip more than
  `touch.face_start_above_m` over the skin as the cameras or `stack.yaml` told it may be a joint's friction: the lens goes 20 mm up
  and comes down again, slower. A second one at the same height ends the scan: a gel pad the program does not name, most likely.
- The picture tells skin from air at a point only if it showed air there before, with the lens held in the air: gel that stays on
  the lens looks like skin everywhere. If it does not tell, the skin is where two or three trips agree. A slow way down starts
  6 mm higher then, because a guard that is armed on the skin trips far too deep.
- A lens that shows skin in the air before a pass, but hears nothing deep, has gel on it, or something without a deep echo came up
  to it. The stickers say which. Without them, and after such a pass on which no line heard deep, the skin is touched again.
- **A gel pad on the skin** (`page.constellation.pad`, 10 to 40 mm). The page is then the pad's top: every height, the touches, the
  presses and the depth bound count from where the lens met it, not from the skin under it. A touch goes half way through the pad
  at the most, so a pad that was left out or slid away ends the scan before the bare skin. Without stickers it is touched before
  every pass, because a pass flies without a guard and another pad may lie there. The lens rises at least 20 mm between
  places, because a pad squashes and sticks and 5 mm dragged it along. Before the first touch the lens shows in the air that no pad
  sticks to it, because then its picture looks the same in the air as on skin. A lens that rings nearly as deep by itself as the
  pad is thick cannot show it: the convex head rang down to 15.6 mm, so under it a pad has to be 18 mm thick. Depths in the
  program stay depths under the skin: the receiver is asked to look that much deeper, and an echo is looked for that much farther
  from the lens.
- Refused before the arm moves: `--rehearse`, a look at more than one spot, any motion but `roll`, `sweep` and `wobble`, and a gel
  pad with `touch.enabled` off.

After a complete draw, `tatbot ros draw` announces completion on stdout before inspection or landing. Post-draw inspection, rest exits and landing follow these rules:

- **Substrate defaults:** on practice substrates (such as `silicon_skin`), `tatbot ros draw` runs post-draw wrist-camera inspection (`client inspect`, far views plus close-up holds) before landing unless `--no-inspect` or `--rehearse` is passed. On `human_skin`, it skips inspection and lands immediately unless `--inspect` is passed for far views; direct `tatbot ros inspect` / `client inspect` on `human_skin` also skips close-up holds unless `--closeup` is explicit.
- **Views (`tatbot_calib/camera.py`):** `inspect` and `views` load the collision guard or refuse. Every leg is a Touch goal in view mode, so the session flies it, holds the arm's lease and answers a stop. Each leg is planned first with the tool and the wrist checked against the page, the skin and the workspace. A tool standing low lifts straight up before anything else. A view with no clear way there is left out and named in `meta.json` or `views.json`.
- **Close-up holds (`closeup.holds`):** spread over the drawing by farthest-point sampling. On a curved surface they group into yaw bands (`0`, `+105`, `-90` degrees), and a turned hold that does not clear is tried again unturned.
- **Frames** come from `visiond`'s wrist socket (`tatbot_calib/owner_camera.py`). Nothing here opens a camera.
- **Landing (`client land`):** sends the session's `Land` goal, which plans the way to rest. An arm already landed answers ok.

## 5. One arm

The sole drawing arm is the UFACTORY xArm 7 (`xarm`), defined by `config/arm-models/ufactory-xarm7.yaml`, `config/arms.json`, `config/xarm-kinematics.yaml`, and `urdf/xarm7.urdf` (joint 7 limited to ±108° for the wrist cameras' cables).

## 6. Ink and dipping

- **Dips ([needle.cpp](tatbot_session/native/needle.cpp), [dip.cpp](tatbot_session/native/dip.cpp), [palette.cpp](tatbot_session/native/palette.cpp)).** A tool with `ink.mode: real` dips in the cap that `config/palette_load.yaml` declares with its ink and level. It dips before its first stroke in every goal, then where the program says. Fn+E asks for a dip at once and has every later one come sooner, Fn+Q later. From then on the cartridge also dips where what is left of a dip does not reach through the next stroke, and leaves out a dip that is not due yet. The aim is the station touch, moved with the palette as the overhead sees it in this goal. A palette that leans over 8 degrees is refused, and one that moved over 2 mm, turned over 1 degree or leaned over 1.5 degrees since the touch has to be touched again. Needles whose length was measured go 1.5 mm into the ink, unless the program names a height. The tool enters and leaves along the cap's axis. A dip into ink with the machine running lowers the cap's level in the file by the datasheet's `dip.uptake_ul`. Markers with `ink.mode: cartridge` never dip.
- **Rinses.** A `tool_change` between two inks on one cartridge (`activation.method: rinse`) is a dip into the water of the freestanding cup (`rinse_root`, tag ID 0), which must be seen in this goal.
- **Cartridge swaps.** The fitted cartridge and its tip are runtime state on the `ros` node, laid over `config/workspace.yaml`. At a `tool_change` to another cartridge the arm lands and the run waits. Fit it, then `tatbot ros cartridge fit <tool>`, `tatbot ros calib cartridge` and `tatbot ros draw <program> --resume <run-id>`. Where Fn+Enter on the station keyboard confirms the new cartridge, `tatbot ros draw` takes these steps itself.

## 7. Calibration: the palette station

[Rig-only setup](../docs/palette.md#calibrating-the-rig-with-the-palette) (`tatbot ros setup --rig-only`)
jointly fits the D555 to moving wrist tags and the stationary palette as measured by both D405s.
Keep the palette still. Setup checks the fit against reserved wrist poses, a third stereo heading and a fresh
overhead measurement after landing. Use `--verify RUN` only to diagnose accuracy at a second location.
A holder and page are optional.
It selects the station procedure by fitted tool and adopts passing camera measurements.
The small palette supports convex ultrasound and markers. Tattoo pens require the ink-cap palette with its camera.

The individual commands in `ros/tatbot_calib/` measure different parts of the rig.

- `tatbot ros register`: arm base in overhead D555 `world` (`~/tatbot-ros/calib/arm-registration-xarm-current.json`).
  Joint registration and verification fit the local tag plane to the median of five native depth frames from each stationary wrist camera. Each pixel needs at least three nonzero returns. The usual plane and stereo checks still apply. For a noncontact comparison, `tatbot ros register --palette-headings` records the same measurements or a refusal per camera in `returns.jsonl`. The `depth_pairs` count in `approach.json` reports how many holds yielded both planes. Completing a capture does not certify registration.
- `tatbot ros station`: live palette and rinse-holder pose. On real hardware this fix, and each one the session asks of `/tatbot/locate_palette`, goes into `~/tatbot-ros/calib/station-guard-<arm>.json`: where the next goal keeps clear of the palette until it has seen it. `tatbot ros calib run` moves it there to where its first touches found the ball, in height only with a marker, since the overhead camera is a few millimetres out.
- `tatbot ros calib run` / `sweep`: tool TCP from the palette probe or 64 MP palette camera sweep.
- `tatbot ros calib wristcam` / `gauge` / `swap`: wrist D405 hand-eye and `wrist-gauge-xarm-<role>.json` depth fit.
  New wristcam gauges set `independent_hand_eye`. The palette fit supplies `mount_from_camera` for scene points and sticker rays. The observed pen end supplies `tip_cam_m` and the cone origin for clearance. A cartridge swap measures the change from that end while preserving the camera transform. Older files retain their legacy projection until a fresh wristcam calibration is adopted. The candidate reports final reprojection RMS on retained and all poses, leave-one-out RMS on retained poses, and the observed tip residual when available.
- `tatbot ros views --label wrist-check --depth --frames 15` captures both wrists at one pose, every frame with its depth beside it. Use `--no-wake` to preserve an existing pose before capture and `--hold` only when continuing the session.

On the small palette, `tatbot ros setup --only tool` measures a felt marker in the default R7 V8
[marker mount](../docs/tools.md#press-mode-marker-mount). The side of its nib meets the probe ball
(`calib run`, the length kept), then each wrist camera looks at it (`calib wristcam`).

The marker's length needs the contact-free sweep on a palette with a camera. With the marker fitted
and the palette tag visible to the overhead camera, run
`tatbot ros calib sweep`. A sweep with at least two retained tilts measures
tip length as well as lateral offset. Review the candidate and adopt the full
fit with `tatbot ros calib apply --run <run-id> --derive-gauges`. This also
updates the gauge tip vectors through the existing wrist-camera hand-eye
records. Check the fitted tip and gauge state with `tatbot ros cartridge status`.

### Convex wand swaps and commissioning

After recording a wand swap with `tatbot ros cartridge fit`, use
`tatbot ros cartridge status` to inspect the installed tip, source and station touch.
Imaging needs a live stream and a coupling check. A straight contact sweep
also needs target tracking and guarded surface touches. A rotating fan needs a
separate beam registration to place its images. Lens contacts alone establish
neither coupling nor image alignment.

For an already fitted lens, use **`tatbot ros calib verify`** with the probe
stack up. It reuses the installed arm registration and reads the palette
afresh. The first slow center hit screens height against the overhead fix
(4 mm limit). Two repeats check the three heights for a spread within 0.6 mm.
An early strike or failed approach stops the check. A pass reports upright
repeatability only. The run writes `convex-check.json`, leaves the live
station and tip untouched and issues no scan clearance. The contact-free
`calib cartridge` sweep is for pens.

For an independent cross-check with the wand already mounted, leave the
palette in place and run these noncontact measurements followed by verification.

```sh
tatbot ros calib wristcam --ball-reference --camera wrist_1 --adopt
tatbot ros calib wristcam --ball-reference --camera wrist_2 --adopt
tatbot ros calib verify
```

Each camera independently follows the paired wrist route. The planner
checks the entire route, including transit and landing paths. All 21 views
must be captured before fitting, and the two schedules must match. Only
the optical ball observation is installed.

The palette need not stand level. Its tag gives its whole pose, and a
calibration works square to it at any lean up to 45 degrees that the arm
can reach. Only a dip needs it within 8 degrees of level. When the
palette leans more than that, the overhead's depth must show the floor
level: a floor that leans too means the overhead camera has moved since
it was calibrated, and the fix is refused in those words. The overhead's
depth and the palette tag's corners can still put the palette at two
heights, over 4 mm apart. A probe head then finds the height itself:
`calib run` and `calib verify` start above the higher reading and come
down until the ball trips, no further than 4 mm under the lower one. The
wrist cameras hover from the higher reading too, but their height can be
5 mm off however small its standard error, because the arm's tilts err.
A felt marker starts between the two readings and steps down once. Its
sideways passes then measure the ball's top. A pen, which must know the
height first, is refused.

The camera mounts, depth gauges, station touch and wand length
stay unchanged. While either wand observation is fresh, verification
requires its matching partner to report an independent length. Check
`independent_check` in `convex-check.json` for a length or the reason it
was unavailable.

Alternatively, marker commissioning with
`tatbot ros setup --rig-only` retains each adopted wrist camera's free
palette-tag fit projected to the ball via the confirmed tag seat. Leave the
palette in place during the swap. At the start of the wand run, both
observations must be within ten minutes, from distinct runs and camera
serials, with unchanged registration, joint offsets, palette and tag seat.
Both cameras' views are fitted together to one tag. The pair is refused when
a tag each fits them over 1.25 times better than one tag for both, or when the
ball's height has a standard error over 2.5 mm (each view left out in turn).
The check projects the ball through each trigger's
mount frame and accounts for lens curvature. A difference from installed
length or spread over 1.5 mm fails verification. Missing or incompatible
references are reported as unavailable. This estimate shares arm kinematics,
fixture geometry and assumed lateral seating. It never supplies a fit prior
or an adoptable length.

Use `tatbot ros setup --rig-only` to commission a changed rig. The upright
lens routines also stop on a first-hit height discrepancy. Check registration
and seating before retrying. Only the explicit inclination experiment allows
an unknown axial extension through that screen.

For a convex ultrasound wand, upright yaws alone cannot separate the length
of the wand from the height of the probe ball. An upright lens fit preserves
the installed length on adoption, including candidates from older runs.
The convex paths place the station obstacles and rehearse the sequence before
probing. For inclinations they screen the extension range, plan all arcs
including the final holdout at a feasible height and repeat the checks after
the first hit and centering. Each actual approach is checked from live joints.
When a full contact solve returns, `convex-poses.json` records residuals by
pose, uncertainty and sensitivity to pose bias even if the fit is rejected.
A slow height search and a nine-point vertical grid center the wand without
a lateral push. The final search step can aim 4 mm below the camera prior
within the same guarded floor. `--station-only` then locates the ball through
the installed tip with seven upright contacts. A full upright run repeats
that arc at three more headings for a separate XY candidate. At rotated
headings the narrow-axis offsets shrink from ±4 to ±3 mm. A missing or
refused arc leaves the live touch unchanged.

The linear head (`face_kind: flat_lens`) has a softer face, so its
`tatbot ros calib run` makes four light touches and no more: the middle, near
each end of the array, and the middle again. They give the lean along the
array. The length also needs the ball as both wrist cameras saw it within the
last ten minutes: run `calib wristcam --ball-reference --camera ROLE --adopt`
for each camera first. The second one says where both put the ball and how
well its height is known, which is how well the length is: the three pairs of
December 2026 on this route gave 1.4 to 2.0 mm. Without that pair the run
measures the lean alone. A flat face shows no middle, so the tip across its
axis stays the installed one.

`tatbot ros setup --only tool` runs that whole sequence for the fitted head:
it starts the stack if it is down, takes both cameras' views of the ball,
touches, adopts the tip only when the length was measured, and lands. For a
convex head the touches are `calib verify`, which leaves the installed fit. No
sticker, page or holder takes part. The kiosk's `calibrate` runs this command.

With the palette visible and the convex head fitted, the experimental
`tatbot ros calib run --convex-tilts` uses the guarded vertical touch path.
It does not run during `setup` or `--station-only`.

1. The overhead height and centering grid guide the approaches. Each heading
   supplies seven upright contacts followed by five inclined contacts.
   Relative yaw and inclination in degrees are (0, +22), (−30, −22),
   (+30, +22) and (+60, −22).
2. The solve uses the recorded mount frames to estimate the apex, ball center
   and scan radius without a height prior. It assumes the lens is aligned
   with the mount and retains the datasheet elevation curvature. A wand
   leaning in its jaws can have a contact apex offset from the beam center
   even with small residuals. This procedure cannot calibrate beam alignment.
3. Each group is omitted and predicted in turn. Five additional contacts
   at −11° independently check the result. Incomplete arcs, early triggers,
   predictions outside the lens, coordinate uncertainties over 1 mm,
   fit or held-out RMS over 0.6 mm or tip changes over 1.5 mm when omitting a
   group prevent a candidate.
4. A second solve removes the mean miss from each arc and keeps the
   upright mean to anchor height. A tip shift over 1.5 mm blocks the
   candidate. This detects sensitivity to pose-dependent offsets. It
   does not correct them or rule out other shared model error. Adoption
   rechecks the recorded limits, including this shift from version 2 onward and
   the independent verification and all eight holdouts.

5. The solver replays each upright arc's center trigger with the proposed
   tip rounded to installation precision. Both the replayed ball heights and
   the fitted ball must agree with the original overhead fix within the
   station screen's 4 mm. A mismatch leaves a diagnostic
   `convex-station-replay.json` and no candidate. Adoption recomputes this
   check from the saved mount rows. Older inclination records without replay
   evidence can only be used with explicit `--across-only`. A replay checks
   consistency at the original placement. It cannot replace a live touch.

Review `report.md` and `candidate.json`. The run leaves the fitted tip and
station touch unchanged. After explicit `tatbot ros calib apply --run <run-id>`,
run `tatbot ros calib run --station-only` to measure the station through the
new tip before wrist camera calibration.

## 8. Safety behavior

- **E-stop (`tatbot_hardware/src/estop.cpp`, `docs/estop.md`):** 100 Hz `EST1` heartbeat (serial `/dev/tatbot-estop` or the UDP relay of the fitted palette: the palette Pi's, or the station's Pico). Press or >100 ms silence (>150 ms UDP) latches hold in `TatbotArm` and cuts the machine relay (`MCH1` → GPIO22 LOW); releasing it never goes on with a program or starts the machine. With `session.estop_release: land` a program it stopped lifts the pen and lands on release, also when `land` was said while it was still pressed; after a cancel the arm stays latched where it is.
- **Faults & limits:** `TatbotArm::write()` checks `Backend::fast_error()` every 400 Hz tick; controller errors never auto-clear (`clean_error`/`motion_enable` on explicit wake only). The planner (`tatbot_motion/src/plan.cpp`, `check_depth_bound_*`) refuses any stroke deeper than `safety.max_depth_below_surface_m` (`0.005` m).
- **Recovery (`Decide` service):** After a latch or pause, the operator sends `CONTINUE`, `LAND`, `SKIP`, or `REDRAW` (`tatbot ros decide`); a tool latched in an ink cap first comes out along the cap's axis.
  Every landing requests machine power off before checking whether the arm may lift or land.

## 9. Interfaces

Custom interfaces (`tatbot_interfaces`):

| Name | Kind | Summary |
|---|---|---|
| `Draw` | action | `{program_json, arms[], from_op, run_id}` → `{done, skipped, uncertain, run_id, run_dir, message}` |
| `Touch` | action | `{mode: SINGLE\|PAGE\|MOVE\|VIEW, arm, start_pose, direction, max_travel_m, speed_m_s, guard, prior_distance_m}` |
| `Land` | action | `{arms[], clear_of_skin}` → `{landed[], message}` |
| `Decide` | srv | `{arm, decision: CONTINUE\|LAND\|SKIP\|REDRAW}` → `{accepted, reason}` |
| `LocatePalette` | srv | `{shots, timeout_s}` → `{ok, message, record_json}`: where the palette stands now, as calibration's `station.json` |
| `Event` | msg | `{stamp, arm, kind, op_id, run_id, text}` |
| `SafetyState` | msg | Per-arm e-stop, probe, latch, guard, landing, controller error, machine power (`MCS1`), and `rt_period_max_ms` |
| `Page` | msg | The fixed page's pose, covariance and source, from `tatbot_bridge` |

Standard interfaces: `sensor_msgs/JointState`, `tf2`, `control_msgs/FollowJointTrajectory`, `geometry_msgs/PoseStamped`, `sensor_msgs/Image`, `sensor_msgs/CameraInfo`.

## 10. One drawing path

This stack is the only one. Bring no older drawing program, arm, teleoperation or LeRobot code back from git history.

## 11. Depth

- **Overhead D555 (`visiond` + `constellationd`):** Lifts site markers onto aligned depth for page pose and move/rise watch.
- **Wrist D405s.** `visiond` is the one program that opens them, both at 1280×720. The session, calibration, `inspect`, `views` and `tatbot vision capture` read its socket. Each depth capture records its own optics, profile and frame rate.

## 12. Build and run

`tatbot ros <verb>` (`rust/tatbot-cli/src/ros_runtime/`) operates on `~/tatbot-ros` on the `ros` node over SSH (or locally there):

```
~/tatbot-ros/
  repo/        checksum-synced tracked ros/ config/ urdf/ scripts/ python/tatbot_contracts/ rust/visiond/config/ AGENTS.md
  build/ install/ log/   colcon (--symlink-install)
  deps/        FetchContent cache (xArm C++ SDK)
  calib/       arm-registration-<arm>-current.json, wrist-gauge-*.json
  env.sh       ROS Jazzy, install/setup.bash, TATBOT_REPO, rmw_zenoh, rerun-sdk/, opencv/ (5.0.0 pin)
  stack.env    TATBOT_ROS_ARGS and TATBOT_ROS_EFFECTIVE written by `tatbot ros up`
  turn.json    whose the rig is (`tatbot ros turn`), written under turn.json.lock; one that has run out is nobody's
```

```bash
source /opt/ros/jazzy/setup.bash
cd ~/tatbot-ros
colcon build --base-paths repo/ros --build-base build --install-base install --symlink-install \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DFETCHCONTENT_BASE_DIR=$HOME/tatbot-ros/deps
source ./env.sh
/usr/bin/python3 repo/ros/tatbot_bringup/scripts/check_native.py install
colcon test --base-paths repo/ros --build-base build --install-base install && colcon test-result --verbose
```

- **System packages:** a node that builds the stack needs what the `package.xml` files name. With ROS sourced, `rosdep check --from-paths ros --ignore-src` lists what is missing there. A deploy installs none of them: without OpenCV's C++ libraries its build stops and names `libopencv-dev`. On a Jetson NVIDIA's package of that name serves as well.
- **Deploy:** `tatbot ros deploy` rsyncs tracked files (`--checksum --no-times`), syncs registrations, installs pinned `rerun-sdk`/`opencv`, and incrementally builds changed packages (`--units` installs `tatbot-ros-router.service`, `tatbot-ros.service` and `tatbot-light.service` plus udev rules). Every deploy to `~/tatbot-ros` restarts `tatbot-light.service`, the lamp service that runs beside the stack and outlives `tatbot ros down` (`docs/lights.md`).
- **One session at a time (`tatbot ros turn`, `scripts/lib/tatbot_cli/rig_turn.py`):** a named session's arm verb (`deploy`, `up`, `down`, `draw`, `touch`, `inspect`, `views`, `station`, `register`, `setup`, `calib`, `cartridge fit`, a `supply` switch) takes the rig for that session and each further one renews it, until five minutes after its last. Another session's arm verbs exit 6 and say whose turn it is, why, and until when. `turn take "<why>" --minutes N` holds the rig for longer, `turn release` ends the turn, and `--over` replaces another session's once the owner has handed the rig on. A session is named by `TATBOT_RIG_TURN`, or by its Claude Code session id; one with no name is refused like any other and holds nothing. Reads (`status`, `page`, `logs`, a run's `--progress` and `--wait`) and stops (`cancel`, `decide`) never wait for a turn. The busy check sees a run in flight; the turn covers the seconds between a session's runs, where a restart from another session ended a hover as it began. It is an agreement between sessions, not one of rule 2's interlocks: it always runs out, and a turn file that cannot be read stops no verb. The queue's runner is `rig-queue` and the kiosk `kiosk`; `tatbot rig off` takes the turn over before it lands the arms, so powering off never waits for one.
- **Graph isolation:** Production uses `ROS_DOMAIN_ID=0` and `rmw_zenohd` on `tcp/127.0.0.1:7450` (multicast off). Parallel test lanes set `TATBOT_ROS_ROOT`, `TATBOT_ROS_DOMAIN`, and `TATBOT_ROS_PORT`. Run tests without `env.sh` so harnesses isolate their own domain/port.
- **Checks:** `scripts/check ros` (Python units, C++ tests, the stack on the fake arm and the whole session jobs), `scripts/check --full ros` (adds the camera and tool jobs).

## 13. Names

Authoritative cross-package names live in code, not duplicated here:
- Frames, joints, controllers, topics, and GPIOs: `ros/tatbot_description/tatbot_description/names.py` and `ros/tatbot_hardware/include/tatbot_hardware/names.hpp`.
- Runtime parameters: `ros/tatbot_bringup/config/stack.yaml` and `ros/tatbot_motion/config/motion.yaml`.
- CLI verbs: `docs/cli.md` (`tatbot ros --help`).
- Rerun demo viewer bridge: `ros/tatbot_rerun/` and `docs/vision.md`.

## Offline stop report

With ROS Jazzy sourced, NumPy and Pinocchio available, run
`tatbot ros stop-report DRAW_DIR STACK_DIR --json` on two local copies. The
draw's `run.jsonl` names its stack in its last `stack_run` row. The report
checks that run ID and uses the draw's UTC interval and the v2 flight ring's
`realtime0` to select records. It reads the recorded robot description from
the draw bag. Missing geometry leaves timing only. It never uses a newly
fitted tool, contacts a controller or publishes ROS messages.

Each latch gets its own interval. The quiet time is the start of the final
continuous stretch below 0.005 rad/s on every joint, at least 100 ms before
the last observed held sample. A feedback gap over 10 ms, a clock reversal
or a short hold prevents this estimate. These are analysis conventions.
A missing unlatch means recovery was not observed. Unlatch alone says
nothing about subsequent landing or a deliberate restart.

Positions come from encoder feedback and the recorded kinematics. The
report gives sampled path length (including jitter), maximum displacement,
endpoint, and excursions along and across the **initial tool axis** in each
window. That axis can differ from the surface normal. Speed uses distinct
controller timestamps. Driver ticks give the other durations. For heartbeat
loss the pre-latch window starts on the first tick at or after the inferred
last receipt, with its offset reported. Feedback delay is not subtracted.
The report cannot measure actual switch timing, physical stopping distance,
load or instrument shutoff. The physical verdict stays inconclusive.

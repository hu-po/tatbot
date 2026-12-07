# Tatbot on ROS 2

This folder is the rebuild of Tatbot's autonomous drawing stack on ROS 2 Jazzy
with `rmw_zenoh`, and it is Tatbot's only drawing path. It takes an
acquired DBV3 artwork, prepares its paths as a robot program, registers the page and tools
to the arm that will draw, and executes the program with that arm. A program
can use several resources (tools and inks): at a tool change the arm lands for
the operator to swap the cartridge, and a dipping tool dips at the palette (§6).

The xArm draws and dips. On 2026-11-10 it drew a two-ink piece on silicone.
This page describes the ROS stack's current design.

## 1. Rules for this folder

1. **One implementation per concern.** One arm-owner process, one planner,
   one e-stop reader, one kinematics source (the URDF, through pinocchio and
   tf2), one executor, one run format.
2. **Only named unsafe states block motion.** These are:
   - the e-stop;
   - controller and joint limits;
   - the controller’s collision trip;
   - a tracking stall;
   - measured over-velocity;
   - a first command that steps away from the measured pose.

   Everything else is recorded and shown, never gated: calibration
   residuals, camera freshness, registration quality, coverage.
3. **Every tolerance names the bench measurement it came from.** A tolerance
   tighter than the robot's own noise is a bug. For example, the arm sags
   1–2 mrad at rest and lags about 70 ms while tracking.
4. **Page pose and height are fused from every sensor, fresh each run.**
   - The printed stencil's pose is tracked by the fixed cameras in the camera
     world and crossed into each arm's base through that arm's registration;
     the wrist camera's read of the print's markers corrects it in the plane.
   - The height fuses the overhead page, the wrist depth plane and the
     arm's touches, each weighted by its measured error. A touch's guard
     trips on a force read from the joint torques, which the arm's own
     cables also move: on 2026-10-03, 11 of 16 trips stopped 9-25 mm over the
     paper with nothing under the pen, and real contacts' trip heights moved
     2-4 mm with the cables and the tool's turn. So a touch counts only when
     its trips agree (three, or two once the paper is known; each further
     descent turned 20 deg about the tool), the paper the last accepted
     touches found starts the next run's, and the wrist D405 saves a frame at
     every trip. The cameras' own page heights read the paper 8-14 mm high.
   - The pen rides the arm's last link with the wrist camera, so its tip is a fixed point
     in that camera's frame. The wrist gauge (`tatbot_session.gauge`) gives
     the tip's height over the paper from one depth frame, with neither the
     arm's kinematics nor the camera's mounting (16 contacts within 0.25 mm,
     1 sigma, on 2026-10-03). It is fitted from touch runs' trip frames
     (`ros2 run tatbot_session gauge fit RUN... --seed GAUGE --write`, into
     `~/tatbot-ros/calib/wrist-gauge-<arm>-<role>.json`, every camera's
     named by its vision.toml role, so the session camera is
     `page.locate.camera` alone). `page.height.gauge`:
     `check` holds the pen where each touch starts and records the gauge
     beside it; `use` takes the page from the gauge and makes no descent.
     The fit expires when the tool moves in the gripper or its cartridge is
     swapped, and nothing checks for that yet: the wrist depth that `planes:`
     compares with the gauge rides that link too. A hold whose frames all miss
     the pen (a clean cartridge's clear nozzle against lit skin) is read at
     the pen's fitted place once a hold of the same setup saw it there; the
     tip's height is the fitted tip's either way, and on 2026-10-24's holds
     the two readings agreed within 0.1 mm.
   - The same frames say where the tip stands on the print (`page.locate.holds`,
     `inspect.hold_tip`): the gauge's surface plane, the print's markers read
     on it, the gauge's tip point carried into the print's frame, again with
     neither the kinematics nor the camera's mounting. That map is rectified
     over the hold's page and the first hold's skin; when the map fit is
     absent, unaccepted or reads fewer than `track.MAP_MIN_MARKERS` (5)
     markers, `track.trusted_read` falls back to the markers' corners lifted by
     the frame's own depth (`track.lifted_hold`, also the tracker's hover and
     in-stroke reads), the gauge's tip carried through their pose in the camera
     (a thin accepted map fit under 5 markers is left unaccepted if depth
     lifting also finds no print). A mount moved and tilted during the
     holds (2026-11-18) left the map 1 marker of the 9-11 each hold decoded,
     where the lifted read kept 5-10; on 24 undisturbed holds it put the tip
     within 0.1-0.5 mm (median) and 1.3 mm of the map's. Where the tip stood,
     against the gauge's skin point under the TCP (the TCP's foot, which the
     track's residual takes too, not the point sent 10 mm up), shifts the page.
     Both feet run down the pen's axis (the gauge calibration's `axis_cam` for
     the camera's tip, the TCP's z for the arm: `inspect.tip_on_print`,
     `Tracker.tcp_on_print`, `PageSurface.along`), where the needle comes down:
     taken down each estimate's own normal, a 10 mm hover's two feet stood
     2.2 mm rms apart over 25 holds on the curved mount, down the axis 0.9 mm
     (2026-11-19). It moves the page
     onto the print by the median (`page.json` `holds`; a hold votes once, by
     its last reading, as the field and the track's seed take it: a curved
     hold reads again as it steps, from 5-10 mm higher; with
     `page.locate.cameras` (D405-2, `wrist_2`), each further camera reads
     the hold too, on its own gauge calibration and URDF pose, and the hold
     votes once: both readings averaged where both read the print by three
     markers or more (their offset kept, `offsets_m`), else the session
     camera's, else the further one's as a fallback;
     the gauge needs at least one session-camera height. It normally uses
     those heights as its reference. If they disagree past
     `page.height.gauge_spread_m` on a curved hold, the gauge checks further
     cameras in order. It takes the first with at least two heights, disagreement
     within the limit, and a median more than the limit from the session median.
     That camera replaces the height reference and supplies the normal and skin
     patch at its CAD pose. `GaugeRead.by` records
     its role and the session heights' disagreement. In either case a further
     camera can join if its median is within the limit of the reference median.
     If the reference heights agree, the combined heights must also agree by
     the hold's measure (full spread on a flat page, quartile-trimmed on a
     curved page with at least five heights). A hold
     needs at least two retained heights to supply a surface point. The setup
     move watch and hold steps still use all median-matched frames
     (`motion_gauge` in the hold record when the two sets differ). Each
     excluded camera is reported; its frames go to `touches/<role>/`), so the
     holds place the drawing. On a curved page, three or more marker turns
     expressed in the original setup frame supply the median yaw correction
     when it is within 5°. The median tip offset after that rotation supplies
     the shift. `holds.fit_turn_rad` records the rotation fitted to the hold
     positions for comparison. Shear across those positions can produce an
     apparent turn on a stationary print. `page.trim` adds to the placement. A shift past
     30 mm (a curved page's past 12 mm, `HOLD_SHIFT_CURVED_M`; the agreement
     below twice what it was before every stop was doubled, 2026-10-20, the
     curved limit 12 mm, not 18) leaves the set-up's page, except on a curved
     page whose holds agree:
     every kept reading, and every one by two markers or more (kept or
     dropped), within 3 mm of the shift, and those by two markers or more at
     two places or more (`holds_shift` `off_m`, `places`; a hold made again,
     under 5 mm from another, is the same place). Then the page moves onto it.
     About 7.9 mm of a fresh set-up's shift is the tool: the
     gauge's calibrated tip stands that far across the axis from the drawing
     TCP. On a forearm (2026-10-20) four holds read +5.2 -11.7 mm, the
     farthest 1.3 mm from it at two places by 3-5 markers, and were refused;
     the tracker then moved strokes 12 mm on one marker and the page was set
     up again twice. Replayed, they move the page, and the wrist's readings
     put the tip 0.6 mm from the plan (11.5 mm before); the silicone and
     forearm set-ups the limit passed are unchanged.
   - A height holds only on the IK branch it was measured on: the arm's own
     tip-height error moves ~5 mm per radian of joint 6 (2026-10-03). So the
     ready pose (the pen's heading and the joints) belongs to the page: a new
     page searches it from the rest pose and records it; a resume and the next
     run on the same page (carried with the paper) take it again, and a ready
     pose off the recorded one is named. The search takes the dips' heading
     (the station touch's, §6, when it speaks for the fitted tool) first, then
     15° steps either side of it, the first whose joint-limit margin over five
     points of the clear area reaches 0.45 rad (`ready.PREFER_MARGIN_RAD`);
     else the first heading within 0.05 rad of the best. Each dip turns the
     tool from the strokes' heading to the touch's and back at 8°/s: on a
     forearm whose strokes went at -105° against the touch's -30° that was
     ~36 s a dip (2026-10-20); at the -45° the rule takes there it is ~8 s,
     and the whole curved design plans at -45° with 0.36-0.44 rad to spare.
     A ready pose carried from another run whose heading turns past 45° from
     the dips' is not carried.
     A curved page searches its heading at every set-up with the pen also
     leaned 20° toward each side of the page (`ready.LEAN_RAD`), keeps the
     headings tied with the best leaned margin that leave the last wrist joint
     35° either way (`ROLL_MARGIN_RAD`)—only when leaned roll collapses below
     35° breaking ties by square all-joint and last-joint headroom. When the
     overhead camera pose is known (off-zenith by at least
     `ready.OVERHEAD_MIN_SIN_ZENITH`) and either leaned roll clears 35° or the
     best margin reaches `PREFER_MARGIN_RAD`, headings whose TCP `+x` (the
     dual-D405 wrist bracket side) stays clear of the overhead camera's view
     cone (`dot <= ready.OVERHEAD_CLEAR_DOT`) are preferred while strictly
     keeping 35° leaned roll—first from the tied headings, else widening to
     headings clearing both `PREFER_MARGIN_RAD` and `ROLL_MARGIN_RAD`, and when
     neither finds an overhead-clear heading, re-evaluating clear headings along
     the continuous `go_ready` branch (`ready.READY_HIGH_M` → standoff → corners
     → leans) under the same `PREFER_MARGIN_RAD` and `ROLL_MARGIN_RAD` bounds
     (matching `go_ready`, which records the standoff ready reference along the
     reached `READY_HIGH_M` branch so later ready moves stay on the same
     continuous branch and preserve 35° leaned roll). Without a dip
     heading, an already clear first tied heading is kept; otherwise clear
     headings tied within `HEADING_TIE_RAD` of the best clear margin rank by
     all-joint margin, leaned roll, then smallest overhead alignment (and with
     a dip heading, nearest the dips' heading). When no overhead-clear heading
     clears those limits, the tied `kept` pool stands unchanged (nearest the
     dips' heading, else first, or greatest roll headroom when leaned roll fell
     below 35°): near the base the
     wrist's last joints stand almost in line, and a leaning pen turned
     joint 7 to its limit from a heading searched square (2026-11-23).
     A v2 program can set `page.heading_deg`, for example `90` for a
     rectangular window whose long axis should follow page Y. Degrees run
     from page +X toward +Y for TCP +X. Setup tests both directions of this
     axis at the centre and four corners, with the same leans on a curved
     page. Of the directions that clear the configured CLIK margin at every
     sample, when the overhead camera pose is known and both directions keep
     `ROLL_MARGIN_RAD` at the last wrist joint, setup takes the one pointing
     TCP `+x` (the dual-D405 wrist bracket side) away from the overhead camera;
     otherwise it takes the one with most room at the last wrist joint, using
     all-joint headroom to break ties. If neither qualifies, setup stops.
     Setup reports the selected direction and its worst last-joint headroom in a page
     event when that headroom is below 35°. After wrist locate, setup checks the
     measured page again. When both directions still have 35° of headroom, it keeps
     the locate direction on the measured axis. It also keeps that direction if both
     are below 35° and their headrooms tie within `HEADING_TIE_RAD` (0.05 rad).
     The selected direction supplies the rotation reference for hover and
     stroke planning on the measured page. A confirmed move that would carry
     the page retracts the arm and waits for a fresh setup and heading solve.
     On an existing curved surface, a stroke's additional gauge hold watches
     both overhead marker depth and wrist skin height against the fitted field
     (`page.surface.rigid.skin_stop_m` / `skin_stop_under_m`) during its
     approach and at its gauge reading, stopping and reacquiring afresh rather
     than stepping higher and merging pre- and post-move holds.
5. **The bench is the test.** Unit tests cover pure functions (compile,
   motion, fits). No mock executor stands in for the driver.
6. **Calibration is data, never code.** Tool tips, page, station and camera
   poses live in `config/workspace.yaml` and become static transforms.
7. **A code change reaches the arm in under a minute.**
8. **Limits:** lines of code are not capped (2026-11-02); the stack keeps
   - at most 8 custom interface types;
   - at most 3 launch files;
   - no versioned schema zoo.

   Files carry one `format`/`version` pair and no legacy readers.

## 2. Architecture

```
operator node                         arm node (aarch64, real time)
─────────────                         ─────────────────────────────────────────────────
tatbot CLI ── role routing ────────▶  tatbot_session (rclpy orchestrator, one executor per arm)
tatbot_ink compile                      │  program → per-op Cartesian plan → CLIK → FollowJointTrajectory
  (artwork.json → program.json)         │  stroke ledger (JSONL), in-cap marker, continue/land decisions
tatbot_calib solves                     ▼
                                      controller_manager @ 400 Hz (SCHED_FIFO, pinned cores)
                                        ├─ joint_trajectory_controller per arm (position + velocity FF)
                                        ├─ joint_state_broadcaster
                                        ├─ guide controller (gravity compensation, hand-guiding; M7)
                                        ├─ <arm>_safety_controller (GPIO: e-stop, probe, latch per arm)
                                        └─ tatbot_hardware::TatbotArm per arm (stack.yaml arms: xarm)
                                             SDK owner · e-stop + probe reader · hold latch · guards
                                             controller collision trip · stall and velocity guards
                                      robot_state_publisher (URDF + calibration static transforms)
                                      rosbag2 → MCAP (every run)
palette station: e-stop NC contact (+ probe, M2) ── GPIO ──▶ palette RPi: EST1 relay ── UDP, rig LAN ──▶ tatbot_hardware
                 palette RPi camera (rpicam-still) ── ssh via CLI ──▶ tatbot_calib
camera node:     visiond (D555) → stencild ── existing zenoh bus ──▶ tatbot_bridge (arm node)
                 stencil `world_from_target` → bridge selects a sheet and publishes its page pose on /tatbot/page (ROS)
rerun-server:    fleet Rerun hub ◀── tatbot_rerun (in the stack launch; opens its stream only through tatbot_rerun.start())
tatbot bus:      tatbot_session's wrist tap ── tatbot/vision/d405/<camera> ──▶ tatbot_rerun, the demo cockpit
                                            └─ <camera>/markers (each reading's markers) ──▶ the demo cockpit
```

Perception stays where it works for now. The camera services (`visiond`,
`stencild`) keep running unchanged on today's zenoh bus.
- `tatbot_bridge` subscribes to their page poses with zenoh-python and
  republishes them in ROS. `rmw_zenoh` cannot talk to plain zenoh
  applications, so the bridge is its own zenoh session to the existing
  router.
- Porting the cameras themselves is a later step:
  - The D555 is an Ethernet/DDS camera, so any Jazzy host can own it with
    `realsense2_camera`.
  - The capture and the stencil observer would become composable nodes in
    one process, so full-resolution frames never cross the network.
  - The camera node moves to JetPack 7.2 first.

`rmw_zenohd` runs on every host with explicit peer endpoints and multicast
off, the same network model as today's zenoh bus. The router never runs on the
viewer box. Launch is per host: one systemd unit per host starts that host's
launch file.

### Packages

| Package | Language | Responsibility |
|---|---|---|
| `tatbot_hardware` | C++ | ros2_control `SystemInterface` per arm on UFACTORY’s xArm SDK. Owns the e-stop/probe reader (serial or the relay's UDP), hold latch, guards, verified landing and flight ring. A framework-free core plus a thin adapter; this is the only code that talks to the SDKs. |
| `tatbot_description` | Python/xacro | Generates the xArm description and tool frames, renders the `ros2_control` tags, and fills the bringup package's controller YAML template. Palette geometry comes from `urdf/palette.urdf`, generated by the merged palette v9 CAD build |
| `tatbot_interfaces` | IDL | The custom interfaces in §9 |
| `tatbot_ink` | Python, no ROS | Acquired paths → program: rigid placement, ink bindings, timed chunks, preview |
| `tatbot_motion` | Python, no ROS | Shared station observation geometry; program op → Cartesian samples (time laws, approach/descent/lift, dips) → joints (CLIK on pinocchio) |
| `tatbot_session` | Python (rclpy) | Orchestrator: per-arm executors, ledger, registration flow, in-cap marker, e-stop continue/land |
| `tatbot_calib` | Python | Station fix, arm registration, tool tips across the axis (probe touches, or the palette camera's sweep of the last wrist joint); candidate → apply |
| `tatbot_bridge` | Python | Shared overhead capture/station producer; zenoh → ROS stencil page poses from `stencild` → `/tatbot/page` and tf `world → page/<pattern_id>` |
| `tatbot_bringup` | launch/YAML | Launch files, `rmw_zenoh` config, systemd templates |
| `tatbot_rerun` | Python | ROS → Rerun bridge for the fleet viewer's demo page: robot, strokes, design map, page, palette, wrist cloud, status board (§13 Graph). Its pure models are in `tatbot_contracts` (`ros_scene`, `ros_status`) |

`tatbot_ink` and `tatbot_motion` import without ROS, so the operator node, the
tests and the arm node all run the same compile and planning code.

## 3. Frames

| Frame | Meaning | Source |
|---|---|---|
| `world` | The fixed-camera world that `stencild` publishes page poses in: on the demo stack the overhead D555's colour optical frame | The camera bundle `tatbot ros register` writes with each arm's registration (docs/vision.md, Calibration) |
| `<arm>/base_link` | Root of the `xarm` subtree | `tatbot_description` places the fixed joint from `world` using the adopted registration, or the nominal URDF mount when registration is optional and absent. `robot_state_publisher` publishes the transform |
| `<arm>/tool_mount` | Printed tool mount fixed on link 7 | URDF |
| `<arm>/tcp` | Working point of the fitted tool (a needle cartridge's tube end, its centre; laser working point 10 mm past the nose) | The fitted cartridge's tip (§6, Cartridge swaps), from the probe station or the sweep |
| `page/<pattern_id>` | The printed stencil page: origin at the page centre, x along its short edge (stencil u, rightward), y along its long edge toward the top of the print (−v), z out of the paper. | `stencild` pose via `tatbot_bridge`, then height and tilt from touches (§4.3). A test pins the u/v conversion, and prints transferred mirrored are declared in `tracking.json`. |
| `<arm>/station` | Palette station = `palette_root` of `urdf/palette.urdf`, the merged palette v9 CAD frame (`cad/merged-palette-v9`): origin on the probe axis 55.6 mm under the ball centre, +x from the probe toward the camera and the e-stop, +y rearward | Registered per arm (§7), M2 |
| `rinse_root`, `rinse_cup` | The rinse holder (`urdf/rinse.urdf`, `cad/mini-rinse-palette-v1`): the root on the cup's axis at the holder's underside, +x toward its tag; `rinse_cup` the pocket floor the cup stands on, 4 mm up. | Its own tag (36h11 ID 1), read by each station fix beside the palette's (§6, Rinses) |
| `station/inkcap_<size>_<n>` | Cap support floors, the `inkcap_*` links of `urdf/palette.urdf`: seventeen caps, `inkcap_large_1`-`3`, `inkcap_medium_1`-`4` and `inkcap_small_1`-`10`, in four front-to-back groups (`config/palette.yaml` `slots`). A rim is the floor plus the cap's outside height and any `seat_m` offset (`config/palette.yaml`): nominally 7 mm over the palette root for the large caps and 6 mm for the medium and small, raised by 2.5 mm `seat_m` to 9.5 mm (large) and 8.5 mm (medium) in `tatbot_motion.dip` and `tatbot_motion.station`. Programs abbreviate a slot by its size's initial and number (`M1` = `inkcap_medium_1`, `S10` = `inkcap_small_10`). | CAD offsets in `urdf/palette.urdf` |

The arm identifier is `xarm` (`tatbot_description.names.ARMS`).

## 4. From acquired DBV3 artwork to skin

### 4.1 Generate and place

`tatbot drawingbot generate` acquires ordered metric paths at the intended
physical dimensions and generation pen width. It produces shared
`tatbot.inkmap-artwork/2` with a frozen recipe identity: the only input
preparation reads, one `artwork.json` or several (one per pen) drawn as layers.
Inkmap designs are not compiled. The public SVG tracer is separate from
production robot preparation.

Preparation centres the artwork's canvas on the nominal stencil page, 128 ×
172 mm with a 90 × 134 mm clear centre, or at `--at`. Both the canvas and the
stroke footprint must fit. A fiducial-tile print (docs/stencil-frames.md; the
silicone layout is 111 × 157.5 mm) is drawn on as it was generated: `--stencil`
places the artwork inside that print's clear centre, and the session takes the
page's size and clear centre from the installed print (§4.3, Page) and refuses,
before the arm moves, a drawing whose lines leave it. Translation reuses the
acquired paths. Regenerate the artwork to change its size. Generation pen width
and measured deposited tool width remain separate.

### 4.2 Prepare: `tatbot_ink`

```sh
tatbot ros compile artwork.json --at=0,0 --width 20 --speed 3.5 -o prepared
# Or one acquired artwork per pen, drawn as layers in the order given.
tatbot ros compile outline.json fill.json --inks resources.yaml --stencil PRINT -o prepared
tatbot ros draw prepared/program.json
```

`--at` is the canvas centre in page millimetres (x right, y toward the top of
the print). `--width` asserts the acquired canvas width in millimetres; it
does not rescale. `--stencil` accepts a print directory or an existing
`tracking.json` or `settings.json` inside it. Placement and marker prediction
use that same print. The artwork must fit its clear centre. Layers share one origin and move
together. `ros draw` takes `--at`, `--width`, `--stencil` and `--speed` when it prepares one artwork. `--speed`
sets `draw_speed_m_s` after converting mm/s to m/s.
On a fiducial-tile print the compile also keeps a **marker budget**
(`tatbot_ink.markers`, `stack.yaml` `page.markers`). A design drawn over the
tile covers the markers the cameras track the print by. The compiler draws each
stroke over the print's `stencil.png` at its mark width plus the ink smeared
beside it. After each consecutive run of strokes using one resource, it reads
the image at the overhead's scale with the stack's own detector.
At each stroke start the compiler counts markers within `wrist_view_m` using
the latest wrist reading. `page.markers.every` sets the number of strokes between readings.
`stats.markers` records the overhead count and markers lost since the start of
the program for each resource run, and the lowest wrist count across strokes.
Each run needs `overhead_min` markers, including `anchors_min` anchors
or all the layout's anchors if it has fewer. Each stroke needs `wrist_min`.
Compile includes the ink of all named earlier programs
(`--after PROGRAM`, §6), even after a wipe. A tracked draw on the real rig
checks the current program against the installed tile. That prediction starts
from the print image. With `page.markers.enforce`, a shortfall stops compile
or draw and names the stage and the markers lost. With enforcement disabled,
compile adds a note to `stats.notes` and draw logs the shortfall.
`--allow-marker-loss` accepts the shortfall and skips the draw check for a
sheet fixed on its mount (`page.static_run`). The model's values and the
recorded frames they were fitted to are beside the budget in `stack.yaml`.
Plain prints can compile without OpenCV. The drawing environment and the ROS
node provide OpenCV for tile prints. If OpenCV cannot load, or the `tile.json`
layout declared in `tracking.json` is missing or unreadable, compile refuses
when enforcement is enabled unless `--allow-marker-loss` is set. A compile
that proceeds after such an error writes the reason in `stats.notes` and
omits `stats.markers`.
`tatbot art separate --fit` first checks fully inked layer masks, sampling
wrist views at up to 200 inked pixel centres per layer. When it builds a
program it also checks the stroke paths (`docs/art.md`).
With `page.markers.order: spare` the compiler reorders paths within each
consecutive run of one resource at the counted mark
width. A missing or unreadable tile layout keeps the artwork's order. The path
whose ink reaches the fewest markers not yet reached goes first, the nearest
to the last path's end among equals, so the markers a design must cover are
covered late; `preparation.stroke_order` records it. The default, `source`,
keeps the artwork's order.

Preparation is offline Python with NumPy, PyYAML and the shared stdlib
contract package. The local CLI resolves the locked drawing environment
through `uv`, then executes its interpreter directly; no separate package
installation or activated test environment is required. It imports no ROS
runtime, simulator, Java or Node. Deployed ROS processes keep their own runtime.

1. Verify the frozen artwork and program digests before applying
   command-line placement. The compiler accepts frozen, unfilled metric paths
   from a supported Artwork/2 acquisition adapter. These can include fading
   paths (below). Reject unresolved paint and masks.
   Layers drawn together share one canvas size and one page.
2. Place each path in source order with `p = at + (q − canvas/2)`.
   Preserve direction, pen/layer/path IDs, closedness and repeated passes.
   No secondary fill, simplification or scheduling occurs. One deduplication
   does: a dot-sized path (every two of its points less than `--min-stroke-mm`
   apart, default 1) is dropped when the whole dot lies within a pen width of larger
   paths drawn with the same resource at full deposition. A fading path
   contributes only its full-ink segments to that coverage. Dropping a covered
   dot saves a descent and a lift (~10 s on the arm) and a repass.
   A short connector stays if it crosses an uncovered cell
   between two inked endpoints. A dot on bare skin or on another ink's line stays. `preparation.dropped_dots` names them, `stats.dots` counts
   them and the dots kept; `--min-stroke-mm 0` keeps every path.
   `--keep-region='X,Y;X,Y;...'` selects placed paths using a polygon in page
   millimetres. When a crossing path has more than 20 mm of line on each side,
   the compiler cuts it at the polygon edge and keeps each inside piece that
   spans more than `--min-stroke-mm` along at least one page axis. Touching a
   polygon vertex from inside or repeating a point at a turn on the edge keeps
   the piece continuous. Crossing a narrow notch splits the inside pieces. When either
   side has 20 mm or less, the compiler keeps the whole path if at least half
   its length is inside, including an exact tie.
   Dots are judged on the whole design first. The compiler schedules the kept strokes' dips afresh; `preparation.keep_region`
   records the polygon and each crossing path's decision, and the preview
   draws the polygon.
   `--join-mm` (`tatbot_ink.join`, `preparation.join`):
   Join consecutive open paths with scalar full deposition, the same placement, layer and generation width,
   and the same artwork digest and pen ID, which bind them to one resource. Draw a straight connector
   to the nearer endpoint of the next path when it is within the requested gap,
   reversing that path if its end is nearer. The gap must be greater than 0 and
   at most 3 mm. Joining is off by default.
3. Without `--inks`, a single acquired pen uses the `fitted` resource with
   unnamed ink and no dips. Several pens require a `tatbot-inks/3` file.
   Each (artwork digest, pen ID) pair binds to one resource, which specifies
   the tool, ink and pen mode. Several pairs can share a resource. A
   `tool_change` op starts each consecutive run of strokes using one resource.
   A dipping tool with a palette `slot` gets a `dip` before the first stroke of
   each run and again as its `mm_per_dip` budget requires. Omitting the slot
   schedules the strokes without dips.
4. Split computational chunks using the planner's Cartesian time law,
   including easing, corners, speed caps and control ticks. The default
   budget is 60 seconds (`--max-segment-s`). With `--max-stroke-mm MM` (at
   least 1 mm), preparation splits each ink-budget section into strokes of at
   most that length, with a lift between strokes. Each stroke can still contain
   several pen-down chunks to meet `--max-segment-s`. Each chunk retains the source path ID and arc
   interval. Incoming `continues` means stay pen-down from the previous
   chunk. The executor retains its tested outgoing lift and ledger-aware
   resume decisions. Computational chunks do not represent physical lifts
   or ink replenishment. IK can add execution time beyond this model.
5. Write `program.json` (`tatbot-program` v2) and `preview.svg`. Each stroke
   retains `points_m`, `closed`, `continues`, unique `id`, physical ink and
   source identity, and a `deposition` per point where its path fades (below). The source addresses are
   `src.{placement,artwork_sha256,program_sha256,layer,path,pen,closed,arc_m}`.
   A chunk-relative arc `a` maps to source arc `src.arc_m[0] + a`.
   For a joined path, the arc runs along the combined line, including connectors.
   The first path supplies the source address and `src.joined` lists subsequent
   paths and their directions. The scheduler can split this combined line.
   Points remain double-precision page metres; splitting preserves shared
   endpoints exactly. An unsplit closed path retains `closed: true`; split
   pieces explicitly include the closing segment. Tracking, holds and
   program-length accounting use the same closing edge as the planner. An
   endpoint within 1 nm of the start already closes the stroke. The planned
   drawing distance also accounts for corner blending and the lifted tool path.
   When resuming a depth hold, the session matches each saved sample to the
   current stroke, arc and print coordinates.

**Deposition.** An acquired path may fade: its `deposition`, one value in (0, 1] or
one per point in [0, 1], is the share of full ink it lays there. `tatbot art shade`
makes such paths (`tatbot-art-shade/1`, whip and pendulum shading; docs/art.md). The
compiler carries it through placement, a keep region's cut and every chunk,
interpolated by arc so a cut point has one value on both sides, and writes it on
each fading stroke. A stroke at full ink carries none, so other programs keep their
digests. A fading path compiles only for a tool whose datasheet records
`fade_lift_mm` (docs/tools.md). The planner adds `(1 - deposition) * fade_lift_mm`
to the pen's normal clearance at each point. On a curved page it offsets the tip
along the pen's axis to give that clearance. A fade can only raise the planned
path, with the full measured lift at zero deposition. The 3RL records 0.7 mm,
from a fade ladder on the
silicone skin (2026-11-03); no other cartridge records one until a ladder finds
where its mark stops. A build before deposition ignores the field and draws a fading stroke at
full depth: deploy before drawing one. Resume, skin ride and ink charge use arc along the design
on the page. The speed law follows the lifted path, which grows longer over a fade.

The program retains input-file identity, actual placement, source/recipe/
artwork identities, tool datasheet hash, generation widths, ink bindings,
preparation source/runtime identity and motion configuration hash. Tool width
is measured, assumed or unknown; unknown stays null. An unknown-width preview
uses the generation width and labels that assumption. It never invents a
physical measurement or changes the geometry to match a tool.

`stats.time_estimate` reports the Cartesian drawing component and approximate
descent, settle, lift and travel costs (plus `drain` when dips drain).
Unmeasured pen-change/dip costs stay explicit, with `total_s: null`. `est_s` is
the known subtotal. Setup, IK retiming and interruptions are excluded.
`duration_estimate.pen_change_s` and `dip_s` in `motion.yaml` may supply
measured additional workflow costs.

`stats.passes` (`tatbot_ink.passes`) counts passes on one grid. Each cell is
one sixth of the narrowest counted mark width on a side. `--mark-width-mm`
sets the width for all strokes. Otherwise each stroke uses its tool's line
width, falling back to its own generation width. `stats.passes.marks` records
the width source per resource. A stroke counts another pass over a cell when
it returns after travelling more than its mark width since its last sample
over that cell. A separate stroke counts as a new pass. Timed chunks joined
pen-down count as one continuous line.

The report gives the maximum and 95th percentile of passes per inked cell
and the area in mm² at 2, 3 and 5 or more passes. It lists up to five 1 mm
hotspot squares in descending order of mean passes. A square must average
more than one pass and its centre must be at least 2 mm from each centre
already listed. Bare area in each square counts as zero, including when the
whole design is narrower than the square. A run records the same for what it
drew (§4.5). Tracking only.

`stats.dose` (`tatbot_ink.dose`) counts what the pen does while it is there:
needle pokes, the planner's own time law for each stroke
(`tatbot_motion.dose`, no IK) times the machine's rate (`motion.yaml`
`machine.rate_hz`, a recorded value). It gives the steady dose (14.6 pokes a
millimetre at 51 Hz and 3.5 mm/s); for every stroke the pokes per millimetre
of its first and last millimetre, its middle and its densest tenth of a
millimetre at a slowed corner, its share of line over twice the steady dose,
and the pokes on the spot where the pen comes down and where it lifts with the
machine running (`strokes`: one row a stroke op); their spread over the
program; and `cells`, the pokes each cell of the passes' grid takes and how
many steady passes that is (a cell's passes times its strokes' pokes there
over the steady dose, and each dwell over a steady pass across the mark).
A touchdown or liftoff contributes its dwell to every cell whose centre lies
within the mark radius of that endpoint.
A visit spanning a computational chunk boundary counts once. A return to the
cell in a later chunk adds that pass at its own dose.
`preview.svg` groups dose cells into square blocks, aiming for 0.5 mm per
side rounded to a whole number of cells (at least one). Each block takes
its highest cell's colour at 3, 4 or 5+ steady passes. For the area at
three or more, read `stats.dose.cells.mm2_at_least["3"]` in `program.json`,
which sums the qualifying cells. `--mark-width-mm` sets the width used for
that count and the shading. The stroke lines drawn over it use the tool's
line width, falling back to each path's generation width.
The compile command uses the same checkout's motion settings for the dose
statistics and the shading. When compiling with an explicit `repo` in Python,
pass that checkout to `write_preview(program, path, repo=repo)` too. With
stopping ends a long stroke's first millimetre takes about 27 pokes and each
descent and lift about 54 on one spot; `ends` and `ends_drawn` say how the
ends were counted (`stop`, `fly`, or `join` where an op continues pen-down).
It counts pokes, not ink: how dark a poke leaves the skin is the lab's. A run
counts the same from what it drew (§4.5).

This binding file assigns the artwork's `pen-1` to the `black` resource
for the 3RL on a person's forearm.

```yaml
format: tatbot-inks
version: 3
substrate: human_skin
resources:
  - id: black
    tool_id: lutin-3rl-bugpin
    ink_id: nighthawk_black
    pen_mode: ride
    slot: inkcap_medium_1
    activation: {method: manual, action: exchange}
bindings:
  - {artwork_sha256: "<exact artwork digest>", pen_id: pen-1, resource_id: black}
```

A dipping resource can override `mm_per_dip`, `dwell_s`, `above_ink_m`, `drain_s`
and `drain_above_rim_m` in its `dip` block. A height override for
`drain_above_rim_m` requires a positive resolved `drain_s`. Setting `drain_s`
alone to zero disables draining. The tool datasheet supplies defaults, including per-ink
`mm_per_dip` and the rinse's first-dip dwell multiple. The program carries
each resource's resolved dip, so the session dips by it. `tatbot lab` gives every trial its own resource this way.

`substrate` names a `config/substrates.yaml` entry that every resource's tool
datasheet admits (`substrates:`): `silicon_skin` or `human_skin` for the
needle cartridges. Preparation records the substrate. The executor uses it to select
depth holds. The checked-in hold configuration selects `human_skin`. A
one-pen draw without `--inks` names no substrate.

Compile with `tatbot ros compile artwork.json --inks resources.yaml -o prepared`,
then `tatbot ros draw prepared/program.json`. The initial `tool_change` in
`program.json` names the resource used by the first scheduled stroke.
Load that resource's cartridge first. A manual cartridge
exchange lands the arm. A rinse activation changes ink by rinsing, and
selecting a resource with the same tool and ink can continue directly. For a manual exchange the run stops and names the cartridge to fit.
Fit it and press Fn+Enter, and `tatbot ros draw` records and measures it and
resumes the run (§6, Cartridge swaps). On the rig’s curved stencil path, a resume
requests the overhead page for set-up (§4.4, **Page motion**). A flat page can keep its last measured set-up.
If the arm hides the sheet, the overhead is asked again from a cleared view.
The marker check allows 6 mm of combined slide and rise, 3 mm of rise, and
about 5° each of turn and tilt. For a larger move, a carry needs at least
three readings, a confirming hover and marker bend within
`page.track.retrack_bend_m` (10 mm, falling back to the watch’s bend limit).
The carry limits are 50 mm and 0.35 rad (about 20°) for an ordinary
inking carry (`page.track.retrack_m`, `_retrack_limits`). A rehearsal uses its
configured hover limits.
A move within the retention limits keeps the flat page in place. For a larger
move, `_resume_carry` checks eligibility and `_carry_retained` applies the
carry. If retention and carry both fail, the executor sets the page up again.
A prepared program resource may carry `ride_fraction`. The artwork compiler’s `tatbot-inks/3` resource schema
excludes that field. `--from-op` starts at an op, but not past a tool change. A
version-1 program is refused: prepare it again.

Directly authored geometric diagnostics use the same version-2 program with
preparation adapter `native-diagnostic-to-ros/2`: one tool and ink, and only one
analytic straight line, one square, two centred perpendicular cross lines, or a
ladder of three or more equal parallel lines (each rung may be its own resource
at its own `ride_fraction`: a ride-height ladder from one page measurement).
Other diagnostic geometry is refused. For finished artwork, compile acquired
Artwork/2 paths as described above.

Preparation tests cover native traversal, repeated passes, closed-path
chunking, explicit colour sequence, physical bounds, width provenance, dropped
dots and pass counts. The session tests run compiled continuations through the real
Cartesian leg builder with substituted IK/driver, preserving resume/lift
behavior. Physical qualification remains a separate DBV3 A/A drawing trial.

Draw runs record monotonic attempt durations in `run.jsonl`, with a
`draw_timing` summary in `meta.json`. Resumes aggregate all completed attempts;
missing attempt evidence leaves the total unknown. These measure action time,
not physical contact time.

### 4.3 Register

After setting the rig up anywhere, `tatbot ros setup --hardware real --estop udp` runs the steps below in order
and lands the arm: a restart with a fixed page and the probe, the arm's registration from holds planned off the
wrist tags the D555 sees at rest (`register --prior rest`, nothing from an earlier layout), a restart on the
stencil, the D555 registered again through the wrist camera (`calib overhead --adopt`, aimed by the tags' one,
which it replaces), the station touch (`calib run --station-only`, at the heading `--heading-deg` states, else
the one §7 scores), the ball's height (`calib height`), the wrist
gauge (`calib gauge`, after `calib wristcam --adopt` writes a camera's first gauge file) and the page set-up (`touch`). It prints each step's time.
The palette camera's stills pass through the node running setup, so the height step first checks that node reaches
the camera's over ssh. When it cannot, the session camera's wrist gauge measures the height (`calib height --camera`),
and the gauge step keeps the installed gauge: `calib gauge` never fits the gauge against a height it read itself.
If the rest-pose fit fails, registration prints the reason and records it in the
`ros-register` run's `run.jsonl`. It takes the fixed grid of holds and records
`hold_plan: grid` in `meta.json`. Starting from the current joints (rest for an offline plan), it
solves each grid pose from the last accepted endpoint. It skips endpoints that fail IK, the upright
wrist and cube checks, or the 15 mm margins past the guard's clearances from the arm itself and from the
workspace keep-outs (Workspace keep-outs, below), and refuses before moving the arm (exit 3) if fewer than 12 distinct poses qualify. The fit from those holds must pass the usual adoption gates.
The holds stand over the table those keep-outs measured (their `table_top_z_m`) unless `--table-z` names one; only
without keep-outs (`keepouts: none`) over the fixed page, which is a mock's, in the air. `--plan-only` prints each
hold's distance past the keep-out clearance and its nearest keep-out.
The gauge reads the probe's white top by its colour and the wrist D405's stereo, and both need light: in a dark
room none of its holds read, the installed gauge stays, and the step says its frames are dark.
It always runs in its own session and the command follows its log, so a closed terminal or an agent's tool
timeout stops only the following, never the setup; `--detach` returns at once instead. `tatbot ros draw` runs
the same way, with `tatbot ros draw --progress` counting the strokes done. `tatbot ros setup
--progress` reads the newest one, running or finished, in a few lines. `--wait [S]` on either follows a detached
run until its process ends (exiting with the run's code), until it holds anew for a person (a pause, a lost page,
a cartridge swap's Fn+Enter; exit 6), or for S seconds (default 540; exit 6). It never ends on a log line's words.
A hold the wait starts in is waited out.

- **Arm:** `tatbot ros register --adopt`, with the stack up on
  the arm, places the arm's base in the overhead D555's frame from its wrist
  tags (docs/vision.md, Calibration). A Touch MODE_MOVE without a guard takes
  the arm through the holds. Each hold is a Cartesian travel, or a joint-space
  one when the planner refuses it (for example, near a joint limit). Either way
  the move is kept clear of the page. A hold whose measured tool is not at the
  hold is not captured, and three in a row stop the run. The arm lands at the
  end, and a landed arm idles until it is woken, the session refusing every
  hold: wake it (`ros2 run tatbot_session client wake `) before
  registering again. Adoption writes
  `~/tatbot-ros/calib/arm-registration-<arm>-current.json`, which the launch
  turns into the `world → <arm>/base_link` joint on its next start. The joint's
  URDF angles preserve the fitted rotation even when pitch is near ±90°. At
  gimbal lock, roll carries the combined rotation and yaw is zero.
  The run's `chain` reports what the rigid fit leaves: the wrist tags' seat and
  the arm model's declared joint offsets (`calibrated_offsets`; none on the xArm). `tatbot ros chain <run-id>...` pools registrations
  of one arm (docs/vision.md, Calibration).
- **Tool:** the fitted cartridge and its TCP, which `tatbot ros cartridge fit`
  and `tatbot ros calib apply` record on the ROS owner over
  `config/workspace.yaml`'s (§6, Cartridge swaps; §7). The stated `--ee-tool`
  must equal the fitted tool, or the run refuses before connecting.
- **Page** (per run, per arm):
  - The operator puts a printed fiducial-tile page (docs/stencil-frames.md)
    in front of the arm and installs its reference (`tatbot vision stencil
    reference --install`: `tracking.json`, `tile.json` and the generator's
    `settings.json`) on the overhead camera's node, then points
    `page.pattern_id` at it, or names it at `tatbot ros up --pattern <id>` (the
    hex digits its sheet prints are enough). `ros up` reads the page's size and
    clear centre from that installed print (`tatbot_session.config.print_page`),
    so a print of any size needs no other configuration; with no print installed
    under that ID, `page.size_m` and `page.clear_m` stand. It must be where the
    D555 sees it and the arm reaches, and it may move a little during a run.
  - `stencild` places it each turn by its markers in the D555's RGB-D
    (docs/vision.md): every marker names its place on the print, so the pose
    carries no identity guess and no search region. Spares on the table and the
    next rig's page read the same markers, so it places every sheet of the print
    in view, and `tatbot_bridge` publishes the one that is the page by where it
    stands (`tatbot_bridge.page.PageChooser`, `page.copies` in stack.yaml). That
    is the sheet within `same_m` of where the page last stood, however few
    markers the arm leaves it; after a restart, where the newer of the last
    accepted touches and the last choice put it. With none there the page stands
    lost, and another sheet never stands in for it: the arm hiding the page
    never hands it to the next mount. The session, which knows when its arm is
    clear of the overhead's view, brings such a page back: a lost turn names
    where each sheet it read stands, and when three turns in a row read one
    sheet alone within `rehome_m` (150 mm) of where the page stood, the session
    asks the bridge for it (`ArmExecutor._rehome`, the `page_at` below). A
    sheet pushed 57 mm under the arm (2026-11-14) had stood lost in plain view
    while the wrist searched from the old place, 5 min 15 s to the next
    stroke. Only on a rig with one sheet does the page
    follow it anywhere: while the chooser has seen at most one sheet at a time
    and has received no sheet choice. It takes a sheet farther than `same_m` from
    the page only with `jump_markers` (3) agreeing markers: while the arm hid the
    page, two of a neighbouring print's codes decoded as this one's, at its pitch,
    and the page jumped 360 mm onto that print (2026-11-24). On restart the bridge
    uses this print's newest valid live or kept record by file modification time
    in nanoseconds. Ties favour an explicit choice, then a kept copy.
    A newer touch gives the starting location alone. Mounts carry no
    identity, so any number of them may move, come and go; which one is the page
    is chosen: `tatbot ros page` says where each sheet in view stands in the
    arm's base, and `ros draw` or `ros touch --sheet-at=X,Y` makes the sheet
    nearest that point the page (the bridge's `page_at` parameter, recorded in
    `page-chosen-<arm>.json`). Both records name their print and place no
    other; at its start the bridge keeps each as its print's own copy, so a
    returning print starts where it last stood. If only another print has a valid
    record, the first automatic lone sheet needs `jump_markers` agreeing markers.
    An explicit `--sheet-at=X,Y` can select a two-marker sheet at that point.
    With no records, the first lone sheet still suffices. The client waits for
    the bridge to measure the chosen sheet before the run starts. With several in
    view and none ever chosen there is no page. A sheet put down where the page stood is the page,
    whatever it was before. A set-up's page event says how far the others
    stand. The wrist camera and the
    touches then measure it. `tatbot_bridge` publishes the page pose, its
    covariance, and the print ID. The arm resting over the page after a touch
    hides most of its markers from the D555. At run start a lost pose can
    qualify within `page.max_lost_s` of its last measurement. For a stale
    lost pose the draw waits up to `page.wait_s` (60 s). Curved stencil set-up
    requests the overhead page and skips wrist locate (§4.4, **Page motion**).
    A flat page's set-up that
    has a page this run placed to start from (a mid-draw set-up, or a resume
    with a retained page) and the gauge's holds to place it (`page.locate.holds`,
    the gauge in use) waits 10 s, then 10 s more from rest, and goes on without
    the overhead (`_last_page`, `_blind_prior`): the last page
    raised along its normal, 8 mm mid-draw (the page in use, whose skin the last
    hover read: the overhead's page stood 4.7-9.3 mm over the gauge's skin, so
    the first hold and views stand as high over it) and 15 mm on a goal's first
    set-up (a retained page of any age, the limb perhaps put back since; the
    first hold, 25 mm over it, still steps down to an unmoved skin in its three
    5 mm steps). The wrist's locate alone places it. When its views read no
    marker (an inked print the overhead no longer decodes, the limb perhaps
    moved since), it searches the skin the overhead's depth still reads,
    captured at rest (`_overhead_skin`, `_skin_search`, `inspect.skin_aims`):
    centred on that skin now (the median of its points within 50 mm of the
    page and twice the print's extent of its centre: a stale page put the
    views and holds on a forearm's flank, 2026-10-21), a view over that
    centre and each of the eight points the print's extent (its 10 mm margin
    included) from it where 50 depth points or more lie, the centre first,
    each planned about the page raised to stand 8 mm over its own highest skin
    point (never lowered, no surface fitted) at the locate's clearance, its
    way judged on that page, until one reads the print's markers, which place
    it as any view's do. With no such skin by the last page (a limb put back
    elsewhere on the mat) it searches about the skin nearest it within 150 mm
    (`inspect.wide_aims`: what stands 15-120 mm over the mat, the arm's own
    wrist and the mat left out); the overhead's depth is read with the arm at
    rest (`clear_view` first). A search that reads none, or no capture to aim it,
    leaves the last page standing and the refusal below. A curved page set up
    afresh on the overhead's page carries the last page's holds' offset in its
    plane (`_level_prior`: the gauge tip's ~7 mm across the pen axis). That
    offset is the tool's: five runs' pages
    read it 85-103° from their ready heading at headings -15 to -106°
    (2026-10-20), so it is turned about the page's normal by the new heading
    less the last page's once the ready move has chosen it (`_turn_carried`).
    A flat page so placed blind must be placed on the print by its holds, else not
    drawn. Its ready pose is a new page's, the dips' heading first (§4), never
    the last page's: its holds are made afresh at it. Nothing measures the skin before the locate views, which keep the
    pen 7.5 mm over the page they start from at least. The overhead's watch has
    no reference then; it takes one once three of its readings come within 20 s
    (`_rebase`). On 2026-10-20 a forearm's tattoo ended in such a wait: the
    overhead no longer read the inked print while the wrist read 4-7 of its
    markers at every hold and 3-5 at every hover; replayed through `setup_page`
    with the run's page messages and `page.max_lost_s` at its 5 s then, the
    set-up goes on 24.5 s after the continue, where it had waited 230 s more and
    would have refused (at 10 s, the doubled stops, the overhead's last reading
    keeps the page at once). Replayed on that tattoo's recorded locate views,
    their depth fitted again about the page a blind set-up starts from, its
    first hold starts 19.3-19.9 mm over the skin the holds then read mid-draw
    and 24.8-24.9 mm on a resume (on the overhead's page 15.9-17.4), raised
    0-3.1 mm, and its holds shift 1.1-2.1 mm, where without the carried offset
    they would shift 6.1 and 9.0 mm; one resume crosses a 29 mm move of the
    limb between set-ups. An arm not
    at rest (a cancelled draw holds where it stopped, over the print) first
    lifts clear and returns to rest, holding, so a resumed run keeps its
    controller; a rest path that would pass the pen within half the standoff
    of the page goes over the page centre at 60 mm first (from a hold over a
    raised holder the straight move swept the pen back over it 4 mm up), and
    one that still would is not taken.
  - tf2 crosses the pose into the arm's base through the arm's registration.
  - Before the touches (`page.locate.wrist`), with a real wrist and a flat page's overhead pose, the arm first
    stands the pen square to the page over its centre `page.locate.over_m` up
    (50, then 100 mm) at the heading and IK branch the ready move will take
    (`_ready_for`: the carried paper's ready pose on the same print, else
    `ready.pen_heading`'s search seeded from `arm_model.posture.target` when
    stated, falling back to `rest`, which the ready move then takes), and both
    wrist D405s read the print there (`inspect.over_centre`: the joint margins,
    the pen's and the wrist bodies' clearance over the page and a way off the
    arm itself kept; no side line, as the ready pose under it has none). It
    rises only while fewer than `page.locate.over_enough` camera reads place the
    print, and the views below come only after: they took ~30 s of view search
    and two ~5.5 rad swings of a 160 s setup (2026-10-24). Over 37 setups'
    overhead pages (2026-10-16..24) the 50 mm view was reachable on 36 (a
    forearm's page tilted 23° at 100 mm), seeing all six of the 981a tile's
    markers in both cameras, 22 of the silicone tile's 23 and five or six of the
    forearm's twelve, the ready move under it 0.15-0.22 rad. A view that would
    see none of the print's markers is not moved to. On the shipped curved path, set-up clears the over-centre depth
    and skips wrist locate. The first stroke hold still calls `_seed_hold`.
    With recorded over-centre views, `_skin_over` takes the first view with
    at least 50 depth points within 5 mm of the hold's foot and more than
    10 mm below the gauge tip. It adds the TCP-to-gauge-tip height difference
    to their median height. Round a bottle that hold had stood
    4.2 mm over the skin and been held again 6.0 mm higher. Taken from the views
    below instead (0.19 m off, another arm configuration) on two bottle setups,
    it put each hold's skin 0.4-3.9 mm low, near
    `page.height.wrist_depth_bias_m`; with too few points the overhead's markers
    stand it as before. With too few reads, and on a blind locate (no overhead
    pose), the arm points its wrist D405 at the page from a few rest-near poses
    on its own side (planned about the
    overhead pose tilted at most 10° from the base's z, `AIM_TILT_RAD`, its
    centre and turn kept: about a forearm print's 19-20° none was reachable,
    capped 22-24 were; the locate says how many views it reached), looking
    straight down first: each view is sought within 10° of the base's z from
    0.19 m over the page levelled (`inspect.top_down`, `TOP_DOWN`), and from as
    high as the print's smallest marker keeps 40 px a side (`MARKER_PX`; an 18 mm
    marker 0.27 m, `TOP_DOWN_MAX_M`), looking at its centre or 40 mm aside of it
    (`AROUND`), and only when none is reached obliquely as before (20-50°,
    0.18-0.24 m). Among the views reached, those seeing the most of the print's
    markers are taken before the least contorted (`inspect.markers_seen`: all four
    corners in the frame, none of its corners, edges' midpoints or centre on the
    tool's footprint, `tool_footprint`: the fitted tool's datasheet profile projected
    through the mount and moved onto the gauge's measured tip, which the CAD mount
    puts 11 mm off it): the pen and the machine stand on the camera's own axis, and
    over the silicone tile (2026-10-22) the markers in view read 75%, the footprint
    told the read from the missed in 91% of them, and 94% of those it left clear read. There three views 0.27 m up, 40 mm aside, saw
    22-23 of its 23 where the two 50° views taken before saw 14-18, and one read 21
    at 0.75 mm rms where a 50° view read 18 at 1.39 (3.86 at most). Their search
    solves each candidate's IK to 100 iterations: those that converge took 5, 71 at
    most, and the rest had taken 98% of a search (53 s before the first view moved,
    2026-10-22; three views now 11 s); each view says whether one was reachable and
    how long the search took. Views
    35-40° off from 0.18-0.22 m saw a forearm print's 12 mm markers 20-35 px
    and squashed and read none, where hovers facing them read 40-53 px
    (2026-10-21). The D405's ~651 px focal length puts a marker at 41 px from
    0.19 m, the tip 31 mm over the target on the camera's axis; the camera
    sitting 48° off the pen, such a view tips the pen 40-55° (the oblique
    views keep it within 30°), its wrist cube no lower than the tool mount,
    the side line 0.10 m farther (the ready pose's own cube reached 59 mm
    across it on that page), the placing joints (`base`, `shoulder`, `elbow`
    roles; `joint1`-`joint4` on the xArm) within 0.8 rad of the pen-down
    reference (`max_arm_rad`); every other check as before. On that page,
    replayed: views 10° off over the centre and four of its eight
    neighbours, camera 187 mm over the target, joint_0-2 0.37-0.71 rad and
    the wrist 0.52-0.69 rad from the reference, ~6 s to choose each. The
    locate then maps the
    median-stacked frames onto the page plane through the overhead pose, and
    reads the print's markers there (`inspect.view_fit`): one rigid move that
    most markers agree with, accepted as docs/stencil-frames.md describes. A
    view that reads none adds nothing. Curved set-up skips these locate views.
    Gauge holds and tracker readings can still use `track.lifted_fit` through their depth fallback. In a curved
    locate view, `_view_read` works directly on the camera images: the markers are read in the median frame and in each of the
    view's frames (plain and upsampled; one a median blurred, 3 of 5 frames
    read, 2026-10-21), each code's reads grouped by the place it read at (a
    false read elsewhere kept apart), each corner lifted by the pooled depth
    about it, and the print placed by those corners in 3-D
    (`track.lifted_fit`): each marker within 25% of its printed size, the most
    that keep their printed distances to one another within 2.5 mm and 5% (a
    misread or a false code stands a pitch off, or off the print), the layout
    fitted to them rigidly (laid round the skin's curve when they span both
    ways), accepted within 2.5 mm rms of that layout across each corner's ray
    (its depth noise lies along it; about a plane, a 44 mm forearm's own curve
    read 1.08 mm median against 0.88). A faded transfer on a forearm turned since it
    was laid gives with the skin: its true markers lifted 10.4-13.9 mm a side
    and 2.6 mm off their printed distances, 1.41 mm rms (2026-10-21). A view
    that places nothing says why, marker by marker, as does a gauge hold and
    an unreachable search view. Then the print's centre
    goes onto the page in use along its normal and its u axis turns into it.
    That page supplies neither shape nor tilt: carried onto a stale prior
    tilted 25° off the skin, the markers' spacing shrank by its cosine and
    misplaced the print 1.3-1.4 mm and 1.7° (synthetic; at 40° refused). No surface is fitted to the skin
    for depth: the gauge holds then measure it. Rectified onto the overhead's
    plane, 8.8 mm over a forearm's skin, a 50° view read no marker and the
    other a turn 0.5° off the holds' (2026-10-19); by depth both read. At a
    first setup the holds' own turn and shift then place the page. The
    poses combine by median, with the spread as sigma, and the result fuses
    with the overhead pose by inverse variance on x, y and yaw (`page.locate`
    sigmas). Two views or more that read the print past three sigmas of the
    two from the overhead pose (13.4 mm or 5.4° with today's) set it aside:
    the wrist's own estimate places the page (`overhead_set_aside` in the
    record). A forearm tattoo's resume (2026-10-20) took the overhead's first
    pose while its poses jumped 35-80 mm frame to frame; the fused page stood 14.5 mm and
    3.7° from where the holds put it, and their 7.8 mm shift came within
    1.2 mm of the curved limit. Replayed through `wrist_locate` on its
    recorded views, the wrist's page stands 7.7 mm and 1.3° from it, as the
    run's two other setups stood 4.8 and 7.0 mm, and the holds' shift falls
    from 8.6 to 1.3 mm by the replay's measure; those two and a silicone
    run's four fuse as they did. The run's
    `page.json` keeps both and the fused pose; `locate/` keeps the views.
    Each view is read by `page.locate.cameras` too (D405-2, `wrist_2`,
    through the session camera's preview, at its own URDF pose): its fit
    joins the views' in the median, is recorded under the locate's
    `further`, and one that reads the print counts as the view reading it
    (`locate/view<n>-<role>.png`).
    The first view is searched about the azimuth the last setup reached its
    first at (the carried paper's, `_view_hint`), and among every view only
    when none is reached there: every view took 39-43 s on the ros node
    before the arm moved (2026-10-20), three azimuths 0.6 s of a 27-32 s
    search offline. A view's azimuth is the page's, but its reach is the
    arm's, so the azimuth is carried in the arm's base too (`view_base_deg`)
    and turned onto the next page. Carried as the page's alone, a print
    turned 87-125° since its last setup missed it and searched every view,
    63-83 s, four setups running (2026-10-24). Which markers the tool hides is
    the print's, so on the same print both azimuths are searched together and
    the view seeing the most markers is kept; the page's alone when the
    base's lies within 15° of it. Replayed on the real arm model over the
    setups since 2026-10-22, the hint reached a view in every one. A search of every view that reaches none ends the locate:
    the next poses' searches, from where the arm still stands, are the same
    (three alike, 117-122 s, 2026-10-17/18/20).
  - The setup reads by one wrist D405, opened at its locate or first reading
    and kept open to the tracker (`setup_camera`; the goal's end closes it
    otherwise), each grab taking frames from now (`grab_both(fresh=True)`):
    opened at each reading it cost ~2 s (the pipeline and 30 frames of auto
    exposure) at each of a setup's 14-23 readings (2026-10-20). A reading's
    files are written behind it on one worker and the print in each camera's
    frames is read behind it on another (`_hold_tip`, `READ_WORKERS`), all
    settled (`_settle`) before the holds place the page, the tracker reads
    their frames or the goal ends; no step waits for either. On one worker
    both took ~13 s a hold on the silicone tile's 19 markers a frame, its
    holds 10 s apart, and held the setup 48 s after its holds (2026-10-24);
    the reads are mostly the markers' edge fits under the GIL, so one worker a
    camera, and the black print's pass fits only the codes the violet one
    missed (`stencil.find`, 67 to 52 ms a frame). A failed grab closes the
    camera, and the next reading opens one afresh.
  - At the start of every run the arm touches three points in the clear
    center, a triangle 20 mm (`touch.spread_m`) about the page centre, slowly (0.2 mm/s), under
    the touch guard (§8): it trips on the tip force from the joint torques
    (`safety.contact`, over its baseline 1.5 s into the slow leg) or, as the
    backstop, on tip lag.
  - The arm is meant to be rigid, but under load its joints, links and EE
    mount give ~1.5 N/mm at the tip while the encoders keep tracking the
    command (bench 2026-09-26: ~20 mm to ~30 N), so FK is wrong under load
    and a trip reads deep. Each touch's first contact is estimated from its
    recordings: the force ramp extrapolated to zero, and the overhead EE
    fiducial (`/tatbot/ee/<arm>`, from `tatbot_bridge`) against FK of the same
    frame, whose gap opens when the EE stops and the encoders do not; the two
    fuse by inverse variance. (The "camera sat 12–25 mm above the touched
    page" of rule 4 was this give.)
  - The page height is fused along the page normal from every sensor: the
    overhead page, the wrist D405 depth plane (a flat page's only: on a curved
    one it is a plane over the skin, and neither it nor the `planes:` report
    enters) and each touch's first contact (`page.height` sigmas). A source far from the rest is named in a warning,
    never dropped. An unavailable D405 plane is explicitly reported and contributes
    no wrist height. Each locate view retains paired RGB, raw z16 and metric depth,
    native intrinsics/distortion and units, depth-to-color extrinsics, hardware/host
    timestamps, per-frame measured joints and the FK/page/TCP transforms under `locate/depth*.npz` with matching JSON metadata. Rejection
    evidence distinguishes missing page depth, points outside the prior height band
    and an unsupported plane; the raw capture permits replay before changing fusion.
    `tatbot ros inspect --depth-only` records the same evidence at the current held
    pose without motion, with a fresh D555-owner capture and tracked-page reference
    when available. Native `ros touch --move` remains the way to visit unloaded
    writing poses. Its report separates local paper height/tilt, nominal FK clearance
    and camera-relative tip-to-plane clearance, including observed support and
    the uncalibrated 8 mm camera-to-tool floor. Missing/stale/rejected depth reports
    a fallback reason. This observation is valid only for its capture and changes no
    drawing command; qualifying camera-to-tool geometry and cartridge state is
    required before an explicit calibration preview/apply can adopt a correction.
    This height fusion estimates one page-centre offset. Wrist depth crossed through
    FK shares that model's pose error; it is not camera-relative tip-to-paper feedback
    and does not correct position-dependent arm error. The camera keeps the tilt (`touch.fit_tilt: false`): three
    touches 24 mm apart swung 7–13°. A touch trips with the tip pushed up to
    the top of its stroke, so the fused page is where the tip meets the paper
    there, whether the tattoo machine runs or not. `motion.yaml` `pen.mode`
    `press` draws `pen.press.lift_m` (−2 mm) under it with the machine off;
    `ride` rides `pen.ride.fraction` of the fitted tool's stroke over it with
    the machine running (§4.4, docs/tools.md).
  - Lateral accuracy is bounded by the fixed-camera chain: registration
    median about 4 mm, and the two arms disagreed by 8.7 mm / 2.6°. A design
    placed at least 5 mm inside the clear center stays on the print.
- **Improving lateral accuracy later** (M5): the wrist D405 observes the same
  stencil at run start, which gives an arm-relative page pose. The fixed
  cameras then track only motion relative to that registration, so their
  constant bias cancels.
- **Station:** registered only for dipping tools (§6, §7).

### 4.4 Execute: `tatbot_session`

```
tatbot ros draw program.json
```

The executor starts at the first op, or at `--from-op` when supplied. It skips
ops whose last progress row in the arm's ledger is `done` or `skipped`.

**The pen** (`tatbot_motion.pen_down`). Before any motion the executor
resolves how the pen-down path meets the touched page, `motion.yaml` `pen.mode`,
and refuses a program prepared for another tool than the fitted one. `press`
keeps the tattoo machine off and presses `pen.press.lift_m`, settling 1 s at
touchdown. `ride` runs the machine and rides `pen.ride.fraction` of the fitted
tool's `stroke_mm` over the page, settling 0 s, since a running tip that dwells
dots the page; it needs the tool's `stroke_mm` and a positive
`tip_out_at_top_mm`, or a tube-end contact reference for a needle cartridge
(docs/tools.md), and a switch that answers, or the run is refused before any
motion. `hover` keeps the machine off and holds the path `pen.hover.height_m`
(6 mm) over the modeled page during the stroke. The run's first event says which
(`pen down: …`), and `page.json` records it.

**Rehearsal in the air.** `--rehearse` runs the program with each stroke
planned above the surface. It uses the same page setup, gauge holds, hover
stops, stencil follow and re-setups as an inked run, with every resource hovering
(`tatbot_contracts.ros_program.rehearsal`).

```sh
tatbot ros up --hardware real --estop udp --page stencil --probe
tatbot ros draw prepared/program.json --rehearse                    # 6 mm over the skin
tatbot ros draw prepared/program.json --rehearse --standoff-mm 8    # higher
for i in 1 2 3; do tatbot ros draw prepared/program.json --rehearse || break; done
```

- Dips are skipped: a rehearsal drops every `dip` op and palette cap, and a
  rinse becomes a manual change. Resources of one tool become one ink, so
  their tool changes go on without landing. A cartridge swap to another tool
  still lands. `--dry-dips CAP` keeps the dips instead, each a dry one at that
  cap (declared present, whatever it holds): the approach to its hover, its
  drop included, and the return, never into the cap and the machine never on,
  so a dip's travel is measured without ink. `--real-dips` keeps every dip and
  rinse as the program has them instead, each into its own cap (`dip_in_cap`),
  the machine off: the dips practised over empty caps, which must be declared
  with their inks and levels as for an inked run (`tatbot ros palette load`).
- The tattoo machine stays off and the snag guard is not armed; the pen trim
  keys still move the path.
- The post-draw inspection is skipped. The arm lands after each run unless
  `--hold`.
- `--standoff-mm` sets the planned stroke height of the tube end over the
  measured skin (3-20 mm). The session requires a stroke height of at least
  the fitted cartridge's `needle_reach_mm` plus 1 mm (5 mm for the 3RL)
  because the stopped needles can rest anywhere in their stroke. During page
  set-up the wrist gauge estimates the tube-to-surface gap at each readable
  hold. A curved set-up adjusts its holds toward `touch.start_above_m`.
- Each rehearsal is its own run (`ros-draw`): its `track.jsonl`, page events
  and page rows show every reading, follow, skin reading and set-up the
  inked run would make. `rehearsal.of` in its program is the source
  program's digest.

**The pen trim** (`tatbot_motion.trim`, `motion.yaml` `pen.trim`). The
operator's drawing keys on the station keyboard move the pen-down path along its depth
axis while the arm draws: Fn+W lifts it one `step_m` (0.25 mm, lighter), Fn+S
presses it one step, Fn+X sets it back to 0, within ±`limit_m` (4 mm; the
Demo page's trim bar shows it, yellow at the limit). A held key steps once.
At the default ride on a level, correctly gauged surface, +4 mm trim puts
the 3RL’s fully extended needles nominally 1.7 mm above the surface by the
datasheet. Negative trim is limited relative to the planned ride over the
highest skin read along the stroke. At +4 mm trim the tube stands a nominal
5.7 mm above the level surface. With no skin reading at the stroke’s own
hover, the deepest allowed trim is −2.5 mm. Where the highest qualifying reading is below the
field, the cap allows that much additional depth, within the keys’ ±4 mm range.
The 2 mm limit held a forearm tattoo at −2 mm for 141 presses where the
wrist read the skin up to 4.06 mm under the field (2026-10-20). The trim
belongs to the cartridge on the arm (the resource's tool) for the whole
run, so a rinse carries it to the next colour (2026-11-02; it was the
resource's, and every colour change started the depth over): each change is a
`pen_trim` ledger row naming its `cartridge` and the resource on it, and a
`pen_trim` event, and a resume starts each cartridge at its last one; a new run
starts at 0, or at `tatbot ros draw --trim-mm=1.0`, which the run writes as its
first `pen_trim` row, within the limit, so nobody races Fn+W or Fn+S before the
first stroke. At 0 a needle cartridge on the xArm rides its tube 1.7 mm over the
gauged skin (`pen.ride`), the depth every xArm run was keyed down to by hand
before 2026-11-17.
- A needle cartridge's stroke takes the trim no deeper than
  `page.surface.rigid.trim_stop_m` (2.5 mm since 2026-11-20; 0 from when
  `pen.ride` took its depth, 2026-11-17; 3.3 mm before, and 2.5 mm, `skin_stop_m`, until the first depth
  holds, 2026-11-11)
  past its plan over the highest skin read along it: its own hover's readings and, past its ring, those near its path
  (the ride's, below); a stroke whose own hover read no skin counts the field:
  the hovers about its path may lift it, but a sink they read never takes it
  deeper (`_cap_for`; the `sent` row's `trim_cap_m`). A deep trim reaches
  only as far as the stroke's hovers read the skin sunk; the keys' own trim
  stays theirs, a press past the cap moves nothing on the arm and says where
  the stroke holds it, and a stroke it holds says so (a `pen_trim` event).
  A set-up and a resume ease a trim kept deeper than `trim_stop_m` back to
  it (a `pen_trim` row with `eased_from_m`, and an event). With one trim per
  cartridge, depth keyed for one sunk stretch of a forearm otherwise carried
  onto strokes, fresh fields and resumes it was never pressed for, up to the
  needles 3.0 mm past the gauged skin (review, 2026-10-21). Replayed over
  that tattoo's last presses at ±4 mm: 41 presses on a stroke read 0.15 mm
  under the field held at −2.65 mm instead of −4.0, the resume's −4.0 went
  back to −2.5, the strokes read 4.06 and 3.69 mm under took the keys'
  −4.0, and nine earlier strokes held 0.06-0.24 mm.
- On a flat page every stroke knot uses the page normal. On a curved page the
  drawing knots interpolate surface normals along the stroke. Travel to the start
  and descent use the start normal, the ending lift uses the end normal, and an
  initial liftoff uses the normal under the tip or the page-normal fallback.
  Each knot carries its depth axis and `dq_dh`, the joints per metre along it
  with the tool's rotation held (`clik.depth_sensitivity`). For a trim h, the
  sender applies a first-order joint offset to the existing plan without solving
  IK again (`q + h·dq_dh`).
  Over drawing poses that lands within micrometres at 1–2 mm and within 53 µm
  at 4 mm; a full re-plan of a 40 s stroke takes 4-9 s.
- Strokes run 10-60 s as one goal, so a change does not wait for the next
  one. A stroke goal starts on an explicit stamp, and a change replaces the
  running goal with the same knots from `lead_s` (0.1 s) ahead, easing to the
  new trim at no more than `speed_m_s` (2 mm/s), on the same time base: the
  controller runs the replacement from the knot that holds now, which is the
  running goal's until the change starts. One change eases in at a time; one
  that would not settle before the goal ends waits for the next goal.
- The pre-planned next stroke starts at the trim the last goal ended at. A
  plan from the measured joints (a resume, a drifted pre-plan, every stroke
  after a hover stop) eases its trim in from 0. The first descent knot within
  `approach.final_m` of the last descent knot, measured along its depth axis,
  sets the requested finish time. The ramp can exceed the keys' `speed_m_s`
  to finish by that knot. If the knot comes before `pen.trim.min_s` (0.2 s),
  the ramp continues into the slow stretch. A resume trimmed more than
  `resume_reapproach_m` re-approaches.
- Fn+Enter (`enter`) answers a waiting pause or latch with `continue`. After a cartridge
  swap lands the arm, `client draw` waits for it, the new cartridge in its
  mount, and hands the swap back; `tatbot ros draw` then records and measures
  the cartridge and resumes the run (§6, Cartridge swaps). Ctrl-C there leaves
  it to resume by hand.
- Fn+E (`dip`) dips now and makes every later dip a step sooner; Fn+Q
  (`fewer_dips`) makes them a step later: the dip scale of a dipping cartridge (§6).
- **The depth hold** (`pen.trim.hold`). On a person the depth is the
  operator's to see. A program whose `substrate` is in `hold.substrates`
  (`human_skin`) holds before a needle cartridge's first dip, at
  up to `hold.samples` (7) places on that cartridge's own lines, so the dry
  needle's marks are inked over (`curved.depth_points`): the one nearest the
  drawing's centre, then each the farthest from those before (its outer
  limits first, then between them) while it stands `DEPTH_APART_M` (8 mm)
  from them, visited nearest next. The 50 mm triskele's seven stood 16-22 mm
  apart; a cartridge's 9 mm spiral is held once, not seven times 2-3 mm apart. At each the pen
  goes down as that stroke would from there (page checks, hover, ride and
  the trim's cap alike), the machine running and no ink on the needles, and
  stays. The first starts at the cartridge's trim, or `hold.start_m` (+4 mm)
  when it has none; each after it `hold.lead_m` (1 mm) over the median of
  the depths held before it. Fn+S and Fn+W trim it as in a stroke; Fn+E
  takes that sample's depth, without a step of the dip scale; Fn+X puts it
  back to the key step nearest the sample's starting trim (elsewhere Fn+X resets the trim to 0).
  A skin stop drained at the hover sets up the page afresh and leaves that
  sample untaken, before ride or power. The depth-hold loop checks whether
  the hold is still due, honours a cancel or land before trying again, and
  ends the goal after `SETUP_MOVES` consecutive post-hover reacquisitions at
  the same untaken sample. The machine is off. The arm attempts its usual clear
  path to rest and holds short if that path lacks clearance. An operator's
  Continue after a switch pause or latch remeasures the sample. Snag-guard
  trips during a depth sample are counted per sample as in a stroke
  (auto-withdraw on the first, fresh set-up on the second, operator decision
  from the third).
  It reloads the samples already taken from the ledger on each attempt.
  The machine stops and the pen lifts after each.
  Once all are taken the cartridge's trim is the deepest sample's keys, and
  the strokes ride over it by the other samples' depths, each weighed by its
  inverse distance squared in print millimetres (`curved.Sampled`, as the
  turned checks' lift): never deeper than the deepest sample, and the keys
  still move the trim. A forearm takes the needle differently over its crest
  and its flank, and the arm's error turns with its pose; no hover reads
  either, so the samples stay out of the camera's field, whose hovers,
  checks and ride would read a depth folded into it back as skin off the
  field (2026-11-17, the triskele's 50 mm over 4 mm of a forearm's relief).
  A set-up or resume that eases the trim back to its cap eases each
  sample's depth with it. Then the cap is dipped and the run draws. A
  sample nobody takes goes on in another `window_s` goal; a land, a latch
  or a cancel ends it untaken, and the run holds again at the samples left
  when it goes on. Its `depth_hold` ledger rows (`holding` and `sampled` per
  sample, with its print place, the depth keyed and held, and how long the
  machine ran there, then `taken` with the layer, or `left`) keep a resume
  from asking again and give the viewer's trim cell its text while it waits:
  `depth 2/7 +0.75 · Fn+E takes`, yellow, or `depth 2/7 -2.75 held -2.50 mm`
  when the skin read holds the keys back. `hold.samples: 1` holds at the
  first stroke's start alone (2026-11-11 to 11-17). A rehearsal (the machine off) and a
  program for silicone hold nothing; to practise on silicone, compile the
  design with `substrate: human_skin` in its inks file (`tatbot art bundle --ink-substrate human_skin`).
- The keys are F13-F18, which no typing sends, so the keyboard is never
  grabbed. Fn never reaches the host: the keyboard's own keymap (VIA) puts
  F13-F18 on Fn+W, S, X, E, Q and Enter. `ros/tatbot_keys_relay` on the station node reads every keyboard's
  evdev and sends `TBK1 <key>` per press over UDP to `stack.yaml` `keypad.port`
  (7644) on the ros node (`tatbot ros relay-install --keys` installs it as
  `tatbot-keys-relay.service`). There `tatbot_session.keypad` publishes
  `/tatbot/keys/<arm>`. A held key sends once; no other key is sent. The
  keypad takes datagrams from `keypad.from_addr` alone, which `tatbot ros up`
  resolves to the station node's `lan` (unset: this host only), as the e-stop
  reader takes its relay's frames alone. The keys are the drawing arm's, the one
  arm `stack.yaml` `arms` drives.

A riding stencil diagnostic can carry `writing_height_reference`: a completed
run id, the digest of a `page` that run measured and a positive lift of at most
3 mm. The run still touches its page. The executor holds a minimum writing
height relative to the tracked overhead pose, then applies the lift to the
writing buffer, so a lower fresh touch estimate cannot cancel it. The reference
requires the same fitted tool and calibration and physical print, a target
within 45 mm, and tracked pose agreement within 3 mm and 0.01 rad. It only raises the ordinary path by at most 3 mm and stays below
10 mm hover. A curved page refuses it before the arm moves: it measures along the
overhead pose's plane, and a curved page's depth is its field's. An ordinary path already above the requested minimum stays there.
Refusal leaves the normal geometry and guards intact. This is a
local writing experiment, never an adopted TCP or page calibration.

**The tattoo machine** runs during riding strokes, depth holds and powered dip phases (§6). The switch is
`stack.yaml` `machine`: `pi`, the palette Pi's machine relay (§7), or `sim` on
mock and fake hardware, for the drawing arm, the one arm `stack.yaml` `arms`
drives. With a machine switch or a keypad, the launch refuses a stack that
drives more than one arm.
- **On** before each stroke goal is sent, which the switch must report within
  `machine.confirm_s` (2 s); the pen-up travel and descent that follow give it
  time to spin up. The session checks the driver latch, controller error and
  e-stop before requesting power and again when confirmation ends. A latch
  callback can switch off while the reply is outstanding. A confirmed pulse
  appears in the machine events even when the latch interrupts the start.
  A blocked start enters the latched decision path. A switch failure with
  healthy arm readings pauses with the switch's reason. After `continue`, a
  stroke or depth sample remeasures before requesting power again.
- **Off** whenever the loop waits for a decision (a latch, an uncertain op),
  before a dip or a cartridge change, when the loop ends, and at once when the arm latches. So
  locate, the touches and any Touch goal run with it off: a running tip on a
  0.2 mm/s touch would strike one spot for ~30 s.
- The session sends the Pi `MCH1 <seq> <on>` every 20 ms, off as well as on,
  and counts the machine running only on an answer to a command sent since it
  asked. The Pi powers it only while those keep coming, and cuts it on the
  e-stop by itself (§7, §8).
- The events say `machine on` and `machine off`; `meta.json` records each arm's
  `machine_switch`.

**Run start.** The executor takes the page pose (the stencil's newest
`/tatbot/page` crossed into `<arm>/base_link` through tf, or `page.fixed.<arm>`
with `page.source: fixed`). It then moves in joint space to the tool over the
page centre at the standoff. The xArm's staged rest pose sits inside every joint
limit, with the smallest margin at `joint4` (1.019 rad).
Every joint-space move (`ready.joint_move`: the locate's views, the ready move,
rest, the station's ways) is a quintic under the pen-up joint speed and
`ready.JOINT_ACCEL_RAD_S2` (1 rad/s²) and `JOINT_JERK_RAD_S3` (5 rad/s³, the
jerk a quintic starts and stops with): on the speed alone the ready move from
the last locate view peaked at 2.4-2.7 rad/s² and the tip rang 0.6-0.7 mm after
it stopped, and the drop from the high ready pose took 50 mm toward the skin in
0.5 s (2026-10-20); capped they take 2.0 and 1.3-1.6 s.
A pen-up joint move adds a slow lift-off when **every** shoulder and elbow
joint starts less than `ready.MARGIN_RAD` (0.0667 rad) above its lower stop
and the largest joint displacement exceeds twice `ready.LIFT_RAD` (0.2 rad
in total). The first quintic covers 0.1 rad of that joint's travel at up to
`LIFT_RAD_S` (0.1 rad/s). The remaining quintic starts at the first one's
peak speed. On the earlier arm the stops carried the load at rest and joint_3's
velocity integral sat at its clamp against its gravity feedforward. At
lift-off the wrist fell ahead of its reference until the loop caught it:
10-13 mrad leaving at 0.05-0.1 rad/s, 17.6-18.2 mrad at 0.3-0.5 rad/s.
The locate's views go at the pen-up joint speed too: at a third of it joint_3,
lowering under 0.3 rad/s, chattered at 5 Hz as each move slowed, the tip
2.8-6.7 mm on the 5-8 s swing from rest (now about 3.5 s) and 3 mrad for 5 s
between views.
With `touch.enabled`, a flat page using the wrist gauge measures five holds.
On the flat contact path it makes three page touches (§4.3) at (−s, −s), (s, −s), (0, s) about the
page centre, s = `touch.spread_m` (20 mm): touches spread over the clear
centre landed on the printed border. Each touch starts `touch.start_above_m` (10 mm)
above the last touched page, or above the camera's page after a restart, and
lifts `touch.lift_m` (20 mm) after its trip. `plan_touch`
descends fast to `slow_above_m` before that height and then slowly, and the
session arms the tip-lag guard (`guard_mode = 1`) at the first slow knot, so
the fast leg's own lag cannot trip it. With `slow_above_m` at
`start_above_m` (both 10 mm) the fast leg is empty and every touch descends
slowly and guarded; the controller’s collision trip is the backstop. The
touches give the height; the tilt stays the camera's unless `touch.fit_tilt`
is on (it is off), when the plane through the three contacts gives both. The
camera keeps x, y and yaw. The correction `inv(camera) · touched` holds the
run's page at the touched height; a page that moves later stops the run
(below). With `touch.enabled: false` (mock hardware) the camera or fixed pose
is used as it is.

**A fitted surface** (`page.surface.mode: fitted`, the default) uses the
overhead page as the base of a surface (`tatbot_motion.surface.PageSurface`,
`tatbot_session.curved`):
- Curved stencil set-up starts from the overhead page and skips wrist locate
  and set-up holds. Stroke holds aim for a 10 mm stand and read the print
  there. A stroke that lowers the pen gets a hold before its hover when its
  start is more than 20 mm (`HOLD_SHARE_M`) from every hold since the last move (`_stroke_hold`, `_gauge_point`: stand
  high, step to the skin, its frames' agreement); the page and its field are
  placed again on the holds so far (`_place_by_holds`; `curved.fit` takes one
  hold's skin alone), and the hold is read into the tracker. A stroke whose
  hold reads no skin goes down nowhere: the goal ends. Each hold stands at
  the full hover, and the gauge reads the skin under
  the tip as a quadric over the plane's own support, the 8 mm about the tip
  left out (`gauge.measure(curved=True)`). One plane through a gauge frame
  sits 2.5-3 mm under a forearm's crest (synthetic, 40-60 mm radius); within
  ~8 mm of the tip the depth reads the skin 1-3 mm off either way. The
  quadric reads synthetic forearms 0.13-0.19 mm short and today's 20 flat
  holds within ±0.35 mm of the plane gauge. It reads only the surface within
  40 mm of the tip (`gauge.SUPPORT_M`): on a skin pinned over a raised holder
  the mat 50 mm under the crest filled the image box, and under window glare
  it was most of what the depth read. Inside that support, the quadric weights
  points by `1 / (1 + ((r - core_m) / RING_M)^2)` and seeds IRLS and its MAD
  scale on the inner `RING_M` (12 mm) annulus past `core_m` when populated,
  limiting outer-annulus Taylor leverage and rejecting pale mount edges or
  step drop-offs that enter the 40 mm sphere. A hold's frames (`page.surface.frames`,
  15 by default; 25 before 2026-11-18) are read in pooled
  fives (`page.surface.pool`, `gauge.pool`: each pixel's median where most
  frames read it); single frames on that glare spread 4 mm, pooled ones ~1 mm.
  The print's markers are read in every colour frame taken, not only the pooled
  depths: on a faint bicep transfer (2026-10-24) a frame decoded 0-4 of
  its six markers, a different few each time, on OpenCV 4.6 (the stack's then),
  and three of five holds read none or one in their five; in all 25 three
  holds kept two in their printed shape. A well-read print reads the same.
- A curved page, set up afresh every time, starts on the overhead's
  own page. Only the eligible XY offset from the last setup carries (the
  tool's ~7.9 mm). That offset rotates with the pen heading. The fresh
  overhead supplies yaw, height and tilt, and
  `_level_prior` clears the last field before the ready move.
  The overhead reads each skin 4.7-9.3 mm over the gauge's, its own way: a
  silicone's correction carried into a live forearm's set-up stood its first
  hold 7.6 mm over it (2026-10-20), and a later silicone's would have stood
  the next forearm's ready pose and first hold 5.3-9.0 mm over it,
  the ready move's floor 0.4-4.1 mm. On the overhead's page the ready move
  and the first hold are judged as at a stack's
  first setup: replayed over the forearms' fields, the ready pose and the
  first hold 14.5-18 mm up, the floor 9.5-13 mm, and the first hold steps
  down to 10 mm on frames that agree.
- That page is level when the overhead's newest reading holds fewer than
  `geometry.TILT_MARKERS` (3) of the print's markers, none read included
  (`_level_start`, `geometry.level_page`). Its normal becomes the base's z,
  its turn about it is kept, and it pivots about the centroid of the marker
  corners read (else its origin), so a wrong tilt does not move the markers'
  place. Round a 33 mm bottle the overhead read two 12 px markers, in one
  frame in five. Its page stood 35 deg from the base's z, and the first hold
  read the skin 72 deg off it and 6 mm under it. The first hover then
  aborted as "the sheet moved", and the set-up afresh stood 20 deg the other
  way. Levelled about those markers, the skin the gauge read stood 1.8-4.1 mm
  over the page. The sheet watch keeps the overhead's own pose, and a page
  read from three markers or more keeps its tilt.
- Level is only where a curved page starts. Under fewer than three holds
  (`_skin_normal`), its normal becomes the mean of the skin normals its holds
  measured. Each comes from a quadric over the depth about the tip
  (`gauge._curved`), so no shape is assumed, averaged over the hold's frames.
  A hold that steps or retries contributes at most its final reading (once),
  and only when it is kept and its frames agree within 5 deg
  (`SKIN_NORMAL_SPREAD_RAD`). If every try fails, the gauge marks all of that
  touch's readings unused, including a reading before a step that saw no skin.
  Its height and turn come as before; three holds or more give a plane through
  them. Round the bottle the skin under the print faced 25-30 deg from level,
  and a level page under its holds read a 50 deg turn 12 mm out with 6 mm of
  relief. One hold's own normal stood within 0.1-3.2 deg of the bottle's
  surface fitted over three runs (2026-11-23).
- A page's first hold stands over the higher of its prior page and
  the skin the overhead's marker corners put under it (in 3-D, within
  12 mm), less the offset the last setup's first hold read between them and
  the skin; each setup logs that offset (silicone 8.1-9.3 mm, a live forearm
  6.1 mm, 2026-10-19/20). It never stands lower than the prior puts it. A
  hold any of whose pooled readings puts the tip more than 2 mm under the full
  hover is raised by the nearest at once, whatever the others read. One more
  than 2 mm over it goes down only on a firm reading (three pooled readings
  at least, agreeing within `gauge_spread_m`: one alone agrees with itself),
  by the nearest and 5 mm a step, three steps at most, a further step only
  after a reading within 1.5 mm of where the last aimed. On a forearm's
  flank (2026-10-20) readings 7.9-19.7 mm apart had taken the tip 8.7 mm down
  by their median, to 4.8-7.1 mm over the skin by its fields.
- The holds after a page's first fly there open-loop and unguarded. Each
  starts `touch.start_above_m` plus 0.5 mm (`HOLD_NEAR_SKIN_M`) over the skin the nearest firm reading of
  the page put within 28 mm (`HOLD_NEAR_M`; `_skin_near`): one taken before
  the hold the pen stands at when one is that near, else that hold's own. On
  the bef888 silicone (2026-10-25) a 21-hold setup's re-holds went
  from 12-13 to 1-2; replayed over 83 curved setups (638 later holds),
  218 to 137, starts under 7 mm 52 to 27. Without such a reading, inside
  the patch of the first hold that read firm (its convex hull over the page)
  each starts `touch.start_above_m` and 1.5 mm (`HOLD_SKIN_M`) over that
  hold's own skin, a quadric through its patch (`_first_skin`), along its
  normal there (`_hold_start`), and steps as any hold. Elsewhere, when
  over-centre locate depth is available, the calculated stand is
  `touch.start_above_m` plus 1.5 mm over that depth. The shipped curved
  set-up leaves that buffer empty. On the silicone tile (2026-10-24),
  the first hold placed by that depth read 9.96 mm. A hold outside its
  patch stood 16.2 mm by the fallback below and was held again.
  When none of those sources supplies a stand, the hold starts 5 mm
  above the last firm stand that needed no step (a step toward
  the skin is no depth until a reading there confirms it), and comes down a
  step: started there, holds read 13.7-17.1 mm and took two readings or three
  each (2026-10-20), and on skin 6-9 mm higher than under the hold before
  stood 0.9-4 mm over it (2026-10-13/20, before that rule). Replayed through
  `_gauge_point` over the last setup of every curved run since 2026-10-13
  (63, each hold's recorded patch and readings), the 940 readings became
  799 (2026-10-20's five setups: 12, 10, 10, 11 and 9 to 7, 7, 7, 7 and 6)
  with the same points, and no hold after the first started
  under 9.1 mm over its field (by the stand rule alone: 8.1; median 12.2,
  was 15.8); no step toward the skin was taken on frames that disagree.
- The skin each hold sees, carried into the base by its pose and pinned at
  the tip, is fitted as a spline height field over the page set up (as stiff
  as the holds' own skin allows: each hold is predicted from the others), skin
  past the print (the mat) left out; the page record holds it. When just one hold supplies points,
  the fit chooses stiffness by holding out points within that hold and has no independent hold residual.
  Its set-up line gives the field's
  relief along the program's strokes, beside the gauge points' span, and
  over all the skin fitted: that skin reaches the forearm's flanks, and a
  14 mm heart's fields spanned 0.8 mm along its strokes where their extent
  read 18-24 mm (2026-10-21). The page plane through the gauge points is
  only the field's base frame (points in a line, under one stroke, fix only
  the tilt along it: about it the plane keeps the overhead's, `fit_plane`): the field's own constant and slope terms
  carry the height and strokes are lifted off the field alone; only a
  clearance past the field's extent (a liftoff, `height_over`) measures
  from the plane. A field held to its holds' span would be wrong on a
  forearm: past the corner holds a 25-30 mm arm's skin falls 4-7 mm below
  them under a 30 mm design (synthetic, `test_curved.py`), and a field
  clamped down onto a crest between holds would put the needle deeper. Holds that read no print leave the
  page where the overhead's slide puts the last placed one, as on a flat
  page.
- A flat page set up again mid-draw (`_reacquire`) is held on the page in use,
  moved in its own plane as the overhead's marker readings of the last
  `max_lost_s` put the sheet (`_kept_page`): the last holds' height and normal,
  never the overhead's pose, which with the arm over the sheet tilted 11.5°
  and rose 3.8 mm (one of ten re-setups, 2026-10-19). Its holds and locate
  views are made on it, the old field on it and no earlier correction (their
  pen clearance and the views' corners are judged there), and holds that read
  nothing keep its place. Without such a reading, or when the markers read
  the sheet risen or sunk past 4 mm along the page's normal (a lifted limb:
  its holds would stand that far in the skin), it is set up as a first setup
  is, from the overhead's pose, which rose with the sheet, measured once the
  arm has cleared its view. No mid-draw set-up starts from the paper this
  run's first setup touched (`_carried_paper`, within 15 mm of the risen
  pose): on a limb lifted 12 mm it put the ready move and the first hold 2 mm
  in the skin. A run's first setup on a flat page carries that paper only
  while the cameras' page stands within 4 mm of it along its normal.
- The print's millimetres are arc lengths on the skin: a transfer wraps a
  gentle curve without stretching. The chart unfolds the surface from the
  page's centre triangle by triangle from its edge lengths (Inkmap's
  intrinsic unfold), so a design placed in print mm lands in print mm.
  In the chart margin just outside the fitted edge, a normal projection keeps
  a converged foot on either side of the edge. A bounded iteration that
  ends inside the fit also keeps its foot. A runaway takes the nearest
  fitted grid point. Clearance outside the fit uses the base plane.
- `plan_op` and `plan_hover` take `surface` and `lean`. By default the pen
  follows every surface normal. The stack uses `PenLean(9°, 5 mm)`, smoothing
  the normals over 5 mm on either side. On a curved page, print samples are at
  most 0.5 mm apart. From each print point, the pen is placed along its own axis
  by the requested normal clearance (ride height plus any deposition lift)
  divided by the dot product of the pen axis and surface normal. The hover target
  lies above the stroke start along the start normal. A flat or absent surface
  uses the planar path. Consecutive vertices at the same print point keep
  their individual deposition lifts and distances along the lifted stroke,
  including through corner blending. An end whose only motion is a change
  of lift stops there, even when the other end flies.
- A stroke point far from every hold is drawn on the field's extrapolation;
  each stroke's hover reads the skin it rides there. A move read while a stroke
  holds or draws, by a hover's wrist readings past `page.track.stop_m` or by the
  overhead's watch, and any other set-up mid-draw, stops the drawing as a
  set-up's move does (`_reacquire`): the arm lifts, clears the overhead's
  view and waits for the sheet still, and the page is set up afresh where it
  lies. The executor clears the old height, tilt and field and requests the
  overhead page. A previous in-plane correction can survive a fresh set-up.
  `go_ready` stops clear at `READY_HIGH_M` instead of descending to the
  standoff on the overhead's unverified height, and the first hold descends
  from clear onto `touch.start_above_m` plus one wrist-gauge step (up to the
  overhead's `sigma_m`) over that page, stepping lower only by the wrist's
  readings; the stroke then holds on it, as any hover after a set-up does
  first (`_rehover`). If that look stops, the stroke takes its hold and
  reads again on the replacement page. A curved rehover needs a skin reading.
  After `SETUP_MOVES` consecutive rehover set-ups the goal ends before power
  or dispatch. The owner (2026-11-19): previous positions are not safe
  to travel to once the skin has moved, so the wait before the set-up afresh
  leaves the arm clear (no ready move over the page before the move), and in
  it the wrist's reads of the print from where the arm waits count as the
  overhead's: the sheet is there while either read it within `retreat_s`,
  still once three wrist reads agree within 2 mm (on a forearm the overhead
  read the print in 7 of 15 samples). The wrist can end the stillness wait.
  Set-up then requests the overhead pose as described under **Page motion**.
  The watch at a hold reads a move relative to the page, including its follows.
  Before the first accepted hold fit, the overhead supplies the initial
  reference. With one or two print-reading holds, qualifying reads of at
  least two markers can shift the page. From three holds, a qualifying
  marker-turn estimate may also rotate it. An additional turn fitted from
  hold positions needs five sufficiently spread places. Each hover’s reading
  corrects its stroke (on that day’s still runs the first hover read
  0.2-0.6 mm from where the set-up’s holds placed the page).
  A long stroke rides the field from the holds so far and, with the machine on, its live readings (the owner: "map + live riding"). Each
  stroke's hover reads the skin under its start and the stroke rides its
  highest reading over the field (never deeper), point by point where the
  reading covers its path; a hover that reads nothing rides `skin_stop_m`
  (2.5 mm) high, and skin past `skin_stop_m` over the field sets the page up
  again before an inking pen goes down; a person's depth samples key the
  depth by feel on top. The ride runs only with the pen riding (an inking
  program, the machine on). The watch's marker reference is the
  overhead's reading up to the newest hold whose reading of the print placed
  the page (`_placed_at`), not the set-up's end: taken after that slide, it
  read the slid sheet as the page's, and the watch saw none of the 41 mm
  the overhead measured. A gauge reading in one frame has no spread to judge
  and is no hold, as one whose frames disagree. A hover's skin is turned by
  the camera tilt the fit took out of the holds' (`curved.untilt`).
  The holds stand square to the page, and so does the pen on
  every stroke while the skin's normal, smoothed along the stroke by a local
  line fit over `pen_lean_smooth_m` (5 mm) either side, is within `pen_lean_deg`
  (9°) of the page's; past that the pen leans toward the normal only as far as
  keeps it 9° off it (`tatbot_motion.PenLean`). Turned to every normal (0°, the
  default from 10-13 to 11-17) the needle turned up to 13° within a stroke
  and 20° between strokes on gently curved silicone, a quarter of it the
  fitted field's bumps (two silicone draws, 2026-11-17); held within 15° it
  does not turn there at all, and round a 37-45 mm forearm it turns half as
  much, never more than 15° off the skin (97% of the depth). Where the pen
  leans, the arm's own error turns with its pose. On a skin
  round a bottle (~33 mm radius, 2026-10-24) the hovers at one end of the
  drawing read it 1.4-1.8 mm over the holds' field and those at the other
  0.0, where the holds read the same skin on it: pinned at the FK tip, the
  skin moves with the arm's error, ~0.35 mm of it the camera's tip turning
  about the TCP and ~1.1 mm the arm's configuration (joint_1 57 against
  80°). The strokes' hovers read the skin
  at their own pose and the strokes ride it.
  - Five holds carry a human forearm under a 30 x 30 mm design. Synthetic
    arms of 30-60 mm radius, tapering 3%/cm, their axis tilted 10-15° along
    the arm (`test_curved.py`): noise-free the field is within 0.1 mm, and
    with each hold 0.2 mm off at random within 0.35 mm. With the camera
    looking across the arm, the far flank grazes and the field is 0.6 mm
    off: turn the arm so the camera looks along it.
- **Wrist rigid follow.** With curved per-stroke correction disabled and rigid
  follow enabled, `page.track.mode: correct` installs `curved.RigidWatch`.
  The shipped configuration enables per-stroke correction instead.
  - Each hover's and lift's reading of the tip on the print is compared with
    what the gauge holds read at that place. Their field carries the arm's
    and the reading's own error there.
  - A reading within `follow_m` (2 mm) says the stencil stays. One past it is
    held until a second, at least 3 mm away (the hover's second view),
    agrees on one rigid move within 1.5 mm. Both are views at rest.
  - Once two views at rest agree so, the whole page surface, its pose,
    height field and chart, moves with the stencil
    (`ArmExecutor._rigid_follow`, a `page` row `followed: by wrist`). The
    hover over the stroke's start is measured again on the followed page.
    The stroke goes down there on its own points.
  - With `stroke_s` the watch's strokes are read while they draw, as the
    filter's are. Such a reading is never the watch's own: it is taken with
    the arm moving, and two of them would follow the page on their scatter.
    It moves nothing, and it only stops a stroke. It is no stroke end
    either: with `lift_reading` false the watch has none, and its page
    never follows the overhead's markers on what moving frames read
    (`Tracker.off_plan`). Nor is it a hover's print (`stays_m`, below).
    - A frame's skin past the skin stops, or tilted past 20°, stops the
      stroke.
    - So do the last three frames read (`UNREAD_STOP`) when none has the
      print under the pen and the overhead does not vouch for the sheet.
      This counts frames that were read, not time: a grab that fails, or
      one that never returns, is no frame and adds nothing to the count.
      No clock times the camera out, so one that goes quiet mid-stroke
      stops nothing by itself (the filter's strokes alike).
    - So does one frame that puts the print past `page.track.stop_m` from
      where the holds read it (`Tracker._watch_drawn`). The first such
      reading stands until it is acted on (`Tracker.drawn_far`,
      `ArmExecutor._take_far_stop`): a reading after it, in place or at
      rest, does not take it back, and several are logged between two
      ticks of a stroke. The reason names the stroke it was read on.
    - A far reading stops something only once its fit has finished and
      the tracker is asked for it. Up to three fits run at once and
      finish in any order, and the log keeps the order the frames were
      taken in, so it stops at the oldest fit still with its worker
      (`Tracker.drain`). A far reading finished behind that one stands at
      once, unlogged and unwaited (`Tracker._far_behind`), and is logged
      in its turn: the reading that stands is then the first found, not
      the first taken. A fit whose tip is not three finite numbers is
      passed over there and left for its turn in the log, so it hides no
      far reading behind it. A frame's skin gap and tilt are known only
      once its row is logged. Each of these asks the tracker and acts on
      a stop before going on:
      - every tick of a stroke as it comes down and draws, with
        `stroke_s` set (`Tracker.while_drawing`), the stroke that went on
        pen-down included; none is waited for. After a failure has ended
        the stroke's frames (below), the ticks still ask for the fits
        already with the workers. On the filter's page a tick asks a
        second time, for the filter's snapshot
        (`Tracker.snapshot_drawing`), and a skin gap or a tilt that
        asking logged stops the stroke at that tick too, the machine off
        (`_moved_under`);
      - a stroke's lifted end (`_track_lift`), which waits for the
        stroke's frames while they are taken;
      - the next stroke's approach (`_over_start`), twice before any
        travel. First what has finished, none waited for
        (`Tracker.log_ready`): a stroke a dip or a latch ended has no
        lift. Then, unless the program joins the stroke to the one before
        (`continues`), once the page's off-plan checks have waited for
        every fit the workers hold (`Tracker.off_plan`). The off-plan
        check (`_off_plan`) acts on a stop as soon as it has waited,
        before the page can follow the overhead's markers for the stroke
        ends it read: that follow retires what the page read (below). In
        that order reversed, a 0.5 mm follow dropped a reading 31 mm from
        the holds, and on the filter's page a stroke's 25° tilt, and the
        arm travelled to the stroke with no set-up. No try of the stroke
        draws while it approaches, so a tilt past 20° read on an earlier
        try of it is a stop there, as a finished stroke's is;
      - a page about to follow the sheet, by the overhead's markers
        (`_follow_marks`, asked by the off-plan check and by the watch
        before a stroke), by its poses (`_follow_overhead`) or by the
        filter's sheet at a hover (`_follow_filter`): each waits for
        every frame and fit taken on the page
        (`_stopped_before_follow`), and a stop among them sets the page
        up afresh in place of the follow. The page is not moved and
        nothing travels over it. Only a page that will follow waits. A
        move that sets the page up afresh whatever its frames read (most
        of the poses past `follow_max`, a hover, marker or overhead-pose move
        past `page.track.stop_m` or `MOVED_RAD`, an inking pen's roll past `roll_m`,
        `_rolled`) does so at
        once, none of them waited for. With the wait ahead of the roll's
        check, a frame still with the camera held a 4.6 mm roll's
        retract, and one whose fit then failed ended the approach with no
        retract asked for. Before any of this, the follow's own
        retirement made that wait and then dropped what it had logged: a
        frame still being grabbed as a stopped stroke's next approach
        began, read tilted 25° or 31 mm from the holds, went with a page
        that followed 0.5 mm, and the arm travelled to its look;
      - a stroke's hover, when it has one, which waits for every frame
        and fit, after the travel there.

      So a stroke the program does not join to the one before has the
      fits its workers hold read and acted on before its travel; a frame
      still being grabbed then is the hover's, or that of a follow that
      comes first. A joined stroke waits for none. Sent pen-down it has
      no hover, and a fit still with its
      worker stops it at the tick that finds it finished; resumed with a
      travel, its hover logs that fit on arrival. A skin gap or tilt in a
      fit finished behind one still with its worker waits with it.
    - A fit that fails is logged around: the readings taken after it are
      logged first (`Tracker.drain`). At a lift, and at an approach's
      first asking (`ArmExecutor._read_and_stop`), a stop known when the
      failure is met sets the page up afresh at once, on its own tracker,
      and no fit is waited for first: at a pen-down join a far reading
      that already stood waited, the pen on the skin, for another fit
      still with its worker, a wait with no time limit. With no stop
      known, the frames taken before the failure are waited for and
      logged, a stop among them sets the page up afresh, and only with
      none does the failure end tracking, started again for an inking
      page that rides its hovers' depth. While a stroke draws the failure
      ends its frames, and a far reading stops it at that tick. The fits
      already with the workers are still asked for at each tick after it,
      none waited for, so one that finishes far later in the stroke stops
      it then; a second failure among them is said and ends nothing. On
      the filter's page a tick asks twice, for the fits and then for the
      filter's snapshot (`Tracker.snapshot_drawing`), and a failure that
      finishes between the two is said and ends the frames the same way:
      raised from the snapshot, it left the tick unsaid and the arm
      cancelled the goal. A skin gap logged behind it by that second
      asking stops the stroke at the same tick: with the skin stops
      taken before the snapshot alone, a 4 mm rise or a 6 mm drop logged
      there left the machine on until the next tick. The stroke's lifted
      end no longer waits for them, and the next approach asks again.
      Where a wait meets the failure instead (the off-plan
      checks of an approach, the wait before a page follows the sheet, a
      hover), it ends the goal with its error, as before, the page as it
      was, and a far reading logged with it is said dropped as tracking
      closes (below). So does a snapshot taken with the arm at rest,
      before a travel.
    - A page moved without a set-up retires a far reading nothing acted
      on with the page it was read on, and says so
      (`Tracker._retire_far`). A page that follows the sheet (above)
      comes after its own wait and stop check, so it finds none to
      retire. The moves a hover's reading makes on its own (the stencil
      watch's rigid follow, a resume's carried page raised or located by
      the wrist) ask nothing first: a reading the hover's
      wait logged goes with the page they move. Tracking that closes,
      with its goal or for a page set up afresh, says the same of one
      first logged as it
      closed: nothing is left to act on it. The tracker holds that
      reading, not a time on the executor's clock, so a fresh page starts
      with none.
    - The overhead's readings of a sheet off the pen stop a stroke too.

    The page is then set up afresh. With these frames off, a half-skin
    shoved 30 mm under a drawing stroke stopped none of three simulated
    runs, and the stroke drew 6.4 s on the place the skin had left (sim2,
    2026-11-27).
  - The page is set up again if displacement at the design points exceeds
    `max_m` (20 mm) or rotation exceeds `max_rad` (0.175 rad, about 10°).
    A slide of the skin and a turn of the print around it can give the same
    marker readings. If the two predicted surfaces differ at the design points
    by more than `ambiguity_m` (3 mm) or their normals by more than
    `ambiguity_rad` (0.10 rad), new holds measure the surface (`curved.ambiguity`).
  - Each curved hover also reads the skin about the tip (five pooled frames,
    the ring 8-20 mm from it) against the surface in use: the needle's ride
    off its plan if the stroke went down now, net of what the pen already
    rides higher by: the operator's trim (+ up). Past `skin_m` (2 mm) it is a
    warning that says what the ride lifts and how much of it is the depth
    keys'. The stops judge the skin's part, alike at every trim: depth keys pressed its way
    add nothing, as they are the operator's depth and a set-up keeps them;
    keys pressed against it take theirs out. Past `skin_stop_m` (2.5 mm) over
    the field the page is set up again at once, with no pause, the pen lifted
    at the hover; past `skin_stop_under_m` (5 mm) under it at once too
    (a mount moved 52 mm and 56°, followed in its plane,
    read 14.25 mm under and its stroke rode that high, 2026-11-18). Every hover
    judges alike, the first after a set-up too: past its stop the skin is not
    the one its hold read, and the page is set up afresh (the owner, 2026-11-19:
    no threshold with two behaviour paths). One stop over each stroke's start,
    coming down: the arm first stands `page.track.look_m` (15 mm) over the hover
    and reads the skin there alone (`_look_over`, nothing into the filter), so a
    skin raised since it was measured is read before the pen goes near it (overhead
    motion is checked on arrival at the high look and again after wrist confirmation,
    both times including slides since dispatch; a
    reading above `skin_m` through `skin_stop_m` gets a second wrist exposure
    after 0.2 s with power confirmed off, and either wrist tilt or an overhead move during
    this interval initiates a fresh setup); then
    the hold, when one is due, and the hover at the standoff, where the print is
    read. At both stopped looks the executor judges the median over at least
    50 in-extent wrist points. If the ring crosses the fitted boundary it
    also judges the whole-ring median, which uses the page plane outside
    that boundary. Either depth stop requests set-up. A high look requires
    fitted support even when the whole-ring reading is in band. At low hover
    only the fitted points can set ride height or trim allowance. A hover
    without fitted support expires the pending carry and hover-skip evidence.
    A pending carry can adjust the page only after both depth checks pass.
    A carry that adjusts the page requires a new hold and look on it.
    Moving frames use the fitted gap alone.
  - **A stroke rides its own skin.** Each hover's views keep the skin they see
    8-40 mm about the tip (`track.Tracker.wide`), and `_ride_over` reads it
    along the stroke's own path, as it is planned (`curved.skin_along`: each
    path point's skin points within 2 mm on the page's plane, their median
    off the field along its normal; no surface fitted to the skin), smoothed by
    a robust line over 3 mm of arc either side (`curved.ride_profile`). The
    stroke and the continuations it joins ride that profile point by point
    (`curved.Ridden`, a `sent` row's `ride_m` its least): rising freely,
    under its plan at most `profile_lower_m` (1 mm). Where its own
    views read no skin (the 8 mm the pen hides: most of a 10 mm stroke) it
    borrows the skin the page's frames of earlier strokes read (hovers, second
    views, lifts; carried by their own poses alike), newest first, within
    `profile_keep_s` (60 s: the heart's skin drifted ~0.8 mm a minute) and
    never across a page set up again, each only when its skin agrees within
    `profile_agree_m` (1 mm: that drift and the views' 0.03-0.10 mm scatter)
    with the skin the stroke's own views read where both read (`lent_off`;
    those always read the ring about the tip), so a stroke its own hover
    reads none of rides a lent frame's profile; on a program of 7-10 mm strokes the own
    hover's views reach none of most strokes' points and those of the two
    before it nearly all (median 99%, geometry). Points still unread ride by the
    ride below, never under the plan; then raised wherever it would change faster than
    1:2 along the path, so no step goes into the skin. A stroke's line says
    the skin read along it, the ride and whether the page was set up again
    for it. The skin read past `profile_setup_m` (4 mm, owner; 2 mm until 2026-10-23) off the field
    along it sets the page up again before the stroke, without a pause (not at
    a fresh page's first hover). A stroke riding a profile is planned again at
    dispatch, never sent from its pre-plan. The tiny heart (2026-10-21): its
    hovers' rings read the skin 0.24-0.96 mm under the field while one lobe
    sank 1.2-1.3 mm against the other; replayed from its hovers' frames, its
    first stroke would have ridden ~0.3 mm under on both lobes and its second
    level on the left and 0.8 mm under (1.0 at most) on the right where its
    views saw the skin, level inside the pen's 8 mm, with no set-up at 2 mm
    (at 1 mm the second would have set the page up). The depth keys add on
    top, and the trim's caps hold.
  - An inking stroke on such a page rides higher by the skin read over the
    field, never lower than planned (`_ride_over`, the `sent` row's `ride_m`),
    with the operator's trim on top: its
    own hover's readings, and past 20 mm from its start (beyond that hover's
    ring) those of the page's hovers in the last 5 min within 10 mm of its
    path. The continuations it joins pen-down ride with it, and a stroke
    measured again is never lowered. Its pre-plan, made at the ride before
    (the ride is set at its own hover), is sent by the difference along each
    knot's depth axis as the trim is (the `sent` row's `fold_m`; within 21 um
    of planning it at the ride): planning it again held the needles over the
    skin 2-6 s with the machine on, on 67 of that tattoo's 112 stroke pairs.
    It is planned again when the trim and the fold would pass the trim's
    limit, or when the fold would still ease in once the tip is 3 mm more
    than any lift over its first pen-down point (`FOLD_CLEAR_M`). A stroke
    whose hover read no skin, or that had none (tracking stopped), takes the
    page's readings within 20 mm of its path; with none it rides
    `skin_stop_m` higher. A page follow, wrist relocation or carry
    height correction discards the previous wrist rings and wide frames,
    the stroke's ride and trim allowance, and the hover and tilt used to
    vouch for a later stroke. The first look after a follow judges the
    current profile. Only a fresh set-up grants the first-hold exemption. On 2026-10-20's
    tattoo 17 of 34 hovers read the skin 1.0-2.3 mm over the field, under the
    stop, and each of those strokes went in that much past its plan; the
    operator's trims there (+0.7 to +1.0 mm) did by hand what this does, so a
    resume keeping them rides twice. At the earlier 5 mm ride (1.25 of the
    3RL's 4 mm stroke), a skin 5 mm above the field would take the whole
    4 mm needle reach. A 2.5 mm rise then corresponded to the operator's
    deepest rung (1.5 mm in). The current nominal tube height before trim,
    profile or resource adjustments is 1.7 mm (`pen.ride.fraction: 0.425`). Judged gross at 2 mm, the watch stopped a forearm
    tattoo twice at 2.29 and 2.13 mm with the trim at +0.7 and +1.0 mm (1.6
    and 1.1 mm net; 2026-10-20). Judged net of keys pressed its way too, a
    skin 0.1-0.5 mm over set the page up at once with the trim at -2.0 to
    -2.5 mm, inside a still forearm's scatter, and one press past -2.5 kept
    any skin under 2.5 mm over from setting it up (review, 2026-10-21). A
    set-up cannot change the keys'; where strokes ride by the hovers the ride
    takes the skin's part over the field, elsewhere it goes in on top of the
    keys as at trim 0. This runs with `track_correct` on too. Replayed over
    790 hover frames of nine still skins (paper, silicone, a forearm) it
    never read past 2 mm, and past 0.9 mm in up to 45 of a run's 118; a still forearm read -1.6..+0.7 mm at
    single hovers that the next one did not repeat (2026-10-20), and one that
    sank 4-5 mm (2026-10-18) read so from its first hover.
  - The off-plan check counts curved stroke ends from `follow_m`, the holds'
    residual taken out. With the print's markers kept the overhead watches the
    skin as **Page motion** says; without them it follows past 12 mm or 12°
    and sets the page up again past 24 mm or 24° (`curved.WATCH`).
  - `page.surface.track_correct` (on) moves each stroke's points by the
    page's affine field from the wrist's readings, and then the rigid follow
    stands aside. The fiducial tile's markers name their place, so a reading
    cannot land on a repeat of the print; on curved tile prints the corrected
    strokes landed within about 1 mm. The flower-of-life's band readings ran
    15-20% off across a curve, and with them this correction once carried a
    20 mm stroke 5 mm onto skin turned 18° (2026-10-08).
- The post-draw inspection reads a curved page on its skin: its far views and
  close-up holds are rectified onto the run's field in the print's millimetres
  (`curved.page_skin`; on the holds' plane 3 mm of relief seen 20-50° off the
  normal moved the ink 1.1-3.6 mm), and each close-up hold stands its hover over
  the skin where the skin rises over the plane, never under the plane's (a field
  one hold extrapolated is not trusted lower). Its ink prior and gate were
  measured on flat pages. A curved hold with no skin fitted yet reads its frame
  by the markers' own depth, never on the gauge's plane (`inspect.hold_tip`
  `curved`); a curved run carries no paper plane to the next run on its print
  (`_carry_paper`), and refuses a `writing_height_reference` before the arm
  moves. Holds that read nothing leave the page the last ones placed, moved in
  its plane by the overhead's readings of the markers kept with it
  (`_placed_moved`), never by its pose; without those markers, or past 4 mm
  along the normal, 5° of tilt or `page.replan_*`, it is not moved. Only this
  set-up's holds count: a page set up afresh (every curved page, and any page
  after a move) starts with none placed, so its first holds stand on the
  overhead's fresh page, never on a page an earlier set-up or run placed.
  `page.surface.mode: plane` treats the page as a plane. No
  set-up decision, follow or prior reads that pose once the print's markers are
  kept (**Page motion**): on a still forearm with the arm hovering low its
  tilt swung 0.1-18° and stopped a draw at "13.8°" (2026-10-19). The overhead
  reads the skin's rise along the page's normal from its markers' ranges (a
  re-setup keeps no risen page, the check before each stroke sets one up
  again); the wrist's skin
  watch sees it at every curved hover, and the contact cap, snag guard and
  e-stop stay.
  Held square, the pen is off the skin's normal wherever the skin slopes,
  so each stroke point is placed back up the pen's own axis (its end the
  pen height over the skin, the axis through the print point), not up the
  normal: along the normal the needle met the skin height x tan(slope)
  beside the line, 0.56 mm at a curved mini's edges from ~8 mm up and
  0.90 mm from ~14 mm (two hover drawings, 2026-11-21).

**Stencil tracking** reads the fiducial-tile print (`docs/stencil-frames.md`)
by its AprilTag markers wherever the wrist sees it (`inspect.tile_fit`: found
in the raw frames, carried onto the page or a curved page's skin). Each
decoded marker names its place on the print, so a reading cannot land a
repeat away and needs no gate against the overhead. A hover that sees no
whole marker (a view that falls between them) looks again from the second
view, `second_view_m` (5 mm) toward the page centre, before the sheet is
taken to have left. A print the wrist camera has read nowhere in a goal is
drawn on the measured page without hover stops, said once; an inking pen on a
curved page goes on hovering for the skin alone (`_skin_alone`). A tracker
that fails after a lift is started again there.
With the print's markers kept the overhead watches the sheet by them before
every stroke (**Page motion**), with hover stops or without. A page without
markers is watched by the overhead's poses when there are no hover stops:
before each stroke descends, the median slide and turn of its five newest
poses since setup (`sheet_slide`, at the page centre), once the part the page
has not followed passes `follow_m`/`follow_rad` (1.5 mm, ~1°), moves the page
by it and writes a page row (a resume takes the page where it went); a step
that most of those poses put past `follow_max_m`/`follow_max_rad` (20 mm,
11.5°; a sheet picked up and put down) sets the page up again instead. With
`page.track.stop_m` enabled (the rig's 5 mm) the follow in place is bounded as
the markers' is: an unfollowed part that moves the drawing past `stop_m` or
turns past `MOVED_RAD` (5°) retracts, waits for the sheet to be still and sets
the page up afresh (`_follow_overhead`, `_reacquire_move`), and so do a step
past `follow_max` and a pose past `page.replan_*` (`_moved_by_pose`). It
compares them with the overhead's own pose for the page in use
(`page_overhead`), never with the wrist-located page: on one half-skin the two
were 7.5 mm apart. Half-skins slid 15 mm and 6° and spun 12° under needle drag on
2026-10-06, in jumps of 2-5° within single strokes, which no correction
between strokes can undo.
With `page.track.mode` set to `log` or `correct`, the wrist D405 stays open
through the strokes. Three worker processes read frames, and the tracker logs
the results in submission order. Each worker caches the tile's subset AprilTag
detector (`detector.subset_dictionary`, preserving `maxCorrectionBits`; under
OpenCV 5 this can also recover genuine allowed markers that a foreign-ID decode
previously suppressed during contour grouping) with
batch-vectorized subpixel `refine_edges`, runs a stride-1 ROI-cropped curved
depth gauge (`gauge.measure`), snaps the gauge ring and inverts full-frame
marker corners on the hold's exact 0.4 mm surface grid (culling distant
pinhole blocks), reuses those detections for `lifted_hold` / `print_read` with
direct aligned-depth corner lookups, and evaluates moving-skin tilt and gap in
one `heights_over` pass. With `lift_reading` enabled, a worker reads
a fresh frame after the stroke's final lift. The tracker takes an accepted
map fit with at least five marker IDs. Otherwise it tries the markers' own
depth (`track.trusted_read`, `lifted_hold`).

- A reading the run's page cannot take is tried again from the page moved in
  its own plane by the sheet's slide the page has not followed
  (`sheet_slide`), when that passes 2 mm or 1°: the markers are read through
  the page's map, which reaches only about a centimetre past the page
  believed. No pose's tilt or height enters it. A hover that finds no print,
  nor from its second view, sets the page up again when the overhead's
  markers read the sheet moved (the watch fires or is pending, **Page
  motion**). When it has read none since that hover began (the arm over
  the print hides them; a reading from before the hover says nothing of a
  sheet pushed since), the arm first clears the overhead's view and waits
  up to 10 s for three readings: still none, or a moved sheet, is set up
  again; one where the page is brings the arm back (the ready move) to
  measure the hover again. On 2026-10-20 a forearm was set up twice for that
  hiding, ~4.5 min each, its markers within 0.7 mm of the page. No stroke goes
  down blind from a page the sheet has left. On a page the wrist placed while
  the overhead reads no print (no marker reference yet) nothing can tell, and
  each such hover would be set up again: two in a row go on with their skin
  read, the third is set up again (`UNREAD_SETUP`).
- A frame whose gauge reads no surface by the tip (no pen, or no skin beside
  it) is not a missing print: its markers are lifted by the frame's own depth
  (the median about each corner). `track.lifted_fit` fits the layout in 3-D
  and takes the fitted centre's XY and heading in the page frame. The read
  needs at least two agreeing marker IDs and at most 2.5 mm RMS across the
  corners' rays. The goal's gauge holds
  are read the same way at setup, so the FK pose's few millimetres cancel; a
  hover whose reading puts the print within `stays_m` (10 mm) of where the
  holds put it, at its markers, keeps the page, and is not set up again. That
  reading carries no height, so `stays_m` was not doubled with the stops.
  Only the frames this hover's own views took count, each at rest and
  logged by the `Tracker.at_hover` that took it, from the hover's first
  view on (`Tracker.hover_begins`). That first view is the one over the
  stroke's start, or the look from the second view that comes before it
  when a held reading is to be confirmed. A further tracking camera's
  frame of a view counts with it. A frame taken while the stroke drew, at
  its lift, or at an earlier hover over the same stroke says nothing of
  the sheet now, whenever its fit is logged. A hover measured again, after
  the arm cleared the overhead's view, a set-up or a page that followed
  the stencil, starts again with none.
- Each processed measurement gets a row in `<run>/track.jsonl` with the TCP's
  print coordinates (`tcp_page_m`). A marker fit adds the measured tip, marker
  IDs and RMS, the print pose in the camera (`cam_from_print`), and its heading
  in the page frame (`yaw_rad`). An accepted fit records tip minus TCP in
  `residual_m`. Hover and lift frames are saved under `<run>/track/`. Gauge
  holds reuse frames in `<run>/touches/`. A stopped reading emits a page event.
- With `log` it moves nothing.
- With per-stroke correction enabled, gauge holds seed the filter. Subsequent
  wrist readings update its estimate of the offset between ink and TCP.
  - Each stroke's points move by the residual the filter (below) predicts at
    them, capped at its `cap_m` (60 mm), so the ink lands on the plan after
    the sheet slides or turns, and wherever the arm's error is. The estimator
    before it, `track.Field` (an age-weighted affine fit of the readings plus
    what that left, averaged by distance), was removed on 2026-10-24: replayed
    on 38 tracked runs the filter stood at or ahead of it on mild skin and on
    strongly curved skin (a forearm's flank, a bicep), and the field's local
    term, added to the filter, made the curved runs worse.
  - With `hover_stop`, the arm stops over each stroke's start (`plan_hover`)
    and measures there before it descends, so the stroke takes the correction
    at its own start. A sheet moved between strokes is caught before the next
    one inks. The travel is pre-planned with the stroke, which is planned from
    its end. Every descent is measured first: only a stroke the planner joins
    pen-down where the tip stands (`tatbot_motion.joins`, a continuation
    straight on from its chain) has no hover stop, never one whose pen left
    the path for a latch, a snag trip, a pause or a dip. With
    `hover_every_s` (30 s) a stroke that follows a stroke within that long
    of the last hover stop goes down on that stop's measurement, with no
    look or hover stop of its own, when a skin reading is kept by its path
    and the overhead exposure showing the sheet in place was captured after the last stroke ended
    (a lifted pen with the machine off can poll for the next 1 Hz reading until 1.05 s after stroke end,
    provided the hover still qualifies when that reading arrives):
    the stops took ~6 s of every ~14 s stroke on a still print
    (2026-11-21). At a tracked stroke's lifted end, the executor confirms power
    off before waiting for wrist frames. A pen-down join skips that wait.
    The wrist's readings while each stroke draws, its lifted
    end's and the overhead's watch between strokes still read the print at
    every stroke; 0 stops before each one. If the sheet rolls after the last
    overhead reading, the first wrist frame whose skin tilt passes `SKIN_TILT_RAD`
    (20°) during descent, settle or drawing triggers the move check on the
    next tick after its fit returns. The tracker retains that frame across a
    dip or snag retry and through later wrist fits on the same page.
    A hard fit first drained at the lifted end requests fresh setup with power
    off. A pen-down continuation stops for a late hard fit from the stroke
    it joined. Retiring the page clears those readings.
  - **A hover reading the filter does not take lets the overhead move the
    page** of a print whose markers are not kept (with them, the watch before
    each stroke follows, and the filter takes the markers' moves itself). Such
    a reading was not accepted, found no print, or was a jump no second view
    confirmed. The overhead's slide then moves the page
    as it does without hover stops. A flat page follows from `follow_m`
    (1.5 mm) or `reach_rad` (0.10 rad) on this path, up to `page.track.stop_m`
    and `MOVED_RAD`. A majority of at least three recent poses beyond either
    `follow_max` limit, or with `stop_m` enabled a move past it or `MOVED_RAD`,
    retracts and sets up afresh. The
    stroke ends read before the follow are cleared; the filter carries the
    page's follows in its model.
    - On 2026-10-08 an untaped half-skin slid ~14 mm and 6° under five
      1011RL strokes. The overhead measured it throughout. The wrist read the
      inked print 4-9 mm off it, and every reading was refused or held, so
      strokes went down 4.5-9.8 mm off.
    - Replayed, the page follows at four hovers there, and the strokes start
      within 1.3 mm of the overhead's sheet (9.6 mm before).
    - A turn alone needs the reach because the overhead's yaw flickers 1-2°
      on a still sheet. Over 32 earlier flat tracked runs, the eight follows
      a smaller turn caused moved still pages 0.2-1.4 mm; at the reach, none.
      A curved page uses its surface pose thresholds on this path.
  - **The filter** (`page_filter.PageFilter`, its keys `page.track.filter`) is
    one Kalman filter. Its state is the sheet's slide and turn since setup, the arm's error as an
    affine across the drawing, and the overhead's own slow error. A wrist
    reading goes in with its own variance, by its markers and rms. An
    overhead reading of the print's markers (the watch's
    `geometry.marks_moved`, weighted by the markers it shares with the
    setup's reference) goes in as the sheet's move plus that error. The
    page's follows are in its model (`ArmExecutor._followed`), so no reading
    carries a slide and no follow starts it again.
    - The overhead's error is a state of its own: on the forearm heart
      (2026-10-23) it read the sheet's 4.4 mm drift over 6 minutes as
      the wrist did, but between follows it erred 0.5-1 mm for tens of
      seconds, which the wrist did not see.
    - An overhead reading past its gate is weighed down by its distance as a
      likely misread, until three in a row read one place (within 1.5 mm):
      then the sheet has moved, and the filter takes it whole. In the move
      test on the forearm18 holder (2026-10-23) the mount slid 22.8 mm. The
      overhead held it every second, but by the wrist's next reading, 15 s
      later, the filter had taken only 74% of it. With the rule it holds the
      slide 3 s after it starts.
    - With `stroke_s` (0.5 s), the wrist is also read while a stroke draws.
      The tick that drives the stroke starts a grab every `stroke_s` on a
      thread of its own, one at a time and none while the readers are
      behind. Each frame carries the joints at the moment it arrived, so the
      reading uses the pose the arm had then. These readings keep no skin patch.
      With `lift_reading` false, the filter's newest accepted moving
      reading with an `added` or `moved` verdict supplies the stroke end, if
      one exists (never the stencil watch's).
      A moving reading emits its own page event for `held` or `moved`. After the lift one line
      reports the median distance from the design line. On a stroke with a flying end,
      the count and median use frames captured during the dispatched goal's draw phase.
      The tracker subtracts the arm's command delay from the frame's receipt time
      relative to goal start to find its phase and reference point. Run-in and
      settle frames still check for movement, tilt, gaps and loss of the print. The final lift
      reading at a flying end uses the last commanded pen axis projected onto the print
      at its standoff, including any trim applied to the goal. At a stop the wrist reads
      once every 10-20 s. A stroke gives one reading about every half second. The next stroke is pre-planned when this one starts,
      so its readings reach the stroke after next unless they move the
      correction past `replan_m`. Each weighs `moving_m` (3 mm) more than a
      stop's reading and joins no stop. On the still holder (2026-10-24) they
      scattered about 0.35 mm an axis, twice a stop's, with no lag along the
      motion; weighed as stops, their 503 put the next stop's reading 0.33 mm
      off, where stops alone put it 0.19 and the field 0.21. Weighed, it is
      0.22, and the bicep's stroke ends keep their gain (2.66 mm, stops alone
      3.52). A pull is judged and taken on a stop's noise, or that bicep's
      move is never taken. A single moving fit can also be held on the first frame.
      Its innovation must exceed the enabled stroke stop distance (`page.track.stop_m`),
      with at least two inlier markers and within the filter's move-quality limits.
      If the predicted wrist reading at that location, including the fit's stop noise,
      has standard deviation below `moving_m` in every direction, the filter tests
      that jump against the stop covariance. Else it uses the full moving covariance,
      including on a poorly observed flank. An accepted moving frame still updates
      the estimate with its full moving noise.
    - A gauge hold weighs `hold_m` (3 mm) less than a stroke's reading. On
      the same heart the holds, read at the skin, showed no gradient across
      the arm, where every hover and lift ~6 mm over it read -0.25 mm per mm.
    - Readings that keep pulling one way are a move too. When the mean jump of
      the last `wrist_n` (4) checked, unmuted readings lies past `pull_gate` (99.9%)
      of its own spread and each of those readings lies within `pull_gate` of
      that mean by its own spread, the filter increases the sheet covariance
      using the mean jump and updates with the newest reading at stop noise.
      On the bicep (2026-10-24), a 6.5 mm move read while its stroke drew, on
      one marker a reading, went in a little at a time over some 17 s; now in
      about 2. Over every recorded run it fires three times and moves no
      stroke end: a correction applies only at a stroke's start.
    - With `cameras` (`wrist_2`, the second wrist D405, turned 180° from
      the session camera), each hover and lift also reads the print through that
      camera, as the session camera's `wrist_tap.preview` has it open
      (640x360, 15 fps), and the filter takes it with an offset of its own:
      the mount stands where the URDF puts it until its gauge is calibrated
      (`wrist-gauge-<arm>-<role>.json`, from `calib wristcam --camera <role>
      --adopt` and `calib gauge --camera <role>`; until then the session
      camera's calibration, carried by the URDF). The stroke ends, the skin and the
      print's reads stay the session camera's, and a stop's verdict is the
      best of its views', so a print one camera misses on the curve but the
      other reads goes on. While a stroke draws (`Tracker.while_drawing`),
      further wrist cameras configured via `page.track.cameras` or the explicit
      opt-in `page.track.fallback_cameras` (default `[]` on the rig) are polled
      only as a fallback after a session-camera moving frame yields no accepted
      pose, preserving single-camera latency whenever the session camera reads.
      A camera listed only in `page.track.fallback_cameras` is observable-only:
      it activates on a page only when at least 2 distinct paired accepted holds
      (deduplicated by `touch` index) have `max_dist_to_median <= 1.0 mm` in XY
      offset, aligns its tip residual and yaw by the paired holds' medians, checks
      `page.track.stop_m` and `turn_gate_rad` (tripping `field.loose` or
      `drawn_far` on a real move) with no `PageFilter.add` and no moving skin
      untilt, and records a `StrokeReading` only on an accepted aligned fit
      (unaccepted or gauge-less fallback frames never count as print present or
      double-count toward `UNREAD_STOP`).
    - Replayed on the 23 tracked runs of 2026-10-20..23
      (`internal/evidence/page_replay.py`), tuned on one half of them, it
      predicted the other half's next 4+ marker reading 0.28 and 0.40 mm
      median off, against the field's 0.35 and 0.51. Where the strokes' ends
      would have inked, 0.24 and 0.40 against 0.37 and 0.52 mm, its p90
      lower too. On 1-3 marker readings the two are even. Its correction moves
      a little more between strokes (median 0.25 against 0.16 mm), and 5% of
      pre-plans against 4% would be planned again. On 38 runs (2026-10-24),
      the strokes read as they drew where they were, it put the next 4+
      marker reading 0.55 mm off on strongly curved skin (the field 0.63) and
      the strokes' ends 0.66 (0.71); curved runs err 2-3 times mild ones
      whichever estimator reads them.
  - **A sheet that moves under a stroke stops it.** A stroke draws with the
    correction its plan took; the readings since (its own while it draws,
    the overhead's marker moves) reach the filter at once. Checked every
    0.5 s, once the filter's correction at the pen stands past
    `page.track.stop_m` (5 mm) from the one the stroke draws with, the stroke
    stops with the machine off and lifts, and goes on from its arc after the
    checks between strokes (the sheet followed, or the page set up again),
    with no decision asked. A silicone skin pushed ~30 mm round a bottle
    mid-stroke (2026-10-24) was read by the overhead and four wrist readings
    within 5 s and drawn on 8 s more, until the e-stop. A reading that puts
    the print that far from where the filter has it, held for a second to
    agree, stops the stroke too: the pen does not ink on while it waits, and
    the hover it lifts to looks again. When wrist readings confirm a move,
    the same tick checks the correction at the pen against `stop_m`, even
    if another frame finished in that tick. A held reading stops one stroke; one
    the hover does not confirm stops no more. On a curved page, the arm
    retracts, waits for the sheet to be still and sets up a fresh page before
    approaching the interrupted arc. A correction past `stop_m` triggers
    that sequence even when the overhead is blind and the plan's predicted
    uncertainty includes the change. The repeat-stop limit below still applies.
    Before reacquisition was introduced, one reading 40 mm off stopped a
    stroke. The arm went back down to look over its old hover, 25 mm over
    where the skin had been (fake skin lifted away, 2026-11-19). A misread
    costs a set-up; every one-reading stop the rig logged on 2026-11-18/19
    was a move a second reading or the look confirmed.
  - **A sheet that moves during its set-up stops it.** During drawing set-up and stroke holds,
    `_setup_watch` checks for motion. Of the newest three overhead marker
    readings within 5 s, at least two must be available and each must cross
    at least one limit. The limits are `stop_m` displacement at the drawing,
    5° of turn, 4 mm along the normal in either direction (`WATCH_RISE_M`),
    and 5° of tilt. The displacement and turn tests account for motion the
    page has already followed.
    During travel to a gauge hold on a page with earlier touches, an overhead
    marker reading more than 4 mm higher than the reference cancels the approach.
    Two successive overhead exposures tilted past 5° also stop that hold, including
    at the gauge read before its points enter the field. A tilt can begin before
    the reference median is taken. After a move, both the marker reference and
    its motion checks exclude exposures through the start of the stillness wait
    or its first settled reading, whichever is later. At the high look and during
    a stroke’s travel and descent, a new marker exposure placing its path more than
    `page.track.stop_m` from the followed page stops the approach.
    A curved page or gauge hold retracts and sets up afresh. A stopped flat-page
    stroke approach lifts off and re-evaluates before descent.
    A hold can also trigger the watch through gauge-frame spread over 1 mm,
    a height more than 5 mm from an available wrist prediction, or a patch
    tilted more than 20° against the fitted field (`_skin_tilted`). For the
    print check, the median discrepancy from earlier usable hold placements
    must exceed `stop_m` at the drawing centre or 5° of turn. The lone-print
    exception below applies to this last test. If those checks pass and at least
    two holds from the same camera supply the planning field, the first
    multi-frame reading at a new hold also checks where its depth patch
    overlaps the earlier patches. Each patch is corrected about its own tip by
    the fitted camera turn. Inside the field, points within 5 mm of a previous
    patch in page XY must number at least 50 and span at least 10 mm on both
    axes. A tilt over 2.5° on that footprint triggers the same move response.
    Height steps and sideways retries use the ordinary hold checks.
    The arm retracts and clears the view.
    With a marker reference, either the overhead or wrist can establish
    stillness (`_settled_moves`). The overhead needs five agreeing marker
    exposures captured after the wait began with the arm clear. Without a marker
    reference, `_wait_still` waits five seconds. The executor requests a fresh page and repeats the enabled
    flat-page measurements. Curved holds wait for the strokes. A sheet moving at
    five set-ups in a row is not drawn on. The owner (2026-11-19): "when the
    stencil is moved ... the robot arm should stop, then retract up, and
    wait for it to come back". Before it, a set-up held on over a moved
    mount, carried its holds 53.6 mm and -116° (run cf0a), and its holds'
    carries put fields built of the wrong skin under the pen (runs 21 and
    22, 3-5 mm). Each hold's print is read as it is made, before the next.
    A stroke's own hold whose print alone reads far off, while the strokes'
    readings of the last minute have the print on the page and none is held
    (`_print_stands`), stops nothing: its print is left out of the page's
    place and of the filter, its skin kept, and the stroke's hover (never
    skipped after a hold) is the second reading that decides. On a still,
    inked print one such hold read 5.6 mm off and cost a fresh set-up
    (2026-11-21). Only a hold within `LONE_MAX_M` (10 mm) of the holds
    before is left to its hover so: the strokes' readings are from before
    the hold and say nothing of a sheet that moved since. A half-skin moved
    30 mm between two strokes had the next hold, 31.5 mm off, left out, its
    skin fitted with the holds from before the move, and the pen 6.5 mm
    over the skin where it keeps 10 (sim2, 2026-11-27). On a still sheet
    holds have been observed to read 8-10 mm off (a bottle, five holds
    running, 2026-11-24). That range is what was seen, not a bound: a
    still sheet's hold that reads past 10 mm costs a fresh set-up.
    `LONE_MAX_M` bounds the distance at the drawing's centre alone. A hold
    that reads the print turned past 5° about that centre, the centre in
    place, is still left to its hover, and a 12° turn there moves a point
    50 mm out 10.45 mm. The distance must be a number. A print reading's
    pose is its tip (x, y and height, finite) and its turn (finite):
    - Each camera's accepted reading is looked at before the hold's one
      vote (`ArmExecutor._voters`). One with no pose is that camera
      reading nothing, and says so; the other camera's reading stands. A
      hold none of whose cameras reads a pose read no print.
    - A print already in a hold's record with no pose is a hold that read
      no print when the set-up's watch reads it (`_read_moved`), and
      says so.
    - The holds place the page by each saved print's tip whether or not
      the watch read it (`_hold_page`; a flat resume's holds are placed
      unwatched). There a print with no tip, or a turn that is no finite
      angle, places nothing and says so. One with no turn at all still
      gives its tip.

    Only a reading that is accepted is checked so before the vote; one
    that is not accepted has no vote to lose.
    A reading whose gauge frames disagree reads no print; the last placed
    page is not moved by an overhead that has lost the sheet.
  - **The overhead's readings since a hover began say a sheet left.** Three
    of them whose median stands past the watch's `off_m` from where the page
    follows the sheet (`ArmExecutor._seen_off`) set the page up after a
    hover that found no print, and stop a stroke that is drawing.
    The watch's own verdict waits for a move to hold `gate_s` and `hold_s`:
    a skin pushed 138 mm seconds before a hover (2026-11-14) left its
    medians on the old place, and a 46 s stroke was drawn there with the
    sheet in the overhead's plain view.
  - **A hover can trigger a page follow or a fresh set-up.** When
    `page.track.stop_m` is enabled and a hover's reading is taken such that the
    filter's sheet stands the drawing past `page.track.stop_m` or turns past
    `MOVED_RAD` (5°) from where the page has it, both curved and flat pages
    retract, wait for stillness and set up afresh (`_reacquire`) rather than
    following in place. Within both limits
    the filter's correction moves the strokes' points, as before, until
    the filter's sheet has stood past `page.track.fold_m` (2.5 mm) off the
    page at three hovers in a row, within 1 mm of each other: then the page
    follows it too. After a 22° turn followed on a 4-marker reading
    (2026-11-18), the filter's sheet stood 4-6 mm off the page for 24
    strokes; each landed within ~1 mm on its correction, but the skin's
    field riding on the page stood 5 mm off the skin under the pen. On a
    curved page a stroke whose points alone moved 30 mm rode the skin where
    the holds measured it. A print that slid over a skin that stayed is told
    by that hover's skin reading, which sets the page up. In the simulator
    (`xarm-mount-shove`, the fixture pushed 30 mm and turned 0.1 rad while a
    stroke's goal runs, 0.6 s before its line) the stroke stops 0.8 s after
    the push begins, 0.6 mm of line lie off the design, and the strokes
    after land within 0.7 mm of it, the first of them drawing 10 s after
    the push. A push that begins 0.2 s before the line is read too late to
    stop that stroke: its readings of the moved print are not accepted
    until the stroke after, and 7 mm of line lie off the design. Without the stop no stroke
    stopped, 13 mm lay off it, the strokes after stood 3-4 mm off and the
    first on the design drew after 26 s. Pushed while the pen comes down
    (`xarm-mount-shove-late`), the goal stops before the line starts and no
    ink lies off the design. A stroke stopped on a held reading looks from
    the second view first; the filter opens to the size of the jump two
    readings agree on (at `open_m` alone it took 23 mm of the 30); the
    wrist reads the print through a stroke's descent and settle as well as
    its line; and what the tracker read in the arm base before the page
    followed (the skin about the tip and along the strokes) is dropped,
    as a carry drops it. A fixed-page batch run still uses the scenario’s
    initial page. The mini-shove tests exercise fresh set-up on a moved
    fixture with the ideal truth overhead (`tracker.overhead: {}`).
    `mode: rendered` reads the simulated D555 (`docs/sim2/verification.md`).
    On the rig (2026-11-12, a hover rehearsal on the
    silicone skin, the holder pushed 19 mm and turned 7 deg while the pen
    came down) the goal stopped a second after the first reading, before
    its line, and the page stood within 0.5 mm 15 s after the stop. The
    overhead's readings from before the push then stood a stroke's stop off
    the followed page and re-tracked it, 26 s more: since then the
    overhead's watch and its follow judge only the readings taken after a
    wrist-led follow: the next pushes of about 2 cm resumed 15 to 17 s
    after their stops. A push of 5 cm and 19 deg between strokes left the
    wrist no print to read and was set up afresh, 2 min 43 s. One of 17 mm
    with a 13 deg turn was followed by its slide alone (a reading is the
    residual at one point) and stopped again 30 mm on, when the turn had
    shown: a reading of three markers or more now also gives the filter the
    print's own turn on the page (`PageFilter.turn`), taken only past
    `turn_gate_rad` (0.08). In that move test (22 mm and 22 deg), the wrist saw one marker,
    the stroke continued, and the page was subsequently set up afresh.
    The current unread-frame rule is described below (`_print_under`).
  - A pen-down chain keeps one snapshot of the filter. A pre-plan whose correction moved more
    than `replan_m` (1 mm) by its dispatch is planned again: at 0.3 mm the
    wrist's own scatter re-planned 3-6 strokes of each still silicone run,
    4-5 s each.
  - For checked wrist readings past the filter's `gate`, fewer than
    `move_markers` (default 1) or RMS above `move_rms_m` (default 1.4 mm)
    excludes the reading from pulls and confirming pairs. With enough
    markers, the filter saves the noisy jump as `loose`. A new jump past
    `page.track.stop_m` can still stop a correcting stroke (`_jumped`).
    An eligible reading can complete a pull or serve as a held partner.
    A second confirms a real move
    when the two jumps are one rigid move of the sheet: they keep the
    readings' distance (`confirm_m`), which a misread does not. It must be
    taken at least `apart_m` (3 mm) from the held one: frames from one place
    repeat one misread. The sheet's covariance then opens and both are taken.
    A jump at a hover is measured again from the second view. On a curved
    page a hover that leaves one unconfirmed sends no stroke: its second
    view held too, or a jump past `stop_m` with no view taking a reading
    since, sets the page up afresh (`_held_off`). A stroke sent on such a
    jump went down and stopped at its first tick (fake skin, 2026-11-19).
  - Each stroke's correction is in its `sent` ledger row and an event.
  - **Strokes that end off the plan are followed, never paused for.** When
    the last `off_plan_count` (2) strokes all ended past `off_plan_m` (1.5 mm)
    from the plan, one way (`track.consistently_off`), the run says which
    strokes and by how much and the page follows the overhead's markers at
    once, however little they moved; the field already holds those ends. When
    the last three ended past 6 mm one way (`OFF_SETUP`) the page is set up
    again through `_reacquire`, and the
    stroke's hover stop then measures on it. Nothing between strokes can undo
    a slide within one. On 2026-10-20 the pause this replaced stopped a
    forearm drifting 0.5 mm/min at two ends 2.1 and 1.6 mm off, half of that
    the wrist's own read error there, and the person held still 13 min for a
    decision. A stroke the consistent offset would carry more than 2 mm past
    the print's clear area (`OFF_CLEAR_M`) sets the page up again, a second
    time too: nothing pauses for a key.
    - Only stroke ends count. A hover's reading still carries its pre-planned
      travel's older correction, and a held reading may be a misread.
    - On 2026-10-08 eight strokes ended 1.1-2.3 mm off, one way, after a
      resume while every reading said so; the follow would have come after
      the second. Over the 16 other tracked runs of 10-04 to 10-08 it never
      comes.
    - With `log` nothing is corrected, so nothing follows.

**Page motion.** Before each stroke the executor compares where the overhead
reads the print's markers now with where it read them when the run set the
page up (`geometry.sheet_watch`, `page.track.watch`). A person's forearm does
not stay where it was put, and it is not a Gaussian about one place either:
on three forearm sessions (2026-10-19/20, the overhead at 1 Hz) breathing
moved the print only 0.1-0.3 mm, but it swayed 0.4-0.9 mm (sd) over ~20 s,
drifted 0.5-1.5 mm/min one way for up to 17 min, and stepped 1-4 mm, most
steps staying put. So the page follows the drift and is set up again only for
a move that lasts, with no operator in the loop (2026-10-20: "I prefer
automatic").

**What the rig runs: a curved page** (`page.surface.mode: fitted`; the
owner's rules of 2026-11-19, the set-up-holds mode deleted the same day). Of
the bullets below, the drift follow (the overhead's `follow_m`, by the
print's markers or, without them, by its poses, and the wrist filter's
correction and fold, each bounded by `page.track.stop_m` and `MOVED_RAD`), the
watch's thresholds and the away wait hold for both curved and flat pages when
`page.track.stop_m` is enabled: moves past `stop_m` or `MOVED_RAD` (from
`_follow_filter`, `_follow_marks`, `_follow_overhead`, `_watch_marks`,
`_moved_by_pose` or an unread hover) retract, wait for stillness and set up
afresh (`_reacquire_move`) rather than following in place or keeping the
pre-move page. A move mid-draw is never carried: the light re-track that
carried a flat page by the overhead's settled marker move, and the rebase of a
fired watch onto a page that already followed the sheet, were retired. Only
when `stop_m` is 0 does a flat page without a prescribed heading still lift
off and set up again on the kept page (`_kept_page`). A resume's carry
(`_resume_carry`) is unchanged.
- **Stroke holds.** Curved stencil set-up starts from the overhead page and
  skips wrist locate and set-up holds. Stroke holds aim for a 10 mm stand and
  read the print there. A stroke that lowers the pen can share a hold within
  20 mm (`HOLD_SHARE_M`) since the last move. The holds place the page and
  field (`_stroke_hold`, `_place_by_holds`). On an unplaced page the farthest
  XY vertex of the current and later stroke ops is held first if it lies more
  than 8 mm from the start being held
  (`_far_hold`, `FAR_HOLD_M`, a hold's patch core); with
  `page.surface.warmup_holds > 2` (`4` in `stack.yaml`), `_initial_holds` also
  picks up to two perpendicular flank holds past `FLANK_HOLD_M` (5 mm), and
  widens to all program stroke vertices only when remaining strokes lack 2D
  spread (`span <= FAR_HOLD_M` or max perpendicular offset `< COLLINEAR_HOLD_M`,
  1.5 mm — e.g. a re-setup on a final collinear lane or short tail) so a late
  surface fit does not collapse to a 1-hold or collinear 2-hold setup while
  leaving curved remaining arcs unchanged. When even the full program is
  genuinely 1D (tracking full-program `perp_spread < COLLINEAR_HOLD_M`
  independently of the legacy extra-count tie-breaker on resume so 2D programs
  never enter the 1D branch while equal-count 1D tails retain their legacy
  remaining-far hold), `warmup_holds > 2`, and the real wrist gauge in `"use"`
  mode has a finite positive wide body (`gauge.end_radius_m > 0`),
  `_initial_holds` appends one off-line flanking hold (`_wide_body_flank_hold`)
  bounded by the componentwise intersection of the authoritative installed
  `page.clear_m` and program `clear_m` less an inset covering
  `FLANK_CLEAR_MARGIN_M` (5 mm), configured `page.inset_m`, and
  `_gauge_point`'s `±4 mm` X retry steps, requiring the clipped perpendicular
  offset to place the shadowed stroke midpoint strictly beyond
  `CORE_M + end_radius_m` inside the nominal sampling annulus (targeting
  `+ WIDE_BAND_M / 2`; actual depth coverage still depends on the returned
  wrist patch, and if neither side clears the blind core the legacy selection
  is kept). Needle tools, 2D programs, non-`"use"` gauge modes (without
  resolving sensing), malformed geometry/calibration inputs, and
  `warmup_holds <= 2` remain unchanged. For genuinely 1D collinear or
  near-collinear hold sets where a principal hold-tip span falls below
  `curved.TILT_SPREAD_M` (4 mm), `curved.camera_tilt` adds a C¹-continuous
  ridge penalty (`fit_fields(..., extra_penalty=...)`) along the conjugate
  unidentifiable tilt axis so that axis stays near zero rather than absorbing
  the skin's own slope or amplifying perpendicular jitter, returns zero tilt
  when fewer than two holds contribute points, and leaves any 2D hold set at
  or above 4 mm bit-identical. One hold's skin cannot
  tell the wrist camera's 10-35 mrad tilt from the skin's slope. A one-hold
  field stood 1.5-1.8 mm under the skin across a 50 mm design (2026-11-19).
  Round a 33 mm bottle, a mini design's starts lay under 20 mm apart while its
  strokes ran 41 mm. Its one-hold field turned 50 deg 12 mm out, and a
  stroke stopped 44.6 mm along it on a 5.4 deg tilt off the field (2026-11-22).
- The final setup watch checks the proposed page. Once it accepts, the hold placement,
  overhead reference, height measurements and curved field take effect together.
  `surface.npz` holds the last accepted fit’s patches, replaced atomically. A setup
  without a fit uses the plane and leaves that archive available for inspection.
  If the watch sees a move, the retract uses the previous frame and field (the setup
  plane before the first fit). The aborted page records the proposal under
  `refused_surface`. Setup then starts from a fresh overhead reading.
- **A thin map read is not trusted.** A reading through the map (the frame
  rectified onto the page's field) counts on `track.MAP_MIN_MARKERS` (5)
  markers or more; on fewer the markers' own depth reads the frame
  (`lifted_hold`), else it stays out of the filter (`track.trusted_read`).
- **One handler for every move** (`_reacquire`): a move read by the
  overhead's watch, a qualifying hover shift or turn (`_follow_filter`),
  or a stroke hold (`SheetMoved`) triggers reacquisition. During a stroke,
  triggers include a new jump past `stop_m`, a correction change past
  `stop_m`, a filter turn or skin tilt
  past 5°, and three unread frames without a recent overhead reading
  vouching for the stroke. A move during set-up takes the same retract
  and wait through `_set_up`. The machine stops and the pen
  retracts straight along the local normal. The arm clears the overhead's
  view along a path that stays at or above the retracted tip—sweeping to
  `rest` when that does not dip, otherwise to `rest`'s xy and orientation
  raised along base `+z`, and falling back to a pure base-joint yaw swing
  toward `rest`'s azimuth when steep wrist lean or reach prevents an elevated
  rest sweep (checking the same non-dipping and collision-clearance
  guards)—and holds high if no altitude-preserving sweep plans. It waits until
  the sheet is still (`_wait_still`),
  then sets the page up afresh. The previous height, tilt and field are cleared during set-up.
  The watch starts a new reference. No page the stopped set-up placed is
  kept: until this set-up's own holds place one, holds that read nothing
  leave the overhead's fresh page (`_placed_moved` only moves a page this
  set-up placed).
- **A stroke that keeps stopping ends the run** (`_stuck`). A stroke stopped
  for a moved sheet goes on from its arc once the page is set up again. If
  it then stops again without drawing 2 mm (`STOP_PROGRESS_M`) past where it
  went on, that counts as a repeat. At the second repeat in a row
  (`STOP_REPEATS`), the arm goes back to rest and the run ends with the
  reason. Round a 33 mm bottle a stroke stopped at the same arc after each
  of three fresh set-ups on a 5-6 deg skin tilt off the field, until it was
  cancelled by hand (2026-11-23).
- **Travel after the wait.** The wait never travels back over the page
  before the move (no ready move there). On a page set up afresh, `go_ready`
  stops at `READY_HIGH_M` over the fresh page centre (solving from
  `arm_model.posture.target` when stated, else `rest`, logging a one-line
  `go_ready` joint-branch and elbow-height summary both at `go_ready` and in
  the run-end `ready posture:` tail line, and recording the standoff's
  IK branch solved from the reached `READY_HIGH_M` posture without descending
  to it so later ready moves stay on the same continuous branch), and the first hold comes down from clear
  onto `touch.start_above_m` plus one wrist-gauge step (capped at the
  overhead's `sigma_m`) over the set-up page, stepping lower only by the
  wrist's own readings of the skin. When that reading calls for a step, the
  gauge measures the same print location again at the new tip height. Both
  readings belong to one touch in the fitted field. The stroke then holds and hovers on it
  (`_rehover`) before it goes down.
- **Presence and stillness in the wait.** Each look of the wait also reads
  the print with the wrist cameras from where the arm waits (`_wrist_sheet`):
  the sheet is there while the overhead or a wrist camera read it within the
  away wait's `retreat_s`, and still once the overhead's five readings agree
  (2 mm in slide and height combined, 2° in turn) or the newest three wrist
  reads within `gate_s` stand within 2 mm (`RETRACK_STILL_M`) of their median
  (`_wrist_still`). Gone longer, the
  wait goes on however long it takes, saying so. Each wrist read the wait
  takes (time, camera, the print's centre and turn, rms, markers; an unread
  look too) and the camera that ended the wait are rows of `<run>/wait.jsonl`,
  so `RETRACK_STILL_M` can be measured against the wrist's scatter at rest.
- **Set-up pose.** On the normal stencil path, the first goal and a resume
  request the overhead page. Set-up fails if the wait yields no usable pose.
  A configured static run restores its recorded page, and a fixed source
  supplies its configured pose. A previous in-plane correction can survive a
  fresh set-up. The ROS wait can return a cached pose at its deadline. A pose
  still labelled measured passes the caller’s age check. A lost pose can pass
  if its last measurement is within `page.max_lost_s` (10 s).
- **Constellation pages.** With `page.source: constellation` the stickers of
  `page.constellation`'s reference, laid on its frame
  (`constellation.page_layout`: id → (4, 2) page metres), are the print's
  markers: the wrist tracker fits them as it fits a stencil's, and the
  overhead's marker moves are judged against them. A node whose page follows
  the sheet (`page_pose_live`: an overhead reading it) sets the page up as on
  the stencil path, afresh after a move; without one the page stands at the
  configured frame.
- A sheet moving through five set-ups in a row (`SETUP_MOVES`) is not drawn on.

The paths below, as written before 2026-11-19:
- **The drift is followed.** Before a stroke descends, its pen lifted, the
  median of the newest 20 s of readings (`follow_s`; through a gap, while the
  arm hides the print, the newest such median stands) moves the page in its own
  plane, its height field and chart with it, once the part the page has not
  followed moves the drawing's corners past 1 mm (`follow_m`) or turns it 1°
  (`_follow_marks`, a page row a resume takes), up to `page.track.stop_m` and
  `MOVED_RAD` (past either with `stop_m` enabled, it retracts and sets up
  afresh instead of following in place). Below `follow_m` the filter carries
  it: the overhead's marker moves are its readings (**Stencil tracking**). No
  holds, no motion.
- **A move that lasts is set up again**: the 10 s median (`gate_s`) 7 mm
  (`off_m`) at the drawing from where the page follows the sheet, 2.5 mm
  along the page's normal (`rise_m`), or a marker 6 mm off the others'
  rigid move (`bend_m`, three markers at least), held 10 s (`hold_s`) up to
  the newest reading. The watch reads what the sheet does now: a move the
  person took back is none, and one that stays is off the page until it is
  set up, however long ago it came (a pause, two minutes or more without a
  stroke). The page lags the sheet up to `follow_m`; at 3 mm three of 31
  references on a lively forearm fired on that lag and sway, and each of
  these was doubled on 2026-10-20 ("if it's 1 millimeter, make it 2")
  but `rise_m`: a rise is depth, and a hover whose gauge reads no skin has
  no other bound on it, the 3RL's needles reaching 4 mm from a tube then 5 mm over
  the field (the current 3RL base ride is 1.7 mm at `pen.ride.fraction: 0.425`; a rise alone set none of that day's runs up again). A move read but
  not yet held keeps the stroke at its top, the pen lifted and the machine
  off, for up to 15 s; with no reading in 3 s (the lifted pen over the print
  hides it) the arm clears the overhead's view and waits 10 s more there,
  and goes back to ready when the move does not last. A move still unread
  then is set up again.
- **A curved page follows only what a turned print would not put under the
  skin.** The overhead reads a forearm slid across itself and one turned about
  its own axis (the print going round a skin whose shape stays) alike, and a
  follow carries the skin's shape with the page. Before each follow the
  executor lifts the strokes left onto the followed page and onto the skin
  where the holds measured it. When an inking pen would stand more than 3 mm
  under the skin (`page.track.watch.roll_m`), the page is set up again and
  new holds measure the surface (`_rolled`). On
  the left forearm (2026-10-20) a 3 mm follow across it read 0.6 mm; its
  drift was a slide (the markers' depth moved as one), but nothing the
  overhead reads tells a slow turn from it at 2-3 mm. A rehearsal follows and
  says in the follow's message that an inked run would set up there.
- **At once**: a sheet risen or sunk past 4 mm by the newest five readings
  (`WATCH_RISE_M`, depth, so not doubled; a page kept by a set-up stays
  within `RISE_M`, 4 mm, its holds starting 10 mm over it, and a retained
  page within `RETAIN_RISE_M`, 3 mm, its slide within 6 mm; a curved page
  keeps neither), or tilted out of the page's plane past `MOVED_RAD` (5°,
  from two or more readings' corner-rise slope along any principal axis of
  three or more visible markers spanning `TILT_AXIS_M`, 19 mm — so markers
  across one line still read a tilt whose median rise cancels to 0, while a
  narrow 12 mm marker axis never turns depth noise into a tilt; two markers
  read none (`TILT_MARKERS`: a mini print's two anchors read a still sheet
  tilted up to 9.1°); checked alike in the
  set-up/look watch `_overhead_moved`, the mid-stroke watch `_seen_off`, and
  the stillness check `_still_moves`. The mid-stroke check stops on either
  median slope crossing 5°: all readings since the hover, or the newest
  three with measured slopes. A level wrist frame can veto each window
  separately. It must be at least as recent as the start of the full window
  or the first tilted reading in the recent three, respectively, at most
  10 s old and under half `MOVED_RAD` off the field (`_wrist_level`).
  The executor takes a moving level vote once. A clock rewind discards a
  future-dated veto, and catching up cannot renew that vote. A delayed
  nonlevel fit also withdraws a level veto. On a still print the overhead
  read 5.6-5.8° past the arm as two strokes began, the wrist 0.2-0.5°,
  2026-11-21),
  or one whose 20 s median has gone past `total_m`/`total_rad` (20 mm, 5.7°)
  of a curved page
  (the skin's shape under the strokes is the holds'; a 15 mm slide put a
  turned print 2 mm off) or past
  `page.replan_translation_m`/`replan_rotation_rad` (50 mm, 0.17 rad) of a
  flat one (2026-10-19: "big move should set up again").
- **A sheet taken away waits for its return** (`page.track.away`, the rig's
  `stack.yaml`; off without it): a person's limb taken out to stretch and put
  back. When no camera has read the print for `retreat_s` (4 s) while a move's
  wait runs (counted from the last reading, not from the wait's start), the
  arm waits clear of the view however long it takes, with no holds, saying how
  long every `say_s` (30 s). While it waits, every camera watches for the
  sheet's return, every `REHOME_S` (5 s) while none reads it back:
  - the one sheet of the print in the overhead's clear view within
    `page.copies.rehome_m` (150 mm) of where the page stood becomes the page,
    as at a set-up (`_rehome`);
  - else the first wrist camera, the session's or `page.locate.cameras`',
    that places the print from where the arm waits (`_view_read`) names the
    sheet there to the bridge (its `page_at`). A placement past `rehome_m` is
    said and left.

  The bridge follows a sheet only within `same_m` of its last reading. A
  sheet put back about 50 mm off stayed lost in the overhead's plain view,
  and the wait would never have ended (2026-11-18).
  Back and still, the page is set up afresh where it lies (above), curved or
  flat; back but moving, it waits `moving_s` (60 s) more. With it set, a sheet
  read in view but still moving waits `moving_s` too. Before 2026-11-18, 15 s
  of absence or of movement set the page up afresh, 4-6 min of holding still.
  An inking pen away `redip_s` (30 s) or longer was to dip before its next
  stroke (`_redip_after_away`); only the retired re-track called it, and
  wiring it into the wait before a set-up afresh is still open.
- **A move mid-draw is not carried.** The light re-track (`_retrack`) that
  carried a flat page by the overhead's settled marker move, for the watch's
  moves and a hover that lost the print, and confirmed it at the next hover,
  was retired once `page.track.stop_m` was enabled everywhere it ran: every
  such move now retracts, waits and sets up afresh (`_reacquire_move`). What
  remains of it serves a resume (`_resume_carry`, `_carry_retained`): its
  limits (`page.track.retrack_m` 50 mm and 0.35 rad for an inking pen, a
  hovering pen's `retrack_hover_m` and `retrack_hover_rad`; 0 never carries),
  its marker bend bound (`page.track.retrack_bend_m`, 10 mm, falling back to
  the watch's bend limit), its stand on the plane the markers' corner rises
  read (`geometry.median_tilt`, 1.5-35°; a pad tilted ~17° carried by its
  median rise alone read its skin 4.9 mm off the field, 2026-11-18), and its
  confirmation: the next hover's wrist reading must be taken on the carried
  page before the stroke goes down; one refused is first located by the
  set-up's wrist views over it, once (`_locate_carried`, ~10 s), and
  unconfirmed again it is set up afresh. Replayed on the corpus's 20 mid-run
  set-ups (2026-10-24), the 12 whose moves settled under 50 mm would have
  carried the page 0.7-4.4 mm (median 1.9) from where the set-up's holds put
  it; a forearm's 45 mm, 8 mm-deep move set up afresh took 2 min 27 s. The
  owner's rule (2026-11-19) outweighs that time: nothing from before a move is
  used near the skin.
- Replayed through the stroke loop (`refresh_page`, `_off_plan`,
  `_watch_sheet`, the tracker's field) over the 2026-10-19/20 runs: no set-up
  and no pause on still silicone (four runs). The left forearm's 9 strokes:
  one follow, no set-up; virtual strokes through its 13-minute pause: four
  follows and one set-up, when its drift across the arm reached 3.2 mm
  (0.6 mm under a turned print); the off-plan pause that stopped it does not
  come. A lively right forearm: two set-ups in ten minutes either way it is
  replayed, for turns 2.3-2.7 mm across that would put 0.5-0.6 mm under, or
  one of them and a 3 mm rise held. Asked every 30 s from each of 31-50
  reference times a run, the watch itself set up none of the left forearm's
  and one of the right one's (a rise held; the jump it replaces, none and
  two); inking, the turn check set up 8 of 50 and 10 of 31 within five
  minutes. Injected 5 mm steps were all set up, 23 s (p50) after they came and
  at most 38 s, the next stroke's check included; a 4 mm/min ramp is followed
  and fires only past 10 mm (`test_session_geometry`).
  What remains is the sway within a stroke, which no correction between
  strokes undoes: by the overhead, a stroke goes down p95 0.3-0.8 mm off the
  left forearm. Servoing within a stroke from the wrist camera is not built.
A page whose readings carry no markers (a mock) is set up again by its pose
past `page.replan_*`. A set-up:
- For a flat page, `lift_off` requests a 20 mm lift when the tip is below
  clearance. A curved page uses `_retract_for_setup`, which requests a
  60 mm retract along the local normal when the arm is away from rest and
  a page is available.
- The arm clears the overhead's view (`clear_view`, to rest), and the pose
  the overhead measures after that places the page, as at a first setup; on a
  flat page the enabled locate views and set-up measurements run. On a curved
  page the strokes take the holds as they are needed. With the arm over the sheet
  its pose once tilted 11.5° and rose 3.8 mm, and the holds travel to 10 mm
  over it. Such a page is never kept on the last holds' height and normal
  (`_kept_page`), whichever check saw the move.
- The stroke then goes on. The check runs first in every stroke's loop,
  before the watch or a hover moves the arm over a sheet that may have risen
  toward it; dispatch makes no check of its own, and every wait between the
  check and dispatch (the machine's pause) goes back to the top of the loop.
  So does a hover stop that lasted 10 s (`HOVER_WATCH_S`: a view cleared for
  the overhead, a rehover) once the readings that came in meanwhile read a
  move, once a stroke: on 2026-10-24 a forearm moved 45 mm under the pen, its
  hover waited 41 s, the readings that came in read the move, and the stroke
  went down on the check from before the hover, 18 mm off (the mid-stroke
  stop lifted it at its first reading).
- **"Moved" is the same markers on the skin, never the overhead's pose.**
  stencild fits the printed layout to the depth-backed corners of agreeing
  markers. With at least three markers and at least 5 mm of centre spread
  along the narrower principal axis, it tries a cylindrical fit for the normal
  at the print centre. Otherwise, or if the bend gives no better fit, it keeps
  the flat chord plane, whose tilt can change as the arm hides markers. Fewer
  than two agreeing markers give no pose. On 2026-10-19 (on the earlier flat-plane
  pose) a still forearm read "5.4 mm, 13.8°" and
  stopped a draw while its markers' pixels stayed within 1.2 px.
- The reference (`ArmExecutor._mark_reference`, the page row's
  `overhead_marks`) is each marker corner's median over the overhead's
  newest 20 s of readings up to the holds that place the page, and the watch
  reads from those holds on, so a sheet moved under the set-up's checks after
  them reads as a move (2026-10-24: a silicone mount slid 65 mm under a curved
  page's check holds was the reference taken at the set-up's end, and its
  first stroke went down 65 mm off; replayed from the holds, the first
  stroke's watch fires, and 60 still set-ups of the corpus drift 0.1-1.6 mm
  between their holds and their end with no watch firing). It takes the
  markers those lacked from the setup's other readings that read the sheet
  where they do (within `follow_m`, `follow_rad` and `rise_m`,
  `geometry.marks_extended`). Past the arm the overhead reads two or three of
  a curved print's markers, a different two now and then: a forearm's
  reference kept 3 and 6 alone, and after a 45 mm move one reading in ten
  shared two markers with it (2026-10-24); its earlier readings put 16 in it,
  and replayed, the hover reads the move at its third reading. Over the
  corpus's 39 runs the extended reference reads no still sheet differently
  (p50 and p95 slides within 0.2 mm) and keeps readings the narrow one lost
  (one setup's 76 of 122 become 120). The watch
  reads from then on (the node keeps the newest 120 readings, two minutes: a
  move held longer ago still reads off the page). Each later reading carries
  every common marker's corners through the affine that maps that marker's
  setup corners onto its printed square. Only the ray through each corner
  counts (stencild's world is the D555's colour optical frame), so the depth
  it was lifted to drops out. A 2-D rigid fit in print metres gives the slide
  and turn (`geometry.marks_moved`), and how far the farthest marker's centre
  stands off it (the bend).
- Each corner's range along its ray makes it a point; the median corner's
  move along the page's normal (carried into the overhead's frame by the
  arm's registration) is the rise. A slide changes the ranges too (15 mm:
  4-6.5 mm on the overhead's oblique view) but not along the normal. The
  watch reads the slide at the drawing and the rise apart; a resume (3 mm)
  compares hypot(slide, rise). The rise is checked in every hover mode
  before the hover travels. A set-up for a rise keeps no page.
- A reading sharing under two markers with setup is no reading: the watch's
  state holds through it, as with a lost page, and a hover that found no
  print clears the overhead's view for one. Nor is one that puts any marker
  past the print's reach of the page in use's centre (its farthest printed
  corner and 0.2 m, `ArmExecutor.MARKS_REACH_M` in `_marks`), for the
  reference, the watch, a kept page and a resume alike: on a silicone run
  (2026-10-20) the overhead read a second copy of the print eight times in
  304 readings, a marker of each 0.33-0.79 m from the page's centre, while
  the forearm tattoo's own readings put one up to 85 mm from it (50 mm past
  the print, as at first, left a limb's 59-69 mm slide unread). One of the
  copy's went into a setup's reference and its page was set up again for a
  154 mm "move", and three of the newest
  five read a 128 mm rise. Replayed at every reading with references taken
  as the run took them, those two set-ups fire without the filter (a 14.5 mm
  sink, a 159 mm rise) and nothing does with it; it drops none of the
  forearm tattoo's 560 readings. A page whose messages carry no
  markers (a mock) keeps the pose check.
- Page motion stops a draw only where the sheet cannot be measured, or a
  set-up refuses as a first setup does: no fresh overhead pose within
  `page.wait_s` (the view cleared first) and no gauge holds to place the page
  from the last one, holds that place none, a ready move that would dip, a
  field that would extrapolate.
- Replayed over four forearm hover runs' page messages from the draw on (1024
  in all, 2026-10-19), the markers read the still sheets' rise at -0.8..+0.6
  mm, and a still forearm's 93 messages after setup 0.81 mm and 0.17° at most
  where its pose read 5.4 mm and 13.8°. Lifts of 6-55 mm, a 55 mm slide and
  an 11° turn injected on their skin fields read 5.3-6.3 mm for 6 mm, and a
  55 mm slide across the curve 49-53 mm.
- Its limits: a rise also moves the rays (10 mm along the normal reads about
  7 mm of slide), so under 4 mm a kept page moves up to ~3 mm across the
  print, which its holds' shift takes back. A turn on a strongly curved arm
  reads up to about 10% low. The resume check measures from setup, not from
  the slides the page followed. The watch reads the overhead at 1 Hz from
  single frames: tremor faster than 0.5 Hz folds into its 0.15-0.3 mm noise.

A moved page is never adopted as it stands: while the arm hid the print the
tracker once published a false match (2026-09-30: 112 mm and a quarter turn
away, adopted, put the pen 4 mm under the paper and dragged the sheet and its
mat), and a page that really moved needs new holds. A big move is set up
again. A flat page uses its configured set-up measurements. A curved page
takes its holds before the stroke descends. Smaller moves are the watch's and the hover's: the tracking jumped ~13 mm
twice while the arm was over the page (2026-09-26).
- The arm hides the page for up to 105 s. While it is hidden, the last
  measured pose stands. The page subscription processes one callback at a time
  in its own callback group. An older, duplicate or future measured exposure
  leaves that pattern's last pose and its timestamps in place. The next current
  exposure can place the page even after a stream of future stamps. A lost
  observation can report the held pose without adding a measurement to history.
  After clearing the arm, each fresh-pose wait requires a measured
  exposure later than the start of that wait on the ROS clock, the previous
  accepted exposure, and the clearance time on the session clock. A clock
  rewind can delay recovery until the stamps advance again. If the wait
  expires first, the fresh set-up receives no pose.
  After a page change, both the fresh setup pose and any marker that
  vouches for unread skin must clear the change on both clocks. The executor projects the retained
  session and ROS clock pairs to the time of the change. A frame already
  in flight when ROS time stepped back must clear that earlier clock's
  cutoff too.
- Page motion is tracked and followed, and a sheet that moves under a stroke
  past `page.track.stop_m`, turns past `MOVED_RAD` (5°), tilts its skin
  past `SKIN_TILT_RAD` (20°) against the fitted field (at a moving frame, high look,
  hover, or stroke hold via `curved.skin_tilt` inside the field's extent), jumps
  past `SKIN_TILT_STEP_RAD` (4°) between consecutive moving frames within one
  stroke attempt (normal angle between fitted plane slopes, resetting cleanly
  across stroke attempts, lifts, and page resets), or
  rises or sinks past `skin_stop_m` / `skin_stop_under_m` (`curved.skin_gap`
  on at least 50 wrist ring points inside the fitted extent) stops it (§4.4).
  Overhead marker checks (`_seen_off`) also run immediately whenever a new
  overhead exposure arrives during a stroke instead of waiting for the next
  `MOVED_EVERY_S` poll. The executor checks every drained gap,
  including frames returned at the lift before a later capture failed. A depth breach requires fresh setup. Requested power goes off before cancellation or replanning.
  Contact force is capped mechanically. A moving frame counts as seeing the print if its vision fit was
  accepted (even if the filter held the reading), or if a fit places the
  tip within `page.track.stop_m` of the stroke's XY polyline (`_print_under`).
  Three consecutive misses stop the stroke unless the newest overhead
  marker reading since the first of those captures, within the last 3 s,
  puts the sheet where the page follows it. That reading lets a second ink pass
  continue while steady overhead readings keep arriving when ink hides the
  markers from the wrist. On 2026-11-22
  an untouched mini print otherwise triggered eight fresh set-ups within 1 mm.
  Every op is planned from the arm's measured
joints while the previous op is still running, then checked against the
measured pose at dispatch:

| Drift at dispatch | Pen down | Pen up |
|---|---|---|
| Joints | 10 mrad | 20 mrad |
| Tip | 0.5 mm | 2 mm |

A plan outside these is re-planned. Each op is one
`FollowJointTrajectory` goal with knots at 50–100 Hz, which JTC interpolates
at 400 Hz.

| Op | Motion (initial values; the tuning source is `tatbot_motion/config/motion.yaml`) |
|---|---|
| `stroke` | 1. Pen-up travel to 10 mm above the start: tip ≤ 120 mm/s, joints ≤ 1.0 rad/s, one accelerate/cruise/decelerate profile.<br>2. Descend at up to 30 mm/s, with the final 7.5 mm capped at 3 mm/s. In the flat-page 3RL test, the deepest tested trim (−2.5 mm) and the largest modeled skin-height error (+2.4 mm) put first contact 7.2 mm above the endpoint.<br>3. Settle at touchdown: 1 s pressing, 0 s riding.<br>4. Draw at the program speed (3.5 mm/s default; tip ≤ 20 mm/s, joints ≤ 0.375 rad/s) with quintic end eases and corner slow-downs (velocity-change budget 50 mm/s², S-curve ramps 0.2 s), each point of a fading stroke `(1 - deposition)` of the tool's `fade_lift_mm` higher (4.2).<br>5. Lift 10 mm: the first 3 mm (`approach.lift_first_m`) gently, then at up to 30 mm/s.<br>On a curved stroke with stopping ends, the draw feed also slows locally where the pen turns. The planner uses the approach angular acceleration budget and the pen-down joint-speed setting as a tool rotation rate budget, then checks every joint at the control rate.<br>A continuation skips the new approach when the tip is within the join tolerance.<br>With `motion.yaml` `draw.ends: fly` (default `stop`, the recipe above) an end where the pen comes down or lifts is drawn moving: the descent of step 2 ends `draw.fly` `band_m + clear_m` (2 mm) over the path and that far behind the first point along the stroke's tangent that the pen, eased from rest there over `ease_s`, is at the draw speed before it comes down through the marking band over `glide_m`, reaching its path `inset_m` inside the stroke; the end mirrors it and step 5 lifts from that height. The flying-end eases are planned above the modeled marking band. An end joined to its neighbour or resumed part-way, a dot (including one whose fade changes its height), a stroke shorter than its flying ends' insets, an end whose run would leave the page's clear area, and a flying plan the planner or the collision guard refuses all stop as above; the plan's `info["ends"]` and the op's `op_sent` line say which. `tatbot ros draw --ends stop|fly` sets one run's ends over the stack's `motion.yaml` (the program's `draw_ends`; its `stats.dose` stays as it was compiled). `corners.blend_radius_m` (default 0) cuts each pen-down corner by an arc of that radius, at most half the stroke's generation width. |
| `tool_change` | Nothing, or land for the operator to fit the next cartridge (below). |
| `dip` | Lift from the page, rise over the station, travel to the cap's hover, descend along its axis, dwell, withdraw along the axis, return to the page standoff (§6). A sheet the overhead read move while the arm was at the palette is not gone back to: the tool stays clear over the cap, and the next stroke's check sets the page up afresh from there. |

For curved strokes with stopping ends, repeated points inherit the adjacent moving
chord’s rotation rate. The planner times each ramp at the mean of its endpoint
speeds, including a ramp into a sharp turn on a very short chord.
It keeps both ends of that chord in the timing grid and limits the interpolation
slope at each end to the local speed cap.
The time law’s `limited_vertices` counts original vertices below cruise in the
combined linear and rotary speed profile. On a position-only stroke it counts
vertices with a corner speed cap below cruise.

- **Hover strokes** keep the tattoo machine off and plan the tube end at the
  configured height over the page. For a cartridge with `needle_reach_mm`,
  the session requires a nominal hover height at least 1 mm beyond that reach.
- **Ledger:** `<run>/ledger.jsonl` holds `sent` before each goal,
  `done` after the goal succeeds, and `aborted` with the arc position the
  stroke reached. A resumed run skips `done` ops.
  - An `aborted` stroke resumes from its arc position after `continue`,
    lifted and measured again first (§8). The arc is the planned sample
    nearest the measured tip at the latch, addressed along the closed or open
    design polyline in page metres. Each new ledger arc carries
    `arc_frame: design_page`. An unmarked abort or a non-finite or negative address restarts
    that stroke at zero. A vertical fade has one page address throughout and resumes at
    the first vertex there. `plan_op` joins the path pen-down
    when the tip is within `resume_reapproach_m` of it; otherwise it lifts and
    re-approaches.
  - A stroke stopped in its final lift, or within `resume_reapproach_m` of
    its end along the lifted path, is recorded `done`. After `continue` the
    arm lifts to the standoff.
  - A stroke left `sent` by a crash is never retried silently; the operator
    chooses `redraw` or `skip`. `tatbot ros draw --resume RUN` re-opens the
    run (its `program.json` and ledger) and waits for that decision. A dip
    left `sent` is dipped again without asking; tool changes and rinses are
    below.
  - A torn last line (a crash mid-write) is ended before the next append,
    so the rows written after a resume are kept.
  - A stroke's `done`/`aborted` row carries the measured pen-down samples
    (`line`), so `drawn.svg` shows every goal of a resumed run.
- **Tool changes.** `tool_change` is done at once when its resource is already
  on the arm, and for the initial one (the run starts with it). Otherwise the
  executor stops pre-planning, turns the machine off, records the op `sent`,
  says which cartridge to fit and lands the arm (the driver's sleep pose, controller
  idle); the goal ends `landed`. The operator fits it and resumes the run:
  a `sent` tool change at the head of a resume is taken as made. Another tool
  (not just another ink) must first be fitted (`tatbot ros cartridge fit`) and
  its tip measured; the executor refuses a resource whose tool is not the
  fitted one.
- **Retained page.** Every page setup writes a `page` row (the page record and
  the arm's `workspace.yaml` section). A resume with the same fitted tool and
  calibration uses that page again, after a fresh camera pose shows the sheet
  where it was touched: no new touches. A moved sheet, a stale pose or a changed
  calibration sets the page up afresh. On the rig’s normal curved stencil path, a
  resume requests the overhead page for set-up (`_goal_page`, **Page motion**).
- **Dips** (§6) run through `tatbot_session.cap`. A dipping resource has no ink
  in a new goal: the executor dips before its first stroke, then at the
  program's `dip` ops.
- **Decisions.** A `decide` answers only the pause or latch that is waiting
  when it arrives. One the executor cannot take (a second `continue` sent
  while the first unlatches, or one whose caller timed out) is refused, never
  kept for a later latch. `land` on a busy arm is carried out when its goal
  stops, even if the goal finished without seeing it.
- **Landing** from a pause or latch uses a clearance of
  `max(standoff_m, LAND_CLEAR_M)` (40 mm with the configured standoff).
  With a page in use, the ordinary clearing lift is requested when the tip
  height is more than 1 mm below that clearance. Its first plan follows the
  local normal for the clearance minus the tip height, counting a negative
  height as zero. With the e-stop released, the executor unlatches a latched
  arm before lifting. While the e-stop is pressed, the arm holds and the
  driver refuses a landing request.
  A session that knows no page (a stack just restarted) withdraws a pen
  `approach.withdraw_m` along its own axis unless the arm is at rest or the
  cameras' page (measured within `page.max_lost_s`) puts the tip clear of the
  skin. Every landing takes only a tip over the print and 40 mm round it for
  one near the skin: past it the page's plane runs on over no skin, and the
  arm lands as it stands (on 2026-10-21 a tip 0.51 m over the skin and 0.25 m
  beside the print held, its withdraw needing joint_1 past its stop). A
  snag-tripped needle comes out the standoff along the pen, then rises to
  40 mm along the skin's normal like any landing, under the snag guard
  throughout (also on the next land after such a needle was held). A lift
  that cannot be planned goes along the pen, then half as far each way, then
  in 5 mm steps along the pen, each planned from the measured joints, also
  after a step that failed or latched. A tip that no lift took 20 mm over
  the skin (`LAND_HOLD_M`, twice the height the staged move nearly scraped
  from on 2026-10-13; with no page in use, also short of the whole withdraw) holds there
  with the machine off, and the land is refused with why, as an event too:
  the staged move would sweep the needles across the skin. So does an arm
  whose latch the driver keeps (it refuses the unlatch 0.05 rad off the
  latched pose, where a needle the work dragged stands, yet lands from the
  latch). Every automatic land holds again there: the `Land` action (`tatbot
  ros draw`'s after the draw, `ros down`, a set-up's), a wait's after
  `resume_timeout_s`, a tool change's. A person's `tatbot ros decide land`
  (the `Decide` service, also the station's land) holds too the first
  time and says why; at a hold said to a person it lands from there. The
  needles stay still meanwhile, so the person can draw away, and the arm is
  never stuck.
- **Pipelining.** While a stroke's goal runs, the next stroke is planned in
  the background from that plan's last knot. At dispatch,
  `tatbot_motion.dispatch_drift` compares its first knot with the measured
  joints, and a drifted plan is planned again from the measured joints. A
  hover travel within the drift starts from the measured joints, its offset
  faded out over its first 0.5 s (`tatbot_motion.blend_start`): planned from
  the stroke's untrimmed end, those travels began up to the trim off the arm
  (2 mm, the trim's limit then; past `dispatch_drift`'s 2 mm one is planned
  again), and JTC, which starts a goal from the measured joints, closed the
  gap within its first knot at up to 1.6 rad/s (80 of the 2026-10-20 tattoo's
  536 unstamped goals started over 0.5 mm off the arm, 32 over 1 mm).
  The background plan and the arm's own share one `Kinematics`, whose
  pinocchio data is per thread: on 2026-10-21, with one data, a lift planned
  beside a stroke's pre-plan read that plan's placements, trailed its
  reference 19 and 31 mm, and the landing swept from the skin.

### 4.5 Review

`tatbot ros inspect [--run ID]` looks at a finished drawing with the arm's
wrist D405 (on the ros node, opened through pyrealsense2). It lifts the pen and captures
up to three views by default, rectified in page coordinates on the fitted skin when available,
otherwise on the plane, at 10 px/mm. It writes the raw frames to
`<run>/inspect/<time>/`, the median-stacked frames from each pose to
`page<n>.png`, and the plan and clear-centre outline to `overlay<n>.png`.
Rectification uses FK of the session camera’s optical frame. The
`inspect.camera_frame` function resolves it to
`<arm>/realsense1_color_optical_frame` by default. Each reachable pose is
selected relative to the pen-down reference, with free roll about the view
axis. The `max_y` check keeps the named camera and wrist frames at or below
the design’s base-y limit. Its moves do not go through the session's guarded goals, so
every view and close-up hold keeps the wrist inside its arm model's fixed
`wrist_range_rad` (`config/arm-models/`), which needs no page to be right: past it a view is
skipped and a hold stops before it moves. The camera sits ~48° off the pen and ~160 mm from the tip.
The nearest default search distance is 180 mm (~3.6 px/mm nominal optical
scale), with 15 mm minimum pen clearance. Its ink share is a coverage check, not a measurement:
it counts dark print markers as ink and does not resolve thin or wet lines (53-66%
on a fade ladder the eye read as 14-21%, 2026-11-03). `analysis.json` holds where the print is against
the page the run used (`border`, for its readers: each view's tile markers,
`fiducials.stencil.fit`, combined over poses as §4.3's locate combines them),
the ink's shift against the plan, measured about the design centre the views
aim at (the camera mount's error plus the arm's), the coverage (the planned
path with ink within 1 mm) and the ink's placement error on the print (each
view's ink shift paired with its own marker fit, so the view's registration
error cancels). The arm ends at rest, holding; `tatbot ros draw` then lands it
(sleep pose, controller idle) unless `--hold`. The mount pose is CAD, not
fitted, so the plan overlay can be several mm off; ink against the print is
limited by image sampling and the markers' registration, and the markers
under the ink may read fewer than on a clean print.


A multi-resource drawing is scored per resource against one shared alignment;
where expected footprints overlap, neither resource is scored there. Inspection
identifies no pigment: colour accuracy needs a measured colour-response model.


Each run directory contains:
- `meta.json`: sha, dirty state, argv, tool, calibration hash;
- `program.json` and `ledger.jsonl`;
- `bag/`: MCAP of joint states, transforms, goals and results, events,
  safety state and optional wrist images;
- `drawn.svg`: the executed tip path, from forward kinematics of the
  measured joints, over the planned strokes.
- `passes.json`: `stats.passes` for the program and for the drawn lines (each
  a running mean over 5 samples first: FK of the encoders steps the tip
  0.1-0.4 mm back and forth at 20 Hz), at the program's `marks`, and the same
  in one event line; a count that fails is that line alone.
- `dose.json` (`tatbot_ink.dose.drawn`): the pokes each finished stroke took
  as sent and as drawn, both in 1 mm bins (the millimetre the lab reads ends
  and turns by) and each in `stats.dose`'s form, and the same in one event
  line. Each goal's ledger `line` samples carry when they were taken
  (`line_t`, 20 Hz and the last pen-down knot) and the arc the goal commanded
  then (`line_arc`). The ledger records the first sample's clock (`line_start_s`)
  and each input vertex's design page arc before trimming (`point_arc_m`).
  The sent dose is the machine's rate times the time the commanded arc spent
  over each millimetre of the corner-blended line; the drawn one the same for the
  measured tip, read as the commanded arc moved by the tip's offset along the
  line there (so a pass a needle's width from another is not mistaken for
  it), a running mean over 5 samples, non-decreasing. Every goal that drew on
  a stroke adds its own, so a pen that stood, slowed, trailed its command or
  was resumed over part of its line shows there. The rate is still
  motion.yaml's recorded value and the tip FK of the encoders, not the needle
  in a deflecting surface; the dwells where the pen comes down and lifts are
  taken from the program's `stats.dose` rows when its ends and rate match the
  run's, or replanned with the run settings. A gap in the timed stroke record
  separates contacts in the drawn raster. For a goal with a flying end, each encoder
  report is paired with the command it answers using its receipt time and the configured
  arm delay. Only reports answering draw knots contribute time or arc to dose. On a
  curved page the measured TCP is projected along the surface normal into the chart
  used to plan the stroke. The ledger stores the measured line in the page in use.
  The viewer and drawn dose place those samples on the design with that goal's
  `sent.print_from_page` transform. A resumed goal uses its own transform.
  For older ledgers that recorded only `correction_m`, the dose adds that
  page-to-print shift to each measured sample. The airborne glide contributes no endpoint dwell.
  A drawn corner peak is read in the bin of the sent one, and only the drawn dose
  has `cells` (the sent one's are the program's). On
  samples following their command with 0.2 mm of noise, the medians of 20
  strokes' starts, middles, ends and corners are within 6% of the sent ones;
  one stroke's figures are noisier, most of all under 3 mm.

`tatbot ros logs last` finds the newest run on the `ros` node. The Rerun
bridge shows the same data live.

## 5. One arm

The stack draws with the UFACTORY xArm 7 (`xarm`). Programs name `xarm` in their
`arm` field, and `tatbot ros status` reports the same ID. The controller
address comes from the profile through `config/arms.json`. The model at
`config/arm-models/ufactory-xarm7.yaml` specifies the joint order, rest pose,
posture, command delay and collision sensitivity. Its description is
`urdf/xarm7.urdf`. Page, trim and registration settings live in
`stack.yaml`. The real backend uses UFACTORY's xArm C++ SDK.

## 6. Ink and dipping

Each dip reads one station snapshot through the executor's `station_reader` port.
The default reader takes a fresh bridge observation, the adopted station touch and
the declared slot loads. A batch executor keeps its in-cap recovery marker under
its own draw directory.

Every tool datasheet declares how it gets ink:

| Supply | Tools | In a program |
|---|---|---|
| `cartridge` | a self-inking cartridge (none in `config/tools/` today) | No dips. Another ink is a `tool_change`: the arm lands and the operator swaps the cartridge. |
| `dip` (`ink.mode: real`) | the needle cartridges (3RL, 5RL, 7RL, 11RL, 5M, 9M) | A `dip` before its first stroke and whenever the next contact would pass its `mm_per_dip`; the operator's dip scale moves them while it draws (below). A one-pen program for the fitted tool names no cap and never dips (a dry pass). |

**Ink order.** A lighter ink is never drawn over a darker one's mark. Needles
that run through wet darker ink smear it into their own line and carry it back
to their cap at the next dip: a red drawn along the black laid before it turned
the red cap dark (2026-11-10). The compile takes the inks in the order they
draw, each at its mark (the width the passes are counted at), and refuses a
lighter ink (10 or more L\* lighter) whose mark overlaps a darker one drawn
before it by more than 0.5 mm². `stats.ink_order` records the order and each
such pair's overlap and verdict. Three things satisfy it:

- the lighter ink first, which is how `tatbot art separate` orders a design;
- a design separated for the dark ink first, the lighter one kept clear of
  it (`tatbot art separate --overlap-mm=-0.3`, a gap in place of the
  underlap): the marks then do not overlap;
- a wipe between them. In one program the lighter ink's resource says
  `wipe_before: true` in the inks file; its `tool_change` carries `wipe`, and
  the landing that asks for the cartridge asks for the wipe first. It needs
  that landing, so a resource that rinses, or the same tool and ink, cannot
  ask for one.

A second program on a print that already holds a run's ink names what was
drawn there, oldest first: `tatbot ros compile ... --after
<earlier>/program.json`, with `--wiped` when the print was wiped since. The
same check then runs across them, and `preparation.drawn_after` records the
earlier programs' digests. Nothing tells a fresh skin from a drawn one of the
same print, so without `--after` a program is checked against itself alone.

**Line per dip.** A dip takes the same load whatever follows it, so a dip
that draws a short line lays the rest at that line's start. `stats.line_per_dip`
says, for each dipping resource, how much line its dips draw (min, median, max)
against its `mm_per_dip`, how many draw under half of it, and the length of
the stroke that takes each fresh load. Stroke counts and lengths span all
timed chunks drawn in the same contact. On 2026-11-10 the red's 64 dips drew
from 1.2 to 60 mm, eight of them under 30 mm. It is a report: the dwell is not
varied by the line ahead until the lab has a curve of load against dwell.

**Borrowed dips.** A cartridge whose datasheet says its dip values are another
cartridge's (`dip.card.status: borrowed`) is refused for a design until its
dip card is read (`tatbot lab propose STUDY --dip-card <tool>`, `docs/lab.md`).
`--allow-borrowed-dip` draws on them anyway; `tatbot lab` always may, since
its trials are how the cartridge's own values get measured. A borrowed
cartridge drawn dry, with no cap, is not refused.

**Cartridge swaps.** A program with several pens binds each to a resource
(§4.2). At a `tool_change` to another resource the executor lifts, lands the
arm and ends the goal, naming the cartridge to fit. Fit it and press Fn+Enter
on the station keyboard: `client draw` exits `EXIT_SWAPPED` with the swap
written beside its program, and `tatbot ros draw` records the cartridge
(`cartridge fit`), calibrates it (`calib cartridge`, below) and resumes the run by
its id, so the whole drawing is one run and one inspection at its end. A
refused measurement stops there, the run left at its swap. By hand, or
without a keypad: `tatbot ros cartridge fit <tool>`, `tatbot ros calib cartridge`,
then `tatbot ros draw program.json --resume <run>`: the resume is the
acknowledgement, and the run's measured page is used again (§4.4), so a
cartridge swap on the same tool takes no page touches. It can still need the
tool calibrated again: a fresh 3RL on the xArm (2026-11-09) seated its tube's
end about 2 mm across from the last one's (the tip sweep: +1.9, +0.6 mm), and
the ink landed 2-3 mm off the plan while the wrist tracker, which carries the
last cartridge's tip, held it on the plan within 0.2 mm.

After a fresh cartridge of a type the arm has measured: `tatbot ros cartridge
fit <tool> ` (the same tool for a fresh one of its type), then
`tatbot ros calib cartridge`, the probe station's calibration of it, about 6
minutes with no ink on the tube: the palette camera's sweep measures the tip
across its axis (adopted with the installed length, `--across-only`: the
sweep's length read 2.3 mm long on every cartridge), then one pass of holds
over the palette pins both wrist gauges to the pen's end each camera sees at
that tip (`ros2 run tatbot_calib swap --keep-tcp`), each camera's reading checked against the
palette camera's within 1.5 mm across. The report gives each camera's tube-end
offset from the held TCP in the tool mount. A positive offset along the pen
means the camera sees the end farther from the mount than the held TCP.
A wrist camera that cannot make out the
end keeps its mount, its gauge following the tip through it, while the other
one reads. The pass's holds keep every joint 0.15 rad inside its guarded limit
(on 2026-11-20 nine of 24 left joint 7 at it, the last one too, and the
retreat's lift from there was refused every run). The sweep's
stills come from one `rpicam-still --zsl --signal` session on the palette
camera's node (~1 s a still, where a fresh rpicam-still and two copies took
~9 s), and its holds about the park go by one guarded joint move each when
that way keeps the tool off the ball and the station (the station's way took
5-8 s a hold): 195 s for a sweep on 2026-11-20, against 8 min on 2026-11-18.
Wristcam, gauge, overhead and sweep check the safety latch before retreat.
Probe-touch calibration also suppresses retreat if the ring failed to back
away from the stylus. During station retreat, `program.home` checks the joint
line to rest. If it fails,
it tries a checked joint move to a pose directly above the current pose and
rechecks the line from the measured joints. If no line passes, retreat requests
the stack’s normal landing. A swap writes its candidate after closing the wrist
cameras, completing any permitted retreat and closing the rig. A failed landing
or close leaves the run with a non-zero exit code.

`tatbot ros calib swap ` (`tatbot_calib/swap.py`) alone is the wrist cameras'
part, the tip taken from them instead. A swap moves only
where the tube's end sits on the mount, and the tracker steers by that end as
each wrist camera sees it (`tatbot_calib/seen.py`). One pass of 24 holds over
the palette, both wrist cameras reading at each, finds the pen's end in each
camera's frames, in pixel and depth, and through each camera's hand-eye the tip
in the mount. The swap moves the TCP across its axis to the cameras' mean and
keeps its installed length. It pins each camera's gauge to its own end at
that TCP, adopts the gauges and restarts the stack
once. The station touch carries the new TCP (a move under 5 mm, §6's dips)
with its camera-measured height, and the hand-eyes and the palette tag's seat
stand: a re-touch reads the ball 4-5 mm low through a needle tube and needs
`calib height` again. It refuses, adopting nothing, when the type was never
measured on the arm, a gauge records no hand-eye, the touch does not carry, a
camera cannot make out the pen's end or its depth, a half of a camera's frames
puts the end over 1.5 px from all of them, or the two cameras put the tip over
1.5 mm apart across (a camera moved on its bracket). Each half is read within
the whole's outline: the holds look at the palette from much the same places,
so a background edge can stand by the end in most of one half's frames and
never reach the whole's median, and on 2026-11-20 that put wrist_2's halves
2.4-11 px apart on a 7RL and a clean clear 3RL whose whole reading stood
within 0.4 px of one pixel over seven runs. On 2026-11-18 the full chain below took 20 min of
arm time after a 3RL swap, to measure a 0.3 mm move.

The full chain is for a type never measured on the arm, a reseated machine, a
moved palette or registration, or a swap's refusal: `calib sweep`, `calib
apply` (`--across-only` when the tube is longer but the needles land where
they did), the station touch and its height, then each wrist camera's `calib
wristcam --adopt`: a gauge file holds the tip in its camera's frame as the TCP
stood when it was measured, and the tracker steers by it. `calib wristcam`
pins its fitted mount to the pen's end as its own frames show it: the fit
alone put the TCP at pixels 3.4 mm apart from run to run, the pen's end stands
within a pixel; and to the depth its depth frames show the pen at, which
`calib gauge` reports against the arm's heights and leaves alone. In
`candidate.json`, `tip_seen_apart_px` is the larger distance from either
half's tip reading to the full set's reading. It is `null` if either half
cannot resolve the tip. For a pen, both halves must read within 1.5 px of
the full set to pin the mount. Adoption also requires measured tip depth.
A refusal keeps the installed gauge and writes the reason in the run report.
Repeat the measurement with an opaque or inked tip. A wide ring uses its
fitted mount as described below. `calib apply
--derive-gauges` moves each gauge's tip as the adopted tip moved, through the
camera's hand-eye in its file, in place of a run per camera; without the flag
`apply` leaves the gauges and says what each would become
(`scripts/lib/gauge_derive.py`; the flag stays off until a derived gauge has
been checked against a measured one on the rig). `tatbot ros cartridge status`
names what to run next. A resource on another tool is fitted and measured the
same way; the page is then touched again. There is no automatic changer and no
wipe.

**The fitted cartridge** lives on the ROS owner, not in git. `tatbot ros
cartridge fit <tool>  [--instance LABEL]` records it in
`~/tatbot-ros/calib/cartridge-<arm>.json`, which deploy never touches. It
starts from the last tip measured with that type there (`carried`), else its
datasheet's nominal tip (`nominal`), and `calib apply` writes a measured tip
into the same record. Every reader on the owner sees the record over
`config/workspace.yaml`'s `tool_id` and tip keys (`tool_spec.read_workspace`,
`scripts/lib/cartridge_fit.py`), and the robot description renders the tool's
URDF block from it at each start. Both verbs restart a running stack with its
own flags, its arms landed first, when the tool or its tip changed (a fresh
cartridge of the fitted type keeps its type's tip, and the stack runs on), and
are refused (exit 6) while a draw, touch or calibration runs. No commit, land or deploy: `config/workspace.yaml` in git
is the seed, copied into the record by the arm's first fit or adoption.

**Rinses.** A dipping cartridge can change ink without a landing: a resource
whose `activation` is `{method: rinse, slot: rinse_cup, ink_id: water}` in the
`tatbot-inks/3` file takes the cartridge from the last ink by a rinse in the
rinse cup. At its `tool_change` the executor dips there once (§6's dip, every
check included) with the tool datasheet's `rinse_dwell_s` (30 s on every needle
cartridge) and the tube's end `rinse_above_ink_m` over the declared water (0:
at it), the machine running so the needles flush the tube. Every rinse then
drains, whatever the cartridge: the machine runs on 10 s with the tube's end
3 mm over the cup's rim (`tatbot_contracts.dip` `RINSE_DRAIN_S`; no datasheet
sets it or turns it off), so the tube empties into the cup. From the cup's
hover the arm goes straight to the next ink's dip when that is the program's
next op, and comes back to the page only after it; on a substrate with a depth
hold it returns to the page first. That first dip holds the datasheet's `rinse_first_dip_dwell_x`
(2 on every needle cartridge) times the ink's `dwell_s`, the activation's
`first_dip_dwell_s`, so the rinsed cartridge takes up its colour (2026-11-02); the dips after it hold the ink's own. An interrupted rinse withdraws and
rinses again; a resumed run whose rinse was left `sent` rinses again.

**The rinse cup** (`tatbot_motion.rinse`) is the one place a rinse goes: a
76 mm cup in its own printed holder beside the palette
(`cad/mini-rinse-palette-v1`, `urdf/rinse.urdf`), the slot `rinse_cup` of
`config/palette.yaml` (`station: rinse`). The compile refuses a rinse into a
palette cap, which holds too little water to stay clear past a few rinses.
- Nothing touches the holder. Each station fix reads its tag (36h11 ID 1,
  `config/fiducials.json` `rinse`) in the same overhead shots as the
  palette's, level on the table and placed by the depth as the palette is,
  and `station.json` carries it as `rinse`.
- A rinse aims at the holder as that fix has it against the palette, moved as
  the station touch moved the palette (`rinse.carried`). The overhead's error
  against the arm, 3-8 mm across and about 5 mm in height on 2026-11-14,
  leaves with the palette's own; what stays is the registration's tilt over
  the few hundred millimetres between them, against a cup 76 mm across.
- The cup is filled to the height of the holder's tag, 27 mm of water, and
  `tatbot ros palette load CUP=water` declares its standard 20 mm
  (`config/palette.yaml` `standard_level_m`; `--level-mm CUP=<mm>` for any
  other fill). The declared level is a lower bound: declare less than the cup holds and the tube's end
  dwells under the surface by the difference, with the floor that much
  further off. That room is what the height above is spent against.
- Nothing checks that the cup is in its holder: it is clear, and the D555's
  depth reads through it to the pocket's floor (2026-11-14). Every cap entry
  requires a fresh palette fix. Entry into the rinse cup also requires a
  fresh holder pose. If the holder tag is unseen or its shots disagree, the
  executor refuses cup entry before sending a goal.
- The tag's turn on its seat is the URDF's (`cad/mini-rinse-palette-v1`
  `design.json` `tag.installed_yaw_deg`): the sticker went on a quarter turn
  from the CAD's image, and the first fixes put the cup a quarter turn about
  the tag from where it stood (2026-11-14). A new sticker is read against an
  overhead frame before it is trusted.
- A fresh holder pose places two collision posts, one up to the cup rim and
  one for the tag deck. When a rinse ends hovering over `rinse_cup` and the
  immediately following palette ink dip sees the holder tag in zero shots,
  it adds both posts where the rinse last placed them in the arm base. These
  posts are obstacles only. A fresh holder pose takes precedence. If holder
  poses disagree, or an ordinary ink dip lacks a holder pose, the ink dip
  can proceed with the palette fix alone. Each draw starts with no saved posts,
  and the next dip consumes them even if its setup fails. Calibration paths
  keep clear of the holder where their fix placed it.
- The fix records how the holder's tag stands from the palette's root, across
  and up (`detail.rinse.gap_mm`, `rise_mm`), and a rinse's event says them.
  The two stand on one table, so between fixes with neither moved they change
  only when the camera or its registration did: a tilt of 1° reads as 4 mm of
  rise over a 230 mm gap. It is a report, read by nothing.

**Palette contents.** `tatbot ros palette load M1=nighthawk_black --level-mm
M1=6` records on the ROS owner that cap M1 holds that ink, 6 mm deep over its
inner floor (`CUP` is the rinse cup) (`none`, `absent` and `unknown` declare an empty cap, no cap,
unknown contents); `tatbot ros palette status` reads it back. Deploy leaves the
owner's `config/palette_load.yaml` alone. Nothing records a volume.

**Aiming: the station touch.** The overhead fix places the palette through the
arm's registration, which has put the probe's ball 3-8 mm from where the arm's
touches find it, against cap bores 7-14 mm across. So a dip aims by the touches:
every `tatbot ros calib run` writes its S1 ball, measured through the tcp it
commands, to `~/tatbot-ros/calib/station-touch-<arm>.json`
(`tatbot_motion.station.StationTouch`); `--station-only` runs S1 alone for
that. The caps follow from the URDF offsets about the touched ball, and the
arm's kinematics and the tcp's length cancel over the 40 mm to a cap. Each
dip's fresh overhead fix supplies the palette's yaw. A ball displacement over
2 mm or a palette rotation over 1° since the touch requires a fresh touch.
Within those limits, a displacement over 1 mm or a rotation over 0.5° adds the
ball's measured XY shift to the touched position (8 shots repeat to 0.1 mm
across). If both fixes place the rinse holder and its XY shift agrees with the
ball's within 1 mm, the session treats the shift as camera motion and omits
that correction. An incompatible tool, a changed joint model or a changed
registration also invalidates the touch. A TCP change of at most 5 mm carries the ball
with it at the touch rotation. The touches cannot measure the ball's top, so
its height is the palette camera's (`calib height`). The sweep reads the station touch before parking
and checks it again before saving the measured height. A replacement touch during the park requires a new measurement.
A re-touch without its own height source inherits the previous
ball Z and its recorded source when the arm, tool, TCP, joint offsets and registration match and the XY displacement
is at most 3 mm. Adoption logs a rejected carry when the identity or displacement check fails and saves the previous
touch beside the new file (`.replaced-<run>`). A dip refuses a touched ball whose height stands
more than 4 mm from the fresh overhead fix's (the fix read it 2.4-2.8 mm over the
camera's), 12 mm for a palette-camera or wrist-gauge height; on 2026-10-15 a re-touch's own height, 5.4 mm low, put the 3RL through
a cap's floor. Selecting `calib height --camera wrist_1` uses that wrist camera's gauge
(`tatbot_calib.gaugecal --ball-height`). Its `measured_with` must match the fitted tool.
The station touch records the selected wrist camera, run, accepted hold count and standard error in `height_source`.
A missing or stale touch fails the run. A valid touch supplies the lateral position and carries
its palette-camera or wrist-gauge height if it has one; otherwise the overhead fix supplies Z.
To measure the ball over the probe body's white top, add the mean of the accepted holds’ arm height
minus gauge reading along the palette normal to the starting ball position, and take the resulting
base-frame Z. The height is stored in the arm base frame after subtracting the vertical displacement
due to the TCP change since the touch. X and Y are preserved. The writer refuses a measured ball Z
more than 12 mm from the overhead fix before saving it.
To fit the gauge, `calib gauge` requires a height measured by the palette camera. The hold heights follow
the palette normal above the probe body's top. The motion floor is 2 mm above that top in base-frame Z.
When a re-touch carries the height forward, the original camera remains its source. In the candidate, `correction_m` is the
mean known height minus gauge reading. The tip moves along its camera ray. Its displacement projected
onto the mean normal (`ray_shift_on_normal_m`) equals that correction less the old `offset_m`, and
the candidate's offset is zero. A fresh fit reads the installed gauge again.

The calibration module's `--from-run` option converts legacy fits that moved the tip along the normal.
New ray fits and gauges marked `rederived` already have that conversion. For older unmarked files,
check the original gauge run's report. Use the conversion only if it describes the normal-shift method.

**The dip** (`tatbot_session.cap`, planned by `tatbot_motion.dip`).
1. The cap from the touched station, its bore and floor from
   `config/palette.yaml`, its ink level from the owner's palette load. The tool
   is its datasheet's body of revolution ending at the loaded TCP.
2. Approach: lift off the page to the standoff, rise until the tool's lowest
   point clears the station's top, cross to over the cap turning to the dip's
   heading on the way (at the safe height, every tick checked; a turn in place
   first took ~2.6 s each way and two more stops, 2026-10-25), and come down its
   axis to `hover_m` over the rim; the return turns back to the page's attitude
   while it crosses alike. The heading is the
   touches' and no other: there the tip's error across the tool's axis
   cancels, and a turn moves the tool off the cap's axis by twice that error
   times the sine of half the turn (the 3RL's tip read ~10 mm off on
   2026-10-08: ~8 mm at 45°). A cap the arm cannot reach at it is refused
   before anything moves; touch the station at a heading that reaches it.
   The dip's event names its heading.
3. Descend the axis to `above_ink_m` over the declared ink or 0.5 mm below
   the rim, whichever is lower. Dwell `dwell_s`, retract to the hover, and
   return to the page standoff it left. A dip that ran its machine in an ink cap lowers that
   cap's declared level by the datasheet's `dip.uptake_ul` over the bore's
   area (40 µl is 0.5 mm of a medium cap), so the next dip comes down to
   where the ink stands; at the lowest level the cartridge can dip at, it
   says the cap wants filling. A dip with a `drain_s` drains between the dwell and the
   retract: the tool's end rises to `drain_above_rim_m` over the rim and holds
   there `drain_s`, so what the needles carry beyond the tube's hold falls
   into the cap. For an ink dip, the resource can override the datasheet's
   `drain_s` (§4.2). The default drain height is 3 mm over the rim.
   A rinse has its own drain. The return is judged once the arm settles there, within
   2 mm and 0.010 rad (`dip.RETURN_M`, `RETURN_RAD`): its quintic stop from
   ~118 mm/s rings joint 4 at ~6.5 Hz for ~0.5 s, and two returns read as
   their goals ended (1.09, then 1.66 mm off) ended a forearm tattoo with the
   arm holding (2026-10-20). One still off is planned again once from where
   the arm stands, and then the dip goes on from there: the next stroke plans
   from the measured joints and comes to its own standoff first. If a phase
   before the return misses its endpoint, the arm withdraws and dips again once with no key. Approach
   and retract must end within the lateral slack and no more than 4 mm below
   hover. Descent and dwell must end within 1 mm of dwell height. Drain must end
   within 1 mm of drain height and within the lateral slack. A second miss, a
   latch or a tick's fault waits for continue or land.
4. The machine runs only for the dwell and the drain after it, and only when the datasheet records
   `needle_reach_mm` and the resource is not in hover mode. The needles'
   strokes pull ink up into the tube (operator, 2026-10-04). A recorded reach
   must reach the ink and stay off the floor. With none the dwell holds with
   the machine off.
5. The planner checks each tick. During execution the session checks the
   measured pose at each goal poll. Both checks include the station parts.
   While crossing, the tool's lowest point must clear the station top by
   10 mm (1 µm tolerance).
   Over or in the active cap, the tool uses the cap bounds below in place of
   the cap's solid collision model.
   At the cap, the tool end must stay at least 0.5 mm above the inner floor.
   During hover, descent and dwell it may go at most 1 mm below dwell height.
   Below hover height those three stages also limit distance off axis to the
   bore radius less the immersed tool radius and `wall_margin_m`. On drain
   rise, drain, retract and cap exit, only the floor bound applies to the tool
   end inside the active cap. A measured fault stops the goal.
   A travel the CLIK cannot track is planned again at half and
   a quarter speed; a phase that cannot be planned at all leaves an
   `unplanned` `dip_phase` row and ends the goal with the arm where the last
   phase left it.
6. After approach and after descent, the session tries to save a wrist D405
   frame as `station/<op>-hover.png` and `station/<op>-dwell.png`,
   respectively. The second capture comes before the dwell starts.

The settings are the tool datasheet's `dip:` block (`tatbot_contracts.dip`),
which the program carries per resource: `above_ink_m`, `dwell_s`, `hover_m`,
`speed_m_s`, `wall_margin_m` and `mm_per_dip`, the latter from
`mm_per_dip_by_ink` once measured for the ink, and `mm_per_dip`, `dwell_s`,
`above_ink_m`, `drain_s` and `drain_above_rim_m` from the resource's own `dip:`
where the inks file sets them (§4.2). Measure `mm_per_dip` on the bench: dip, draw a long line at the working speed until it fades, repeat, and
take a conservative length. A resource binds a dipping tool to its cap with
`slot:`; the 3RL's cone fits the large and medium caps filled to ~70%, not the
small ones until its silhouette is measured.

**The dip scale** (the drawing keys, `tatbot_session.charge`). How much ink one dip
picks up varies from dip to dip, so a long drawing can fade before the
program's next dip. The operator answers from the drawing keys while the arm draws:
- `+` (Fn+E) asks for a dip now. A stroke goal stops where it is (the stop a land
  request makes), records `aborted` at the arc it reached (`numpad dip`),
  lifts along the page normal, and the cap is dipped: the same dip as any
  other, at the station touch's heading, with the in-cap marker and the
  withdrawal on an interruption, under the stroke's op id. The stroke then
  goes on from that arc as a resumed one does, through the hover stop when
  stencil tracking runs. Between strokes the dip comes before the next one; a
  pause or latch makes it after `continue`.
- `+` also shortens the cartridge's line per dip by a step and `-` lengthens
  it: a scale on the datasheet's `mm_per_dip` (0.1 steps, x0.2 to x2.0, from
  x1), never the datasheet's figure. Each press is a `dip_scale` ledger row
  and a `dip` event (`+: liner dips every 180 mm (x0.9); dipping now`); the
  scale belongs to the program resource for the run, and a resume starts each
  at its last one.
- Nothing changes, and a `dip` event says why, without a running draw, for a
  cartridge that takes no dips, or on `+` while a dip runs or
  is already asked. `-` steps whatever runs.
- From the first press for a resource, the executor counts the line drawn
  since its last dip (any dip: the program's, the numpad's, its own) against
  `mm_per_dip` times the scale. A stroke the charge left cannot finish dips
  first, unless the charge is full; a stroke that starts a source path weighs
  the whole path, every section, as the compiler does. A stroke longer than a
  full charge stops where the charge runs out (`charge spent`) and dips there.
  A section the charge dips before (a path longer than the scaled line) is
  not joined pen-down: the section before it lifts at its end as any stroke
  does, and it is not pre-planned across the dip (2026-10-20: dipped from the
  end pen-down, a pre-plan held the dip past 30 s and ended the run, and once
  the lift off the skin could not be planned and ended it, the needle in).
  A compiled replenishing dip the charge still covers is `skipped` with the
  count as its reason; an `initial` one (a new ink) never is.
- So the program's dips are the schedule, and the count moves them only after
  the operator has asked. A numpad dip starts a new charge: the next
  scheduled dip is skipped when the charge still covers the path after it,
  and comes as compiled when it does not. At x1 the count moves no compiled
  dip, since the compiler placed them by the same count (a test checks this
  against `tatbot_ink.schedule`). Before any press a program runs exactly as
  compiled: a bench program draws past `mm_per_dip` on purpose to find where
  a line fades.
- A `+` the goal never answered (it landed or ended first) is dropped, with a
  `dip` event: the resumed goal dips before its first stroke anyway, so the
  ledger's rows never make one again.
- A cartridge that keeps fading early wants its `mm_per_dip_by_ink` measured
  again: the scale serves one run.

**Interruptions.** A safety stop during dwell or drain startup records that
phase as latched. As with an interrupted motion goal, the dip waits for one
decision and withdraws along the cap axis if the tip may be in the cap, then
returns to the page. It retries on `continue` and lands on `land`. Before
the first page-to-cap approach has been planned, the arm is still at its
starting pose, so the decision goes directly to retry or landing. An approach
from another cap retains its return target and withdraws. A switch failure
with healthy arm readings can retry the powered phase after `continue`, and
withdraws before landing on `land`. A safety stop during that switch pause
takes the same recovery path as a stop during dwell. A LAND already accepted
allows the withdrawal to finish. Cancelling the draw stops the withdrawal.
While the tip may be in a cap a marker (`~/.local/state/tatbot/in-cap-<arm>.json`)
refuses landing, since the driver's staged landing would sweep the tool
through the cap's wall. Any draw on that arm checks the marker before page
setup. Restart withdrawal requires the same fresh measurements as entry. If
registration is missing or the fix cannot place the target, the arm receives
no withdrawal goals and the marker stays in place. A measured retract must
bring the fully extended needle group above the rim before the marker clears.
Power off can leave the needles anywhere in their stroke. The check uses the
fitted pen axis, the tube-end radius and the recorded reach (or the machine
stroke when reach is unmeasured). It allows for the 0.3 mm height repeatability
of the eight-shot station fix. Planned departure ticks and measured polls check
the group's height wherever its footprint overlaps a cap or rinse post, including
the first lift of an onward dip. The active bore stays open during axial retract. An interruption
that already left the tool at its verified hover also clears the marker.

A controller error ends withdrawal and keeps the driver holding. While the
marker exists, the CLI refuses to stop the faulted driver for recovery because
the arm can sag into the cap when the driver exits. If the error clears while
the stack is up, `tatbot ros draw <program> --resume <run>` checks the marker
and withdraws first. If the fault persists, lift the tool out by hand and
remove the marker only once the needles are clear, then recover the stack.
Automatic withdrawal with the target out of view remains open for separate review.
A new goal (a resume) dips before its first stroke, since the ink may have
dried meanwhile.

## 7. Calibration: the palette station

The probe measures the fitted tool's tip across its axis: opposed side pairs
on the stylus at upright yaws, the tip's offset turning with the tool while
the ball stands still. Its length, its axis's tilt and the joint offsets are
not measured here: from one ball and upright yaws they trade off with each
other and the tip (2026-10-01: fitted tips 64-81 mm long, joint offsets of
either sign). Touches cancel the tip's length for drawing, but the cameras do
not: the wrist D405 and the overhead place the skin by their own chains, so a
wrong length reads as a page height and a hold offset (2026-10-22: the 3RL's
tip 12.6 mm shorter than installed). The palette camera's sweep measures the
length with its tilts (below).
`config/workspace.yaml` `joint_offsets_rad`, when present, is applied to the
joint origins by the generated description and the wrist observer; nothing
here writes it. On 2026-11-09 the two D405 hand-eye fits on the printed link7 bracket
were reported 4.4–5.6 mm from their nominal URDF positions. `calib wristcam` fits the
selected camera on `tool_mount`. If it sees the pen end in colour, it pins the tip pixel,
using measured depth when available and fitted depth otherwise.

For the session wrist camera, a gauge whose `measured_with` matches the fitted tool
supplies the pen axis and tip in camera coordinates. Overhead reconstructs the mount
from those, the current TCP and the gauge's recorded hand-eye rotation about the pen
(falling back to the URDF rotation for gauges without `mount_from_camera`). A missing or
nonmatching gauge selects the URDF mount.

Merged palette v9 (`cad/merged-palette-v9`, `docs/palette.md`) combines several things on one printed piece:
- seventeen ink caps (three large, four medium, ten small);
- a touch-trigger probe (2 mm ball, upright);
- a Raspberry Pi camera (an OV64A40 64 MP autofocus module on the palette
  Pi's CSI connector) aimed along −x at the ball, 122 mm away; its closest focus is about 12 cm;
- the E-stop, its NC contact wired to the palette Pi's header;
- an AprilTag 36h11 ID 0 (46 mm black square) on a flat seat on the base; its installed
  orientation is recorded by the CAD runtime export (`palette_tag` in
  `urdf/palette.urdf`).

On the demo rig the overhead D555 stands on a 2020 post on the palette's
assembly, so moving one moves both, and the post rises beside the station
where the arm's wrist can meet it (below).

**Probe signal path**
- Merged palette v9's probe is normally open (NPN): on the pull-up it reads
  HIGH at rest and LOW when touched, and a broken wire reads untouched. Its
  output goes, through a 10 kΩ pull-up to 3V3 and a Schottky diode, to the
  palette Pi's GPIO27 (header pin 13). `stack.yaml` `probe.touched` tells the
  relay which level is a touch (`low`; `high` for the earlier normally-closed
  probe), and a frame's state is 1 while touched.
- The probe has its own relay instance on the palette Pi. `tatbot ros
  relay-install --probe` installs `tatbot-probe-relay`, which sends
  `PRB1 <seq> <state> <edge_ns> <now_ns>` to UDP 7641 (`stack.yaml`
  `probe.*`) on the ros node. The e-stop relay and its
  `EST1` stream are untouched.
- Each GPIO edge is requested without kernel debounce and stamped by the
  kernel on CLOCK_MONOTONIC. It is sent as it is read, and the level every
  20 ms.
- `tatbot_hardware` is the only parser, and it accepts only the relay's
  address.
  - It maps relay time to host time by the least-delayed frame of the last
    100.
  - It keeps 1024 ticks of measured joints and interpolates them at the
    stamp of the edge that touched it.
- `tatbot ros up --probe` enables it. Without it the driver has no probe, and
  `GUARD_PROBE` holds at once.

**Machine switch** (§4.4)
- The tattoo machine's power switch has its own relay instance on the palette
  Pi, `tatbot-machine-relay` (`tatbot ros relay-install --machine`), driving
  the header line `stack.yaml` `machine.gpio` HIGH to power the machine. It
  refuses to install until that line is recorded.
- It takes `MCH1 <seq> <on>` on UDP 7642 from the ros node's `lan` only, and
  `EST1` on the Pi's loopback, 7643, where the e-stop relay always sends it
  (`tatbot ros relay-install`), installed or not.
- The line is HIGH only while the newest command asks for it and is at most
  `machine.timeout_s` (0.2 s) old, and the newest `EST1` reads released and is
  at most 0.15 s old. Once the e-stop reads pressed or goes silent, the line
  stays LOW until the machine is asked off: releasing the e-stop never
  restarts it, the session asks again.
- It answers each command with `MCS1 <seq> <on> <powered> <estop>` (e-stop 1
  released, 0 pressed, 2 silent). The session counts the machine running only
  on `powered 1`, which is the line as driven, not the motor's current.
- The relay drives the line LOW before it exits. A Pi that halts with the line
  HIGH is covered only in hardware: an e-stop contact block in series with the
  machine's supply, or a switch that needs a live signal to stay on.

**Machine supply**
- The machine's voltage, which sets its needle rate, comes from a USB bench supply on the palette Pi, behind
  the machine switch: the supply sets what the switch passes on. `tatbot ros supply status|on|set|off|watch`
  reads and sets it from any node. The Pi has no checkout, so the driver
  (`tatbot_machine_supply/tatbot_dp100.py`) is sent down the connection each time.
- No session reads or sets it. The switch reports `powered` from its line, so a supply left off, as it is after
  losing power, leaves the machine dead while a run counts it running. `supply status` before an inked run
  after the supply was unplugged.
- `tatbot ros supply bench [--volts 5,6,7,8] [--dwell 3]` holds each voltage with the machine running in the
  air and reports the mean and peak current and the lowest voltage at each, with every reading in the run's
  `bench.jsonl`. `machine_hold.py` holds the switch from the ros node with the session's own `PiSwitch`, so
  the Pi's e-stop and timeout rules apply unchanged. The stack must be down (exit 6 otherwise): a running
  session sends the switch `off` every period. The supply is left as it was found. A voltage the supply's
  input cannot reach is left out before the machine starts, and said (fed 12 V it gives 11.7).
- The bench reads the supply about 500 times a second and reports the strongest periodic line in the current
  (`ripple`: hertz, amplitude, strength over the spectrum's median). Each stroke loads the motor once, so the
  line is a candidate for the needle's rate, unproven until it is checked against a known rate: the supply's
  own sampling is not published, and a rate above half of it folds down.

**Guarded moves**
- A guarded move uses `PROBE` (trigger edge) or `TIP_LAG` (contact force or tip
  lag). The lag check compares the measured tip with the command from 95 ms
  earlier on the xArm (§8). It trips when the measured tip stays more than
  0.8 mm short of the commanded depth along that tool axis for 0.15 s
  (`stack.yaml` `safety.tip_lag`).
- On the earlier arm, same-tick axial lag swung ±0.35–0.45 mm in air at
  0.5 mm/s. A 0.25 mm threshold held for 0.05 s tripped in air. A separate
  bench run estimated that the rigid pen pressed 1.5–2 mm into the soft mat
  before the 0.8 mm trip.
- When the guard trips, the driver holds the arm. This is a stop, not a
  fault.
- The guard's trip pose is reported through the safety state. Under `PROBE`
  it is the joints at the edge, not at the later tick.
- A probe that is stale, or already triggered when armed, holds without a
  trip (reason 7, `guard_tripped` 0).
- A probe touch (`Touch` `MODE_SINGLE`, `guard` `GUARD_PROBE`) needs
  `prior_distance_m`, the expected contact along the direction.
  - The session arms the guard at rest before the plan: the probe has no
    dynamic false trips.
  - The approach goes up to 30 mm over the start, across, and down, never a
    straight line past the ball. From within the CLIK margin of any revolute
    limit, a joint move over the start comes first.
  - The travel past the expected contact is capped by `motion.yaml` `probe`:
    1.0 mm along the stylus and 2.5 mm across it. A stylus pushed past its
    overtravel (2 mm axial, 4 mm sideways) is damaged. Reaching the cap
    untriggered is a missing trigger, not a fault. Calibration checks the
    original 2.5 mm lateral keep-out route and extends it from that endpoint
    when the configured cap is larger. The executor reads its own cap.
  - The probe's measuring feed is 1 mm/s (3 mm/s for a search pass, `probe.search_m_s`).
    A joint-speed retry can slow the travel and fast approach. It preserves the probe's
    measuring feed cap and refuses the plan if the joint cap still cannot be met.
    After a trip the tool backs out 3 mm the way it came. The probe must then read released and stay so 0.3 s,
    within 2 s and three tries: its switch chatters for up to 0.9 s as a
    3RL's nozzle leaves the stylus (2026-11-02).
- `MODE_MOVE` travels to `start_pose` the same way and holds there (a view of
  the station). Under `PROBE`, a trip on the way is an error.
- `MODE_VIEW` holds there too, by one joint move (`ready.view_move`, the
  configured pen-up joint move to the view's IK), not the way up, across and
  down; the executor refuses one that dips more than 10 mm under its lower
  end. The calibration's palette-tag and tile holds (`calib overhead`, `calib
  wristcam`) take it where `Calibration.view_way` passes that move: no dip,
  `rows_check`, and the tool's envelope off every station part and out of a
  column `probe.clearance_m` about the ball up to that far over its top (the
  height the station's way crosses at). Else they take the station's way.
  Over that way each hold turned the tool about its tip as it rose 30 mm,
  crossed and came down, three starts and stops in 11-23 s with joints 1-4
  sliding at 0.15-0.18 rad/s, and joint 3 rang about 8 mrad at 4.5 Hz
  (2026-10-22, calib overhead cf32 and its flight log). The palette-tag holds
  wanted next are visited nearest first (`reach.nearest_first`, by the largest
  joint's turn), the pool's first that succeed still the ones kept: cf32's 12
  turned the largest joint 7.8 rad between them, nearest first 4.3.
- Probe calibration starts with a fresh fix and a released arm. Guarded
  opposed side searches from the fix centre the stylus without contributing
  to the fit; edge passes bracket the ball's top; opposed pairs on the tool's
  wall measure. Further upright yaws repeat the pairs, the ball placed by the
  fit so far once two yaws are in. Each touch is an existing ROS Touch goal
  with its own run evidence.
- The probe guard protects the stylus and nothing else. A tool that meets the
  station anywhere else is not stopped by it. The calibration keeps clear in
  five ways:
  - it measures the station fresh from its fiducials every run, never from a
    stored pose;
  - it uses the clearance-plane approach;
  - it refuses any route whose tool would meet a part to avoid: the palette
    camera, the e-stop, the tag, the probe's body and collar, the inkcaps and
    the overhead camera's post. The tool is its datasheet profile, never
    inside the ring the side touches measure, up 120 mm from its end. The
    palette's parts are placed about the ball's current estimate, so they
    follow each touch;
  - the floor (operator, 2026-09-29): no goal whose way takes the tool's
    lowest point more than 10 mm under the ball's top is sent. Until S1 has
    touched the top, the top is the fix's and the floor stands 2 mm higher
    for its height. After, the floor stands under the highest top S1's edge
    passes allow: over a laser's ring they stop just short of the ball and
    read it up to a millimetre under its top (2026-09-29). The stylus is all that stands there: the probe's body
    and collar are 23-26 mm under the top. A search pass 11 mm under a stale
    fix's ball met the probe's base the day the floor came in. A ring already
    below the floor can back out along its pass. The planned tool path must
    stay within 0.5 mm of its measured low point or higher. A back-out
    starting at or above the floor must keep the entire path at or above it,
    including when the planner's fresh joint reading puts it back above the floor;
  - it refuses any goal that brings the arm's wrist within 11 mm of the
    overhead camera's post (15 mm until 2026-11-02): the wrist's bodies (each face of the tag cube,
    each wrist D405, links 4 to 7) as spheres, the post as a column 60 mm in
    radius about the camera's footprint (the arm's registration places the
    camera; the D555 cannot see its own post). Both checks run on the way
    the executor plans to the goal (`tatbot_session.ready.station_way`, then
    the planner's travel) and on each touch's leg to its cap; a goal with no
    plan is not sent either. The same check refuses what the executor would:
    a joint move that dips more than 10 mm under its lower end
    (`ready.station_dip`), and a way that folds the arm onto itself (§8).
    On 2026-09-29 a view turned toward the post
    put the tag cube against it.

**The tool.** A calibration touches the station with the arm's fitted
cartridge (`tatbot ros cartridge`), whose tip the stack's tcp is built from. A stated tool (`tatbot --ee-tool`) must be that one. The datasheet
declares the tool's contact model. A tool without one is refused (exit 3)
before anything moves. `tatbot ros calib run` checks it on the ROS owner
before the opening station fix and wake (`tatbot_calib.tool`).

The halo model (`calibration.face_kind: halo`) treats the tool's tip as a
tube's end, a ring around a hole, with the ring's outside where side touches
meet the ball, the hole, the ring's middle for rim touches and the side
touches' height up the wall.
- **3RL needle cartridge:** the probe model uses the rim of the translucent
  nozzle, ~1 mm across (the palette camera, 2026-10-05), as the contact
  reference. The floating needles can graze the ball. Side pairs touch the nozzle
  3 mm up, where it is ~1.5 mm across; the search lines are spaced by that side
  radius, so a thin nozzle cannot pass between them and the ball.
- A side touch trips only after the arm has given about 1.2 mm past first
  contact (`SIDE_GIVE_M`): the trips lie on a circle that much inside the
  tip and the ball, and the touches are planned there.
- Nothing is planned into a hole the ball could enter.

**Station fix.** `tatbot ros station` measures the palette tag through the
arm's adopted registration. Each fix starts with eight D555 captures. If
fewer than four palette poses are usable, it keeps capturing until it has
four or has taken 24 shots. When any shot places the palette by depth, only
depth-placed poses count. The rinse holder's tag is optional. When the same
captures place it, the fix includes the holder's pose (§6, The rinse cup).
If either tag has too few usable placements and the shots include both
methods, its diagnostic reports how many placements each method produced.

- At 1280×720 the recorded D555 palette tag spanned 40–70 px. Across recorded
  palette and rinse series with tags about 23–40 px wide, OpenCV 5.0’s
  `CORNER_REFINE_SUBPIX` left 0–14.3% of detected corner coordinates on whole
  pixels, depending on the series. On two consecutive palette images
  downscaled to a 23 px tag, the largest corner displacement was 1.63 px with
  SUBPIX and 0.045 px with `refine_edges`. The station uses the edge fit and
  holds the palette level on the arm’s table. Across seven captures with a 70
  px tag, `station.level_pose` reduced the RMS scatter of the ball position
  estimated from corners alone from 0.45 mm to 0.22 mm relative to the free
  IPPE solution with the lowest reprojection error.
- The tag's range from its corners follows its apparent size, and that follows
  the light: in a dimmed room the tag imaged 1.5% larger and the corners put
  the palette 10.8 mm higher. When the D555's aligned depth places the tag's
  centre (`station.tag_centre_by_depth`), the shot uses that position and the
  yaw from the corners. Otherwise it keeps the corner-based pose. The depth
  held the tag's height within 0.1 mm from daylight to the dim room, and
  matched the corners' in daylight within 0.4 mm.
- When the raw frame misses the palette tag, the detector tries again on the
  frame stretched to its own gray range. It keeps the raw detections, including
  the rinse tag, and adds any previously unseen IDs. Dim frames gave the
  palette tag in 2 of 10 shots as they came, 7 of 10 stretched. The fix
  averages the usable palette positions and yaws.
- Fixes repeat within 0.1–0.2 mm and 0.04°; `--against` calls a move at 1 mm
  or 0.5° (exit 1). A station the D555 cannot measure (the tag hidden or
  unseen, frames from another camera world than the registration's) exits 3,
  a D555 that does not answer 5. A missing or malformed comparison fix exits 3.
- The fix only has to land inside S1's search; the touches measure the ball.

**Tool tip** (`tatbot ros calib run`, `tatbot_calib.program`)

1. Check the fitted tool's contact model, take the opening station fix, then
   wake the arm at rest (an arm still awake where its last goal left it lands first).
2. The base heading, scored every 7.5° (`reach.choose_heading`), which every
   dip and rinse then takes. A heading qualifies when the arm reaches S1
   upright over the ball from rest with the planner's joint margin and the
   executor plans the way in (step 3) from rest, both with the wrist clear of
   the camera's post and the arm's bodies 10 mm clear of the station's parts:
   all but the tool and its needle, which ride its axis, as near the probe at
   one heading as at another. Of those, the one that dips the most caps and
   the rinse cup clear of the station; then, outside `--station-only`, the
   most S4 yaws reached; then the widest clearance from the post and the
   station, over the ball and on the way in; then the widest joint margin.
   On 2026-11-21 the joint margin came before the clearance, and heading 0
   put the wrist 23 mm from the post where -45° kept 103 mm; and a heading
   whose way from rest drove joint 7 into its guarded limit was taken on its
   pose alone. `--heading-deg` states one instead (`tatbot ros setup
   --heading-deg` passes it to the station touch). When choosing a heading, the
   touch names its clearance and the yaws it cannot reach; it names the caps
   left out either way.
3. The way in: the tool upright 30 mm over the fix's ball, or by way of a
   staging pose when the executor plans no way there from where the arm
   stands.
4. S1: the search, opposed side pairs 4 mm under the fix's ball, or 1 mm
   over a lower side height (`calibration.side_touch_height_m`), where the stylus
   stands for a fix up to 2 mm off in height, from starts the tool's
   envelope clears for any ball within 12 mm. A tube's reach across a pass
   line is a few millimetres, so when no pass meets the stylus, pairs run
   along lines offset across, nearer first. These contacts go to no fit.
   When no touch speaks for this fix, the search starts where the last
   touch met the ball from its own fix (same registration), or, under
   another one, at the touched ball itself, across only (FK holds no
   registration; every setup re-registers), when the fix stands within 6 mm.
   Edge passes over the found centre bracket the ball's top, and the floor
   rises to it; opposed pairs at the tool's side height measure.
5. S4: further upright yaws (default -60, +60, -30, +30, ... about the
   heading) until three have measured: the list's first that measure, those
   still wanted swept from the end of their span nearer the tool's yaw
   (-60, -30, +60 from S1's 0: 180 deg of wrist turns, not the list's 270;
   joints 3 and 4 rang 14-15 mrad on its 20-27 s swings, 2026-10-22). The
   first searches as S1 did; later
   ones start from where the fit of the yaws so far places the ball through
   their own tip, searching only when that meets nothing. A yaw the executor
   will not plan from where the last left the arm, or whose pairs do not
   both trip, is skipped and its contacts dropped.
6. One fit: the tip across its axis, the ball and a side radius per yaw and
   pair axis (each direction's give differs); the tip's length, its axis and
   the joint offsets held. For each yaw left out, the report gives the tip shift and
   the RMS contact error. The error uses distances to the axis predicted by the
   other yaws, centred on each held-out pair axis's own mean. A pair axis needs at
   least two contacts to contribute to that error.

The run records touches and events in `touches.jsonl` and `events.jsonl` under
`~/tatbot-logs/ros-calib/<run>/`. Once S1 succeeds, it writes `station-touch.json`
there and installs the touch for dips at `~/tatbot-ros/calib/station-touch-<arm>.json`.
`--station-only` ends at that point. A completed tip fit also writes
`candidate.json` and `report.md` in the run directory. Applying the tip with
`tatbot ros calib apply --run ID` sets the arm's
`pen_tip_offset_x/y` to the fitted tip, carries `mechanical_contact_x/y` with
it and names the run in the touch-off record, and refuses a candidate from
another tool than the fitted one. The fitted tip is the tip in the tool mount,
not a change to the installed one: applying a run again says it is adopted
already and changes nothing, and an older run applied after a newer one gives
the older run's tip. It writes the ROS owner's fitted-cartridge record
and restarts a running stack (§6, The fitted cartridge): no commit or deploy.
The held-out numbers are for the operator to read, not a gate: posture-dependent
give across touch pairs is not removed by a rigid fit.

**Tool tip, contact-free** (`tatbot ros calib sweep`,
`tatbot_calib.sweep`): the same opening fix and wake, then holds the palette
camera watches. Each sweep hold uses the probe guard. For a shift, turn or
tilt, `MODE_VIEW` is used if the joint move plans, passes the floor and
available collision checks, keeps the tool envelope at least 3 mm from the
ball at every sampled pose, and clears the station parts between samples.
Otherwise the sweep checks the station route and requires 3 mm of ball
clearance at the destination before sending `MODE_MOVE`.
1. The park: the tool parks upright over the ball. The sweep checks each yaw
   from rest against the current arm model, including the planner's joint
   margin through every joint-7 turn and clearance at the park. It tries
   an eligible `--heading-deg` first, then the remaining yaws in order of
   predicted visibility, and takes the first whose approach succeeds. At an
   upright xArm park, joint 7 turns about the tool axis, so every yaw gives
   the same ideal score. Within 0.0000001 of the best remaining score, the
   sweep tries the yaw nearest the requested heading (default 0 deg), by the
   shortest turn around the circle. Equal distances favor the larger yaw.
   The earlier v11 observation (+15 to +45 deg, with the probe run's -60
   seeing a sixth as much) was made with the former arm's joint-6 sweep. The
   camera, not the installed tool, sets its height: the arm first
   sights the tip 26 and 20 mm over the fix's ball top by its own tool, the
   step between the two stills gives the camera's scale at the tip, and the
   tip comes down to 6 mm over the ball's top as the camera measures it. The
   ball patch ties the sightings and park to the first still. Losing the patch
   leaves the tip height unmeasured and stops the sweep. The
   step is the pen's detail in focus found again in the lower still, not the
   two stills' ends: a clear tube's end in focus falls a few tenths of a
   millimetre short of the tube's against a bright backdrop and runs as far
   past it against a dark one, and on 2026-11-20 a white bottle behind the
   lower sighting alone set the scale 12 % low by the ends, where the detail
   read 0.973-0.987 over every run of the day. The
   station and its ball are placed there, in the commanded tool's terms, for
   every way check after it. A tool re-seated in its cradle can stand many
   millimetres off its installed length: on 2026-11-08 the 3RL in R7's cradle
   stood ~7 mm lower than modelled, and a park by the installed tool put it
   1 mm under the ball's top. The lower sighting, which sets the height, must
   find the tip in focus: on 2026-11-09 a park 3.5 mm off the lens's plane
   blurred the tube, the change against the lifted still broke at the
   cartridge's clear grip 13 mm up at both sightings, the step agreed, and the
   arm came down until the probe tripped. The park's still, in focus, must see
   the drop at the step's scale within 10 %, so a lower sighting's end misread
   by a millimetre and a half stops the run before any turn. A sighting that leaves the tip under 6 mm, or
   wants it more than 30 mm down, stops the run.
2. Four 3 mm translations: across the camera's line of sight both ways, up,
   and away along it. They give the camera its scale, orientation and depth.
3. The sighting and height correction can reach different joints from the opening IK. At the
   settled park the sweep checks each turn against the guarded joint-7 range, logs any turn outside
   it and skips that target. Before sending any turn, the kept turns must span at least half the
   nominal turn range on each side of the park; before writing `candidate.json`, the fitted turns
   must span both sides of the park and at least half the nominal total span. Every remaining target is computed by FK from the park joints, varying only joint 7.
   For an installed tip less than 3 mm from its axis, the targets span −60° to
   +60° in 12° steps. At 3 mm or more they span −30° to +30° in 6° steps. The
   planner may move other joints to reach each target. The fit uses the
   measured joints. Turns require at least 2 mm of tip clearance above the ball
   top after the predicted drop from the measured park height.
4. Tilts of -12, -6, +6 and +12 deg about the installed tip, about the
   camera's line of sight: the installed tip stays where the park put it, and
   a working tip off it swings across the camera by the tilt times its offset.
   A turn cannot see the tip along joint 7's axis, which is fixed in the mount
   whatever the park, so only these see its length. Every joint moves a
   little; their offsets enter only through the arm's Jacobian over 12 deg
   (~0.5 mm at the tip for half a degree off). They are sent only when the
   park's still leaves a tip 15 mm off the installed one room to swing down.

At each hold the CLI's node takes a full-resolution still on the palette
camera's node and copies it into the run (the ros node holds no key there).
The tip is what is in focus at the ball's distance, so a lamp, a screen or a
person behind the station drops out (on 2026-10-22 a person moving between the
lifted still and the park's defeated the change against it): the pen ends where
its in-focus width falls under 0.9 of the tool's end across (the datasheet
profile's last radius), the tube's end and not a needle standing out of it. Its
change against the lifted still checks it. Each takes the region entering the
search window's top, which stops where the pen's region breaks and never runs
past its end, so two ends more than 4 mm apart are decided by the metal's
contrast, else the lower is taken: that night the dark tube in a dim room never
stood sharp (the region in focus ended 12 mm up, and the ball's height came out
12 mm low), and the change broke at the 3RL's clear grip on half a daylight
sweep's stills. The change grows from its sure part through the weaker, so a
dark tube in a darker room (its change 20-25 over speckle, later that night)
stays one region down to the needle, where the change alone had broken mid-tube
beside the region in focus and the two agreed 6.6 mm high. A tip taken by its
change is the needle's end, up to 1 mm under the tube's. A patch about the ball's top marks the camera's drift; a sighting whose
ball's top stands more than 0.5 mm from the lifted still's has the pen on the ball or
before it, under a station prior that is off, and stops the run. `calib height`
reads the ball's height at the park at the sightings' scale, and writes nothing (exit 3) for a ball further than 12 mm from the fresh overhead
fix's, the limit every reader of the station touch holds it to. One pinhole fit gives the tip in the tool mount, its length too with
the tilts; without them the length is held at the installed one and
`report.md` gives the factor by which a length error reads across. It also gives
the tip's height over the ball's top at the park, the probe run's reference. The run
writes `holds.jsonl`, `stills/`, `candidate.json` and `report.md` under
`~/tatbot-logs/ros-calib/<run>/`; `calib apply` adopts it as above, and sets
`pen_tip_offset_z` to the measured length, `mechanical_contact_z` carried with
it, when the tilts measured it.

A wide end, a ring around a hole the ball could enter (the removal wand's 18 mm chrome ring), is read by its
silhouette: what is both in focus and changed against the lifted still, closed into one region. Polished metal
shows the room, so no one detail on it is the tool's, and the sightings' step is the silhouettes' own. A person
moving behind the station joins its change and a contrasty edge standing behind it joins what is in focus, but a
backdrop that stands still has not changed and one that moves is not sharp. The still gives the ring's end row
and the middle of its sides across. Its park stands 3.7 mm higher than a tip's, for its rim's drop in a tilt. Seen from under its end plane that row is the
ring's far side, from over it the near one, a ring's radius off the tip in depth; the gap and the fit project the
tip that way (`sweep.seen_end`).

`calib wristcam` keeps a wide end's fitted mount: the end its frames show is the ring's near side, a radius from
the tip, so it is not pinned to it. The gauge file records the ring radius (`end_radius_m`) and the widest
body radius (`body_radius_m`). The first sets the wall band, from 6 mm inside the ring to 3 mm outside it.
The second excludes pale body points from the skin fit. The simulated Micrus aperture has a wider housing.
Its calibration adds `distal_wall_radius_m` from the mesh within 15 mm of the tip. The gauge extends the band
to 3 mm beyond that radius. Each accepted point in this band needs another depth return within 4 mm of a point
8 mm along the tool axis in either direction. This lets both wrists see the pale, tapered side wall.
The curved fit still excludes the skin within 8 mm of the aperture edge. For curved holds on a wide end (including the 9 mm removal wand and wider passive
handpieces), the gauge expands the crop box to enclose the projected tip and centres its support sphere on the
near skin along the tool axis (`max(40 mm, 8 mm + end_radius_m + 10 mm)`), so elevated holds read without pulling
in the mat beneath a raised holder. A missing or nonpositive end radius uses the needle mask and its 8 mm
exclusion radius. The quadric extrapolates across this excluded region. At a 35 mm hold over a synthetic
50 mm radius crest, it reads 0.93 mm high with a 25 mm ring and 2.24 mm high with a 34 mm ring.
At a 10 mm hover, that synthetic crest alone supplies enough depth points in the tilted 25 mm wall
band to mimic a fitted tool. The empty-grip test with zero tool points uses an 18 mm hold.
Unpinned, that gauge's height is the hand-eye's: the wand's read the silicone 3.4 mm
under where the 3RL's pinned gauge had read the same sheet (2026-11-28), and no contact has checked either.

After a tool change no station touch carries, and the overhead's fix stands millimetres off the ball (7.8 mm
across and 6.2 mm over it on 2026-11-27). When an arm's camera measured the last tool's touch, the sweep's
sightings and S1's search start where that tool met the ball; the search verifies it.

**Station, per arm:**
- The ball centre from the solve fixes translation.
- Yaw comes from the palette tag.
- Caps come from the CAD offsets in `urdf/palette.urdf`.
- A measured rim overrides a cap's CAD one (`config/palette_geometry.json`
  `rim_z_m`, none yet).

**Arm registration** (the `world → <arm>/base_link` transform):
- `tatbot ros register ` measures it against the D555
  (`docs/vision.md`). A moved camera invalidates it: moving the palette's
  post on 2026-09-29 moved the D555 with it, and through the old registration
  the station fix moved 46 mm and the page 150 mm. Register again after any
  move of the post.
- The station offers a better check: the palette tag is seen by the fixed
  camera, and the probe ball is touched by the arm. With the CAD offset
  between them, this measures each arm's world error directly.
- `tatbot ros calib overhead  [--adopt]` (`tatbot_calib.overhead`)
  registers it through the wrist D405 instead of the wrist's cube, whose give
  and stickers left the cube's fit tilted ~2 deg: it read the station 8.5 mm
  low against the wrist camera and the measured tool alike (2026-10-22). One
  D555 frame with the arm at rest; the wrist's holds over the palette tag
  (the hand-eye's way-checked views, the tag's pose left free) and its
  straight-down views of the fiducial tile on the holder (its markers' corners
  by bundle adjustment, each read's D405 depth a 1 mm prior), oblique ones
  where no straight-down view is reachable: the xArm's D405 stands 48° off
  the pen, and none was over the forearm tile (2026-11-09). A tile corner
  needs at least 25 of 49 valid depth samples in its D405 patch for a depth
  prior. Aiming from D555 corners needs 13 of 25 depth samples per corner.
  The fit uses the same frame’s marker detections. The wrist camera
  stands where its gauge file measured it (`calib wristcam`, then `calib
  gauge`) when that holds the fitted tool, else where the robot model mounts
  it: on the xArm's printed bracket the two stood 4.4–5.6 mm apart. The
  gauge places the tip in the camera after any height correction. Its recorded
  hand-eye supplies the rotation around the pen axis. Older gauges use the
  model for that rotation. One fit to the
  tag's and the tile's corners in the D555 image and to the wrist's depth on
  the D555's flat patches. The station and holder depth columns report the
  median wrist offset along the patch normals. Positive points toward the D555.
  The solver refits once if it drops any markers beyond twice their kind's
  median miss (2 mm at least). The candidate's pixel-error statistics cover
  the retained corners across both regions. A small tile's few
  shared markers miss alike, and a fixed 2 mm left most of them out.
  Each region is left out and predicted by the other, and one alone misses
  the other by ten millimetres, so both regions are measured. A tile the D555
  cannot read (the 12 mm forearm tile: 0 of the 3 markers its views need)
  has the holder's views aimed at the bridge's page. The holder then rests on
  the wrist's depth there, whatever markers the D555's upsampled reads share,
  and stencild's page: the wrist's tile corners where that page puts them in
  the D555, one rigid observation (its sigma spread over the markers; a
  marker missing by over twice the page's median is the wrist's bad read).
  With no holder targets (neither shared markers nor stencild's page), at least
  three wrist views must match D555 depth at the fitted registration before a
  candidate can be written or adopted.
  Shared targets in both regions also support a fit when the D555 has too few
  depth points to estimate surface normals. When a station touch carries, the ball-gap report uses the
  same base-frame ball that placed the views, including the TCP change and any accepted palette shift.
  If the touch is missing or stale, S0 logs the reason, the overhead fix places the views, and the
  report records `ball_gap_m` as `null`. Refitting
  2026-10-22's silicone-tile run without its markers stood 0.26 deg from the
  full fit and its station ball 0.3 mm from it in height, where the cube's
  stood 1.9 deg and 8.2 mm; the station's depth alone 2.4 deg and 3.6 mm. On
  the forearm tile depth alone stood 0.72-0.82 deg from the silicone tile's
  registration and put the print 7.8 mm from where the wrist found it; with
  stencild's page 0.42 deg and 4.6 mm, the silicone tile's own 1.9 mm. Good
  enough for the station and the page's prior, short of the silicone tile.
  On successful adoption the CLI restarts stencild, the EE tracker and the
  stack on the ROS node, and keeps the registration for deploys. The changed
  registration requires a fresh station touch. Setup performs it as its next
  calibration step.

## 8. Safety behaviour

The driver holds the xArm at the measured pose on a latch and ignores
motion commands until it accepts an unlatch.

| Condition | Response |
|---|---|
| E-stop pressed or heartbeat stale | Hold. Serial uses a 100 ms timeout. UDP uses 150 ms and accepts only advancing frames from the relay's address. |
| Controller collision detection at the model's `collision_sensitivity` (3) | The controller stops and reports C31. The driver latches on controller error. |
| Tracking stall or measured over-velocity | Hold. Stall is over 0.35 rad for 2 s with under 0.05 rad of progress, measured against the command sent 95 ms earlier. All seven joints have a 3.0 rad/s measured velocity limit. |
| Snag guard armed and tip more than 1.5 mm from its delayed command for 0.2 s | Hold with reason 11. |
| First command steps more than 0.05 rad from measured, or arrives before 100 ms of non-zero feedback | Refuse the position command. Activation also refuses if clamping the measured pose would step more than 0.05 rad. |
| Joint and TCP limits | Sent positions are clamped inside the URDF's joint limits. The controller applies its own joint and TCP limits. Joint 7's URDF range is ±108°. |
| Deactivate or controller error | Hold. The SDK session closes after landing verifies within 0.2 rad of the model's rest. The xArm keeps its motors powered at rest. |

Controller error covers C1 (the control-box e-stop), C2 (its e-stop input),
C31 (collision), a missing or out-of-step report stream, silence for 0.2 s,
exiting servo mode, or 25 consecutive refused servo commands. It latches
with reason 8. Land and unlatch are refused while the error stands. The
session uses its guarded retract when the latch permits motion again.

**The tattoo machine** is not the driver's. The e-stop freezes the arm and
never cuts its power, and a machine left running over a frozen arm strikes one
spot: on paper a hole, on skin an injury. So the palette Pi's machine relay
cuts it on the e-stop by itself and keeps it off until it is asked off and on
again, the session turns it off at once on any latch, and 0.2 s without the
session's commands turns it off at the Pi (§4.4, §7).

**The snag guard: a needle snagged, or the work carried.** On 2026-10-08 a
3RL riding a silicone skin pinned over a raised holder went through the skin
into the holder. At the stroke's lift the holder kept the needle: the tip
stood 2.3 mm deeper and 2.1 mm aside of its command, and the next travel
dragged the holder about 20 mm before the e-stop. No guard was armed, and the
tip-lag guard counts only a tip held short of the paper.
- **The state.** The snag guard trips when the 3-D distance between measured
  and commanded tips exceeds `safety.snag.off_m` (1.5 mm) for
  `safety.snag.hold_s` (0.2 s) in `stack.yaml`.
  Both tips come from joint FK. For the commanded tip, the driver interpolates
  its output joint positions at `command_delay_s` before the current tick
  (95 ms on the xArm). The history includes tracked targets, holds and
  landing commands. With zero delay, the driver uses this tick's target.
- **Armed** (`guard_mode` 3) by the session for a riding pen only, from a
  draw's first stroke goal through every lift and travel after it, the lift
  before a landing included. A dip or rinse, a page setup, the driver's landing
  and the goal's end disarm it.
- **A trip** holds the measured pose (reason 11, `guard_tripped`, `trip_q*`),
  never the command, so the arm stops pulling where the needle is. The session
  turns the machine off at the latch and at once withdraws the needle a
  standoff along the pen, under the guard, its latch released as `continue`
  releases one and refused alike (the e-stop, a controller error, a moved arm,
  another tool). Until 2026-10-20 the needle stayed where it stopped, maybe in
  the skin, until someone decided. The stroke then goes on by itself as after
  any `continue` (§8 E-stop release): measured again, down from the trip's arc.
  Its second trip on that stroke sets the page up again first; its third waits
  for `continue` or `land` with the needle out. A trip in a lift or travel
  withdraws the same way and goes on the first time. A withdraw the work still
  holds trips again, and the arm holds there for a person to free the needle
  and decide. `land` first withdraws the needle a standoff along the pen under
  the guard. If the work still holds it, that lift trips, the arm holds and the
  landing is refused until the needle is freed and `tatbot ros decide land` is
  asked again.
- **xArm hovers.** Six rehearsals on 2026-11-25 covered 12 strokes at a nominal
  draw speed of 10 mm/s. Same-tick tip error peaked at 0.97–1.03 mm per stroke in the
  draw phase and 1.54–1.64 mm on the lifts. With the guard disarmed, replay
  of the delayed comparison gave whole-goal peaks of 0.22–0.30 mm per stroke,
  or 0.10–0.13 mm sustained for 0.2 s. Separate 3.5 mm/s rehearsals had
  same-tick lift peaks of 1.55–1.65 mm.
- **Earlier arm.** The threshold came from same-tick comparisons. With velocity
  feedforward, a lag allowance widened the spread. On firmware 1.11, 111
  strokes with lifts and travel (ride and hover, flat and curved pages, five
  cartridges, 38 minutes of armed replay) reached 0.98 mm held for 0.2 s and 1.23 mm held for
  0.1 s. Earlier firmware's lifts reached 1.32 mm held for 0.2 s. In the
  holder incident the tip stayed 2.96 mm off for 0.2 s at the lift's end and
  reached 7.5 mm in travel. Across all 22 recordings, replay tripped only
  once, 0.1 s after that lift ended and 1.4 s before travel.
- **Not caught.** The mid-stroke sag in the holder was 1.1 mm deeper for
  about 0.5 s (1.2 mm off held for 0.2 s). The lift lagged 1.0 mm. Both fell
  within the earlier arm's drawing spread. A 1.1 mm threshold held for 0.3 s
  would have caught the sag, within 0.08 mm of the earlier firmware's lifts.

**Why not xarm_ros2's hardware interface.** UFACTORY's own ros2_control
system (`xarm_controller`'s `UFRobotSystemHardware`, at the commit
`THIRD_PARTY.md` pins for the xArm's description) drives the xArm with none of
the table above, and differs where the table needs it:
- on every activation it clears any error and warning and enables the motors,
  recording nothing, and once a fault clears it switches every controller the
  manager lists back on. Here a coded controller error holds the arm until the
  stack restarts, and the connect before the wake logs the code;
- it exports joint position and velocity only: no effort, and no GPIO to carry
  `SafetyState`;
- it ends the process on a disconnect (`exit(1)` in `read` and `write`). Here a
  silent report stream latches the arm as a controller error and the driver
  stays up to report it;
- it reads no e-stop and checks no stall, speed, first command or snag.

Its description is the xArm's URDF source (`scripts/gen_arm_urdf.py`), and its
activation order (clear, enable, mode, state) is the one `xarm_backend.cpp`
follows at a wake.

**The xArm's effort** comes from `realtime_.torque` on port 30000 (about 250
frames per second). Under motor power the estimated joint torques update live.
The controller's torque observer has per-joint deadbands, so even in free air
a joint torque can step and produce a jump in estimated axial force.
`xarm_report.cpp` also decodes `realtime_.current` from each frame.
`xarm_backend.cpp` discards those motor currents, so neither the exported
joint state nor the flight log contains them.

An armed `GUARD_TIP_LAG` (§4.3) checks the rise in estimated contact force
above baseline first, then delayed axial tip lag. Either trip sets
`LATCH_GUARD_TIP_LAG`. The driver warning identifies which check tripped.
Start each guarded bench touch in free air and keep the tip unloaded during
the baseline window, 1.5 s to just before 1.8 s after arming. Starting in
contact folds the existing load into the baseline. A production draw with
`page.height.gauge: use` and a fitted gauge measures height without a touch.

Exclusive ownership: the driver takes the arm-driver lock
(`/tmp/tatbot-arm-driver.lock`) before connecting, so only one process drives
the arm at a time.

**The arm against itself** (`tatbot_motion.collision`, in the session, not
the driver). Every goal `ArmIO.execute` sends is checked first; a goal refused
here is a failed goal, not a latch.
- **The model.** The arm is placed in the D555's world by its registration.
  Each link is the convex hull of its URDF collision mesh (both wrist D405s
  among them), and the fitted tool is a chain of capsules along its datasheet
  profile in the URDF's `<arm>/tattoo_pen` frame. A fitted touch-off places the
  profile's end at the tube end and sets its axis along the mount-to-tip vector.
  Each capsule’s cylinder spans the full axial distance between
  consecutive profile points at the larger of their two radii. Its hemispheres
  extend beyond both ends. Distances come from pinocchio on coal.
  The xArm's end effector is primitives in `urdf/xarm7.urdf`: its core a cylinder, the dual-D405 bracket
  six boxes along its reach, each camera case its collision mesh, its
  body a box and its cable a cylinder out of the case's connector shroud.
  `scripts/gen_arm_urdf.py` bounds the part of the bracket mesh within each
  slab, including faces at either end of the mesh. The bracket boxes and
  cables have 5 mm of margin each way. The cable's 40 mm reach is estimated.
- **The rule.** The model pairs the arm's own bodies whose joints
  stand more than two apart; links within two joints overlap as hulls about
  the compact wrist in every pose.
  - The wrist tag cube, which the URDF gives no collision, is a box solved
    from its three tags' calibrated frames (72 mm on the xArm). It is paired
    with `link5` and every upstream link back to `base_link`, not the parts
    it rides with.
  - Each pair’s floor is the smaller of 10 mm and its rest gap minus 1 mm.
    At each checked pose the guard takes the smallest gap minus floor across
    all pairs. It refuses the path if the worst sampled value is negative and
    more than 1 mm below the starting pose’s smallest value. In the checkout
    xArm model every self pair stands over 100 mm apart at rest, so each floor
    is the configured `collision.self_m` (10 mm).
  - The whole way is checked, not only its end: a pose wherever a joint has
    moved 10 mrad (7 mm at full reach), and the last one.
  - Nothing re-plans around a refusal. A draw's move waits for `continue`
    (re-planned the same way from the measured joints) or `land`. A Touch
    goal fails with the reason. The calibration checks the same guard.
  - `Guard.self_gap(arm, q)` gives a single pose's clearance from itself, for
    choosing views.
- **The station's parts** (`Scene.parts_clearance`): the dip and the
  calibration keep the arm's bodies off the palette's parts and the overhead
  camera's post (§6, §7).
  - Every goal of a draw also keeps off them, from its first move
    (`Guard.set_station`, the guard's own slot beside the keep-outs and the
    head's obstacles; the same 10 mm and the same rule as the keep-outs).
    These are the e-stop, the tag, the camera and its mount, the probe and
    every cap present, plus the rinse holder when the fix placed it.
  - Each fresh station read replaces them (`cap.read_station`): first the
    read before page setup (`cap.prime_station`), then each dip's. The read
    before page setup places them where the overhead's fix puts the palette.
    A dip puts in its own parts, placed by the touch and with the camera's
    post, which are the ones it checks its ways against. So the guard never
    refuses a dip that the dip's own check passes. A read that falls back to
    the cached fix (the arm hides the tag) keeps the parts that fix placed.
    Each goal, a Draw or a Touch (the session shares one guard between
    them), starts with none (`ArmExecutor.begin_goal`; `ArmExecutor.draw`
    too, for a caller without it), so an earlier goal's palette pose is
    never used. A goal's own parts stay to its end and on the idle arm, so
    a landing after it keeps off them.
  - A goal that dips reads the station where it can be read: the simulator's
    station, or the arm's registration. A goal that does not dip reads it,
    once and with no move, where a palette stands: the simulator's station,
    or `hardware: real` with a registration. That costs one 8-shot overhead
    fix at the start of each rig draw. On the rig this read needs no touch
    (`cap.overhead_fix`): the fix alone places the parts, so an untouched
    station or a pen-only rig is kept off them too, and caps whose
    declarations cannot be read count as present at full height. Each dip
    still reads the touch itself and refuses without it.
  - A sim2 stack with no palette (`ink.supply: precharged`, every
    `triskele-quick` scenario) and mock or fake hardware read nothing and
    keep no station part, as before. A read that fails is a console line
    ("the palette was not measured before page setup (…)"). The goal goes on
    with no station part until a later read places them, and the first dip
    or depth hold refuses as before.
  - The straight move from rest to the joints at which the palette e-stop
    was pressed turns no sweep joint far enough for a tuck (1.15 rad), and
    with no keep-outs loaded the guard passed it. With the station's parts
    it is refused: the wrist's D405 goes 23 mm into the e-stop's envelope
    (`test_draw_station_guard.py`).
- **Keep-outs and obstacles** (`Guard.set_keepouts`, `Guard.set_obstacles`):
  every goal also keeps the arm's moving bodies but its tool 10 mm
  (`obstacle_margin_m`) off each of them.
  - The base is not checked: it is bolted down, so it cannot come nearer to
    any part.
  - Each part is judged on its own. A way is refused when it brings the arm
    under the clearance of a part and nearer to that part than it started
    (1 mm of slack). So a way out of a part is never refused, and starting
    near one part never excuses coming nearer to another.
  - Obstacles are set in the scene's world, as the head dome sets them.
- **The workspace's keep-outs** (on real hardware): a
  `tatbot.sim-scene-obstacles/1` spec, a path in the checkout or an absolute
  one. `config/sim2/rig-scene-obstacles.yaml` is the calibrated rig's: its
  tables, desk, clamps, electronics bay, gantry, camera pole and the overhead
  light's envelope.
  - Which spec (`collision.keepouts_spec`): stack.yaml `keepouts:` when the
    key is there, a path, or `""`, `null`, `false` or `none` for none on any
    hardware. Without the key, the rig's spec on `hardware: real` and none on
    `mock`, `fake` or `sim`. stack.yaml names no `keepouts`, so
    `tatbot ros up --hardware real` keeps the rig's and a sim2 stack, whose
    scene is not the rig's, keeps none.
  - The guard loads them at start (`collision.load_keepouts`) in the arm
    base the spec names, and places them by the arm's registration, so they
    stand where the arm sees them in any world. The log's guard line counts
    them, or says that `keepouts` names none on real hardware.
  - A named spec that does not load, or a `keepouts` value that is neither a
    path nor none, stops the stack.
  - The calibration (`ros calib`) plans with the same guard as a real stack,
    since it drives the rig's arm while the installed stack.yaml says mock.
    `ros register` plans with the same keep-outs: each hold, the tool
    included, stands 15 mm past the guard's 10 mm from every one, as from the
    arm itself. The executor still checks every hold's way, and the sweep
    skips a hold whose way is refused.
  - They are used as measured; the guard's 10 mm is the only margin. The
    spec's own `safety_margin_m` (12–40 mm, `inflate=True`) is not applied.
    On top of 10 mm it refuses the rig's rinse at its −15° touch heading,
    which passes as measured 23 mm from the camera pole's collar (3 mm
    inflated). At +45° the rinse starts and stays 2.3 mm from that collar
    even as measured, under the 10 mm. It passes only because it comes no
    nearer than it starts.
  - The spec names numbers or it does not load: every size, radius and
    height positive and finite, every margin finite and not negative, every
    id its own, every kind a box or a cylinder.
  - Replayed against the stepped rig's recorded commands: the draws' goals
    pass, but for the straight far-branch sweeps that the tuck now replaces.
    The calibrations' moves (the driver's flight log) pass, the nearest 29 mm
    from the electronics shelf. The default register sweep's high holds went
    into the light's envelope, which is conservative there: they stood over
    the fixed page's air and saw no tag. The register sweep that was adopted
    passes, and the default now stands over the keep-outs' table, its
    nearest hold 28 mm from the camera pole.
  - Checked against the rig's 2026-12-05 registration and station fix
    (`test_workspace_keepouts.py`). The recorded run's straight swings from
    the dropped elbow to rest and from rest to its first view are refused:
    the D405 went 44 and 55 mm into the light's envelope. The same swings
    by the tuck pass (Pen-up transits, below). So do every cap's dip at +45°,
    the rinse at −15°, and 20° and 30° pages on a raised rest at both flanks.
  - **Offline bag replay** (`python3 -m tatbot_motion.keepout_replay RUN...`):
    replays recorded `ros-draw` run directories, `goals.jsonl` files, or ROS 2
    MCAP bags in place against `config/sim2/rig-scene-obstacles.yaml` (both as
    measured and inflated, plus optional `--station` palette parts from a
    station fix or touch JSON: a geometric what-if, its table at the
    palette's base height as the dip places it). By default (`--source auto`) it evaluates each
    commanded `/tatbot/goals` trajectory (or `goals.jsonl`) through the same
    `Guard` check `ArmIO.execute` runs live, falling back to decimated
    `/joint_states` (`--source joint_states` or `both`, `--joint-state-stride`),
    and prints per-run minimum clearances by obstacle group and arm body plus
    any guard refusals (`--json`, `--verbose`, `--fail-on-refusal`). Run it
    under `nice -n 19` in place on the arm node rather than copying bags off.
- **Pen-up transits** (`tatbot_session.transit`): the ready move, the move to
  rest that clears the cameras' view, the locate's views and a travel's joint
  fallback go straight when near. They go by the tuck when the guard refuses
  the straight move, when a joint that sweeps the arm about itself (the
  xArm's joints 1, 3 and 5; never the pen's own spin, joint 7) turns 1.8 rad
  or more (another IK branch), or when one turns 1.5 rad or more out of or
  into rest, which parks over the palette.
  - The tuck is three legs: the folding joints to rest's own fold (the arm as
    compact and high as it parks), the roll joints to the goal's, then the
    folding joints to the goal's. Half the rest's fold is tried next. Each
    must pass the guard and keep the pen as high over the page as the
    straight move (a locate view's tuck, half the view's clearance) and
    never go under the page. If none passes, the straight move goes to the
    guard as every goal does. A console line names the tuck taken and why,
    once per move however often it is planned, again after a straight move
    and in each goal.
  - On 2026-12-06 the straight move from rest to a far-branch ready pose
    over the stencil (joint 1 turning 2.2 rad) took the wrist's D405 29 mm
    into the palette e-stop's envelope. It pressed the button. That sweep
    also goes 23 mm into the calibrated `palette_pi_box`, so the keep-outs
    refuse it. By rest's fold it keeps 71 mm from every keep-out and station
    part; the two light sweeps keep 77 and 71 mm (`test_transit.py`).
  - Near moves cost nothing. The rig's near-branch ready poses from rest
    turn those joints 1.26 rad at most.
  - A retracted arm clearing the view without dipping goes to rest raised to
    its tip's height only from the same IK branch. From another branch that
    straight sweep took the D405 56 mm into the overhead light, so the base
    swing at the retracted height clears the view instead.
  - These moves are not transits: the driver's own staged landing, any
    `client.py` move, that single-joint base swing, the station probe's
    guarded move (`station_via`) and the calibration views (`MODE_VIEW`).
- **Not checked:**
  - the separate-process `ArmIO` of `client.py` (inspect, views, rest, lift, jog);
  - the driver's own retract;
  - a stack whose arm has no registration, which it logs at start.

Real time:
- `SCHED_FIFO` and core pinning are set before the SDK drivers are
  constructed, so the SDK's threads inherit them.
- Controller health queries run off the control thread at `controller_query_period_s`. A
  controller error latches the hardware driver.

**E-stop release.** The arm holds while the e-stop is pressed. Released, it
lands at once, lifted off the skin first, with no decision asked
(`session.estop_release: land`, 2026-10-24: the arm returns to its
rest). With `estop_release: decide`, or after a different latch, the session
normally waits for `continue` or `land` (§9). A reported controller error
ends that wait immediately and prevents landing while the error persists.
The session refuses `continue` if the measured pose moved more than 0.05 rad
or 5 mm from the latched pose, or if the fitted tool changed. After
`resume_timeout_s` (default 300 s) with the e-stop released, the session
requests landing automatically. The landing checks in §4.4 still apply.

The pose check compares the joints measured at the latch with the joints
measured now (0.05 rad on any revolute joint, or 5 mm of tip). The tool check
compares the program's `tool.id` with the fitted cartridge read at the
decision. The same rules apply to a JTC goal that failed without a latch,
because the arm then holds under JTC. With nothing waiting, `decide continue`
on a latched arm runs the unlatch protocol, and `decide land` lands. A `land`
during a running goal cancels it, records `aborted` and lands.

Results of each choice:
- **`continue`** unlatches and re-plans the interrupted op from the measured
  pose. A stroke first lifts along the page's normal to the standoff and is
  measured again (the overhead's markers, which may set the page up again,
  then the hover over where it goes on, a pen-down continuation's too), so a
  person who moved while the arm waited is never met by a needle rejoining
  pen-down where it stopped; then it goes down from its arc position. A stroke
  stopped in its last `resume_reapproach_m` is drawn, and lifts too: the
  continuation after it is measured before it goes down. A machine pause's
  `continue` does the same. A dip restarts.
- **`land`** lifts clear of the skin first when needed (unlatching a latched
  arm before that lift while the e-stop is released) and then lands to idle,
  subject to the landing checks in §4.4. The arm then takes no goal until it
  is woken (`client wake`, or the next `tatbot ros draw` or `calib run`; §13
  Continue and land).

## 9. Interfaces

Custom interfaces (`tatbot_interfaces`); everything else is standard:

| Name | Kind | Contents |
|---|---|---|
| `Draw` | action | goal `{program_json, arms[], from_op, run_id}`; feedback `{arm, op_id, index, total, phase, arc_m}`; result `{done, skipped, uncertain, run_id, run_dir, message}` |
| `Touch` | action | goal `{mode: SINGLE\|PAGE\|MOVE\|VIEW, arm, start_pose, direction, max_travel_m, speed_m_s, guard, prior_distance_m}`; result `{tripped, contact_poses, joints, plane, run_dir, message}` |
| `Land` | action | goal `{arms[], clear_of_skin}`; feedback `{arm, text}`; result `{landed[], message}` |
| `Decide` | srv | `{arm, decision: CONTINUE\|LAND\|SKIP\|REDRAW}` → `{accepted, reason}` |
| `Event` | msg | `{stamp, arm, kind, op_id, run_id, text}` |
| `SafetyState` | msg | Per arm: `{estop_source, estop_ok, estop_age_s, probe_triggered, latched, latch_reason, guard_tripped, guard_mode, trip_joints, landing, landed, controller_error, machine_off, machine_powered, machine_reply_age_s, rt_period_max_ms}`. `machine_off` is true for a passive tool too; `machine_powered` is the newest `MCS1` reply's `powered` (false before one), `machine_reply_age_s` its age (−1 with no machine switch or before the first reply) |
| `Page` | msg | `{pattern_id, print_id, identity_verified, pose (world, with covariance), translation_sigma_m, rotation_sigma_rad, source, support_json}` from `tatbot_bridge` |

Standard interfaces:
- `sensor_msgs/JointState`
- tf2
- `control_msgs/FollowJointTrajectory`
- `geometry_msgs/PoseStamped`
- `sensor_msgs/Image`
- `sensor_msgs/CameraInfo`

## 10. What this was ported from

The motion and registration logic retains its existing owners. Artwork paths
come from DBV3; the former generic fill and stroke scheduler are removed:

| Stage | Owner / origin |
|---|---|
| Acquired metric paths | `scripts/lib/drawingbot/` and shared `tatbot_contracts` |
| Corner-cut addressing, time laws and approach/descent/lift | `ros/tatbot_motion/` |
| Damped-least-squares CLIK and its gains | `ros/tatbot_motion/` |
| E-stop reader, real-time setup, flight recorder, landing sequence | `ros/tatbot_hardware/` |

The drawing session it replaced (`sessiond`, `tatbot-fsm`, `reconstructd`, the
Python session layer, `tatbot session`, `tatbot draw` and `tatbot dip`) was
deleted on 2026-09-26. Never revive it from git history. Not carried over
either: the µL ink model, the fixed-camera world, the per-chunk scan/touch
overhead, and six other forward-kinematics copies.

Kept running and bridged in:
- `visiond`, `trackd` and `stencild` on the D555's owner (roles `overhead-depth`, `track`), which track the page
  and the EE fiducials;
- the adopted camera and arm registrations;
- Inkmap and Inkgen, which place and generate source art.

## 11. Depth

| Sensor | Use today | Use here |
|---|---|---|
| D555 (overhead) | Inside `stencild`: lifts the tile print's markers onto the depth under them, giving the page pose and kept marker corners. | The session uses the overhead pose and markers to locate the page and watch for movement, including rise. Marker height can raise the first gauge hold. The wrist gauge or touch establishes the drawing surface. |
| D405 (wrist) | The wrist D405s are this stack's own, on the xArm (no `visiond` unit opens them; the demo viewer sees them only through the session's wrist tap, §13 Graph). A second D405 across the pen (`wrist_2`, turned 180°) is the tap's preview, which the set-up's locate views and gauge holds also read (`page.locate.cameras`). Depth repeats to ~0.1 mm but has a systematic height offset against physical contact, so gauge calibration or touch establishes the surface height. | Not needed for flat paper at M1. Later uses: (a) a page-plane prior in the arm frame, so touches start slow descent 4 mm above the page instead of searching 25 mm, about 8 s per touch instead of up to 50 s; (b) the height for the standoff laser, which should not touch the paper; (c) arm-relative stencil registration (M5); (d) curved-surface scans (M6). |

## 12. Build and run

The `ros` role in `config/nodes.json` names the stack's host (the node that
drives the drawing arm). `tatbot ros <verb>` runs anywhere: its backend
(`scripts/lib/tatbot_cli/tatbot_ros.py`) acts on the `ros` node over ssh inside
`~/tatbot-ros`, or locally on that node. It never uses that node's own git
checkout, so the verbs declare no role and never hop.

**Workspace on the `ros` node** (`tatbot ros deploy` writes it):

```
~/tatbot-ros/
  repo/        rsync of this checkout's tracked ros/ config/ urdf/ scripts/ python/tatbot_contracts/ rust/visiond/config/ AGENTS.md (+ REVISION)
  build/ install/ log/   colcon, --symlink-install
  deps/        FetchContent cache: the xArm C++ SDK (-DFETCHCONTENT_BASE_DIR)
  calib/       arm-registration-<arm>-current.json copied from the calibration conductor
  inbox/       programs sent by `tatbot ros draw`
  env.sh       from tatbot_bringup/scripts/env.sh.in: ROS, install/setup.bash, TATBOT_REPO, rmw_zenoh
  stack.env    TATBOT_ROS_ARGS=hardware:=... estop_source:=... and TATBOT_ROS_EFFECTIVE (the merged
               hardware/estop/page, plus pattern and surface when supplied to up, shown by `tatbot ros status`), written by `tatbot ros up`
  runtime.json the running tatbot_session's runtime identity, written at its start (the launch's
               `runtime_record`); `tatbot ros evidence` reads it
  .build-pending  packages synced but not yet built (deploy writes it right after rsync)
  rerun-sdk/   the Rerun bridge's own rerun-sdk 0.36.0 and pyarrow 25.0.1 (`pip --target --no-deps`), on its
               PYTHONPATH alone: rerun-sdk asks for numpy 2, and the stack's typesupport and scipy need the apt
               numpy 1.26
  opencv/      the stack's OpenCV, the fleet pin 5.0.0 (`pip --target --no-deps`: its wheel asks for numpy 2 and
               runs on the apt 1.26), first on env.sh's PYTHONPATH so every stack process decodes markers with it
               and not the distribution's 4.6; runtime.json states the version that is loaded
```

```bash
source /opt/ros/jazzy/setup.bash
cd ~/tatbot-ros
colcon build --base-paths repo/ros --build-base build --install-base install --symlink-install \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DFETCHCONTENT_BASE_DIR=$HOME/tatbot-ros/deps
export PYTHONPATH=$HOME/tatbot-ros/repo/python/tatbot_contracts/src:$PYTHONPATH   # env.sh's, for the tests
colcon test --base-paths repo/ros --build-base build --install-base install && colcon test-result --verbose
python3 -m pytest -q repo/ros/tatbot_estop_relay/test repo/ros/tatbot_keys_relay/test \
  repo/ros/tatbot_machine_supply/test                                                # COLCON_IGNOREd, stdlib
```

Packages find repo files through `TATBOT_REPO` (`~/tatbot-ros/repo`; in a
checkout, the checkout). Nothing reads a development checkout by its path.

Run tests without `env.sh`: they need ROS, the install under test and
`tatbot_contracts` on `PYTHONPATH`, as above. `env.sh` points `ROS_DOMAIN_ID`
and zenoh at the live graph, and it sources the deployed install, so a test
from another checkout would start the deployed nodes instead of its own build.
The harnesses give every stack they start its own `rmw_zenohd` on a free port
and a random domain, and keep its logs and the session's runtime record in
their tmp dir, never `~/tatbot-ros/runtime.json`.

**Deploy** (`tatbot ros deploy`, from a worktree's `scripts/tatbot`):
1. `rsync` mirrors exactly the tracked files under `ros/ config/ urdf/ scripts/
   python/tatbot_contracts/ rust/visiond/config/` and `AGENTS.md` (working-tree
   content; `DEPLOY_DIRS` in `tatbot_ros.py`) into `repo/`, deleting anything else
   there. `AGENTS.md` is the marker by which `tatbot_runlog` finds
   `config/runlog.json`, so runs on the node land in `~/tatbot-logs`. It compares
   content, not times (`--checksum --no-times`): a file is sent only when it
   changed, and lands with the transfer's time, newer than any build of the file
   it replaces, so the build cannot skip it.
2. It copies `arm-registration-*-current.json` from this node's
   `~/tatbot-logs/vision/` (the calibration conductor's) into `calib/`.
3. It writes `repo/REVISION` (sha, `dirty=0|1`) and renders `env.sh`.
4. In `~/tatbot-ros` (not a lane), it installs the Rerun bridge's SDK into
   `rerun-sdk/` unless the pinned versions already import from there. Offline,
   it warns and goes on; the stack then runs without the bridge.
5. It builds only what changed: every package on the first build or with
   `--clean`, else the packages whose files `rsync` changed plus those above
   them (`colcon build --packages-above`), and nothing when no `ros/` file
   changed. The changed packages go into `.build-pending` right after `rsync`,
   and only a successful build clears it, so a `--no-build`, a failed or an
   interrupted deploy is built by the next one. Python is `--symlink-install`ed. Measured end to end
   from the operator node into an empty `~/tatbot-ros`: 56 s for the first deploy
   (SDK fetch and the nine packages, 50 s of colcon), 1.7 s for a one-file
   Python change, 0.8 s when nothing under `ros/` changed. Before a build
   that includes `tatbot_interfaces`, or a clean one, it lands and stops a
   running stack (as `down`) while the old install can still hear it: a new
   message type is a new type hash, which the running stack does not answer
   (§8).
6. `--units` renders and installs the two units with sudo and enables the
   router. It also installs `config/udev/99-tatbot-estop.rules`, which
   `--estop serial` needs for `/dev/tatbot-estop`.

A parallel workspace on the same node (a lane, the integration run) sets the
environment: `TATBOT_ROS_ROOT=~/tatbot-ros-lanes/<task>`, `TATBOT_ROS_DOMAIN`
and `TATBOT_ROS_PORT` (defaults `~/tatbot-ros`, 0, 7450). Every verb acts on
that root. The installed units run `~/tatbot-ros` only; for any other root,
`up` starts transient units named after its directory,
`tatbot-ros-lane-<dir>-router.service` and `tatbot-ros-lane-<dir>.service`
(`sudo systemd-run`, the same limits and kill signal as the installed units, that
root's `env.sh` and `stack.env`), and `down` and `status` act on those.
`deploy`, `up`, `down` and `relay-install` write a `ros-cli` run log on the node
that ran them; `tatbot ros logs --workflow ros-cli` reads them there.

**Units** (system units running as the login user, installed by
`tatbot ros deploy --units` with sudo from `tatbot_bringup/systemd/*.in`):
- `tatbot-ros-router.service`: `rmw_zenohd` listening on `tcp/127.0.0.1:7450`.
- `tatbot-ros.service`: `ros2 launch tatbot_bringup stack.launch.py $TATBOT_ROS_ARGS`,
  `LimitRTPRIO=95`, `LimitMEMLOCK=infinity`, `KillSignal=SIGINT`; requires the router.

**Graph isolation.** `ROS_DOMAIN_ID` 0 and router port 7450 in production.
Sessions connect with `ZENOH_CONFIG_OVERRIDE='connect/endpoints=["tcp/127.0.0.1:<port>"];scouting/multicast/enabled=false'`;
the router gets `listen/endpoints=[...]` (same multicast setting) instead. The
explicit endpoint and multicast off keep the graph on 127.0.0.1. The tatbot zenoh bus (7447 on
the bus router) is a different network: `tatbot_bridge` reads stencild's page poses from it,
`tatbot_session`'s wrist tap publishes the wrist D405's frames on it (and a blind set-up's search
queries the D555 owner's capture from it), and `tatbot_rerun` reads them (§13 Graph). A
parallel graph on the same host (a lane, the integration run) takes its own
domain and port, e.g. 51/7451, 52/7452, 55/7455, 60/7460, and its own
workspace `~/tatbot-ros-lanes/<task>/` with the same layout. Stop what you
started by PID: `ros2 run` and `ros2 launch` wrap the real process, so killing
the wrapper's `$!` can leave the node running. Signal the process group or run
the binary directly. Never use `pkill -f`, which matches your own shell.

**Checks.** `scripts/check ros-budget` (fast tier): ≤8 interfaces, ≤3 launch
files. `scripts/check ros` builds in
`~/.cache/tatbot-check-ros/<checkout hash>/` and runs the Python units and
hardware gtests described under Developer tests below. `scripts/check --full ros`
adds slow tests and whole-stack bringup launches. Missing Jazzy is a named SKIP.

## 13. Names

Every cross-package name. `tatbot_description/names.py` holds them in code;
`tatbot_hardware/include/tatbot_hardware/names.hpp` mirrors the GPIO part and
a test keeps the two equal.

### Packages and executables

| Package | Build | Executables / entry points |
|---|---|---|
| `tatbot_interfaces` | ament_cmake, rosidl | the 7 interfaces of §9 |
| `tatbot_hardware` | ament_cmake, C++ | plugin `tatbot_hardware/TatbotArm` (`hardware_interface::SystemInterface`) |
| `tatbot_description` | ament_cmake + Python | `tatbot_description.robot_description()`, `tatbot_description.names` |
| `tatbot_bringup` | ament_cmake | `launch/stack.launch.py`, `config/{stack,controllers}.yaml`, `systemd/*.in`, shared CLI driver in `scripts/lib/tatbot_cli/tatbot_ros.py` |
| `tatbot_ink` | ament_python, no ROS | `python -m tatbot_ink compile …` |
| `tatbot_motion` | ament_python, no ROS | `config/motion.yaml`; `import tatbot_motion` (planners, §13 Python APIs) |
| `tatbot_session` | ament_python, rclpy | `session` (node `tatbot_session`), `client`, `gauge`, `keypad` (node `tatbot_keypad`) |
| `tatbot_calib` | ament_python, rclpy | `station`, `calib`, `register`, `sweep`, `chain`, `wristcam`, `gaugecal`, `overhead`, `swap` |
| `tatbot_bridge` | ament_python, rclpy + zenoh | `bridge` (node `tatbot_bridge`), `page_watch`, `arm_state` (node `tatbot_arm_state`) |
| `tatbot_rerun` | ament_python, rclpy | `rerun_bridge` (node `tatbot_rerun`) |
| `tatbot_estop_relay` | `COLCON_IGNORE`, stdlib | `tatbot_estop_relay.py`, `tatbot-estop-relay.service.in` |
| `tatbot_keys_relay` | `COLCON_IGNORE`, stdlib | `tatbot_keys_relay.py`, `tatbot-keys-relay.service.in` |
| `tatbot_machine_supply` | `COLCON_IGNORE`, stdlib | `tatbot_dp100.py`: a USB bench supply for the tattoo machine; `machine_hold.py`: the machine switch held on for a bench. `tatbot ros supply` runs both; no session drives the supply yet |

Test file basenames are unique across `ros/`.

### Frames and joints

- `world`: the root of the description. `<arm>/world_joint` (fixed) places
  `<arm>/base_link` from `stack.yaml registration.<arm>`
  (`world_from_arm_base`); without one, at the nominal mount of its model's URDF,
  which the launch refuses for a real arm on the stencil page (see Launch).
- Arm subtree: every link and joint below `<arm>/base_link` in its model's URDF
  (`urdf/xarm7.urdf`),
  meshes as `file://<repo>/urdf/meshes/…`.
- `<arm>/tcp`: fixed joint `<arm>/tcp_joint` from `workspace.yaml` `<arm>.tip_frame`
  (`<arm>/tool_mount`) at `pen_tip_offset_{x,y,z}`, identity rotation. Its +z points
  along the tool toward the paper, so drawing holds tcp z = −page z.
- `page/<pattern_id>`: §3. `tatbot_bridge.page.TARGET_FROM_PAGE = diag(1, −1, −1, 1)`:
  `world_from_page = world_from_target · TARGET_FROM_PAGE`. With `page.source: fixed`, the
  pattern id is `fixed_<arm>` and the parent is `<arm>/base_link`.
- Controlled joints, in controller order, are the arm's model's:
  `config/arms.json` names each physical arm's model, and
  `config/arm-models/<model>.yaml` lists its joints, each one's kind and role,
  its rest pose, the joints kinematic calibration may offset, and the
  controller's command-to-measurement delay. `scripts/lib/arm_model.py`
  reads it (stdlib, as `tool_spec` reads the tool datasheets), and the stack
  reaches it as `tatbot_description.arm_model`. Code takes which joint is which
  from the model (the revolute chain and wrist joints),
  never from a joint's number; `scripts/check ros-budget` refuses a joint index
  by number outside the tests, and a line indexing anything else says
  `arm-model: not joints`.
- `xarm/joint1` through `xarm/joint7` are the seven revolute joints in
  controller order. Positions are in radians and velocities in radians per second.

### ros2_control

One `<ros2_control name="<arm>_arm" type="system">` per arm, rendered by
`tatbot_description/urdf/ros2_control.xacro`:
- `hardware:=mock`: `mock_components/GenericSystem`, GPIO initial values
  `estop_ok` 1 and the rest 0; the joints start at the model’s rest pose.
- `hardware:=fake`: `tatbot_hardware/TatbotArm`, `sdk=fake`: the built-in fake
  SDK with every interlock live and no network or driver lock.
- `hardware:=real`: `tatbot_hardware/TatbotArm`, `sdk=real`, through
  UFACTORY's xArm C++ SDK. The driver holds the exclusive arm-driver lock.
- `hardware:=sim`: `tatbot_hardware/TatbotArm`, `sdk=sim`: a simulator server
  (`stack.yaml sim.endpoint`) owns the arm and the time.

Joints: command `position`, `velocity`; state `position`, `velocity`, `effort`.
With `sdk=real`, effort comes from the xArm report. The adapter receives the
controller address and fitted payload, the model's joint names, rest pose,
command delay and collision sensitivity, and the flattened safety parameters
from `stack.yaml`, plus `flight_path` (the `ros-stack` run directory). `fake` alone gets `fake_page_z`
after them when `stack.yaml fake.page` is set: `page.fixed.<arm>`'s base-frame z, so
`tatbot ros up --hardware fake --page fixed` touches and draws on a simulated paper plane the fake tip
cannot pass, and an offline `Touch` trips its guard; `sim` alone gets `sim_endpoint`,
`sim_keepalive_s` and `sim_reply_timeout_s` (`stack.yaml sim.*`). `estop_timeout_s` is
`udp_timeout_s` for `udp` and `serial_timeout_s` otherwise. `real` without an
address in the profile is an error at launch. The e-stop reader and the driver lock are process-wide,
shared by every arm instance. SDK drivers are constructed on a thread that
first applied `SCHED_FIFO` and the CPU pin (`runtime::apply_realtime`). The
error getter runs every `controller_query_period_s` (1 s) off the control thread. The tip-lag
guard gets FK from the URDF in `HardwareInfo::original_xml` (KDL,
`base_frame` → `tcp_frame`): the tip and the tcp +z axis, along which it
measures the lag.

**Inside `tatbot_hardware`** (about 4,500 lines):
- `core.{hpp,cpp}`: `ArmCore`, every §8 interlock for one arm, one tick at a
  time, with no ROS, SDK or clock. The adapter feeds it measured feedback, the
  JTC commands, the GPIO commands and the e-stop status, and sends what it
  returns. Landing follows a minimum-jerk joint trajectory to the model’s
  rest pose and verifies the measured joints before closing the session.
- `tatbot_arm.{hpp,cpp}`: the ros2_control adapter (lifecycle, parameters,
  interface export in the URDF's joint order, the aux thread for TCP
  getters and the post-landing close, the flight log).
- `xarm_backend.cpp`, `xarm_report.{hpp,cpp}`: `sdk=real` on an xArm, through
  UFACTORY's xArm-CPLUS-SDK in servo mode, its state from our own parser of the
  controller's report streams.
- `sim_backend.cpp`: `sdk=sim`, stepped in lockstep with the simulator server.
- `fake_backend.cpp`: `sdk=fake`. First-order tracking (τ 20 ms) of the
  position target plus the velocity feed-forward, one 2.5 ms step per command.
  An arm model's `fake_plant` (`fake_delay_s`, `fake_lag_s`) makes each command
  answer that much later through that lag instead: the xArm's 83 ms and 7 ms.
  The hardware parameter `fake_page_z` (base-frame z, `sdk=fake` only) adds a
  page the tip cannot pass, so a touch trips the tip-lag guard. Tests also
  inject controller errors, measured velocity and a frozen arm.
- `estop.{hpp,cpp}`: the one EST1 parser and reader (below).
- `runtime.{hpp,cpp}`: `realtime::apply`, the driver lock (`DriverLease`
  exclusive mode: `O_NOFOLLOW`, owned regular file, `flock(LOCK_EX|LOCK_NB)`,
  never unlinked; `driver busy` fails configure), and the flight recorder.

Behaviour the table in §8 leaves open:
- Hold commands the held pose with zero velocity. Deactivate, error, cleanup and shutdown send that hold once
  more and never idle. While the hardware is inactive, ros2_control calls
  neither read nor write, so the controller keeps that one target and the
  e-stop is not evaluated until re-activation.
- The SDK session closes after a verified landing. The control loop keeps
  the last measured position until a wake reconnects. Shutdown before a
  verified landing leaves the driver holding its last commanded pose until
  the process exits.
- The restarted stack withdraws a tool near the camera's page
  `approach.withdraw_m` (30 mm) along its axis before landing. `tatbot ros down`
  and `tatbot ros up` land the running xArm first, unless `--hold` was given.
  A failed landing leaves the stack up. A stack with no SafetyState and a
  held or unreadable real driver lock refuses restart unless `--hold` was given.
  The in-cap marker refuses `--hold` while the pen may be inside a cap.
- Deploy lands before rebuilding the interfaces or doing a clean build.
  It refuses while a draw, touch or calibration runs.
- Configure waits up to 1 s for a non-zero measurement (the SDK reports an
  all-zero pose until its daemon has robot output) and fails without one. It
  then keeps reading for `feedback_warmup_s`, so the command interfaces that
  activate seeds with the measured pose pass the first-command check at once.
  Activation first checks that clamping the measured pose stays within the existing
  joint step limit. An encoder counted a turn outside its limits is refused
  before position mode or a hold command; power-off manual repositioning is required.
  The first command counts only after `feedback_warmup_s` of non-zero feedback.
- A deactivate → activate cycle keeps a latch from before the deactivate (any
  reason but the deactivate hold's own 9) and holds the measured pose until a
  Decide; a latch that is only the deactivate hold clears on activate.
  Re-activating while a JTC goal is still running (the controller stays active
  and keeps advancing) holds with reason 10 until a Decide.
- An unlatch request while the e-stop is not released, or while the controller
  reports an error, is acked and stays latched with that reason (1, 2 or 8). A
  refused unlatch overwrites `latch_reason` (1, 2, 8 or 10) on purpose, so the
  session reads why the Decide failed; the first reason stays in the driver's
  log line, the session's `latched` Event and the flight log.
- E-stop, controller error, over-velocity and stall remain active during landing.
- A landing that has not verified within `landing_budget_s` holds with reason 4.
  A land request while the e-stop is not released, while the controller reports
  an error is acknowledged and refused. `landing` stays 0 and the driver logs the reason.
- A controller error latches until the aux thread reads the controller healthy
  again; an SDK exception on the control thread is sticky until the stack
  restarts (the SDK expects its process to end after one). A controller fault
  latches reason 8 and Land is refused while it lasts, so the session ends a
  run's latched wait at once instead of after `resume_timeout_s`. `tatbot ros
  up` restarts the stack (its configure clears the error with
  `clear_error=true` and holds the arm where it lies) and then lands each arm
  that reported the error, the session withdrawing the pen first. A `tatbot
  ros draw` that fails with its arm reporting the error does the same by
  itself: on 2026-10-06 the controller closed its connection 49 s into a
  stroke and the 3RL's needles stayed in a half-skin until the operator came.
  An in-cap marker refuses either restart before the driver is stopped (§6,
  palette interruptions). The firmware idles on a lost connection, so the arm
  can already have sagged if its connection dropped.
- `release()` waits 0.5 s for the aux thread. One stuck in a blocking
  TCP call (the controller gone from the network) is detached and keeps the SDK
  session, so a stop never waits for systemd's SIGKILL; activate refuses after
  0.5 s on the same stuck call.
- Every sent position is clamped 0.1 mm/mrad inside the URDF limits.

**Flight log.** `<flight_path>/<arm>-flight.bin`: one ASCII header line
`tatbot-flight 2 <arm> realtime0=<Unix s at t 0> <record bytes>`, then one packed little-endian record
per write(): `t` (float64, s, steady clock; add `realtime0` for Unix time), then float32 ×7 each of `q`, `qd`,
`effort`, the incoming command `cmd_q`, the sent `sent_q` and `sent_qd` (NaN
when nothing was sent), the controller's `compensation` effort (its gravity and friction model) and
`rotor_temp`, then uint32 `controller_id` and uint64 `controller_us` (the SDK output header: an id counting up
since configure and the controller's µs clock, so a gap shows a lost exchange), float32 `estop_age_s`,
`rt_period_max_ms`, then uint8
`estop_ok`, `latched`, `latch_reason`, `phase` (0 inactive, 1 running, 2
latched, 3 retracting, 4 landing, 5 landed): 256 bytes (version 1, before 2026-10-14, stopped after
`sent_qd`, had no `realtime0` and was 188). `numpy.fromfile` with
the matching dtype after skipping the header reads it; a slow disk drops whole
records, never a tick. `tatbot_bringup/scripts/flight_summary.py RUN_DIR [--since S --until S]`
prints the bench M0 numbers from it as one JSON line: the longest period and
its jitter over 2.5 ms, each latch (reason, e-stop state and age, speed before,
time until still), the signed tip
lag along the commanded tool axis while moving, and `tracking`: the measured tip against the sent one while
the command draws (along the path, across it, along the tool axis), per-joint errors in encoder counts (an arm
joint reports 2π/16471 rad, ~0.15 mm at the tip) and how much they grow after a joint reverses.

Each connect appends the controller settings that the xArm SDK reports to
`<flight_path>/<arm>-controller.jsonl`.

GPIO `<arm>_safety`, all doubles:

| State interface | Meaning |
|---|---|
| `estop_source` | 0 none, 1 serial, 2 udp |
| `estop_ok` | 1 released and fresh (always 1 for none) |
| `estop_age_s` | age of the last valid frame; −1 for none or before the first |
| `probe_triggered` | 0/1: the probe's latest frame reads triggered (or a broken wire) |
| `latched` | 1 holding the latched pose, ignoring commands |
| `latch_reason` | 0 none, 1 estop, 2 estop_stale, 4 stall, 5 over_velocity, 6 guard_tip_lag, 7 guard_probe, 8 controller_error, 9 deactivated, 10 step_refused, 11 guard_snag |
| `guard_mode` | armed guard: 0 none, 1 tip_lag, 2 probe, 3 snag |
| `guard_tripped` | 0/1 until the next accepted unlatch |
| `trip_q0`…`trip_q6` | measured joints at the trip (rad); NaN before any |
| `unlatch_ack`, `land_ack` | the last request id the driver processed |
| `landing`, `landed` | the landing sequence runs; verified landed and idle |
| `controller_error` | 0/1 |
| `rt_period_max_ms` | longest read-to-read period over the last second |

| Command interface | Meaning |
|---|---|
| `guard_mode` | level: 0 none, 1 tip_lag, 2 probe, 3 snag |
| `unlatch` | request id: a finite value different from the last one seen is one request |
| `land` | request id, the same rule |

Controllers (`tatbot_bringup/config/controllers.yaml`, controller_manager
`update_rate: 400`). The file is arm-neutral: the launch renders its `per_arm`
controllers for each driven arm (`tatbot_description.controllers`), the joints
from the arm's model and the GPIO interfaces from `names`, and hands
controller_manager the rendered file, which the `ros-stack` run keeps:
- `joint_state_broadcaster` publishes `/joint_states`.
- `<arm>_arm_controller` is `joint_trajectory_controller/JointTrajectoryController`
  with position and velocity commands, position and velocity state, splines, and
  `set_last_command_interface_value_as_state_on_activation: true`. On activate
  and on unlatch the driver sets its command interfaces to the measured pose.
  Its action is `/<arm>_arm_controller/follow_joint_trajectory`.
- `<arm>_safety_controller` is `gpio_controllers/GpioCommandController`,
  present in Jazzy 4.42, at 100 Hz. It takes `control_msgs/msg/DynamicInterfaceGroupValues`
  on `/<arm>_safety_controller/commands` and publishes the same type on
  `/<arm>_safety_controller/gpio_states`.

JTC tolerances are all 0, which Jazzy reads as unchecked (its defaults are
`stopped_velocity_tolerance` 0.01 and everything else 0): JTC never aborts or
fails a goal on tracking, because the driver's stall guard is the tracking
interlock and the arm lags about 70 ms (§1). A goal succeeds when its time
ends. `enforce_command_limits` stays at its default, false; the arm
controller enforces its own limits.

On `mock_components/GenericSystem` with this `controllers.yaml`, all three
controllers load and activate with the slash joint names, `/joint_states`
arrives near 400 Hz, `gpio_states` carries the 21 state interfaces in order
with `estop_ok` 1, and a two-point JTC goal succeeds and leaves the arm
unlatched. `tatbot_bringup/scripts/mock_check.py` checks this on the whole
launch (below).

`tatbot_session` republishes the GPIO states as `SafetyState` on `/tatbot/safety`,
one message per arm, at 20 Hz and on change.

### E-stop

- Frames: `EST1 <seq> <state>\n`, where state 1 means released and 0 pressed, at
  100 Hz. The state is debounced over 3 frames.
- `serial`: the stack stops when the last valid frame is older than 0.10 s.
- `udp`: the driver binds `0.0.0.0:7640`. A datagram is exactly one frame from
  `estop_relay_addr` (IP match). A frame counts only if its seq is greater than
  the last one accepted, so a reordered or replayed frame is dropped. The stack
  stops past 0.15 s. After a stale stop the sequence re-seeds, so a restarted
  relay recovers after 3 frames, and the arm stays latched until a Decide.
- `none`: `estop_ok` is always 1.
- The relay sends one frame per datagram to `<ros node lan>:7640`. The source
  is `stack.yaml` `estop.source`, `udp` (the relay address comes from the
  `estop-relay` node's `lan` in `config/nodes.json`, or `--relay-addr`), or
  `tatbot ros up --estop serial|none`. Mock hardware reads no e-stop; a fake
  or real stack beside a running one needs `--estop none` or its own port.
- Garbage, malformed or merged lines and datagrams over 128 bytes are ignored;
  the status is judged by the age of the last valid frame at every tick, never
  by a latched flag. The serial source reopens the device every 0.5 s.
- **Relay** (`tatbot_estop_relay/`, on the `estop-relay` node): stdlib Python,
  `tatbot_estop_relay.py (--gpio NAME | --device PATH) --dest HOST:PORT [--bind ADDR]`.
  - `--gpio GPIO17` is the palette: the button's NC contact between GPIO17
    (header pin 11) and GND (pin 9). The relay holds the line with its pull-up
    through the kernel's GPIO character device and sends the raw level at
    100 Hz with its own sequence number: LOW (closed) is released, HIGH
    (pressed or a broken wire) a stop. A failed line is silence and is
    reopened every 0.5 s.
  - `--device` is a Pico running `firmware/estop_pico/`: the relay forwards
    every line unchanged, since the Pico already numbers its frames.
  - `--bind` fixes the source address when the Pi has several interfaces.
- `tatbot ros relay-install [--dest HOST:PORT ...] [--bind ADDR]` copies the relay,
  its unit and `config/udev/99-tatbot-estop.rules` to the `estop-relay` node over
  ssh (it needs only ssh, python3 and sudo there), installs the udev rule when
  the source is a Pico, and enables `tatbot-estop-relay.service` with `stack.yaml`
  `estop.relay_gpio` as its source (`""` = the Pico). It is the one installer.
  Without `--dest` the relay sends to every reader of the button: this node's
  driver (the ros node's `lan`, `estop.udp_port`) and, when the hardware profile
  selects the relay (`driver.estop_device` `udp://:PORT?from=estop-relay`), every
  `estop` node's `lan` at that port. Each reader accepts frames only from the
  relay's address and judges its own heartbeat, so each reader stops when its heartbeat expires. `--bind` pins the
  relay's source address, which must then be the stack's `--relay-addr`.
- Relay tests: `python3 -m pytest -q ros/tatbot_estop_relay/test` (pty Pico,
  emulated GPIO line, reopen, unit) and `test_hw_relay` (emulated Pico → relay
  → the driver's reader: loss, delay, reorder, wrong source, relay death,
  rebooted Pico).

### Continue and land, never a step

A goal's acceptance is awaited five seconds; one accepted after a stop or that
timeout is cancelled at once.

1. On a latch, the driver commands the latched pose with zero velocity.
   `tatbot_session` cancels the active JTC goal, writes `aborted` with the arc
   at the latch, and emits `latched`. On e-stop release it emits `released`.
2. `Decide CONTINUE` runs these steps:
   1. Require `estop_ok`.
   2. Send a one-point hold goal at the measured joints (zero velocity,
      `time_from_start` 0.1 s) and wait for it to succeed.
   3. Write `unlatch = N`.
   4. Wait at most 1 s for `unlatch_ack == N`.

   The driver unlatches only when every incoming position command is within
   `step_limit_rad` (0.05) of the latched pose. Otherwise it keeps holding, sets `latch_reason = 10`
   and acks. `latched == 0` after the ack means accepted, and the session
   re-plans the op from the measured joints (a stroke from its arc).
3. `Decide LAND` or the `Land` action writes `land = N`. The driver runs the
   minimum-jerk move to the xArm model’s rest pose after a 0.5 s takeover.
   Landing verifies within 0.2 rad and holds on expiry of its 45 s budget.
   After verification the driver reports `landed = 1` and closes the SDK
   session. `client wake` wakes the xArm. Its trajectory
   and safety controllers are deactivated, its hardware component alone is
   cycled inactive and active (the driver reconnects, re-enters control at the
   rest it measures and holds it, as at the stack's start; the first command
   must start there; a controller that does not answer fails the wake and the
   arm stays landed), and the controllers come back, the JTC from the measured
   pose. The next `tatbot ros draw` or `calib
   run` wakes its landed arm this way and waits for it and, when the page comes
   from the stencil tracker, a measured page (a fixed page is never on the bus).
   `tatbot ros up` restarts the whole stack. Its JTC would still report every goal a
   success with the arm at rest, so the session refuses a Draw or Touch goal for
   a landed arm at acceptance, before any run opens, and sends it no trajectory
   at all (`client jog` and `inspect` fail too). A rejection carries no reason:
   the clients read `landed` from `/tatbot/safety` and say how to wake the arm
   (`rules.landed_refusal`). An e-stop during landing aborts it into a hold. Before
   writing `land`, the session checks landing clearance as described in §4.4
   (Landing).
4. Deactivate, error or shutdown: hold (`latch_reason` 9 or 8), never idle.
5. First command: refused (held, reason 10) when it is more than 0.05 rad from
   measured or arrives before 0.10 s of non-zero feedback. Configure waits out
   that warm-up, so the measured pose seeded at activate is never refused.
6. JTC SUCCESS is not execution: every JTC tolerance is unchecked, so a goal
   "succeeds" while a latched driver holds or a landed one idles (step 3). The
   arm reports a watched goal as latched if `<arm>_safety.latched` is set at
   the result. An accepted goal otherwise needs both the JTC success code and
   a succeeded action status to return `ok`. A stroke that returns `ok` earns
   a `done` row. For an interrupted stroke, the session also writes `done` if
   it passed the last drawing knot or reached the stroke length minus
   `resume_reapproach_m`. Otherwise it writes `aborted` at the reached arc.
7. Guards (`Touch`): the session writes `guard_mode = 1` at the first slow
   (`PHASE_TOUCH`) knot of the touch plan (`tatbot_motion.guard_arm_time_s`);
   the fast leg is unguarded and the controller’s collision trip is its backstop. A
   trip holds (reason 6) and records `trip_q*`. The session computes the contact
   by FK, writes `guard_mode = 0`, then unlatches as in step 2 and lifts.
   `guard_mode = 2` is written at rest before the plan and waited for. A trip
   (reason 7, `guard_tripped` 1) is unlatched the same way, and the tool backs
   out; a hold without a trip is the probe refusing.
8. The snag guard (§8): a riding draw writes `guard_mode = 3` and waits for it
   before its first stroke goal, and `0` before a dip, a page setup or the
   landing, and when the goal ends. A trip (reason 11) is unlatched as in step 2
   at once and the needle withdrawn along the pen (§8).

### Launch

The only launch file is `tatbot_bringup/launch/stack.launch.py` (the limit
leaves two). Empty overrides keep their configured values.

| Argument | Values |
|---|---|
| `config` | `stack.yaml` path (default: the checkout's `ros/tatbot_bringup/config/stack.yaml`, the file `robot_description()` and the CLI read) |
| `repo` | the checkout (`$TATBOT_REPO`) |
| `runtime_record` | where `tatbot_session` publishes its runtime identity (default: `runtime.json` in the workspace root holding the repo, `~/tatbot-ros/runtime.json`) |
| `hardware` | `mock`, `fake`, `real` or `sim` |
| `profile` | `config/profiles/<profile>.json` |
| `estop_source` | `none`, `serial` or `udp` |
| `estop_device` | serial device |
| `estop_udp_port` | UDP bind port |
| `estop_relay_addr` | the relay's source address |
| `probe` | `true` or `false`: read the station probe (PRB1) |
| `probe_relay_addr` | the probe relay's source address |
| `machine_addr` | the machine relay's address (`tatbot ros up` resolves it for a `pi` switch) |
| `keypad_from` | the only address the keypad takes keys from |
| `page_source` | `stencil` or `fixed` |
| `pattern_id` | the installed print to draw on (`tatbot ros up --pattern`) |
| `page_surface` | `plane` or `fitted` |
| `touch` | `true` or `false` |
| `rerun` | `true` or `false` |
| `record` | `true` or `false`: a stack-wide MCAP |
| `sim_endpoint` | `hardware:=sim`: the sim server, `tcp://host:port` |

It starts:
- `robot_state_publisher` with `robot_description(arms, hardware, registrations, …)`;
- `ros2_control_node`, with `thread_priority` from `rt.priority`;
- spawners for `joint_state_broadcaster`, `<arm>_arm_controller` and `<arm>_safety_controller`;
- `tatbot_arm_state` when `stack.yaml` `arm_state.enabled` is set (the
  default), respawned like `tatbot_rerun`: it describes the stack and nothing
  in it waits on it;
- `tatbot_bridge`, `tatbot_session`, `tatbot_keypad` when `stack.yaml`
  `keypad.port` is set, and `tatbot_rerun` when `rerun` is set
  (default `stack.yaml` `rerun.enabled: true`) and its SDK is found, the
  workspace's `rerun-sdk/` first. Without it the launch says so and starts the
  rest.
  Both `tatbot_rerun` and `tatbot_arm_state` respawn after 5 s.
- with `record` (default `stack.yaml record: false`), `ros2 bag record` of
  `names.bag_topics(arms)` to MCAP in the run's `bag/`.

It opens a `ros-stack` run (`tatbot_runlog`, finalized on shutdown) holding:
- `stack.yaml`, the effective configuration with the arguments applied.
  `tatbot_session` and `tatbot_keypad` read its path from the ROS parameter
  `stack`. `tatbot_bridge`, `tatbot_arm_state` and `tatbot_rerun` read it from `config`.
- `robot_description.urdf`, as given to `robot_state_publisher`;
- `ros/`, the `ROS_LOG_DIR` of every node;
- the driver's flight rings (`flight_path` is the run directory).

An arm whose `registration.<arm>` file is missing hangs at its nominal mount
and the launch logs it, except that `hardware:=real` with `page_source:=stencil`
is a configuration error: the page arrives in the camera's world, so the launch
raises and names the missing file (`tatbot ros deploy` copies it; `fixed` still
runs without one). When `rt.cpus` is set, `ros2_control_node` also gets
`cpu_affinity`; empty leaves it unpinned (the driver still puts its SDK threads
on the fastest cores).

The launcher freezes the controller parameters it supplies in `controllers.yaml`
and records its controller process in `controller-process.json` using
the process-start event. Each run's metadata identifies that process's loaded
executable files, including native plugins, and the launch configuration and
robot description: the software the run drew with, which
`ros_runtime.software_digest` compares between runs and a lab trial finds by
its run id (`tatbot lab`). It is provenance, never a motion
interlock. `tatbot_session` publishes its runtime identity once at startup to
the effective stack's `runtime_record`, which each run's `meta.json` copies. A
session started without one, such as `ros2 run` on the installed default,
publishes none.

The source snapshot records the session/motion/description/bridge/contracts
package roots and the owner's CLI/vision source trees. It hashes a stable
recursive Python-file manifest, including membership changes during collection.
Current evidence reports whether these declared files still match startup, so
a run drawn after a source change says so. This is source-file
provenance, not attestation of Python objects in memory or every external
dependency. Shared runtime helpers serve the session and the owner's tools; SDK
and motion authority remain in the ROS stack.

Before shutdown, a failing `tatbot_rerun` records `display_failed`. Any other
process failure, including `tatbot_arm_state`, records `process_failed` and sets
the run's final status to 1. Zero and SIGINT/SIGTERM exits count as clean.
A `controller_manager` exit for any reason shuts down the launch and `tatbot-ros.service`. A launch that fails
while it is being generated finalizes its run with 1.

**Mock check.** `python3 tatbot_bringup/scripts/mock_check.py [--domain N]
[--port P|0] [--timeout S] [--logs DIR] [NAME:=VALUE ...]` starts its own `rmw_zenohd` and
the launch with `hardware:=mock estop_source:=none page_source:=fixed touch:=false rerun:=false`, then checks
that every controller is active, `/joint_states` arrives at ≥360 Hz, the
safety GPIO states are the 21 in order with `estop_ok` 1, and a
FollowJointTrajectory goal (0.05 rad on the base joint, then back)
succeeds, moves, and leaves `latched == 0` and `latch_reason == 0`. It
prints one JSON line and stops everything it started. Extra arguments override
the launch's, so `hardware:=fake` runs the same checks on `TatbotArm` with its
fake SDK. The session's runtime record always goes into its logs directory. `colcon test` runs it on a free port as `test_mock_stack` (mock) and
`test_fake_stack` (fake).

### Graph

| Name | Type | Owner |
|---|---|---|
| `/tatbot/draw` | action `Draw` | tatbot_session |
| `/tatbot/touch` | action `Touch` | tatbot_session |
| `/tatbot/land` | action `Land` | tatbot_session |
| `/tatbot/decide` | srv `Decide` | tatbot_session |
| `/tatbot/events` | `Event` | tatbot_session |
| `/tatbot/safety` | `SafetyState` | tatbot_session |
| `/tatbot/goals` | `trajectory_msgs/JointTrajectory`, every goal sent (for the bag); `header.frame_id` is JSON: the op and where each planned Draw phase starts on the goal's time base | tatbot_session |
| `/tatbot/keys/<arm>` | `std_msgs/String`: `up`, `down`, `reset`, `dip`, `fewer_dips`, `enter` per drawing-key press (§4.4, §6) | tatbot_keypad |
| `/tatbot/page` | `Page` | tatbot_bridge |
| `/tatbot/ee/<arm>` | `geometry_msgs/PoseWithCovarianceStamped`: the overhead-tracked EE fiducial pose in `<arm>/base_link` | tatbot_bridge |
| tf `world → page/<pattern_id>` | dynamic tf | tatbot_bridge |
| `/joint_states`, `/robot_description`, `/tf_static` | standard | JSB, RSP |

`tatbot_arm_state` is the stack's one publisher of arm state on the tatbot bus.
At `arm_state.hz` (10) it puts `tatbot.arm-state/1` on `tatbot/arm/<arm>/state`,
stamped with the joint state's time: the controlled joints by name with their
positions, velocities and a `moving` flag (a joint over 0.005 rad/s);
`rest_rad`, the arm model's rest pose, and `at_rest` (every joint within
0.02 rad of it and none moving, which a fresh stack holding the arm there
satisfies while `landed` is false); `links`,
every tf frame of the arm with its tf parent and its 4x4 pose in `frame`
(`world`, or the arm's base frame while no registration joins the two); and
`safety`, the `SafetyState` fields a display reads (`estop_ok`, `latched`,
`latch_reason`, `guard_mode`, `guard_tripped`, `probe_triggered`, `landing`,
`landed`, `controller_error`, `machine_off`, `machine_powered`), null before
the first one. Each link names its parent, so the chain of link origins is the
arm's skeleton to a consumer that has no URDF. The node subscribes to
`/joint_states`, `/tatbot/safety` and tf, commands nothing, and its message
carries `motion_authority: false`.

The bridge dials the bus router's `lan` address, `tcp/<lan>:7447`
(`tatbot_cli.nodes.bus_endpoint(address="lan")`) as a zenoh client.
It subscribes `tatbot/tracking/target/<pattern_id>` (`tatbot.target-pose/1`)
and `tatbot/tracking/ee/<arm>`, which it republishes on `/tatbot/ee/<arm>`.
- When `PageChooser` selects a sheet from a `measured` sample, the bridge
  publishes its page pose as `SOURCE_MEASURED` and broadcasts the tf
  `world → page/<pattern_id>`. Both use the sample's capture stamp. The pose
  covariance has the squared translation and rotation sigmas on its diagonal
  (first entry `-1` for unknown covariance). The chosen sheet's `support_json`
  omits the top-level `copies` list and adds distances to the other sheets in
  metres (`other_copies_m`).
- On a `lost` sample or a measurement from which the chooser selects no sheet,
  the bridge publishes a `SOURCE_LOST` page only if it has previously published
  a measured page. It retains that pose and capture stamp, sends no tf, and
  adds `in_view_m` to the retained support. This lists the current sheet centres
  in world coordinates in metres and is empty on a `lost` sample.
- `/tatbot/page` is reliable and transient-local with depth 1, so a late
  subscriber gets the newest page.
- `page_source: fixed` publishes `stack.yaml page.fixed.<arm>` as a static tf
  `<arm>/base_link → page/fixed_<arm>` and a `SOURCE_FIXED` `Page` per arm at
  1 Hz.
- The arm transforms are `robot_state_publisher`'s. The bridge logs the page
  in each `<arm>/base_link` through the adopted registration every 10 s.
- It only reads the bus.
- While the bus router is unreachable (the rig link not up at boot, a router
  restart), the bridge logs it once and retries every 2 s.
- An empty `config` selects the installed `stack.yaml`, with the checkout
  copy as fallback when the package lookup is unavailable. Empty `page_source`,
  `arms` and `pattern_id` use that file's values. In stencil mode an empty
  `bus_endpoint` resolves the bus router's `lan` address from `config/nodes.json`.
- In stencil mode, setting `page_at` to `<arm>,<x_mm>,<y_mm>` requests the
  nearest sheet in the registered arm's base XY plane. The request waits until
  a sheet centre is within `page.copies.same_m` of that point. An empty
  `page_at` leaves the chooser as it is.

`ros2 run tatbot_bridge page_watch [--seconds 30] [--json]` reads the stencil
target topic directly from the bus. When its chooser selects a sheet, the watch
prints its world position and, if the xArm registration is available, its
`base_xyz_mm` and `base_rpy_deg` in `xarm/base_link`. The angles use URDF
roll, pitch and yaw, with yaw set to zero at gimbal lock. A sample with no
selected sheet is reported as lost. For a refused measurement, the row keeps
the sequence, age, calibration ID and sheets in view. Its two sigmas are
`null`, `print_id` is empty and `identity_verified` is false. For a registered measurement,
`--json` also includes `base_z_axis`, the page normal in the base frame
(near `[0, 0, 1]` on a level, face-up page). The summary's `last` contains
the latest measured row if there was one, else the latest row or `null`.
`same_camera_bundle` compares the latest sample's calibration ID with the
registration's ID and is `null` without a sample or registration ID.

`tatbot_session`'s end-effector light (`tatbot_session/light.py`;
`config/lights.json`, the `ros`-role light with a `session` block;
`docs/lights.md`) lights what the wrist cameras read. On real hardware only,
a thread polls the executors at 10 Hz and holds one Bluetooth connection to
the light. The light is at its configured white while any goal runs and for
`linger_s` (60 s) after, so a client's readings between Touch goals are lit
too. It shows the `stopped` colour (red) while an arm is stopped (e-stop,
latch, controller error or a latched wait), the `waiting` colour (amber)
while an executor waits on any other decision (no reading is taken inside
`wait_decision`), and is dark otherwise and when the stack stops. Display
only: nothing waits on it. An unreachable light is one warning in the stack
log and in any open run's `run.jsonl` (`light`), then a retry every 30 s.

`tatbot_session`'s wrist tap (`scripts/lib/wrist_tap.py`, `stack.yaml`
`wrist_tap`) republishes the frames each `grab_both` already took, the last
colour frame and raw z16 depth, as frame-set v1 (`frame_set_wire.pack`, JPEG
q90) on `tatbot/vision/d405/<camera>`, the vision.toml camera of the open
device's serial. It sends
with congestion control DROP, low priority and express, from a thread with a
one-slot queue, so the session pays a hand-off. It never grabs a frame of its
own unless `wrist_tap.poll` is set, and its first error turns it off. The
camera is open only inside a Draw goal, or a page Touch goal's set-up, on real
hardware (the locate, the gauge holds, the touches' trip frames, the tracker's
hover and stroke-end frames, a dip's frames). Between readings the session's
idle feed (`wrist_tap.idle`, `scripts/lib/wrist_claim.py`) shows both D405s
instead: once no reading has had them for `quiet_s` (30 s) and the rig is
awake, it opens them as previews (the size below), each polled at 2 Hz.
Every reading's camera (`inspect.WristCamera`, in the session or in calib,
the `ros` client verbs and `ros depth`; and `vision capture`) claims the
cameras first, a shared flock, and waits for the feed, which looks every
0.5 s, to close them. The feed holds a flock of its own while they are open,
and each side takes its own before it looks at the other's, so the two never
open a device together; a crash holds nothing. A claim waits at most 15 s
for a feed that does not let go, then opens anyway.
If opening a reading's camera fails, it closes any tap it opened, stops the
pipeline if streaming started, and releases its claim. The caller receives
the original error even if a cleanup step also fails.
`wrist_tap.preview` opens display-only D405s beside it for as long as it is
open, by vision.toml role on the same arm: D405-2 (`wrist_2`, its mount
turned 180° about the wrist from the session's D405-1, on the same USB hub),
at 640x360 and 15 fps (480x270, the same 16:9, where its link carries no 640x360).
They open on their own thread, so the session's camera waits for none of
them, and each one's tap polls it at 2 Hz; one that will not open is logged
and left out. The tracker also grabs
`page.track.cameras` (none in `stack.yaml` until a rig run shows a further camera's offset agreeing) at every hover and lift: that reading's
markers go out on its own camera's tap, and its poll holds 8 s after the grab
(`wrist_tap.HOLD_S`), so the viewer shows the frame they were read in.
Each reading of the print's markers in a frame the tap published (a gauge
hold's, a curved page's locate view's, a tracker reading's) hands the tap the
markers it decoded, each id's corners in the frame's pixels and whether the
reading's fit kept it (`wrist_tap.show_markers`, at the stamp the tap gave
the frame); the tap sends them after the frame as `tatbot.wrist-markers/1` on
`tatbot/vision/d405/<camera>/markers`, and the cockpit draws them on that
frame (docs/vision.md). Display only, like everything below.

`stack.yaml` `wrist_source` says who opens the wrist D405s. Every reading
opens its camera through `inspect.open_wrist_camera`: the session's setup and
tracker, calib, the `ros` client verbs and `ros depth`.
- `mode: device`, the default, is everything above: each reading's process
  opens the D405 with pyrealsense2 and claims it from the idle feed.
- `mode: owner` reads them from their owner's stream instead
  (`owner_camera.OwnerWristCamera`). visiond owns both D405s and writes each
  aligned colour-and-depth set to `wrist_source.socket` from stack start to
  stack stop.
  - One daemon thread per process drains the socket. visiond drops a client
    that stalls a set's write for 20 ms, so the thread decodes nothing. It
    keeps each camera's newest `keep` frames, and a reading decodes only the
    frames it takes.
  - A camera opens at its first frame, with no claim and no auto-exposure
    wait. Its optics, depth units and rate are the owner's, and its depth is
    aligned to colour.
  - `grab_both(fresh=True)` takes the first frames whose exposure began after
    the call, by the owner's stamps (`visiond_wire.exposure_ns`). Each frame's
    `capture_timestamps` entry carries its exposure's start and end.
  - A reading with no frame for `wait_s` fails like a stalled pipeline, and
    says the socket's last error.
  - The idle feed is off, and the tap's poll shows the newest kept frame.
  - Whether visiond also streams the wrist panes to the viewer between
    readings is not set up yet.
- Nothing on the rig runs `owner` yet. visiond on the ros node owns only the
  D555, and vision.toml gives the D405s to the ROS stack.

`tatbot_rerun` streams into the fleet viewer's standing recording,
`live-cameras`, through `scripts/lib/tatbot_rerun.py` `start()`, loaded by
path (this package has the same name). With neither `connect` nor `output` set
it dials the `rerun-server` node's proxy. Everything is in `world` under
`draw/ros/`:
- `robot/<link>/`: each visual of the ros-stack run's `robot_description.urdf`
  (meshes as `Asset3D`, a GLB without its texture samplers, and cylinders),
  logged once per hub: the hub keeps every static message it is sent, so a
  bridge that starts again sends a mesh set only to a hub that restarted, when
  the set changed, or a day after it last did (`tatbot_rerun.HubStatics`,
  `rerun-statics.json` under the log root). The wrist tags' textured quads stand 3 mm further out of their
  faces than the URDF puts them: the measured tags lie up to 2.4 mm inside the
  nominal printed carrier, which hid them. Each link is placed from tf
  `world → <link>` on a `rerun.robot_hz` timer (12 Hz). Between keyframes the
  bridge logs a pose when any transform matrix element changes by more than
  0.0005 from the last logged pose (0.5 mm for a translation component).
  The measured wrist pose (trackd, through the cockpit) stays RGB axes under
  `/world/tracking/`;
- `<arm>/tip/<n>`, `<arm>/tcp`: the measured tip trail from tf on a
  `rerun.max_hz` timer (20 Hz, robot_state_publisher's rate; never the 400 Hz
  `/joint_states`), in 200-point chunks, cleared at each run start;
- `strokes/planned`, `done`, `current`: the run's program as a translucent
  ghost, each done or partial stroke as the line the pen measured (the
  ledger's done and aborted rows) in its ink, and the stroke being drawn (Draw
  feedback in `PHASE_DRAW`, cut at `arc_m`). They sit on the page in use: tf
  `world → <arm>/base_link` composed with the latest ledger page's `used` pose,
  or the live `page/<pattern_id>` frame if that pose is absent. The bridge lifts
  the strokes onto a fitted surface when available and applies the newest
  stroke's stencil-tracking correction, so the ghost follows the print and a
  done line sits on it (each line is kept on the
  print: through its own stroke's sent `print_from_page`, the correction's
  slide and turn; the tip dot through the newest stroke's). The design map
  is the print's own frame, so a sheet that moves changes nothing on it:
  planned and done strokes stay where they are on the print, and the tip dot
  follows the measured pen position relative to the print, even when the pen
  stands still and the page pose or tracking correction changes. On a fitted
  page the dot uses the surface chart to convert page-plane coordinates to
  print distances before applying the tracking correction. Both views show
  the planned return to the first vertex for strokes marked `closed`. The
  3D view places the current feedback segment with the plan when the page
  pose arrives or changes, even if stroke feedback has not advanced.
- `design/`: the same strokes on the design map in the print's millimetres
  (oriented as `drawn.svg`, whose lines stay on the page each stroke used),
  with `frame`, the design's strokes bounded with an 8% margin,
  which the Demo view fits; the tip dot shows only inside it. `stencil` is
  the print the run draws on (the run log's `pattern_id`, or on a fixed page
  the stack's `page.pattern_id`, whose geometry that page takes; its installed
  `stencil.png`) under the strokes, its black a faint violet, cut to the
  frame so the fit stays the design's; none with no print installed.
  The plan (`design/page`, `planned`, `frame`, `stencil` and
  `strokes/planned`) is logged static, which the hub drops only after every
  temporal row, and each of those entities gets its own static Clear between
  draws and when the bridge follows another run. Rerun ranks a static row
  above every time, so a static Clear on `strokes/` or `design/` would hide
  every later done and current stroke under it;
- `page`: the page's edge, clear centre and a 10 mm grid on its plane or
  fitted surface while drawing with a ledger page pose. When using live
  `/tatbot/page`, the grid is flat and turns grey on `SOURCE_LOST`;
- `level` (static): the arm base's frame with z up, the Demo 3D view's origin,
  so the table reads level however the overhead camera is tilted; `table`: a
  nominal plane at the base's z = 0;
- `palette/`: the palette at the newest station fix carried onto the station
  touch, its caps and, logged once under `palette/mesh/palette_root/`, the
  print in the arm's black (the robot URDF's `xarm/Black` material) and the palette
  tag's textured quad at its seat. Each cap of the deployed
  `config/palette_load.yaml` shows its state: loaded and available to dip (the
  cap there, a catalog ink and its level, as a dip admits it) in green with its
  ink as a column up to the level recorded at load, empty or no cap in grey,
  unknown in yellow, the next dip's cap in cyan, and a mark in that colour
  20 mm over its rim, which the overhead cloud lying on the caps cannot hide.
  A loaded or next cap's label (`L1 black ≥11.5 mm 85% · 2 dips`: the level is
  a lower bound recorded at load, the dips the run's) has its own row in a
  column beside the palette, laid out for the Demo eye and joined to its mark
  by a leader; the other caps share a row by what they say (`M1 S1 S2 M2 L2
  empty`). A palette load the operator changes shows within a keyframe (60 s);
- `rinse/`: the rinse holder where the same fix placed it, carried with the
  palette: under `rinse/mesh/rinse_root/` its print and its tag's quad, logged
  the first time a fix places it (a rig with no holder shows none), then the
  cup's ring, its water as a column to the declared level and one label over
  its rim (`CUP water ≥20.0 mm 54% · 2 dips`), cyan while the next thing the
  tool goes into is the cup. If a later fix sees only the palette, the cup
  stays at its last measured pose relative to the arm base. Its label, next-dip highlight and
  status-board entry still follow the current load and run.
- `<arm>/wrist_d405` (the camera `page.locate.camera` names; another is
  `<arm>/wrist_d405_<its role less wrist_>`, such as `wrist_d405_2`,
  which the status board's wrist does not follow): each tap's depth from the
  bus at most 1 Hz, kept to
  0.07–0.50 m and at most 320 wide, placed by tf at the frame's stamp (the
  newest tf when that is gone): its `Pinhole` frustum at `depth` and, at
  `cloud/<band>`, an RGB cloud coloured from the tap's JPEG with a tenth of
  a warm amber tint (`ros_scene.wrist_cloud`; the D555's cloud leans blue),
  each point 0.6 of the gap to its neighbours at its range, in rows of at
  most 3,600 points within the cockpit's 60 KiB row;
- `status_board/<item>`: the Demo page's status board
  (`tatbot_contracts.ros_status`): run, op, phase (and the arc in a stroke),
  trim and ink over e-stop, probe, machine, latch and wrist, each a bar in its
  state's colour (green fine, yellow stale or a warning, red STOP or latched,
  grey not applicable or ended) on a fixed 860×150 canvas. The trim is the
  pen trim of the op's cartridge (its newest `pen_trim` row) of the run's
  `motion.yaml` limit, yellow at it, and yellow with the depth a needle
  stroke holds it at (its `sent` row's `trim_cap_m`) while keys pressed past
  that are held back (`trim -4.0 · held -2.65 mm`). An item is logged when it changes.
  `status` is the same as markdown, for the Session tab. The machine item
  reads `SafetyState` `machine_powered` and `machine_reply_age_s`;
- `events` and `<arm>/safety`: text on each event and each safety change.

A bridge started mid-draw follows the newest `ros-draw` run as of the node
clock. It reads `program.json` for planned strokes, tails `ledger.jsonl` for
measured lines and page updates, and reads `meta.json` for the run's status.
During bag replay with `use_sim_time`, the scene timer applies ledger rows
as `/clock` reaches their timestamps. The bag supplies tf and Draw feedback
for the tip trail and current stroke. Wrist clouds require frames on the
tatbot bus.

When the run ends on the node clock, or the bridge starts after its end, the
bridge clears `strokes/` and `design/`, follows the live page and keeps the
last run on the status board. If the same run resumes, the next scene tick
that reads `"status": "running"` in `meta.json` restores the draw layers
and any ledger page pose and fitted surface, even before a run-start event
arrives. A new draw's start event
switches the bridge to that run. A touch's events leave the bridge following
the draw. Every 60 s the bridge refreshes the page, table and palette, plus
the strokes and design map while drawing. It also resends
link poses and status-board items so a window joining late can recover rows
the hub has dropped.

It is display only. A handler's first error is logged and every error
swallowed. A bridge that cannot start (no SDK, no sink) logs it and idles, so
it is not respawned every 5 s. Rerun 0.36 never redials a hub that went away,
so the bridge watches its sink (`tatbot_rerun.watch_sink`) and exits 0, and
the launch respawns it with every static row. It serves no parameter services.
Its parameters are `config`, `arms`, `max_hz`, `connect` and `output`.

### `stack.yaml`

`tatbot_bringup/config/stack.yaml` has format `tatbot-ros-stack`, version 1. Its keys:
- `arms`, `hardware`, `fake.{page, page_stiffness_n_m}`, `profile`, `rt.{priority, cpus}`;
- `estop.{source, serial_device, serial_timeout_s 0.10, udp_port 7640, udp_timeout_s 0.15, relay_addr, relay_gpio, debounce_frames}`;
- `probe.{enabled, relay_gpio, touched, udp_port, relay_addr, timeout_s}`, the station probe's relay (PRB1);
- `safety.*`, which the driver takes;
- `page.markers.{enforce, overhead_min, anchors_min, wrist_min, wrist_view_m, every, order, model}`: the marker budget (§4.2);
- `page.{source, pattern_id, size_m, clear_m, copies, replan_*, carry_*, max_lost_s, wait_s, static_run, fixed.<arm>, locate, track, inspect, surface, height, trim.<arm>}`;
  the launch replaces `size_m` and `clear_m` with the installed print's and adds
  `geometry`, the print or `stack.yaml`;
- `registration.<arm>`;
- `machine.{switch none|pi|sim, addr, gpio, port 7642, estop_port 7643, period_s 0.02, timeout_s 0.2, confirm_s 2.0, sim_endpoint}`, the tattoo machine's switch (§4.4, §7); a `sim` switch also tells `sim_endpoint` (`udp://host:port`, a simulator) each change;
- `keypad.{port 7644, from_addr}`, the operator's drawing keys from the station keyboard (§4.4); `port: 0` runs no keypad node; `from_addr` "" = the station's `lan`, resolved by the CLI;
- `touch.{enabled, points, fit_tilt, spread_m}`;
- `session.{resume_timeout_s 300, estop_release land, knot_rate_hz, goal_log false, pipeline_timing true}`; `goal_log` writes every goal sent into the run's `goals.jsonl`; `pipeline_timing` writes `pipeline-timing.jsonl` (below);
- `sensing.{wrist auto|real|sim|none, truth, noise_m}`: how the session senses the page from the wrist (below);
- `sim.{endpoint, keepalive_s 0.1, epoch_utc}`, read only with `hardware: sim`;
- `rerun.{enabled true, max_hz 20, robot_hz 12}`: the Rerun bridge (launch `rerun`), its tip-trail timer and
  its robot-link timer (Graph);
- `arm_state.{enabled true, hz 10}`: `tatbot_arm_state` on the tatbot bus (Graph);
- `record` (stack-wide MCAP, launch `record`);
- `wrist_source.{mode device|owner, socket, keep 30, wait_s 5.0}`: whether the session opens the wrist D405 directly (`device`) or reads frames from the camera owner's socket (`owner`, `inspect.open_wrist_camera`);
- `wrist_tap.{enabled true, poll false}`: the session's wrist D405 tap for the demo viewer (Graph); `false` is no
  tap at all. `poll` also takes a frame at 2 Hz while `grab_both` takes none, under the camera's lock: a polled
  frame is one the session does not get, so it stays off. `preview.{cameras [wrist_2], width 640, height 360,
  fps 15}`: the display-only D405s opened beside the session's own (Graph); `[]` is none. `idle.{enabled,
  quiet_s, cameras}`: the idle feed between readings (Graph).

The TCP is not in it (§3). The page trim is `[x, y]` metres in the page
frame, applied as `base_from_page · T(trim)`: the program's centre lands at
`+trim`, so a centre cross drawn with trim `t` whose centre sits at `d` from the
printed centre is corrected by `t − d`. The launch records the file it read as
`config_path` in the effective `stack.yaml`, and `tatbot_session` re-reads
`page.trim` from that file at every goal, so a trim committed there and
deployed applies without a restart.

`sensing.wrist` decides what reads the page from the wrist: `auto` is the D405
on real hardware when the arm carries a wrist camera in `vision.toml`, and
`none` on `mock`, `fake`, `sim` or a real arm without wrist cameras; `real` is
the D405
(`gauge.WristGauge`: the wrist locate, the gauge holds, the trip frames and
stencil tracking); `none` reads nothing; `sim` is a simulator's gauge on the
truth surface `sensing.truth` (`tatbot_session.sim`, private). A curved page
(`page.surface.mode fitted`) needs a wrist that is not `none`. Real hardware
takes only `auto` or `real`: the session refuses `sim` or `none` there when it
starts.

### Python APIs

- `tatbot_description.robot_description(repo=None, *, arms, hardware=None, registrations=None, ros2_control=None) -> str`
  returns URDF text. `hardware=None` gives kinematics only and needs no ROS or xacro.
  `ros2_control` is the effective `stack.yaml` dict (`None` = the checkout's);
  `registrations` maps an arm to a registration file or a 4×4 matrix.
  Helpers: `load_stack(repo=None, path=None)`, `hardware_params(repo, arm, stack, hardware)`,
  `ros2_control_xml(repo, arm, hardware, stack)`. `python3 -m tatbot_description
  [--hardware mock|fake|real] [--registration ARM=PATH] [-o FILE]` prints it
  (for `check_urdf`).
- `tatbot_ink.compile(design_path, *, arm="xarm", tool_id=None, repo=None, speed_m_s=0.0035, inks_path=None, max_segment_s=60.0, at_m=None, width_m=None, stencil=None, ...) -> dict`
  takes one acquired `artwork.json` path, or a list of them drawn as layers, and returns §4.2's program and raises `tatbot_ink.CompileError` with the reason. Also
  `write_program(program, path)`, `write_preview(program, path)`, and
  `python -m tatbot_ink compile ARTWORK [ARTWORK ...] [--ee-tool ID] [--speed MM_S] [--inks FILE] [--max-segment-s S] [--max-stroke-mm MM] [--join-mm MM] [--repo DIR] [--at X,Y] [--width MM] [--stencil DIR] [--min-stroke-mm MM] [--mark-width-mm MM] [--keep-region='X,Y;X,Y;...'] [--after PROGRAM]... [--wiped] [--allow-borrowed-dip] [--allow-marker-loss] [-o DIR]`
  → `DIR/program.json`, `DIR/preview.svg`, the stats as one JSON line on stdout; exit 1 on a refusal.
  Repeat `--after` once per prior program, oldest first. `--wiped` applies to the last one and requires `--after`. `--out` is an alias for `-o`.
- `tatbot_motion.load_motion(path=None) -> dict` reads `motion.yaml`, format `tatbot-motion`, version 1.
- `tatbot_motion.Kinematics(urdf_xml, arm="xarm")` (or `.from_repo(repo=None, arm="xarm")`) provides
  `.joint_names`, `.lower`, `.upper`, `.arm_model`, `.n`, `.revolute` (its revolute
  chain as an index), `.fk(q) -> base_from_tcp 4×4`, `.frame(q, name)`, `.jacobian(q) -> 6×n`
  (LOCAL_WORLD_ALIGNED, expressed in `<arm>/base_link`) and `.solve(base_from_tcp, q_seed)` (Newton IK
  for start poses and reach checks, not paths).
- `tatbot_motion.Trajectory(joint_names, t, q, qd, tip, arc_m, phase, info, axis=None, dq_dh=None)`:
  `t[0] = 0` marks the start of the goal. CLIK integrates from the seed before storing its first
  joint sample. `qd[-1] = 0` and `phase` uses the Draw `PHASE_*` values. At control ticks, `tip`
  is the forward kinematics of `q`. Resampling interpolates `q` and `tip` separately. Applying
  a trim of height `h` adds `h * axis` to the stored tip position and `h * dq_dh` to the joints.
  A stroke plan's `axis` (M, 3) is each knot's depth axis and `dq_dh` (M, 7) its joints per metre
  along it. A path with a different lifted length records the first knot within its physical end
  tolerance in `info["finish_knot"]` (the knot count when none qualifies). Resampling maps a
  qualifying knot to the first output knot at or after its time. A depth hold omits this marker.
  `info` carries duration, model error, peak joint speed, any slow-downs (`slowdowns`, each slowed
  group's final scale; `speed_tries` and `lag_tries`, the re-solves each loop took) and a trimmed goal's
  `trim`. The executor counts them over every plan it knots (`ArmExecutor.plan_slowdowns`, a diagnostic
  that gates nothing), each goal from none (`begin_goal`). At a `ros-draw` goal's end the session writes the
  count over the goal's arms to `meta.json`'s `plan_slowdowns` (a resumed run keeps its last attempt's), a
  `plan_slowdowns` row in `run.jsonl` and one console line, `plan slow-downs (diagnostic): S of N plans slowed
  for joint speed (at most s re-solves), L for tracking lag (at most l), lowest group scale x` (the scale left
  out when no plan was slowed, `min_scale: null`). The goal's end reads the count before it frees the arms
  (`drawrun.release_arms`), so a goal that takes them at once cannot reset it first. The
  simulator's draw writes the same count to its `meta.json`, and both sim2 drivers copy it into the episode.
- `tatbot_motion.Trim(start_m, ramps)` is a pen trim over a goal's time (`value`, `rate`, `to(t0, target_m,
  cfg, by_s=None)` for a quintic ramp); `tatbot_motion.compose(traj, trim)` adds it along the plan's depth
  axis, `slow_from_s(traj, final_m)` finds where a stroke's descent enters its slow stretch, and
  `dwell(traj, start, index, span_s, dt)` holds a stroke knot for depth holds (§4.4).
- The planners, each returning a `Trajectory` at `motion.yaml knot_rate_hz` (100 Hz); each raises
  `tatbot_motion.PlanError` when a joint limit (less `clik.joint_limit_margin_rad`) is on the way or the
  tip trails its reference by more than `clik.max_model_error_m` (the tool axis by more than
  `clik.max_orientation_error_rad`). If a joint starts inside the 0.0333 rad margin, its starting
  value is the bound on that side for the whole plan. The ready trajectory starts from measured joints.
  Its target IK is seeded from the page’s recorded ready joints, or from rest.
  - `plan_op(op, *, base_from_page, q_seed, kin, motion, speed_m_s, from_arc_m=0.0, pen_down_at_start=False, lift_at_end=True, pen=None, surface=None, lean=TURN_TO_NORMALS, clear_m=None, check=None, design_points_m=None)`;
  - `plan_hover(op, *, base_from_page, q_seed, kin, motion, from_arc_m=0.0, pen=None, surface=None, lean=TURN_TO_NORMALS, look_m=0.0, design_points_m=None)`;
  - `plan_travel(*, q_seed, base_from_tcp, kin, motion, via=None)`;
  - `plan_lift(*, q_seed, direction, distance_m, kin, motion, speed_m_s=None, clearance_m=0.0, free_yaw=False, free_yaw_after_m=0.0)`;
  - `plan_touch(*, q_seed, start_base_from_tcp, direction, max_travel_m, kin, motion, prior_distance_m=None, speed_m_s=None, via=None, keep_contact_feed=False)`.
    For a tip-lag touch, the session requests guard mode 1 at the first TOUCH knot. The driver waits
    the configured 1.5 s after arming before evaluating the guard. A trip can end the descent early.
    Reaching the travel limit without a trip is a failed touch. For a probe touch the session arms
    the probe guard before motion.
- Helpers include `probe_travel_m(direction, prior_distance_m, motion) → float` (metres),
  `joins(op, tip, *, base_from_page, motion, from_arc_m=0.0, pen=None, surface=None, lean=TURN_TO_NORMALS, design_points_m=None) → bool`, and
  `to_knots(traj, rate_hz) → Trajectory` at the requested rate.
  For a continuation or resume, the executor uses the stroke planner's pen lean and surface when it
  checks whether the tip is close enough to skip the approach and its look or hover reading.
- `tatbot_motion.dispatch_drift(traj, q_measured, kin, motion, pen_down=None) -> {ok, joint_rad, tip_m, pen_down}`
  compares the plan's first knot with the measured joints;
  `ok` false means re-plan from `q_measured`. `blend_start(traj, q_from, kin, blend_s=0.5)` starts it from
  `q_from` instead, the offset faded out as a quintic; `hop_via(p_from, up_from, p_to, up_to, rise_m)` gives
  `plan_travel` the via points of one move up and over between two gauge holds. A goal sent from its start
  sends no knot before `ports.START_BRIDGE_S` (50 ms) but its last: JTC splines from the measured state to the
  first knot sent, and an arm one encoder count off the plan's seed crossed it in the 10 ms to the first
  100 Hz knot at 0.06 rad/s (0.4 rad/s on joint 3 at worst), on 20-40% of calibration goals (2026-10-22).
  `ArmIO` sends no goal whose first knot stands past `START_OFF_RAD` (0.02 rad) from the measured arm joints
  (`_start_off`; the arm holds): a view's goal planned before another client sent the arm to rest swung two
  joints 0.5-0.6 rad in ~60 ms (2026-11-19).

How `tatbot_motion` plans (the choreography of §4.4, ported from the retired `scripts/lib/pen_path.py`):
- Cartesian samples at `control_rate_hz` (400 Hz), a feed-forward velocity from their box-smoothed
  central differences, then damped-least-squares CLIK on Pinocchio. The solver uses the next sample's
  rotation step as angular feed-forward and the xArm model's posture target in the null space.
  On non-reading transits of a rotationally symmetric ("round") fitted tool (`config.is_round_tool`,
  failing closed for magnums, asymmetric handpieces, unknown tools, or prescribed `heading_deg`),
  CLIK can constrain TCP position and tool `+z` axis (`free_yaw=True` on `clik` and `plan_lift`,
  5-DOF task, 2-DOF null space on the 7-DOF xArm: elbow swivel and pen yaw) while keeping `joint7`
  within its guarded cable limits (`±108°`). `lift_plan` is always 6-DOF,
  so snag-guarded lifts (`_lift_clear`, `_withdraw`), touch lifts (`lift`), reading and per-op lifts
  (`lift_off`), and probe back-off never free yaw. `_retract` keeps the first `approach.lift_first_m`
  of withdrawal strictly 6-DOF (`free_yaw_after_m`) and frees yaw only above it, easing from the 6-DOF
  solve's joint velocity to the 5-DOF one's over `clik.FREE_YAW_RAMP_S` (0.25 s) so the handoff takes no
  one-tick velocity step, falling back to 6-DOF
  on `PlanError` or collision clearance refusal (e.g. `wrist_cube` or the D405 bracket nearing a link
  or keep-out). When tool yaw is free, `clear_view` `high()` uses 5-DOF `ready.solve_ik_5dof_seeded`
  directly and `_elevated_rest_move` falls back to 5-DOF when 6-DOF fails or is refused by clearance.
  When the nominal path approaches within one joint-limit margin of a guard, CLIK plans the same TCP path
  again from the original joints. On this pass, only joints near a guard contribute to the posture pull.
  The band is at least one tick of permitted posture motion wide. Each weight rises from zero at its inner edge
  to one at the guard. The projected pull fades with those weights and its total speed is capped at
  the model's posture speed. Every integrated tick must stay within the guarded range. A joint that
  starts inside the margin may use the posture pull to move back out.
- Pen orientation: tcp +z along −page z, spun as little as possible from the seed's tcp rotation
  (pen_path's `align(n_c → n) · R_c` on a flat page). A pen-up leg takes the shortest turn to the
  target orientation over its first chord, including for turns close to 180°, under the
  29°/s `approach.omega_max_rad_s` cap and the rotary budget
  (`approach.angular_accel_rad_s2`, 0.5 rad/s²).
- A refused direct first-hold plan falls back to the up-and-over approach. Only
  the initial overhead height margin permits an extra downward retry, bounded by
  the added margin. Later holds keep their three-step downward budget.
- A gauge hold after another (setup or check) is one pen-up travel up and over onto it
  (`tatbot_motion.hop_via`, `ArmExecutor._hold_travel`): a cubic Bézier leaving and arriving along the
  page's normal, its inner control points `touch.lift_m` out, 0.75 of that over the chord midway, under the
  pen-up speed caps and acceleration (`corners.pen_up_m_s2`, 100 mm/s²; a hop had its own 40 while the other
  pen-up legs kept 10: at 10 a 66 mm hop took 5.2 s, at 40 2.7 s, joint 3 back to one
  encoder count by the gauge's capture, 2026-10-25). A lift, a ~1 s stop at its top and a travel down were three goals and
  two more of the arm's stick-slip starts and stops (the tip 0.6-1.3 mm off its command at two to three
  times its speed): 8.4-11.5 s a hold on the 2026-10-20 tattoo, replayed as one 5.0-6.7 s, ~30 s and eight goals less
  a setup. It hops from the stand the last hold's travel commanded, the pen within 2 mm of it (`HOP_AT_M`:
  after half the tattoo's holds the arm had settled a joint an encoder count, up to 0.31 mm at the tip), and a
  hop a latch stopped goes on up and over from where it stopped. A hop the planner refuses, that would pass
  nearer the page than either end, whose pen turns, or from a pen moved off that stand lifts off the hold
  first and travels as before, its event saying why (`touch N: no hop from touch M (...): lifted off it
  first`); the last hold lifts.
- A tip below the standoff lifts straight off the page before any travel. With `pen_down_at_start` a
  tip within `dispatch_drift.start_tolerance_m` of the start (`resume_reapproach_m` when resuming from
  `from_arc_m`) joins the path pen-down; farther, it lifts and re-approaches.
- A plan over a joint-speed cap (0.375 rad/s pen down, 1.0 pen up) is slowed, leg by leg, and planned
  again (halving the scale when a retry sits on an accel-limited plateau where ticks do not grow or the
  peak ratio barely drops); it never ships over the cap. Once joint speeds fit, if damped-least-squares
  attenuation near a wrist singularity or steep flank still leaves the tip or tool axis trailing past
  `clik.max_model_error_m` or `clik.max_orientation_error_rad`, `plan._solve` scales down the lagging
  leg group within bounded retries (`clik.slowdown_tries`) and minimum-scale floors (0.05 pen up;
  at least 0.25 of the joint-speed-fitted scale pen down, floored at 0.05) and re-solves without
  relaxing any tracking, joint, or depth limit. Both slowdown loops clamp each group's scale against
  `0.9 * timelaw.MAX_TICKS` so retries never overflow the planner's tick limit. Version 2 programs execute `tool_change`, `dip` and `stroke` ops (`pause` ops are refused); a `dip` is planned by `tatbot_motion.dip` and run by `tatbot_session.cap` (§6).
- Touch: settle 0.5 s at the start, 10 mm/s (`touch.fast_m_s`) to `touch.slow_above_m` (10 mm) short of the
  prior (`PHASE_DESCEND`; empty when starting at `touch.start_above_m`, also 10 mm), then 0.2 mm/s
  (`touch.slow_m_s`, `PHASE_TOUCH`) up to `max_travel_m`, with no wiggle (`touch.wiggle_amplitude_m` is 0: a
  wiggling tip slips on compliant surfaces). A joint-speed retry lowers both descent caps for a page touch.
  Without a prior the slow leg is capped at `touch.search_m` (25 mm).
- `tatbot_bridge.page.world_from_page(world_from_target)`.
- `tatbot_session.ports`: what `ArmExecutor(node, io, kin, motion, stack, repo, *, clock=None, sensing=None,
  planner=None, surface_source=None, wrist=None)` reaches outside itself. `ArmPort` (`ArmIO`'s members), `NodePort`,
  `Clock{now, utc, sleep, wait}`, `Sensing{wrist, ready(arm), gauge(q, tcp, prior, *, curved, count, name="") -> GaugeRead | None}`,
  `WristPort` and `SurfaceSource`; the
  `Event.KIND_*` and `Phase.PHASE_*` values of the messages (a test pins them); `WallClock`, the rig's and
  fake hardware's clock; `goal_points` and `goal_tag`. No ROS and no OpenCV: the executor imports
  without either. The injected clock times goal deadlines, page waits and ledger rows.
  With `hardware: sim`, `arm.RosClock` reads the simulator's `/clock`. Event and
  safety messages take the node's ROS stamp. Console timestamps and file ages use system time,
  and the tracking worker measures elapsed time on monotonic clocks.
- `tatbot_session.drawrun`: the node's draw run, step by step: `check_program`, `build_executor`,
  `wire_guard`, `draw` (the outcome), `write_page_and_drawn` and `fixed_page`.
- The simulator (`python/tatbot_sim2`, `tatbot sim2 run`) drives this executor two ways and compares them: in
  process through `tatbot_session.sim` (private), and as this whole stack in a sim lane with `hardware: sim`.

### Developer tests

To check a ROS package change, run from the checkout:

```bash
nice -n 19 scripts/check ros
```

This builds the ROS workspace in its external colcon cache, then runs
`ros/*/test` with the ROS interpreter and `-m "not slow"`. The run includes
the standalone relay and machine-supply tests. Session, calibration and the
remaining Python tests run concurrently alongside the hardware gtests in CTest.
The cache holds a `pytest.xml` for each group under `build/tatbot_session/`,
`build/tatbot_calib/` and `build/ros-unit/`. The gtest reports live under
`build/tatbot_hardware/test_results/`.
`scripts/check --full ros` adds slow session scenarios and the mock, fake and
sim bringup launches. Bare `scripts/check --full` includes the full ROS tier.

In an already sourced **scratch** workspace, the session-only commands are:

```bash
python3 -m pytest -q ros/tatbot_session/test --durations=0
python3 -m pytest -q ros/tatbot_session/test -m "" --durations=0  # every session test
python3 -m pytest -q ros/tatbot_session/test -m slow --durations=0
```

The default includes one shared mock graph whose square draw takes the real
Draw action through its stroke's gauge hold, a fitted cylindrical surface, a
completed stroke, MCAP/ledger/SVG output and runtime evidence. The test checks
that curved setup skips wrist locate. The fixture supplies a noiseless cylinder
mesh read by the production `TruthGauge`. View selection has its own tests in
`test_session_inspect`. The program contract test in
`scripts/tests/test_ros_program_contract.py` checks refusal of a legacy
`pause` op.

`slow` retains fake-driver e-stop/continue/land, cancellation during a touch,
trim continuity, landing/waking and cartridge-swap lifecycle scenarios,
crash/resume, complete truth-surface simulations and live-controller clock
parity. Bringup's mock/fake whole-launch checks also carry that marker and
run in the full ROS tier. Each lifecycle scenario starts a fresh controller;
the paired draw checks wake recovery after its second side lands, using that
same controller and its carried state.

Coverage stays at its owning boundary: shared quaternion conversions are tested
in `tatbot_description`, page correction and trim in session geometry, and
charge boundaries in the pure charge tests. Compiler schedules pass through the
actual executor to check dip agreement and changed scales. The in-process
truth-gauge setup owns its mesh/surface checks; its sensor test loads the
configured factory. The mock Draw owns ROS setup integration, so another
fake-driver graph need not repeat the cylinder fit. The skin-watch trim sweep
and message cases own the keys matrix.

Unit fixtures advance camera settling and marker-watch deadlines through their
injected test clock. The delayed-acceptance test advances the controller's
five-second deadline and cancellation grace without sleeping. Sensor-only and
pass-count cases prepare only the data they read. Batch repeatability, goal logs
and episode/controller agreement belong to the actual simulator batch tests
(`scripts/check sim2-core`); the session suite keeps the truth-surface setup and
pass-count output cases. Posture search uses one fixture to exercise each
independent refusal and selection of the next clear view. The curved-marker
matrix covers every pair of radius, direction and marker-set values without
repeating their full Cartesian product. Clock behavior is checked through
execution and deterministic batch runs; filesystem timestamp age checks may
use the wall clock.

All acceleration lives in `test/`: temporary motion YAML (zero settling and
faster travel on mock hardware), fewer synthetic camera frames and
a test-only node entry point that refuses physical hardware. Prepared programs
bind that same motion configuration, so their recorded motion digest is the
one they draw with. Fake-driver contacts keep the original quasistatic speed and settling:
their trip-confirmation and plane-accuracy assertions depend on that model. Only
their descents are shorter: they start nearer the fixed page and plan a shorter leg.
Production tuning and interlocks are unchanged. Graphs share a router
and controller per module where state permits; each has a private domain,
loopback router with multicast disabled, and scratch logs. Teardown stops its
clients before its router. `scripts/check --full ros` relies on that isolation:
each `test_*_e2e.py` module runs as its own pytest and the rest of the session
suite as one more, beside `colcon test` of every other package, so the tier
takes about as long as its slowest module. A new e2e module must keep its graph
private the same way. An unmarked session test over 60 seconds fails the job.

### Runs

`tatbot_session` creates one run per `Draw` goal (`ros-draw`) or `Touch` goal
(`ros-touch`) through `$TATBOT_REPO/scripts/lib/tatbot_runlog.py`
(`init(workflow, attach_logging=False, prune_first=False)`, `finalize`). It lives at
`~/tatbot-logs/ros-draw/<run-id>/` and holds:
- `meta.json`, with the deployed `revision` (`repo/REVISION`: sha and dirty
  flag), the program sha, tool, TCP, trim, page pattern id, registration sha,
  e-stop source and hardware (the `ros-stack` run records the same revision);
- `console.log`, `run.jsonl` (each attempt, a resume included, logs a `stack_run` row naming the ros-stack run whose flight log and controller read-back it ran under);
- `program.json`;
- `ledger.jsonl` (the format is in `tatbot_session/ledger.py`: `sent`, `done`,
  `aborted` with `arc_m`, `skipped`, `decision`, `page`, `page_aborted`, `dip_phase`, `pen_trim`, `dip_scale`, `depth_hold`; each row's
  `t` in Unix seconds and `t_clock` on the session's clock);
- `goals.jsonl` with `session.goal_log`: every goal as sent (op, tag, the clock's
  time at sending and the goal's start, its knots);
- `page.json`, with the page poses used and the touches;
- `bag/`, an MCAP (`ros2 bag record`, started by the session and stopped with
  SIGINT) of `/joint_states /tf /tf_static /robot_description /tatbot/events /tatbot/safety
  /tatbot/page /tatbot/goals`, the `Draw` feedback and, per arm, `/<arm>_arm_controller/controller_state`, the
  `follow_joint_trajectory` feedback and status, `/<arm>_safety_controller/gpio_states` and `/tatbot/ee/<arm>`
  (`names.bag_topics`).
  A resumed run (`Draw.run_id`) appends to its ledger and records `bag-2/`, `bag-3/` and so on;
- With measured lines, the writer produces `drawn.svg` and attempts
  planned/drawn pass counts (`passes.json`, §4.5). The SVG overlays FK of
  the measured joints sampled at 20 Hz during pen-down stretches on the plan in page millimetres.
- With timed stroke samples it also attempts `dose.json`, summarizing estimated
  commanded and measured-path pokes in nominal 1 mm arc bins (§4.5).
- `wait.jsonl`: Wrist attempts during a fresh set-up wait, including unread
  attempts, and the camera that ended the wait (§4.4).

### Wrist gauge hold records

Each gauge reading in `page.gauge` carries a zero-based `setup_index`, `touch`,
`side_step` and `height_step`. Both step indices are zero on the
`first_attempt`. An exposure that found no skin appears in `page.gauge_unread`
with its time, target and step indices. Older runs can omit these fields.

With a fitted skin, `skin_tilt_rad` is the angle of the patch relative to the
field in use at exposure. `skin_gap_m` is its signed median normal gap within
the fitted extent. `nearest_hold_m` measures from the corrected gauge point in
page XY to the nearest earlier hold supplied to the fit. Insufficient support
gives a null measurement. `prior` is the gauge's page pose. `base_from_page`
is the pose used to compare the patch with `page.surface` of the same setup
and `field_index`. Height retries and sideways steps keep separate readings.
A completed print read adds `print_support` per camera with its decoded and
fitted marker IDs, the weaker-axis standard deviation of their printed centres,
and the radius when a curved marker fit supplied one. Agreeing print reads
carry `print_delta` with the median step and turn against earlier reads and
the last offset and time already measured by the overhead watch. Disagreements
carry these measurements in the existing `hold_apart` record. Filter inputs retain
their sequence in `track-readings.jsonl`.

For a first read with a patch, `first_patch` names a file under `hold-patches/`.
It holds the read pose, base-frame points on a 20 µm grid and, when available,
the field coefficients, extent, stiffness and fitted camera turn. Points at the
extent boundary retain full precision. `tatbot_session.hold_record.load_patch`
returns the points and their distances in page XY to the nearest sample in the
gauge patches supplied to the previous fit, rounded up to the same grid. The distances are absent before
a fit or when its source patches are unavailable. The first patches together stay below
1,000,000 bytes across setups and resumes. A busy writer can leave a null path.
A budget limit, write failure or interrupted process can leave a named file absent.

A hold that stops a setup keeps the discarded page, its existing `hold_apart`
entries and the stop reason in a `page_aborted` ledger row. The row carries
the stop time. It is appended with the next placed page, or at run export
after releasing the arm. Resume and progress readers use placed pages and
stroke progress rows. The draw bag omits wrist colour and depth. The
`touches/gauge-*` camera bursts still contain the latest write for each touch.

### Camera-to-controller pipeline timing

`session.pipeline_timing: true` records `pipeline-timing.jsonl` for each Draw
attempt, independently of the large `session.goal_log` knot log. Producers use
a bounded background queue; they do not wait for disk writes. Timing metadata does not feed control decisions; existing trajectory
validation, motion limits and interlocks remain in place.
Dropped events, writer failure, crashes and uninstrumented resumed attempts
leave explicit incomplete recording or coverage. Disable with
`session.pipeline_timing: false`. This is available in the ROS session node;
the batch simulation driver does not fabricate camera or controller feedback.

    tatbot ros timing /absolute/path/to/ros-draw/run
    tatbot ros timing /absolute/path/to/ros-draw/run --json
    tatbot ros timing /absolute/path/to/ros-draw/run --write

The report runs offline with the standard library. Draw completion writes
`pipeline-timing-summary.json`, `pipeline-timing-report.md` and a
`pipeline_timing` summary in run metadata. The existing `draw_timing` total
remains unchanged. `--write` regenerates the two reports from retained evidence.

Each wrist reading retains color/depth frame numbers, raw sensor timestamp
values and clock domains, and host frameset-receipt time. Pooled readings keep
their entire capture window. Worker submit/start/end, filter application,
filter snapshot, plan creation, goal send/accept/result and controller feedback
carry unique attempt-scoped identities. A reused preplan keeps its original
snapshot; a rejected or held fit does not refresh its sources. Goal records
retain the existing trajectory tag for association with the stack's flight log,
and acceptance retains the ROS goal UUID. Late callbacks cannot join a later
attempt. Feedback is kept at its first sample and at most once per second
during drawing, including the first drawing sample.

Each attempt records its hardware mode; mock/fake measurements are labelled.
All robot-pipeline durations use the session clock (host monotonic on the rig,
simulation time under `/clock`). Worker execution and planning wall durations use host
monotonic time. Worker execution includes frame retention and fitting; the
existing `fit_s` in `track.jsonl` isolates fitting at its original precision. Raw device timestamps and ROS feedback header stamps are
retained for diagnosis and are never subtracted from another clock. Reports
separate session clock domains instead of pooling simulated and real latency.
Frame age starts at host receipt, not exposure; feedback receipt is an upper
bound on its controller publication time. Neither SDK command-application time
nor physical contact time is measured. Unknown values remain null, not zero.

Causal attribution currently covers the newest applied measurement per known
camera in an in-plane `PageFilter` snapshot. This is not the age of every filter
state. Rigid surface follows, gauge/profile geometry and overhead inputs are
not yet attributed; plans without this lineage remain visible in coverage.
The oldest-camera age is unknown if any contributing camera lacks a usable
receipt timestamp. Use these diagnostics to investigate timing; they add no
freshness gate or permission to change drawing behavior.


`console.log` holds every event line. `tatbot_session` reads one parameter,
`stack`: the effective `stack.yaml` that `stack.launch.py` writes into the
`ros-stack` run. The repo is `$TATBOT_REPO`.

Retention (`config/runlog.json`) takes a `ros-draw`, `ros-touch` or `ros-stack` run in two steps: past
`media_days` it loses the `media` paths that row names, its bags and flight log among them, and `meta.json`
records `media_pruned_at`; its text stays until `keep_days`. `stack.launch.py` prunes all three as the stack
comes up, never as a draw or touch starts. A `KEEP` file in a run directory pins the whole run.

### CLI

| Verb | Tier | Does |
|---|---|---|
| `tatbot ros deploy [--no-build] [--units] [--clean]` | remote | rsync + incremental colcon on the `ros` node, and the Rerun bridge's isolated SDK in `rerun-sdk/` (§12); `--units` installs the systemd units; a build of tatbot_interfaces, or a clean one, lands and stops a running stack first (exit 6 while a draw, touch or calibration runs) |
| `tatbot ros up [--hardware] [--config] [--estop] [--relay-addr] [--page] [--pattern ID] [--surface] [--no-touch] [--rerun] [--hold] [--probe]` | remote | `--pattern` names the print to draw on by its pattern id or the hex digits its sheet prints, resolved against the prints installed on the ros node (refused when none or several match); lands a running stack's arms (as `down`), writes `stack.env`, restarts the router and the stack, prints the effective hardware, e-stop and page (flags over `stack.yaml`) plus pattern and surface when supplied, and a note when a real arm runs with `estop none`; refused (exit 3) when the running stack sends no SafetyState while a driver may hold an arm (§8); a lane on the ros node runs the Rerun bridge only with `--rerun`. A sim lane starts its container with Rerun off and writes `hardware=sim lane=<lane> config=<path>` to `TATBOT_ROS_EFFECTIVE` |
| `tatbot ros down [--router] [--hold]` | remote | prints each arm's landed/latched state, lands every arm that has not landed and reports no controller error (`client land`; hardware fake or real), then stops the stack; a failed landing leaves it up; refused (exit 3) when the running stack sends no SafetyState while a driver may hold an arm (§8); `--hold` stops without landing |
| `tatbot ros status` | sensor | revision, what the stack runs with (`TATBOT_ROS_EFFECTIVE`), the xArm (`arm`), units, `stack.env`, newest run, 2 s of the page on the bus (`page_watch`), `SafetyState` per arm (`client status`) |
| `tatbot ros station [--against]` | sensor | the station in an arm's frame, measured now from the palette's palette tag, never a stored pose |
| `tatbot ros page [--seconds]` | sensor | the stencil page as the overhead tracker sees it now: measured or lost, its pose in the arm's base, and how far it stands from the page the newest set-up placed; moves nothing |
| `tatbot ros cartridge status\|fit [TOOL] [--instance]` | remote | record the cartridge in an arm's mount on the ROS owner, or show it and what was measured with it |
| `tatbot ros register [--adopt] [--plan-only] ...` | motion-auto | register an arm to the overhead D555: wrist-tag holds the stack drives, one PnP, gated adoption |
| `tatbot ros setup [--pattern ID] [--surface] [--from STEP] [--heading-deg] ...` | motion-auto | register, the D555 again through the wrist, station touch, page set-up, then land |
| `tatbot ros chain RUN [RUN ...]` | offline | what an arm's registrations leave: the wrist tags' seat and the joints' offsets, scored held out |
| `tatbot [--ee-tool ID] ros calib cartridge\|run\|sweep\|height\|wristcam\|gauge\|overhead\|swap\|apply [--run ID] [--attitudes LIST] [--heading-deg DEG] [--station-only] [--across-only] [--derive-gauges] [--pattern ID] [--camera ROLE] [--adopt]` | motion-auto | `run` checks the fitted tool's probe model before the opening station fix and wake. It fits a tip candidate from station touches. `run --station-only` takes the station touch alone. `apply --run ID` adopts a candidate. `sweep` measures the tip from joint-7 turns and tilts under the palette camera (§7). After a cartridge change, `swap` measures the tip with the wrist cameras. `cartridge` first adopts the palette sweep's across-axis tip, then calibrates the wrist gauges at that tip (§6). |
| `tatbot [--ee-tool ID] ros compile ARTWORK [ARTWORK ...] [--speed MM_S] [--inks FILE] [--at X,Y] [--width MM] [--stencil DIR] [--max-segment-s S] [--max-stroke-mm MM] [--min-stroke-mm MM] [--join-mm MM] [--mark-width-mm MM] [--keep-region='X,Y;X,Y;...'] [--after PROGRAM]... [--wiped] [--allow-borrowed-dip] [--allow-marker-loss] [-o DIR]` | offline | Prepares acquired Artwork/2 files as layers. `--stencil` places them on the generated print and counts the markers left readable (§4.2). Repeat `--after` once per prior program, oldest first. `--wiped` applies to the last one and requires `--after`. `--out` is an alias for `-o`. |
| `tatbot ros draw PROGRAM [--from-op] [--resume RUN] [--sheet-at=X,Y] [--no-inspect] [--hold] [--no-wake]` | motion-auto | `--sheet-at` makes the sheet of the print nearest that point (mm in the arm's base) the page first (§4.3); wakes a landed arm with `client wake` unless `--no-wake`; copies the program to `inbox/` and runs `client draw` there; a complete draw is inspected, then landed (controller idle) unless `--hold` |
| `tatbot ros touch [--start X Y Z] [--direction] [--probe] [--move] [--sheet-at=X,Y]` | motion-auto | Set up the page. A flat page uses five gauge positions or three contact positions. A curved stencil page uses the overhead, returns a plane with no contacts (`tripped=false`), and requests a move to rest. Its holds occur during drawing. `--sheet-at` selects the nearest sheet. `--start` requests one touch or move. |
| `tatbot ros jog --joint N --delta D [--speed]` | motion-auto | `client jog`: a quintic move of one joint in controller order (rad) from its measured position through the JTC, 0.02 rad/s peak by default; prints the tip displacement and the latch state; returns 1 if the trajectory controller reports an accepted, executing or canceling goal. |
| `tatbot ros inspect [--run] [--frames] [--poses]` | motion-auto | hover the wrist camera over the newest drawing and write page-frame views with the plan overlaid |
| `tatbot ros views --label NAME [--points='X,Y;...'] [--run ID] [--frames N] [--depth] [--fetch DIR] [--hold] [--no-wake] [--overhead] [--no-wrist] [--hover-mm MM] [--overhead-pages PRINT [--sheet-at=X,Y]]` | motion-auto | `--overhead` captures the D555 image first. Wrist cameras photograph points on the named or newest finished page set-up. With `--overhead-pages`, they use every detected sheet of that print, or just the one nearest `--sheet-at` for this capture. Omitting `--points` targets sheet centres in that mode and takes a wrist view from the current pose otherwise. Both page sources use `page.inspect.closeup_hover_m` unless `--hover-mm` is given. Each approach pose and wrist range is checked before motion. Wrist captures land afterward unless `--hold`. Use `--overhead --no-wrist` for the D555 alone. Frames and `views.json` go to `~/tatbot-logs/ros-views/NAME`, copied locally with `--fetch` (docs/lab.md). |
| `tatbot ros decide continue\|land\|skip\|redraw` | remote | `client decide` |
| `tatbot ros cancel` | remote | cancel draw/touch goals with the arm holding |
| `tatbot ros palette status\|load [SLOT=INK ...] [--level-mm SLOT=MM]` | remote | read or declare what each palette cap holds and its measured ink level (§6) |
| `tatbot ros logs [last\|list\|show\|tail] [RUN] [--workflow]` | offline | `tatbot-logs` on the `ros` node (`ros-draw`, `ros-touch`, `ros-stack`, `ros-station`, `ros-calib`, `ros-register`, `ros-chain`); `ros-cli` runs are read on this node, where they were written |
| `tatbot ros relay-install [--dest HOST:PORT ...] [--bind ADDR] [--probe] [--machine] [--keys]` | remote | copies the relay and the udev rule over ssh, installs the rule and `tatbot-estop-relay.service` (source: `stack.yaml` `estop.relay_gpio`) on the `estop-relay` node; its readers default to the ros node and, with a relay profile e-stop, every `estop` node |
| `tatbot ros timing RUN [--write]` | offline | camera-to-controller timing and observation lineage from a local drawing run (Camera-to-controller pipeline timing) |

The global `--dry-run` prints each plan, with the backend's own dry run as
`plan` notes: every ssh, rsync, colcon and systemctl command. Exit codes: 0 ok,
2 usage (a missing program, `--estop udp` without a relay address), 4 no
single `ros` node in `config/nodes.json`, 5 the node is unreachable, otherwise
the remote command's own code. A `draw` given acquired `artwork.json` compiles
it locally first. On the `ros` node,
`ros2 run tatbot_session client {draw,touch,jog,inspect,views,decide,land,wake,cancel,status}` is the same
client.

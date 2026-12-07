---
summary: Public vision pipeline and timestamp contract
tags: [vision, cameras, replay]
updated: 2026-11-23
audience: [dev, contributor]
---

# Vision

`rust/visiond/` ingests camera streams, records synchronized frames, and
supports replay with the shared URDF. It is designed so downstream code can see
which profile and timestamp domain produced a frame.

## Frame contract

Each capture record should identify the device, requested and active profile,
timestamp domain, sequence number, calibration revision, and dropped-frame or
transport warnings. A consumer must not silently substitute a profile or
calibration.

RealSense capture accepts `yuyv`, `rgb8` or `bgr8` for color and `z16`
for depth. Both profiles must request a whole number of frames per
second. A ratio such as `60/2` requests 30 FPS. When visiond
checks the active profile against the request or a calibration bundle,
`60/2` and `30/1` match exactly. A fractional rate such as `30000/1001`
fails RealSense configuration validation.

In either `depth_controls` or `color_controls`, a manual `exposure_us`
requires a finite, positive value and `auto_exposure = false`. An explicit
`gain` must be finite and may be zero or positive.

The synchronizer waits until every configured sensor has a buffered frame
before looking for a match. Each emitted set contains one frame per sensor.
Its `timestamp_ns` is the earliest included timestamp, and `maximum_skew_ns`
is the span from earliest to latest. This span must be within
`sync.max_pairwise_skew_ms`.

Live synchronization uses `normalized_unix_ns`, then `source_ns`, then a
positive `host_unix_ns`. When `source_ns` is selected, live synchronization
and the pairwise recording report require matching `source_domain` values.
Frames normalized to Unix time can be compared across source domains.
The pairwise recording report also accepts
`pipeline_pts_ns` as a final fallback. It compares samples on the same time
basis and reports the signed offset from each reference to its nearest sample
in the other recording. The earlier sample wins an equal-distance tie.

Each frame gets a new payload file. If its filename already exists, recording
returns an error before changing the payload or appending to `frames.jsonl`.
Recording requires single-component sensor names, and replay refuses
`payload_file` values that contain path separators or `.`/`..` components.
Replay checks each payload file's byte count and SHA-256 against `frames.jsonl`
before decoding it. For a `.jpg` payload, the recorded pixel format can be
JPEG, BGR8, RGB8 or Y8. Builds with `rerun` or `zenoh` decode the JPEG into
that format (or RGB8 when recorded as JPEG). Other builds return the encoded
JPEG. Replay scales YUYV in two-pixel groups and checks that the resulting
pixel width fits the stream profile before allocating the resized frame.

Rerun session metadata records the visiond build's source commit. Set
`TATBOT_SOURCE_COMMIT` at build time to supply it explicitly. Otherwise,
the build reads Git HEAD and refreshes the stamp when the checked-out branch
advances, including in a linked worktree.

### Robot, camera and simulator coordinates

The legacy robot-world JSON field `world_from_base` means
`world_from_URDF_root`: the solver's FK already includes the fixed arm mounts.
Use `scripts/lib/robot_world.py:root_from_world` to invert it, and require the
registration's `calibration_id` to match the camera data being transformed.
The calibrated camera pose in the robot scene is
`root_from_world @ world_from_camera`. A consumer expressed in the xArm
arm base additionally applies `base_from_root`, derived from the URDF.

`root` and `rig_center` sit at the aluminum frame's centre. With +X forward
and +Z up, the xArm base is at Y=-0.2675 m. Fixed frame mounts are relative to
`rig_center`. Never move the frame to compensate for a bad registration; replace
the registration and any derived surfaces instead.

Fixed camera bodies in Rerun follow those measured optical poses. The URDF
supplies the body-to-optical geometry, not their measured rig mounting poses.
The calibration producer owns `world/calibration/camera_models`; arm producers
omit these fixed bodies, avoiding competing static transforms. Bodies without
a matching calibration are omitted. Articulated wrist camera geometry remains
on its arm's joint chain.

`tatbot live cockpit` uses the current local registration to place world-frame
tracking axes in the URDF root. Use `--robot-world FILE` to select a registration.
An absent or mismatched registration makes the robot-root tracking geometry
unavailable. The cockpit clears the previous 3D skeleton and continues drawing
confirmed joints on the overhead colour image when its pixel scale is available.
A malformed measured skeleton with a valid body ID clears both views and
records the reason at the sample time. The standing cockpit service uses the
subscriber’s `--camera-world` flag to draw the axes in the published camera frame. Raw camera previews remain in sensor axes.
Python FK refuses unknown links instead of substituting the root origin, and
resolves mimic joints from their driven joint, multiplier and offset.

## Developing the pipeline

```bash
cd rust/visiond
cargo test
cargo test --locked --features fiducials --lib fiducials::tests
cargo build --release
```

Use fixture streams or recorded data for tests. Keep live addresses, camera
identifiers, credentials, and calibration snapshots in private acceptance
records rather than in this page.

## Calibration

Tool-tip calibration on the demo rig is the ROS 2
stack's station probe (`tatbot ros calib run`).

On the demo stack the D555 is the only fixed camera, so its colour optical
frame is the world. `tatbot ros calib overhead` measures an arm in
it through the wrist D405, and is the registration the stack adopts:

- one D555 frame with the arm at rest, the wrist's holds over the palette's
  tag, and its views of the fiducial tile on the holder (straight-down where
  reachable, else oblique);
- palette-tag corners and available tile corners placed in the arm base by the wrist's
  forward kinematics, with the tile fit by bundle adjustment using D405 depth as a
  prior. Shared corners are fitted to where the D555 sees them, together with the
  wrist's depth of the scene on the D555's own;
- each region (the station, the holder) left out and predicted by the other:
  one region alone misses the other by about ten millimetres, so both are
  measured. A tile the D555 cannot read (the 12 mm forearm tile) has the
  holder's views aimed at the page the overhead tracks, and the holder rests
  on the wrist's depth there and on that tracked page's place: about 0.4-0.5°
  from the silicone tile's registration, where the cube's is about 2°, and
  the print within about 5 mm of where the wrist finds it. The silicone tile
  on the holder remains the better registration.

For the session wrist camera, a gauge whose `measured_with` matches the fitted tool
supplies the pen axis and tip in camera coordinates. Overhead reconstructs the mount
from those, the current TCP and the gauge's recorded hand-eye rotation about the pen
(falling back to the URDF rotation for gauges without `mount_from_camera`). A missing or
nonmatching gauge selects the URDF mount.

`tatbot ros register` locates the xArm using the cube on its end effector.
`tatbot ros setup` uses it for the initial registration, then refines the
camera pose from the wrist observations with `tatbot ros calib overhead`.

With a rest-pose estimate, setup requests 40 holds across four candidate heights.
The planner selects distinct poses where it predicts the D555 can see a wrist
tag. Standalone registration without a prior starts from a fixed grid of 27
candidates (three tool attitudes at each of nine positions). Setup also uses
this grid if the rest-pose estimate fails. The grid skips poses the arm cannot
reach upright and clear of itself. If fewer than 12 distinct grid poses qualify,
registration exits 3 before the first move.

The D555 owner captures a hold when the measured tool is within 5 mm and 2° of
its target. If any joint moves more than 0.002 rad between the readings before
and after capture, the fit excludes that hold. Each retained corner pairs an
image point with its position in the arm base, computed from forward kinematics
and the measured tag layout. Registration fits each detected tag’s outer edges.
On recorded D555 wrist-tag images downscaled to about 23 px per tag, OpenCV’s SUBPIX refinement left some
corner coordinates on whole pixels in both 4.6 and 5.0. On synthetic 20–26 px
tags, OpenCV’s AprilTag refinement had a mean offset of about +0.45 px in each
image axis. The transform is solved by PnP, and sightings far off the fit are dropped.

The camera bundle holds the D555's colour entry and the aligned depth entry at
identity, with the optics the camera reports. A later run reuses the bundle
while the camera's profile, lens model, coefficients and serial are
unchanged, since thermal focal drift is not a new camera.

`--adopt` installs a result only when it passes its gates: tags seen from at
least 12 distinct poses (holds within 3 cm and 15° of each other count once),
every seen tag observed from at least 3 of them, a corner residual median of at most 2.5 px
(p95 6 px) in a 640-wide image, scaled with the colour stream's width (5 px
and 12 px at the D555's 1280x720), and no single view moving the arm more than 5 mm or 0.5° when
left out. Holds that repeat one pose fit that view closely and leave the arm
anywhere else unmeasured. The owner then restarts so its frames carry the
bundle. A new bundle is a new world: the arm is registered again in it.

`tatbot ros chain <run-id>...` compares the rigid model with a fitted cube
seat. For one registration, it leaves each hold out and predicts its corners
from the other holds. For multiple registrations, it leaves each run out of
the seat fit, then fits the held-out run's camera pose to that run's own
corners. The score is the median of the per-hold or per-run median corner
errors. It projects corners with each registration's saved
`calibration.json`. For a run without that file, it uses the first hold
that recorded camera intrinsics. The xArm URDF already carries the controller's
per-unit kinematics. The chain report does not fit additional joint offsets
for this model. It writes a cube layout candidate in `wrist-layout.json`.
Trackd requires a calibrated layout in `config/xarm_cube_tags.json`, which holds
the calibrated xArm cube layout. After
adopting a calibrated layout, repeat any registration made through the
previous layout.

## Stock wrist camera geometry

Each wrist D405 sits in a stock D405 case, chained from the case to its
`<prefix>_color_optical_frame` and `<prefix>_depth_optical_frame`.
In `urdf/xarm7.urdf` both cases ride `link7` in the dual-D405 bracket's carriers,
across the pen from each other, named after their cameras:
`xarm/realsense2_*` and `xarm/realsense1_*`. These poses are nominal CAD
geometry, not a measured correction. Each case is its own collision mesh and
each camera link carries a box for the body and a cylinder where the cable
leaves the case, so the arm's self-collision guard and the station clearance
checks see the cameras.

The camera registry binds `wrist_1` (D405-1, the session's) and `wrist_2`
(D405-2) to the xArm. Two cameras on one arm must name distinct optical frames.
`tatbot vision capture once DIR` stores direct captures on the native depth
grid. With `--from-owner`, the depth pixels lie on the
colour grid, but each Z16 value still measures Z along the native depth axis.
To reconstruct a point in colour optical coordinates, use the colour ray and
the depth-to-colour transform from `alignment_calibration` in
`owner_profile_<role>`. Placing the point in the scene also requires the
camera mounting transform, joint readings at exposure time and the robot-to-scene
transform.

Both xArm bracket mounts remain nominal CAD geometry (`urdf/xarm7.urdf`).
Locate views and gauge holds read `wrist_2` beside `wrist_1`
(`page.locate.cameras`), while `page.track.cameras` and
`page.track.fallback_cameras` both default to `[]` on the rig until a measured
hand-eye offset (or rig-verified paired-hold check) brings both cameras into
agreement. When opted in via `page.track.fallback_cameras`, a further wrist
camera is polled only as an observable-only fallback during `while_drawing`
when the session camera yields no accepted moving pose (no `PageFilter.add`),
and activates on a page only when at least 2 distinct paired accepted holds
have `max_dist_to_median <= 1.0 mm` in XY offset.

When the arm retracts from a stopped stroke to wait for the sheet to be still
(`_retract_for_setup`), the frames taken while the stroke drew that are still
with the grabber or the workers are dropped unread (`Tracker.drop_unread`),
their count said in one page line. None is logged after the wait: they were
taken on the page before the stop, which the fresh set-up does not keep.

`tatbot vision depth compare` filters retained wrist captures. After the
invalid-depth and temporal filters, it compares surviving horizontal and
vertical neighbors. It measures each depth step in Z16 counts, then applies
the capture's depth scale. A step greater than `depth_edge_mm` (5 mm by default)
rejects both pixels. The report counts each rejected pixel once, even where
edges meet. The final filter removes pixels with no surviving neighbor.

For each filter candidate and camera, `temporal_mad_p95_mm` is the 95th
percentile of the surviving pixels’ temporal median absolute deviations.
With `--ground-truth truth.npz`, supply a depth array in metres named
`depth_m_<role>` on each camera’s capture grid. Where a pixel survives and
its truth is finite and positive, `absolute_error` reports the sample count,
the median signed error (filtered depth minus truth) and the 95th percentile
of absolute error, both in millimetres.

## Live viewer

Every live workflow (`tatbot live cockpit`, which subscribes to what the camera
owners publish on the bus, and the ROS 2 stack's Rerun bridge) streams into one fleet Rerun viewer (a
headless server on the `rerun-server` node; operator nodes attach windows) rather
than opening a viewer of its own:

```bash
tatbot viewer start            # on the server node: gRPC server on :9876 (+ web :9090)
tatbot viewer open             # attach a capped window on this node (--memory-limit 4GB --fullscreen on the station)
tatbot viewer status           # server, window, version, and the web viewer's ?url= address
tatbot viewer reset            # send the fixed blueprint again: every window drops its own edits
tatbot viewer view file.rrd    # stream a recording (.rrd) into the fleet viewer
tatbot viewer install          # on the server node (sudo): the server unit and its load monitor
tatbot viewer station-install  # on the station (sudo): its load monitor
```

### Window lifecycle and network path

`viewer open` runs the window as the transient user unit
`tatbot-viewer-window`: the viewer drops its oldest rows at `--memory-limit`
(default 1GB), and the unit's `MemoryMax`, the cap plus 1 GiB, is the hard
ceiling. A window that already runs is left alone, so the station's launcher
can call it every time; `--restart` closes it first, to open it with a new cap
or on a new path. A Rerun window never reconnects to a fleet viewer server
that restarted, so the unit keeps it on its server: after 15 s without a
connection, or without the server answering, it closes the window and opens it
again once the server answers, at the same address and behind the window that
has the focus (the fullscreen demo page in front). The new window receives the server's buffer like any other,
which is small just after a restart. A window that closes by itself ends the
unit, except the fullscreen demo page, which comes back; `tatbot viewer stop`
closes it for good.

Once the window maps it is maximized, or with `--fullscreen` made fullscreen
(no title bar, no GNOME top bar) and brought to the front, so the station's
demo page opens over its agent terminal and the operator alt-tabs to the
agent. Both are EWMH requests to the X11 window manager, no key typed; a
running window asked for again with `--fullscreen` comes to the front too, and
nothing happens off X11.

`viewer status` prints the browser form,
`http://<server>:9090/?url=rerun%2Bhttp%3A%2F%2F<server>%3A9876%2Fproxy`,
with the server's rig address from the fleet map; it needs nothing installed
on the viewing machine.

A window pulls the heaviest stream on the rig, and the server may share its
rig port with an arm controller, whose command packets then wait behind each
depth chunk. A node with a direct cable to the server dials the server's
address on that cable instead: the server's `links` entry in the fleet map,
keyed by that node's role (`{"links": {"station": "<address>"}}`). The cable
is used only while the kernel routes its address out another interface than
the rig address and the server answers there within a second; otherwise the
node dials the rig address, so a dead cable never costs the window. Producers
on that node (its load monitor) follow the same rule. `viewer status` says
which path the window rides (`direct link to the station over <interface>` or
`rig LAN over <interface>`, with the reason the cable was passed over), and on
the server lists each client by the path it arrived on. A window keeps the path
it opened on: `viewer open --restart` moves it.

### Installation, load monitors and standing cockpit

`viewer install` and `viewer station-install` refuse with exit 3 unless
`rerun --version` on that node reports the fleet's 0.36.0, and name the fix
(`uv tool install 'rerun-sdk==0.36.0'`). Each installs `tatbot-sysmon@`, which
logs the host's CPU and memory %, its hottest CPU/SoC thermal zone (deg C)
and the station's GPU % and temperature at 1 Hz under
`system/ros/` and `system/station/`: display only, about 0.1% of a core.
Each source's legend is its host's `platform` in the fleet map, else its role.

The station's monitor also reads each host whose `load_via` names the station's
role (the e-stop relay's board, which has no checkout) into
`system/estop-relay/`: one ssh session that reads `/proc/stat` and the thermal
zones every 2 s with shell builtins and a `sleep`, so nothing is installed,
started or written there. The ros node's monitor adds `system/robot/` (`temp_c` only): the
hottest motor of the arm the drawing stack drives (the controller's rotor
temperatures in the newest record of the stack's flight log). It reads that
from the newest `ros-stack` run's files, never from the stack's graph or its
control loop.

The Demo tab plots `cpu_percent` (the three hosts) and `temp_c` (all four
sources), each in one colour in both panes: CPU % on a fixed 0-100 scale with
the one legend above its lines, beside TEMP, both over the last ten minutes.
The blueprint names only the entities. Each legend and colour is a static
row the monitor logs, so a blueprint sent from a newer `tatbot-visiond`
needs the monitors from the same revision, or older monitors show their
own labels in Rerun's per-entity colours.

On the ros node, `tatbot-cockpit.service` runs `tatbot-visiond subscribe` with
`--recording-id live-cameras --duration-seconds 0 --camera-world --fiducials config/fiducials.json`. A fleet
deploy installs the service on that node between draws. It
shows the D555's depth out to `--overhead-depth-max-m` (0.85 m: the table and
what stands on it, not the room behind; 0 shows all of it).
`tatbot rig check` reports all of these under part `station`, never under
`pink drawing`.

### Recordings, blueprint and producers

`live cockpit --duration 30` runs a bounded check. It opens no camera: it
subscribes to the frames the owners already publish on the bus. The operator
needs the fleet viewer and the bus router, but no camera-LAN address. It
streams into a recording of its own (`Cockpit HH:MM`), and every window on the
fleet viewer switches to a recording it has not seen, the station's demo page
included, as `viewer view` does on purpose: while the station shows the demo,
the standing `tatbot-cockpit.service` is the camera feed, and an ad hoc
cockpit is not run. It refuses `--recording-id live-cameras`, whose overlays
the standing cockpit places in camera world.

For `tatbot-visiond subscribe`, `--camera-world` draws trackd's, stencild's
and posed's world-frame overlays at identity in the camera world, the ROS
`world` the Demo tab shows. `--output FILE.rrd` also writes an offline capture, and `--connect` may
then be left out. `--duration-seconds 0` runs until SIGINT or SIGTERM. A
malformed sample is counted, reported on stderr at most every 10 s and skipped;
it never ends the subscriber.

`viewer view` streams a local `.rrd` file into the fleet viewer. An unavailable
fleet viewer returns exit 5 with a recovery hint. It never opens a local window
implicitly; `viewer open` is the explicit extra-window command.

Every source carries a name in the viewer's list: workflow recordings are
named from their id (`Cockpit 20:15`, `Sweep 15:02`, `Replay <file> HH:MM`,
UTC like the time panel), and the standing recording the blueprint is sent
into `Rig preview`. A producer that joins a recording sends the same name,
derived from the id, so it never flips between producers.

Producers share one application id, join a session by recording id, stamp the
`capture_time` wall-clock timeline, and log under fixed entity prefixes
(`cameras/`, `robot/`, `world/`, `surface/`, `draw/`,
`session/`, `system/`). One blueprint definition in `rust/visiond` always presents the
fixed **Demo / Session / Telemetry / Calibration** top-level tab bar, in that
order, with no nested tab stacks. Demo comes first because the Rust blueprint
cannot select a tab: it is the portrait drawing page (status, the 3D scene in
the camera world, the design map beside the two upright wrist RGBs, the D555 RGB with the markers the trackers read,
the body observer's confirmed skeleton and the scene tags the cockpit reads there itself once a second (`subscribe --fiducials`:
the inventory's `palette`, `rinse` and `xarm_cube` targets, each tag outlined green and
labelled with its id), beside CPU and temperatures). The rerun-server installs it once per server generation, and `viewer reset` sends it again. Workflows publish data only, and neither workflow startup nor
recording selection resets the operator's selected tab, with one exception: `tatbot ros draw` on the ros node's
stack sends it again before the arm wakes, so every window is live, in the fixed layout, when a draw starts.

Each window keeps its own copy of the blueprint, and a tap or click edits it.
The eye beside a pane's maximize button hides that pane: an empty title strip
is left where it was, and while a pane is hidden Rerun 0.36 saves the whole
layout again on every frame. The station's page shows no blueprint panel, so
nothing on screen brings the pane back. `tatbot viewer reset` sends the fixed
blueprint again, and every attached window adopts it: hidden panes, a dragged
eye and dragged bounds return to the fixed ones, without restarting the hub or
a window.

The time strip is edited the same way. A window taken off live stays in the
past, paused or playing at 1x (the clock at the strip's right end says when).
Its memory cap later drops that time's rows, and then the cameras are blank and
the robot lacks the links whose poses went. The reset puts it back on live.

Every viewer and producer is memory- and rate-capped;
`scripts/check rerun-caps` refuses a launcher or producer that is not. Python
producers use `scripts/lib/tatbot_rerun.py`.

### Display rates, encoding and overlays

For direct `capture-realsense-all` output to Rerun, `--rerun-max-fps` defaults
to 4 Hz. Zero disables throttling. A positive rate must be finite and its
reciprocal must fit a Rust `Duration`.

`tatbot live cockpit --display-quality normal` caps each camera or tracking
pose key at 2 Hz. `--display-quality showcase` raises that cap to 5 Hz, and
`--fps` overrides either. Showcase does not turn reduced upstream bus
derivatives into full-resolution sensor data. These controls affect display
copies only, never capture, tracking, or sensor rates. Camera sets carry their
own `frame` sequence. EE and print poses use their bus envelope's wall-clock
stamp on `capture_time`, including before the first overhead colour preview.

Beneath that cap (`subscribe --max-fps`, default 5 Hz) each stream has its
own rate: the overhead colour at 5 Hz (`--overhead-color-hz`), its depth at
1 Hz (`--overhead-depth-hz`), each wrist tap's colour at 2 Hz (`--wrist-hz`).
The hub streams every row on to the station over a link the arm
controllers' packets may share, so no image the cockpit logs exceeds 60 KiB (its
chunk stays within 64 KiB, about 0.5 ms at 1 Gbps), and images go out one per
20 ms tick. The cockpit fits colour to a 640x360 box, preserving aspect ratio,
so a 480x270 wrist preview on a USB 2.1 link fills its pane.
It passes through a JPEG already at the fitted size and within 60 KiB.
Otherwise it starts at quality 70, trying lower qualities and then smaller
dimensions as needed. For depth it takes the nearest nonzero range in each
block, or zero if the block has no returns. It starts with a 320x180 limit,
clips to the configured range and reduces the dimensions further if the
RVL payload exceeds 60 KiB. RVL preserves the resulting depth samples in
the Overhead depth pane (`EncodedDepthImage`).

The Demo scene draws that depth instead as an RGB cloud
(`cloud/<band>`, `depth_cloud.rs`): every second return each way on its
pixel-centre ray under the same Pinhole, coloured with the mean of the colour
pixels it stands for in the newest colour image and a tenth of a cool blue
tint, each point 0.6 of the gap to its neighbours at its range so the cloud
reads as a surface, in four rows of at most 3,600 points so each stays within
the row cap: ~106 KB a second on the rig's table (2026-10-19), at most 230 KB.
The Scene leaves the depth image out, so a window shows the RGB cloud only
once it holds a blueprint sent since (`tatbot viewer reset`). The wrist tap's
depth is not logged: the bridge draws the wrist cloud the same way, with a
warm amber tint, so the two read apart where they overlap.

The Demo tab has a pane per wrist camera, D405-1 (RealSense 1, the session's)
and D405-2 (RealSense 2), each turned upright by its camera's display rotation
(one's mount is the other's turned 180°). Each keeps a draw's last frame under
its age label; a cockpit that starts covers that frame, which it cannot vouch
for, with a black one, clears its label and shows "no frame yet" until that
camera's first frame.

The print's markers or constellation fiducial stickers each wrist reading
decodes in a frame (a gauge hold's, a curved page's locate view's, the
tracker's hover and stroke-end frames) are drawn on that frame: each marker's
outline, green when the reading's accepted fit (or constellation observation)
kept it, amber when its fit kept it but was not accepted, red when read and
left out, its id at its centre, and a line naming the reading under the age
label. They come from the session's wrist tap as one `tatbot.wrist-markers/1`
envelope on `tatbot/vision/d405/<camera>/markers`, stamped as their frame, a
few hundred bytes each, about 0.6 s after it (the reading's own time); the
cockpit logs them in the pixels it logs the frame at, at that stamp or at the
currently shown frame's stamp when they arrive after a newer frame, and the
camera's next frame hides them. Each cockpit tick drains the wrist-marker
queue independently of `--max-fps`. The queue holds the newest 16 messages
across both wrist cameras in arrival order. A flat page's locate views read a
rectified page image and are not drawn.

At the defaults the cockpit streams ~0.4 MB/s, ~0.5 while a draw's wrist tap
sends; it streamed ~2.6 MB/s in rows up to ~470 KB before 2026-10-18.

## Evidence limits

Timestamp alignment is not geometric calibration, and a synchronized recording
is not proof of safe robot behavior. State those limits in every published
result.

## Tracker catalogue

`config/trackers.yaml` lists the ways the rig can follow a place on skin: the
print's markers from the wrist and the overhead, the skin itself and existing
tattoo ink through a learned matcher, and the person's skeleton. Each entry
says what it measures, one reading's error, how it is confidently wrong, and
where the error was measured. A context gives the surface, body site or mount,
contact (`hover`, `ink`, or `probe`), stencil layout ID (or `none` for
unprinted skin), and the tool datasheet's kind. Older evidence leaves stencil
and tool unspecified. Error estimates require an exact match on those fields.
`scripts/lib/tracker_catalogue.py` returns no error estimate for an unmeasured
context.

`tatbot track status` shows the evidence source for the current workspace in
both text and JSON. Surface, site and contact must all match one measurement.
An exact stencil and tool take precedence over a row with one or both fields
unspecified. If the most specific matching rows disagree on the source, or
there is no applicable row, status shows `baseline/none` (JSON `null`).

Only the entries marked `fused` steer a stroke: the wrist's and the overhead's
marker readings, weighed in the page filter, whose defaults the catalogue is
held equal to. The others are `published` (the skeleton, with no say over
motion) or `replayed` on recorded frames. A replayed entry is a candidate, not
a running tracker.

`config/tracking-profiles.yaml` defines an ordered list of rules. The first
matching rule supplies every tracker's mode. Fields omitted from its `match`
accept any value. A tracker can be `off`, `shadow` (observe and log), or
`fused` (supply readings to the estimator). The default selects the two marker
trackers as `fused`, the skeleton as `shadow`, and the rest as `off`.

`load_profiles().resolve(context)` returns the modes and the matched rule.
Fusing a candidate tracker requires catalogue evidence for the exact context,
and a tracker that needs a print is refused when `stencil` is `none`. The two
baseline `fused` marker trackers keep their existing printed-run coverage
across concrete layouts, tools and sites on surfaces and contacts they hold
admissible evidence on (`hover` and `ink`, never `probe` or `stencil: none`),
while `sigma_m` still returns `None` for any context not listed verbatim. `rig`
and `replay` evidence qualify on the rig; `sim` evidence qualifies only with
`load_profiles(simulator=True)`. The loader checks the catalogue contexts and
refuses any fusing rule that resolves no catalogue context; each resolution
applies the same gate to the requested context. `scripts/check tests` validates
the shipped profile. The session and simulator still use their existing
tracking settings.

### Tracker reading rows

One line of `tatbot.track-reading/1` JSON records one observation. Its `t` is
when the tracker observed the sample, in seconds on the run clock. A replay
keeps the original observation time. The `tracker` is its catalogue ID.
The row's `measures` and `reference` must match that entry.

| `measures` | Catalogue reference | Fields in `value` |
| --- | --- | --- |
| `print_pose` | `absolute` | `frame`, `matrix` mapping print coordinates into that frame |
| `print_motion` | `since_setup` | `frame`, `t0` (set-up), `t1` (observation), and either `slide_m` plus `turn_rad` or `matrix` |
| `skin_motion` | `between_frames` | Same motion fields, with `t0` and `t1` naming the two frame times |
| `limb_pose` | `absolute` | `joint_set` (ID) and `t` (sample time) identifying the joints in their source stream |

Motion maps a point at `t0` to its position at `t1` in the named frame at
each time, with `t` within `[t0, t1]`. Planar motion rotates about the origin
around +Z by `turn_rad`, then adds the two components of `slide_m` along X and
Y. A matrix is a rigid 4×4 transform (`SE(3)`): four rows of four finite
numbers acting on column vectors, with an orthonormal right-handed 3×3 rotation
block, translation in metres, and last row `[0, 0, 0, 1]`.

Each row carries the selected `mode` (`off`, `shadow`, or `fused`) and
`ran` (`session`, `stream`, `post_run`, or `sim_model`). Its `count` is
the number of contributors, such as markers, agreeing matches or visible
joints. Its `sigma_m` is the reading's own stated per-axis uncertainty in
metres, or `null` when the tracker gives no sigma. An optional `sigma_rad`
carries the stated angular uncertainty in radians (or `null`) when the
observation states a turn variance alongside translation, such as overhead
marker moves. The `context` object contains `surface`, `site`, `contact`,
`stencil`, and `tool`. `stencil` and `tool` may be `null` when unknown (older
logs, streams outside a draw, or before a session resolves them). A known
absence of a print is the string `"none"`.

With `scripts/lib` on the Python path, pass the result of
`tracker_catalogue.load()` to `track_reading.write_reading(stream, row, trackers)`
or `track_reading.read_readings(stream, trackers)`. The writer supplies the
`schema` field. Both check the supplied catalogue and preserve the stated
uncertainty, including when the catalogue has no measurement for the context.
By default `read_readings` skips an unterminated partial final line that fails
JSON decoding (a crashed run's incomplete trailing write) while refusing
corrupt middle lines, newline-terminated malformed lines, and schema errors;
pass `allow_truncated_tail=False` to reject a truncated tail as well.

### Tracker replay

`tatbot track replay <run copy>... --out <dir>` (`scripts/vision/track_replay.py`)
replays stored wrist D405 frames (`track/*.png`, `track/*.npz`, `track.jsonl`, and
`events.jsonl` or `run.jsonl` for frame observation times) through the offline
trackers: learned dense matching (LoFTR outdoor weights via `kornia`) on bare skin
(`skin_dense`) and existing black tattoo ink (`tattoo_ink_dense`), SIFT on bare skin
(`skin_sift`), and the two scoreboard-only baselines (single-frame AprilTag corners
`tags1` and SIFT on the stencil transfer `print`) against the session's logged tag
fits (`stack`).

Use a dedicated output directory outside the checkout. Replay checks the input
frames before loading LoFTR. A missing run or a run with zero usable frames
exits with an error and its reason. Replay stages both files beside the output
and publishes them together, including when replacing a previous replay on
Linux filesystems supporting atomic directory exchange.

Replay reads the program substrate, the program resources in the program or run metadata,
`meta.json`’s `tracking_context`, and contexts in session reading rows. A program tool ID can supply its kind
when the datasheet matches the recorded digest. Hover identifies hover, and ride with an ink
supply (a dip profile or cartridge supply) identifies ink. A dry ride (no dip or cartridge supply, such as contour
contact or a fitted diagnostic) or a machine-off press cannot identify the task
contact, so it needs a recorded context or an explicit flag. Recorded values take precedence
over flags. Supply missing values with `--surface`, `--site`, `--contact`,
`--stencil` and `--tool`. Use `unspecified` for an unknown stencil or tool and
`none` for a known absence of a stencil. Contradictory records within a run
are an error. For mixed legacy copies, `--contact hover --run-context run-b
contact=ink` supplies different fallbacks in one invocation. The scoreboard
lists context by run, the OpenCV version, and
the RANSAC seed (`--seed`, default 0). Each run starts its own RNG at that seed.

Each transform maps the observed camera at `t0` to the same camera at `t1`.
Replay resolves the NPZ serial through the wrist registry and checks the recorded
camera role and filename suffix where present. Each op uses its final stopped
capture. A rejected retry or ambiguous event sequence discards the surviving
image. A malformed pose or fit duration discards that capture. The scoreboard
counts discarded stored stems by run and reason.
Observation time is the matched stop event time minus its fit duration. Replay
writes validated `tatbot.track-reading/1` rows to `<out>/readings.jsonl` for solved pairs of the three catalogued
replay trackers only (`skin_dense`, `tattoo_ink_dense`, `skin_sift`). Within each camera, replay considers the next six usable
frames and scores pairs with at least 4 mm of logged movement at the pen.
Each method predicts where the point under the pen in the first frame appears
in the second. `scoreboard.json` records frame names, counts, dense match
reach, and a null prediction when a method cannot solve an evaluated pair.
It estimates per-axis disagreement from median squared 3-D distance and
estimates each method's variance by assuming three methods' errors are
independent. A negative variance estimate is retained. All scores use wrist
observations.

Dense replay rounds each endpoint to the nearest pixel (ties to even) and checks
both centers against their tracker masks. Each 3-D point is the coordinate-wise
median of the finite-depth samples in its clipped 5×5 patch. Both patches need
at least five samples and both medians must be finite.

Four agreeing matches can yield a shadow transform. Bare-skin LoFTR fits use
pen-local Gaussian-weighted rigid RANSAC (20 mm scale around the pen point,
refitted unweighted across all agreeing inliers) and estimate residual 2-D
tangent-plane strain by affine RANSAC after removing the 3-D rigid motion. A
bare-skin LoFTR row states the catalogue sigma at the pen only in a measured
context, with at least 300 inliers whose image footprint contains that point in
front of the camera and within 15 mm of their best-fit plane, and with measured
tangent-plane strain at or below 3%. SIFT has a solve gate but no
count-calibrated uncertainty floor. Ink also lacks a calibrated count floor, and
its local 0.09 mm and 55 mm reach 0.60 mm estimates refer to different points.
The rigid-motion schema has no point field. Replay emits null sigma for SIFT and
ink, and for every `--hide-print` row (the catalogue sigma was measured with the
print in view), and retains dense reach and `skin_strain` in the scoreboard.

`torch` and `kornia` belong solely to the optional hash-pinned requirement group
`scripts/vision/requirements-track-replay.txt` (not core or test dependencies).
The default dense environment uses PyTorch CPU wheels for Linux CPython 3.12 on
x86_64 and aarch64. Select a node's existing CUDA environment explicitly with
`--python /path/to/venv/bin/python`. For a hash-enforced installation, use
`uv pip install --require-hashes -r scripts/vision/requirements-track-replay.txt`
in a fresh Python 3.12 venv, then pass that interpreter. The automatic
`uv run` path selects the locked versions. LoFTR uses FP32 by default. On a CUDA
interpreter, add `--device cuda --fp16` to `tatbot track replay` to run LoFTR
under FP16 autocast. Dense replay rejects `--fp16` on a CPU device.
The first dense run downloads `loftr_outdoor.ckpt` into the PyTorch hub checkpoints
directory (or `--cache-dir`). Replay checks SHA-256 before deserialization, including
cached files. The model card lists this checkpoint under MIT at the pinned revision.
[Kornia model card](https://huggingface.co/kornia/loftr/blob/0fb3b456cf176746709c38fa9cf80695a1c82dac/README.md). Pass `--no-dense` for classical matching.
To run the real LoFTR synthetic test, set `TATBOT_LOFTR_TEST_CACHE` to a
directory containing the pinned checkpoint and run
`python -m pytest -q scripts/tests/test_track_replay.py -k real_loftr`
in an environment with the replay and test dependencies. The test uses only
the preloaded weights. The classical pipeline test shifts the stencil and ink
patches independently of the skin, checks the selected regions against their
prescribed motions, and applies the serialized transforms to the pen point.

### Page-filter replay

`tatbot track filter-replay <run copy>... --motions <readings.jsonl> --gauge <calibration> --out <dir>`
(`scripts/vision/track_filter_replay.py`) asks what a relative tracker is worth
to the session's page filter. It replays the filter on finished `ros-draw` run
copies with the wrist readings changed and scores each stop's tag reading as
the filter predicted it before anything read at that stop was fed. It drives
the filter's replay harness, which is kept with the private engineering
evidence, so the command reports that and exits from a checkout without it.

A stop is one capture by the session camera and then by each further view.
A run without the session's own reading times gives each reading its page
event's time less its fit time, so a view that fitted longer can be timed
ahead of the session camera's reading of the same capture. A stop's cutoff is
the earliest time any of its captures carries. A view the filter never took
(rejected, without a residual, or standing apart) is a capture of its stop
like any other: it is timed by its page event less its fit and the cutoff is
no later than it, though it is fed to nothing.

A page event times a stopped capture only where it is that capture's own. A
stop's name repeats on a retry and either log can miss a line, so the harness
pairs the longest ordered run of stopped rows and page events it can. Where a
stop has more captures than events, or more events than captures, that is one
of several pairings and an event of a later retry can be taken for an earlier
one. So an event is a capture's own only where its stop has as many page
events as stopped rows and the pairing holds every one of them, each stamped
with a finite number. The capture's time is then that stamp less its row's
`fit_s`, and only where `fit_s` is a duration: a finite number, not negative,
and no string or `true`. This one rule times a motion's frames, a view the
filter never took and the stopped rows the harness feeds without a time
stamped by the session. A capture it gives no time is fed nowhere and counted
as `no_recoverable_time`; a view not fed for want of one sets no cutoff and is
named in the summary, its stop scored as of its other readings. A view of a
hold sets none either way, since a hold is asked no prediction.

Its session reading is scored
against the filter and the page's follow as both stood at that cutoff: before
any reading of the stop, before any overhead reading from that time on, one
at the same instant included, and before any retrack or rebase timed after
it. A rebase timed between a stop's view and its session reading is therefore
in neither the filter nor the page the stop is scored on. Nothing is held
back: every reading is fed at its own time in the harness's order, and a
stroke is planned at its dispatch on all that was read before it. A cutoff is
its stop's own, by its row and not by its row's time: two stops timed alike
are each scored at their own cutoff, the later one on everything read up to
its own. A copy of the filter set aside for a cutoff is dropped once the last
stop scored there has been fed. A retried
stop is a stop of its own, told from the first by its row's place in
`track.jsonl`. A stop's stored frame is its final capture's, bound to that
row by its place and never by the pose it fitted; where the session
discarded the final capture the stop has no stored reading.

The times have to agree with the order the readings were taken in. A copy in
which a capture is timed before the cutoff of a stop read ahead of it, as a
view whose fit ran longer than the gap to the stop before, is refused with
that capture named: a reading fed at its time would be in the earlier stop's
score, and a view the filter never took would have its own stop scored as of
before the earlier one was read. The second holds for a scored stop's view
alone. A hold's view that was never fed is in no score and refuses nothing,
while the hold's own readings are fed and held to the order like any other.

Every row of `track.jsonl` that names a camera names a further view of the
copy's `stack.yaml`, whether the filter took it or not, and a further view's
stopped row is logged as `<stop>-<role>` after its stop's own reading. A copy
with a row of another camera, or a view that follows no stop it is named for,
is refused with the row named: the first would be a frame of a camera the
copy does not have, and the second would set no stop's cutoff.

| Fed to the filter | What it is |
| --- | --- |
| `tags` | every wrist reading, as the session took it |
| `tags_framed` | only the readings whose frame the run stored |
| `skin` | each anchor, then at every later stored frame a reading made from the tracker's motion |
| `anchor` | each anchor and nothing after it |
| `skin_alone`, `anchor_alone` | those two without the overhead's readings |

An anchor is a camera's first stored tag reading after a set-up. With the
default `--reset move` it is also the first after every recorded move of the
sheet (a retrack, a rebase or a follow), so no print pose is carried across a
move. A follow is taken from the ledger's own `followed` entry, since the page
it leaves can project exactly as the page before it did, and also wherever the
page's projected pose changed. A replay revision named with `--dev` that
records no retrack or rebase of its own is reported in the summary: retracks
and follows then come from the ledger and a rebase is not seen.
`--reset setup` anchors at set-ups alone. A made reading is the anchor's
print pose moved by the tracker's motion to that frame, with the gauge's pen
tip followed down the pen's axis onto it, as the session reads its own on a
flat page. It stands where the tag reading stood with that reading's weight
and offers no turn.

Motions are `tatbot.track-reading/1` rows of one tracker (`--tracker`, default
`skin_dense`) in any order. A row names its two frames by a camera and two
observation times, and each is bound to the one capture of the copy that
stands there: a stopped row of `track.jsonl`, a retry's and one the filter
never took included. The rows' order in `track.jsonl` is the order the frames
were taken in, whatever time each was given. A discarded capture is timed by
its page event less its fit like any other, and a fit that ran long times it
ahead of stops that were read before it. So a motion is used forward in that
order as well as in time, and a motion whose second capture was taken before
its first is counted in `motions_left_out` as `against_capture_order`. A
frame is reached from its anchor by one motion, or with `--max-hops N` by the
fewest chained motions through the frames between, each hop to a capture no
later than the goal's: a capture taken after a stop is never a frame on the
way to it. Where two captures of one camera stand at one time, a motion that
names that time cannot say which it was matched to, and the copy is refused
with both captures and their lines named. A capture the copy gives no time
is kept too: one of a stop whose captures are not each paired with a page
event of their own, or whose row's fit time is no duration. It may stand at
any time, so a motion of its camera that could have it for an end is refused
with the capture and its line named. That is any such motion with a timed
capture at one of its times, and any at all where the camera has two untimed
captures. A copy with an untimed capture is still scored when it is given no
motion of that camera.

A capture can also be shown by the copy and have no row at all. The session
writes a stop's frame, then its row and its page event, so a copy cut or
edited between them still shows it: a stop that more page events name than it
has stopped rows, or a frame kept in `track/` under a stop with no stopped
row. Such a capture has no time, and nothing says which camera took it. It is
neither fed nor scored, the summary names it, and it is an end a motion of
any camera could have, refused as an untimed capture of that camera is. With
no motion that could have it the copy is scored.

A motion is asked in one order, a file's row and a pair `--frames` is about to
match alike. First, whether it runs forward in time, to the microsecond its
frames are told apart by: one that does not is counted as
`not_forward_in_time` and refuses nothing, and `--frames` does not match it.
Then whether the copy tells its captures apart for it, which is the one
refusal. Then whether it has `--min-matches` matches (default 60), then
whether its two captures are the copy's and in the order taken. `--frames`
asks the first two of every pair before it matches any, since it cannot count
a pair's matches until it has matched it, and a file's row of too few matches
is asked them as well before it is left out. So `--frames` refuses what a
file of those pairs' motions would be refused for and nothing else: a copy
with no pair to match is scored. Of two motions between one pair of captures
the one of more matches is used. `tatbot track replay` writes pairs of nearby frames with four
or more markers and 4 mm of movement, so its rows seldom reach from an anchor.
`--frames` matches each anchor's stored frame to every later one here instead,
with the same bare-skin fit and optional dependency group, and writes them to
`star-motions.jsonl` so a later replay can score them again with `--motions`
under the same `--reset`. It makes `skin_dense` motions alone and refuses any
other `--tracker`. Each pair draws its RANSAC samples from a stream of its
own, seeded by `--seed` and the pair's camera and stops, so a pair's fit does
not depend on what another pair matched or on whether it is there. The file opens each run with one row that keeps the
frames the matcher could read and the anchors it matched from. A replay of
the file takes those frames alone as stored, so it anchors where the matcher
did even when an earlier frame's depth was unusable. Where its anchors still
differ, as under another `--reset`, the summary names the anchors the file
holds no motion from.

Each star row names its run. A motion that names none belongs to the one copy
whose captures stand at both its times. Every stopped capture counts for
that, the frames between an anchor and its goal and the readings the filter
never took among them. Where two copies hold both times, as two simulator
draws on one clock do, the batch is refused until the rows name their run or
the copies are scored one at a time. A motion between times no copy holds is
counted in `motions_left_out`.

The session camera's role is what the copy states: `page.locate.camera` in its
`stack.yaml`, the camera its own `wrist_tags` rows in `track-readings.jsonl`
name for the session camera's fits, or the capture serial of its stored
frames. `--camera` names it for a copy that states none, and such a copy is
refused without it, with `--frames` as with `--motions`. Sources that disagree
are refused. The role is never taken from which cameras the motions happen to
be of, nor from a star file: its frames are checked against the role the copy
or `--camera` established, and a file that holds a stop the copy lacks or
gives a frame to another camera is refused. Motions of a camera that is
neither the session camera nor a further view are refused. Every stored
frame's capture serial is also held to the camera the copy has its stop by, a
further view's as the session camera's, before any frame is matched or any
motion taken: a view's frame captured by another registered camera is refused
with the stop and both roles named, with `--motions` as with `--frames`. Every
stop with a capture is asked, one the session rejected as well, since a chain
of motions can pass through its frame. A frame is its stop's final capture's,
as a retry writes over it, and is held to that row's camera. A
serial the checkout's camera registry does not know states no role. A stored
depth file that cannot be read states no camera either: one cut short, one
whose member does not inflate, or one whose metadata is not a JSON object.
The decoder counts such a frame as `invalid_capture_data` and goes on, and
counts the same a capture whose metadata lacks the intrinsics its cloud is
made from or whose depth is not the colour image's size. The metadata is
read as numbers where it is parsed and the cloud is made from what was read:
the two cameras' intrinsics, the depth camera's place in the colour one and
the depth unit are finite JSON numbers of their shapes, the focal lengths
and the unit above zero. A string or `true` in one of them, a number too
large to be one, and a serial that is a list or a number rather than a name
are each counted as `invalid_capture_data`, and the other frames are kept.
The decoder catches those errors where the depth file is read and its
metadata parsed, and nowhere after: an error raised by the tag reader or the
masks is a fault in the replay, which ends with it named.

The other inputs are read the same way. A row of `track.jsonl`,
`ledger.jsonl`, `track-readings.jsonl` or the page events' log that is no
JSON object is refused with its file and line. A motion's times and matrix
are finite numbers and its count a whole number, a star row's frames and
anchors are names, and a gauge calibration's pen axis and tip are three
finite numbers each: a string, `true` or a list in their place is refused
with the file named. A logged tip that is no point is in no fit of the pen
tip, and a reading the session stamped with no finite number is not fed.

`--gauge [CAMERA=]FILE` names a camera's wrist-gauge calibration. The pen's
axis comes from it. The calibration file changes between runs and no run keeps
its own, so `--tip` says where the pen tip in the camera comes from:

| `--tip` | The pen tip | Held out |
| --- | --- | --- |
| `prefix` (default) | fitted to the tips the camera's readings logged up to its first anchor, by their times and by their rows of `track.jsonl` both, then frozen | yes: no later reading can move it, one the session stamped with the anchor's time included |
| `file` | the calibration file's `tip_cam_m` | yes |
| `run` | fitted to every reading of the run, as the first replays did | no: a tip logged later moves earlier scores |

The summary gives how many readings the tip was fitted to and how well it
gives back the tips logged after them (`tip_later_p90_mm`). On a curved page
the session logs the tip on its skin, the frozen tip no longer gives the later
tips back, and the summary says so. `--tip run` is for reproducing an earlier
result and every summary of it says the tip was fitted to the readings it is
scored against. `--tip run` needs three logged tips and `--tip prefix` one up
to the first anchor; with fewer the tip is the calibration file's, and the
summary names the source used for each camera and says why. A camera without
a calibration has no reading made for it.

`filter-replay.json` gives, per run and pooled, the count, median, rms and p90
in mm of `next` (stops read with four or more markers), `next_few` and `ink`
(where each stroke's end would have inked under that variant's correction),
and every residual. `ink` is scored against the run's own corrections, replayed
by the harness's own estimator on the run's recorded filter settings:
`--filter` changes the candidates and never that baseline, and `tags` scores
`ink` exactly as the harness scores the run's own filter. The summary lists what each copy held, what was missing
and what that cost, the session camera and what stated it, the anchors by
reason, the stored stops left out by reason, and the chain lengths. It records
the OpenCV version that ran and the one stated beside each motions file: tag
and ink figures differ between OpenCV 4.10 and 5.0.

A copy needs `track.jsonl`, `ledger.jsonl`, `program.json` and `run.jsonl`
or a bag's `events.jsonl`. The filter's overhead readings come from
`track-readings.jsonl`. `stack.yaml` is in the stack's own run log and gives
the filter's parameters and further cameras; without it the filter runs on its
defaults, and a copy with a further camera's readings is refused. A run from before
`track-readings.jsonl` needs its bag's page and event topics extracted to
`overhead.jsonl` and `events.jsonl`, with `page.json` and `--refs` for the
print's layout. A copy without an overhead feed scores the wrist alone and says
so. One without a ledger or a set-up is refused before any output, and so is
one whose session camera's accepted stops have no time at all because no page
event is theirs, whatever its further views' events time. A copy in which
the filter took no stop of the session camera at all (each rejected, without
a residual or standing apart) is refused the same way and said as that, since
its views' readings alone score nothing. So is a copy the replay scores no
stop of, as one whose stops are all holds. Where only some
readings lack a time they are counted as `no_recoverable_time` and neither
fed nor scored.

### Post-run shadow

Run `tatbot track shadow <run-id>` to score a finished `ros-draw` on the
`ci-general` GPU owner. The replay uses the CUDA environment at
`~/.venvs/tatbot-track-replay/bin/python` there. Use `--python` to select
another installed CUDA replay environment. For an older run, supply the site
and surface if known, for example `--site forearm --surface human_skin`.
Missing surface and site default to `unknown`. Missing tool and stencil
default to unspecified. Use `--contact` when the program leaves contact
ambiguous. Recorded context takes precedence.

With legacy logs, shadow runs `skin_dense` and `tattoo_ink_dense` and scores
both at the pen against SIFT on the print. The print is a scoreboard reference.
When the run records `meta.json`’s `tracking_modes`, only replay trackers
marked `shadow` are evaluated alongside the print and the stored fit.

The verb resolves the log owner from the run ID. It watches the ROS node for
active arm motion, bag recording or a competing copy through fetch, replay and
publication. Any active ROS motion or competing copy off that node ends the
operation. One capped rsync copies the
stored wrist PNG/NPZ pairs, track rows, session reading rows, event times,
program, page and metadata to a private temporary directory. A separate process
removes the copy when the client exits or is killed, including during replay.

The scoreboard line gives the evaluated pair count, emitted row count and each
method’s per-axis disagreement with the print in mm, with the number of pairs
both solved. A dash means there was no shared observation. The next line gives
the product directory in the original run. It contains `readings.jsonl`
(validated `tatbot.track-reading/1` rows) and `summary.json` (context,
discarded frames, counts including null sigmas, per-pair skin strain and pen support, scoreboard, checkout revision
and fetch-plus-replay seconds). The owner publishes both files with a single
directory rename after rechecking completion under the run’s metadata lock.

For read-only access to the source node, pass `--out <directory>` on the GPU
owner. The same two numerical files appear under
`<directory>/<run-id>/track-shadow-<key>/`. The source node checks the finished
snapshot and holds its metadata lock through publication on the GPU owner.

A second invocation prints `already replayed (no-op)` and the saved line.
The product key includes the run ID and finish time, recorded context and
modes, fallback flags, seed, replay source and catalogue digests, and replay
package versions (not the checkout revision, so unrelated commits stay a no-op).
A resumed draw or changed catalogue therefore gets a new product directory.
Earlier results keep their provenance.

## Tracker memory

The tracker service allows up to eight malloc arenas for its parallel camera
detectors. A single arena serialized the allocation-heavy planar initializer;
this setting changes allocation contention, not detection or pose-solver math.
Camera-owner allocation settings are independent and unchanged.

## Wrist camera ownership

Each D405 in the vision registry declares a physical `arm` and an `owner_role`.
The owner role resolves through the node registry and must have exactly one
owner. It describes the USB host. The xArm wrist cameras are `wrist_1`
(D405-1, the session camera) and `wrist_2` (D405-2, on a USB 2 link).
With `wrist_source.mode: device` in the demo stack, ROS opens both cameras
directly. Its wrist tap publishes frames on `tatbot/vision/d405/<camera>`,
where `<camera>` is the registry name, and includes `physical_arm`,
`capture_owner_role` and `device_serial`. The cockpit subscribes to these
topics. The overhead D555 is the only camera visiond captures on that node.

The wrist socket and snapshot query are available in deployments that run the
visiond D405 service. Its launcher selects the node's cameras with repeatable
`--sensor` arguments to `capture-realsense-all --group d405`. Unknown names,
duplicate selections and names outside the group are rejected before capture.
The service streams local frames on `/tmp/tatbot-d405-frames.sock` and answers
bus queries on `tatbot/vision/d405/capture/<owner-node>`.

## Visiond capture recovery

After 15 s without a worker event, the visiond capture owner asks each device
worker to reset its camera. The worker drops its pipeline, looks up its serial
using the configured USB or DDS transport, attempts the reset and then tries
to reopen the pipeline. With bus publication enabled, the owner reports each
worker's response on the group's capture topic with schema
`tatbot.capture-health/1` and `event` set to `reset`.
Check `outcome` for whether the reset was issued and `last_error` for the
preceding worker error.

A worker blocked in librealsense can leave the request unanswered. A second
timeout within 60 s of the reset request exits the owner so systemd can
restart it. A failed reopen sends an error event and retries after 250 ms.
At the end of `capture-realsense-all`, each device worker reports its last
16 errors in `health` under `recent_errors`. When a frame socket is enabled,
`transport_clients` reports how many subscribers remained after the last delivery attempt.

## Fixed overhead depth camera

The fixed D555 is a separate `overhead-depth` RealSense capture group. Its
owner publishes aligned color and depth at 5 Hz on
`tatbot/vision/overhead-depth/*`, answers complete RGB-D snapshots on
`tatbot/vision/overhead-depth/capture`, and exposes its full-rate local stream
at `/tmp/tatbot-d555-frames.sock`. It is deliberately separate from the two
moving wrist D405s: opening, synchronizing, or restarting one group must not
take ownership of the other.

Only the camera owner may serve overhead snapshots. With no payload the query
returns the latest fresh, aligned pair. A JSON window with `after_ns` and
`before_ns` selects the retained pair nearest the window midpoint for which
both exposure timestamps fall within the inclusive bounds. Neither query
consumes the pair or drains the camera queue.

The ROS bridge's `Camera.capture(after_ns)` accepts a colour exposure stamped
at or after `after_ns`. The owner accepts a window starting at most three
seconds ago. Once the start expires, the bridge advances it to 1.5 seconds
ago so a long wrist capture can still obtain a recent overhead pair. Bus
queries and retry waits share the caller's timeout. A reply from a different
producer, a missing colour frame or depth aligned to another sensor raises
an error immediately. An otherwise valid older exposure triggers another
query until the deadline.

The publisher updates its service metrics after processing a frame set when
at least one second has elapsed. `put_fps_window` reports sets sent to at
least one subscriber per second. `gated_fps_window` reports sets skipped
entirely per second. Each rate uses the elapsed time when the publisher
computes it. `encode_put_p95_ms` keeps up to 100 published sets' durations
across windows.

The cockpit shows the overhead colour and depth and the wrist taps' colour as
display copies within its row cap (above). Valid-min decimation preserves the
depth scale and near edges. The overhead colour and depth each carry a Pinhole
from the owner's full-resolution intrinsics scaled to the logged size, so the
depth becomes a cloud in the camera world; the overhead 2D panes are rooted at
those pinholes. Bus snapshot replies preserve the full aligned dimensions,
encode colour as a quality-95 JPEG and carry the exact aligned Z16 depth samples.
Join an existing recording with
`tatbot live cockpit --recording-id <id>`. Raw camera-world wrist tracking is not overlaid on the
robot model without a measured registration between those frames.

### Installed profile and wrist coexistence

The installed profile is colour 1280x720 and depth 640x360, both at 30 Hz,
depth preset 0, laser power 150 and a measured depth scale of 0.001 m per Z16
unit; librealsense aligns the depth to the colour, so the aligned depth is
1280x720 too. The colour's 0.86 px/mm on the page decodes skin-stencil
markers (an 18 mm marker's 3 mm cells at ~2.6 px; 12 mm markers, ~1.7 px a
cell, only upsampled twice: [the skin stencil](stencil-frames.md)), where
640x360's 0.43 px/mm decoded none. The two streams together held 30 sets a
second with no drop over a 30 s test on the camera node.

The depth stays at 640x360: in the installed view it gave substantially
better valid-pixel coverage and repeatability than 896x504 at 30 Hz or
1280x720 at 15 Hz. Preset 0 gave the best stable-pixel
coverage of presets 0-4. Laser 150 retained essentially the same coverage as
240 or 360 while using less projector power. These are measured starting
settings for this scene, not universal D555 recommendations or drawing
tolerances.

A 200-frame A/B/A check in the installed central 260x220 ROI compared the
D555 while the wrist-D405 owner was active, stopped, then active again. The
off and post-restore samples were effectively identical: 72.103% valid depth,
69.617% versus 69.638% pixels with at least 90% support, 2.965 mm temporal
robust-sigma p95, 4.000 mm per-pair delta p95, and 24.42 versus 24.51 delivered
frames/s. The pre-stop coverage was consistent at 72.046% valid and 69.587%
stable. No central-ROI interference attributable to active wrist capture was
measurable in this unattended scene. This does not qualify whole-surface
coverage, other arm/projector geometries, lighting changes or physical depth
accuracy.

### Ethernet DDS transport, bundle membership and local socket

The Ethernet transport requires a gigabit link, DDS discovery and an MTU of
9000 from the camera owner through the PoE switch. The camera sends only
9000-byte frames, so the owner's NIC must accept them; the owner's other
routes can stay at 1500, since librealsense caps what the host sends at 1470
bytes. The manifest marks the camera `transport = "dds"`, and its owner
states the camera-LAN address discovery is bound to (`--dds-address`; the
launcher passes the owner's `lan` from `config/nodes.json`). A DDS camera's
context enables DDS for that address only and leaves USB enumeration out, so
it never touches a wrist camera; USB cameras keep the SDK's default context.

The distribution's librealsense package has no DDS. A node that owns a DDS
camera provisions the SDK built with DDS as static archives under
`~/.local/share/tatbot/toolchain/librealsense-dds` (with a `realsense2.pc`
naming every archive), and release builds there link it
(`fleet_toolchain::realsense_dds`). The SDK's file-format archive carries a
pre-0.6 xxhash whose `XXH32` symbols collide with the one the Rust `lz4-sys`
crate links, and whose state layout differs. The provisioned
`librealsense-file.a` therefore has those symbols renamed with an `rs2_`
prefix (`objcopy --redefine-syms`), and a `PROVENANCE.md` beside the archives
records it.

The capture backend maps the device hardware clock onto host Unix time,
records the original device frame number separately, and suppresses
repeated-timestamp DDS framesets. In `capture-realsense-all`, each stream's
evidence sequence starts at zero and continues across camera reconnects.
The final `frame_counts` summary reports the number of frames received per stream.

The active bundle's two D555 entries hold the D555's native colour optical
frame, solved with its native intrinsics and distortion fixed so the solve
agrees with the pixel grid the owner aligns depth to. The strict companion `overhead_depth_depth` entry
carries the same optical geometry, because the owner aligns Z16 into color
before publishing.

Once both D555 entries exist in the active bundle, the owner stamps each set with
the bundle ID. `trackd` requires that ID on every frame. If either entry is missing,
the D555 stays available for camera-frame evidence and the tracker does not subscribe.

Trackd tries predicted search windows when the previous estimate was measured and
the elapsed capture time is between zero and `--max-age-ms`, inclusive. Otherwise
it searches the full frame and computes fresh pose candidates.
The estimate's `roi_camera_count` counts cameras that actually searched a crop.
A camera that fell back to a full-frame search contributes zero. Each detector
stage reports the longest time any camera spent in that stage.

The visiond socket reader accepts a length-prefixed JSON header of up to 4 MiB.
Before reading any payload, it checks the protocol magic and version, the
16-frame limit and the 128 MiB limit on the combined payloads.

Local socket delivery runs on a separate worker. It keeps the latest pending
set and gives readers a shared 20 ms write window for each set. A reader that
still has an incomplete packet at the deadline is disconnected. At the end of
capture, the `transport_socket` log row reports replaced sets, successful
deliveries, disconnected readers and the maximum time from capture to a
completed socket write when the capture timestamp uses Unix time.

The optional Rerun output of RealSense capture also keeps the latest pending
set. On normal shutdown or an error return, capture waits for that worker to
drain the pending set and flush the recording. During panic unwinding it
signals the worker to close and lets unwinding continue. If the process exits
before the flush finishes, the final visualization frame can be lost.

### Stencil observer (`stencild`)

`stencild` is the same kind of subscriber for printed stencils: one observer
for the fleet beside the overhead camera's owner, reading its socket under the
same stamped bundle. Each turn it hands the newest overhead RGB-D set to the
observer; the D555 is its one view. The wrist camera's readings belong to the
drawing session. The observer prepares each view's aligned depth and rays once
per turn. A small-marker print with a previous placement searches its own
window first. Prints that need a full-frame search, including those whose
window missed, share a scan when their tag family and overhead detector
settings match. Each print fits only reads of its own IDs.

Only a [fiducial-tile](stencil-frames.md) print is placed, by its markers
(`fiducials.stencil.rgbd_pose`). Each one found in the colour has each corner
lifted along its ray to the depth about its own pixel: the mean of the middle
half of a 15 x 15 px square (about 7 x 7 of the D555's own depth pixels),
taken over pixels whose mirror through the corner is valid too, so the arm
over one side does not shift it. No surface is fitted to the depth, under a
marker or across the sheet. A read is kept when it spans its printed side
within 15%, and the most reads, one per code, are kept whose corners all lie
no farther apart than printed and no nearer than their chord on the tightest
skin the layout goes on, within 4 mm (`Tile.curve_radius_m`: the forearm tile
a 35 mm forearm, the silicone tile 100 mm, its mount reading 146-191 mm): a
false read stands a pitch or more from where the others put it. Of equal
groups the one nearest its printed distances is kept, never the first by
code, so two true reads and a stray beside them keep the true pair.

The published pose is the layout laid unstretched round a cylinder through the
kept corners (`fiducials.stencil.bent`: any axis in the print's plane, convex
to the camera, no tighter than 0.75 of the layout's skin radius): its origin
the print's centre on that skin, its z the skin's normal there. Markers along
one row or column, or fewer than three, cannot show a bend, and the pose is
then the flat layout's rigid fit, the chord plane of the markers in view,
whose tilt moves with whatever part the arm leaves visible (a synthetic 40 mm
forearm, half hidden, turned it 22°). On a live forearm (2026-10-20) the chord
plane tilted 16.7° median and 25.3° p95; the bent layout read a 59 mm skin and
put the centre's normal at 14.3° median and 20.0° p95, the centre and turn
within 0.2 mm and 0.3° of the chord plane's.

The drawing session reads the pose for the page's centre and turn and for its
wrist locate views (and, where a set-up still makes them, its first gauge
holds); it judges a moved sheet by the kept markers' rays and measures a
curved skin at its gauge holds, on the rig one at each stroke's start. A page
set up after a move is placed by the overhead's fresh pose alone, and an
overhead that reads none stops the run. The view that reads the most markers
anchors the pose. Fewer than two agreeing markers is no pose for that turn
(the arm over the sheet hides most of them), published `lost` with the reason.

Several sheets of one print can stand in the view: other skin mounts and
spares on the table, the page of the rig beside it. They read the same codes, so nothing in a read says
which sheet it lies on. Once the largest group is kept, the reads left are
grouped the same way and each further group is placed too. The target's pose
is the largest group's, and that is whichever sheet reads the most this turn,
so with two sheets of about the same size it changes from turn to turn. The
others ride in `support.copies`, each a pose, its sigmas and a support of its
own. Which sheet is the page is decided by where it stands, and only a reader
that knows where its arm is can say: the ROS bridge follows the sheet chosen
(`--sheet-at`) or set up, and never hands the page to another (`ros/README.md`,
section 4.3). The viewer draws the target as published. A small-marker tile keeps no read window on a turn that read
copies, since the window would hide all but one.

The translation sigma is the
markers' residual floored at 2 mm, and the rotation sigma a fixed 1.5°: the
depth and registration bias the markers cannot see. For a refused reference
(including a non-tile print), the observer publishes `lost` with the reason
if its manifest supplies valid `pattern_id` and `reference_id` values and the
reply does not already include that pattern. It omits references it cannot
identify. The service publishes each target as `tatbot.target-pose/1` on
`tatbot/tracking/target/<pattern_id>` with a `support` block: the anchor
camera, its marker count, ids and residual, both sigmas, the page corners
(`corners_m`, the pose's flat outline the viewer draws), the kept markers'
corners (`markers.ids[k]` names `anchor_points_m[4k:4k+4]`), the print's other
sheets in view (`copies`), and the observer's metadata. Before publication,
`stencild` writes the calibration bundle id, observer epoch, and
`motion_authority: false` into the target's support and each copy's support
block. A copy with a non-object `support` value causes the observer to
reject every target in that reply.

A measured target carries a finite 4×4 `world_from_target` matrix and finite,
nonnegative `translation_sigma_m` and `rotation_sigma_rad`. The observer
publishes all three fields as `null` for a lost target.

For each capture, `stencild` sends the estimator the manifest path in
`captures["overhead-depth"]`. Each frame entry records the lowercase SHA-256
digest of the bytes in its `payload_file`. If writing the capture fails,
`stencild` sends the reason in `errors["overhead-depth"]` with an empty capture map.

The configured turn period is one second. For the achieved turn rate, divide
the change in `turns` by elapsed seconds between samples from the same process.
All three trackers (`trackd`, `stencild` and `posed`) report `processing_p95_ms`
for the latest 100 processed frame sets (`trackd`) or completed turns
(`stencild`, `posed`), excluding the wait for the next input or turn. The
stencil observer's `capture_to_publication_p95_ms` covers the latest 100 target
messages, from each target's capture stamp to the start of publication.

The observer writes capture scratch to the service's managed memory directory
and durable estimates to its run log. When `--output` is passed, all three trackers rotate evidence before
writing a record that would take the current file over `--evidence-bytes`,
counting the record's final newline. A record larger than that limit is rejected
before rotation. Archives append `.1`, `.2` and so on to the exact `--output`
filename. The newest archive is `.1`, and `--evidence-files` counts the
current file.

Each turn, `stencild` counts directories under `stencils/references/` in the log
root that contain both `tracking.json` and `stencil.png`. It reloads the estimator
when the path, size, or mtime of either file or an adjacent `tile.json` changes.
During a reinstall the installer briefly withdraws `tracking.json`. A scan that
sees it missing skips that print and keeps the other installed prints available.
An empty or temporarily absent reference directory leaves the observer idle
until a later scan finds a print. Other errors opening the directory stop
the observer and identify the path in its log.

`--max-age-ms` (3 s) gates the input only: a turn whose selected exposure is
older than that, or more than 5 ms ahead of the host clock (the camera-to-host
timestamp mapping can read slightly ahead), is skipped before the estimator
runs and counted as a stale set. A measured result is published as measured
however long its turn took, stamped with its anchor exposure time. A `lost`
result uses the selected frame set's timestamp, so its age includes the time
spent looking for the print. A late pose is never turned into `lost`: the ROS
bridge holds the last measured pose through a `lost`, which would be older
still. The observer decides nothing about motion.

Each turn logs capture-write, estimator, publication, and observer-stage
timings with cumulative per-camera socket and selected frame counts and
sequence gaps. Each turn logs `ring_overwrites` for arrivals evicted at
capacity and `unselected_sets` for buffered sets discarded when the turn
selects an exposure. The service metrics also expose the stale-set count and
the last capture-to-publication age. The shared Rerun Session view includes
each measured target's live page outline under
`/world/tracking/target/<pattern_id>` beside the calibrated robot. A `lost`
sample clears that outline.

### Body observer (`posed`)

`posed` reads the overhead camera owner's socket and keeps the last RGB-D set
received while its estimator is busy. The default turn period is 200 ms.
With no pending set it waits. It skips a set older than `--max-age-ms`
(1000 ms by default) or more than 5 ms ahead of the host clock. A skipped set
increments `stale_sets` and produces no body message.

For a fresh set, `posed` calls `scripts/vision/pose_observer.py` and publishes
a valid reply as `tatbot.body-pose/2` on `tatbot/tracking/body/overhead`.
A measured body carries the colour exposure timestamp. A `lost` body carries
the selected set's timestamp. In a measured v2 payload,
`joint_rotations_camera_xyzw` follows `joint_names` for all 77 joints. Each
entry is the model's unit quaternion mapping a vector in catalogue rest axes
into colour-camera axes, or `null` for an unavailable rotation. The rotations
come from the same inference as the joint positions. Visibility still describes
the position confirmed by depth. Compose `world_from_camera_xyzw` on the left
to express a rotation in the world frame of `joints_m`. A lost payload omits
both rotation fields. A viewer built before v2 refuses these messages, so
deploy `tatbot-cockpit.service` before `tatbot-posed.service`, or both together.

The estimator runs GEM-X Body Pose on the colour image: one frame in, a
77-joint SOMA skeleton out. A monocular body model has two properties the
depth corrects:

- It knows the body's distance only up to scale. The skeleton is scaled about
  the camera centre, which leaves every joint on its pixel, to the scale the
  most joints' measured depths agree on. Fewer than four agreeing joints is no
  measurement, and the body is published `lost` with that reason.
- It always answers with a whole body, also for a person the view shows only
  an arm of. A joint is `visible` only when it projects inside the image and
  lies within 40 mm of where the depth says skin is, allowing for the limb's
  thickness there. Every other joint is the model's guess. It stays in the
  message, marked not visible, and the cockpit does not draw it.

The body model regresses the whole body from one crop, and its hands sit a few
centimetres off in the image. So a second model, GEM-X's 77-joint 2D keypoint
detector, reads each joint's pixel directly, and a joint it is confident of
is pinned there: the keypoint is lifted along its ray to the skin's depth
under it, and the joint's centre below the skin is the joint's position.

What the body model gets right is the person's proportions, so that is the
check on a keypoint. A lifted keypoint stays only when a bone to a
neighbouring lifted keypoint is 0.5 to 1.5 times the body model's own bone
between those joints, with 15 mm of slack. A keypoint alone on the table or
the robot, or a hand the detector collapsed to a point, has no such bone. An
earlier check on the distance to the body model's joint dropped 45% of the
hands the detector had found on a two-minute overhead recording, since from
that view the body model's hands lay a median 68 mm from them and its head and
feet 350 mm. With the keypoint detector installed only pinned joints are
`visible`: on that recording about 21 a frame, usually one or both hands,
sometimes a forearm up to the shoulder, a foot or the eyes. A shin or knee is
almost never found.

The detector also guesses a hidden limb onto whatever covers it, which under
this camera is the robot arm. `posed` follows `tatbot/arm/*/state`, the ROS
stack's `tatbot.arm-state/1`, and hands each turn's newest states to the
estimator. A keypoint lifted within 80 mm of the line between two of an arm's
link origins is the arm and no candidate for a joint; the payload's
`on_arm_count` says how many were. Only a state that places its links in the
world and is within one second of the capture is used. With no such state,
as while the stack is down, nothing is masked and a keypoint on the arm with a
plausible neighbour still passes.

In a measured payload, `pixels` gives each joint's position in the current
colour image (the keypoint's for a pinned joint) and `visible` says whether it
was confirmed.
For a joint visible in successive measurements,
the estimator averages its current 3D position with its previous smoothed
position before publishing `joints_m` in the camera world. A moving joint
can therefore project to a different pixel than the one in the message.
The payload also carries `joint_names`, each joint's parent in `parents`,
the applied `scale` and the model's name. A SOMA joint is named for the bone
it starts, so `LeftHand` is the left wrist and `LeftForeArm` the left elbow.
The estimator runs its person detector every tenth input image and whenever
it has no cached box. Of several detections it takes the one with the highest
score: the detector also offers a weaker, larger box over the person and the
robot arm, and a body fitted in that crop lands on the arm. The detector runs on the GPU when the venv's ONNX
Runtime has a CUDA provider, and on the CPU, far slower, with a line in the
run log when it has none.

When the calibration bundle is rewritten, `posed` reloads it and restarts its
estimator, so an adopted calibration needs no restart of the service.

The overhead view is narrow, so a seated or lying person is mostly outside it
and the visible joints are usually one arm and its hand. A wider fixed view is
the way to a whole skeleton; the observer's logic does not change with it.

The model is pinned in `config/pose-models/gem-x-v1.json`: the source commit,
the weight and geometry files by size and SHA-256, and their licences. Nothing
downloads them. They are installed once in the node's model directory and
hashed there with `pose_observer.py --audit <directory>`, and the estimator
refuses to start when a file is missing or not its pinned size. Its
interpreter is the release's `pose-venv`
(`scripts/vision/requirements-pose.txt`), which needs a CUDA device.

Like the stencil observer, `posed` opens no device and holds no motion
authority: a skeleton is a number for a consumer to compare, never a
permission.

With `page.body.mode: log` (`stack.yaml`) the drawing stack's bridge carries the
turns' arm and hand joints on the page message. During a wait for a sheet the
session then writes, beside its own verdict, whether the hand by the page stands
still and whether it is back where it stood before the wait (`tatbot_session.body`).
Log only, except that `mode: shorten` also lets it end a wait for a still sheet once
the arm has stood still and back for a few seconds; the page is set up afresh as
always, and nothing else stops or plans by it. With the robot over the
arm those joints are mostly unseen, so it says so.

`posed --output` is optional: omitting it writes no pose file to disk while
keeping bus messages, liveliness, metrics and exit behaviour unchanged.
`scripts/fleet_service.sh` leaves recording off by default and prints on start
whether poses are recorded. Set `TATBOT_POSE_RECORD=1` to pass
`--output "$RUN_DIR/bodies.jsonl"`; without it, a reader loses the last run's
replay evidence (`bodies.jsonl`) while live bus consumers and the fleet viewer
are unaffected.

### Deprojection and range

With matching D555 camera and robot-world bundles, consumers deproject
aligned Z16 using the native color rays and the paired depth-to-color
transform. Stencil tracking uses this conversion,
including the distortion convention and the native-depth-Z to color-Z
calculation. Camera points, fixed RGB observations and calibrated viewer frustums
follow [Robot, camera and simulator coordinates](#robot-camera-and-simulator-coordinates)
(`root_from_world @ world_from_camera`), with no additional arm-base translation.
The installed-scene input range is 0.3-1.5 m. A stale owner,
payload digest change, profile change, calibration mismatch, or missing RGB-D
member refuses the capture rather than silently falling back.

### Runtime optics and the bound model

The camera does not report one set of
optics for the life of a process. librealsense's thermal compensation re-reads
the device calibration table as the ASIC temperature moves (the D4xx host
monitor polls every 2 s and acts on 2 °C steps), and the D555 pushes each such
update over DDS as a `calibration-changed` notification that replaces the
stream profile's intrinsics in place: same profile id, same extrinsics. The
SDK align block, by contrast, freezes the aligned profile's intrinsics when it
is created. The owner therefore reads the model before every alignment,
rebuilds the align block when the model changes, withholds an exposure whose
aligned profile disagrees with it, and publishes the model it aligned with in
both `intrinsics` and `alignment_calibration`. Consumers keep that
frame-internal match exact: rays come from the frame's own intrinsics and must
equal the alignment model's colour optics to the digit, which is what
guarantees depth is deprojected on the grid the owner aligned to. Recorded
evidence replays under the same rule and involves no bundle.

The bundle binds one snapshot of those optics, so a live model can differ from
the bound one by the thermal drift alone. Observed on the installed D555 at
640x360: two frames from one owner process 77 minutes apart on 2026-09-16
reported fx 323.392 / fy 322.901 and then fx 323.216 / fy 322.726 (0.17 px,
5.4e-4 of the focal length) with the principal point and distortion
coefficients unchanged; the cold camera two days earlier reported fx 321.988
before warming to 323.129. The scan and stencil-tracking paths report ray
drift against the bound bundle but use each frame's aligned intrinsics for
deprojection; thermal focal drift does not hold a session. Image dimensions,
the lens model and its coefficients, the stream profile, and the device serial
(when recorded in the bundle) must still match. A calibration sweep requires
one unchanged native model across its shots.

### Motion authority

The D555 grants no motion authority until a measured camera-to-arm
registration is adopted (`tatbot ros calib overhead`, above). Timestamp alignment is
not that extrinsic. Even then a stencil page's overhead pose is a prior: the
drawing stack re-measures the page with the wrist camera and its touches
before it draws. The present mounting distance also
places part of the working surface near the lower edge of the camera's
preferred range, so placement and full-surface coverage must be rechecked
during that calibration.

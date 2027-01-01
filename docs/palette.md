---
summary: The two palettes, which one is on the rig, their frames and fiducials, and the separate rinse cup
updated: 2026-12-30
---

# Palette

The rig carries one of two palettes, swapped with the work. Both put
`palette_root` on the probe axis, and both are independent of the robot URDF.

- `merged_palette_v9` (`cad/merged-palette-v9`) for tattooing: seventeen ink
  caps, the touch probe, a Pi camera aimed at the probe ball and the drawing
  e-stop, wired to the palette Pi, which comes and goes with it.
- `ultrasound_palette_v1` (`cad/ultrasound-palette-v1`) for marker drawing and
  ultrasound: no caps and no camera. A Pico reads the e-stop and the probe and
  sends both over one USB cable to the station node.

The fitted palette follows the fitted tool: each palette lists the tool kinds
it `serves`, so `tatbot ros cartridge fit` of a needle cartridge fits v9 and of
the marker or the ultrasound probe fits v1, and says what the swap needs at the
rig. When the new palette's e-stop plugs into another node, run `tatbot ros
relay-install` there once, then `tatbot ros up`. `tatbot ros palette fit
<revision>` overrides the choice until the next cartridge fit; `tatbot ros
palette status` shows which is on and why. A program compiles against the caps
of the palette that serves its tool, and recorded cap contents stay while v1 is
on.

| Source | Meaning |
| --- | --- |
| `config/palette_geometry.json` | Every palette: its URDF and CAD design, the tool kinds it serves, and its `relay` (the node its e-stop and probe plug into, a machine switch, a camera) |
| `urdf/merged_palette_v9.urdf`, `urdf/ultrasound_palette_v1.urdf` | Each palette's body and fixed frames, generated from CAD |
| `urdf/meshes/palette/` | The body meshes |
| `config/palette.yaml` | Cap sizes, each palette's cap slots, and the rinse slot beside either |
| `config/fiducials.json` | The palette and rinse tag IDs and edge lengths |
| `config/palette_load.yaml` | Recorded slot contents and levels |

## Fixture identification

Use one 36h11 sticker per fixture with a 46 mm black square.

| Fixture | Inventory target | ID |
| --- | --- | --- |
| Small ultrasound / marker palette | `palette` | 1 |
| Ink-cap palette v9 | `inkcap_palette` | 2 |
| Rinse holder | `rinse` | 0 |

Use the [ink-cap tag sheet](inkcap_palette-tags-36h11.png) at 100% scale.
Replace the old v9 sticker before using the capped palette. Verify its orientation and
seat against that palette's URDF. Changing a sticker can change the measured seat.
Keep just the selected palette in view. The rinse holder may remain visible.
The overhead observation rejects duplicate or conflicting fixture IDs. A different
palette requires matching URDF and slot configuration on the arm's node. The detector
does not switch the contact procedure when it sees an unexpected fixture.

## Frames and tag

The small palette's frames; v9's are in `cad/merged-palette-v9/README.md`.
`palette_root` is on the probe axis, 55.6 mm under the center of the ball.
+X points from the probe toward the e-stop, +Y rearward, and +Z up.

| Frame | Position (mm) | Meaning |
| --- | --- | --- |
| `palette_probe_ball` | 0, 0, 55.6 | Center of the probe ball |
| `palette_estop` | 87.2, −63.5, 37 | E-stop panel |
| `palette_tag` | 14.8, −53.9, −5 | Center of the 46 mm AprilTag 36h11 ID 1, installed at 180° yaw |

`tatbot ros calib apply --run <wristcam-run>` adopts a measured tag seat in
the local checkout. It writes the design coordinates to the nearest 0.01 mm
and derives the URDF joint origin from those rounded coordinates.

## Measuring the palette pose

The probe calibration measures the station afresh in every run.
`tatbot ros station` places it in the arm's base from the overhead D555's
view of the palette tag and the arm's registration (`ros/README.md` §7).

`tatbot ros setup` also measures the drawing arm's station. To measure just
the station, run the station command.

```sh
tatbot ros station
```

The ROS stack and simulator read the full `palette_tag` transform from
the fitted palette's URDF with `tatbot_motion.station.palette_from_tag`. The stack
validates the views and carries the transform into the arm base. The
subsequent calibration run enforces freshness and checks for station
movement. Calibration requires a measured placement.

## Calibrating the rig with the palette

Use `tatbot ros setup --rig-only` without a holder, page, tile or limb.
The first pass needs an identified overhead bundle and two measured wrist
mounts for the fitted tool. To commission an empty rig, first run
`tatbot ros register --wrist-only --prior rest --adopt` for a coarse
registration and `tatbot ros setup --rig-only --from station` for the tool and
wrist measurements. Repeat the joint workflow after commissioning.

Leave the palette visible and stationary for the whole registration tour.
Run `tatbot ros setup --rig-only` once. The robot supplies the different
viewpoints. There is no timed handoff to the operator.

1. The D555 measures the palette at the start and after landing. The two
   D405s triangulate its corners and measure native depth at three headings.
   The D555 also observes the moving wrist tags. A shift between the opening
   and closing fixes invalidates the tour.
2. The fit uses the opening overhead observations, two stereo headings and
   about four fifths of the distinct wrist poses. It balances mean squared
   corner distances on the hub and palette with the stereo 3D center
   difference at a 1.5 mm scale. The D555 center comes from the tag's
   corners on shots with paired depth, held at the lean those corners show. Native overhead range supplies a
   separate drift reference. Its offset in base axes appears in
   `overhead_depth_minus_corners_mm`.
3. The frozen fit is checked against the closing observations, third stereo
   heading and reserved wrist poses. The reserved set includes the widest
   pair in XY (at least 100 mm apart) and samples the remaining tour in order.
   Repeated poses stay together. Training still needs at least 12 poses,
   per-tag coverage, acceptable residuals and leave-one-view-out stability.
   Both sets must pass the corner, 3 mm lateral and 3 mm height checks
   including native wrist depth. Held-out palette XY and wrist reprojection
   must improve on the installed registration.
4. Setup installs a passing result, remeasures the station and continues
   with the fitted tool. If the palette shifts between tasks, measure its
   current pose again. After moving the overhead camera or rebuilding the
   rig, repeat setup with the palette in its new position.

To measure the overhead camera alone, after moving it, use `tatbot ros setup
--only overhead`, the kiosk's camera calibration. The arm first looks for the
camera from positions spread over the space in front of it. Two positions that
show it a wrist sticker are usually enough to place it. The rest of the tour is
planned around that place, with the arm at least 100 mm from the camera's
housing, or 60 mm where 100 mm leaves too few positions. If the camera sees no
sticker from 16 positions, or stands where too few can be shown, the
calibration stops, changes nothing and says how to move the camera. The room's
keep-out map does not follow the camera: measure it again after a move.

For registration alone, use `tatbot ros register` to save a candidate or
`tatbot ros register --adopt` to install a passing one. Use `--plan-only`
for a nonmoving tour check. The `stationary` report checks consistency
at one palette location. It cannot establish accuracy at other locations.
For a deliberate transfer diagnostic, start with an uninstalled passing
candidate. Use `tatbot ros register --verify RUN` at a second location
at least 100 mm away. This optional test uses a fresh station reading and
scores the same frozen fit. Diagnostic comparisons can run later if the
rig binding still matches. Installing a saved fit through this separate
path still requires verification within ten minutes of its closing fix.

The planner samples wrist turns and tilts over the measured table, favouring
grids with at least three usable views per tag. It prints predicted counts
before the tour. Only actual detections count for adoption. It checks
travel and landing against the inflated scene and can redirect the last
quarter toward under-observed tags. An explicit `--center X Y` uses base
meters. An earlier `--prior RUN` on the same layout only guides planning.
Before the first pair the planner projects the white border into both
wrist views using the tag orientation and fitted camera mounts. It prefers
the heading with the most angular clearance and breaks ties toward rest.
After the first stereo pair, the planner uses the measured corners to rank
remaining headings by how much of the white border fits inside both images.
The target positions and travel checks stay the same.
Both the initial fit and verification retry a missed palette tag on a
padded image and then under locally normalized brightness. They still
require corner measurements in the original image and three distinct
stereo views. See `misses.jsonl` for missed camera roles and
`stereo.jsonl` for recovered frames per view (`normalized_frames`).
The setup preview is `tatbot ros setup --rig-only --dry-run`.

The ROS owner checks the fitted tool and installed palette files before
registration. The URDF, slot inventory and tag inventory must match the
physical palette. The station observation checks the sticker ID against the
installed model. After changing palettes or the tag seat, acquire a new
station fix and repeat any required probe measurements.

| Fitted tool | Palette | Measurements |
| --- | --- | --- |
| Tattoo pen with a supported needle tube | Ink caps and palette camera required | Probe touches, ball height from the palette camera, wrist camera fits and depth gauge checks |
| EagleView convex ultrasound | Small or ink-cap | Convex lens station touches and wrist camera mounts, kept separately from pen depth gauges |
| Felt marker or UV paint stick | Small or ink-cap | Contact-free wrist views of the tag |

The wrist run's `candidate.json` records the difference between the wrist
and overhead estimates of the tag pose under `rig_check`, plus the ball
position difference when touched. These diagnostics do not establish
absolute height. Setup keeps the fitted tool tip.

To measure the fitted tool alone, use `tatbot ros setup --only tool`. The
palette decides how a marker is measured:

- On the small palette, which has no camera, the side of a felt marker's nib
  touches the probe ball. The nib never comes down on the ball. The touches
  measure where the tip is across its axis and keep the length on record.
  Both wrist cameras then look at the nib. This takes about 17 minutes. The
  overhead can range the small palette two ways, about 10 mm apart, so the
  search starts between them and finds the top of the ball itself.
- On the ink-cap palette, the palette camera measures the marker, contact-free.

A marker that was never measured on the arm has no length on record. It needs
the ink-cap palette once. So does a UV paint stick every time, because its wax
would come off on the ball.

`tatbot ros setup --due` lists the overhead camera, the wrist cameras and the
fitted tool, when each was measured, and whether it is due. It moves nothing.
A part is due when it was never measured or is over a week old. The overhead
camera is also due when its last views of the wrist stickers no longer match
its calibration, the wrist cameras when one was replaced, and the tool when it
was fitted since. `--only overhead wrist tool` measures the parts named, in
that order.

The overhead camera is what sends a tool to the touch probe. If it has moved, a
tool measured there searches in the wrong place and finds nothing, so name
`overhead` before `tool`. The kiosk adds it by itself.

If registration succeeded and the rig is unchanged, resume the tool and
camera measurements with `tatbot ros setup --rig-only --from station`.
Use the full `tatbot ros setup` for holder and page measurements.

## The touch probe

The Pico reads the e-stop and touch probe. The wrist cameras can observe the
probe ball during station calibration. An upright touch locates the
ball through the installed tip. The convex wand uses a vertical grid
and complete arcs with the palette, rinse holder when present, and
overhead mount in the collision checks. An upright fit keeps the installed
length. If a convex wand has shifted in the jaws,
`tatbot ros calib run --convex-tilts` measures the apex and the ball together
using the palette alone. It writes a candidate for review. See
the calibration procedure in `ros/README.md` section 7.

## The rinse cup

Every rinse goes into one cup of water, 76 mm across and 38 mm high, in a
freestanding printed holder with its own AprilTag (36h11 ID 0) raised beside
the cup. `rinse_root` is on the cup's axis at the holder's underside, with
+X toward the tag. The cup stands on the pocket floor 4 mm up, and the tag's seat is 84 mm
from the axis and 32 mm up.

- Stand the holder where the arm reaches it and the overhead camera sees the
  tag while the arm is over the skin. A rinse goes at the station touch's
  heading, which is chosen with the cup counted among the caps a dip there
  clears (`ros/README.md` §7). Each station fix measures the holder. Between goals,
  the collision guard uses its last observed position when the saved fix includes it.
  A rinse still needs the holder's position from an observation in this run.
- Fill the cup to the height of the holder's tag for a water depth of 27 mm.
  `tatbot ros palette load CUP=water` declares the configured lower bound of
  20 mm. For a different fill, set a lower bound with `--level-mm CUP=<mm>`.
- The depth camera sees through the clear cup. A rinse requires an observation
  of the holder's tag in this run. See `ros/README.md` §6 for how a rinse aims.

## In the viewer and tests

The Rerun scene displays the palette body and the rinse holder at their
observed poses. The installed palette produces empty ink-cap layers. The
rinse layer displays the cup and its water at the declared level.

The offline ink, art, rig-queue and scene tests that dip, compile or render
caps name merged palette v9. Run them with `scripts/check tests`.

## Matched returns over a stationary palette

Use this diagnostic to separate approach direction from arm configuration.
It requires the installed registration, both independent hand-eye fits for
the fitted tool, a visible palette tag and a stationary palette throughout.
If the convex wand lacks hand-eye records, run
`tatbot ros calib wristcam --mount-only --camera wrist_1 --adopt` and
repeat with `wrist_2`. This fits the camera and tag together from
noncontact views, without updating the station touch, tag seat, lens
tip or pen gauges. The installation is specific to the fitted tool and
camera serial. Contact workflows still require their own station checks.

Start with the nonmoving check. It measures the station and checks a route
from rest. Each live pass plans again from measured joints and lands at the end.

```sh
tatbot ros register --approach-test upright --plan-only
tatbot ros register --approach-test upright
tatbot ros register --approach-test tilted --plan-only
tatbot ros register --approach-test tilted
```

For a distance comparison, use the same ordered headings at each placement.
For example, first check the route with
`tatbot ros register --palette-headings 75 60 0 60 75 --plan-only`,
then repeat without `--plan-only` for a noncontact recording. Move the
palette only between landed runs. The tool stays upright at each hold
100 mm above the tag by default. To vary height at fixed headings and
a common tag center, supply one height per heading, for example
`--palette-headings 30 30 0 0 0 0 30 30 --palette-heights-mm 80 100 100 80 100 80 80 100`.
The supported range spans the registration and paired wrist views (80–125 mm).
For field-position tests, add `--palette-offsets-mm` with one X Y pair
per heading. These are TCP shifts along the upright tool’s local axes,
in integer millimeters within 35 mm of center. Zero is the default.
For example, `--palette-headings 30 30 -60 -60 --palette-offsets-mm -10 0 10 0 -10 0 10 0`
moves the target across the images at each heading. Check the measured
pixel coordinates before comparing headings. Each offset is included
in the travel and landing checks and recorded as `offset_mm` per hold.
Each pair allows two fresh retries at the same pose if detection fails,
including the paired wrist detector’s border retry. Every hold must pass the travel, return and
observation checks. The command never adopts a fit. The `ros-approach`
run saves each wrist’s native depth frames with camera metadata in
`returns.jsonl` and adjacent NPZ files, plus aligned overhead depth
in `opening/` and `closing/`. Compare only matching bindings and poses.

Each upright or tilted return test uses one tool pose 100 mm above the tag, upright or tilted 10°
either way about base X or Y. The planner ranks heading and tilt together
by how much margin the tag border has in the tighter wrist view. Each
return records its target pose in `holds.jsonl`. A raised detour changes
the elbow configuration by at least
8° at joint 3. At each configuration the arm approaches the same pose
four times per joint, reversing direction in an ABBA sequence. A nominal
3° excursion generates Cartesian waypoints. The session flies them as
view moves. Reaching the waypoint alone cannot establish direction.
The test checks the measured last degree for gaps and reversals and
requires still stereo observations on all 16 returns.

Find the run with `tatbot logs last ros-approach`. A complete live
`approach.json` gives the change in inferred palette center in base
millimeters, configuration 1 minus 0 and positive minus negative
approaches, alongside same-direction repeat distances. Compare each
contrast with those distances, the opening and closing station shift,
and the overhead pixel shifts of hub tags visible in all four images.
An empty hub comparison means no common tag. The joint traces in
`joint-traces.jsonl` contain monotonic receipt seconds followed by all
joint angles in radians. Inspect co-motion there and in `returns.jsonl`.
Other joints move during a reversal and time drift can bias the
configuration comparison. These differences alone cannot identify
backlash in one joint. The test writes no candidate and excludes adoption.

## Paired wrist calibration

With both fitted camera records and a stationary palette visible, plan
a noncontact tour, then run it with the same tool.

```sh
tatbot ros register --approach-test paired-wrist --plan-only
tatbot ros register --approach-test paired-wrist
```

The route follows the observed square orientation and checks every
transition and landing. If all square-aligned routes fail, the planner
tries an upright transition between the two opposite 9° inclinations,
first aligned and then with both headings shifted together by ±10°.
The transition supplies no calibration data. The tour collects 21 still pairs. At two headings a
quarter turn apart, the fit uses 100 and 125 mm tool heights over the
tag at 0° and ±12° tilt. Six holds at 112 mm and three at other headings
are reserved for scoring. If either wrist misses the tag, the arm stays
still for up to two fresh paired attempts. Every pair must pass the
original frame and stillness checks. In paired and custom palette tours,
if the raw and padded images both miss the tag, the detector also tries
smoothing the decoder input and dividing by local mean brightness. A single decoded square must still
support a four-edge fit on the original pixels. Each recorded view counts
such recoveries in `normalized_frames`. The height is the tool clearance target above
the tag plane. Optical ranges depend on the installed tool and mounts.

The candidate uses only training image corners and arm poses. The D555
seeds the free tag pose and checks that the palette stayed still.
The installed baseline gets its own tag pose from the same training views.
Both estimates are frozen before scoring the withheld images.

After landing, each native burst provides an independent range check.
The inner 65% of the tag supports an inverse-depth plane intersected
with the color ray through the undistorted diagonal crossing.
For each device, `depth.by_role` reports the median training ratio of
single-image square Z to native Z and compares raw and scaled errors
at withheld distances and headings. The scale remains diagnostic.
Inspect `depth.why` separately for regressions and excessive pair gaps.
An unsupported plane withholds the depth comparison while preserving
the optical result. Missing bursts or mismatched camera records
invalidate the capture.

Read `paired-wrist.json` under `tatbot logs last ros-approach`. It records
`mount_from_camera` in meters by role, the tool and serial binding,
pixel RMS per camera and stereo center errors against each training
tag pose. Schema `tatbot.paired-wrist/3` records per-view plane support and
camera-frame centers in `depth_observations` and 3D native center differences
in `depth_gap_mm` and `depth_gap_rms_mm` for each group. An incomplete route, missing observations or inconsistent
stereo rays prevent a result. A mount outside the model check, excessive
corner RMS or worse center RMS in either withheld group fails the
comparison. This is a relative test at one placement. Check other
placements and elbow configurations before using any candidate.
The command refuses adoption and leaves the live hand-eye files, depth
gauges, tool tip and overhead registration untouched.

### Checking tilt against the overhead view

After landing, `hub_contrast` compares opposite tilts at equal heading and
height. Each comparison needs the **same hub sticker** in both overhead
images. It compares the observed change in the four corners with two
predictions. `fk_rms_px` uses the recorded arm poses and current sticker
layout. `translated_rms_px` also moves the entire hub by the opposite of
the palette displacement measured with the candidate wrist mounts. The
two views share that displacement equally. Each matched pose pair gets
one vote in the overall RMS, regardless of how many stickers it shows.

`primary_only` uses live detections. The main comparison also includes
`jpeg_additions` from the saved overhead images. A second decode at twice
the resolution must agree with an edge fit on the original image grid.
Missing pairs remain unscored. Inspect the number of matched pairs and
the two results before interpreting an improvement. A static pixel bias
cancels in the difference. An uncertain sticker position can still affect
the projection differently across tilts. This tests only a shared rigid
translation. It cannot isolate rotation, flex, or a particular joint.
These comparisons never change the fit, its decision or any live transform.

Under `placement`, a positive `mse_gap_px2` favors the arm poses. To test
sensitivity to sticker placement, shift each sticker consistently in mount
coordinates across all observations. `linearized_tie_mm` estimates the
smallest common displacement allowance per sticker that could erase the
difference if each moved in its most unfavorable direction. It uses local
derivatives of the mean squared error gap. A null value means negligible
first-order sensitivity. Compare this scale with mounting uncertainty.
It is neither a measurement of sticker error nor an adjustment to apply.

### Separating stereo geometry from arm alignment

The report details the optical candidate under `staged_stereo`. First it
fits a transform from the first camera in `roles` into the second
(`second_from_first`, translation in meters). It uses only the training
color corners, fixed camera intrinsics and inventory tag size. Each
pair gets a free tag pose, so this step does not use arm poses, native
depth or overhead measurements. The reported `reprojection_rms_px`
describes this step. A printed size error changes the inferred scale.

The second step locks that relative transform and fits one rigid
alignment to the tool mount and one stationary tag pose using the
training arm poses and color corners. The overhead pose seeds the free
tag pose. The top-level candidate and `staged_stereo` share the
same optical scores and verdict.

For each group, match `steps` to the captured holds. Compare
`stereo_edges_mm` (four reconstructed side lengths per hold) across
heights and inclinations. A rigid tag should keep the same size.
`native_minus_stereo_z_mm` reports per-camera optical Z differences
in that same order. Positive means native depth placed the center
farther away. A discrepancy can reflect either estimate. Never apply
these differences as tool trims. Neither comparison uses the overhead
camera as a reference. Before changing mounts, check the frozen result
at separate palette placements and re-evaluate overhead registration.

Each entry in `depth_observations` also includes a `range_check` per
camera. It compares native optical Z to the distance estimated from
that camera’s own color corners and the configured tag size. Check
`corner_rms_px` before interpreting `native_minus_pnp_z_mm`. Compare
`native_to_pnp_ratio` between cameras at the same hold. Dividing one
ratio by the other cancels a common tag size error. The result can
reveal a mismatch between the two cameras’ color and depth measurements
even with no hand-eye transforms. It cannot identify which sensor is
correct. A failed pose estimate records `why` instead of a measurement.

The nested `staged_stereo.relative_depth` diagnostic starts from the optical
stereo result and fits one rigid camera-to-camera transform with one free
square pose per training pair. It combines color corners with the native
center separation, without arm poses or overhead coordinates. Each group
reports the RMS native center separation, side length error against the
inventory square and worst corner ray gap per pair, all in mm. The
`second_from_first` transform maps the first listed optical frame into
the second. It cannot locate the pair on the wrist. It never changes
the command verdict or the installed cameras.

Each installed and candidate score includes `opposite_tilts`. Within a
group, the comparison pairs equal heights and headings at opposite
inclinations. It maps the negative tilt into the positive tilt using
the arm's reported mount poses (`fk`) and, separately, the four triangulated
palette corners (`stereo`). Compare the turn in degrees and the signed
translation along that turn's axis in mm. Both quantities are invariant
under a fixed change of mount frame. This check needs neither the D555 nor
the placement of the wrist stickers. A persistent difference can reflect
errors in stereo geometry, arm motion, flex or a moving target. It does
not identify a particular joint. An ambiguous axis is marked unavailable.

### Repeating an overhead registration hold

To investigate a drift warning, choose one to four tilted hold numbers
from the zero-based `holds.jsonl` of a passing joint registration tour.
The installed registration, tool, cameras and palette identity must
still match that tour's opening record. Keep the palette stationary
during the test. Use the tour's run ID for `RUN` and replace the sample
hold numbers with the views under investigation.

```sh
tatbot ros register --inclination-test RUN 2 5 --plan-only
tatbot ros register --inclination-test RUN 2 5
```

The planner rechecks travel and landing from current geometry. Each block
uses upright, tilted, upright, tilted and upright at the same TCP position
and heading. A checked upright waypoint may precede the block. Only the
five stationary exposures count. The arm can reach the same target with
different joint angles. Compare the measured joints as well as the images.

Read `approach.json` and `holds.jsonl` in the resulting `ros-approach` log.
Each block reports the installed transform’s per-image median and the mean corner
error for each sticker visible through the whole block. No shared sticker
makes that comparison inconclusive. The diagnostic fits and adopts nothing.
The running monitor evaluates its own sequence of exposures independently.

### Checking overhead registration during a session

On real hardware, `tatbot ros status` shows two independent observations.
Neither changes the transform used for motion or stops a stroke that is being drawn.

- **Wrist tags.** Joint registration saves the initial wrist-only projection
  before fitting the palette. The monitor uses this frozen reference with
  the launched URDF, matching camera optics, and joint samples bracketing
  each color exposure. It also records the installed transform's score for
  comparison. An older verified fit can recover its reference from the
  original training captures if the bundle hash, observation count and
  saved validation metrics agree. If the reference is unavailable, or
  tool or joint offsets differ, status identifies the fallback to the
  installed transform. Moving joints or hidden tags give no wrist evidence.
- **Palette depth.** Keep the verified palette flat on the same surface.
  The D555 fits a plane to aligned depth inside its tag, even when no
  wrist tags are visible. The check compares the tag's height in base
  coordinates with its measured height at verification. It ignores lateral
  placement. A raised palette or changed table can also produce a warning.
  Missing, ambiguous or different palettes, insufficient depth and unmatched
  timestamps give no depth evidence. A different palette requires a new
  joint verification to supply its own depth reference.

Three distinct samples at most four seconds apart confirm a warning on
either channel. The wrist limit is 4 px at 1280 width, scaled with image
width, using the median of visible tags' mean corner distances. The
provisional depth limit is 2 mm in the same direction for all three
samples. Each channel needs three low observations to clear its own
warning. Loss of sight preserves it. A new registration or stack resets
the evidence. A missing monitor heartbeat expires to unavailable.

The live depth topic shares aligned captures at color rate (normally
1 Hz) without increasing the bag depth rate. Setting `depth_every_s` to
zero disables both depth streams. Inspect `registration-watch.jsonl` in
the stack run for `reference`, `last`, `installed` and `depth`. The top-level
`alert` combines the wrist and depth warnings. A persistent warning calls
for checking the camera, base, and palette before repeating registration.
These readings do not measure tip accuracy.

A drawing on stickers reads the same rows. Once the wrist warning has stood for
15 s for the registration in use, the overhead camera places no page: the drawing
pauses before its next page set-up and asks for `tatbot ros register`.

A calibration reads them too. When the wrist warning has stood for 15 s
for the registration in use, one that needs the palette's place does not start, and
asks for the overhead camera to be measured again. Each row also holds where
the palette's own tag stands in the picture (`palette`). During a tool's
touches a shift of more than 4 px at 1280 width in two pictures running
cancels the touch and lifts the arm. A covered tag stops nothing.


### Measuring the small palette probe

With the same fitted small palette and sticker, record separate stationary
palette tours with at least three visible headings per group. Label the
ball center in the original color images. Supply a JSON object with
`fit` and `verify` maps keyed by distinct run IDs. Each value is an array
in hold order. Use `[[u1,v1],[u2,v2]]` in recorded wrist order or `null`
for an obscured pair. Run `tatbot ros calib apply --palette-probe labels.json`
while landed, then `tatbot ros station` to refresh the guard.

The owner reconstructs the ball relative to the measured square from
training stereo geometry and checks it against the verification tour.
The profile binds the result to the palette revision, URDF digest and
tag identity. Re-measure after changing the sticker or probe.
The station uses level corner poses with independent overhead depth support
and reports the difference in `range_check`. A changed measurement invalidates
previous station touches. Other palettes retain their original placement.

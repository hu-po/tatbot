# Tatbot on ROS 2

Tatbot's autonomous drawing stack on ROS 2 Jazzy (`rmw_zenoh`) — the only physical drawing path. It compiles acquired artwork into a robot program, registers the page and tools to the arm (`xarm`, UFACTORY xArm 7), and executes strokes, dips, rinses, and cartridge swaps.

## 1. Rules for this folder

1. **One implementation per concern.** One arm-owner process (`tatbot_hardware`), one planner (`tatbot_motion`), one e-stop reader, one kinematics source (URDF via Pinocchio and tf2), one executor (`tatbot_session`), one run format.
2. **Only named unsafe states block motion:** e-stop, controller/joint limits, controller collision trip (C31), plan-time depth bound (`safety.max_depth_below_surface_m`), tracking stall, measured over-velocity, and a first command stepping away from the measured pose. Calibration residuals, freshness, and quality metrics are logged, never gated.
3. **Every tolerance names its bench basis.** Tolerances must stay looser than the arm's measured noise (e.g. 1–2 mrad rest sag, ~95 ms feedback lag).
4. **Fresh page pose and height per run.** Overhead D555 (`constellationd` → `tatbot_bridge`) places the page in `world`; wrist D405s (`tatbot_session.gauge` and `track`) refine in-plane markers and measure local skin height (`~/tatbot-ros/calib/wrist-gauge-<arm>-<role>.json`). Tool slip or cartridge swap expires the gauge fit (not yet auto-detected).
5. **Structural budget (`scripts/check ros-budget`):** ≤ 8 custom interfaces and ≤ 3 launch files.
6. **Hardware/sim parity:** `tatbot_ink` and `tatbot_motion` import without ROS so the operator node, simulator batch driver, and arm node run identical compile and planning code.

## 2. Architecture

```
operator node                         ros node (aarch64, real time)
─────────────                         ─────────────────────────────────────────────────
tatbot CLI ── role routing ────────▶  tatbot_session (rclpy orchestrator)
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
camera owner:  visiond (D555) + constellationd ── zenoh bus ──▶ tatbot_bridge → /tatbot/page
rerun-server:  fleet Rerun hub ◀── tatbot_rerun (via tatbot_rerun.start() only)
tatbot bus:    tatbot_session wrist tap ── tatbot/vision/d405/<camera> ──▶ tatbot_rerun, cockpit
```

### Packages

| Package | Language | Responsibility |
|---|---|---|
| `tatbot_hardware` | C++ | `ros2_control` `SystemInterface` on xArm SDK (`xarm_backend`, `sim_backend`, `fake_backend`); owns e-stop/probe reader, 400 Hz `fast_error()` latch, velocity/stall guards, landing, and flight ring |
| `tatbot_description` | Python/xacro | Generates xArm + tool URDF, `ros2_control` tags, and controller YAML (`urdf/xarm7.urdf`; the palettes' and `urdf/rinse.urdf` are their CAD builds') |
| `tatbot_interfaces` | IDL | Custom ROS 2 actions, services, and messages (§9) |
| `tatbot_ink` | Python (no ROS) | Acquired paths → `program.json`: rigid placement, ink bindings, timed chunks, `preview.svg` |
| `tatbot_motion` | Python + C++17 (`_native`, no ROS) | Station geometry, Cartesian stroke/dip/rinse planning, depth-bound check, GIL-free native Pinocchio/Coal/Eigen kernels (CLIK, collision guard, time-law ramp, `surface.unfold`) with parity-tested pure-Python fallback, workspace keep-outs |
| `tatbot_session` | Python (`rclpy`) | Per-arm executor, `PageFilter` + multi-tracker mode switching (`track.py`), wrist gauge (`gauge.py`), curved surface fitting (`curved.py`), ledger, continue/land |
| `tatbot_calib` | Python | Station fix, arm registration, probe/sweep tool tips, `wristcam` hand-eye, `gauge`, `swap`; candidate → `apply` |
| `tatbot_bridge` | Python | Zenoh → ROS bridge for overhead constellation page poses (`/tatbot/page`, `tf2`), body pose, and blind-setup capture queries |
| `tatbot_bringup` | launch/YAML | Launch files (`stack.launch.py`), `config/stack.yaml`, `rmw_zenoh` config, systemd templates |
| `tatbot_rerun` | Python | ROS → Rerun bridge for the Demo tab (`tatbot_contracts.ros_scene`, `ros_status`); display-only, never gates motion |

## 3. Frames

| Frame | Meaning | Source |
|---|---|---|
| `world` | Overhead D555 colour optical frame | Camera calibration bundle (`tatbot ros register`) |
| `<arm>/base_link` | Root of `xarm` subtree | Adopted arm registration (or nominal URDF mount) via `robot_state_publisher` |
| `<arm>/tool_mount` | R7's tool bore face, kept by the wrist hub's ports, on link 7 | `urdf/xarm7.urdf` |
| `<arm>/tcp` | Fitted tool working point (cartridge tube end or tip) | Runtime fitted-cartridge record (§6, §7) |
| `page/...` | Active constellation page (or `page/fixed_<arm>`); +z out of surface | `tatbot_bridge` `/tatbot/page`, refined by wrist holds/gauge |
| `<arm>/station` | Palette root (the fitted palette's URDF, `docs/palette.md`): probe axis 55.6 mm below ball centre | Registered per run via `tatbot ros station` (§7) |
| `rinse_root`, `rinse_cup` | Freestanding rinse holder (`urdf/rinse.urdf`, tag 36h11 ID 0) | Read beside the palette during `tatbot ros station` |
| `station/inkcap_<size>_<n>` | merged palette v9's 17 cap floors (`L1`–`L3`, `M1`–`M4`, `S1`–`S10`; `config/palette.yaml`) | `urdf/merged_palette_v9.urdf` |

## 4. From acquired DBV3 artwork to skin

### 4.1 Generate and place
`tatbot drawingbot generate` or `tatbot art separate` produces acquired metric paths (`tatbot.artwork/1`); Inkmap (`docs/inkmap.md`) places source art on a body and exports a brief.

### 4.2 Prepare: `tatbot_ink`
`tatbot ros compile` (`ros/tatbot_ink/`) binds paths to resources/inks, checks light-over-dark ordering and dose stats, and writes a deterministic `program.json` + `preview.svg`.

### 4.3 Register
Before drawing, the session acquires the page in `world` from `/tatbot/page`. On curved pages (`page.surface.mode: fitted`, default), `setup_page` lays the page on the overhead's constellation stickers once five exposures show the same two of them still (`constellation.still_overhead_corners`; of a reference holding overhead bias, two calibrated stickers, its other steady stickers coming with them, or one calibrated with another only while no exposure shows a calibrated pair; an exposure showing no calibrated sticker never dates the lock), reads the overhead again before the arm leaves for that page (a sheet gone or moved stops the set-up as a move does), and takes a wrist gauge hold before each stroke's hover (`curved.py`, `hold_record.py`). Curved wrist gauge holds and tracking orient the camera in precedence order: explicit calibrated `wrist-turn`, else hand-eye `mount_from_camera` via `<arm>/tool_mount` FK, else per-hold sticker-PnP turn (using exact iterative `inverse_brown_conrady` undistortion), else URDF CAD with `camera_tilt` fitted and applied only to unturned holds. An initial multi-hold curved set-up (`_stroke_hold`) orders warmup holds from the crown (nearest the page origin) outward by nearest-neighbor chaining—moving a crown-side `start` hold first when every warmup hold sits on a wide dome rim (`> 50` mm)—and seeds unmeasured flank holds locally from nearby active fresh constellation stickers (`_constellation_skin_seed`, keeping the 15 mm `CONSTELLATION_DOME_MARGIN_M` intact unless a valid lowering `< 0` flank seed applies and never leaking an unread sticker offset or wide-rim `_hold_low` inward toward the crown) or a conservative outward dome tangent (`_skin_tangent_seed`) so flank holds stay inside D405 range without risking crown contact. Curved wrist-gauge fits (`gauge._curved`) mask the pen nozzle/collar behind `tip_cam_m` and reject edge-on plane normals (`> 75°` off the pen axis), quadric normals turning `> 40°` off their plane normal, empty inner rings, and wild quadric extrapolations (`|k0| > max(10 mm, 0.6 * core_m)`). `_stroke_hold` fails closed without placing the page or drawing strokes when valid gauge holds fall short of quorum (2/2, 2/3, 3/4, 3/5, `max(3, ceil(0.6 * planned))`), when missed flank holds collapse a 2D planned layout (`>= 5` mm minor span) below `min(4 mm, 0.5 * planned_minor)`, or when kept holds contradict each other in height past physical surface slope (`5 mm + 1.25 * d_xy`) or leave-one-out residual (`8 mm + 0.35 * d_near`). When no `site_prior` is active, `page.surface.dome` is enabled (default), and the measured holds pass the convex dome-cap screen (`tatbot_motion.dome.fit_dome_cap`), `curved.fit` samples an analytic spherical or ellipsoidal dome cap across the drawing footprint into the standard `HeightField` while retaining the measured holds' `support_extent` separately for skin-stop and hover support checks, avoiding flat-plane rim extrapolation and stiffness flattening on unlabeled curved domes while falling back identically to the thin-plate spline on flat, cylindrical, saddle, or under-constrained surfaces. On flat pages (`mode: plane`), locate views and plane fits run at setup.

With `page.track.away.retreat_s` enabled, a watched constellation setup waits at the clear pose for the overhead to see two sheet stickers after the old exposures retire. Time spent planning already counts toward that window. If that window expires blind, or the fresh readings show a shift past `page.track.stop_m`, the watched setup stops before dispatch. On unconfigured-reference constellation re-setups (placed-frame or live-scanned sessions without a stored `page.constellation.reference`), `_scan_constellation_page` carries the goal's established active reference-to-frame anchor (never downgraded by an intermediate overhead-only detour, with peeled markers excluded) onto both pre-scan overhead stickers and freshly scanned stickers. Stored-reference (`frame` + `reference`) re-setups that fall through to `_scan_constellation_page` (for example with `wait_for_entry_s=0`) anchor pre-scan views from their configured reference the same way. Pre-scan anchoring and raw-overhead fallbacks align through `align_reference_to_overhead(..., transfer_bias=True)`, preserving calibrated `overhead_bias` without trusting overhead tag tilt. Post-scan wrist-to-wrist carries solve full 3D SE(3) `kabsch_se3` (`align_wrist_references`) across `>= 2` shared wrist-triangulated stickers—including 2-sticker and collinear rows, excluding overhead-only extended stickers, and falling back to `>= 3` 2D-spread shared stickers only when fewer than 2 wrist-triangulated stickers overlap—validated against tag orientation and the 30 mm RMSE bound. If no valid anchor aligns within the 0.25 m sanity radius (or fewer than 2 wrist-triangulated stickers match on a non-spread set), setup falls back cleanly to `fit_constellation_frame` with no stale pre-move tilt; if a partial re-setup aborts on `SheetMoved`, the prior active reference, frame, tracker, and watch corners are restored intact.

### 4.4 Execute: `tatbot_session`
`executor.py` sequences ops (`stroke`, `dip`, `rinse`, `tool_change`) via `tatbot_motion` and `FollowJointTrajectory`, logging `ledger.jsonl`, `track.jsonl`, and `track-readings.jsonl`.
- **Tracking & page motion (`track.py`, `page_filter.py`, `watch.py`):** Fuses wrist and overhead marker readings through `PageFilter` (with `off`/`shadow`/`fused` modes selected by `config/tracking-profiles.yaml`, `docs/tracking.md`). Stroke plans use the correction at dispatch. Moving curved-surface skin fits (`_moving_skin_fit`) evaluate the full carried wrist ring via `PageSurface.heights_over_extrapolated` (linear tangent continuation outside `HeightField.extent`, also used for `curved.stopped_gaps`'s whole-ring check), keep the existing page-axis span qualifications for protective tilt (including `curved.skin_tilt` and the supported-extent tilt vote whenever it qualified so a flat outer region cannot dilute a protective hard-tilt stop), and apply stricter 2D principal-axis conditioning to the slope's actual retained refit inliers solely for TCP projection during `PHASE_DRAW` (logging `phase`, `skin_gap_m`, `skin_gap_ring_med_m`, `skin_ring_offset_m`, and `skin_in_extent_share`, falling back to ring median otherwise). Hard-stop gap judgment evaluates both the new estimate and any qualified supported-extent median (`>= 50` in-extent points) against `skin_stop_m` / `skin_stop_under_m` with ride applied, each sample advancing its reader's stop count at most once even when both estimates breach (consecutive identical breaches within 2 µm across readers are deduplicated when `skin_stop_frames > 1`), while logging and draw-follow keep the new estimate. On a constellation page, bare skin vouches for an unread print only when the new estimate and any qualified supported median both lie within `WATCH_RISE_M` of the field; an unvouched mid-stroke wrist-unread stop marks `_afresh` and routes through retract, stillness wait, and full fresh setup (clearing carried holds, requiring fresh gauge holds before approach, and stopping if overhead stays blind), and an unread hover treats the sheet as possibly departed (`_constellation_may_have_left`) unless the newest overhead exposure since `_unseen_since()` aligns `>= 2` calibrated markers within reach with no subsequent lost frame. The single-step tilt stop compares consecutive protective tilts and, when both frames carry one, consecutive qualified supported-extent fits. Valid skin-gap readings across all capture phases (including `PHASE_DESCEND`, `PHASE_SETTLE`, `PHASE_LIFT`, `PHASE_TRAVEL`, and unknown phase) still reach protective gap stops from both readers; publishing true non-flying `phase` lets `PageFilter.watch` keep two stops during `PHASE_DESCEND` and `PHASE_SETTLE` without fusing fast-motion frames into `PageFilter`: a lateral reading past the outlier gate (`held`, the `page.track.stop_m` jump stop) and a marker turn about the tip past `turn_gate_rad` (judged against the drawing's sheet at `MOVED_RAD`, as a fused turn is). A goal ended early records an effective end cutoff on the originating goal's clock: a take, cancel, or stop records the session-clock time the executor's stop check first asked for it (never past the knot reached), a chain records its splice knot, and an observed successor start or cleared goal also bounds it (the earliest wins). Exposures acquired after the cutoff retain protective gap judgment while losing `PHASE_DRAW`, hold trim, hold baseline and draw-follow eligibility; one acquired between the key press and that check (one driver poll) still counts as the hold's. Draw-follow (`_gap_reads` / `_follow_gap`) requires positive `PHASE_DRAW` provenance on the active attempt, while TCP projection, `tip_clearance_m` / `delta_clearance_m`, and quality advisories require positive `PHASE_DRAW` provenance (advisories keyed by `(op_id, attempt)`). A confirmed mid-draw move with `page.track.stop_m` enabled retracts and waits for stillness before fresh setup; when the relay confirms `machine.is_off()` and the tube stands under risen skin over the set-up surface (by the higher of finite overhead rise and an accepted positive rising-skin wrist depth stop from the current active attempt, applied only when the tip is supported inside the fitted `setup_surface()` and consumed on the first retract dispatch), `_retract()` skips its gentle start while keeping `free_yaw_after_m` and overhead-only clearance credit intact. On resume, an eligible flat page can be carried within `page.track.retrack_m`.
- **Depth hold (`pen.trim.hold`).** A needle cartridge holds on the substrates `hold.substrates` names. Any pen that meets the skin holds when the run asks (`tatbot ros draw --depth-hold`, the program's `depth_hold`). A rehearsal never holds. Before the first dip, the arm visits one or more points on the cartridge’s strokes. In the default `preview` mode the relay confirms power off before descent and the machine stays off through withdrawal. Fn+S and Fn+W adjust the wet trim and Fn+E accepts it. When taken, the executor records the cartridge's optional baseline `hold_tip_clearance_m` (median wrist `gauge.height` over eligible `PHASE_DRAW` hold frames matching the cartridge, hold attempt, and applied trajectory trim, or `None` when none match; in `touch` mode this reflects skin contact whereas default `preview` mode reflects the deliberately lifted preview height, potentially clamped at the preview floor) so `PHASE_DRAW` moving frames log `tip_clearance_m` and `delta_clearance_m` and emit a non-blocking `Event.KIND_PAGE` advisory after 2 consecutive distinct primary `PHASE_DRAW` frames within the same `(op_id, attempt)` with `delta_clearance_m > +2.0 mm` (calibrated against touch-mode hold clearance), `skin_gap_m < -2.5 mm`, or `skin_tilt_rad > 15 deg`. The preview tube target is the higher of the trimmed ride plus `preview_lift_m` (1.0 mm) and the datasheet reach plus `preview_clearance_m` (2.7 mm) above the fitted surface. A 4.0 mm cartridge therefore previews at least 6.7 mm above that surface, even with a negative wet trim. The preview approach starts with that target in its plan. Key changes ease from it. Wet strokes use the selected trim.
  - On a fresh curved page with several resources, a multi-point series selects warmup holds along the active resource's strokes. When those strokes lie along a line, the executor covers distant vertices along it and reserves room for an off-axis point from another resource. If the whole design is narrow, it reserves that slot only when the wide wrist gauge can use a flank inside the clear area. The stroke start and flank both count toward the warmup budget.
  - A pen with no machine (a felt marker) holds in `touch`, once, at its first stroke's start and its own stroke height, `hold.start_m` up or at `--trim-mm`. Fn+S lowers it until the tip touches, Fn+W lifts it, Fn+E takes it, and its strokes draw at that trim. It reads no palette.
  - With explicit `mode: tactile`, the dry needle runs at the trimmed stroke ride for tactile selection. A multi-point tactile series applies `draw_offset_m` to its final wet trim. Each `depth_hold` row records its mode. A partial series resumes with samples from the same mode.
  - During the descent and dwell, an enabled wrist tracker requests a full print reading on the skin-depth cadence (0.1 s), or the configured stroke interval if faster. Each fresh capture and fit uses the existing bounded worker queue. The overhead checks each new exposure for a slide and periodically checks recent exposures for a confirmed rise, tilt or turn, including during wrist tracking.
  - A detected move stops the hold and requests power off. Before retrying, the executor retracts from the stopped pose. A simultaneous hardware latch keeps its normal handling, including immediate withdrawal for a snag and a decision on the third snag. The pen waits clear for stillness. That wait can continue while the sheet is out of view. Before fresh setup, the relay must confirm power off within `machine.confirm_s` of the confirmation check. Constellation setup requires fresh overhead readings.
  - The take key captures the requested trim. With power off, the pen lifts and the executor judges the outgoing wrist readings, including submitted depth fits, before accepting the sample. A later trim key leaves the recorded selection intact. Failed fits are logged. On a latch or cancellation, any late move judgment belongs to the interrupted hold.
  - When a move or a second snag requires fresh setup, a `left` row with the reason in `moved` invalidates the incomplete series. A move detected while approaching a multi-point sample writes this row before the protective retract. A retry or resume starts that series again at `hold.start_m`. A cancel with no move recorded keeps earlier samples. A single-point hold keeps its keyed trim. After `SETUP_MOVES` consecutive move stops at the same sample the run ends at rest.
- **Height & ride (`gauge.py`, `motion.yaml`, `pace.py`):** `pen.mode: ride` holds the calibrated TCP at `pen.ride.fraction * stroke_mm` above the gauged skin (default `0.425` = 1.7 mm on a 4.0 mm stroke; `press` mode uses `pen_lean_deg: 0` perpendicular to skin). Depth trim carries across re-setups up to `trim_stop_m` (`0.0025` m). `balanced`/`fast` pace presets floor surface `min_stiffness` at `100.0` when all resources execute in `press`/`hover` modes. Each real gauge hold whose depth and colour frames yield a skin patch records its patch's saturated skin share (`skin_saturated_share`, all RGB channels ≥ 250) and missing-depth skin share (`skin_no_depth_share`) in `page.json` (emitting an advisory warning when `skin_saturated_share >= 70%`), and the run tail emits `wrist gauge skin (diagnostic):` and `wrist exposure (diagnostic):` lines beside `wrist decode (diagnostic):`. On curved pages, `_first_skin` evaluates local skin tilt within ±12 mm of Touch 0's own location clamped inside its measured patch extent (using neutral steep-curvature wording above 15°), and `_page_plane` reports curved holds' mean and relief range without raising false flat-plane touch-to-touch `"page height sources disagree"` warnings while preserving flat-page and non-hold-vs-holds conflict warnings.
- **Ready heading & touch-hold yaw (`ready.py`, `executor.py`, `executor_page.py`):** During guarded heading search (`_search_heading`), the optional `+15 mm` extra-clearance pass enforces `ROLL_MARGIN_RAD` last-joint headroom (leaned, square, and at `READY_HIGH_M`) so it falls back to the standard `0 mm` guard pass instead of taking a limit-pinned joint-7 branch; fallback ordering also prioritizes `ROLL_MARGIN_RAD`-clearing headings before low-roll candidates. Consecutive guarded touch holds (`page_touches`) anchor confirming turns to the page's recorded ready heading (preventing `-confirm_turn_deg` ratcheting across holds), pick a distinct confirming yaw toward the open side when the nominal turn would crowd a guarded limit, and restore the ready heading on subsequent strokes for ungaugeable (`wrist_gauge: false`) tools.
- **JIT pre-planning, adaptive lift reads & fly-to-fly chaining (`executor_ops.py`, `arm.py`, `track.py`, `plan.py`):** Next-stroke pre-planning defers until post-draw `PHASE_LIFT` or the lead window before `fly_end_t` / goal end so in-stroke tracking updates feed into the next plan. `page.track.lift_reading` supports `always` (`true`, overlapping still-frame capture with worker drain), `adaptive` (default in `pace` `balanced`/`fast`: skips stationary lift capture when `while_drawing` already logged an accepted reading, falling back otherwise), and `never` (`false`). When fly-chaining is eligible, `ArmIO` splices `plan_op(..., hop_from_fly=True)` onto the running goal's shared JTC `stamp` (clearance-checked via `Guard.refusal_for_trajectory` before send), falling back safely to the running stroke's built-in ending lift if late, untracked, or refused.

**Pen-up transit.** Each goal checks the swept arm against the fixed keep-outs and the station parts.

On a registered real arm, startup and each Draw or Touch goal place the collision guard's station parts at the last overhead fix, including the rinse holder when measured. This stand-in covers retraction before a re-read. The event line gives the observation time or explains why the stand-in is unavailable. A fresh read replaces the parts. Dip targets and the pre-depth station check still require an observation from the current run.

### 4.5 Review
Every run writes `~/tatbot-logs/ros-draw/<run-id>/` (`meta.json`, `console.log`, `run.jsonl`, `ledger.jsonl`, `track.jsonl`, `track-readings.jsonl`, `track/constellation.jsonl`, MCAP bag, and `pipeline-timing-report.md` when generated). The bag is zstd-compressed (`names.BAG_STORAGE`) and holds `names.bag_topics`: the arm at 400 Hz, tf, page, events, goals, the overhead camera's picture at 1 Hz with a lossless depth frame every 10 s (`tatbot_bridge overhead_log`, real hardware only) and the probe's raw lines, not its picture (the scan converter rebuilds it). `tatbot ros replay <run-id>` plays a run's bag into Rerun in its own ROS domain beside the live stack: `<run>/replay.rrd`, then the fleet viewer as `replay-<run-id>`. `tatbot ros scan-report <run-id>` turns a probe run into a scan, `<run>/scan/`, which is kept after the bag is pruned: `report.html` (one page: a verdict on the contact, each kept B-mode picture placed in 3D where the arm held it, the compounded echoes with cuts through them, the limb's overhead surface and a timeline), `summary.json` and `volume.nrrd` for 3D Slicer (`scripts/scan_report.py`). `--list` names the newest probe runs. The CLI copies it here, rate-capped, and refuses while a draw or touch runs. The kiosk's **History** shows the same scans among every run the arm made: `tatbot ros history` lists each scan, drawing, tattoo, calibration and experiment with its site, length, end and the calibrations it used.

An ultrasound probe finds the skin by touching it, a rehearsal's holds included, and a touch needs the probe's live pictures. With the stack up on `--no-touch`, `tatbot ros draw --rehearse` holds the probe over the measured limb instead (`tatbot ros constellation measure`) and nothing meets the skin; without a measured limb there it is refused. Use a high `--standoff-mm` (20): that skin is the overhead's, up to about 4 mm off at a forearm's flanks.

A scan's page lies square to the skin its touches read, not to the stickers' plane. A part of it that is then out of reach, crawls through the wrist's singularity or passes within 20 mm of a tracked person is planned again: from a fresh stance over the page, turned within the program's tolerance, then looking less far round. With none of these it is flown slowly or close by, and refused only when no plan reaches it. A part slows only over the stretch where the wrist must.

After a complete draw, `tatbot ros draw` announces completion on stdout before inspection or landing. On practice substrates (such as `silicon_skin`), it runs post-draw wrist-camera inspection (`client inspect`, far views plus close-up holds) before landing unless `--no-inspect` or `--rehearse` is passed. On `human_skin`, `tatbot ros draw` skips post-draw inspection by default and lands immediately (pass `--inspect` to run far views); direct `tatbot ros inspect` / `client inspect` on a `human_skin` run also skips close-up holds unless `--closeup` is passed explicitly. Single-arm far views omit the legacy dual-arm `max_y` cutoff only when `Guard` is loaded and `--side-margin` is unset (enforcing whole-path `Guard` + tool and page/skin clearance on every view transit; passing `--side-margin`, including `0`, or running without a loaded guard retains `max_y`). Close-up holds (`closeup.holds`) cover larger drawings uniformly by farthest-point sampling with Voronoi refinement rather than truncating a row-major grid, and on curved surfaces (`closeup.hold_headings`) group holds by curvature-routed yaw bands (`0°`, `+105°`, `-90°`) when a guard is loaded (failing closed to `0°` without one), verifying IK, `wrist_in_range`, `view_clear`, whole-path page/skin clearance, `path_clear` (using the `15 mm` view margin on rotated holds and the guard's own `0 mm` floor on `0°` base/fallback holds), and `Guard.refusal(..., check_tool=True)` across approach, descent, and lift before moving (falling back to `0°` with the same whole-path checks, and skipping the hold cleanly if the `0°` move also fails). Each `plan_lift`-generated close-up descent and lift trajectory is checked against whole-path page/skin clearance (permitting non-worsening escape when starting below the clearance floor), `wrist_in_range`, and `Guard.refusal(..., check_tool=True)` right before `io.execute`. The final `_rest` move checks `Guard.refusal(..., check_tool=True)` and bounded page/skin clearance (hard-gated to within `80 mm` laterally of the skin measured support extent or flat work footprint, with non-worsening low-start escape capped at `5 mm` sideways travel) on the direct joint move, lifting straight vertically via `plan_lift` first whenever starting below `8 mm` over the surface and preferring a checked lifted, over-rest bridge, elevated-rest (6-DOF or 5-DOF free-yaw over `rest`, skipping far-branch sweeps), base-swing (pure base-joint yaw toward `rest`'s azimuth, with over-rest bridge or tucked tail as needed), or tucked exit that clears a `200 mm` limb-continuation zone without re-introducing false refusals on distant `rest` poses; if no exit clears, `_rest` holds without executing and `client inspect` / `client views` write their metadata (`meta.json` / `views.json`, including `rest_refused` even when capture fails before `_rest`) and exit non-zero. Before invoking the hardware `Land` action, `client land` first delegates directly to `Land(clear_of_skin=False)` whenever a trajectory controller, `Draw`, or `Touch` action goal is active (preserving exclusive executor ownership so an active dip or draw can withdraw along its own axis and land), then refuses non-zero without moving or sending `Land` if the in-cap marker is set or unreadable (`lease.in_cap_refusal`), and delegates directly to `Land(clear_of_skin=False)` if `/tatbot/safety` reports `latched` or `controller_error`. When idle, awake, and unlatched (failing closed if `/tatbot/safety` is missing or an explicit `--run` is missing, still marked `running`, or unusable), `client land` watches active goal status topics while spinning `ArmIO` and checks the measured pose once safety states arrive (delegating `clear_of_skin=False` if safety states time out or a goal/fault arrives): if already within `0.02 rad` of `rest` it proceeds to `Land(clear_of_skin=True)` after re-verifying `/tatbot/safety`; otherwise it pre-moves via guarded `_rest` only when both the active `Guard` is loaded and a valid rigid SE(3) `used` page (and valid `surface`, if present) exists for `--run` or the single most recently active closed run (ranked by the max of `page.json`/`ledger.jsonl`/`run.jsonl` mtimes and the run id's UTC timestamp prefix—ignoring `meta.json` and directory mtime rewritten by startup pruning—and never trusting a run whose `meta.json` is still `status: "running"` or falling back past an incomplete latest run to an older page), delegating directly to `Land(clear_of_skin=False)` when either is unavailable or if a goal/fault arrived during loading. After `_rest` returns, `client land` re-verifies measured joints within `0.02 rad` of `rest` and `/tatbot/safety` (unlatched, no `controller_error`) before sending `Land(clear_of_skin=True)`, delegating with `clear_of_skin=False` if a latch or controller error arrived during planning/execution and failing closed (emitting a refusal JSON line, exit non-zero, no `Land`) if `_rest` refuses, ends away from `rest` while unlatched, or raises an unexpected error.

## 5. One arm

The sole drawing arm is the UFACTORY xArm 7 (`xarm`), defined by `config/arm-models/ufactory-xarm7.yaml`, `config/arms.json`, `config/xarm-kinematics.yaml`, and `urdf/xarm7.urdf` (joint 7 limited to ±108° for the wrist cameras' cables).

## 6. Ink and dipping

- **Palette & dips (`tatbot_motion/dip.py`, `tatbot_session/charge.py`, `cap.py`):** Dipping tools (`ink.mode: real`) dip at the slot bound in `config/palette_load.yaml` whenever ink charge drops below threshold, logging every dip to `~/tatbot-logs/ink/ledger.jsonl`. `press`-mode cartridge markers (`uv-paint-stick`, `kasimir-felt-marker`) never dip.
- **Rinses (`tatbot_motion/rinse.py`):** Between ink changes on one cartridge, the arm rinses in the freestanding rinse cup (`rinse_root`, tag ID 0).
- **Cartridge swaps (`tatbot ros cartridge fit`, `tatbot_calib/swap.py`):** Fitted cartridge and tip are runtime state on the `ros` node overlaying `config/workspace.yaml`. At a `tool_change` op the arm lands; after swap, `calib swap` re-pins the tip before resume.

## 7. Calibration: the palette station

[Rig-only setup](../docs/palette.md#calibrating-the-rig-with-the-palette) (`tatbot ros setup --rig-only`)
jointly fits the D555 to moving wrist tags and the stationary palette as measured by both D405s.
Keep the palette still. Setup checks the fit against reserved wrist poses, a third stereo heading and a fresh
overhead measurement after landing. Use `--verify RUN` only to diagnose accuracy at a second location.
A holder and page are optional.
It selects the station procedure by fitted tool and adopts passing camera measurements.
The small palette supports convex ultrasound and markers. Tattoo pens require the ink-cap palette with its camera.

The individual commands in `ros/tatbot_calib/` measure different parts of the rig.

- `tatbot ros register` — arm base in overhead D555 `world` (`~/tatbot-ros/calib/arm-registration-xarm-current.json`).
  Joint registration and verification fit the local tag plane to the median of five native depth frames from each stationary wrist camera. Each pixel needs at least three nonzero returns. The usual plane and stereo checks still apply. For a noncontact comparison, `tatbot ros register --palette-headings` records the same measurements or a refusal per camera in `returns.jsonl`. The `depth_pairs` count in `approach.json` reports how many holds yielded both planes. Completing a capture does not certify registration.
- `tatbot ros station` — live palette and rinse-holder pose. On real hardware standalone reads and the session publish the latest overhead observation in `~/tatbot-ros/calib/station-guard-<arm>.json` for collision checks across goals and restarts.
- `tatbot ros calib run` / `sweep` — tool TCP from the palette probe or 64 MP palette camera sweep.
- `tatbot ros calib wristcam` / `gauge` / `swap` — wrist D405 hand-eye and `wrist-gauge-xarm-<role>.json` depth fit.
  New wristcam gauges set `independent_hand_eye`. The palette fit supplies `mount_from_camera` for scene points and sticker rays. The observed pen end supplies `tip_cam_m` and the cone origin for clearance. A cartridge swap measures the change from that end while preserving the camera transform. Older files retain their legacy projection until a fresh wristcam calibration is adopted. The candidate reports final reprojection RMS on retained and all poses, leave-one-out RMS on retained poses, and the observed tip residual when available.
- `tatbot ros views --label wrist-check --depth --frames 15` captures both wrists at one pose. The first view in `views.json` includes `alignment` with paired height differences on a 2 mm grid, closest distances between shared sticker corner rays, and tip-relative curved gauge readings. Add `--reference-z-mm` with the independently measured base Z of a horizontal surface for signed scene and clearance errors. Use a stationary upright tool over a clear, flat patch for this comparison. Zero count means no reading. These diagnostics never update measurements or motion limits. Use `--no-wake` to preserve an existing pose before capture and `--hold` only when continuing the session.

For the default R7 V8 [marker mount](../docs/tools.md#press-mode-marker-mount),
use the contact-free sweep on a palette with a camera for the soft marker tip. With the marker fitted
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
afresh. The first slow centre hit screens height against the overhead fix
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

The palette need not stand level; a lean over 8 degrees is refused. The
overhead's depth and the palette tag's corners can still put the palette at
two heights, over 4 mm apart. A probe head then finds the height itself:
`calib run` and `calib verify` start above the higher reading and come down
until the ball trips, no further than 4 mm under the lower one. The wrist
cameras hover from the higher reading too, but their height can be 5 mm off
however small its standard error, because the arm's tilts err. A pen, which
must know the height first, is refused.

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
the first hit and centring. Each actual approach is checked from live joints.
When a full contact solve returns, `convex-poses.json` records residuals by
pose, uncertainty and sensitivity to pose bias even if the fit is rejected.
A slow height search and a nine-point vertical grid centre the wand without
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

1. The overhead height and centring grid guide the approaches. Each heading
   supplies seven upright contacts followed by five inclined contacts.
   Relative yaw and inclination in degrees are (0, +22), (−30, −22),
   (+30, +22) and (+60, −22).
2. The solve uses the recorded mount frames to estimate the apex, ball centre
   and scan radius without a height prior. It assumes the lens is aligned
   with the mount and retains the datasheet elevation curvature. A wand
   leaning in its jaws can have a contact apex offset from the beam centre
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

5. The solver replays each upright arc's centre trigger with the proposed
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

## 8. Safety behaviour

- **E-stop (`tatbot_hardware/src/estop.cpp`, `docs/estop.md`):** 100 Hz `EST1` heartbeat (serial `/dev/tatbot-estop` or the UDP relay of the fitted palette: the palette Pi's, or the station's Pico). Press or >100 ms silence (>150 ms UDP) latches hold in `TatbotArm` and cuts the machine relay (`MCH1` → GPIO22 LOW); releasing e-stop never restarts motion or the machine automatically.
- **Faults & limits:** `TatbotArm::write()` checks `Backend::fast_error()` every 400 Hz tick; controller errors never auto-clear (`clean_error`/`motion_enable` on explicit wake only). `tatbot_motion.plan.check_depth_bound()` refuses any stroke deeper than `safety.max_depth_below_surface_m` (`0.005` m).
- **Recovery (`Decide` service):** After a latch or pause, the operator sends `CONTINUE`, `LAND`, `SKIP`, or `REDRAW` (`tatbot ros decide`); if latched inside an ink cap, retraction clears the cap vertically first.
  Every landing requests machine power off before checking whether the arm may lift or land.

## 9. Interfaces

Custom interfaces (`tatbot_interfaces`):

| Name | Kind | Summary |
|---|---|---|
| `Draw` | action | `{program_json, arms[], from_op, run_id}` → `{done, skipped, uncertain, run_id, run_dir, message}` |
| `Touch` | action | `{mode: SINGLE\|PAGE\|MOVE\|VIEW, arm, start_pose, direction, max_travel_m, speed_m_s, guard, prior_distance_m}` |
| `Land` | action | `{arms[], clear_of_skin}` → `{landed[], message}` |
| `Decide` | srv | `{arm, decision: CONTINUE\|LAND\|SKIP\|REDRAW}` → `{accepted, reason}` |
| `Event` | msg | `{stamp, arm, kind, op_id, run_id, text}` |
| `SafetyState` | msg | Per-arm e-stop, probe, latch, guard, landing, controller error, machine power (`MCS1`), and `rt_period_max_ms` |
| `Page` | msg | Overhead constellation/fixed page pose, covariance, source, and `support_json` from `tatbot_bridge` |

Standard interfaces: `sensor_msgs/JointState`, `tf2`, `control_msgs/FollowJointTrajectory`, `geometry_msgs/PoseStamped`, `sensor_msgs/Image`, `sensor_msgs/CameraInfo`.

## 10. What this was ported from

Replaced `sessiond`, `tatbot-fsm`, `reconstructd`, `tatbot session/draw/dip` (deleted 2026-09-26), and the WXAI arms/teleop/LeRobot (deleted 2026-11-19). Never revive any of them from git history.

## 11. Depth

- **Overhead D555 (`visiond` + `constellationd`):** Lifts site markers onto aligned depth for page pose and move/rise watch.
- **Wrist D405s.** In device mode both wrists request the same named modes on USB 2.1 and USB 3. Precision (1280×720 at 5 fps) is the default for calibration, inspection and primary page setup. Live (848×480 at 10 fps) runs tracking, the secondary preview during setup and both idle previews. The tracker closes the primary setup stream before opening live. If that switch fails, it logs the error and retries precision. Each depth capture records its own optics, profile and frame rate. The optional visiond owner controls its own streams.
- Compare a stationary view using `tatbot ros views --label check-precision --wrist-profile precision --depth` and `--wrist-profile live` with a new label. The requested profile is in views.json. Check the actual resolution, rate and timestamps in the paired depth files. The per-role metering regions and gain limits remain in `wrist_source.exposure` for devices and `depth_controls` for the owner.

## 12. Build and run

`tatbot ros <verb>` (`scripts/lib/tatbot_cli/tatbot_ros.py`) operates on `~/tatbot-ros` on the `ros` node over SSH (or locally there):

```
~/tatbot-ros/
  repo/        checksum-synced tracked ros/ config/ urdf/ scripts/ python/tatbot_contracts/ rust/visiond/config/ AGENTS.md
  build/ install/ log/   colcon (--symlink-install)
  deps/        FetchContent cache (xArm C++ SDK)
  calib/       arm-registration-<arm>-current.json, wrist-gauge-*.json
  env.sh       ROS Jazzy, install/setup.bash, TATBOT_REPO, rmw_zenoh, rerun-sdk/, opencv/ (5.0.0 pin)
  stack.env    TATBOT_ROS_ARGS and TATBOT_ROS_EFFECTIVE written by `tatbot ros up`
  turn.json    whose the rig is (`tatbot ros turn`), written under turn.json.lock; one that has run out is nobody's
  runtime.json running tatbot_session runtime identity (`tatbot ros evidence`)
```

```bash
source /opt/ros/jazzy/setup.bash
cd ~/tatbot-ros
colcon build --base-paths repo/ros --build-base build --install-base install --symlink-install \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DFETCHCONTENT_BASE_DIR=$HOME/tatbot-ros/deps
export PYTHONPATH=$HOME/tatbot-ros/repo/python/tatbot_contracts/src:$PYTHONPATH
colcon test --base-paths repo/ros --build-base build --install-base install && colcon test-result --verbose
python3 -m pytest -q repo/ros/tatbot_estop_relay/test repo/ros/tatbot_keys_relay/test repo/ros/tatbot_machine_supply/test
```

- **Deploy:** `tatbot ros deploy` rsyncs tracked files (`--checksum --no-times`), syncs registrations, installs pinned `rerun-sdk`/`opencv`, and incrementally builds changed packages (`--units` installs `tatbot-ros-router.service`, `tatbot-ros.service` and `tatbot-light.service` plus udev rules). Every deploy to `~/tatbot-ros` restarts `tatbot-light.service`, the lamp service that runs beside the stack and outlives `tatbot ros down` (`docs/lights.md`).
- **One session at a time (`tatbot ros turn`, `scripts/lib/tatbot_cli/rig_turn.py`):** a named session's arm verb (`deploy`, `up`, `down`, `draw`, `touch`, `jog`, `inspect`, `views`, `station`, `register`, `setup`, `calib`, `cartridge fit`, a `supply` switch) takes the rig for that session and each further one renews it, until five minutes after its last. Another session's arm verbs exit 6 and say whose turn it is, why, and until when. `turn take "<why>" --minutes N` holds the rig for longer, `turn release` ends the turn, and `--over` replaces another session's once the owner has handed the rig on. A session is named by `TATBOT_RIG_TURN`, or by its Claude Code session id; one with no name is refused like any other and holds nothing. Reads (`status`, `page`, `logs`, a run's `--progress` and `--wait`) and stops (`cancel`, `decide`) never wait for a turn. The busy check sees a run in flight; the turn covers the seconds between a session's runs, where a restart from another session ended a hover as it began. It is an agreement between sessions, not one of rule 2's interlocks: it always runs out, and a turn file that cannot be read stops no verb. The queue's runner is `rig-queue` and the kiosk `kiosk`; `tatbot rig off` takes the turn over before it lands the arms, so powering off never waits for one.
- **Graph isolation:** Production uses `ROS_DOMAIN_ID=0` and `rmw_zenohd` on `tcp/127.0.0.1:7450` (multicast off). Parallel test lanes set `TATBOT_ROS_ROOT`, `TATBOT_ROS_DOMAIN`, and `TATBOT_ROS_PORT`. Run tests without `env.sh` so harnesses isolate their own domain/port.
- **Checks:** `scripts/check ros-budget` (fast tier), `scripts/check ros` (Python units + hardware gtests), `scripts/check --full ros` (adds slow/bringup launches).

## 13. Names

Authoritative cross-package names live in code, not duplicated here:
- Frames, joints, controllers, topics, and GPIOs: `ros/tatbot_description/tatbot_description/names.py` and `ros/tatbot_hardware/include/tatbot_hardware/names.hpp`.
- Runtime parameters: `ros/tatbot_bringup/config/stack.yaml` and `ros/tatbot_motion/config/motion.yaml`.
- CLI verbs: `docs/cli.md` (`tatbot ros --help`).
- Rerun demo viewer bridge: `ros/tatbot_rerun/` and `docs/vision.md`.

## Offline stop report

With ROS Jazzy sourced, NumPy and Pinocchio available, run
`tatbot ros stop-report DRAW_DIR STACK_DIR --json` on two local copies. The
draw metadata names its stack in `runtime.controller_reference`. The report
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

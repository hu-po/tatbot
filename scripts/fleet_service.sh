#!/usr/bin/env bash
# Manifested camera/bus services only; never starts an arm driver or viewer.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/lib/cli_hint.sh
source "$ROOT/scripts/lib/cli_hint.sh"; cli_hint::note "tatbot deploy"
RELEASE="$(dirname "$ROOT")"
source "$ROOT/scripts/lib/runlog.sh"
runlog::init fleet-service --set service="${1:?service required}"
[[ -n "$RUN_DIR" ]] || { echo 'service requires a run log' >&2; exit 5; }
NODE="${TATBOT_NODE:?unit must state node}"
BUS="$(PYTHONPATH="$ROOT/scripts/lib${PYTHONPATH:+:$PYTHONPATH}" python3 - "$ROOT" <<'PYTHON'
import sys
from pathlib import Path
from tatbot_cli.nodes import bus_endpoint, load
print(bus_endpoint(load(Path(sys.argv[1])), address="lan"))
PYTHON
)"
# Keep device assignments and node ownership from the same deployed source.
VISION_CONFIG="$ROOT/rust/visiond/config/vision.toml"
CALIBRATION="$HOME/tatbot-logs/vision/calibration-current.json"
d555_calibrated() {
  python3 - "$CALIBRATION" <<'PY'
import json, sys
try:
    cameras = json.load(open(sys.argv[1]))["cameras"]
except (OSError, KeyError, TypeError, ValueError):
    raise SystemExit(1)
raise SystemExit(0 if {"overhead_depth_color", "overhead_depth_depth"} <= set(cameras) else 1)
PY
}
# The router on the rig address alone, which every client dials. With this node's fleet bus credential (an
# empty TATBOT_BUS_CREDENTIALS states none) it admits only its user: zenohd's usrpwd dictionary refuses anyone
# else at the handshake, and the access-control list denies all but that user (docs/fleet.md).
zenohd_args() {
  ZENOHD=(--config "$ROOT/config/zenoh/router.json5" --listen "$BUS")
  local creds="${TATBOT_BUS_CREDENTIALS-$HOME/.config/tatbot/bus-credentials}" line user pass messages
  [[ -n "$creds" && -f "$creds" ]] || return 0
  [[ "$(stat -c %a "$creds")" == [4-7]00 ]] || { echo "zenohd: $creds is readable by others: chmod 600 it" >&2; exit 3; }
  line="$(grep -m 1 -v -E '^[[:space:]]*$' "$creds" || true)"
  user="${line%%:*}"
  pass="${line#*:}"
  user="${user//[[:space:]]/}"
  pass="${pass//[[:space:]]/}"
  [[ "$line" == *:* && "$user" =~ ^[A-Za-z0-9._-]+$ && -n "$pass" ]] || { echo "zenohd: $creds has no user:password line" >&2; exit 3; }
  messages='"put","delete","declare_subscriber","query","reply","declare_queryable","liveliness_token","declare_liveliness_subscriber","liveliness_query"'
  ZENOHD+=(--cfg "transport/auth/usrpwd/dictionary_file:\"$creds\""
           --cfg "access_control:{enabled:true,default_permission:\"deny\",rules:[{id:\"fleet\",messages:[$messages],flows:[\"egress\",\"ingress\"],permission:\"allow\",key_exprs:[\"**\"]}],subjects:[{id:\"fleet\",usernames:[\"$user\"]}],policies:[{rules:[\"fleet\"],subjects:[\"fleet\"]}]}")
}
case "$1" in
  zenohd) zenohd_args; runlog::run "$RELEASE/bin/zenohd" "${ZENOHD[@]}" ;;
  zenoh-presence) runlog::run "$RELEASE/bin/fleetctl" --connect "$BUS" advertise --node "$NODE" --service zenohd --unit tatbot-zenohd.service ;;
  visiond-d405)
    # Select this host's devices before starting the capture executable. Keep
    # the d405 bus group; each producer already has its own node identity.
    D405_SENSORS="$(python3 - "$ROOT" "$NODE" "$VISION_CONFIG" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / 'scripts/lib'))
from wrist_cameras import owned_names
try:
    print('\n'.join(owned_names(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))))
except (OSError, ValueError, KeyError) as exc:
    sys.exit(f'D405 ownership refused: {exc}')
PY
)"
    D405_ARGS=()
    while IFS= read -r sensor; do D405_ARGS+=(--sensor "$sensor"); done <<< "$D405_SENSORS"
    runlog::run "$RELEASE/bin/tatbot-visiond" --zenoh --bus-connect "$BUS" --bus-node "$NODE" capture-realsense-all "$VISION_CONFIG" --group d405 "${D405_ARGS[@]}" --duration-seconds 0 --no-record --socket /tmp/tatbot-d405-frames.sock ;;
  visiond-d555)
    D555_CALIBRATION=()
    d555_calibrated && D555_CALIBRATION=(--calibration "$CALIBRATION")
    # The D555 is found by DDS discovery, bound to this node's rig address:
    # discovery on every interface can answer the camera over the wrong route.
    DDS_ADDRESS="$(PYTHONPATH="$ROOT/scripts/lib${PYTHONPATH:+:$PYTHONPATH}" python3 - "$ROOT" "$NODE" <<'PY'
import sys
from pathlib import Path
from tatbot_cli.nodes import load
address = load(Path(sys.argv[1])).get(sys.argv[2], {}).get("lan")
if not address:
    sys.exit(f"the D555 owner {sys.argv[2]} has no `lan` address in config/nodes.json")
print(address)
PY
)"
    runlog::run "$RELEASE/bin/tatbot-visiond" --zenoh --bus-connect "$BUS" --bus-node "$NODE" capture-realsense-all "$VISION_CONFIG" --group overhead-depth --dds-address "$DDS_ADDRESS" --duration-seconds 0 --no-record --socket /tmp/tatbot-d555-frames.sock "${D555_CALIBRATION[@]}" ;;
  trackd)
    d555_calibrated || { echo 'trackd: no calibrated fixed camera on this node' >&2; exit 3; }
    # The xArm cube tags have 46 mm black squares. On the earlier 47 mm wrist
    # target, the D555 saw tags about 50 px wide at 1280×720 and about 20 px at
    # 640×360. At the lower resolution, 0.3-scale reacquisition reduced the tags
    # to about 6 px and acquired none in 150 frames. On a parked-arm 1280×720
    # frame at half scale, quad decimation 2 found one tag and decimation 1
    # found two. The current search uses half scale, quad decimation 1 and a
    # 160 px ROI margin.
    runlog::run "$RELEASE/bin/trackd" --connect "$BUS" --node "$NODE" --socket /tmp/tatbot-d555-frames.sock --inventory "$ROOT/config/fiducials.json" --calibration "$CALIBRATION" --wrist-layout "$ROOT/config/xarm_cube_tags.json" --temporal-initializers --reacquire-scale 0.5 --quad-decimate 1 --roi-margin-px 160 --output "$RUN_DIR/estimates.jsonl" ;;
  stencild)
    # One stencil observer for the fleet, beside the overhead RGB-D owner:
    # each turn its newest set, every installed print placed by its markers
    # and published as tatbot.target-pose/1 with its support. A subscriber to
    # the same owner socket as trackd; no device, no arm, no motion
    # authority. References are installed under the log root (one directory
    # per print, tracking.json beside its stencil.png and tile.json) and
    # rescanned by mtime, so installing one never restarts the service; none
    # installed leaves it idle. The observer's interpreter is the release's
    # own venv (scripts/vision/requirements-observer.txt).
    # shellcheck source=scripts/lib/paths.sh
    source "$ROOT/scripts/lib/paths.sh"
    STENCIL_REFERENCES="$(tatbot_paths::log_root)/stencils/references"
    mkdir -p "$STENCIL_REFERENCES"
    # A print is measured only in a calibrated world: without a D555 under a
    # bundle holding both of its entries there is nothing to observe (on the
    # demo stack: `tatbot ros register --adopt`).
    d555_calibrated || { echo 'stencild: no calibrated overhead camera on this node' >&2; exit 3; }
    # Captures are verified transient inputs. Keep them in the service's
    # systemd-managed tmpfs directory; run logs and estimates stay on disk.
    STENCIL_WORK="${RUNTIME_DIRECTORY:-$RUN_DIR}/captures"
    runlog::run "$RELEASE/bin/stencild" --connect "$BUS" --node "$NODE" --overhead-socket /tmp/tatbot-d555-frames.sock --calibration "$CALIBRATION" --references "$STENCIL_REFERENCES" --python "$RELEASE/observer-venv/bin/python" --observer "$ROOT/scripts/vision/stencil_observer.py" --work "$STENCIL_WORK" --output "$RUN_DIR/estimates.jsonl" ;;
  posed)
    # One body observer for the fleet, beside the overhead RGB-D owner: each
    # turn its newest set, the person in it as a SOMA skeleton whose joints
    # are each confirmed by the depth or marked a guess, published as
    # tatbot.body-pose/2. A subscriber to the same owner socket as stencild;
    # no device, no arm, no motion authority. The observer's interpreter is
    # the release's own venv (scripts/vision/requirements-pose.txt); its model
    # files are installed once under the data root and checked against
    # config/pose-models/gem-x-v1.json at every start.
    d555_calibrated || { echo 'posed: no calibrated overhead camera on this node' >&2; exit 3; }
    POSE_MODEL="${TATBOT_POSE_MODEL_DIR:-$HOME/.local/share/tatbot/models/gem-x-v1}"
    [[ -d "$POSE_MODEL" ]] || { echo "posed: no pose model installed at $POSE_MODEL (config/pose-models/gem-x-v1.json)" >&2; exit 3; }
    POSE_WORK="${RUNTIME_DIRECTORY:-$RUN_DIR}/captures"
    POSE_OUTPUT=()
    if [[ "${TATBOT_POSE_RECORD:-0}" == 1 ]]; then
      POSE_OUTPUT=(--output "$RUN_DIR/bodies.jsonl")
      echo "posed: recording poses to $RUN_DIR/bodies.jsonl (TATBOT_POSE_RECORD=1)" >&2
    else
      echo "posed: pose recording off (set TATBOT_POSE_RECORD=1 to write bodies.jsonl)" >&2
    fi
    runlog::run "$RELEASE/bin/posed" --connect "$BUS" --node "$NODE" --overhead-socket /tmp/tatbot-d555-frames.sock --calibration "$CALIBRATION" --python "$RELEASE/pose-venv/bin/python" --observer "$ROOT/scripts/vision/pose_observer.py" --model-dir "$POSE_MODEL" --work "$POSE_WORK" "${POSE_OUTPUT[@]}" ;;
  headd)
    # One head-pose observer for the fleet, beside the overhead RGB-D owner:
    # each turn its newest set, MediaPipe facial landmarks lifted with D555
    # depth and rigid-fitted to an anatomical head frame, published as
    # tatbot.head-pose/1. No device, no arm, no motion authority.
    d555_calibrated || { echo 'headd: no calibrated overhead camera on this node' >&2; exit 3; }
    HEAD_MODEL="${TATBOT_HEAD_MODEL_DIR:-$HOME/.local/share/tatbot/models/mediapipe-face-v1}"
    [[ -d "$HEAD_MODEL" ]] || { echo "headd: no head model installed at $HEAD_MODEL (config/pose-models/mediapipe-face-v1.json)" >&2; exit 3; }
    HEAD_WORK="${RUNTIME_DIRECTORY:-$RUN_DIR}/captures"
    HEAD_OUTPUT=()
    if [[ "${TATBOT_HEAD_RECORD:-0}" == 1 ]]; then
      HEAD_OUTPUT=(--output "$RUN_DIR/heads.jsonl")
      echo "headd: recording head poses to $RUN_DIR/heads.jsonl (TATBOT_HEAD_RECORD=1)" >&2
    fi
    HEAD_ROI=()
    if [[ -n "${TATBOT_HEAD_ROI:-}" ]]; then
      read -r -a _roi_vals <<< "$TATBOT_HEAD_ROI"
      HEAD_ROI=(--roi "${_roi_vals[@]}")
    fi
    runlog::run "$RELEASE/bin/headd" --connect "$BUS" --node "$NODE" --overhead-socket /tmp/tatbot-d555-frames.sock --calibration "$CALIBRATION" --python "$RELEASE/head-venv/bin/python" --observer "$ROOT/scripts/vision/head_observer.py" --model-dir "$HEAD_MODEL" --device cpu --work "$HEAD_WORK" "${HEAD_ROI[@]}" "${HEAD_OUTPUT[@]}" ;;
  constellationd)
    # One overhead fiducial constellation observer for the fleet, beside the
    # overhead RGB-D owner: each turn its newest set, 3D AprilTag 36h11
    # sticker corners lifted with D555 depth and published as
    # tatbot.overhead-corners/1. No device, no arm, no motion authority.
    d555_calibrated || { echo 'constellationd: no calibrated overhead camera on this node' >&2; exit 3; }
    CONSTELLATION_WORK="${RUNTIME_DIRECTORY:-$RUN_DIR}/captures"
    CONSTELLATION_OUTPUT=()
    if [[ "${TATBOT_CONSTELLATION_RECORD:-0}" == 1 ]]; then
      CONSTELLATION_OUTPUT=(--output "$RUN_DIR/constellations.jsonl")
      echo "constellationd: recording constellations to $RUN_DIR/constellations.jsonl (TATBOT_CONSTELLATION_RECORD=1)" >&2
    fi
    CONSTELLATION_ROI=()
    if [[ -n "${TATBOT_CONSTELLATION_ROI:-}" ]]; then
      read -r -a _roi_vals <<< "$TATBOT_CONSTELLATION_ROI"
      CONSTELLATION_ROI=(--roi "${_roi_vals[@]}")
    fi
    runlog::run "$RELEASE/bin/constellationd" --connect "$BUS" --node "$NODE" --overhead-socket /tmp/tatbot-d555-frames.sock --calibration "$CALIBRATION" --python "$RELEASE/observer-venv/bin/python" --observer "$ROOT/scripts/vision/constellation_observer.py" --fiducials "$ROOT/config/fiducials.json" --device cpu --work "$CONSTELLATION_WORK" "${CONSTELLATION_ROI[@]}" "${CONSTELLATION_OUTPUT[@]}" ;;
  cockpit)
    # The demo cockpit: a display subscriber to what the camera owners
    # publish (the D555's colour and depth, the wrist tap, and trackd's,
    # stencild's and posed's overlays in the D555's camera-world frame), and the scene tags
    # (palette, rinse and xarm_cube) it reads in the D555's colour itself,
    # streamed into the standing recording. The hub binds every address
    # (scripts/viewer.sh serve), so beside it loopback reaches it whether or
    # not the rig address is up; elsewhere the hub's `lan`.
    HUB="$(PYTHONPATH="$ROOT/scripts/lib${PYTHONPATH:+:$PYTHONPATH}" python3 - "$ROOT" "$NODE" <<'PY'
import sys
from pathlib import Path
from tatbot_cli.nodes import load, rerun_server
server = rerun_server(load(Path(sys.argv[1])))
if server is None:
    sys.exit("cockpit: no rerun-server node with a `lan` address in config/nodes.json")
print("127.0.0.1" if server[0] == sys.argv[2] else server[1])
PY
)"
    runlog::run "$RELEASE/bin/tatbot-visiond" --bus-connect "$BUS" subscribe --connect "rerun+http://$HUB:${RERUN_PORT:-9876}/proxy" --recording-id live-cameras --duration-seconds 0 --camera-world --fiducials "$ROOT/config/fiducials.json" ;;
  *) echo "unmanifested service: $1" >&2; exit 3 ;;
esac

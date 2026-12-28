---
summary: Public robot model and control concepts
tags: [robot, arms, kinematics]
updated: 2026-12-28
audience: [dev, contributor]
---

# Robot

The ROS 2 stack drives a UFACTORY xArm 7 for ultrasound scanning, tattooing,
and drawing on skin. The public repository includes its robot model and
software interfaces. Deployment-specific addresses and calibration records are
private.

## Model

The arm is `xarm`. Its seven revolute joints and four-port wrist hub are
described in `urdf/xarm7.urdf`, and its controller order and rest pose in
`config/arm-models/ufactory-xarm7.yaml`. The hub carries interchangeable tool
modules (tattoo machine, press-mode marker flexure, or ultrasound probe module)
and two wrist depth cameras; each tool's datasheet in `config/tools/` supplies
its geometry and payload ([tools](tools.md)). The shared rig frame and
aluminum framing are in `urdf/tatbot.urdf`.

`scripts/gen_arm_urdf.py` intersects the limited xacro's travel with UFACTORY's
published XS1305 ranges. J2 spans −117° to +116°, J4 spans −6° to +178.2°,
and J6 spans −97° to +178.2°. J1, J3 and J5 retain the xacro's ±178.2°
range. The wrist cameras' cables limit J7 to ±108°. The ROS planner,
hardware command clamp and simulator all read the resulting URDF.
[UFACTORY hardware manual, joint ranges](https://docs.xarm.ufactory.cc/0.preface.html)

Robot-centric coordinates are +X forward through the fixed cameras, +Y left
and +Z up. A registration associates the observed wrist with the joint angles
measured for that arm. When the URDF changes, rebuild consumers and renew
source bindings for acquisitions that record its digest.

## Rest pose

The arm's rest pose is defined once: `rest` in its model file,
`config/arm-models/ufactory-xarm7.yaml`, seven joint angles in radians in the
model's joint order, with the same pose in degrees in the comment above it.
The pen position quoted for this pose (its distance from the base's axis and
its height) is nominal.
For a particular arm, the TCP at rest follows its factory joint origins,
the flange-to-mount transform and the fitted tip offset in the mount frame.
The stack uses this joint pose throughout a session:

- a landing moves there and verifies it arrived;
- calibration, registration and planning start from it, and collision checks
  include the arm standing at it;
- the seven-joint arm's self-motion pulls toward it, so a `posture.target` is
  not written beside it. A rest away from the page therefore moves the
  drawing posture too. Over a page 400 mm out, the drawing posture solved
  under the tucked rest differs from the one solved under a rest above the
  page by about 0.3 rad in the shoulder (joint 1) and the upper arm's roll
  (joint 3). That is a difference between two postures, not motion while
  drawing: with the pen held still for 30 s the joints drift on in the null
  space by at most about 0.014 rad (2e-4 rad/s at a stroke's first pen-down
  knot). A `posture.target` of its own decouples the two.

To give a relocated rig a different parked pose, edit `rest` there, then
`tatbot ros deploy` and `tatbot ros up`. Jog the arm to the pose first and
read the joints from the arm state (below) or the controller's own display.
Tests that read the model's rest follow it. Some keep the former pose
(`grep -rn 0.246998996 ros python`): fixtures tuned to the rig it parked on,
whose seeds and page were chosen under its self-motion.

Two flags describe a parked arm and they are not the same. The driver's
`landed` says a landing ran in this driver session and the motors are idle
with the controller connection closed; it is false after every stack start,
which holds the arm at rest under control. The arm state on the bus
(`tatbot.arm-state/1` on `tatbot/arm/<arm>/state`) carries `rest_rad` and
`at_rest`: every joint within 0.02 rad of the rest pose and none moving,
whoever holds it there.

## Control layers

- `ros/` provides the ROS 2 drawing stack.
- `rust/visiond/` records camera data and can replay a run with the URDF.

See [vision](vision.md) for the public entry points.

## Hardware profiles: `tatbot profile`

The CLI resolves a hardware profile from `config/profiles/` before any motion
verb connects. The profile must supply the xArm controller address bound by
`config/arms.json`, the e-stop device, the limit source, and provenance.
`tatbot profile show [name]` displays these details and the gate result.
`tatbot profile list` marks each profile `hardware` or `synthetic/incomplete`.
`tatbot profile check [name]` runs the same validation without starting
anything and exits 3 when the gate would refuse. A public clone carries
only gate-incapable profiles.

## Hardware boundary

The public model is not a calibration or an operating procedure. Do not infer
joint limits, tool offsets or contact behavior from the example files. Those values belong to the private acceptance contract.

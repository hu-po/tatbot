"""Every cross-package ROS name in one place (ros/README.md "Names"). Pure Python, no ROS import.

C++ mirrors the GPIO part in tatbot_hardware/include/tatbot_hardware/names.hpp; a test keeps them equal.
Joint names are the arm's model's (scripts/lib/arm_model.py, config/arm-models/).
"""
from __future__ import annotations

ARMS = ("xarm",)
WORLD = "world"


def joint_names(arm: str) -> tuple[str, ...]:
    """The controlled joints in controller order, from the arm model."""
    from tatbot_description import arm_model  # scripts/lib's, which the package makes importable

    return arm_model.for_arm(arm).joint_names(arm)


def base_frame(arm: str) -> str:
    return f"{arm}/base_link"


def tool_mount_frame(arm: str) -> str:
    return f"{arm}/tool_mount"


def tcp_frame(arm: str) -> str:
    return f"{arm}/tcp"


def ultrasound_frame(arm: str) -> str:
    """The ultrasound picture's plane, a static child of tcp_frame (the probe face's centre): +x along the
    transducer array (image columns), +z along the beam into tissue (image rows), y = z x x."""
    return f"{arm}/ultrasound"


def page_frame(pattern_id: str) -> str:
    return f"page/{pattern_id}"


def fixed_pattern_id(arm: str) -> str:
    """pattern_id of the stack.yaml nominal page when page.source is `fixed`."""
    return f"fixed_{arm}"


# --- ros2_control -------------------------------------------------------------------------
def hardware_name(arm: str) -> str:
    """The <ros2_control name=...> system of one arm."""
    return f"{arm}_arm"


def safety_gpio(arm: str) -> str:
    """The <gpio name=...> carrying the arm's safety state and requests."""
    return f"{arm}_safety"


JOINT_COMMAND_INTERFACES = ("position", "velocity")
JOINT_STATE_INTERFACES = ("position", "velocity", "effort")

# <arm>_safety state interfaces (doubles), in this order.
SAFETY_STATE_INTERFACES = (
    "estop_source",      # 0 none, 1 serial, 2 udp
    "estop_ok",          # 1 released and fresh (always 1 for none), else 0
    "estop_age_s",       # age of the last valid frame; -1 for none or before the first frame
    "probe_triggered",   # 0/1 (M2)
    "latched",           # 1 = holding the latched pose, ignoring commands
    "latch_reason",      # LATCH_* below
    "guard_mode",        # GUARD_* armed now
    "guard_tripped",     # 0/1 until the next accepted unlatch
    # the joints at the trip in controller order, NaN until a trip: radians
    "trip_q0", "trip_q1", "trip_q2", "trip_q3", "trip_q4", "trip_q5", "trip_q6",
    "unlatch_ack",       # last unlatch request id the driver processed
    "land_ack",          # last land request id the driver processed
    "landing",           # 0/1
    "landed",            # 1 = verified landed and idle
    "controller_error",  # 0/1
    "rt_period_max_ms",  # longest read-to-read period over the last second
)
TRIP_JOINTS = tuple(name for name in SAFETY_STATE_INTERFACES if name.startswith("trip_q"))

# <arm>_safety command interfaces (doubles).
SAFETY_COMMAND_INTERFACES = (
    "guard_mode",  # level: GUARD_*
    "unlatch",     # request id: a new finite value different from the last one is one request
    "land",        # request id, same rule
)

# Common tatbot_hardware/TatbotArm <param>s (fake, real and sim), all text; tatbot_description.hardware_params()
# fills them from stack.yaml, config/arms.json, config/arm-models/, config/workspace.yaml and (for real)
# config/profiles/<profile>.json (plus backend-specific fake_* / sim_* params).
HARDWARE_PARAMETERS = (
    "arm", "sdk",
    "ip",
    "estop_source", "estop_device", "estop_timeout_s", "estop_udp_port", "estop_relay_addr", "estop_debounce_frames",
    # stack.yaml probe.*: the station probe's own relay (PRB1); relay_addr resolved like the e-stop's
    "probe_enabled", "probe_udp_port", "probe_timeout_s", "probe_relay_addr",
    "rt_priority", "rt_cpus", "base_frame", "tcp_frame",
    "joints", "command_delay_s",
    # stack.yaml safety.*, flattened with "_"
    "step_limit_rad", "feedback_warmup_s", "stall_error_rad", "stall_time_s", "stall_progress_rad",
    "over_velocity_rad_s", "tip_lag_trip_m", "tip_lag_hold_s", "tip_lag_arm_after_s",
    "contact_force_n", "contact_hold_s", "contact_baseline_s", "snag_off_m", "snag_hold_s",
    "landing_takeover_s", "landing_staged_s", "landing_sleep_s", "landing_verify_rad",
    "landing_budget_s", "landing_peak_rad_s",
    "staged_positions",
    # an xArm's: the load on its flange (config/workspace.yaml <arm>.payload; empty keeps the controller's) and its
    # model's collision sensitivity (0-5; empty keeps the controller's)
    "payload_mass_kg", "payload_com_m", "collision_sensitivity",
    "flight_path",  # the ros-stack run directory
)
ESTOP_SOURCE = {"none": 0, "serial": 1, "udp": 2}
LATCH_NONE = 0
LATCH_ESTOP = 1
LATCH_ESTOP_STALE = 2
LATCH_STALL = 4
LATCH_OVER_VELOCITY = 5
LATCH_GUARD_TIP_LAG = 6
LATCH_GUARD_PROBE = 7
LATCH_CONTROLLER_ERROR = 8
LATCH_DEACTIVATED = 9
LATCH_STEP_REFUSED = 10
LATCH_GUARD_SNAG = 11
GUARD_NONE = 0
GUARD_TIP_LAG = 1
GUARD_PROBE = 2
GUARD_SNAG = 3

# --- controllers --------------------------------------------------------------------------
CONTROL_RATE_HZ = 400
JOINT_STATE_BROADCASTER = "joint_state_broadcaster"


def arm_controller(arm: str) -> str:
    """joint_trajectory_controller/JointTrajectoryController, position + velocity commands."""
    return f"{arm}_arm_controller"


def safety_controller(arm: str) -> str:
    """gpio_controllers/GpioCommandController over <arm>_safety."""
    return f"{arm}_safety_controller"


def follow_joint_trajectory(arm: str) -> str:
    return f"/{arm_controller(arm)}/follow_joint_trajectory"


def safety_commands_topic(arm: str) -> str:
    """control_msgs/msg/DynamicInterfaceGroupValues in; interface_groups=[<arm>_safety]."""
    return f"/{safety_controller(arm)}/commands"


def safety_states_topic(arm: str) -> str:
    """control_msgs/msg/DynamicInterfaceGroupValues out."""
    return f"/{safety_controller(arm)}/gpio_states"


# --- tatbot graph -------------------------------------------------------------------------
DRAW_ACTION = "/tatbot/draw"      # tatbot_interfaces/action/Draw
TOUCH_ACTION = "/tatbot/touch"    # tatbot_interfaces/action/Touch
LAND_ACTION = "/tatbot/land"      # tatbot_interfaces/action/Land
DECIDE_SERVICE = "/tatbot/decide"  # tatbot_interfaces/srv/Decide
EVENTS_TOPIC = "/tatbot/events"   # tatbot_interfaces/msg/Event
SAFETY_TOPIC = "/tatbot/safety"   # tatbot_interfaces/msg/SafetyState, one per arm
PAGE_TOPIC = "/tatbot/page"       # tatbot_interfaces/msg/Page
HEAD_TOPIC = "/tatbot/head"       # geometry_msgs/PoseWithCovarianceStamped (read-only overhead head pose)
CONSTELLATION_OVERHEAD_TOPIC = "/tatbot/constellation_overhead"  # std_msgs/String JSON (read-only overhead 3D corners)
EE_TRACKING_FRAME = "{arm}/end_effector"   # the frame the overhead fiducial tracker estimates (visiond)


def ee_topic(arm: str) -> str:
    """geometry_msgs/PoseWithCovarianceStamped: the overhead-tracked EE fiducial pose in <arm>/base_link."""
    return f"/tatbot/ee/{arm}"


# the operator's keys: the pen trim a step up or down, back to 0; a dip now and sooner, later (the dip scale); continue
KEYS = ("up", "down", "reset", "dip", "fewer_dips", "enter")


def keys_topic(arm: str) -> str:
    """std_msgs/String, one of KEYS per press: the operator's drawing keys (tatbot_session.keypad) for this arm."""
    return f"/tatbot/keys/{arm}"


# The ultrasound probe's node (stack.yaml ultrasound), each in ultrasound_frame(arm) unless noted.
ULTRASOUND_IMAGE_TOPIC = "/tatbot/ultrasound/image"        # sensor_msgs/Image mono8: the B-mode picture
ULTRASOUND_LINES_TOPIC = "/tatbot/ultrasound/lines"        # sensor_msgs/Image mono8: the raw lines (row = line)
ULTRASOUND_GEOMETRY_TOPIC = "/tatbot/ultrasound/geometry"  # std_msgs/String JSON, latched: head, picture, field mesh
ULTRASOUND_STATUS_TOPIC = "/tatbot/ultrasound/status"      # std_msgs/String JSON: link, contact, settings, rates
ULTRASOUND_VOLUME_TOPIC = "/tatbot/ultrasound/volume"      # sensor_msgs/PointCloud2 in world: compounded voxels
ULTRASOUND_BONE_TOPIC = "/tatbot/ultrasound/bone"          # std_msgs/String JSON: each picture's bone surface
ULTRASOUND_ECHOES_TOPIC = "/tatbot/ultrasound/echoes"      # sensor_msgs/Image mono8: the picture without lens ringing
ULTRASOUND_PROFILE_TOPIC = "/tatbot/ultrasound/profile"    # std_msgs/String JSON: each picture's echo by depth
ULTRASOUND_CAPTURE_AIR_SERVICE = "/tatbot/ultrasound/capture_air"   # std_srvs/Trigger: the next frames are air
ULTRASOUND_TOPICS = (ULTRASOUND_IMAGE_TOPIC, ULTRASOUND_LINES_TOPIC, ULTRASOUND_GEOMETRY_TOPIC,
                     ULTRASOUND_STATUS_TOPIC, ULTRASOUND_VOLUME_TOPIC, ULTRASOUND_BONE_TOPIC, ULTRASOUND_ECHOES_TOPIC,
                     ULTRASOUND_PROFILE_TOPIC)
# What a bag keeps of them: not the picture, which the raw lines and the geometry record rebuild exactly
# (tatbot_ultrasound's scan converter; a replay's Rerun bridge does it) and which was 62 % of a probe pass's bag.
ULTRASOUND_BAG_TOPICS = tuple(topic for topic in ULTRASOUND_TOPICS
                             if topic not in (ULTRASOUND_IMAGE_TOPIC, ULTRASOUND_ECHOES_TOPIC))

# The overhead D555's picture at a low rate, for the bags (tatbot_bridge overhead_log), in WORLD.
OVERHEAD_IMAGE_TOPIC = "/tatbot/overhead/image"      # sensor_msgs/CompressedImage jpeg, about 1 Hz
OVERHEAD_DEPTH_TOPIC = "/tatbot/overhead/depth"      # sensor_msgs/CompressedImage "16UC1; png", raw depth units
OVERHEAD_INFO_TOPIC = "/tatbot/overhead/info"        # std_msgs/String JSON, latched: intrinsics, depth units
OVERHEAD_WATCH_DEPTH_TOPIC = "/tatbot/overhead/watch_depth"  # live aligned depth, outside the bag cadence
OVERHEAD_TOPICS = (OVERHEAD_IMAGE_TOPIC, OVERHEAD_DEPTH_TOPIC, OVERHEAD_INFO_TOPIC)

JOINT_STATES_TOPIC = "/joint_states"
ROBOT_DESCRIPTION_TOPIC = "/robot_description"

# Nodes.
SESSION_NODE = "tatbot_session"
BRIDGE_NODE = "tatbot_bridge"
RERUN_NODE = "tatbot_rerun"
KEYPAD_NODE = "tatbot_keypad"
ARM_STATE_NODE = "tatbot_arm_state"
ULTRASOUND_NODE = "tatbot_ultrasound"
OVERHEAD_LOG_NODE = "tatbot_overhead_log"

# Run-log workflows (~/tatbot-logs/<workflow>/<run-id>/).
RUN_WORKFLOW_DRAW = "ros-draw"
RUN_WORKFLOW_TOUCH = "ros-touch"
RUN_WORKFLOW_STACK = "ros-stack"


# How every bag is stored: MCAP with zstd-compressed chunks (rosbag2's zstd_fast preset), 2.5-3.7x smaller than the
# uncompressed default on draw bags at a few percent of one core.
BAG_STORAGE = ("--storage-preset-profile", "zstd_fast")


def bag_topics(arms) -> tuple[str, ...]:
    """What an MCAP of the stack records: the stack-wide bag (launch `record`) and each run's bag/.

    JTC's controller_state carries the reference it tracks, so the executed goals are in the bag; Draw's
    feedback (the current op, phase and arc) lets a replay show the stroke being drawn. The action feedback
    and status topics are hidden (`_action`) and need --include-hidden-topics.
    """
    per_arm = []
    for arm in arms:
        per_arm += [f"/{arm_controller(arm)}/controller_state", f"{follow_joint_trajectory(arm)}/_action/feedback",
                    f"{follow_joint_trajectory(arm)}/_action/status", safety_states_topic(arm), ee_topic(arm)]
    return (JOINT_STATES_TOPIC, "/tf", "/tf_static", ROBOT_DESCRIPTION_TOPIC, EVENTS_TOPIC, SAFETY_TOPIC, PAGE_TOPIC,
            HEAD_TOPIC, CONSTELLATION_OVERHEAD_TOPIC, f"{DRAW_ACTION}/_action/feedback", *per_arm,
            *ULTRASOUND_BAG_TOPICS, *OVERHEAD_TOPICS)

#pragma once
// The ROS names the session uses, as ros/tatbot_description/tatbot_description/names.py has them.
#include <map>
#include <string>
#include <vector>
#include <tatbot_interfaces/msg/safety_state.hpp>

namespace tatbot::native::names {

inline const std::string node = "tatbot_session", world = "world";
inline const std::string draw = "/tatbot/draw", touch = "/tatbot/touch", land = "/tatbot/land", decide = "/tatbot/decide",
                         machine_pulse = "/tatbot/machine_pulse";
inline const std::string events = "/tatbot/events", safety = "/tatbot/safety", goals = "/tatbot/goals";
inline const std::string joint_states = "/joint_states";
inline const std::string page = "/tatbot/page", head = "/tatbot/head", stickers_above = "/tatbot/constellation_overhead";
inline const std::string locate_palette = "/tatbot/locate_palette";
inline const std::string probe_status = "/tatbot/ultrasound/status", probe_bones = "/tatbot/ultrasound/bone",
                         probe_profiles = "/tatbot/ultrasound/profile",
                         probe_parameters = "/tatbot_ultrasound/set_parameters_atomically",
                         probe_air = "/tatbot/ultrasound/capture_air";

inline std::string base_frame(const std::string& arm) { return arm + "/base_link"; }
inline std::string safety_group(const std::string& arm) { return arm + "_safety"; }
inline std::string safety_commands(const std::string& arm) { return "/" + arm + "_safety_controller/commands"; }
inline std::string safety_states(const std::string& arm) { return "/" + arm + "_safety_controller/gpio_states"; }
inline std::string trajectory(const std::string& arm) { return "/" + arm + "_arm_controller/follow_joint_trajectory"; }
inline std::string controller_state(const std::string& arm) { return "/" + arm + "_arm_controller/controller_state"; }
inline std::string end_effector(const std::string& arm) { return "/tatbot/ee/" + arm; }
inline std::string keys(const std::string& arm) { return "/tatbot/keys/" + arm; }

inline const std::vector<std::string> trip_joints{"trip_q0", "trip_q1", "trip_q2", "trip_q3", "trip_q4", "trip_q5", "trip_q6"};
// A change in one of these is worth telling at once. Ages and periods change all the time.
inline const std::vector<std::string> safety_changes{"estop_ok", "latched", "latch_reason", "guard_mode", "guard_tripped",
    "unlatch_ack", "land_ack", "landing", "landed", "controller_error", "probe_triggered"};
using Safety = tatbot_interfaces::msg::SafetyState;
inline const std::map<int, std::string> latch_texts{{Safety::LATCH_NONE, "none"}, {Safety::LATCH_ESTOP, "estop"},
    {Safety::LATCH_ESTOP_STALE, "estop_stale"}, {Safety::LATCH_STALL, "stall"},
    {Safety::LATCH_OVER_VELOCITY, "over_velocity"}, {Safety::LATCH_GUARD_TIP_LAG, "guard_tip_lag"},
    {Safety::LATCH_GUARD_PROBE, "guard_probe"}, {Safety::LATCH_CONTROLLER_ERROR, "controller_error"},
    {Safety::LATCH_DEACTIVATED, "deactivated"}, {Safety::LATCH_STEP_REFUSED, "step_refused"},
    {Safety::LATCH_GUARD_SNAG, "guard_snag"}};
}  // namespace tatbot::native::names

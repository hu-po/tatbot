#pragma once

#include <Eigen/Dense>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace tatbot_session {

// --- Keypad UDP protocol (keypad_node.cpp) ---
inline constexpr std::size_t kKeypadMaxFrame = 64;
std::optional<std::string> parse_keypad_frame(const std::string& raw);

// --- Decide / latch safety rules ---
inline constexpr int kDecideContinue = 1;
inline constexpr int kDecideLand = 2;
inline constexpr int kDecideSkip = 3;
inline constexpr int kDecideRedraw = 4;

std::optional<std::string> continue_refusal(bool estop_ok,
                                            bool controller_error,
                                            double joint_moved_rad,
                                            double tip_moved_m,
                                            bool tool_changed);
std::optional<std::string> check_decision(const std::optional<std::string>& waiting, int decision);
bool resume_expired(const std::optional<double>& released_at, double now, double resume_timeout_s);

// --- Dip charge rules ---
inline constexpr double kChargeStep = 0.1;
inline constexpr double kChargeLowest = 0.2;
inline constexpr double kChargeHighest = 2.0;
inline constexpr double kChargeSlackM = 0.001;

double charge_stepped(double scale, const std::string& key);
bool charge_dip_first(double inked_m, double need_m, double budget_m);
bool charge_covered(double inked_m, double need_m, double budget_m);

// --- Body observer clearance shapes ---
struct BodyShapePart {
  std::string name;
  std::string kind;  // "post" | "sphere"
  Eigen::Vector3d centre;
  double radius_m = 0.0;
  double length_m = 0.0;
  Eigen::Vector3d axis = Eigen::Vector3d::Zero();
};

std::vector<BodyShapePart> build_body_shapes(const std::map<std::string, Eigen::Vector3d>& bones,
                                             const Eigen::Matrix4d& base_from_world);

}  // namespace tatbot_session

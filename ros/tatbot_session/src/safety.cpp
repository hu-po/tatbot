#include "tatbot_session/safety.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace tatbot_session {

namespace {

std::string trim_ascii(const std::string& raw) {
  std::size_t start = 0;
  while (start < raw.size() && std::isspace(static_cast<unsigned char>(raw[start]))) ++start;
  std::size_t end = raw.size();
  while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1]))) --end;
  return raw.substr(start, end - start);
}

Eigen::Vector3d square_vec(const Eigen::Vector3d& v_in, const Eigen::Vector3d& to) {
  const Eigen::Vector3d v = v_in - v_in.dot(to) * to;
  const double sz = v.norm();
  return (sz > 5e-3) ? Eigen::Vector3d(v / sz) : Eigen::Vector3d::Zero();
}

struct BodyFrame {
  std::string name;
  Eigen::Vector3d start;
  Eigen::Vector3d along;
  Eigen::Vector3d left;
  Eigen::Vector3d front;
};

struct FleshSpec {
  const char* frame;
  double a;
  double b;
  double c;
  double radius;
};

constexpr std::array<FleshSpec, 12> kFleshSpecs{{
    {"Head", 0.020, 0.0, 0.058, 0.052},
    {"Head", -0.045, 0.0, 0.058, 0.040},
    {"Head", 0.085, 0.0, 0.050, 0.050},
    {"Shin", 0.124, 0.0, -0.039, 0.060},
    {"Shin", 0.201, 0.0, -0.029, 0.054},
    {"Leg", 0.052, 0.029, -0.009, 0.114},
    {"Leg", 0.174, 0.014, 0.014, 0.090},
    {"Trunk", 0.258, 0.046, 0.050, 0.120},
    {"Trunk", 0.096, 0.007, 0.054, 0.120},
    {"Trunk", 0.361, 0.073, 0.0, 0.108},
    {"Trunk", -0.022, 0.061, -0.017, 0.120},
    {"Trunk", 0.169, 0.020, 0.045, 0.120},
}};

std::string strip_side_prefix(const std::string& name) {
  if (name.rfind("Left", 0) == 0) return name.substr(4);
  if (name.rfind("Right", 0) == 0) return name.substr(5);
  return name;
}

}  // namespace

std::optional<std::string> parse_keypad_frame(const std::string& raw) {
  static constexpr std::array<const char*, 8> keys{
      "up", "down", "reset", "dip", "fewer_dips", "enter", "redraw", "skip"};
  if (raw.size() > kKeypadMaxFrame) return std::nullopt;
  const std::string clean = trim_ascii(raw);
  if (clean.compare(0, 5, "TBK1 ") != 0) return std::nullopt;
  const std::string key = clean.substr(5);
  if (std::find(keys.begin(), keys.end(), key) == keys.end()) return std::nullopt;
  return key;
}

std::optional<std::string> continue_refusal(bool estop_ok,
                                            bool controller_error,
                                            double joint_moved_rad,
                                            double tip_moved_m,
                                            bool tool_changed) {
  if (!estop_ok) {
    return "the e-stop is pressed or silent";
  }
  if (controller_error) {
    return "the controller reported an error: land";
  }
  if (!(joint_moved_rad <= 0.05) || !(tip_moved_m <= 0.005)) {
    std::ostringstream oss;
    oss << "the arm moved " << std::fixed << std::setprecision(3) << joint_moved_rad
        << " rad / " << std::setprecision(1) << (tip_moved_m * 1000.0)
        << " mm from the latched pose (> 0.05 rad / 5 mm): land";
    return oss.str();
  }
  if (tool_changed) {
    return "the fitted tool changed: land";
  }
  return std::nullopt;
}

std::optional<std::string> check_decision(const std::optional<std::string>& waiting, int decision) {
  if (decision < kDecideContinue || decision > kDecideRedraw) {
    return "unknown decision " + std::to_string(decision);
  }
  if (!waiting.has_value()) {
    if (decision == kDecideContinue || decision == kDecideLand) {
      return std::nullopt;
    }
    return "no op waits for redraw or skip";
  }
  const std::string& w = *waiting;
  if (w == "pause" || w == "latched") {
    if (decision == kDecideContinue || decision == kDecideLand) return std::nullopt;
    return "the arm waits on " + w + ": continue|land";
  }
  if (w == "uncertain") {
    if (decision == kDecideRedraw || decision == kDecideSkip || decision == kDecideLand) {
      return std::nullopt;
    }
    return "the arm waits on uncertain: redraw|skip|land";
  }
  return "unknown wait " + w;
}

bool resume_expired(const std::optional<double>& released_at, double now, double resume_timeout_s) {
  return released_at.has_value() && (now - *released_at > resume_timeout_s);
}

double charge_stepped(double scale, const std::string& key) {
  const double steps = std::nearbyint(scale / kChargeStep) + (key == "dip" ? -1.0 : 1.0);
  const double clamped = std::min(kChargeHighest, std::max(kChargeLowest, steps * kChargeStep));
  return std::nearbyint(clamped * 1e6) / 1e6;
}

bool charge_dip_first(double inked_m, double need_m, double budget_m) {
  return inked_m > 0.0 && (inked_m + need_m > budget_m + kChargeSlackM);
}

bool charge_covered(double inked_m, double need_m, double budget_m) {
  return inked_m + need_m <= budget_m - kChargeSlackM;
}

std::vector<BodyShapePart> build_body_shapes(const std::map<std::string, Eigen::Vector3d>& bones,
                                             const Eigen::Matrix4d& base_from_world) {
  std::map<std::string, Eigen::Vector3d> at;
  const Eigen::Matrix3d R = base_from_world.topLeftCorner<3, 3>();
  const Eigen::Vector3d t = base_from_world.topRightCorner<3, 1>();
  for (const auto& [name, p] : bones) {
    at[name] = R * p + t;
  }

  struct LimbSpec {
    std::string a;
    std::string b;
    double radius;
  };
  std::vector<LimbSpec> specs{
      {"Hips", "Chest", 0.14},
      {"Chest", "Neck1", 0.11},
      {"Neck1", "Head", 0.065},
      {"Head", "HeadEnd", 0.09},
      {"LeftArm", "RightArm", 0.07},
  };
  for (const std::string side : {"Left", "Right"}) {
    specs.push_back({side + "Leg", side + "Arm", 0.09});
    specs.push_back({side + "Arm", side + "ForeArm", 0.05});
    specs.push_back({side + "ForeArm", side + "Hand", 0.037});
    specs.push_back({side + "Hand", side + "HandMiddle4", 0.035});
    specs.push_back({side + "Leg", side + "Shin", 0.08});
    specs.push_back({side + "Shin", side + "Foot", 0.052});
    specs.push_back({side + "Foot", side + "ToeBase", 0.045});
  }

  std::vector<BodyShapePart> parts;
  std::vector<std::string> ball_order;
  std::map<std::string, double> balls;
  for (const auto& spec : specs) {
    auto ita = at.find(spec.a);
    auto itb = at.find(spec.b);
    if (ita == at.end() || itb == at.end()) continue;
    const Eigen::Vector3d delta = itb->second - ita->second;
    const double length = delta.norm();
    if (length < 1e-3) continue;
    parts.push_back({spec.a + " to " + spec.b, "post", itb->second, spec.radius, length, delta / length});
    for (const std::string* end_name : {&spec.a, &spec.b}) {
      auto it = balls.find(*end_name);
      if (it == balls.end()) {
        ball_order.push_back(*end_name);
        balls[*end_name] = spec.radius;
      } else {
        it->second = std::min(it->second, spec.radius);
      }
    }
  }
  for (const auto& name : ball_order) {
    parts.push_back({name, "sphere", at[name], balls[name], 0.0, Eigen::Vector3d::Zero()});
  }

  auto make_frame = [&](const std::string& name, const std::string& start_k, const std::string& end_k,
                        const std::optional<Eigen::Vector3d>& left_in,
                        const std::optional<Eigen::Vector3d>& front_in) -> std::optional<BodyFrame> {
    const Eigen::Vector3d along = square_vec(at[end_k] - at[start_k], Eigen::Vector3d::Zero());
    Eigen::Vector3d left = Eigen::Vector3d::Zero();
    Eigen::Vector3d front = Eigen::Vector3d::Zero();
    if (!front_in.has_value()) {
      left = square_vec(*left_in, along);
      front = left.cross(along);
    } else {
      front = square_vec(*front_in, along);
      left = front.cross(-along);
    }
    if (along.squaredNorm() > 0.0 && left.squaredNorm() > 0.0) {
      return BodyFrame{name, at[start_k], along, left, front};
    }
    return std::nullopt;
  };

  std::vector<BodyFrame> frames;
  std::optional<BodyFrame> trunk;
  if (at.count("Hips") && at.count("Neck1") && at.count("LeftArm") && at.count("RightArm")) {
    trunk = make_frame("Trunk", "Hips", "Neck1", at["LeftArm"] - at["RightArm"], std::nullopt);
    if (trunk.has_value()) frames.push_back(*trunk);
  }
  if (at.count("Head") && at.count("HeadEnd") && at.count("LeftEye") && at.count("RightEye")) {
    if (auto head = make_frame("Head", "Head", "HeadEnd", at["LeftEye"] - at["RightEye"], std::nullopt)) {
      frames.push_back(*head);
    }
  }
  for (const std::string side : {"Left", "Right"}) {
    const std::string hip = side + "Leg";
    const std::string knee = side + "Shin";
    const std::string foot = side + "Foot";
    const std::string toe = side + "ToeBase";
    if (at.count(knee) && at.count(foot) && at.count(toe)) {
      if (auto shin = make_frame("Shin", knee, foot, std::nullopt, at[toe] - at[foot])) {
        frames.push_back(*shin);
      }
    }
    if (trunk.has_value() && at.count(hip) && at.count(knee)) {
      if (auto leg = make_frame(side + "Leg", hip, knee, std::nullopt, trunk->front)) {
        frames.push_back(*leg);
      }
    }
  }

  for (const auto& f : frames) {
    const std::string part = strip_side_prefix(f.name);
    std::vector<double> ways;
    if (f.name == "LeftLeg") {
      ways = {1.0};
    } else if (f.name == "RightLeg") {
      ways = {-1.0};
    } else {
      ways = {1.0, -1.0};
    }
    for (const auto& spec : kFleshSpecs) {
      if (part != spec.frame) continue;
      if (spec.b == 0.0) {
        const Eigen::Vector3d centre = f.start + spec.a * f.along + spec.c * f.front;
        parts.push_back({f.name + " flesh", "sphere", centre, spec.radius, 0.0, Eigen::Vector3d::Zero()});
      } else {
        for (double way : ways) {
          const Eigen::Vector3d centre =
              f.start + spec.a * f.along + (way * spec.b) * f.left + spec.c * f.front;
          parts.push_back({f.name + " flesh", "sphere", centre, spec.radius, 0.0, Eigen::Vector3d::Zero()});
        }
      }
    }
  }
  return parts;
}

}  // namespace tatbot_session

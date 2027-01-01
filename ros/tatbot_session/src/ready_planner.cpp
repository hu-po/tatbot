#include "tatbot_session/ready_planner.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>

#include "tatbot_motion/collision_native.hpp"
#include "tatbot_session/geometry.hpp"

namespace tatbot_session {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kNegInf = -std::numeric_limits<double>::infinity();
constexpr double kPosInf = std::numeric_limits<double>::infinity();
constexpr double kReadyMarginRad = 0.0667;
constexpr double kHeadingTieRad = 0.05;
constexpr double kPreferMarginRad = 0.45;
constexpr double kBranchFlipRad = 1.5;
constexpr double kStepDeg = 15.0;
constexpr double kReadyCornerFrac = 0.45;
constexpr double kJointAccelRadS2 = 1.0;
constexpr double kJointJerkRadS3 = 5.0;
constexpr double kLiftRad = 0.1;
constexpr double kLiftRadS = 0.1;

// No joints reach the pose: its own type, so that what the guard throws is never taken for it.
struct ReadyIkError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

struct SplitRow {
  double least = kNegInf;
  double roll = kNegInf;
  double sq_least = kNegInf;
  double sq_roll = kNegInf;
  double yaw = 0.0;
};

using PoseOk = std::function<bool(const Eigen::VectorXd&)>;

double deg_to_rad(double deg) noexcept { return deg * (kPi / 180.0); }

double wrap_angle_diff(double a, double b) noexcept {
  double d = std::fmod(a - b + kPi, 2.0 * kPi);
  if (d < 0.0) d += 2.0 * kPi;
  return std::abs(d - kPi);
}

std::vector<int> arm_role_indices(const tatbot_motion::ArmModel& model,
                                  const std::vector<std::string>& roles) {
  std::vector<int> out;
  for (std::size_t i = 0; i < model.joints.size(); ++i) {
    if (std::find(roles.begin(), roles.end(), model.joints[i].role) != roles.end()) {
      out.push_back(static_cast<int>(i));
    }
  }
  return out;
}

int arm_wrist_roll_index(const tatbot_motion::ArmModel& model) {
  const auto wrist = arm_role_indices(model, {"wrist"});
  if (!wrist.empty()) return wrist.back();
  if (!model.revolute_indices.empty()) return model.revolute_indices.back();
  throw std::invalid_argument("ArmModel has no wrist or revolute joints");
}

Eigen::Matrix4d heading_matrix(const Eigen::Matrix4d& page, double yaw_rad) {
  Eigen::Matrix4d h = Eigen::Matrix4d::Identity();
  h.block<3, 1>(0, 0) =
      std::cos(yaw_rad) * page.block<3, 1>(0, 0) + std::sin(yaw_rad) * page.block<3, 1>(0, 1);
  return h;
}

Eigen::Matrix4d leaned_page(const Eigen::Matrix4d& page,
                            const Eigen::Vector2d& toward,
                            double lean_rad) {
  const Eigen::Vector3d px = page.block<3, 1>(0, 0);
  const Eigen::Vector3d py = page.block<3, 1>(0, 1);
  const Eigen::Vector3d pz = page.block<3, 1>(0, 2);
  const Eigen::Vector3d n = std::cos(lean_rad) * pz + std::sin(lean_rad) * (toward.x() * px + toward.y() * py);
  Eigen::Vector3d x = px - px.dot(n) * n;
  x.normalize();
  Eigen::Matrix4d out = page;
  out.block<3, 1>(0, 0) = x;
  out.block<3, 1>(0, 1) = n.cross(x);
  out.block<3, 1>(0, 2) = n;
  return out;
}

Eigen::VectorXd solve_ik_ready(const tatbot_motion::NativeKinematics& kin,
                               const Eigen::Matrix4d& target,
                               const Eigen::VectorXd& q_seed,
                               int iterations = 400,
                               double damping = 0.02,
                               double tol_m = 1e-5,
                               double tol_rad = 1e-4) {
  const auto res = kin.solve_ik(target, q_seed, iterations, damping, tol_m, tol_rad, kReadyMarginRad);
  if (res.ok) return res.q;
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(2)
      << "no IK solution for the ready pose (residual " << (res.err_m * 1000.0) << " mm)";
  throw ReadyIkError(oss.str());
}

Eigen::VectorXd solve_ik_seeded(const tatbot_motion::NativeKinematics& kin,
                                const Eigen::Matrix4d& target,
                                const Eigen::VectorXd& q_seed) {
  try {
    return solve_ik_ready(kin, target, q_seed);
  } catch (const ReadyIkError&) {
    Eigen::VectorXd mid = q_seed;
    for (int j : kin.revolute_indices()) {
      mid[j] = 0.5 * (kin.lower()[j] + kin.upper()[j]);
    }
    return solve_ik_ready(kin, target, mid);
  }
}

bool near_branch(const Eigen::VectorXd& q,
                 const Eigen::VectorXd& q_seed,
                 const std::vector<int>& branch_indices,
                 std::optional<double> limit) {
  if (!limit.has_value() || branch_indices.empty()) return true;
  for (int idx : branch_indices) {
    if (std::abs(q[idx] - q_seed[idx]) > *limit) return false;
  }
  return true;
}

std::optional<std::pair<double, double>> pose_margins(
    const Eigen::VectorXd& q,
    const std::vector<int>& revolute,
    int roll,
    const Eigen::VectorXd& lower,
    const Eigen::VectorXd& upper,
    const PoseOk& pose_ok) {
  double least = kPosInf;
  for (int j : revolute) {
    if (!std::isfinite(q[j])) return std::nullopt;
    least = std::min(least, std::min(q[j] - lower[j], upper[j] - q[j]));
  }
  if (pose_ok && !pose_ok(q)) return std::nullopt;
  const double roll_m = std::min(q[roll] - lower[roll], upper[roll] - q[roll]);
  return std::make_pair(least, roll_m);
}

bool high_clear(const tatbot_motion::NativeKinematics& kin,
                const Eigen::Matrix4d& page,
                double standoff_m,
                const Eigen::Matrix4d& heading,
                const Eigen::VectorXd& q_seed,
                const PoseOk& pose_ok) {
  if (!pose_ok) return true;
  Eigen::VectorXd q_high;
  try {
    q_high = solve_ik_seeded(
        kin, tool_down_pose(page, Eigen::Vector2d::Zero(), std::max(kReadyHighM, standoff_m), heading),
        q_seed);
  } catch (const ReadyIkError&) {
    return false;
  }
  return pose_ok(q_high);
}

bool high_roll_ok(const tatbot_motion::NativeKinematics& kin,
                  const Eigen::Matrix4d& page,
                  double standoff_m,
                  const Eigen::Matrix4d& heading,
                  const Eigen::VectorXd& q_seed,
                  int roll,
                  double min_roll_rad) {
  try {
    const auto q_high = solve_ik_seeded(
        kin, tool_down_pose(page, Eigen::Vector2d::Zero(), std::max(kReadyHighM, standoff_m), heading),
        q_seed);
    const double margin = std::min(q_high[roll] - kin.lower()[roll], kin.upper()[roll] - q_high[roll]);
    return std::isfinite(margin) && margin >= min_roll_rad;
  } catch (const ReadyIkError&) {
    return false;
  }
}

std::array<double, 4> heading_margins_split(
    const tatbot_motion::NativeKinematics& kin,
    const Eigen::Matrix4d& page,
    const std::array<Eigen::Vector2d, 5>& points,
    double standoff_m,
    const Eigen::VectorXd& q_seed,
    double lean_rad,
    const Eigen::Matrix4d& heading,
    int roll,
    const std::vector<int>& branch_indices,
    std::optional<double> max_branch_rad,
    const PoseOk& pose_ok) {
  const std::array<double, 4> failed{kNegInf, kNegInf, kNegInf, kNegInf};
  if (!high_clear(kin, page, standoff_m, heading, q_seed, pose_ok)) {
    return failed;
  }

  const auto& revolute = kin.revolute_indices();
  const auto& lower = kin.lower();
  const auto& upper = kin.upper();
  const Eigen::Vector2d center = Eigen::Vector2d::Zero();

  static constexpr std::array<std::pair<double, double>, 4> kDirs = {
      {{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}};
  std::vector<std::pair<Eigen::Matrix4d, Eigen::Vector3d>> orientations;
  if (lean_rad > 0.0) {
    orientations.reserve(4);
    for (const auto& [tx, ty] : kDirs) {
      const auto lean = leaned_page(page, Eigen::Vector2d(tx, ty), lean_rad);
      orientations.emplace_back(tool_down_pose(lean, center, standoff_m, heading),
                                standoff_m * lean.block<3, 1>(0, 2));
    }
  }

  try {
    double least = kPosInf;
    double rolled = kPosInf;
    double sq_least = kPosInf;
    double sq_roll = kPosInf;
    for (const auto& xy : points) {
      const Eigen::VectorXd square = solve_ik_seeded(kin, tool_down_pose(page, xy, standoff_m, heading), q_seed);
      if (!near_branch(square, q_seed, branch_indices, max_branch_rad)) return failed;
      const auto sq_m = pose_margins(square, revolute, roll, lower, upper, pose_ok);
      if (!sq_m) return failed;
      sq_least = std::min(sq_least, sq_m->first);
      sq_roll = std::min(sq_roll, sq_m->second);
      least = std::min(least, sq_m->first);
      rolled = std::min(rolled, sq_m->second);

      if (!orientations.empty()) {
        const Eigen::Vector3d pos = (page * Eigen::Vector4d(xy.x(), xy.y(), 0.0, 1.0)).head<3>();
        for (const auto& [orient, offset] : orientations) {
          Eigen::Matrix4d target = orient;
          target.block<3, 1>(0, 3) = pos + offset;
          const auto q_lean = solve_ik_ready(kin, target, square);
          const auto lean_m = pose_margins(q_lean, revolute, roll, lower, upper, pose_ok);
          if (!lean_m) return failed;
          least = std::min(least, lean_m->first);
          rolled = std::min(rolled, lean_m->second);
        }
      }
    }
    return {least, rolled, sq_least, sq_roll};
  } catch (const ReadyIkError&) {
    return failed;
  }
}

std::optional<Eigen::Matrix4d> leaned_heading(const tatbot_motion::NativeKinematics& kin,
                                              const Eigen::Matrix4d& page,
                                              const std::array<Eigen::Vector2d, 5>& points,
                                              double standoff_m,
                                              const Eigen::VectorXd& q_seed,
                                              const PenHeadingOptions& opts,
                                              const PoseOk& pose_ok,
                                              std::optional<double> min_roll_rad) {
  const int roll = opts.roll_index;
  std::vector<double> yaws;
  for (double deg = 0.0; deg < 360.0 - 1e-12; deg += kStepDeg) {
    yaws.push_back(deg_to_rad(deg));
  }
  std::optional<double> branch_limit = kBranchFlipRad;
  auto score_all = [&](std::optional<double> limit) {
    std::vector<SplitRow> rows;
    rows.reserve(yaws.size());
    double best = kNegInf;
    for (double yaw : yaws) {
      const auto m = heading_margins_split(kin, page, points, standoff_m, q_seed, opts.lean_rad,
                                           heading_matrix(page, yaw), roll, opts.branch_indices, limit,
                                           nullptr);
      rows.push_back({m[0], m[1], m[2], m[3], yaw});
      best = std::max(best, m[0]);
    }
    return std::make_pair(std::move(rows), best);
  };

  auto [scored, best] = score_all(branch_limit);
  if (!std::isfinite(best)) {
    branch_limit.reset();
    std::tie(scored, best) = score_all(std::nullopt);
  }
  if (!std::isfinite(best)) return std::nullopt;

  std::vector<SplitRow> tied;
  double most = kNegInf;
  for (const auto& row : scored) {
    if (row.least >= best - kHeadingTieRad) {
      tied.push_back(row);
      most = std::max(most, row.roll);
    }
  }
  const double roll_cut = std::min(kRollMarginRad, most);
  std::vector<SplitRow> kept;
  for (const auto& row : tied) {
    if (row.roll >= roll_cut) kept.push_back(row);
  }
  if (most < kRollMarginRad) {
    double best_sq = kNegInf;
    for (const auto& row : kept) best_sq = std::max(best_sq, row.sq_least);
    std::vector<SplitRow> tmp;
    for (const auto& row : kept) {
      if (row.sq_least >= best_sq - kHeadingTieRad) tmp.push_back(row);
    }
    double most_sq = kNegInf;
    for (const auto& row : tmp) most_sq = std::max(most_sq, row.sq_roll);
    const double sq_cut = std::min(kRollMarginRad, most_sq);
    kept.clear();
    for (const auto& row : tmp) {
      if (row.sq_roll >= sq_cut) kept.push_back(row);
    }
  }

  if (opts.prefer.has_value()) {
    const double dips = heading_yaw(page, *opts.prefer);
    std::stable_sort(kept.begin(), kept.end(), [&](const SplitRow& a, const SplitRow& b) {
      return wrap_angle_diff(a.yaw, dips) < wrap_angle_diff(b.yaw, dips);
    });
  } else if (most < kRollMarginRad) {
    std::stable_sort(kept.begin(), kept.end(), [](const SplitRow& a, const SplitRow& b) {
      return std::make_pair(a.roll, a.sq_roll) > std::make_pair(b.roll, b.sq_roll);
    });
  }

  if (!pose_ok) {
    return heading_matrix(page, kept.front().yaw);
  }

  // Lazy collision verification in priority order (kept, then finite scored).
  std::vector<SplitRow> finite;
  double best_roll = kNegInf;
  double best_sq_roll = kNegInf;
  for (const auto& r : scored) {
    if (std::isfinite(r.least)) {
      finite.push_back(r);
      best_roll = std::max(best_roll, r.roll);
      best_sq_roll = std::max(best_sq_roll, r.sq_roll);
    }
  }
  double roll_floor = kNegInf;
  double sq_roll_floor = kNegInf;
  if (min_roll_rad.has_value() && !finite.empty()) {
    roll_floor = std::min(*min_roll_rad, std::max(0.0, best_roll - kHeadingTieRad));
    sq_roll_floor = std::min(*min_roll_rad, std::max(0.0, best_sq_roll - kHeadingTieRad));
  }
  std::stable_sort(finite.begin(), finite.end(), [](const SplitRow& a, const SplitRow& b) {
    return std::make_tuple(a.roll < kRollMarginRad, a.sq_roll < kRollMarginRad,
                           -a.least, -a.roll, -a.sq_least, -a.sq_roll) <
           std::make_tuple(b.roll < kRollMarginRad, b.sq_roll < kRollMarginRad,
                           -b.least, -b.roll, -b.sq_least, -b.sq_roll);
  });

  std::set<double> seen;
  auto try_pool = [&](const std::vector<SplitRow>& pool) -> std::optional<Eigen::Matrix4d> {
    for (const auto& r : pool) {
      if (!seen.insert(r.yaw).second) continue;
      if (r.roll < roll_floor || r.sq_roll < sq_roll_floor) continue;
      const auto h = heading_matrix(page, r.yaw);
      if (min_roll_rad.has_value() &&
          !high_roll_ok(kin, page, standoff_m, h, q_seed, roll, sq_roll_floor)) {
        continue;
      }
      const auto checked = heading_margins_split(
          kin, page, points, standoff_m, q_seed, opts.lean_rad, h, roll, opts.branch_indices,
          branch_limit, pose_ok);
      if (std::isfinite(checked[0])) return h;
    }
    return std::nullopt;
  };
  if (auto h = try_pool(kept)) return h;
  return try_pool(finite);
}

std::optional<Eigen::Matrix4d> pen_heading(const tatbot_motion::NativeKinematics& kin,
                                           const Eigen::Matrix4d& page,
                                           const Eigen::Vector2d& clear_m,
                                           double standoff_m,
                                           const Eigen::VectorXd& q_seed,
                                           const PenHeadingOptions& options,
                                           const PoseOk& pose_ok,
                                           std::optional<double> min_roll_rad) {
  const double hx = kReadyCornerFrac * clear_m.x();
  const double hy = kReadyCornerFrac * clear_m.y();
  const std::array<Eigen::Vector2d, 5> points = {
      Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(-hx, -hy), Eigen::Vector2d(hx, -hy),
      Eigen::Vector2d(-hx, hy),  Eigen::Vector2d(hx, hy)};

  if (options.lean_rad != 0.0) {
    return leaned_heading(kin, page, points, standoff_m, q_seed, options, pose_ok, min_roll_rad);
  }

  const auto& revolute = kin.revolute_indices();
  const auto& lower = kin.lower();
  const auto& upper = kin.upper();
  auto flat_margin = [&](const Eigen::Matrix4d& h) -> double {
    if (!high_clear(kin, page, standoff_m, h, q_seed, pose_ok)) return kNegInf;
    double least = kPosInf;
    for (const auto& xy : points) {
      Eigen::VectorXd q;
      try {
        q = solve_ik_seeded(kin, tool_down_pose(page, xy, standoff_m, h), q_seed);
      } catch (const ReadyIkError&) {
        return kNegInf;
      }
      if (pose_ok && !pose_ok(q)) return kNegInf;
      for (int j : revolute) {
        least = std::min(least, std::min(q[j] - lower[j], upper[j] - q[j]));
      }
    }
    return least;
  };

  if (options.prefer.has_value()) {
    const double yaw = heading_yaw(page, *options.prefer);
    for (int k = 0; k < 13; ++k) {
      std::vector<double> steps;
      if (k == 0) steps = {0.0};
      else if (k == 12) steps = {180.0};
      else steps = {15.0 * k, -15.0 * k};
      double best_s = kNegInf;
      Eigen::Matrix4d best_h = Eigen::Matrix4d::Identity();
      for (double deg : steps) {
        const auto h = heading_matrix(page, yaw + deg_to_rad(deg));
        const double s = flat_margin(h);
        if (s > best_s) {
          best_s = s;
          best_h = h;
        }
      }
      if (best_s >= kPreferMarginRad) return best_h;
    }
  }

  std::vector<std::pair<double, Eigen::Matrix4d>> scored;
  double best = kNegInf;
  for (double deg = 0.0; deg < 360.0 - 1e-12; deg += kStepDeg) {
    const auto h = heading_matrix(page, deg_to_rad(deg));
    const double m = flat_margin(h);
    best = std::max(best, m);
    scored.emplace_back(m, h);
  }
  if (!std::isfinite(best)) return std::nullopt;
  for (const auto& [m, h] : scored) {
    if (m >= best - kHeadingTieRad) return h;
  }
  return std::nullopt;
}

JointMoveResult joint_move_impl(const Eigen::VectorXd& q_from,
                                const Eigen::VectorXd& q_to,
                                double max_rad_s,
                                double rate_hz,
                                const tatbot_motion::NativeKinematics& kin,
                                double lift_rad) {
  if (q_from.size() != q_to.size() || q_from.size() != kin.joint_count() || q_from.size() == 0 ||
      !q_from.allFinite() || !q_to.allFinite()) {
    throw std::invalid_argument("pen_up_joint_move requires matching finite joint vectors");
  }
  if (!(max_rad_s > 0.0 && std::isfinite(max_rad_s)) || !(rate_hz > 0.0 && std::isfinite(rate_hz))) {
    throw std::invalid_argument("pen_up_joint_move requires positive finite speed and rate");
  }

  const Eigen::VectorXd delta = q_to - q_from;
  const double span = delta.cwiseAbs().maxCoeff();
  constexpr double kPeak = 15.0 / 8.0;
  const double kQuinticAccel = 10.0 / std::sqrt(3.0);
  constexpr double kQuinticJerk = 60.0;

  auto seconds = [&](double part, double rad_s) -> double {
    return std::max({kPeak * part * span / rad_s, std::sqrt(kQuinticAccel * part * span / kJointAccelRadS2),
                     std::cbrt(kQuinticJerk * part * span / kJointJerkRadS3)});
  };

  const double lift = (lift_rad > 0.0 && span > 2.0 * lift_rad) ? (lift_rad / span) : 0.0;
  const double first = seconds(lift, kLiftRadS);
  const double main = std::max(seconds(1.0 - lift, max_rad_s), 0.5);
  const double duration = first / 2.0 + main;

  const double dt = 1.0 / rate_hz;
  const int n_steps = std::max(1, static_cast<int>(std::ceil(duration / dt)));
  std::vector<double> ts;
  ts.reserve(static_cast<std::size_t>(n_steps) + 1U);
  for (int k = 0; k < n_steps; ++k) {
    ts.push_back(static_cast<double>(k) * dt);
  }
  if (duration - ts.back() > 1e-9) {
    ts.push_back(duration);
  }

  const Eigen::Index n_t = static_cast<Eigen::Index>(ts.size());
  const Eigen::Index n_j = q_from.size();
  JointMoveResult out;
  out.t.resize(n_t);
  out.q.resize(n_t, n_j);
  out.qd.resize(n_t, n_j);
  out.tip.resize(n_t, 3);

  const std::array<std::tuple<double, double, double>, 2> parts = {
      {{lift, 0.0, first > 0.0 ? first : 1.0}, {1.0 - lift, first / 2.0, main}}};

  for (Eigen::Index k = 0; k < n_t; ++k) {
    const double tv = ts[static_cast<std::size_t>(k)];
    out.t[k] = tv;
    double shape = 0.0;
    double rate = 0.0;
    for (const auto& [part, begin, length] : parts) {
      const double s = std::clamp((tv - begin) / length, 0.0, 1.0);
      const double s2 = s * s;
      const double s3 = s2 * s;
      shape += part * (10.0 * s3 - 15.0 * s3 * s + 6.0 * s3 * s2);
      const double om = 1.0 - s;
      rate += part * 30.0 * s2 * om * om / length;
    }
    const Eigen::VectorXd qk = q_from + shape * delta;
    out.q.row(k) = qk.transpose();
    out.qd.row(k) = (rate * delta).transpose();
    out.tip.row(k) = kin.fk(qk).block<3, 1>(0, 3).transpose();
  }
  return out;
}

}  // namespace

Eigen::VectorXd default_ready_seed(const tatbot_motion::ArmModel& model) {
  return model.posture.has_value() ? model.posture->target : model.rest;
}

double heading_yaw(const Eigen::Matrix4d& page, const Eigen::Matrix4d& rotation) {
  const Eigen::Vector3d x = rotation.block<3, 1>(0, 0);
  return std::atan2(x.dot(page.block<3, 1>(0, 1)), x.dot(page.block<3, 1>(0, 0)));
}

Eigen::VectorXd solve_over(const tatbot_motion::NativeKinematics& kin,
                           const Eigen::Matrix4d& page,
                           double height_m,
                           const Eigen::Matrix4d& heading,
                           const Eigen::VectorXd& q_seed,
                           double standoff_m) {
  if (q_seed.size() != kin.joint_count() || !q_seed.allFinite() || !page.allFinite() ||
      !heading.allFinite() || !std::isfinite(height_m) || !std::isfinite(standoff_m)) {
    throw std::invalid_argument("solve_over requires finite inputs matching kinematics");
  }
  const auto target = tool_down_pose(page, Eigen::Vector2d::Zero(), height_m, heading);
  try {
    return solve_ik_seeded(kin, target, q_seed);
  } catch (const ReadyIkError&) {
    const auto q_stand =
        solve_ik_seeded(kin, tool_down_pose(page, Eigen::Vector2d::Zero(), standoff_m, heading), q_seed);
    return solve_ik_ready(kin, target, q_stand);
  }
}

PenHeadingOptions PenHeadingOptions::for_model(const tatbot_motion::ArmModel& model, double lean_rad) {
  PenHeadingOptions opts;
  opts.lean_rad = lean_rad;
  opts.branch_indices = arm_role_indices(model, {"base", "shoulder", "elbow"});
  opts.roll_index = arm_wrist_roll_index(model);
  return opts;
}

std::optional<Eigen::Matrix4d> search_pen_heading_guarded(const tatbot_motion::NativeKinematics& kin,
                                                          const Eigen::Matrix4d& page,
                                                          const Eigen::Vector2d& clear_m,
                                                          double standoff_m,
                                                          const Eigen::VectorXd& q_seed,
                                                          const PenHeadingOptions& options,
                                                          const RegisteredGuard& guard,
                                                          const std::vector<GuardPass>& passes,
                                                          bool check_tool) {
  if (q_seed.size() != kin.joint_count() || !q_seed.allFinite() || !page.allFinite() || !clear_m.allFinite() ||
      !std::isfinite(standoff_m) || !std::isfinite(options.lean_rad)) {
    throw std::invalid_argument("a heading search needs finite inputs that match the arm");
  }
  const auto snap = guard.snapshot(check_tool);
  if (!snap.active()) throw std::invalid_argument("a heading search needs an active guard");
  std::map<std::vector<long>, double> known;   // the passes try the same poses again
  const auto clearance = [&](const Eigen::VectorXd& q) {
    std::vector<long> key(static_cast<std::size_t>(q.size()));
    for (Eigen::Index i = 0; i < q.size(); ++i) key[static_cast<std::size_t>(i)] = std::lround(q[i] * 1e4);
    const auto [at, first] = known.try_emplace(std::move(key), 0.0);
    if (first) {
      at->second = snap.guard.scene->pose_clearance_m(snap.guard.arm, q, snap.guard.self_floors,
                                                      snap.guard.obstacle_margin_m, snap.guard.check_tool);
    }
    return at->second;
  };
  for (const auto& pass : passes) {
    const PoseOk clear = [&](const Eigen::VectorXd& q) { return clearance(q) >= pass.extra_margin_m; };
    if (auto found = pen_heading(kin, page, clear_m, standoff_m, q_seed, options, clear, pass.min_roll_rad)) return found;
  }
  return pen_heading(kin, page, clear_m, standoff_m, q_seed, options, nullptr, std::nullopt);
}

// --- Pen-up joint move ----------------------------------------------------------------------

JointMoveResult pen_up_joint_move(const tatbot_motion::NativeKinematics& kin,
                                  const std::vector<int>& lifting_indices,
                                  const Eigen::VectorXd& q_from,
                                  const Eigen::VectorXd& q_to,
                                  double max_rad_s,
                                  double rate_hz) {
  const Eigen::Index n_j = q_from.size();
  bool resting = true;
  for (int j : lifting_indices) {
    if (j < 0 || j >= n_j || j >= kin.lower().size()) {
      throw std::invalid_argument("pen_up_joint_move lifting index out of range");
    }
    if (q_from[j] - kin.lower()[j] >= kReadyMarginRad) {
      resting = false;
      break;
    }
  }
  return joint_move_impl(q_from, q_to, max_rad_s, rate_hz, kin,
                         resting ? kLiftRad : 0.0);
}

JointMoveResult pen_up_joint_move(const tatbot_motion::NativeKinematics& kin,
                                  const tatbot_motion::ArmModel& model,
                                  const Eigen::VectorXd& q_from,
                                  const Eigen::VectorXd& q_to,
                                  double max_rad_s,
                                  double rate_hz) {
  return pen_up_joint_move(kin, arm_role_indices(model, {"shoulder", "elbow"}), q_from, q_to, max_rad_s,
                           rate_hz);
}

}  // namespace tatbot_session

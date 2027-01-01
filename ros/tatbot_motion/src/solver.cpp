#include "tatbot_motion/solver.hpp"
#include "tatbot_motion/clik_native.hpp"

namespace tatbot_motion {

int RetryGroups::id(const std::string& name) {
  auto [it, added] = ids.emplace(name, static_cast<int>(groups.size()));
  if (added) groups.push_back(RetryGroup{name, {1., 1.}, std::nullopt, std::nullopt});
  return it->second;
}

namespace {

constexpr LagFloors kLagFloors{.025, .05, .25};

bool slow(RetryGroups& state, const MotionRows& rows, const Eigen::VectorXd& ratios,
          bool lag, bool again, std::map<std::string, double>& over) {
  std::vector<GroupRetry> retries;
  for (const auto& g : state.groups) retries.push_back({g.scales, lag ? g.lag : g.speed});
  const auto steps = group_slowdowns(rows.group, rows.pen, ratios, retries,
                                     lag ? std::optional<LagFloors>(kLagFloors) : std::nullopt);
  bool changed = false;
  for (const auto& [name, id] : state.ids) {
    auto& group = state.groups[id];
    const auto& step = steps[id];
    if (!lag) {
      if (step.peak.ratio > 1.) over[name] = step.peak.ratio;
      else group.speed.reset();
      if (!again) continue;
    }
    if (!step.update) continue;
    group.scales = *step.update;
    (lag ? group.lag : group.speed) = step.peak;
    changed = true;
  }
  return changed;
}

void to_knots(const NativeKinematics& kin, const MotionRows& rows, ClikTrackOutput& track,
              const SolveConfig& config, SolveResult& out) {
  const Eigen::Index n = rows.p.rows();
  Eigen::VectorXd ticks(n);
  for (Eigen::Index i = 0; i < n; ++i) ticks[i] = i * config.dt;
  for (Eigen::Index i = 0; i + 1 < n; ++i) track.qd.row(i) = .5 * (track.qd.row(i) + track.qd.row(i + 1));
  track.qd.bottomRows(1).setZero();
  std::optional<RowMatXd> tick_axis;
  if (rows.axis) tick_axis.emplace(*rows.axis);
  auto sampled = resample_trajectory(ticks, config.knot_rate, track.q, track.qd, track.tip, rows.arc,
                                     rows.phase, tick_axis, std::nullopt);
  out.times = std::move(sampled.times);
  out.arc = std::move(sampled.arc);
  out.phase = std::move(sampled.phase);
  out.knots = std::move(sampled.knots);
  if (out.knots.axis) out.knots.dq_dh = kin.depth_sensitivity(out.knots.q, *out.knots.axis, 1e-4);
}

}  // namespace

SolveResult solve_motion(const NativeKinematics& kin, const Eigen::VectorXd& q, const Eigen::Matrix4d& seed,
                         const SolveConfig& config, const LegBuilder& build, bool free_yaw,
                         const ControlCheck& check) {
  if (!(config.dt > 0. && std::isfinite(config.dt) && config.knot_rate > 0. && std::isfinite(config.knot_rate)))
    throw std::invalid_argument("expected positive control and knot rates");
  if (!(config.max_tip > 0. && std::isfinite(config.max_tip) && config.max_axis > 0. && std::isfinite(config.max_axis)))
    throw std::invalid_argument("clik max_model_error_m and max_orientation_error_rad must be positive");
  RetryGroups state;
  SolveResult result;
  int speed_tries = 0, lag_tries = 0;
  std::map<std::string, double> over;
  result.joint_names = kin.joint_names();
  result.knot_rate_hz = config.knot_rate;
  for (;;) {
    auto rows = assemble_legs(seed, build(state));
    result.samples = rows.p.rows();
    auto track = kin.clik_track(q, rows.p, feedforward_impl(rows.p, config.dt), rows.rot.data(), rows.p.rows(),
                                config.dt, config.damping, config.kp, config.ko, config.margin, free_yaw);
    if (track.status) {
      result.reject_joint(track, q, kin.lower(), kin.upper());
      break;
    }
    const auto speed = joint_speed_check(track.qd, kin.revolute_indices(), rows.pen, config.down_speed, config.up_speed);
    if (slow(state, rows, speed.ratios, false, speed_tries < config.retries, over)) {
      ++speed_tries;
      over.clear();
      for (auto& group : state.groups) group.lag.reset();
      continue;
    }
    result.speed = speed.peak_rad_s;
    if (!over.empty()) {
      result.reject_speed(speed_tries, over);
      break;
    }
    const auto errors = tracking_check(track.model_error_m, track.orientation_error_rad, config.max_tip,
                                       config.max_axis, lag_tries < config.retries);
    if (errors.ratios && slow(state, rows, *errors.ratios, true, true, over)) {
      ++lag_tries;
      continue;
    }
    result.tip = errors.tip_m;
    result.axis = errors.orientation_rad;
    result.check_tracking(config);
    if (result.refusal) break;
    if (const auto draw = state.ids.find("draw"); draw != state.ids.end()) {
      for (Eigen::Index i = rows.group.size() - 1; i >= 0; --i) {
        if (rows.group[i] != draw->second) continue;
        if (i + 1 < rows.group.size()) result.fly_end = i * config.dt;
        break;
      }
    }
    if (check) {
      try {
        check(track.q);
      } catch (const FlightRefused& error) {
        result.refusal = SolveRefusal{SolveFailure::FlightGuard, error.what()};
        break;
      }
    }
    to_knots(kin, rows, track, config, result);
    break;
  }
  return result;
}

}  // namespace tatbot_motion

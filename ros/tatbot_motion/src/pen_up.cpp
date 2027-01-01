#include "tatbot_motion/pen_up.hpp"
#include "leg_helpers.hpp"
#include "tatbot_motion/clik_native.hpp"

namespace tatbot_motion {

namespace {

std::vector<legs::Point> travel_route(const Eigen::Matrix4d& target, const std::vector<legs::Point>& via) {
  auto route = via;
  route.push_back(target.topRightCorner<3, 1>());
  if (!target.allFinite() || std::any_of(route.begin(), route.end(), [](const auto& p) { return !p.allFinite(); }))
    throw std::invalid_argument("travel needs a finite target and via points");
  return route;
}

void transfer(legs::Legs& out, const Eigen::Matrix4d& seed, const Eigen::Matrix4d& target,
              const std::vector<legs::Point>& route, const TravelConfig& cfg, double dt, int group, double scale) {
  legs::travel(out, seed.topRightCorner<3, 1>(), seed.topLeftCorner<3, 3>(), target.topLeftCorner<3, 3>(), route,
               std::vector<double>(route.size(), cfg.travel_speed), std::vector<int>(route.size(), legs::Travel),
               cfg, dt, group, scale, 0., false);
}

}  // namespace

SolveResult plan_travel(const NativeKinematics& kin, const Eigen::VectorXd& q, const SolveConfig& config,
                        const TravelConfig& travel, const TravelRequest& request) {
  const Eigen::Matrix4d seed = kin.fk(q);
  const auto route = travel_route(request.base_from_tcp, request.via);
  return solve_motion(kin, q, seed, config, [&](RetryGroups& state) {
    const int group = state.id("travel");
    legs::Legs out;
    transfer(out, seed, request.base_from_tcp, route, travel, config.dt, group, state.scale(group));
    return out;
  }, false, {});
}

SolveResult plan_lift(const NativeKinematics& kin, const Eigen::VectorXd& q, const SolveConfig& config,
                      const TravelConfig& travel, const LiftRequest& request) {
  const Eigen::Matrix4d seed = kin.fk(q);
  const double norm = request.direction.norm();
  auto cfg = travel;
  if (request.speed_m_s) cfg.lift_speed = *request.speed_m_s;
  if (!(norm > 0. && std::isfinite(norm) && std::isfinite(request.distance_m) && cfg.lift_speed > 0. && std::isfinite(cfg.lift_speed)))
    throw std::invalid_argument("lift needs a finite nonzero direction, distance and positive speed");
  const Eigen::Vector3d from = seed.topRightCorner<3, 1>();
  const Eigen::Vector3d to = from + request.distance_m * (request.direction / norm);
  return solve_motion(kin, q, seed, config, [&](RetryGroups& state) {
    const int group = state.id("lift");
    legs::Legs out;
    out.push_back(legs::lift(from, seed.topLeftCorner<3, 3>(), to, cfg, config.dt, group,
                             state.scale(group), 0., !request.speed_m_s));   // the slow first 3 mm: for a pen that leaves the skin
    return out;
  }, false, {});
}

namespace {

MotionLeg descent(const PlannedTouch& path, const TouchConfig& touch, const Eigen::Vector3d& direction,
                  const TouchRequest& request, const RetimeConfig& retime, double dt, int group, double scale) {
  const auto& start = request.start_base_from_tcp;
  const Eigen::Vector3d point = start.topRightCorner<3, 1>();
  const Eigen::Matrix3d rotation = start.topLeftCorner<3, 3>();
  const double slow = request.speed_m_s && *request.speed_m_s != 0. ? *request.speed_m_s : touch.slow_m_s;
  const bool fast = path.fast_m > 1e-6;
  RowMatX3d points(fast ? 3 : 2, 3);
  points.row(0) = point.transpose();
  if (fast) points.row(1) = (point + path.fast_m * direction).transpose();
  points.bottomRows(1) = (point + path.travel_m * direction).transpose();
  Eigen::VectorXd caps(fast ? 2 : 1);
  if (fast) caps[0] = touch.fast_m_s * scale;
  caps[fast ? 1 : 0] = slow;
  auto segment = pen_up_leg_impl(points, rotation, rotation, caps, retime, dt, false, false, 0.);
  auto leg = legs::make(std::move(segment.p), legs::rotations(segment.rot_flat), false, legs::Descend, group);
  const Eigen::Index n = segment.chord.size();
  leg.phase = LegIds::Constant(n, legs::Descend);
  Eigen::Index first = n;
  for (Eigen::Index i = 0; i < n; ++i) {
    if (segment.chord[i] != caps.size() - 1) continue;
    leg.phase[i] = legs::Touch;
    first = std::min(first, i);
  }
  // A prior beyond the travel cap may leave no contact rows at all.
  if (first == n || touch.wiggle_amplitude_m == 0.) return leg;
  if (!(touch.wiggle_hz > 0. && std::isfinite(touch.wiggle_hz)))
    throw std::invalid_argument("expected positive touch wiggle frequency");
  const double fade = .25 / touch.wiggle_hz;
  const double span = (n - 1 - first) * dt;
  const double omega = 2. * std::acos(-1.) * touch.wiggle_hz;
  for (Eigen::Index i = first; i < n; ++i) {
    const double t = (i - first) * dt;
    const double envelope = quintic_scalar(std::clamp(std::min(t, span - t) / fade, 0., 1.));
    leg.p.row(i) += touch.wiggle_amplitude_m * envelope * std::sin(omega * t) * path.lateral.transpose();
  }
  return leg;
}

}  // namespace

PlannedTouch plan_touch(const NativeKinematics& kin, const Eigen::VectorXd& q, const SolveConfig& config,
                        const TravelConfig& travel, const TouchConfig& touch, const TouchRequest& request) {
  const double norm = request.direction.norm();
  if (!(norm > 0. && std::isfinite(norm))) throw std::invalid_argument("expected a finite nonzero touch direction");
  const Eigen::Vector3d d = request.direction / norm;
  PlannedTouch out{};
  out.travel_m = request.max_travel_m != 0. ? request.max_travel_m : touch.max_travel_m;
  if (request.prior_distance_m)
    out.fast_m = std::min(std::max(0., *request.prior_distance_m - touch.slow_above_m), out.travel_m);
  else
    out.travel_m = std::min(out.travel_m, touch.search_m);
  out.lateral = Eigen::Vector3d::UnitX() - d.x() * d;
  if (out.lateral.norm() < .1) out.lateral = Eigen::Vector3d::UnitY() - d.y() * d;
  out.lateral.normalize();
  const auto seed = kin.fk(q);
  const auto& start = request.start_base_from_tcp;
  const auto route = travel_route(start, request.via);
  const bool far = (seed.topRightCorner<3, 1>() - start.topRightCorner<3, 1>()).norm() > kTouchJoinM ||
                   rotation_angle(seed.topLeftCorner<3, 3>(), start.topLeftCorner<3, 3>()) > .001;
  out.plan = solve_motion(kin, q, seed, config, [&](RetryGroups& state) {
    legs::Legs result;
    const int group = state.id("travel");
    const double scale = state.scale(group);
    if (far) transfer(result, seed, start, route, travel, config.dt, group, scale);
    result.push_back(legs::hold(start.topRightCorner<3, 1>(), start.topLeftCorner<3, 3>(),
                                touch.settle_s, config.dt, legs::Settle, group));
    result.push_back(descent(out, touch, d, request, travel.retime, config.dt, group, scale));
    return result;
  }, false, {});
  return out;
}

}  // namespace tatbot_motion

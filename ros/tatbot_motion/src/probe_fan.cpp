#include "tatbot_motion/probe_fan.hpp"
#include "leg_helpers.hpp"

namespace tatbot_motion {
namespace {
using namespace legs;
using Angles = Eigen::Vector2d;
constexpr double kPi = 3.14159265358979323846;

struct Station {
  Point tip, normal;
  Rotation rot;
};

Station tilt(const Station& s, const Angles& angle, double radius, bool roll) {
  const Rotation rocked = s.rot * Eigen::AngleAxisd(angle.y(), Point::UnitY()).toRotationMatrix();
  Point tip = s.tip;
  if (radius > 0. || roll) {
    tip -= radius * s.rot.col(2);
    if (roll) tip -= radius * angle.y() * s.rot.col(0);
    tip += radius * rocked.col(2);
  }
  return {tip, s.normal, rocked * Eigen::AngleAxisd(angle.x(), Point::UnitX()).toRotationMatrix()};
}

void dwell(Legs& legs, const Station& s, double seconds, double dt, int index, int group) {
  auto leg = hold(s.tip, s.rot, seconds, dt, Draw, group);
  leg.pen = true;
  leg.axis = s.normal.transpose();
  leg.arc = Eigen::VectorXd::Constant(leg.p.rows(), index);
  legs.push_back(std::move(leg));
}

int samples(double span, double speed, double dt) {
  const double ticks = span / std::max(1e-3, speed) / dt;
  return planner_ticks(std::max(std::ceil(ticks) + 1., 2.), "probe sweep");
}

void sweep(Legs& legs, const Station& s, const ProbeFan& f, const Angles& a, const Angles& b,
           double dt, int index, int group, bool ellipse = false) {
  const bool roll = f.motion != FanMotion::Sweep;
  const double span = ellipse ? 2. * kPi * b.maxCoeff() : (b - a).cwiseAbs().maxCoeff();
  const int n = samples(span, f.angular_speed, dt);
  const double radius = roll ? f.lens_radius : (a.y() != b.y() ? f.pivot_radius : 0.);
  RowMatX3d p(n, 3);
  RotationRows rot(n, 9);
  for (int i = 0; i < n; ++i) {
    const double u = i + 1 == n ? 1. : i * (1. / (n - 1));
    const double eased = .5 * (1. - std::cos(kPi * u));
    Angles tilt_at = a + (b - a) * eased;
    if (ellipse) {
      const double phi = 2. * kPi * eased;
      tilt_at = a + b.cwiseProduct(Angles(std::sin(phi), std::cos(phi)));
    }
    const auto pose = tilt(s, tilt_at, radius, roll);
    p.row(i) = pose.tip.transpose();
    Eigen::Map<RowRotation>(rot.row(i).data()) = pose.rot;
  }
  auto leg = make(std::move(p), std::move(rot), true, Draw, group);
  leg.axis = s.normal.transpose();
  leg.arc = Eigen::VectorXd::Constant(n, index);
  legs.push_back(std::move(leg));
}

void explore(Legs& legs, const Station& s, const ProbeFan& f, double dt, int index, int group) {
  const double fan = f.fan.mean(), rock = f.rock.mean();
  auto move = [&](const Angles& a, const Angles& b) {
    if ((b - a).cwiseAbs().maxCoeff() > 1e-6) sweep(legs, s, f, a, b, dt, index, group);
  };
  const Angles zero = Angles::Zero(), mid(fan, rock);
  if (f.motion == FanMotion::Sweep) {
    if (std::abs(f.fan[1] - f.fan[0]) > 1e-6) {
      move(zero, {f.fan[0], 0.});
      move({f.fan[0], 0.}, {f.fan[1], 0.});
      move({f.fan[1], 0.}, zero);
    }
    if (std::abs(f.rock[1] - f.rock[0]) > 1e-6) {
      move(zero, {0., f.rock[0]});
      move({0., f.rock[0]}, {0., f.rock[1]});
      move({0., f.rock[1]}, zero);
    }
  } else if (f.motion == FanMotion::Roll) {
    move(mid, {fan, f.rock[0]});
    move({fan, f.rock[0]}, {fan, f.rock[1]});
    move({fan, f.rock[1]}, mid);
    move(mid, {f.fan[0], rock});
    move({f.fan[0], rock}, {f.fan[1], rock});
    move({f.fan[1], rock}, mid);
  } else {
    const Angles half(.5 * (f.fan[1] - f.fan[0]), .5 * (f.rock[1] - f.rock[0]));
    if (half.maxCoeff() <= 1e-6) return;
    sweep(legs, s, f, zero, mid + Angles(0., half.y()), dt, index, group);
    sweep(legs, s, f, mid, half, dt, index, group, true);
    sweep(legs, s, f, mid + Angles(std::sin(2. * kPi) * half.x(), half.y()), zero, dt, index, group);
  }
}

void vertical(Legs& legs, const Station& s, double height, bool up, const ProbeFan& f, double dt, int id,
              bool hop = false) {
  auto cfg = f.travel;
  if (hop || !up) cfg.lift_speed = cfg.descend_speed;
  if (hop) cfg.lift_first = 0.;
  const Point over = s.tip + height * s.normal;
  auto leg = lift(up ? s.tip : over, s.rot, up ? over : s.tip, cfg, dt, id);
  if (!up) leg.phase[0] = Descend;
  leg.axis = s.normal.transpose();
  legs.push_back(std::move(leg));
}

void cross_view(Legs& legs, const Station& s, const ProbeFan& f, double height, double by,
                double dt, RetryGroups& state) {
  const Point over = s.tip + height * s.normal;
  Station across = s;
  Rotation turn;
  turn << 0., -by, 0., by, 0., 0., 0., 0., 1.;
  across.rot = s.rot * turn;
  auto rotate = [&](const Rotation& r0, const Rotation& r1) {
    travel(legs, over, r0, r1, {over}, {f.travel.descend_speed}, {Travel}, f.travel, dt,
           state.id("travel"), 1., 0., false);
    legs.back().axis = s.normal.transpose();
  };
  rotate(s.rot, across.rot);
  vertical(legs, across, height, false, f, dt, state.id("lift"));
  dwell(legs, across, std::max(.6, f.dwell), dt, f.points.rows(), state.id("draw"));
  vertical(legs, across, height, true, f, dt, state.id("lift"));
  rotate(across.rot, s.rot);
}

Legs station_legs(const ProbeFan& f, const Eigen::Matrix4d& seed, double dt, double by,
                  RetryGroups& state, std::size_t& turn_leg) {
  std::vector<Station> stations, center;
  const Angles mid(f.fan.mean(), f.rock.mean());
  const bool leaned = f.motion == FanMotion::Roll && mid.cwiseAbs().maxCoeff() > 1e-6;
  for (Eigen::Index i = 0; i < f.points.rows(); ++i) {
    const Point p = (f.points.row(i) - f.press * f.normals.row(i)).transpose();
    stations.push_back({p, f.normals.row(i).transpose(), Eigen::Map<const RowRotation>(f.rotations.row(i).data())});
    center.push_back(leaned ? tilt(stations.back(), mid, f.lens_radius, true) : stations.back());
  }
  Legs legs;
  const auto& start = center.front();
  approach(legs, seed, start.tip, start.rot, start.normal, f.page, f.travel, dt, f.settle, 0., state);
  for (std::size_t i = 0; i < stations.size(); ++i) {
    const auto& s = center[i];
    if (f.dwell > 0.) dwell(legs, s, f.dwell, dt, i, state.id("draw"));
    explore(legs, stations[i], f, dt, i, state.id("draw"));
    const bool last = i + 1 == stations.size();
    if (last && !f.lift) continue;
    const bool revisit = f.cross && i == stations.size() / 2;
    const double hop = last ? f.travel.standoff : (revisit ? std::max(f.travel.standoff, f.hop) : f.hop);
    const double height = f.press + hop;
    vertical(legs, s, height, true, f, dt, state.id("lift"), !last);
    if (revisit) {
      turn_leg = legs.size();
      cross_view(legs, s, f, height, by, dt, state);
    }
    if (last) continue;
    const auto& next = center[i + 1];
    const Point up = s.tip + height * s.normal;
    const Point over = next.tip + height * next.normal;
    auto path = clear_path(up, over, f.page, hop);
    path.push_back(over);
    const auto first = legs.size();
    travel(legs, up, s.rot, next.rot, path, std::vector<double>(path.size(), f.travel.travel_speed),
           std::vector<int>(path.size(), Travel), f.travel, dt, state.id("travel"), 1., 0., false);
    for (auto k = first; k < legs.size(); ++k) legs[k].axis = next.normal.transpose();
    vertical(legs, next, height, false, f, dt, state.id("lift"), true);
  }
  return legs;
}

// Give each original interval its slowest neighbouring pace, then invert the
// accumulated time map. Group addresses remain on the unstretched leg.
Eigen::VectorXd positions(int n, const Eigen::VectorXd& pace) {
  const int bins = pace.size();
  if (pace.minCoeff() >= 1.) return Eigen::VectorXd::LinSpaced(n, 0., n - 1.);
  Eigen::VectorXd centers(bins), slow(bins), time(n);
  for (int i = 0; i < bins; ++i) {
    centers[i] = (i + .5) * n / bins;
    slow[i] = std::min({pace[std::max(0, i - 1)], pace[i], pace[std::min(i + 1, bins - 1)]});
  }
  time[0] = 0.;
  int right = 0;
  for (int i = 1; i < n; ++i) {
    const double x = i - .5;
    while (right < bins && centers[right] < x) ++right;
    double rate = slow[std::min(right, bins - 1)];
    if (right > 0 && right < bins && x != centers[right]) {
      rate = slow[right - 1] + (slow[right] - slow[right - 1]) / (centers[right] - centers[right - 1]) *
                                  (x - centers[right - 1]);
    }
    time[i] = time[i - 1] + 1. / rate;
  }
  const double end = time[n - 1];
  const int count = planner_ticks(std::ceil(end) + 1., "paced leg");
  Eigen::VectorXd rows(count);
  rows[0] = 0.;
  rows[count - 1] = n - 1;
  right = 1;
  for (Eigen::Index i = 1; i + 1 < count; ++i) {
    const double t = i * (end / (count - 1));
    while (right + 1 < n && time[right] < t) ++right;
    rows[i] = time[right] == t ? right : right - 1 + (1. / (time[right] - time[right - 1])) * (t - time[right - 1]);
  }
  return rows;
}

MotionLeg paced(const MotionLeg& leg, int index, double dt, double bin_s, RetryGroups& state) {
  const int n = leg.p.rows();
  const int bins = planner_ticks(std::max(n * dt / bin_s, 1.), "pace bins");
  const auto prefix = state.groups.at(leg.group[0]).name + "." + std::to_string(index) + ".";
  LegIds groups(bins);
  Eigen::VectorXd pace(bins);
  for (int k = 0; k < bins; ++k) {
    groups[k] = state.id(prefix + std::to_string(k));
    pace[k] = state.scale(groups[k]);
  }
  const auto rows = positions(n, pace);
  const auto count = rows.size();
  MotionLeg out{RowMatX3d(count, 3), RotationRows(count, 9), leg.pen, LegIds(count), LegIds(count),
                std::nullopt, leg.axis};
  if (leg.arc) out.arc.emplace(count);
  for (Eigen::Index i = 0; i < count; ++i) {
    const int low = std::min(static_cast<int>(rows[i]), std::max(n - 2, 0));
    const int high = std::min(low + 1, n - 1);
    const double part = rows[i] - low;
    out.p.row(i) = (1. - part) * leg.p.row(low) + part * leg.p.row(high);
    const Eigen::Map<const RowRotation> r0(leg.rot.row(low).data()), r1(leg.rot.row(high).data());
    Eigen::Map<RowRotation>(out.rot.row(i).data()) =
        Eigen::Quaterniond(r0).slerp(part, Eigen::Quaterniond(r1)).toRotationMatrix();
    const int near = std::min(static_cast<int>(std::nearbyint(rows[i])), n - 1);
    out.phase[i] = leg.phase[leg.phase.size() == 1 ? 0 : near];
    if (out.arc) (*out.arc)[i] = (*leg.arc)[near];
    out.group[i] = groups[std::min(static_cast<int>(rows[i] / n * bins), bins - 1)];
  }
  return out;
}

}  // namespace

FanResult solve_fan(const NativeKinematics& kin, const Eigen::VectorXd& q, const Eigen::Matrix4d& seed,
                    const SolveConfig& config, const ProbeFan& fan) {
  if (!fan.points.rows() || fan.points.rows() != fan.normals.rows() || fan.points.rows() != fan.rotations.rows())
    throw std::invalid_argument("expected positions, normals and rotations for each probe station");
  if (!(fan.bin_duration > 0. && config.dt > 0. && std::isfinite(config.dt) && std::isfinite(fan.bin_duration)))
    throw std::invalid_argument("expected positive probe periods");
  if (!fan.fan.allFinite() || !fan.rock.allFinite() || !std::isfinite(fan.dwell) ||
      !std::isfinite(fan.angular_speed) || !fan.points.allFinite() || !fan.normals.allFinite() ||
      !fan.rotations.allFinite()) throw std::invalid_argument("expected finite probe inputs");
  FanResult result;
  Eigen::Index turn_row = 0;
  bool first = true;
  auto attempt = [&](double by) {
    RetryGroups unpaced;
    std::size_t turn_leg = 0;
    const auto legs = station_legs(fan, seed, config.dt, by, unpaced, turn_leg);
    return solve_motion(kin, q, seed, config, [&](RetryGroups& state) {
      if (state.groups.empty()) state = unpaced;
      Legs out;
      turn_row = 1;
      result.final_contact = 0;
      for (std::size_t i = 0; i < legs.size(); ++i) {
        out.push_back(paced(legs[i], i, config.dt, fan.bin_duration, state));
        if (out.back().pen) result.final_contact += out.back().p.rows();
        if (i < turn_leg) turn_row += out.back().p.rows();
      }
      if (first) result.initial_contact = result.final_contact;
      first = false;
      return out;
    }, false, {});
  };
  result.plan = attempt(fan.cross_by);
  const auto& failure = result.plan.refusal;
  if (fan.cross && failure && failure->kind == SolveFailure::JointLimit && failure->sample >= turn_row) {
    auto opposite = attempt(-fan.cross_by);
    if (!opposite.refusal || opposite.refusal->kind != SolveFailure::JointLimit) result.plan = std::move(opposite);
  }
  return result;
}

}  // namespace tatbot_motion

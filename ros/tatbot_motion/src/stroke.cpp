#include "leg_helpers.hpp"

namespace tatbot_motion {

std::pair<Eigen::Vector3d, double> MotionPage::normal_and_gap(const Eigen::Vector3d& point) const {
  const Eigen::Vector3d up = base.block<3, 1>(0, 2);
  const Eigen::Vector3d local = (inverse * point.homogeneous()).head<3>();
  if (!curved || !(extent[0] <= local.x() && local.x() <= extent[2] &&
                   extent[1] <= local.y() && local.y() <= extent[3])) {
    return {up, local.z()};
  }
  const auto feet = surface_feet_impl(extent, coeffs, false, local.transpose());
  return {base.topLeftCorner<3, 3>() * feet.normals.row(0).transpose(), feet.gaps[0]};
}

namespace legs {

RotationRows rotations(const std::vector<double>& data) {
  return Eigen::Map<const RotationRows>(data.data(), data.size() / 9, 9);
}

MotionLeg make(RowMatX3d p, RotationRows rot, bool pen, int phase, int group) {
  return {std::move(p), std::move(rot), pen, LegIds::Constant(1, phase), LegIds::Constant(1, group),
          std::nullopt, std::nullopt};
}

MotionLeg hold(const Point& p, const Rotation& r, double duration, double dt, int phase, int group) {
  const double ticks = std::nearbyint(duration / dt);
  const int n = planner_ticks(std::max(ticks, 1.), "hold");
  const RowRotation row = r;
  return make(p.transpose().replicate(n, 1), Eigen::Map<const Eigen::RowVector<double, 9>>(row.data()).replicate(n, 1),
              false, phase, group);
}

MotionLeg line(const Point& from, const Point& to, const Rotation& r0, const Rotation& r1, double speed,
               double omega, double dt, int phase, int group) {
  auto ticks = [dt](double distance, double cap) {
    return std::max(1., std::ceil(std::max(kMinSegmentS, kQuinticPeak * distance / cap) / dt));
  };
  double count = ticks((to - from).norm(), speed);
  if (omega > 0.) count = std::max(count, ticks(rotation_angle(r0, r1), omega));
  const int n = planner_ticks(count, "line segment");
  Eigen::VectorXd blend(n);
  RowMatX3d p(n, 3);
  for (int i = 0; i < n; ++i) {
    blend[i] = quintic_scalar((i + 1.) / n);
    p.row(i) = (from + blend[i] * (to - from)).transpose();
  }
  return make(std::move(p), rotations(rotation_slerp_flat(r0, r1, blend)), false, phase, group);
}

MotionLeg lift(const Point& from, const Rotation& rot, const Point& to, const TravelConfig& travel,
               double dt, int group, double scale, double clearance, bool gentle) {
  auto retime = travel.retime;
  retime.final_m = std::max(0., travel.lift_first - clearance);
  retime.pen_up_accel_m_s2 *= scale;
  RowMatX3d points(2, 3);
  points << from.transpose(), to.transpose();
  auto out = pen_up_leg_impl(points, rot, rot, Eigen::VectorXd::Constant(1, travel.lift_speed * scale),
                             retime, dt, gentle && retime.final_m > 0., false, 0.);
  return make(std::move(out.p), rotations(out.rot_flat), false, Lift, group);
}

void travel(Legs& legs, const Point& from, const Rotation& r0, const Rotation& r1,
            const std::vector<Point>& points, std::vector<double> caps, const std::vector<int>& phases,
            const TravelConfig& cfg, double dt, int group, double scale, double clearance, bool gentle) {
  auto retime = cfg.retime;
  retime.final_m = std::max(0., retime.final_m - clearance);
  retime.pen_up_accel_m_s2 *= scale;
  retime.angular_accel_rad_s2 *= scale;
  for (double& cap : caps) cap *= scale;
  const double omega = cfg.omega * scale;
  const bool turn = (points.front() - from).norm() <= 1e-9 && rotation_angle(r0, r1) > 1e-9;
  if (turn) legs.push_back(line(from, from, r0, r1, caps.front(), omega, dt, phases.front(), group));
  RowMatX3d poly(points.size() + 1, 3);
  poly.row(0) = from.transpose();
  bool moving = false;
  for (std::size_t i = 0; i < points.size(); ++i) {
    poly.row(i + 1) = points[i].transpose();
    moving |= (poly.row(i + 1) - poly.row(i)).norm() > 1e-9;
  }
  if (!moving) {
    if (!turn) legs.push_back(hold(from, r1, .1, dt, phases.front(), group));
    return;
  }
  auto out = pen_up_leg_impl(poly, turn ? r1 : r0, r1, Eigen::Map<Eigen::VectorXd>(caps.data(), caps.size()),
                             retime, dt, false, gentle && retime.final_m > 0., omega);
  auto leg = make(std::move(out.p), rotations(out.rot_flat), false, Travel, group);
  leg.phase.resize(out.chord.size());
  for (Eigen::Index i = 0; i < out.chord.size(); ++i) leg.phase[i] = phases.at(out.chord[i]);
  legs.push_back(std::move(leg));
}

bool clear(Point& p, const MotionPage& page, double height) {
  if (!page.curved) return false;
  const auto [normal, gap] = page.normal_and_gap(p);
  if (!(gap < height)) return false;
  p += (height - gap) * normal;
  return true;
}

std::vector<Point> clear_path(const Point& from, const Point& to, const MotionPage& page, double height) {
  if (!page.curved) return {to};
  const int steps = planner_ticks(std::max(std::floor((to - from).norm() / .005), 1.), "surface clearance");
  std::vector<Point> points;
  bool lifted = false;
  for (int i = 1; i < steps; ++i) {
    points.emplace_back(from + (double(i) / steps) * (to - from));
    lifted |= clear(points.back(), page, height);
  }
  if (!lifted) return {to};
  points.push_back(to);
  return points;
}

Point liftoff(Legs& legs, const Eigen::Matrix4d& seed, const MotionPage& page, const TravelConfig& cfg,
              double dt, RetryGroups& state) {
  Point from = seed.topRightCorner<3, 1>();
  const Rotation r0 = seed.topLeftCorner<3, 3>();
  auto [up, gap] = page.normal_and_gap(from);
  if (!std::isfinite(gap) || !up.allFinite() || !(up.norm() > .5)) {
    gap = 0.;
    up = page.base.block<3, 1>(0, 2);
  }
  if (gap < cfg.standoff - .001) {
    const int id = state.id("lift");
    legs.push_back(lift(from, r0, from + (cfg.standoff - gap) * up, cfg, dt, id, state.scale(id)));
    if (page.curved) legs.back().axis = up.transpose();
    from = legs.back().p.bottomRows(1).transpose();
  }
  return from;
}

void approach(Legs& legs, const Eigen::Matrix4d& seed, const Point& start, const Rotation& rot, const Point& normal,
              const MotionPage& page, const TravelConfig& cfg, double dt, double settle, double clearance,
              RetryGroups& state) {
  const Point from = liftoff(legs, seed, page, cfg, dt, state);
  const Rotation r0 = seed.topLeftCorner<3, 3>();
  const double stand = std::max(0., cfg.standoff - clearance);
  const double final = std::min(stand, std::max(0., cfg.retime.final_m - clearance));
  auto path = clear_path(from, start + stand * normal, page, cfg.standoff);
  const Point target = final > 1e-9 ? Point(start + final * normal) : start;
  const auto corner = blend_approach_corner(path.size() > 1 ? path[path.size()-2] : from, path.back(), target, normal);
  std::vector<int> phases(path.size(), Travel);
  std::vector<double> caps(path.size(), cfg.travel_speed);
  if (corner) {
    path.back() = corner->entry;
    for (Eigen::Index i = 0; i < corner->arc.rows(); ++i) {
      path.push_back(corner->arc.row(i).transpose());
      clear(path.back(), page, final > 1e-9 ? cfg.retime.final_m : clearance);
    }
  }
  if (!corner || corner->append_final) path.push_back(target);
  caps.resize(path.size(), cfg.descend_speed);
  if (final > 1e-9) {
    path.push_back(start);
    caps.push_back(cfg.final_speed);
  }
  phases.resize(path.size(), Descend);
  const int id = state.id("travel");
  travel(legs, from, r0, rot, path, caps, phases, cfg, dt, id, state.scale(id), clearance, final > 0.);
  legs.push_back(hold(start, rot, settle, dt, Settle, id));
  for (auto& leg : legs) if (!leg.axis) leg.axis = normal.transpose();
}

}  // namespace legs

namespace {
using namespace legs;

RotationRows orient(const Rotation& r, const RowMatX3d& axes) {
  RotationRows rows = rotations(align_rotations_flat(r.col(2), -axes));
  for (Eigen::Index i = 0; i < rows.rows(); ++i) {
    Eigen::Map<RowRotation> turn(rows.row(i).data());
    turn = turn * r;
  }
  return rows;
}

void draw(Legs& legs, const StrokeInput& s, const SolveConfig& cfg, double scale, int id) {
  const double cruise = s.cruise * scale;
  const double length = polyline_length(s.poly);
  const bool flying = s.fly_start || s.fly_end;
  if (!flying && length <= 1e-6) {
    auto dot = hold(s.poly.row(0), s.pen_rotation, 2. * s.min_ease, cfg.dt, Draw, id);
    dot.pen = true;
    dot.arc = Eigen::VectorXd::Constant(dot.p.rows(), s.start_arc);
    dot.axis = s.normals.topRows(1);
    legs.push_back(std::move(dot));
    return;
  }
  const double ease = std::max(s.min_ease, std::min(s.ease, s.short_fraction * length / cruise));
  auto retime = s.travel.retime;
  Eigen::VectorXd at;
  RowMatX3d p;
  FlyingLawResult flight;
  if (flying) {
    flight = flying_law_impl(s.poly, cruise, cfg.dt, retime, ease, s.fly, s.fly_start, s.fly_end);
    at = (flight.s.array() - flight.s0).max(0.).min(length);
    p = resample_polyline_by_arclength(flight.path, flight.s).first;
  } else {
    RotationRows vertices;
    if (s.axes) {
      vertices = orient(s.pen_rotation, *s.axes);
      retime.angular_accel_rad_s2 = std::min(.5, retime.angular_accel_rad_s2);
    }
    at = corner_time_law_impl(s.poly, cruise, ease, cfg.dt, retime, std::numeric_limits<double>::quiet_NaN(),
                              vertices.data(), vertices.rows(), cfg.down_speed * scale).s;
    p = resample_polyline_by_arclength(s.poly, at).first;
  }
  RowMatX3d normals;
  if (s.axes) normals = directions_along(s.poly, s.normals, at);
  else normals = s.normals.topRows(1).replicate(at.size(), 1);
  if (flying) p.array() += normals.array().colwise() * flight.lift.array();
  RotationRows rot;
  if (s.axes) rot = orient(s.pen_rotation, directions_along(s.poly, *s.axes, at));
  else {
    const RowRotation row = s.pen_rotation;
    rot = Eigen::Map<const Eigen::RowVector<double, 9>>(row.data()).replicate(at.size(), 1);
  }
  Eigen::Index first = 0, last = at.size();
  if (flying) {
    while (first < last && flight.s[first] < flight.s0 - 1e-9) ++first;
    while (last > first && flight.s[last - 1] > flight.s0 + length + 1e-9) --last;
  }
  auto append = [&](Eigen::Index begin, Eigen::Index end, int phase) {
    if (begin == end) return;
    const auto n = end - begin;
    auto leg = make(p.middleRows(begin, n), rot.middleRows(begin, n), phase == Draw, phase, id);
    if (leg.pen) leg.arc = at.segment(begin, n).array() + s.start_arc;
    leg.axis = normals.middleRows(begin, n);
    legs.push_back(std::move(leg));
  };
  append(0, first, Descend);
  append(first, last, Draw);
  append(last, at.size(), Lift);
}

Legs stroke_legs(const StrokeInput& s, const Eigen::Matrix4d& seed, const SolveConfig& cfg, RetryGroups& state) {
  Legs legs;
  const int draw_id = state.id("draw");
  const double scale = state.scale(draw_id);
  const Point start = s.poly.row(0), n0 = s.normals.row(0), n1 = s.normals.bottomRows(1).transpose();
  const Point tip = seed.topRightCorner<3, 1>();
  const Rotation r0 = seed.topLeftCorner<3, 3>();
  const double clearance = s.fly_start ? s.fly.height_m() : 0.;
  Point down = start;
  if (s.fly_start) down += -s.fly.run_m(s.cruise * scale) * end_tangent(s.poly, true) + clearance * n0;
  if (s.hop && s.fly_start) {
    const Point from = s.page.curved ? s.page.normal_and_gap(tip).first : n0;
    const double rise = std::max(.006, (s.travel.standoff - clearance) / .75);
    const auto via = hop_via_impl(tip, from, down, n0, rise, .004);
    std::vector<Point> path;
    for (Eigen::Index i = 0; i < via.rows(); ++i) {
      path.emplace_back(via.row(i).transpose());
      clear(path.back(), s.page, s.travel.standoff);
    }
    path.push_back(down);
    const int id = state.id("travel");
    travel(legs, tip, r0, s.pen_rotation, path, std::vector<double>(path.size(), s.travel.travel_speed),
           std::vector<int>(path.size(), Travel), s.travel, cfg.dt, id, state.scale(id), clearance, false);
  } else {
    approach(legs, seed, down, s.pen_rotation, n0, s.page, s.travel, cfg.dt, s.settle, clearance, state);
  }
  for (auto& leg : legs) if (!leg.axis) leg.axis = n0.transpose();
  draw(legs, s, cfg, scale, draw_id);
  const Point end = legs.back().p.bottomRows(1).transpose();
  const Rotation rot = Eigen::Map<const RowRotation>(legs.back().rot.bottomRows(1).data());
  const double height = s.fly_end ? s.fly.height_m() : 0.;
  const int id = state.id("lift");
  legs.push_back(lift(end, rot, end + (s.travel.standoff - height) * n1, s.travel, cfg.dt, id, state.scale(id), height));
  legs.back().axis = n1.transpose();
  return legs;
}
}  // namespace

StrokeResult solve_stroke(const NativeKinematics& kin, const Eigen::VectorXd& q, const Eigen::Matrix4d& seed,
                          const SolveConfig& config, StrokeInput stroke, bool free_yaw_fallback,
                          const ControlCheck& check) {
  if (!stroke.poly.rows() || (stroke.axes && stroke.axes->rows() != stroke.poly.rows()) ||
      stroke.normals.rows() != (stroke.axes ? stroke.poly.rows() : 1))
    throw std::invalid_argument("stroke needs a position, normal and pen axis for each vertex");
  StrokeResult result;
  const auto build = [&](RetryGroups& state) { return stroke_legs(stroke, seed, config, state); };
  if (stroke.fly_start || stroke.fly_end) {
    result.plan = solve_motion(kin, q, seed, config, build, false, check);
    if (result.plan.ok()) return result;
    result.refused_flight = std::move(result.plan.refusal);
    stroke.fly_start = stroke.fly_end = false;
  }
  result.plan = solve_motion(kin, q, seed, config, build, false, {});
  if (!result.plan.ok() && free_yaw_fallback) {
    result.plan = solve_motion(kin, q, seed, config, build, true, {});
  }
  return result;
}

}  // namespace tatbot_motion

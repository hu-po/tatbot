#include "tatbot_motion/stroke_planner.hpp"
#include "tatbot_motion/clik_native.hpp"
#include "leg_helpers.hpp"

namespace tatbot_motion {
namespace {

Eigen::Matrix3d reference_rotation(const StrokeRequest& request, const Eigen::Matrix4d& seed) {
  if (!request.heading) return seed.topLeftCorner<3, 3>();
  const double c = std::cos(*request.heading), s = std::sin(*request.heading);
  Eigen::Matrix3d heading;
  heading << c, s, 0., s, -c, 0., 0., 0., -1.;
  return request.base_from_page.topLeftCorner<3, 3>() * heading;
}

MotionPage projection(const StrokeRequest& r) {
  MotionPage page{};
  page.curved = r.surface && !r.surface->field.coeffs.isZero(0.);   // a flat field is a plane
  page.base = page.curved ? r.surface->base : r.base_from_page;
  page.inverse = Eigen::Isometry3d(page.base).inverse().matrix();
  if (page.curved) {
    page.extent = r.surface->field.extent;
    page.coeffs = r.surface->field.coeffs;
  }
  return page;
}

// Interlock: a plan that goes deeper under the page than the request allows loses its knots. Its lowest height.
std::optional<double> bound_depth(SolveResult& plan, const StrokeRequest& r, const MotionPage& page) {
  if (!plan.ok() || !r.max_depth) return std::nullopt;
  try {
    return page.curved ? check_depth_bound_surface(plan.knots.tip, r.base_from_page, page.extent, page.coeffs, *r.max_depth)
                       : check_depth_bound_plane(plan.knots.tip, r.base_from_page, *r.max_depth);
  } catch (const DepthBoundError& error) {
    plan.reject_depth(error);
    return error.min_height_m;
  }
}

}  // namespace

SolveResult plan_hover(const NativeKinematics& kin, const Eigen::VectorXd& q, const SolveConfig& cfg,
                       const TravelConfig& travel, const StrokeRequest& r) {
  const auto seed = kin.fk(q);
  const auto page = projection(r);
  const auto g = prepare_stroke(r.design, page.base, reference_rotation(r, seed), page.curved ? &r.surface->field : nullptr);
  const Eigen::Vector3d up = g.normals.row(0).transpose();
  const Eigen::Vector3d target = g.poly.row(0).transpose() + travel.standoff * up;
  const auto build = [&](RetryGroups& state) {
    legs::Legs out;
    const auto from = legs::liftoff(out, seed, page, travel, cfg.dt, state);
    const auto path = legs::clear_path(from, target, page, travel.standoff);
    const auto first = out.size();
    const int group = state.id("travel");
    legs::travel(out, from, seed.topLeftCorner<3, 3>(), g.rotation, path,
                 std::vector<double>(path.size(), travel.travel_speed), std::vector<int>(path.size(), legs::Travel),
                 travel, cfg.dt, group, state.scale(group), 0., false);
    // The initial lift follows its own normal. Travel follows the stroke's first normal.
    if (page.curved)
      for (auto i = first; i < out.size(); ++i) out[i].axis = up.transpose();
    return out;
  };
  auto plan = solve_motion(kin, q, seed, cfg, build, false, {});
  if (!plan.ok() && r.free_yaw_fallback) plan = solve_motion(kin, q, seed, cfg, build, true, {});
  return plan;
}

PlannedStroke plan_stroke(const NativeKinematics& kin, const Eigen::VectorXd& q, const SolveConfig& cfg,
                          const StrokePolicy& policy, const StrokeRequest& r, const ControlCheck& check) {
  const auto seed = kin.fk(q);
  const auto page = projection(r);
  auto g = prepare_stroke(r.design, page.base, reference_rotation(r, seed), page.curved ? &r.surface->field : nullptr);
  const double from = r.design.from_arc_m;
  const double cruise = std::min(r.speed, policy.max_speed);
  PlannedStroke out;
  out.length = polyline_length(g.poly);
  if (policy.fly)
    out.ends = stroke_ends(*policy.fly, out.length, g.xy, g.lift, r.clear, cruise, from <= 0., true);
  StrokeInput stroke{page, policy.travel, std::move(g.poly), std::move(g.normals), std::move(g.axes),
                     g.rotation, cruise, g.start_arc, r.settle, policy.min_ease, policy.ease, policy.short_fraction,
                     policy.fly.value_or(FlyConfig{}), out.ends && out.ends->start, out.ends && out.ends->end,
                     r.hop_from_fly};
  out.solved = solve_stroke(kin, q, seed, cfg, std::move(stroke), r.free_yaw_fallback, check);
  if (out.ends) out.solved.resolve_ends(*out.ends);
  auto& plan = out.solved.plan;
  out.min_height = bound_depth(plan, r, page);
  if (!plan.ok()) return out;
  if (g.lifted) {
    auto [finish, arc] = stroke_progress(std::move(plan.arc), *g.lifted, g.page, policy.resume_reapproach);
    out.finish_knot = finish;
    plan.arc = std::move(arc);
  }
  return out;
}

PlannedDots plan_dots(const NativeKinematics& kin, const Eigen::VectorXd& q, const SolveConfig& cfg, const TravelConfig& travel,
                      const StrokeRequest& r, const RowMatX2d& dots_m, double dwell_s, double hop_m) {
  if (!dots_m.rows() || !dots_m.allFinite() || !(dwell_s > 0.) || !(hop_m > 0.)) throw std::invalid_argument("expected finite dots, a dwell and a hop");
  const auto seed = kin.fk(q);
  const auto page = projection(r);
  const Eigen::Matrix3d reference = reference_rotation(r, seed);
  struct Dot { Eigen::Vector3d in, up; Eigen::Matrix3d rot; };
  std::vector<Dot> dots;
  for (Eigen::Index i = 0; i < dots_m.rows(); ++i) {   // each one stands on the page as a stroke that starts there would
    StrokeDesign at;
    at.uv = dots_m.row(i).replicate(2, 1);
    at.uv(1, 0) += 1e-4;
    at.height_m = r.design.height_m, at.lean_deg = r.design.lean_deg;
    const auto g = prepare_stroke(at, page.base, reference, page.curved ? &r.surface->field : nullptr);
    dots.push_back({g.poly.row(0).transpose(), g.normals.row(0).transpose(), g.rotation});
  }
  auto quick = travel;                                 // in and out: no careful first millimetres, the machine runs
  quick.lift_speed = travel.descend_speed;
  const auto build = [&](RetryGroups& state) {
    legs::Legs out;
    const auto& first = dots.front();
    legs::approach(out, seed, first.in, first.rot, first.up, page, travel, cfg.dt, r.settle, 0., state);
    const int draw = state.id("draw"), lift = state.id("lift"), hop = state.id("travel");
    const auto vertical = [&](const Eigen::Vector3d& from, const Eigen::Vector3d& to, const Dot& dot, int phase) {
      out.push_back(legs::lift(from, dot.rot, to, quick, cfg.dt, lift, state.scale(lift), 0., false));
      out.back().phase[0] = phase, out.back().axis = dot.up.transpose();
    };
    for (std::size_t i = 0; i < dots.size(); ++i) {
      const auto& dot = dots[i];
      auto dwell = legs::hold(dot.in, dot.rot, dwell_s, cfg.dt, legs::Draw, draw);
      dwell.pen = true, dwell.axis = dot.up.transpose(), dwell.arc = Eigen::VectorXd::Constant(dwell.p.rows(), double(i));
      out.push_back(std::move(dwell));
      if (i + 1 == dots.size()) break;
      const auto& next = dots[i + 1];
      const Eigen::Vector3d over = dot.in + hop_m * dot.up, above = next.in + hop_m * next.up;
      vertical(dot.in, over, dot, legs::Lift);         // no turn while the needle is in
      const auto path = legs::clear_path(over, above, page, hop_m);
      const auto from = out.size();
      legs::travel(out, over, dot.rot, next.rot, path, std::vector<double>(path.size(), travel.travel_speed),
                   std::vector<int>(path.size(), legs::Travel), travel, cfg.dt, hop, state.scale(hop), 0., false);
      for (auto k = from; k < out.size(); ++k) out[k].axis = next.up.transpose();
      vertical(above, next.in, next, legs::Descend);
    }
    const auto& last = dots.back();
    out.push_back(legs::lift(last.in, last.rot, last.in + travel.standoff * last.up, travel, cfg.dt, lift, state.scale(lift)));
    out.back().axis = last.up.transpose();
    return out;
  };
  PlannedDots result{solve_motion(kin, q, seed, cfg, build, false, {}), {}};
  if (!result.plan.ok() && r.free_yaw_fallback) result.plan = solve_motion(kin, q, seed, cfg, build, true, {});
  result.min_height = bound_depth(result.plan, r, page);
  return result;
}

}  // namespace tatbot_motion

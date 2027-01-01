#include "tatbot_motion/dispatch.hpp"
#include "leg_helpers.hpp"
#include "tatbot_motion/pen_up.hpp"


namespace tatbot_motion {
namespace {

void controller_clock(SolveResult& plan, double rate_hz, std::optional<Eigen::Index>* finish) {
  // solve_motion has already checked the control ticks and produced motion-rate
  // knots. Any rate change must follow the depth check and design arc mapping.
  if (!plan.ok() || (plan.knot_rate_hz == rate_hz && plan.times[0] == 0.)) return;
  auto sampled = resample_trajectory(plan.times, rate_hz, plan.knots.q, plan.knots.qd, plan.knots.tip,
                                     plan.arc, plan.phase, plan.knots.axis, plan.knots.dq_dh,
                                     finish ? *finish : std::nullopt);
  plan.times = std::move(sampled.times);
  plan.arc = std::move(sampled.arc);
  plan.phase = std::move(sampled.phase);
  plan.knots = std::move(sampled.knots);
  plan.knot_rate_hz = rate_hz;
  if (finish) *finish = sampled.finish_knot;
}

}  // namespace

void to_controller_knots(PlannedStroke& stroke, double rate_hz) {
  controller_clock(stroke.solved.plan, rate_hz, &stroke.finish_knot);
}

void to_controller_knots(SolveResult& plan, double rate_hz) {
  controller_clock(plan, rate_hz, nullptr);
}

std::optional<double> guard_arm_time_s(const Eigen::VectorXd& times, const LegIds& phase) {
  if (times.size() != phase.size()) throw std::invalid_argument("expected one phase per knot");
  for (Eigen::Index i = 0; i < phase.size(); ++i)
    if (phase[i] == legs::Touch) return times[i];
  return std::nullopt;
}

}  // namespace tatbot_motion

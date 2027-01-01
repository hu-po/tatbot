#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <stdexcept>

#include "tatbot_motion/clik_solver.hpp"
#include "tatbot_motion/dip_native.hpp"
#include "tatbot_motion/motion_config.hpp"
#include "tatbot_motion/pen_up.hpp"
#include "tatbot_motion/plan_native.hpp"
#include "tatbot_motion/stroke_inputs.hpp"
#include "tatbot_motion/timelaw_native.hpp"

using namespace tatbot_motion;

TEST(ClikTest, NonfiniteTickTakesPrecedenceOverEarlierGuardCrossing) {
  ClikTrackOutput out;
  Eigen::VectorXd q = Eigen::VectorXd::Constant(6, .5);
  q[0] = 1.1;
  q[5] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(out.accept(q, Eigen::VectorXd::Zero(6), Eigen::VectorXd::Ones(6), 12));
  EXPECT_EQ(out.status, 1);
  EXPECT_EQ(out.error_joint, 5);
  EXPECT_EQ(out.error_sample, 12);
}

TEST(StrokeInputs, BuildsResumedCorrectedStrokeAndHoverFromShippedProfile) {
  auto m = MotionConfig::load_file(TATBOT_MOTION_CONFIG);
  ASSERT_TRUE(m.planner);
  m.pen_mode = "ride";
  m.corners_blend_radius_m = .001;
  StrokeOperation op;
  op.points_m.resize(5, 2);
  op.points_m << -.01, -.01, -.005, .005, 0., 0., .005, -.005, .01, .01;
  op.generation_width_m = .0006;
  op.deposition = Eigen::VectorXd::LinSpaced(5, 0., 1.);
  StrokeOptions options;
  PenTool tool;
  tool.stroke_m = .004;
  tool.tube_end = true;
  tool.measured_reach = true;
  tool.needle_reach_mm = 2.;
  tool.fade_lift_mm = .7;
  options.pen = pen_down(m, tool);
  options.design_points_m = op.points_m * 1.05;
  options.lean_deg = 6.;
  options.smooth_m = .002;
  options.speed_m_s = .0035;
  options.clear_m = Eigen::VectorXd::Constant(1, .07);
  options.from_arc_m = .006;
  options.free_yaw_fallback = true;
  auto inputs = build_stroke_inputs(m, op, options);
  auto& request = inputs.request;
  const auto& design = request.design;
  EXPECT_DOUBLE_EQ(inputs.config.dt, 1. / m.control_rate_hz);
  EXPECT_DOUBLE_EQ(inputs.config.max_tip, m.planner->max_model_error);
  EXPECT_DOUBLE_EQ(inputs.policy.travel.retime.window_s, kFeedforwardWindowTicks * inputs.config.dt);
  EXPECT_DOUBLE_EQ(inputs.policy.resume_reapproach, m.planner->resume_reapproach_m);
  EXPECT_EQ(inputs.policy.fly.has_value(), m.draw_ends == "fly");
  EXPECT_EQ(request.max_depth, m.max_depth_below_surface_m);
  ASSERT_TRUE(request.clear);
  EXPECT_TRUE(request.clear->isApprox(Eigen::Vector2d(.07, .07)));
  EXPECT_TRUE(request.free_yaw_fallback);
  EXPECT_DOUBLE_EQ(design.height_m, .0005);
  EXPECT_DOUBLE_EQ(design.fade_m, .0007);
  EXPECT_DOUBLE_EQ(design.blend_m, .0003);
  EXPECT_DOUBLE_EQ(design.from_arc_m, .006);
  EXPECT_DOUBLE_EQ(design.lean_deg, 6.);
  EXPECT_DOUBLE_EQ(design.smooth_m, .002);
  ASSERT_TRUE(design.original);
  EXPECT_TRUE(design.original->isApprox(op.points_m * 1.05));
  EXPECT_TRUE(design.uv.isApprox(op.points_m));
  m.draw_ends = "stop";
  options.max_depth_m = 0.;
  options.clear_m.reset();
  inputs = build_stroke_inputs(m, op, options);
  EXPECT_FALSE(inputs.policy.fly || inputs.request.clear);
  EXPECT_EQ(inputs.request.max_depth, 0.);
}

TEST(DepthBoundInterlockTest, AcceptsWithinLimitAndRefusesDeeper) {
  Eigen::Matrix4d page = Eigen::Matrix4d::Identity();
  page(2, 3) = 0.150;
  RowMatX3d ok_tip(2, 3);
  ok_tip << 0.0, 0.0, 0.151,
            0.0, 0.0, 0.146;  // 4 mm below surface, within 5 mm limit
  EXPECT_NEAR(check_depth_bound_plane(ok_tip, page, 0.005), -0.004, 1e-12);

  RowMatX3d bad_tip(2, 3);
  bad_tip << 0.0, 0.0, 0.151,
             0.0, 0.0, 0.144;  // 6 mm below surface, exceeds 5 mm limit
  EXPECT_THROW(check_depth_bound_plane(bad_tip, page, 0.005), DepthBoundError);
}

TEST(DepthBoundInterlockTest, RejectsEmptyPathWithoutPythonWrapper) {
  const Eigen::Matrix4d page = Eigen::Matrix4d::Identity();
  const RowMatX3d empty(0, 3);
  const std::array<double, 4> extent{-.01, -.01, .01, .01};
  const RowMatXd coeffs = RowMatXd::Constant(6, 6, .001);
  EXPECT_THROW(check_depth_bound_plane(empty, page, .005), std::invalid_argument);
  EXPECT_THROW(check_depth_bound_surface(empty, page, extent, coeffs, .005), std::invalid_argument);
}

TEST(PlanTest, DipChecksTheFloorOnWithdrawalAndRemembersTheFirstFault) {
  DipEnvelope cap{Eigen::Matrix4d::Identity(), Eigen::VectorXd::Zero(1), Eigen::VectorXd::Zero(1),
                  .02, .002, .001, .006, .01, .001, .001};
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
  pose(0, 3) = .003;
  pose(2, 3) = .006;
  EXPECT_THROW(cap.check("dwell", pose, .04), std::invalid_argument);
  EXPECT_NO_THROW(cap.check("retract", pose, .04));
  pose(2, 3) = .001;
  EXPECT_THROW(cap.check("retract", pose, .04), std::invalid_argument);
  DipWatch watch{"travel", {{"align", .5}, {"transit", 1.}}, {}};
  EXPECT_EQ(watch.stage(.5), "align");
  EXPECT_EQ(watch.stage(1.01), "transit");
  watch.fail("first");
  watch.fail("second");
  EXPECT_EQ(watch.fault, "first");
}

TEST(PlanTest, DepthRefusalRetainsDiagnosticsButNoExecutableKnots) {
  PlannedStroke stroke{};
  auto& result = stroke.solved.plan;
  result.samples = 5;
  result.knot_rate_hz = 100.;
  result.times = Eigen::Vector2d(0., .01);
  result.knots.q = RowMatXd::Zero(2, 7);
  result.knots.axis = RowMatXd::Zero(2, 3);
  result.phase = LegIds::Zero(2);
  result.arc = Eigen::Vector2d(0., .001);
  ASSERT_TRUE(stroke.ok());
  result.reject_depth(DepthBoundError("depth limit", -.002, .001));
  EXPECT_FALSE(stroke.ok());
  ASSERT_TRUE(result.refusal);
  EXPECT_EQ(result.refusal->kind, SolveFailure::DepthBound);
  EXPECT_EQ(result.samples, 5);
  EXPECT_DOUBLE_EQ(result.knot_rate_hz, 100.);
  EXPECT_EQ(result.knots.q.rows() + result.times.size() + result.arc.size() + result.phase.size(), 0);
  EXPECT_FALSE(result.knots.axis);
}

TEST(TouchTest, ArmOnFirstSampledContactAndNeverOnFastOnlyDescent) {
  const Eigen::Vector4d t(0., .01, .02, .027);
  LegIds phase(4);
  phase << 4, 3, 3, 3;
  EXPECT_FALSE(guard_arm_time_s(t, phase));
  phase[3] = 7;
  EXPECT_EQ(guard_arm_time_s(t, phase), .027);
  phase[2] = 7;
  EXPECT_EQ(guard_arm_time_s(t, phase), .02);
  phase[0] = 7;
  EXPECT_EQ(guard_arm_time_s(t, phase), 0.);
  EXPECT_THROW(guard_arm_time_s(t.head(3), phase), std::invalid_argument);
}

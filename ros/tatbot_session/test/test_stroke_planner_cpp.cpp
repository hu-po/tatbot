#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "tatbot_motion/arm_model.hpp"
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/collision_native.hpp"
#include "tatbot_motion/guard_geometry.hpp"
#include "tatbot_motion/height_fit.hpp"
#include "tatbot_motion/page_surface.hpp"
#include "tatbot_motion/obstacles.hpp"
#include "tatbot_motion/robot_description.hpp"
#include "tatbot_motion/stroke_inputs.hpp"
#include "tatbot_motion/surface_native.hpp"
#include "tatbot_session/measured_page.hpp"
#include "tatbot_session/registered_guard.hpp"

#include <iomanip>

using namespace tatbot_session;
namespace motion = tatbot_motion;

namespace {
std::string read_text(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

motion::KinematicsSpec xarm_spec() {
  motion::KinematicsSpec spec;
  spec.arm = "xarm";
  spec.urdf_xml = read_text(std::string(TATBOT_REPO_ROOT) + "/urdf/xarm7.urdf");
  spec.joint_names = {"xarm/joint1", "xarm/joint2", "xarm/joint3", "xarm/joint4",
                      "xarm/joint5", "xarm/joint6", "xarm/joint7"};
  spec.revolute_indices = {0, 1, 2, 3, 4, 5, 6};
  spec.tcp_frame = "xarm/tool_mount";
  spec.base_frame = "xarm/base_link";
  spec.has_posture = true;
  spec.posture_target.resize(7);
  spec.posture_target << 0.0, -0.35, 0.0, 0.85, 0.0, 1.20, 0.0;
  spec.posture_weights = Eigen::VectorXd::Ones(7);
  spec.posture_gain_s = 0.25;
  spec.posture_max_rad_s = 0.3;
  return spec;
}

motion::MotionConfig load_motion_profile(bool flying = true) {
  auto profile = motion::MotionConfig::load_file(std::string(TATBOT_REPO_ROOT) + "/ros/tatbot_motion/config/motion.yaml");
  profile.draw_ends = flying ? "fly" : "stop";
  return profile;
}

motion::StrokeOperation curved_s_operation() {
  constexpr int m = 17;
  motion::RowMatX2d uv(m, 2);
  for (int i = 0; i < m; ++i) {
    const double x = -0.012 + 0.024 * i / (m - 1);
    const double y = 0.005 * std::sin(M_PI * x / 0.012);
    uv(i, 0) = x;
    uv(i, 1) = y;
  }
  motion::StrokeOperation op;
  op.points_m = std::move(uv);
  op.id = "s0001";
  op.closed = false;
  return op;
}

motion::StrokePlanInputs build_curved_inputs(const Eigen::Matrix4d& base, const motion::StrokeSurface& surf,
                                             bool flying = true) {
  const auto profile = load_motion_profile(flying);
  motion::StrokeOptions opt;
  opt.base_from_page = base;
  opt.surface = motion::StrokeRequest::Surface{base, surf};
  opt.pen = motion::StrokePen{"ride", 0.0017, 0.0, 0.004, 0.004, std::nullopt, true};
  opt.speed_m_s = 0.005;
  opt.lean_deg = 9.0;
  opt.smooth_m = 0.005;
  opt.max_depth_m = 0.005;
  opt.clear_m = Eigen::Vector2d(0.070, 0.070);
  opt.free_yaw_fallback = true;
  return motion::build_stroke_inputs(profile, curved_s_operation(), std::move(opt));
}

double cylinder(double x, double radius_m = 0.045) { return std::sqrt(radius_m * radius_m - x * x) - radius_m; }

motion::MeasuredField cylinder_field(double half_span_m = 0.035) {   // fitted as the session fits what its holds read
  constexpr int n = 15;
  motion::HeightPoints points{motion::RowMatX3d(n * n, 3), Eigen::VectorXd::Ones(n * n), std::vector<int>(n * n, 0)};
  for (int i = 0; i < n * n; ++i) {
    const double x = -half_span_m + 2.0 * half_span_m * (i % n) / (n - 1), y = -half_span_m + 2.0 * half_span_m * (i / n) / (n - 1);
    points.at.row(i) << x, y, cylinder(x);
  }
  return motion::fit_height(points, 1e-6).field;
}

Eigen::Matrix4d page_pose() {
  Eigen::Matrix4d base = Eigen::Matrix4d::Identity();
  base.block<3, 1>(0, 3) << 0.42, 0.0, 0.12;
  return base;
}

Eigen::VectorXd seed_over_page(const motion::KinematicsSpec& spec, const Eigen::Matrix4d& base) {
  motion::NativeKinematics kin(spec);
  Eigen::Matrix4d target = base;
  target.block<3, 3>(0, 0) << 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0;
  target.block<3, 1>(0, 3) = base.block<3, 1>(0, 3) + Eigen::Vector3d(0.0, 0.0, 0.035);
  auto ik = kin.solve_ik(target, spec.posture_target, 200, 0.02, 1e-5, 1e-4, 0.0333);
  if (!ik.ok) throw std::runtime_error("failed to solve seed pose over curved test page");
  return ik.q;
}

}  // namespace

TEST(StrokePlannerCpp, AStrokePastTheDepthBoundHasNoKnotsToSend) {
  const auto spec = xarm_spec();
  const auto base = page_pose();
  const auto surf = motion::surface_of(cylinder_field(), Eigen::Matrix4d::Identity()).field;
  const auto q_seed = seed_over_page(spec, base);
  const auto built = build_curved_inputs(base, surf, true);
  const auto& cfg = built.config;
  const auto& policy = built.policy;
  const auto& req = built.request;

  auto deep_req = req;
  deep_req.design.height_m = -0.008;
  deep_req.max_depth = 0.002;
  const motion::NativeKinematics kin(spec);
  const auto refused = motion::plan_stroke(kin, q_seed, cfg, policy, deep_req);
  EXPECT_FALSE(refused.ok());
  ASSERT_TRUE(refused.solved.plan.refusal.has_value());
  EXPECT_EQ(refused.solved.plan.refusal->kind, motion::SolveFailure::DepthBound);
  EXPECT_EQ(refused.solved.plan.times.size(), 0);
  EXPECT_TRUE(refused.min_height.has_value());

  // A guard that breaks is no guard that said yes.
  EXPECT_THROW(
      motion::plan_stroke(kin, q_seed, cfg, policy, req, [](const motion::RowMatXd&) { throw std::logic_error("unexpected guard bug"); }),
      std::logic_error);
}

TEST(StrokePlannerCpp, AKeepoutOverTheStrokeRefusesItAtEveryHeading) {
  const std::string repo(TATBOT_REPO_ROOT);
  const auto model = motion::ArmModel::load(repo, "xarm");
  motion::FittedWorkspace ws;
  ws.arm = ws.workspace_section = model.arm;
  ws.tool_id = "lutin-3rl-bugpin";
  ws.tip_frame = model.arm + "/tool_mount";
  ws.tip_m = Eigen::Vector3d(0.0, 0.0, 0.085);
  const auto tool = motion::MotionTool::load(repo, ws.tool_id, ws.measured_reach_mm);

  // The checkout's arm with that tip, and the same with its base where a registration put it.
  std::string nominal_urdf = read_text(repo + "/urdf/xarm7.urdf");
  for (std::size_t at = 0; (at = nominal_urdf.find("\"meshes/", at)) != std::string::npos;) nominal_urdf.insert(at + 1, repo + "/urdf/");
  nominal_urdf.insert(nominal_urdf.rfind("</robot>"),
                      "<link name=\"xarm/tcp\"/><joint name=\"xarm/tcp_joint\" type=\"fixed\"><origin rpy=\"0 0 0\" xyz=\"0 0 0.085\"/>"
                      "<parent link=\"xarm/tool_mount\"/><child link=\"xarm/tcp\"/></joint>");
  std::string reg_urdf = nominal_urdf;
  const auto base = reg_urdf.find("<origin", reg_urdf.find("<joint name=\"xarm/mount_joint\""));
  reg_urdf.replace(base, reg_urdf.find("/>", base) + 2 - base, "<origin rpy=\"0 0 1.5707963267948966\" xyz=\"0.35 -0.2 0.15\" />");
  const auto nominal_spec = model.kinematics_spec(nominal_urdf);
  const auto reg_spec = model.kinematics_spec(reg_urdf);

  auto paced_motion = load_motion_profile(/*flying=*/true);
  const Eigen::Matrix4d setup_base = page_pose();
  const auto op_design = curved_s_operation();

  std::ostringstream pts_json;
  pts_json << std::setprecision(17) << '[';
  for (Eigen::Index i = 0; i < op_design.points_m.rows(); ++i) {
    if (i) pts_json << ',';
    pts_json << '[' << op_design.points_m(i, 0) << ',' << op_design.points_m(i, 1) << ']';
  }
  pts_json << ']';

  const std::string program_json =
      std::string(R"({"format":"tatbot-program","version":2,"arm":"xarm","draw_speed_m_s":0.005,"draw_ends":"fly",)") +
      R"("resources":[{"id":"r_ride","pen_mode":"ride","ride_fraction":0.425,)" +
      R"("tool":{"id":"lutin-3rl-bugpin","contact_reference":"tube_end","stroke_mm":4.0,"needle_reach_mm":4.0}}],)" +
      R"("ops":[{"id":"s0001","op":"stroke","resource_id":"r_ride","points_m":)" + pts_json.str() + R"(}]})";
  const std::string stack_yaml =
      "page:\n"
      "  clear_m: [0.070, 0.070]\n"
      "  surface:\n"
      "    mode: fitted\n"
      "    pen_lean_deg: 9.0\n"
      "    pen_lean_smooth_m: 0.005\n";

  SavedStrokeSession session(program_json, paced_motion, stack_yaml);
  const auto res_ride = session.resolve_resource("r_ride", ws, tool, /*machine_present=*/true);

  const auto surf = motion::surface_of(cylinder_field(), setup_base);

  auto guard = RegisteredGuard::from_registered_urdf(reg_urdf, reg_spec, model.rest, paced_motion, tool);
  const Eigen::VectorXd q_seed = seed_over_page(nominal_spec, setup_base);
  ASSERT_TRUE(guard.pose_clear(q_seed));

  const motion::NativeKinematics kin(nominal_spec);
  motion::StrokeOptions opts;
  opts.pen = res_ride.pen;
  opts.base_from_page = setup_base;
  opts.surface = surf;
  opts.free_yaw_fallback = true;

  // With nothing in its way it plans: what refuses below is the keep-out.
  const auto clean = plan_stroke(kin, q_seed, session, "s0001", res_ride, opts, guard, std::nullopt, {}, 73.0);
  ASSERT_TRUE(clean.ok()) << clean.blocked.value_or("");

  // The other headings are tried, then the last word is the guard's; a tool that draws at its own heading only has no other.
  motion::ObstacleBatch full_block;
  const Eigen::Vector3d block_pos = setup_base.block<3, 1>(0, 3) + Eigen::Vector3d(0.0, 0.0, ws.tip_m->z() + 0.05);
  Eigen::VectorXd block_dims(3);
  block_dims << 0.14, 0.14, 0.04;
  full_block.parts.push_back({"all_heading_block", motion::ObstacleSpec::Kind::Box, block_pos, block_dims});
  guard.set_keepouts(full_block, /*in_arm_base=*/true);
  const auto refused = plan_stroke(kin, q_seed, session, "s0001", res_ride, opts, guard, std::nullopt, {}, 73.0);
  EXPECT_EQ(refused.attempts, 8u);
  EXPECT_TRUE(refused.stroke.ok());
  ASSERT_TRUE(refused.blocked.has_value());
  EXPECT_NE(refused.blocked->find("all_heading_block"), std::string::npos);
  EXPECT_FALSE(refused.ok());

  auto magnum = opts;
  magnum.free_yaw_fallback = false;
  const auto one = plan_stroke(kin, q_seed, session, "s0001", res_ride, magnum, guard, std::nullopt, {}, 73.0);
  EXPECT_EQ(one.attempts, 1u);
  EXPECT_FALSE(one.ok());
}

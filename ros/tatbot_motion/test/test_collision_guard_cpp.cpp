#include <gtest/gtest.h>

#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/collision_guard.hpp"
#include "tatbot_motion/collision_native.hpp"
#include "tatbot_motion/motion_config.hpp"
#include "tatbot_motion/pen_up.hpp"
#include "tatbot_motion/stroke_inputs.hpp"

namespace tatbot_motion {
namespace {

// One sliding tool with a fixed base gives exact, independently known gaps.
const char* slider = R"(<robot name="fixture">
  <link name="base"/><link name="tool"/>
  <joint name="slide" type="prismatic">
    <parent link="base"/><child link="tool"/><axis xyz="1 0 0"/>
    <limit lower="0" upper="1" effort="1" velocity="1"/>
  </joint>
</robot>)";

class GuardTest : public testing::Test {
 protected:
  NativeCollisionScene scene{slider};

  void SetUp() override {
    scene.add_arm("slide", {0}, {0});
    const auto radius = Eigen::VectorXd::Constant(1, .01);
    scene.add_body("slide/base_link", 0, 0, Eigen::Matrix4d::Identity(), "sphere", radius, {}, {});
    scene.add_body("slide/tool_0", 1, 0, Eigen::Matrix4d::Identity(), "sphere", radius, {}, {});
    EXPECT_TRUE(scene.build_self_pairs("slide").empty());
  }

  CollisionGuard guard(bool tool = false) {
    return CollisionGuard::from_rest(scene, "slide", Eigen::VectorXd::Constant(1, .026), .01, .010, .013, tool);
  }
};

TEST_F(GuardTest, DerivesFloorsAndKeepsTheEscapeRule) {
  scene.set_self_pairs("slide", {{0, 1}});
  const auto limits = guard();
  ASSERT_EQ(limits.self_floors.size(), 1);
  EXPECT_NEAR(limits.self_floors[0], .005, 1e-12);
  RowMatXd rows(2, 1);
  rows << .026, .022;
  EXPECT_EQ(limits.refusal(rows), "the slide arm's way brings its base_link 2 mm from its own tool_0, "
                                 "under the 5 mm those keep; not sent");
  EXPECT_FALSE(limits.refusal(rows.colwise().reverse()));
}

TEST_F(GuardTest, ChecksOnlyRequestedToolAndSeesChangedSlots) {
  const auto checked = guard(true);
  RowMatXd rows(2, 1);
  rows << .05, .2;
  EXPECT_FALSE(checked.refusal(rows));
  auto obstacle = NativeCollisionScene::make_part("fixture/top", "sphere", {.225, 0., 0.},
      Eigen::VectorXd::Constant(1, .01), Eigen::Matrix3d::Identity(), 0., Eigen::Vector3d::UnitZ());
  scene.set_slot_parts("station", {obstacle});
  EXPECT_FALSE(guard().refusal(rows));
  EXPECT_EQ(checked.refusal(rows), "the slide arm's way brings its tool_0 5 mm from fixture/top, "
                                  "under the 13 mm obstacle clearance; not sent");
  EXPECT_FALSE(checked.refusal(rows.colwise().reverse()));
  scene.clear_slot("station");
  EXPECT_FALSE(checked.refusal(rows));
}

TEST_F(GuardTest, RejectsInvalidJointRowsBeforeSampling) {
  const auto checked = guard();
  EXPECT_FALSE(checked.refusal(RowMatXd(0, 0)));
  EXPECT_EQ(checked.refusal(RowMatXd(1, 0)), checked.invalid_path());
  RowMatXd rows = RowMatXd::Constant(3, 2, .2);
  rows(1, 1) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(checked.refusal(rows), checked.invalid_path());
  EXPECT_FALSE(checked.refusal_for_path(rows));
  rows(1, 0) = std::numeric_limits<double>::infinity();
  EXPECT_EQ(checked.refusal_for_path(rows), checked.invalid_path());
  EXPECT_EQ(checked.refusal(rows.leftCols(1)), checked.invalid_path());
}

}  // namespace

namespace {

// Three slides and a wrist whose turns are zero at one half: the joints are the tip's place.
NativeKinematics plant() {
  std::string xml = "<robot name='plant'><link name='base'/>", parent = "base";
  const char* axes[] = {"1 0 0", "0 1 0", "0 0 1"};
  const char* turned[] = {"-0.5 0 0", "0 -0.5 0", "0 0 -0.5"};
  std::vector<std::string> names;
  for (int i = 0; i < 6; ++i) {
    const auto link = "l" + std::to_string(i);
    names.push_back("j" + std::to_string(i));
    xml += "<link name='" + link + "'/><joint name='" + names.back() + "' type='" + (i < 3 ? "prismatic" : "revolute") +
           "'><parent link='" + parent + "'/><child link='" + link + "'/><origin rpy='" + (i < 3 ? "0 0 0" : turned[i % 3]) +
           "'/><axis xyz='" + axes[i % 3] + "'/><limit lower='0' upper='1' velocity='1' effort='1'/></joint>";
    parent = link;
  }
  return NativeKinematics(xml + "</robot>", names, {0, 1, 2, 3, 4, 5}, parent, "base", false,
                          Eigen::VectorXd::Constant(6, .5), Eigen::VectorXd::Ones(6), 1., 1.);
}

}  // namespace

// A snag trip once left the arm a degree off joint 1's stop, and every plan from there was refused, the way out too.
TEST(ClikTest, AStartInsideTheJointMarginMayLeaveItAndNeverGoesFartherIn) {
  const auto kin = plant();
  auto motion = MotionConfig::load_file(TATBOT_MOTION_CONFIG);
  motion.planner->joint_margin = .0333;
  const auto config = solve_settings(motion);
  const auto travel = travel_settings(motion, config.dt);
  Eigen::VectorXd q = Eigen::VectorXd::Constant(6, .5);
  q[1] = .0166;
  const auto go = [&](double dy) {
    Eigen::Matrix4d goal = kin.fk(q);
    goal(1, 3) += dy;
    return plan_travel(kin, q, config, travel, {goal, {}});
  };
  const auto out = go(.05);
  ASSERT_TRUE(out.ok());
  EXPECT_NEAR(out.knots.q(out.knots.q.rows() - 1, 1), .0666, 2e-3);
  const auto in = go(-.01);
  ASSERT_TRUE(in.refusal);
  EXPECT_EQ(in.refusal->kind, SolveFailure::JointLimit);
}

// A second try from a millimetre under its start, where a missed touch had left the arm, was once refused.
TEST(TouchTest, GoesBackToItsStartFromAnyGap) {
  const auto kin = plant();
  const auto motion = MotionConfig::load_file(TATBOT_MOTION_CONFIG);
  const auto config = solve_settings(motion);
  const auto travel = travel_settings(motion, config.dt);
  const Eigen::VectorXd q = Eigen::VectorXd::Constant(6, .5);
  for (const double gap : {0., .00098, .0011}) {
    Eigen::Matrix4d start = kin.fk(q);
    start(2, 3) += gap;
    const TouchRequest request{start, -Eigen::Vector3d::UnitZ(), .007, .006, .002, {}};
    const auto way = plan_touch(kin, q, config, travel, {.3, .01, .002, .003, .02, .05, 0., 1.}, request);
    ASSERT_TRUE(way.ok()) << gap << (way.plan.refusal ? way.plan.refusal->message : "");
    EXPECT_NEAR(way.plan.knots.tip(way.plan.knots.tip.rows() - 1, 2), start(2, 3) - .007, 1e-4);
  }
}

}  // namespace tatbot_motion

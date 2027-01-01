#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <limits>

#include "test_action_task.hpp"

#include "tatbot_session/trajectory_plan.hpp"
#include "tatbot_session/control.hpp"
#include "tatbot_session/probe_pictures.hpp"
#include "test_page.hpp"
#include "tatbot_session/safety.hpp"

using namespace tatbot_session;

TEST(SessionSafety, AnUnknownOrMovedArmDoesNotContinue) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(continue_refusal(true, false, 0.01, 0.001, false).has_value());
  EXPECT_TRUE(continue_refusal(false, false, 0.0, 0.0, false).has_value());   // the e-stop is not free
  EXPECT_TRUE(continue_refusal(true, true, 0.0, 0.0, false).has_value());     // the controller reported an error
  EXPECT_TRUE(continue_refusal(true, false, 0.2, 0.0, false).has_value());
  EXPECT_TRUE(continue_refusal(true, false, 0.0, 0.02, false).has_value());
  EXPECT_TRUE(continue_refusal(true, false, 0.0, 0.0, true).has_value());     // another tool
  EXPECT_TRUE(continue_refusal(true, false, nan, 0.0, false).has_value());
  EXPECT_TRUE(continue_refusal(true, false, 0.0, nan, false).has_value());
  EXPECT_TRUE(check_decision("uncertain", kDecideContinue).has_value());
  EXPECT_FALSE(check_decision("uncertain", kDecideRedraw).has_value());
}

TEST(SessionControl, GoalAndIdleActionsExcludeEachOtherThroughLanding) {
  SessionControl control;
  EXPECT_TRUE(control.begin_goal());
  EXPECT_FALSE(control.begin_goal());
  EXPECT_FALSE(control.result(control.submit(kDecideContinue, 10)).first);
  EXPECT_TRUE(control.result(control.submit(kDecideLand, 10)).first);
  EXPECT_TRUE(control.land_requested());
  EXPECT_TRUE(control.finish_goal());
  EXPECT_FALSE(control.begin_goal());
  EXPECT_FALSE(control.result(control.submit(kDecideLand, 10)).first);
  control.finish_action();
  EXPECT_FALSE(control.land_requested());
  EXPECT_FALSE(control.submit(kDecideContinue, 10));
  EXPECT_FALSE(control.begin_goal());
  control.finish_action();
  EXPECT_TRUE(control.begin_goal());
  EXPECT_FALSE(control.finish_goal());
  EXPECT_FALSE(control.busy());
}

TEST(SessionControl, WithdrawnAndStaleTicketsNeverReachAnotherWait) {
  SessionControl control;
  control.begin_wait("latched");
  EXPECT_THROW(control.submit(kDecideContinue, -1), std::invalid_argument);
  auto overdue = control.submit(kDecideContinue, 0);
  EXPECT_FALSE(control.take(0));
  EXPECT_FALSE(control.result(overdue).first);
  auto abandoned = control.submit(kDecideContinue, 0);
  EXPECT_FALSE(control.result(abandoned).first);
  EXPECT_FALSE(control.take(0));
  auto first = control.submit(kDecideContinue, 10);
  auto next = control.submit(kDecideLand, 10);
  EXPECT_EQ(control.take(0), kDecideContinue);
  control.answer(std::nullopt);
  control.end_wait();
  control.begin_wait("uncertain");
  EXPECT_TRUE(control.result(first).first);
  EXPECT_FALSE(control.result(next).first);
  EXPECT_FALSE(control.take(0));
  auto interrupted = control.submit(kDecideRedraw, 10);
  EXPECT_EQ(control.take(0), kDecideRedraw);
  control.end_wait();
  EXPECT_FALSE(control.result(interrupted).first);
  EXPECT_TRUE(control.empty());
}

TEST(ResumeWatch, ANewStopResetsTheReleaseTimerAndOnlyAnEstopAutoLands) {
  ResumeWatch watch(0.0);
  EXPECT_FALSE(watch.landing_reason(5, 5, true, false, true, false));
  EXPECT_FALSE(watch.landing_reason(7, 5, false, true, true, false));
  EXPECT_FALSE(watch.landing_reason(9, 5, true, false, true, false));
  EXPECT_FALSE(watch.landing_reason(14, 5, true, false, true, false));
  EXPECT_EQ(watch.landing_reason(14.1, 5, true, false, true, false),
            "no decision 5 s after release: landing");
  ResumeWatch stop(std::nullopt);
  EXPECT_FALSE(stop.landing_reason(1, 5, false, true, true, false));
  EXPECT_FALSE(stop.landing_reason(2, 5, true, true, false, false));
  EXPECT_EQ(stop.landing_reason(3, 5, true, true, true, false),
            "e-stop released: landing (session.estop_release)");
  EXPECT_TRUE(stop.landing_reason(4, 5, false, true, false, true));
}

TEST(TrajectoryPlan, AStaleOrUnknownSeedCannotStartMotion) {
  const Eigen::Vector3d measured(0., 0., 0.);
  EXPECT_FALSE(start_offset(Eigen::Vector3d(0., -.02, .01), measured, .02));
  auto large = start_offset(Eigen::Vector3d(-.03, .01, .2), measured, .02);
  ASSERT_TRUE(large);
  EXPECT_EQ(large->first, 2);
  auto unknown = start_offset(Eigen::Vector3d(-.03, NAN, .2), measured, .02);
  ASSERT_TRUE(unknown);
  EXPECT_EQ(unknown->first, 1);
  EXPECT_TRUE(std::isnan(unknown->second));
}

// A lens is never pressed into skin that nobody sees: a gap in the pictures, a node that died and the wrong end of the probe all
// say so, on the fake arm and in the simulator too.
TEST(ProbePictures, OnlyALivePictureOfTheFittedHeadWillDo) {
  ProbePictures picture;
  picture.source = "probe", picture.head = "linear", picture.heard = 0.1, picture.mismatch = false;
  picture.now = 4.0, picture.down = 1.0, picture.status_at = 3.5;
  EXPECT_NE(picture.blind(), "");                     // none came yet
  picture.pictured_at = 2.0;
  EXPECT_EQ(picture.blind(), "");
  picture.back_at = 1.01;
  EXPECT_EQ(picture.blind(), "the ultrasound pictures stopped on the skin");
  picture.now = 4.01;
  EXPECT_EQ(picture.blind(), "the ultrasound probe's picture is frozen");
  picture.heard.reset();
  EXPECT_NE(picture.blind().find("not linked"), std::string::npos);
  picture.now = 6.0;
  EXPECT_EQ(picture.blind(), "the ultrasound software is not running");
  picture.now = picture.pictured_at = picture.down = 8.6;
  EXPECT_NE(picture.blind().find("does not say what they are of"), std::string::npos);   // the status stopped, or never came
  picture.status_at = 8.0, picture.holds = "eagleview-dual-linear";
  EXPECT_NE(picture.blind().find("no ultrasound probe is fitted"), std::string::npos);
  picture.tool = "eagleview-dual-convex";
  EXPECT_NE(picture.blind().find("eagleview-dual-convex is fitted, but the arm holds the eagleview-dual-linear"), std::string::npos);
  picture.tool = picture.holds, picture.mismatch.reset();
  EXPECT_NE(picture.blind().find("which of its ends is active"), std::string::npos);
  picture.mismatch = true;
  EXPECT_NE(picture.blind().find("convex end is active"), std::string::npos);
  picture.real = true, picture.source = "sim";
  EXPECT_NE(picture.blind().find("simulated pictures"), std::string::npos);
}

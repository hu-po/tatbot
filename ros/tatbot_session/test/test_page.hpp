#pragma once

#include "tatbot_session/hold_checks.hpp"
#include "tatbot_session/page.hpp"

namespace {
using namespace tatbot_session;

GaugePolicy curved_policy() { return {0.010, 0.0005, 0.002, 0.0015, 0.0, true, false}; }

GaugeReading agreed(double h) { return {h, {h, h, h}, 0.0, std::nullopt}; }

TEST(SessionPage, AimDisagreementAndLoneReflectionCannotCommandDescent) {
  auto policy = curved_policy();
  EXPECT_EQ(gauge_step(policy, agreed(0.020), 0.012, 0.005).distance, 0.0);
  GaugeReading noisy{0.032, {0.031, -0.006, 0.032}, 0.038, std::nullopt};
  EXPECT_EQ(gauge_step(policy, noisy, std::nullopt, 0.005).distance, 0.0);
  auto old = agreed(0.003), current = agreed(0.002);
  old.point = Eigen::Vector3d::Zero();
  current.point = Eigen::Vector3d(0, 0, 0.004);
  EXPECT_TRUE(collar_reflection(old, current, Eigen::Vector3d::UnitZ(), 0.008));
  EXPECT_FALSE(collar_reflection(old, current, Eigen::Vector3d::UnitX(), 0.008));
}

// 30 December: a look that read nothing after a lift sent the pen 4 mm into skin the look before had read.
TEST(SessionPage, NothingReadAfterALiftIsNoReasonToGoLowerThanTheSkinReadBefore) {
  using Way = GaugeApproach;
  const auto lifted = [](const GaugeReading& close, double room) {
    Way way(curved_policy(), 0.025, 0.015, 0.005, 3, room);
    EXPECT_TRUE(way.observe(close));
    EXPECT_NEAR(way.stand, 0.031, 1e-9);
    return way;
  };
  const GaugeReading apart{0.004, {0.004, 0.004, 0.012}, 0.008, std::nullopt};
  for (const auto blind : {Way::Blind::unknown, Way::Blind::still}) {
    auto way = lifted(agreed(0.004), 0.008);
    EXPECT_TRUE(way.observe(std::nullopt, blind));
    EXPECT_NEAR(way.stand, 0.028, 1e-9);                 // half of the lift
    EXPECT_FALSE(way.observe(std::nullopt, blind));
  }
  auto unseen = lifted(apart, 0.008), collar = lifted(apart, 0.008), elsewhere = lifted(apart, 0.0);
  EXPECT_TRUE(unseen.observe(std::nullopt));
  EXPECT_NEAR(unseen.stand, 0.028, 1e-9);                // nobody saw the sheet lie still
  EXPECT_TRUE(collar.observe(std::nullopt, Way::Blind::still));
  EXPECT_NEAR(collar.stand, 0.017, 1e-9);                // 12 and 13 December: there the skin was read
  EXPECT_FALSE(elsewhere.observe(std::nullopt, Way::Blind::collar));
}

TEST(SessionPage, HoldsThatCannotBeOneSkinCarryNoPage) {
  const std::vector<Eigen::Vector2d> planned{{0., 0.}, {0.01, 0.}, {0.02, 0.}, {0., 0.01}};
  EXPECT_TRUE(holds_missing(planned, {planned[0], planned[1]}));
  EXPECT_TRUE(holds_missing(planned, {planned[0], planned[1], planned[2]}));   // on one line
  EXPECT_FALSE(holds_missing(planned, {planned[0], planned[1], planned[3]}));
  EXPECT_TRUE(holds_missing({planned[0]}, {}));
  EXPECT_TRUE(holds_apart({{0., 0., 0.}, {0.01, 0., 0.}, {0.01, 0.001, 0.03}}));
  EXPECT_FALSE(holds_apart({{0., 0., 0.}, {0.01, 0., 0.017}}));
  EXPECT_TRUE(hold_astray({{0., 0., 0.}, {0.01, 0., 0.}, {0.01, 0.001, 0.}}, {0., 0., -0.010}));
  EXPECT_FALSE(hold_astray({{0., 0., 0.}, {0.01, 0., 0.}, {0.01, 0.001, 0.}}, {0., 0., -0.008}));
}
}  // namespace

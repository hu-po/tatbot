#pragma once
#include "../src/pulse.hpp"

namespace {
using namespace std::chrono_literals;
using tatbot_session::Pulse;
using tatbot_session::SessionControl;

TEST(SessionPulse, ExcludesGoalsAndReleasesOnOffTimeoutOrShutdown) {
  auto arm = std::make_shared<SessionControl>();
  std::vector<bool> changes;
  bool powered = true;
  Pulse pulse(arm, [&](double, double) { changes.push_back(true); return powered; },
              [&] { changes.push_back(false); });
  ASSERT_TRUE(arm->begin_goal());
  EXPECT_FALSE(pulse.command(true, "").first);
  EXPECT_TRUE(changes.empty());
  arm->finish_goal();
  ASSERT_TRUE(pulse.command(true, "").first);
  ASSERT_TRUE(pulse.command(false, "").first);
  EXPECT_FALSE(arm->busy());
  powered = false;
  EXPECT_FALSE(pulse.command(true, "").first);
  EXPECT_FALSE(arm->busy());
  powered = true;
  ASSERT_TRUE(pulse.command(true, "").first);
  ASSERT_TRUE(pulse.command(true, "").first);
  pulse.close();
  EXPECT_FALSE(pulse.command(true, "").first);
  EXPECT_FALSE(arm->busy());
  EXPECT_EQ(changes, (std::vector<bool>{true, false, true, false, true, true, false}));
}
}  // namespace

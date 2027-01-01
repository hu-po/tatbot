#include <gtest/gtest.h>
#include "../src/ros_client.hpp"

#include "../src/client_wake.hpp"

namespace tatbot_session::client {
namespace {
struct ControllerFixture {
  std::vector<std::string> trace;
  std::string fail;
  void record(const std::string& step) {
    trace.push_back(step);
    if (step == fail) throw std::runtime_error(step);
  }
  void controllers(bool active) { record(active ? "restore" : "stop"); }
  void hardware(bool active, bool = false) { record(active ? "active" : "inactive"); }
};
TEST(Wake, RestoresControllersAfterTheHardwareReportsActive) {
  ControllerFixture fixture;
  cycle(fixture);
  EXPECT_EQ(fixture.trace, Args({"stop", "inactive", "active", "restore"}));
}
TEST(Wake, DeactivationRefusalLeavesHardwareAlone) {
  ControllerFixture fixture{{}, "stop"};
  EXPECT_THROW(cycle(fixture), std::runtime_error);
  EXPECT_EQ(fixture.trace, Args({"stop"}));
}
TEST(Wake, EitherFailedHardwareTransitionRestoresHardwareThenControllers) {
  for (const auto& failed : {"inactive", "active"}) {
    ControllerFixture fixture{{}, failed};
    EXPECT_THROW(cycle(fixture), std::runtime_error);
    ASSERT_GE(fixture.trace.size(), 2u);
    EXPECT_EQ(fixture.trace.back(), "restore");
    EXPECT_EQ(fixture.trace[fixture.trace.size() - 2], "active");
  }
}

}  // namespace
}  // namespace tatbot_session::client

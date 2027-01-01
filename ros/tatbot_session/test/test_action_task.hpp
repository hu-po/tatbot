#pragma once

#include <gtest/gtest.h>

#include <future>

#include "../src/action_task.hpp"

namespace tatbot_session::ros {
namespace {
TEST(ActionSlot, ExcludesCompetingAdmissionBeforeTheWorkerStarts) {
  ActionSlot motion, land;
  EXPECT_FALSE(motion.active());
  std::promise<void> started, proceed;
  auto first = std::async(std::launch::async, [&] {
    return motion.reserve([&] {
      started.set_value();
      proceed.get_future().wait();
      return true;
    });
  });
  started.get_future().wait();
  EXPECT_TRUE(motion.active());
  EXPECT_FALSE(land.active());
  bool consulted = false;
  EXPECT_FALSE(motion.reserve([&] { consulted = true; return true; }));
  EXPECT_FALSE(consulted);
  EXPECT_TRUE(land.reserve([] { return true; }));
  EXPECT_FALSE(land.reserve([] { return true; }));
  proceed.set_value();
  EXPECT_TRUE(first.get());
  EXPECT_FALSE(motion.reserve([] { return true; }));
}

}  // namespace
}  // namespace tatbot_session::ros

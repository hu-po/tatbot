// The exclusive driver lock: a second holder is refused while the first lives, and gets it once the first is gone.
#include <gtest/gtest.h>
#include <unistd.h>

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

#include "tatbot_hardware/runtime.hpp"

using tatbot_hardware::runtime::DriverLock;

TEST(HwDriverLock, ASecondHolderIsRefusedUntilTheFirstIsGone)
{
  std::string dir = std::filesystem::temp_directory_path() / "tatbot-driver-lock-XXXXXX";
  ASSERT_NE(mkdtemp(dir.data()), nullptr);
  const std::string path = dir + "/driver.lock";
  auto first = std::make_unique<DriverLock>(path);   // its own descriptor, as another process has
  EXPECT_THROW(DriverLock second(path), std::runtime_error);
  first.reset();
  EXPECT_NO_THROW(DriverLock second(path));
  std::filesystem::remove_all(dir);
}

#pragma once

#include <deque>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "tatbot_bridge/bridge_core.hpp"

namespace tatbot_bridge {

struct TrackingPose {
  std::string arm;  // Empty for head poses.
  std::string frame;
  int64_t stamp_ns;
  std::array<double, 3> xyz;
  std::array<double, 4> xyzw;
  std::array<double, 36> covariance;
};

struct TrackingBatch {
  std::vector<TrackingPose> poses;
  std::vector<std::string> pages;
};

// Preserve configured arm order. The first registered arm supplies the head and page frame.
using Registrations = std::vector<std::pair<std::string, Mat4d>>;   // arm, world_from_arm_base

class TrackingQueue {
 public:
  explicit TrackingQueue(const Registrations& registrations);
  void push_ee(std::string arm, std::string data);
  void push_head(std::string data);
  void push_page(std::string data);
  void push_body(std::string_view data);
  TrackingBatch drain(int64_t now_ns);

 private:
  Registrations base_from_world_;   // each arm's, in the order given
  std::mutex mutex_;
  std::deque<std::pair<std::string, std::string>> ee_;
  std::deque<std::string> heads_, pages_;
  std::deque<BodyTurn> turns_;
};

}  // namespace tatbot_bridge

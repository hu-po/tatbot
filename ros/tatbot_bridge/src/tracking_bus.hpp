#pragma once

#include <memory>
#include <string>
#include <vector>
#include "tatbot_bridge/tracking.hpp"

namespace tatbot_bridge {

// The bus owns subscriptions only. Callbacks retain a queue, never a ROS node.
class TrackingBus {
 public:
  TrackingBus(const std::string& endpoint, const std::vector<std::string>& registered,
              bool body, const std::shared_ptr<TrackingQueue>& queue);
  ~TrackingBus();

 private:
  struct Connection;
  std::unique_ptr<Connection> connection_;
};

}  // namespace tatbot_bridge

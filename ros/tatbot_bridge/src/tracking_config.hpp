#pragma once

#include "tatbot_bridge/fixed_page.hpp"
#include "tatbot_bridge/tracking.hpp"

namespace tatbot_bridge {

struct TrackingConfig {
  std::string endpoint;
  Registrations registrations;
  bool body = false;
};

TrackingConfig load_tracking_config(const std::string& path, const std::vector<std::string>& arms,
                                    const std::string& endpoint);
std::string router_endpoint(const std::string& node_map);

}  // namespace tatbot_bridge

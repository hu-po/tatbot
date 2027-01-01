#include "constellation_node.hpp"
#include "fixed_page_node.hpp"

#include <csignal>
#include <iostream>
#include <memory>

int main(int argc, char** argv) {
  try {
    const auto params = tatbot_bridge::resolve_cli_bridge_params(argc, argv);
    const std::string config_path = tatbot_bridge::resolve_stack_config_path(params.config);
    const auto config = tatbot_bridge::load_bridge_config_file(config_path, params.page_source, params.arms);
    rclcpp::init(argc, argv);
    rclcpp::Node::SharedPtr node;
    if (config.source == "constellation") {
      node = std::make_shared<tatbot_bridge::ConstellationNode>();
    } else {
      node = std::make_shared<tatbot_bridge::FixedPageNode>();
    }
    rclcpp::spin(node);

    // Ignore follow-up SIGINTs during teardown while letting SIGTERM stop a hung shutdown.
    std::signal(SIGINT, SIG_IGN);
    std::signal(SIGTERM, SIG_DFL);
    node.reset();
    if (rclcpp::ok()) {
      rclcpp::shutdown();
    }
    return 0;
  } catch (const std::exception& err) {
    std::cerr << "tatbot_bridge: " << err.what() << '\n';
    if (rclcpp::ok()) {
      rclcpp::shutdown();
    }
    return 1;
  }
}

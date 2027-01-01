#include <array>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/udp.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <yaml-cpp/yaml.h>

#include "tatbot_session/safety.hpp"

namespace asio = boost::asio;
using asio::ip::udp;

namespace {

std::string resolve_stack_yaml(const std::string& param) {
  if (!param.empty()) {
    if (param[0] == '~') {
      const char* home = std::getenv("HOME");
      if (home != nullptr) {
        return std::string(home) + param.substr(1);
      }
    }
    return param;
  }
  return ament_index_cpp::get_package_share_directory("tatbot_bringup") + "/config/stack.yaml";
}

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("tatbot_keypad");
  const auto log = node->get_logger();
  node->declare_parameter<std::string>("stack", "");
  try {
    const YAML::Node stack = YAML::LoadFile(resolve_stack_yaml(node->get_parameter("stack").as_string()));
    const YAML::Node arms = stack["arms"], cfg = stack["keypad"];
    if (!arms || !arms.IsSequence() || arms.size() != 1) throw std::invalid_argument("stack.arms must contain exactly one arm");
    const auto arm = arms[0].as<std::string>();
    if (arm.empty()) throw std::invalid_argument("stack.arms[0] must be non-empty");
    if (!cfg || !cfg.IsMap()) throw std::invalid_argument("stack.keypad mapping is required");
    const auto port = cfg["port"].as<std::uint16_t>();
    if (port == 0) throw std::invalid_argument("keypad.port is 0");
    auto from = cfg["from_addr"] && !cfg["from_addr"].IsNull() ? cfg["from_addr"].as<std::string>() : "";
    if (from.empty()) from = "127.0.0.1";
    boost::system::error_code bad;
    const asio::ip::address station = asio::ip::make_address_v4(from, bad);
    if (bad) throw std::invalid_argument("keypad.from_addr must be an IPv4 address, not " + from);

    auto pub = node->create_publisher<std_msgs::msg::String>("/tatbot/keys/" + arm, 10);
    asio::io_context io;
    udp::socket socket(io, udp::v4());
    socket.bind({udp::v4(), port}, bad);
    if (bad) throw std::runtime_error("UDP :" + std::to_string(port) + ": " + bad.message());
    RCLCPP_INFO(log, "UDP :%d: the station keyboard's keys for the %s arm, from %s only", port, arm.c_str(), from.c_str());

    // One extra byte, so an oversized packet cannot become a valid key by truncation.
    std::array<char, tatbot_session::kKeypadMaxFrame + 1> frame;
    udp::endpoint sender;
    const std::function<void()> hear = [&] {
      socket.async_receive_from(asio::buffer(frame), sender, [&](const boost::system::error_code& failed, std::size_t size) {
        const auto who = sender.address().to_string();
        if (failed) {
          RCLCPP_WARN(log, "UDP receive: %s", failed.message().c_str());
        } else if (sender.address() != station) {
          RCLCPP_WARN_THROTTLE(log, *node->get_clock(), 5000, "%s is not the station (%s): ignored", who.c_str(), from.c_str());
        } else if (const auto key = tatbot_session::parse_keypad_frame({frame.data(), size})) {
          std_msgs::msg::String msg;
          msg.data = *key;
          pub->publish(msg);
          RCLCPP_INFO(log, "%s from %s", key->c_str(), who.c_str());
        } else {
          RCLCPP_WARN(log, "%s: not a key frame", who.c_str());
        }
        hear();
      });
    };
    hear();
    while (rclcpp::ok()) {
      rclcpp::spin_some(node);
      io.run_for(std::chrono::milliseconds(200));
    }
  } catch (const std::exception& err) {
    RCLCPP_ERROR(log, "The station keyboard's keys are not heard: %s", err.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
}

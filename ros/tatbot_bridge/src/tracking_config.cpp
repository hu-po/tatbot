#include "tracking_config.hpp"

#include <algorithm>
#include <boost/json.hpp>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace tatbot_bridge {
namespace fs = std::filesystem;
namespace json = boost::json;
namespace {

json::object read_object(const fs::path& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot read " + path.string());
  try {
    return json::parse(std::string(std::istreambuf_iterator<char>(file), {})).as_object();
  } catch (const std::exception&) {
    throw std::invalid_argument("invalid JSON object in " + path.string());
  }
}

std::string default_endpoint(const fs::path& config) {
  const char* repo = std::getenv("TATBOT_REPO");
  if (repo && *repo) return router_endpoint(fs::path(expand_user_path(repo)) / "config/nodes.json");
  for (auto dir = fs::canonical(config).parent_path(); dir != dir.root_path(); dir = dir.parent_path()) {
    if (fs::is_regular_file(dir / "config/nodes.json")) return router_endpoint(dir / "config/nodes.json");
  }
  throw std::invalid_argument("set TATBOT_REPO or bus_endpoint to locate the bus router");
}

}  // namespace

std::string router_endpoint(const std::string& node_map) {
  std::vector<std::string> hosts;
  for (const auto& [name, record] : read_object(node_map)) {
    const auto* node = record.if_object();   // the file's comments are plain strings
    const auto* roles = node ? node->if_contains("roles") : nullptr;
    if (!roles || !roles->is_array()) continue;
    const auto& list = roles->get_array();
    if (std::find(list.begin(), list.end(), json::value("bus-router")) == list.end()) continue;
    const auto* lan = node->if_contains("lan");
    hosts.emplace_back(lan && lan->is_string() ? std::string(lan->get_string()) : "");
  }
  if (hosts.size() != 1) {
    throw std::invalid_argument("expected exactly one bus-router node; found " + std::to_string(hosts.size()));
  }
  if (hosts.front().find_first_not_of(" \t\r\n") == std::string::npos) {
    throw std::invalid_argument("bus-router node has no lan address");
  }
  return "tcp/" + hosts.front() + ":7447";
}

TrackingConfig load_tracking_config(const std::string& path, const std::vector<std::string>& arms,
                                    const std::string& endpoint) {
  const auto stack = YAML::LoadFile(path);
  TrackingConfig config;
  // On or off. The launch writes the stack out again, as true or false. Any other word listens, as the old log and shorten did.
  const auto body = stack["page"]["body"];
  config.body = body && body["mode"] && body["mode"].as<bool>(true);
  config.endpoint = endpoint.empty() ? default_endpoint(path) : endpoint;
  // The launcher's temporary YAML retains the original stack path for relative registrations.
  const auto origin = stack["config_path"].as<std::string>(path);
  const auto base = fs::weakly_canonical(fs::absolute(expand_user_path(origin))).parent_path();
  const auto records = stack["registration"];
  for (const auto& arm : arms) {
    if (!records || !records[arm]) continue;
    const auto value = records[arm].as<std::string>("");
    if (value.empty()) continue;
    const auto record = base / expand_user_path(value);
    if (!fs::is_regular_file(record)) continue;
    try {
      config.registrations.emplace_back(arm, matrix4(read_object(record).at("world_from_arm_base")));
    } catch (const std::exception& error) {
      throw std::invalid_argument("invalid world_from_arm_base in " + record.string() + ": " + error.what());
    }
  }
  return config;
}

}  // namespace tatbot_bridge

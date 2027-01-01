// The keypad can acknowledge only an outstanding manual cartridge change.
// A pending rinse, an aborted operation and a torn ledger tail are distinct.
#include "ros_client.hpp"
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <std_msgs/msg/string.hpp>
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <fstream>

namespace tatbot_session::client {
namespace fs = std::filesystem;
namespace {
std::string field(const json::object& object, const char* key) {
  auto value = object.if_contains(key);
  return value && value->is_string() ? std::string(value->as_string()) : std::string();
}
std::map<std::string, std::string> ledger(const fs::path& path, const std::string& arm) {
  std::map<std::string, std::string> last;
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot read " + path.string());
  for (std::string line; std::getline(input, line); ) {
    boost::system::error_code ec;
    auto value = json::parse(line, ec);
    if (ec || !value.is_object()) continue;
    const auto& row = value.as_object();
    if (field(row, "arm") != arm) continue;
    auto event = field(row, "event");
    auto id = field(row, "op");
    if (!id.empty() && (event=="sent" || event=="done" || event=="aborted" || event=="skipped"))
      last[id] = event;
  }
  if (input.bad()) throw std::runtime_error("incomplete ledger read");
  return last;
}
}  // namespace

std::optional<json::object> pending_swap(const std::string& directory) {
  if (directory.empty()) return {};
  const fs::path run(directory);
  if (!fs::is_regular_file(run/"program.json") || !fs::is_regular_file(run/"ledger.jsonl")) return {};
  json::parse_options options;
  options.max_depth = 1000;
  const auto parsed = json::parse(read_json_text(run/"program.json"), {}, options);
  const auto& program = parsed.as_object();
  const auto arm = field(program, "arm");
  if (arm.empty()) return {};
  auto last = ledger(run/"ledger.jsonl", arm);
  for (const auto& op_value : program.at("ops").as_array()) {
    const auto& op = op_value.as_object();
    const auto id = field(op, "id");
    const auto& status = last[id];
    if (status == "done" || status == "skipped") continue;
    if (status != "sent" || field(op, "op") != "tool_change") return {};
    auto resource = field(op, "resource_id");
    for (const auto& value : program.at("resources").as_array()) {
      const auto& row = value.as_object();
      if (field(row, "id") != resource) continue;
      auto activation = row.if_contains("activation");
      if (activation && activation->is_object() && field(activation->as_object(), "method") == "rinse") return {};
      auto tool = field(row.at("tool").as_object(), "id");
      if (resource.empty() || tool.empty()) return {};
      return json::object{{"arm",arm},{"op",id},{"resource_id",resource},{"tool",tool}};
    }
    return {};
  }
  return {};
}

int swap(Client& client, const Draw::Result& result, const std::string& path) {
  auto swap = pending_swap(result.run_dir);
  if (!swap) return 1;
  const auto share = ament_index_cpp::get_package_share_directory("tatbot_bringup");
  const auto stack = YAML::LoadFile(share + "/config/stack.yaml");
  const auto keypad = stack["keypad"];
  if (!keypad || !keypad.IsMap() || !keypad["port"].as<int>(0)) return 1;
  auto enter = [&](const std::string& arm) {
    bool entered = false, cancelled = false;          // by `client cancel`, which finds no goal to end here
    auto keys = client.node->create_subscription<std_msgs::msg::String>("/tatbot/keys/" + arm, 10,
        [&](const std_msgs::msg::String& key) { entered |= key.data == "enter", cancelled |= key.data == "cancel"; });
    while (!entered && !cancelled) {
      if (!client.spin()) return false;
    }
    return entered && !interrupted;
  };
  return confirm_swap(*swap, result.run_id, path, enter);
}

int confirm_swap(json::object swap, const std::string& run_id, const std::string& path, const Keypad& enter) {
  auto arm = field(swap, "arm"), tool = field(swap, "tool");
  auto manual = "tatbot ros cartridge fit " + tool + ", tatbot ros calib cartridge, then tatbot ros draw "
                "<program> --resume " + run_id;
  std::cout << stamp() << " [" << arm << "] cartridge swap " << field(swap,"op") << " ("
            << field(swap,"resource_id") << "): fit the " << tool
            << ", then press Fn+Enter on the station keyboard (Ctrl-C leaves it to: " << manual << ")" << std::endl;
  if (!enter(arm)) return 1;
  swap["run_id"] = run_id;
  if (!path.empty()) {
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(fs::path(path).replace_extension(".swap.json"));
    output << json::serialize(swap) << '\n';
    output.close();
  }
  print({{"swapped", swap}, {"next", manual}});
  return 10;
}
}  // namespace tatbot_session::client

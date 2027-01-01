#include "tracking_bus.hpp"

#include <zenoh.hxx>
#include <boost/json.hpp>
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <sys/stat.h>

#include "tatbot_bridge/fixed_page.hpp"

namespace tatbot_bridge {
namespace {

std::string trim(const std::string& value) {
  const auto start = value.find_first_not_of(" \t\r\n");
  if (start == std::string::npos) return {};
  return value.substr(start, value.find_last_not_of(" \t\r\n") - start + 1);
}

std::string quoted(const std::string& text) { return boost::json::serialize(boost::json::value(text)); }

// Match tatbot_cli.nodes.bus_credentials, including an explicitly anonymous client.
void credentials(zenoh::Config& config) {
  const char* given = std::getenv("TATBOT_BUS_CREDENTIALS");
  if (given && !*given) return;
  const std::string path = given ? given : expand_user_path("~/.config/tatbot/bus-credentials");
  struct stat info {};
  if (::stat(path.c_str(), &info) != 0) {
    if (errno == ENOENT) return;
    throw std::runtime_error("cannot inspect bus credentials");
  }
  if (info.st_mode & 0077) throw std::runtime_error("bus credentials must be private (chmod 600)");
  std::ifstream file(path);
  std::string line;
  while (std::getline(file, line)) {
    if (trim(line).empty()) continue;
    const auto sep = line.find(':');
    if (sep == std::string::npos) break;
    const auto user = trim(line.substr(0, sep));
    const auto password = trim(line.substr(sep + 1));
    if (user.empty() || password.empty()) break;
    config.insert_json5("transport/auth/usrpwd/user", quoted(user));
    config.insert_json5("transport/auth/usrpwd/password", quoted(password));
    return;
  }
  throw std::runtime_error("cannot read user:password from bus credentials");
}

zenoh::Session open_client(const std::string& endpoint) {
  auto config = zenoh::Config::create_default();
  config.insert_json5("mode", "\"client\"");
  config.insert_json5("connect/endpoints", "[" + quoted(endpoint) + "]");
  config.insert_json5("scouting/multicast/enabled", "false");
  config.insert_json5("connect/timeout_ms", "3000");
  config.insert_json5("connect/exit_on_failure", "false");
  credentials(config);
  return zenoh::Session::open(std::move(config));
}

}  // namespace

struct TrackingBus::Connection {
  explicit Connection(const std::string& endpoint) : session(open_client(endpoint)) {}

  // Subscribers are destroyed before their session, including on partial setup failure.
  zenoh::Session session;
  std::vector<zenoh::Subscriber<void>> subscriptions;

  template <typename Handler>
  void listen(const std::string& key, Handler handler) {
    subscriptions.push_back(session.declare_subscriber(
        zenoh::KeyExpr(key), [handler](zenoh::Sample& sample) {
          handler(sample.get_payload().as_string());
        }, [] {}));
  }
};

TrackingBus::TrackingBus(const std::string& endpoint, const std::vector<std::string>& registered,
                         bool body, const std::shared_ptr<TrackingQueue>& queue)
    : connection_(std::make_unique<Connection>(endpoint)) {
  for (const auto& arm : registered) {
    connection_->listen("tatbot/tracking/ee/" + arm,
                        [queue, arm](std::string data) { queue->push_ee(arm, std::move(data)); });
  }
  connection_->listen("tatbot/tracking/head/overhead",
                      [queue](std::string data) { queue->push_head(std::move(data)); });
  if (body) {
    connection_->listen("tatbot/tracking/body/overhead",
                        [queue](const std::string& data) { queue->push_body(data); });
  }
  connection_->listen("tatbot/tracking/constellation/overhead",
                      [queue](std::string data) { queue->push_page(std::move(data)); });
}

TrackingBus::~TrackingBus() = default;

}  // namespace tatbot_bridge

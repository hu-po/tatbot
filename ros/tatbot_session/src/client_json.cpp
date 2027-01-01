// Use the header distribution already required by the ROS workspace.
#include <boost/json/src.hpp>
#include "ros_client.hpp"

#include <fstream>
#include <iterator>
#include <stdexcept>

namespace tatbot_session::client {

std::string read_json_text(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  std::string text{std::istreambuf_iterator<char>(input), {}};
  if (!input || text.empty()) throw std::runtime_error("cannot read " + path.string() + ", or it is empty");
  return text;
}
}  // namespace tatbot_session::client

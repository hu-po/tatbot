#pragma once

#include <boost/json.hpp>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace tatbot_motion {

inline boost::json::object parse_json_object(std::string_view text, const char* error_message) {
  namespace json = boost::json;
  json::parse_options options;
  options.numbers = json::number_precision::precise;
  boost::system::error_code error;
  auto value = json::parse({text.data(), text.size()}, error, {}, options);
  if (error || !value.is_object()) throw std::invalid_argument(error_message);
  return std::move(value.as_object());
}

}  // namespace tatbot_motion

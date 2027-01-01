#pragma once

#include <utility>
#include <vector>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

namespace tatbot_session::pace {

enum class Mode { Strict, Balanced, Fast };
Mode parse(std::string_view name);
using Overrides = std::vector<std::pair<std::string, std::variant<double, int>>>;
Overrides executor_overrides(Mode mode);

struct Profile {
  std::string stack_yaml, motion_yaml, program_json;
  std::optional<double> hold_step_m;
};

// The documents of a goal with its pace on them. Strict: as they are.
Profile apply(std::string stack_yaml, std::string motion_yaml, std::string program_json, Mode mode);

}  // namespace tatbot_session::pace

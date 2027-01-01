#include "tatbot_session/program.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include <boost/json.hpp>

namespace tatbot_session {
namespace {
namespace json = boost::json;

std::string required(const json::object& op, const char* key) {
  const auto* value = op.if_contains(key);
  if (!value || !value->is_string() || value->as_string().empty())
    throw std::invalid_argument(std::string("an operation of the program has no ") + key);
  return std::string(value->as_string());
}
}  // namespace

void ProgramBounds::include(XY point, double line_width_m, double generation_width_m) {
  const double radius = std::max(line_width_m, generation_width_m) / 2.;
  if (!std::isfinite(point[0] + point[1] + radius)) throw std::invalid_argument("a point of the program is not a number");
  for (std::size_t i = 0; i < 2; ++i) {
    lo_[i] = empty_ ? point[i] - radius : std::min(lo_[i], point[i] - radius);
    hi_[i] = empty_ ? point[i] + radius : std::max(hi_[i], point[i] + radius);
  }
  empty_ = false;
}

bool ProgramBounds::fits(XY clear_m) const {
  if (empty_) return true;
  for (std::size_t i = 0; i < 2; ++i) {
    const double half = clear_m[i] / 2.;
    if (!(lo_[i] >= -half - 1e-9 && hi_[i] <= half + 1e-9)) return false;
  }
  return true;
}

std::optional<std::string> ProgramBounds::off_print(XY clear_m, XY size_m, const std::string& from) const {
  if (fits(clear_m)) return std::nullopt;
  const double x = clear_m[0] * 500., y = clear_m[1] * 500.;
  char out[320];
  std::snprintf(out, sizeof out, "the drawing (x %.1f to %.1f, y %.1f to %.1f mm) leaves the clear centre of the print "
                "(x %.1f to %.1f, y %.1f to %.1f mm; page %g x %g mm from %s): place it inside, or draw on a larger print",
                lo_[0] * 1000, hi_[0] * 1000, lo_[1] * 1000, hi_[1] * 1000, -x, x, -y, y,
                size_m[0] * 1000, size_m[1] * 1000, from.c_str());
  return out;
}

std::shared_ptr<const ProgramSnapshot> ProgramSnapshot::from_bytes(std::string_view text) {
  boost::system::error_code error;
  const auto parsed = json::parse(text, error);
  if (error || !parsed.is_object()) throw std::invalid_argument("the program is not a JSON object");
  const auto& root = parsed.as_object();
  const auto *format = root.if_contains("format"), *version = root.if_contains("version");
  if (!format || *format != "tatbot-program" || !version || *version != 2)
    throw std::invalid_argument("expected a tatbot-program, version 2");
  auto out = std::make_shared<ProgramSnapshot>();
  out->document_ = text;
  if (const auto* pace = root.if_contains("draw_pace"); pace && !pace->is_null()) {
    if (!pace->is_string()) throw std::invalid_argument("the program's draw_pace is not text");
    out->draw_pace_ = std::string(pace->as_string());
  }
  const auto* ops = root.if_contains("ops");
  if (!ops || !ops->is_array()) throw std::invalid_argument("the program has no operations");
  for (const auto& value : ops->as_array()) {
    if (!value.is_object()) throw std::invalid_argument("an operation of the program is not an object");
    const auto& op = value.as_object();
    out->ops_.push_back({required(op, "id"), required(op, "op"), op.contains("resource_id") ? required(op, "resource_id") : ""});
    const auto* speed = op.if_contains("speed_m_s");
    if (out->ops_.back().kind == "stroke" && speed && speed->is_number() && speed->to_number<double>() > 0.)
      out->stroke_speeds_[out->ops_.back().id] = speed->to_number<double>();
  }
  return out;
}

}  // namespace tatbot_session

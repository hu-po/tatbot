#pragma once

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tatbot_session {

struct Operation {
  std::string id;
  std::string kind;
  std::string resource;
};

// What the design covers on the page, ink width included.
class ProgramBounds {
 public:
  using XY = std::array<double, 2>;
  void include(XY point, double line_width_m = 0., double generation_width_m = 0.);
  // Why the design leaves the clear centre of a print of that size, which `from` says; none when it does not.
  std::optional<std::string> off_print(XY clear_m, XY size_m, const std::string& from) const;

 private:
  bool fits(XY clear_m) const;
  bool empty_ = true;
  XY lo_{}, hi_{};
};

// One goal's program, as sent or as saved. Read once, never changed.
class ProgramSnapshot {
 public:
  // Throws std::invalid_argument when it is no program.
  static std::shared_ptr<const ProgramSnapshot> from_bytes(std::string_view json);

  const std::string& utf8_document() const noexcept { return document_; }
  const std::vector<Operation>& operations() const noexcept { return ops_; }
  const std::string& draw_pace() const noexcept { return draw_pace_; }
  const std::map<std::string, double>& stroke_speeds() const noexcept { return stroke_speeds_; }

 private:
  std::string document_;
  std::vector<Operation> ops_;
  std::string draw_pace_;
  std::map<std::string, double> stroke_speeds_;
};

}  // namespace tatbot_session

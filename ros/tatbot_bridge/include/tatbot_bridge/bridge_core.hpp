#pragma once

#include <Eigen/Dense>
#include <array>
#include <boost/json/value.hpp>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <string>
#include <string_view>

namespace tatbot_bridge {

using Mat4x3d = Eigen::Matrix<double, 4, 3, Eigen::RowMajor>;
using Mat4d = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;
using Corners = std::map<int, Mat4x3d>;   // tag id -> its four corners, m

inline constexpr const char* kConstellationSchema = "tatbot.overhead-corners/1";

// A finite 4x4 matrix out of JSON rows. Throws on anything else.
Mat4d matrix4(const boost::json::value& rows);

// Every parse below answers nothing for a message that is not a measurement of its own schema in the world frame: the
// bus is shared, and a reading the bridge cannot vouch for must not reach the session.

// One turn of the body observer: the arm and hand joints it saw, and the whole person's bones, each marked as seen or
// as the model's guess. Millimetres in the world.
struct BodyTurn {
  struct Bone {
    std::array<double, 3> at;
    bool seen;
  };
  int64_t stamp_ns = 0;
  std::map<std::string, std::array<double, 3>> joints;
  std::map<std::string, Bone> bones;
};
std::optional<BodyTurn> parse_body(std::string_view data);
// The turns of the last 1.5 s, oldest first, each with its age: a page message comes about once a second.
boost::json::array recent_turns(const std::deque<BodyTurn>& turns, int64_t now_ns);

struct PoseSample {
  int64_t stamp_ns = 0;
  Mat4d world_from_it = Mat4d::Identity();
  double sigma_m = 0.0, sigma_rad = 0.0;
};
std::optional<PoseSample> parse_head(std::string_view data);
std::optional<PoseSample> parse_ee(std::string_view data);

struct ConstellationSample {
  int64_t stamp_ns = 0, capture_ns = 0;
  std::string source;                     // measured | lost
  double sigma_m = 0.0;
  Corners corners, curved;                // curved: the same tags read as stickers on a curve
};
std::optional<ConstellationSample> parse_constellation(std::string_view data);

Corners transformed(const Mat4d& to_from, const Corners& corners);
// The JSON of /tatbot/constellation_overhead, with the corners of `sample` already in `frame`.
std::string constellation_message(const ConstellationSample& sample, const std::string& frame,
                                  const boost::json::array& body_turns);

// Row-major 6x6 (x y z rx ry rz) with the squared sigmas on its diagonal.
std::array<double, 36> make_covariance(double translation_sigma_m, double rotation_sigma_rad);

}  // namespace tatbot_bridge

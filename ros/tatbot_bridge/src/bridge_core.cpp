#include "tatbot_bridge/bridge_core.hpp"

#include <algorithm>
#include <boost/json/src.hpp>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <vector>

namespace tatbot_bridge {
namespace {
namespace json = boost::json;

const std::set<std::string_view> kBodyBones = {
    "Hips", "Chest", "Neck1", "Neck2", "Head", "HeadEnd", "LeftEye", "RightEye",
    "LeftArm", "LeftForeArm", "LeftHand", "LeftHandMiddle4", "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase",
    "RightArm", "RightForeArm", "RightHand", "RightHandMiddle4", "RightLeg", "RightShin", "RightFoot", "RightToeBase"};

void require(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(what);
}

template <int Rows, int Cols>
Eigen::Matrix<double, Rows, Cols, Eigen::RowMajor> matrix(const json::value& value) {
  const auto rows = json::value_to<std::array<std::array<double, Cols>, Rows>>(value);
  Eigen::Matrix<double, Rows, Cols, Eigen::RowMajor> out;
  for (int r = 0; r < Rows; ++r)
    for (int c = 0; c < Cols; ++c) out(r, c) = rows[r][c];
  require(out.allFinite(), "a number out of range");
  return out;
}

// ROS time has 31 bits of seconds.
int64_t stamp_ns(const json::value& value) {
  const auto ns = value.to_number<int64_t>();
  require(ns > 0 && ns / 1000000000 <= INT32_MAX, "not a time");
  return ns;
}

double sigma(const json::object& payload, const char* key, double fallback) {
  const auto* given = payload.if_contains(key);
  const double value = given && !given->is_null() ? given->to_number<double>() : fallback;
  require(std::isfinite(value) && value > 0.0, "a sigma that is not positive");
  return value;
}

// `read` on the envelope, or nothing when the message is not JSON, lacks a field or fails one of read's checks.
template <typename Read>
auto parsed(std::string_view data, Read read) -> std::optional<decltype(read(std::declval<const json::object&>()))> {
  try {
    const auto envelope = json::parse(data);
    return read(envelope.as_object());
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

Corners corners_of(const json::object& tags) {
  Corners out;
  for (const auto& [key, value] : tags) {
    int id = -1;
    const auto end = std::from_chars(key.data(), key.data() + key.size(), id);
    require(end.ec == std::errc{} && end.ptr == key.data() + key.size() && id >= 0 && id <= 586, "not a 36h11 tag id");
    out[id] = matrix<4, 3>(value);
  }
  return out;
}

json::object corners_json(const Corners& corners) {
  json::object out;
  for (const auto& [id, points] : corners) {
    json::array rows;
    for (int r = 0; r < 4; ++r) rows.push_back({points(r, 0), points(r, 1), points(r, 2)});
    out.emplace(std::to_string(id), std::move(rows));
  }
  return out;
}

}  // namespace

Mat4d matrix4(const json::value& rows) { return matrix<4, 4>(rows); }

std::optional<BodyTurn> parse_body(std::string_view data) {
  return parsed(data, [](const json::object& envelope) {
    const auto& payload = envelope.at("payload").as_object();
    const std::string schema(envelope.at("schema").as_string());
    require(schema.rfind("tatbot.body-pose/", 0) == 0 && payload.at("source") == "measured" &&
            payload.at("frame") == "world", "not a measured person");
    const auto names = json::value_to<std::vector<std::string>>(payload.at("joint_names"));
    const auto points = json::value_to<std::vector<std::array<double, 3>>>(payload.at("joints_m"));
    const auto& visible = payload.at("visible").as_array();
    require(points.size() == names.size() && visible.size() == names.size(), "joints without places");
    require(std::count(visible.begin(), visible.end(), json::value(true)) > 0, "no joint seen");
    BodyTurn turn;
    turn.stamp_ns = stamp_ns(envelope.at("stamp").at("wall_ns"));
    for (std::size_t i = 0; i < names.size(); ++i) {
      const auto& name = names[i];
      const bool seen = visible[i].as_bool(), side = name.rfind("Left", 0) == 0 || name.rfind("Right", 0) == 0;
      std::array<double, 3> at_mm;
      for (int k = 0; k < 3; ++k) at_mm[k] = std::round(points[i][k] * 1e4) / 10.0;   // to 0.1 mm
      if (seen && side && (name.find("Hand") != name.npos || name.find("ForeArm") != name.npos))
        turn.joints[name] = at_mm;
      if (kBodyBones.count(name)) turn.bones[name] = {at_mm, seen};
    }
    return turn;
  });
}

json::array recent_turns(const std::deque<BodyTurn>& turns, int64_t now_ns) {
  std::map<int64_t, const BodyTurn*> recent;
  for (const auto& turn : turns)
    if (turn.stamp_ns <= now_ns && now_ns - turn.stamp_ns <= 1500000000) recent[turn.stamp_ns] = &turn;
  json::array out;
  for (const auto& [taken_ns, turn] : recent) {
    json::object joints, bones;
    for (const auto& [name, at] : turn->joints) joints.emplace(name, json::value_from(at));
    for (const auto& [name, bone] : turn->bones)
      bones.emplace(name, json::array{bone.at[0], bone.at[1], bone.at[2], bone.seen ? 1 : 0});
    out.push_back(json::object{{"stamp_ns", taken_ns},
                               {"age_s", static_cast<double>((now_ns - taken_ns) / 1000000) / 1000.0},
                               {"joints", std::move(joints)},
                               {"bones", std::move(bones)}});
  }
  return out;
}

std::optional<PoseSample> parse_head(std::string_view data) {
  return parsed(data, [](const json::object& envelope) {
    const auto& payload = envelope.at("payload").as_object();
    require(envelope.at("schema") == "tatbot.head-pose/1" && payload.at("source") == "measured" &&
            payload.at("frame") == "world" && payload.at("motion_authority") == false, "not a measured head");
    PoseSample sample;
    sample.stamp_ns = stamp_ns(envelope.at("stamp").at("wall_ns"));
    sample.world_from_it = matrix4(payload.at("world_from_head"));
    require(sample.world_from_it.row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), 1e-5), "not a pose");
    sample.sigma_m = sigma(payload, "translation_sigma_m", 0.0012);
    sample.sigma_rad = sigma(payload, "rotation_sigma_rad", 0.009);
    return sample;
  });
}

std::optional<PoseSample> parse_ee(std::string_view data) {
  return parsed(data, [](const json::object& envelope) {
    const auto& estimate = envelope.at("payload").at("estimate").as_object();
    require(estimate.at("status") == "measured", "the end effector was not seen");
    PoseSample sample;
    sample.stamp_ns = stamp_ns(estimate.at("timestamp_ns"));
    sample.world_from_it = matrix4(estimate.at("world_from_ee"));
    sample.sigma_m = sigma(estimate, "translation_sigma_mm", 3.0) * 1e-3;
    return sample;
  });
}

std::optional<ConstellationSample> parse_constellation(std::string_view data) {
  return parsed(data, [](const json::object& envelope) {
    const auto& payload = envelope.at("payload").as_object();
    ConstellationSample sample;
    sample.source = payload.at("source").as_string();
    const bool measured = sample.source == "measured";
    require(envelope.at("schema") == kConstellationSchema && payload.at("frame") == "world" &&
            payload.at("motion_authority") == false && (measured || sample.source == "lost"), "not a sticker reading");
    sample.capture_ns = stamp_ns(payload.at("capture_ns"));
    sample.stamp_ns = stamp_ns(envelope.at("stamp").at("wall_ns"));
    sample.sigma_m = sigma(payload, "sigma_m", 0.0012);
    sample.corners = corners_of(payload.at("corners_world").as_object());
    require(sample.corners.empty() != measured, "a reading without corners, or a lost one with some");
    const auto* curved = payload.if_contains("curved");
    if (!measured || !curved || !curved->is_object()) return sample;
    // A second reading of the same stickers: one that does not parse is left out, and the first still counts.
    for (const auto& [key, reading] : curved->get_object()) {
      try {
        sample.curved.merge(corners_of({{key, reading.at("corners_world")}}));
      } catch (const std::exception&) {
      }
    }
    return sample;
  });
}

Corners transformed(const Mat4d& to_from, const Corners& corners) {
  Corners out;
  for (const auto& [id, points] : corners)
    out[id] = (points * to_from.topLeftCorner<3, 3>().transpose()).rowwise() +
              to_from.topRightCorner<3, 1>().transpose();
  return out;
}

std::string constellation_message(const ConstellationSample& sample, const std::string& frame,
                                  const json::array& body_turns) {
  json::object out{{"schema", kConstellationSchema}, {"stamp_ns", sample.stamp_ns},
                   {"capture_ns", sample.capture_ns}, {"frame", frame},
                   {"source", sample.source},         {"sigma_m", sample.sigma_m},
                   {"corners", corners_json(sample.corners)}};
  if (!sample.curved.empty()) out["curved"] = corners_json(sample.curved);
  if (!body_turns.empty()) out["body"] = {{"turns", body_turns}};
  return json::serialize(out);
}

std::array<double, 36> make_covariance(double translation_sigma_m, double rotation_sigma_rad) {
  std::array<double, 36> cov{};
  for (int i = 0; i < 3; ++i) {
    cov[7 * i] = translation_sigma_m * translation_sigma_m;
    cov[7 * (i + 3)] = rotation_sigma_rad * rotation_sigma_rad;
  }
  return cov;
}

}  // namespace tatbot_bridge

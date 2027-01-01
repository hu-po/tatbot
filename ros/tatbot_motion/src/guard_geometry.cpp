#include "tatbot_motion/guard_geometry.hpp"

#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace tatbot_motion {
namespace {

std::optional<double> field(const YAML::Node& sheet, const char* key) {
  auto value = sheet[key];
  if (!value || value.IsNull()) return {};
  const double number = value.as<double>();
  if (!std::isfinite(number)) throw std::invalid_argument(std::string("non-finite ") + key);
  return number;
}

void unique_fields(const YAML::Node& mapping, const std::string& id) {
  std::set<std::string> keys;
  for (const auto& entry : mapping) {
    const auto key = entry.first.as<std::string>();
    if (!keys.insert(key).second) throw std::invalid_argument(id + ": duplicate field " + key);
  }
}

double positive(double value) {
  if (!std::isfinite(value) || value <= 0.) throw std::invalid_argument("cap dimensions must be finite positive metres");
  return value;
}

Eigen::Vector3d point(const Eigen::Matrix4d& pose, const Eigen::Vector3d& p) {
  return (pose.col(0) * p.x() + pose.col(1) * p.y() + pose.col(2) * p.z() + pose.col(3)).head<3>();
}

}  // namespace

MotionTool MotionTool::load(const std::string& repo, const std::string& id, std::optional<double> measured) {
  if (id.empty() || id.find('/') != std::string::npos) throw std::invalid_argument("expected a fitted tool id");
  const auto path = std::filesystem::path(repo) / "config/tools" / (id + ".yaml");
  std::ifstream file(path);
  if (!file) throw std::invalid_argument("unknown tool '" + id + "': no " + path.string());
  std::ostringstream text;
  text << file.rdbuf();
  return from_sheet(id, text.str(), measured);
}

MotionTool MotionTool::from_sheet(const std::string& id, const std::string& yaml,
                                  std::optional<double> measured_reach_mm) {
  MotionTool tool;
  try {
    const auto sheets = YAML::LoadAll(yaml);
    if (sheets.size() != 1 || !sheets.front().IsMap())
      throw std::invalid_argument(id + ": expected one tool datasheet");
    const auto& data = sheets.front();
    unique_fields(data, id);
    if (data["schema_version"].as<int>() != 2 || data["tool_id"].as<std::string>() != id)
      throw std::invalid_argument(id + ": expected matching schema-2 tool datasheet");
    const auto profile = data["profile"];
    if (!profile.IsSequence() || profile.size() < 2)
      throw std::invalid_argument(id + ": profile needs at least two [z, radius] samples");
    for (const auto& sample : profile) {
      if (!sample.IsSequence() || sample.size() != 2)
        throw std::invalid_argument(id + ": expected a [z, radius] profile sample");
      const auto z = sample[0].as<double>(), radius = sample[1].as<double>();
      if (!std::isfinite(z) || (!tool.profile.empty() && z <= tool.profile.back().first))
        throw std::invalid_argument(id + ": profile z values must strictly increase (tip last)");
      if (!std::isfinite(radius) || radius <= 0.)
        throw std::invalid_argument(id + ": profile radii must be positive");
      tool.profile.emplace_back(z, radius);
    }
    auto& pen = tool.pen;
    pen.name = id;
    if (auto stroke = field(data, "stroke_mm")) pen.stroke_m = *stroke / 1000.;
    if (auto tip = field(data, "tip_out_at_top_mm")) pen.tip_out_at_top_m = *tip / 1000.;
    pen.fade_lift_mm = field(data, "fade_lift_mm");
    // Keep the stroke limits of the datasheet reader for native consumers of a snapshot.
    if (pen.stroke_m && !(*pen.stroke_m > 0. && *pen.stroke_m <= .006))
      throw std::invalid_argument(id + ": stroke_mm must be in (0, 6]");
    if (pen.tip_out_at_top_m && std::abs(*pen.tip_out_at_top_m) > .006)
      throw std::invalid_argument(id + ": tip_out_at_top_mm must be within +-6 mm");
    if (pen.fade_lift_mm && !(*pen.fade_lift_mm > 0. && *pen.fade_lift_mm <= 4.))
      throw std::invalid_argument(id + ": fade_lift_mm must be in (0, 4]");
    const auto calibration = data["calibration"];
    if (calibration && calibration.IsMap()) {
      unique_fields(calibration, id);
      pen.tube_end = calibration["contact_reference"].as<std::string>("") == "tube_end";
    }
    tool.needleless = data["needleless"].as<bool>(false);
    // Hover clearance uses raw reach regardless of the contact reference.
    // Only a tube-end ride uses it to adjust the stroke height in pen_down.
    if (measured_reach_mm && (!std::isfinite(*measured_reach_mm) || *measured_reach_mm <= 0.))
      throw std::invalid_argument(id + ": invalid measured needle reach");
    pen.measured_reach = measured_reach_mm.has_value();
    pen.needle_reach_mm = measured_reach_mm ? measured_reach_mm : field(data, "needle_reach_mm");
  } catch (const YAML::Exception& error) {
    throw std::invalid_argument(id + ": invalid tool geometry: " + error.what());
  }
  return tool;
}

std::vector<StationZone> rinse_zones(const std::string& slot, const Eigen::Matrix4d& base_from_rinse,
                                     const Eigen::Matrix4d& cup, const Eigen::Matrix4d& tag,
                                     double height, double diameter, double flare, double deck_radius) {
  return {{slot, point(base_from_rinse * cup, {0., 0., height}), diameter / 2. + flare, true},
          {"rinse_tag", (base_from_rinse * tag).topRightCorner<3, 1>(), deck_radius, true}};
}

std::vector<StationRim> cap_rims(const std::vector<CapSupport>& caps, const Eigen::Matrix4d& base_from_palette) {
  std::vector<StationRim> out;
  const auto rotation = base_from_palette.topLeftCorner<3, 3>();
  for (const auto& cap : caps) {
    const auto& frame = cap.palette_from_floor;
    const double height = cap.present ? positive(cap.height_m) + cap.seat_m : 0.;
    const double lateral = (rotation * frame.col(2).head<3>()).head<2>().norm();
    const double radius = positive(cap.diameter_m) / 2.;
    const Eigen::Vector3d centre = point(frame, {0., 0., height}) + rotation.row(2).transpose() * (radius * lateral);
    out.emplace_back(cap.slot, centre, radius + height * lateral);
  }
  return out;
}

std::vector<StationRim> camera_mount(const PaletteFrames& frames) {
  auto camera = frames.find("palette_camera");
  if (camera == frames.end()) return {};
  // The camera sphere misses the plate and post behind the lens.
  return {{"palette_camera_mount", camera->second + Eigen::Vector3d(.019, 0., .023), .0235}};
}

std::vector<StationZone> palette_zones(const PaletteGeometry& palette, const Eigen::Matrix4d& pose,
                                       const std::vector<StationRim>& rims) {
  const auto& frames = palette.frames;
  auto require = [&](const std::string& name) -> const Eigen::Vector3d& {
    auto it = frames.find(name);
    if (it == frames.end()) throw std::invalid_argument(palette.source + ": missing station keep-out frames ['" + name + "']");
    return it->second;
  };
  std::vector<StationZone> out;
  if (frames.count("palette_camera"))
    out.emplace_back("palette_camera", point(pose, frames.at("palette_camera")), .022, false);
  // The e-stop's origin is its panel. Centre the envelope halfway down the housing.
  out.emplace_back("palette_estop", point(pose, require("palette_estop") - Eigen::Vector3d(0., 0., .0262)), .040, false);
  out.emplace_back("palette_tag", point(pose, require("palette_tag")), .045, false);
  // Enclose both the nominal and measured ball positions, whichever part moved.
  const double pad = palette.measured_ball ? (*palette.measured_ball - require("palette_probe_ball")).norm() : 0.;
  auto posts = camera_mount(frames);
  posts.emplace_back("probe_body", Eigen::Vector3d(0., 0., .030), .0175 + pad);
  posts.emplace_back("probe_collar", Eigen::Vector3d(0., 0., .033), .005 + pad);
  posts.insert(posts.end(), rims.begin(), rims.end());
  for (const auto& [name, centre, radius] : posts)
    out.emplace_back(name, point(pose, centre), radius, true);
  return out;
}

ObstacleBatch station_obstacles(const std::vector<StationZone>& zones, const Eigen::Matrix4d& world_from_base,
                                double table_z) {
  ObstacleBatch out;
  for (const auto& [name, centre, radius, post] : zones) {
    const auto kind = post ? ObstacleSpec::Kind::Post : ObstacleSpec::Kind::Sphere;
    ObstacleSpec part{name, kind, centre, Eigen::VectorXd::Constant(1, radius)};
    if (post) part.height = std::max(centre.z() - table_z, .001);
    out.parts.push_back(std::move(part));
  }
  return out.placed(world_from_base);
}

std::optional<Eigen::Matrix4d> square_to_palette(const Eigen::Matrix4d& pose, const std::optional<Eigen::Vector3d>& ball) {
  const Eigen::Vector3d up = pose.col(2).head<3>();
  if (!(up.norm() > 1e-12 && up.normalized().z() > 1e-9 - 1.0)) throw std::invalid_argument("the palette's pose is upside down, or no pose");
  const Eigen::Matrix3d lean = Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d::UnitZ(), up).toRotationMatrix();
  if (lean == Eigen::Matrix3d::Identity()) return {};
  if (!ball) throw std::invalid_argument("a tilted palette needs its probe ball centre");
  Eigen::Matrix4d square = Eigen::Matrix4d::Identity();
  square.topLeftCorner<3, 3>() = lean;
  square.topRightCorner<3, 1>() = *ball - lean * *ball;
  return square;
}

ObstacleBatch station_guard(const PaletteGeometry& palette, const Eigen::Matrix4d& pose, const std::optional<Eigen::Vector3d>& ball,
                           const Eigen::Matrix4d& world_from_base, const std::vector<StationZone>& rinse) {
  const auto square = square_to_palette(pose, ball);
  const Eigen::Matrix4d level = square ? square->inverse() * pose : pose;
  const auto zones = palette_zones(palette, level, cap_rims(palette.caps, level));
  auto out = station_obstacles(zones, square ? world_from_base * *square : world_from_base, level(2, 3));
  for (auto& part : out.parts) part.touch_probe = part.name == "probe_collar" || part.name == "probe_body";
  auto holder = station_obstacles(rinse, world_from_base, pose(2, 3));
  out.parts.insert(out.parts.end(), holder.parts.begin(), holder.parts.end());
  return out;
}

}  // namespace tatbot_motion

#pragma once

#include "tatbot_motion/obstacles.hpp"
#include "tatbot_motion/stroke_inputs.hpp"

#include <map>
#include <tuple>

namespace tatbot_motion {

// Motion's fields from the same fitted datasheet as the validated robot
// description. The owner supplies the effective id after cartridge selection.
struct MotionTool {
  std::vector<std::pair<double, double>> profile;
  PenTool pen;
  bool needleless = false;

  static MotionTool load(const std::string& repo, const std::string& id,
                         std::optional<double> measured_reach_mm = {});
  static MotionTool from_sheet(const std::string& id, const std::string& yaml,
                               std::optional<double> measured_reach_mm = {});
};

using PaletteFrames = std::map<std::string, Eigen::Vector3d>;
using StationRim = std::tuple<std::string, Eigen::Vector3d, double>;
using StationZone = std::tuple<std::string, Eigen::Vector3d, double, bool>;

struct CapSupport {
  std::string slot;
  Eigen::Matrix4d palette_from_floor;
  double diameter_m, height_m, seat_m;
  bool present;
};

struct PaletteGeometry {
  PaletteFrames frames;
  std::vector<CapSupport> caps;
  std::optional<Eigen::Vector3d> measured_ball;
  std::string source;
};

std::vector<StationZone> rinse_zones(const std::string& slot, const Eigen::Matrix4d& base_from_rinse,
                                     const Eigen::Matrix4d& cup, const Eigen::Matrix4d& tag,
                                     double height, double diameter, double flare, double deck_radius);
std::vector<StationRim> cap_rims(const std::vector<CapSupport>& caps, const Eigen::Matrix4d& base_from_palette);
std::vector<StationRim> camera_mount(const PaletteFrames& frames);
std::vector<StationZone> palette_zones(const PaletteGeometry& palette, const Eigen::Matrix4d& base_from_palette,
                                       const std::vector<StationRim>& rims);
ObstacleBatch station_obstacles(const std::vector<StationZone>& zones, const Eigen::Matrix4d& world_from_base,
                                double table_z);
std::optional<Eigen::Matrix4d> square_to_palette(const Eigen::Matrix4d& base_from_palette, const std::optional<Eigen::Vector3d>& ball);

// Palette posts lean with the observed palette around the ball. Separate
// rinse-holder zones remain vertical in the arm base.
ObstacleBatch station_guard(const PaletteGeometry& palette, const Eigen::Matrix4d& base_from_palette,
                           const std::optional<Eigen::Vector3d>& ball, const Eigen::Matrix4d& world_from_base,
                           const std::vector<StationZone>& rinse);

}  // namespace tatbot_motion

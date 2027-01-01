#pragma once
// One cap entry: how deep, on which axis, and what must hold at every planned knot and at every measured pose.
#include "palette.hpp"
#include "tatbot_motion/collision_native.hpp"
#include "tatbot_motion/dip_sensor.hpp"

namespace tatbot::native {
struct DipSettings {                                  // a resource's `dip`, m and s
  double hover_m = 0.0, speed_m_s = 0.0, above_ink_m = 0.0, dwell_s = 0.0, wall_margin_m = 0.0, drain_s = 0.0, drain_above_rim_m = 0.0;
};
struct Depths { double dwell_m, drain_m, hover_m, slack_m, least_level_m; };   // of the tip over the cap's support, along its axis
// Refused: the ink does not meet the needles, the needles would meet the floor, or the tool does not fit the bore.
Depths depths(const Cap& cap, const DipSettings& dip, double level_m, const tatbot_motion::MotionTool& tool);

enum class Leg { approach, descend, dwell, drain, retract, back };
const char* name(Leg leg);                            // in the ledger

class Dip {
 public:
  Dip(std::shared_ptr<const Rig> rig, const Scene& scene, const Palette& palette, const Palette::Aim& aim, const Cap& cap,
      const Depths& depths);
  Pose at(double height_m) const;                     // the tip there on the cap's axis, tool down, turned as the station was touched
  Eigen::Vector3d axis() const { return base_from_cap_.block<3, 1>(0, 2); }
  double height(const Pose& tip) const, off(const Pose& tip) const;   // over the support; beside the axis
  double crossing_z() const { return crossing_z_; }   // base z of the tip where it goes over the palette
  // The arm's bodies 10 mm off everything on the palette, the tool off all of it but this cap, inside the bore and over its
  // floor, the needles over every other rim. `stage`: a name that DipEnvelope knows. Refused when a planned knot is not so.
  void planned(const std::string& stage, const Motion& motion) const;
  std::shared_ptr<tatbot_motion::DipSensor> watch(const std::string& stage, const Motion& motion) const;   // the same, as it moves
  std::optional<std::string> ended(Leg leg, const Pose& tip) const;   // why the measured tip is not where that leg ends
 private:
  std::shared_ptr<const Rig> rig_;
  std::shared_ptr<const tatbot_motion::NativeCollisionScene> scene_;
  Pose base_from_cap_, cap_from_base_;
  Eigen::Matrix3d heading_;
  Cap cap_;
  Depths depths_;
  std::vector<tatbot_motion::ObstaclePart> parts_;
  std::vector<tatbot_motion::StationRim> rims_;
  double top_z_ = 0.0, crossing_z_ = 0.0, reach_m_ = 0.0;
  Eigen::Vector3d needle_axis_;                       // the needles', in the tip's frame
};
}  // namespace tatbot::native

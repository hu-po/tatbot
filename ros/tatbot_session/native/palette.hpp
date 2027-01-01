#pragma once
// The palette on the rig, from its files: its shape, its caps, what is in them, and where the station touch says it stands.
#include <map>
#include "scene.hpp"

namespace tatbot::native {
struct Cap {                                          // heights over its support, along its axis, m
  std::string slot;
  Pose station_from_cap = Pose::Identity();           // on the palette's root, or the rinse holder's
  bool in_holder = false;
  double floor_m = 0.0, rim_m = 0.0, bore_m = 0.0;    // the inner floor, the rim, the bore's radius
};
struct Filled { std::string ink; bool present = false; std::optional<double> level_m; };   // over the inner floor

class Palette {
 public:
  // The one fitted by hand, else the one that serves the fitted tool's kind. Refused: its files say something impossible.
  static Palette fitted(const Rig& rig);
  const std::string& revision() const { return revision_; }
  const tatbot_motion::PaletteGeometry& shape() const { return shape_; }   // every cap counts as standing in its slot: the taller shape
  std::vector<tatbot_motion::StationZone> holder(const std::optional<Pose>& base_from_rinse) const;
  Cap cap(const std::string& slot) const;
  std::optional<Filled> filled(const std::string& slot) const;             // config/palette_load.yaml, as it is now
  void lowered(const std::string& slot, double level_m) const;             // written there, by rename

  // Where a dip has to look for the caps: by the station touch, never by the camera alone. The fix gives the turn and says
  // whether the palette moved since. Refused: touch the station again.
  struct Aim { Station at; Eigen::Matrix3d heading; std::string said; };   // heading: base from tip, as the station was touched
  Aim aimed(const Rig& rig, const Station& fix) const;
  // As much of it as holds before there is a fix: the touch is this arm's, this machine's, with these joints and this tip.
  std::optional<std::string> untouched(const Rig& rig) const;
 private:
  std::string repo_, revision_;
  tatbot_motion::PaletteGeometry shape_;
  std::map<std::string, Cap> caps_;
  Pose rinse_cup_ = Pose::Identity(), rinse_tag_ = Pose::Identity();
  double rinse_height_m_ = 0.0, rinse_diameter_m_ = 0.0;
};
}  // namespace tatbot::native

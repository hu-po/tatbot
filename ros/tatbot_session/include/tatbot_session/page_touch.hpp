#pragma once

#include <Eigen/Core>
#include <optional>
#include <vector>

namespace tatbot_session {

// Inputs and lengths are measured along the page prior's normal, in metres.
struct TouchStart {
  double above;
  std::vector<double> turns;
};

struct TouchPolicy {
  double start_above = 0.010;
  double known_above = 0.004;
  double confirm_back = 0.003;
  double confirm_turn_deg = 20.;
  double known_band = 0.003;
  double confirm_tol = 0.0025;
  int confirm_trips = 6;
  TouchStart start(const std::vector<double>& trips, int tries, std::optional<double> known,
                   std::optional<double> face) const;
};

double face_start(std::optional<double> standoff, double first, double next,
                  const std::vector<double>& met);
// How far a touch goes down from `above`. Over a gel pad it ends half way through it, before the bare skin: under the highest its
// other touches found it, `met`, or under where the cameras put it.
double touch_travel(double maximum, double above, double pad, const std::vector<double>& met);

struct ContactVerdict {
  bool lost = false;
  bool in_air = false;
  bool counted = false;
  bool refused = false;
  bool repeated = false;
  std::optional<double> level;
  std::vector<double> trips;
};

// One spot. The ultrasound picture belongs to the instant of the trip, before
// recording the wrist snapshot. Lack of a picture is distinct from no coupling.
struct ContactEvidence {
  std::vector<double> trips;
  std::vector<double> seen;
  std::vector<double> coupled;
  std::vector<double> air;
  void add(double height, std::optional<bool> skin);
  bool first_contact(double band, const std::vector<double>& met) const;
  ContactVerdict judge(const TouchPolicy& policy, std::optional<double> known,
                       const std::optional<std::vector<double>>& met) const;
};

}  // namespace tatbot_session

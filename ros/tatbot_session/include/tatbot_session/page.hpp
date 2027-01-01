#pragma once

#include <Eigen/Core>
#include <optional>
#include <utility>
#include <vector>

namespace tatbot_session {

// A primary measurement may be supplemented by an independent set of frames
// used only to guide the next approach. Distances are in metres along the normal.
struct GaugeReading {
  double height;
  std::vector<double> heights;
  double spread;
  std::optional<Eigen::Vector3d> point;
  double disagreement() const;
};

struct GaugePolicy {
  double above;
  double spread_limit;
  double height_tolerance;
  double aim_tolerance;
  double high_accept;
  bool curved;
  bool allow_high_noise;
  bool high_noisy(const GaugeReading& obs) const;
  bool skip_watch(const GaugeReading& obs, int height_step) const;
};

// After a lift the skin rose with the pen. That is the pen's own collar, or skin that came up: these pictures cannot say which.
bool collar_reflection(const GaugeReading& previous, const GaugeReading& current,
                       const Eigen::Vector3d& normal, double lift);

struct GaugeStep {
  double distance = 0.0;
  double nearest = 0.0;
};
GaugeStep gauge_step(const GaugePolicy& policy, const GaugeReading& obs,
                     std::optional<double> aim, double down_cap);

// Where the pen looks next at one place. Each observe() takes one look and says whether another is needed, at `stand`.
class GaugeApproach {
 public:
  // What is known when a look after a lift gives no reading. still: the sheet was seen to lie still meanwhile. collar: that,
  // and the look saw the pen's own collar (collar_reflection).
  enum class Blind { unknown, still, collar };
  // `blind_room`: how far under `hover` it may look with no reading to go by. 0: not at all.
  GaugeApproach(GaugePolicy policy, double hover, double margin, double max_step, int down_steps, double blind_room);
  // With nothing read after a lift the skin of the look before still counts, and the pen goes back down half of the lift.
  // Only when that look was the pen's own collar, on a sheet that lies still, does it go lower than it has been.
  bool observe(const std::optional<GaugeReading>& obs, Blind blind = Blind::unknown);

  double stand;
  int attempt = 0;
  double lift = 0.0;
  std::optional<double> aim;
  GaugeStep step;

 private:
  GaugePolicy policy_;
  double hover_;
  double max_step_;
  double margin_;
  double blind_room_;
  int down_steps_;
  int remaining_;
  bool doubtful_ = false;   // the last reading was close, and no two of its heights agreed: the collar reads like that
  bool done_ = false;
};

std::pair<double, double> height_record(const std::vector<double>& heights);

}  // namespace tatbot_session

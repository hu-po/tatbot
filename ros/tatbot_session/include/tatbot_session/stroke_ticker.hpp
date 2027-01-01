#pragma once

#include <Eigen/Core>
#include <optional>
#include <vector>

namespace tatbot_motion {
struct DispatchModel;
struct StrokeSurface;
}  // namespace tatbot_motion

namespace tatbot_session {

struct StrokeObservation {
  double stamp;
  Eigen::VectorXd joints;
  double arc;
};

// The ledger records the measured TCP in the page plane for stopping strokes,
// or the normal foot in the page chart for flight over a measured surface.
// Ride offsets and print corrections do not transform a measured point.
struct StrokeSample {
  double stamp, arc;
  Eigen::Vector2d xy;
};

std::vector<StrokeSample> project_stroke_samples(const std::vector<StrokeObservation>& observations,
                                                const tatbot_motion::DispatchModel& model,
                                                const Eigen::Matrix4d& page_from_base,
                                                const tatbot_motion::StrokeSurface* surface = nullptr);

struct StrokeInterruption {
  bool finished;
  double arc_m;         // the full design length of a finished one
};

// Draw indices belong to the dispatched plan, but a mid-goal trim may
// replace the sent trajectory. Only sample the TCP for visited draw knots.
class InterruptedStroke {
 public:
  using Phases = Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 1>;
  using Tips = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
  InterruptedStroke(Eigen::Ref<const Phases> phase, Eigen::Index draw, Eigen::Index reached);
  bool needs_tcp() const { return !visited_.empty(); }
  void observe(Eigen::Ref<const Tips> sent_tip, const Eigen::Vector3d& tcp);
  StrokeInterruption resolve(Eigen::Ref<const Eigen::VectorXd> sent_arc, double length_m, std::optional<Eigen::Index> finish_knot,
                             std::optional<double> reapproach_m) const;

 private:
  std::vector<Eigen::Index> visited_;
  bool past_draw_;
  std::optional<Eigen::Index> witness_;
};
}  // namespace tatbot_session

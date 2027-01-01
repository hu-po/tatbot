#include "tatbot_motion/solver.hpp"

#include <iomanip>
#include <sstream>

namespace tatbot_motion {

void SolveResult::reject_joint(const ClikTrackOutput& track, const Eigen::VectorXd& start,
                               const Eigen::VectorXd& lower, const Eigen::VectorXd& upper) {
  const int j = track.error_joint;
  std::ostringstream msg;
  msg << "joint " << joint_names.at(j);
  if (track.status == 1) {
    msg << " is non-finite at sample " << track.error_sample;
    refusal = SolveRefusal{SolveFailure::NonfiniteJoint, msg.str(), track.error_sample, j};
    return;
  }
  msg << " reaches its guarded limit at sample " << track.error_sample << ": " << std::fixed << std::setprecision(4)
      << "planned " << track.error_val << " rad from start " << start[j] << " rad "
      << "(guarded [" << track.guarded_lower << ", " << track.guarded_upper << "] rad, "
      << "URDF [" << lower[j] << ", " << upper[j] << "] rad)";
  refusal = SolveRefusal{SolveFailure::JointLimit, msg.str(), track.error_sample, j};
}

void SolveResult::reject_speed(int tries, const std::map<std::string, double>& over) {
  std::ostringstream msg;
  msg << "joint speed stays over its cap after " << tries << " slow-downs: {" << std::setprecision(17);
  for (auto it = over.begin(); it != over.end(); ++it) {
    if (it != over.begin()) msg << ", ";
    msg << "'" << it->first << "': " << it->second;
  }
  msg << "}";
  refusal = SolveRefusal{SolveFailure::JointSpeed, msg.str()};
}

void SolveResult::check_tracking(const SolveConfig& config) {
  // Both limits are inclusive. Position takes precedence even if the orientation peak came earlier.
  if (tip.value > config.max_tip) {
    std::ostringstream msg;
    msg << std::fixed << std::setprecision(2) << "the tip trails its reference by " << tip.value * 1e3
        << " mm at t=" << tip.row * config.dt << " s";
    refusal = SolveRefusal{SolveFailure::TipTracking, msg.str(), tip.row};
  } else if (axis.value > config.max_axis) {
    std::ostringstream msg;
    msg << std::fixed << std::setprecision(4) << "the tool axis lags its reference by " << axis.value
        << " rad at t=" << std::setprecision(2) << axis.row * config.dt << " s";
    refusal = SolveRefusal{SolveFailure::AxisTracking, msg.str(), axis.row};
  }
}

void SolveResult::reject_depth(const DepthBoundError& error) {
  refusal = SolveRefusal{SolveFailure::DepthBound, error.what()};
  // The depth check runs on resampled TCP positions. Never expose a refused trajectory to a caller.
  times.resize(0);
  phase.resize(0);
  arc.resize(0);
  knots = {};
}

void StrokeResult::resolve_ends(StrokeEnds& ends) const {
  if (!refused_flight) return;
  ends.start = ends.end = false;
  ends.why.push_back("both ends stop: the flying plan was refused (" + refused_flight->message + ")");
}

}  // namespace tatbot_motion

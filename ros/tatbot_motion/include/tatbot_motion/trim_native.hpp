#pragma once

#include <optional>
#include <tuple>
#include "tatbot_motion/plan_native.hpp"

namespace tatbot_motion {

using TrimValues = std::vector<TrimRamp>;
TrimRamp trim_ramp(double at, double target, double start, const TrimValues& ramps, double speed,
                   double minimum, double peak, std::optional<double> by);
std::optional<double> slow_from(const Eigen::VectorXd& times, const RowMatX3d& tips,
                                const RowMatX3d& axes, const Eigen::VectorXi& down, double final);
using Trimmed = std::tuple<RowMatXd, RowMatXd, RowMatX3d>;
Trimmed compose_trim(const Eigen::VectorXd& times, const RowMatXd& q, const RowMatXd& qd,
                     const RowMatXd& slope, const RowMatX3d& tips, const RowMatX3d& axes,
                     double start, const TrimValues& ramps);

// The initial controller goal and its clearance check must use the same
// ramp, including a constant nonzero start below the change threshold.
struct DispatchTrim {
  double start_m, target_m;
  bool changes() const;
  std::pair<Trimmed, TrimValues> compose(
      const Eigen::VectorXd& times, const LegIds& phase, const RowMatXd& q, const RowMatXd& qd,
      const RowMatXd& slope, const RowMatX3d& tips, const RowMatX3d& axes,
      Eigen::Index descend, double final_m, double speed_m_s, double min_s) const;
};

using Dwell = std::tuple<Eigen::VectorXi, Eigen::VectorXd, RowMatXd>;
Dwell hold_knots(const Eigen::VectorXd& times, const RowMatXd& qd, int first, int stop, double span, double dt);

}  // namespace tatbot_motion

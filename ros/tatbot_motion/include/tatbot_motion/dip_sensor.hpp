#pragma once

#include <Eigen/Core>
#include <optional>
#include <string>

namespace tatbot_motion {

// Borrowed during a driver's synchronous poll. The bound holder retains the
// kinematics and scene for the whole phase, including cancellation.
class DipSensor {
 public:
  virtual ~DipSensor() = default;
  virtual void sample(size_t index, const Eigen::VectorXd& measured) = 0;
  virtual const std::optional<std::string>& fault() const = 0;
};

}  // namespace tatbot_motion

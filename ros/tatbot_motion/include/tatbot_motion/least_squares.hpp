#pragma once

#include <Eigen/Core>

namespace tatbot_motion {

// Minimum-norm fit with the same relative rank cutoff as numpy.linalg.lstsq(rcond=None).
Eigen::VectorXd least_squares(const Eigen::MatrixXd& design, const Eigen::VectorXd& values);

}  // namespace tatbot_motion

#include "tatbot_motion/least_squares.hpp"

#include <Eigen/SVD>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace tatbot_motion {

Eigen::VectorXd least_squares(const Eigen::MatrixXd& design, const Eigen::VectorXd& values) {
  if (design.size() == 0 || design.rows() != values.size() ||
      !design.allFinite() || !values.allFinite()) {
    throw std::invalid_argument("least squares requires a finite nonempty system with matching rows");
  }
  // Thin factors require dynamic columns in Eigen. The default rank threshold
  // uses the smaller dimension and amplifies noise on long, narrow point sets.
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(design, Eigen::ComputeThinU | Eigen::ComputeThinV);
  if (svd.info() != Eigen::Success) {
    throw std::runtime_error("least squares decomposition failed");
  }
  const auto size = static_cast<double>(std::max(design.rows(), design.cols()));
  svd.setThreshold(size * std::numeric_limits<double>::epsilon());
  return svd.solve(values);
}

}  // namespace tatbot_motion

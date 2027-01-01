#pragma once

#include <Eigen/Core>
#include <array>
#include <boost/json.hpp>
#include <stdexcept>
#include <string>

namespace tatbot_motion {

// A matrix as our JSON files keep it, a list of rows. Throws on another size and on a number out of range.
template <int Rows, int Cols>
Eigen::Matrix<double, Rows, Cols> json_matrix(const boost::json::value& rows) {
  const auto read = boost::json::try_value_to<std::array<std::array<double, Cols>, Rows>>(rows);
  Eigen::Matrix<double, Rows, Cols> out;
  if (read)
    for (int i = 0; i < Rows; ++i) out.row(i) = Eigen::Map<const Eigen::RowVector<double, Cols>>((*read)[i].data());
  if (!read || !out.allFinite())
    throw std::invalid_argument("not a finite " + std::to_string(Rows) + "x" + std::to_string(Cols) + " matrix");
  return out;
}

}  // namespace tatbot_motion

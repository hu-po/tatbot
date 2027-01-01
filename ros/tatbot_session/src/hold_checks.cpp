#include "tatbot_session/hold_checks.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace tatbot_session {
namespace {
std::string mm(double metres) {
  char out[24];
  std::snprintf(out, sizeof out, "%.1f mm", std::abs(metres) * 1e3);
  return out;
}

double width(const std::vector<Eigen::Vector2d>& points) {   // across the line that lies best through them
  Eigen::MatrixX2d xy(points.size(), 2);
  for (std::size_t i = 0; i < points.size(); ++i) xy.row(Eigen::Index(i)) = points[i].transpose();
  xy.rowwise() -= xy.colwise().mean().eval();
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> axes(xy.transpose() * xy);
  const Eigen::VectorXd across = xy * axes.eigenvectors().col(0);
  return across.maxCoeff() - across.minCoeff();
}
}  // namespace

std::optional<std::string> holds_missing(const std::vector<Eigen::Vector2d>& planned, const std::vector<Eigen::Vector2d>& read) {
  const int n = int(planned.size()), good = int(read.size());
  const int needed = n <= 2 ? n : n == 3 ? 2 : std::max(3, int(std::ceil(0.6 * n)));
  if (good < needed) return "only " + std::to_string(good) + " of " + std::to_string(n) + " holds read any skin";
  if (good < 3 || good == n) return std::nullopt;
  const double wide = width(planned);
  if (wide >= 0.005 && width(read) < std::min(0.004, 0.5 * wide)) return "the holds that read skin lie on one line";
  return std::nullopt;
}

std::optional<std::string> holds_apart(const std::vector<Eigen::Vector3d>& on_page) {
  for (std::size_t i = 0; i < on_page.size(); ++i)
    for (std::size_t k = 0; k < i; ++k) {
      const Eigen::Vector3d between = on_page[i] - on_page[k];
      const double aside = between.head<2>().norm();
      if (std::abs(between.z()) > 0.005 + 1.25 * aside)
        return "two holds " + mm(aside) + " from each other read the skin " + mm(between.z()) + " apart in height";
    }
  return std::nullopt;
}

std::optional<std::string> hold_astray(const std::vector<Eigen::Vector3d>& on_page, const std::vector<double>& missed) {
  if (on_page.size() < 3) return std::nullopt;
  for (std::size_t i = 0; i < on_page.size(); ++i) {
    double nearest = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < on_page.size(); ++k)
      if (k != i) nearest = std::min(nearest, (on_page[k] - on_page[i]).head<2>().norm());
    if (std::abs(missed.at(i)) > 0.008 + 0.35 * nearest) return "one hold lies " + mm(missed[i]) + " off the skin that the others read";
  }
  return std::nullopt;
}

}  // namespace tatbot_session

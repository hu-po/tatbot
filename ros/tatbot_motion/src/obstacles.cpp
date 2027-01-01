#include "tatbot_motion/obstacles.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace tatbot_motion {
namespace {

double dimension(const std::string& prefix, const char* field, double value, bool allow_zero = false) {
  if (!std::isfinite(value) || value < 0. || (!allow_zero && value == 0.))
    throw std::invalid_argument(prefix + " has " + field + " " + std::to_string(value) + ", not a finite " +
                                (allow_zero ? "non-negative" : "positive") + " number");
  return value;
}

double allowance(const KeepoutSpec& row, const std::string& prefix, bool inflate) {
  const double margin = dimension(prefix, "safety_margin_m", row.safety_margin_m, true);
  double growth = inflate ? margin : 0.;
  if (row.name.rfind("overhead/", 0) == 0) {
    if (row.uncertainty_m.empty()) throw std::invalid_argument(prefix + " needs uncertainty_m");
    for (double value : row.uncertainty_m) dimension(prefix, "uncertainty_m", value, true);
    growth += *std::max_element(row.uncertainty_m.begin(), row.uncertainty_m.end());
  }
  return growth;
}

Eigen::Matrix3d orientation(const Eigen::Vector3d& rpy) {
  // Extrinsic xyz, composing each successive rotation on the left.
  const Eigen::Quaterniond q = Eigen::AngleAxisd(rpy.z(), Eigen::Vector3d::UnitZ()) *
      (Eigen::AngleAxisd(rpy.y(), Eigen::Vector3d::UnitY()) * Eigen::AngleAxisd(rpy.x(), Eigen::Vector3d::UnitX()));
  // Retain the squared norm terms of the reference quaternion conversion.
  // Replacing the norm with 1 can change Coal's nearest simplex at a tie.
  Eigen::Matrix3d rotation = q.toRotationMatrix();
  const auto squares = q.coeffs().array().square().eval();
  const double x = squares[0], y = squares[1], z = squares[2], w = squares[3];
  rotation.diagonal() << x - y - z + w, -x + y - z + w, -x - y + z + w;
  return rotation;
}

}  // namespace

const char* ObstacleSpec::kind_name() const {
  switch (kind) {
    case Kind::Sphere: return "sphere";
    case Kind::Post: return "post";
    case Kind::Box: return "box";
    case Kind::Ellipsoid: return "ellipsoid";
  }
  throw std::invalid_argument("unknown obstacle shape");
}

ObstacleBatch ObstacleBatch::placed(const Eigen::Matrix4d& world_from_base) const {
  if (!world_from_base.allFinite()) throw std::invalid_argument("non-finite part placement");
  const auto rotation = world_from_base.topLeftCorner<3, 3>();
  // Accumulate columns in the same order for centres, axes and directions.
  const auto rotate = [&](const Eigen::Vector3d& v) -> Eigen::Vector3d {
    return rotation.col(0) * v.x() + rotation.col(1) * v.y() + rotation.col(2) * v.z();
  };
  ObstacleBatch world = *this;
  for (auto& part : world.parts) {
    part.centre = rotate(part.centre) + world_from_base.topRightCorner<3, 1>();
    if (part.kind == ObstacleSpec::Kind::Post)
      part.up = rotate(part.up);
    else if (part.kind != ObstacleSpec::Kind::Sphere)
      for (int i = 0; i < 3; ++i) part.rotation.col(i) = rotate(part.rotation.col(i));
  }
  return world;
}

ObstacleBatch ObstacleBatch::keepouts(const std::vector<KeepoutSpec>& rows, bool inflate,
                                     const std::string& source, bool measured_housing) {
  ObstacleBatch batch;
  batch.parts.reserve(rows.size());
  std::set<std::string> names;
  for (const auto& row : rows) {
    const auto prefix = source + ": obstacle '" + row.name + "'";
    const double margin = measured_housing ? 0. : allowance(row, prefix, inflate);
    if (!row.centre.allFinite() || !row.rpy_rad.allFinite())
      throw std::invalid_argument(prefix + " has non-finite part placement");
    const auto rotation = orientation(row.rpy_rad);
    if (auto box = std::get_if<Eigen::Vector3d>(&row.dimensions)) {
      for (double value : *box) dimension(prefix, "size_m", value);
      batch.parts.push_back({row.name, ObstacleSpec::Kind::Box, row.centre,
                             (box->array() + 2. * margin).matrix(), rotation});
    } else {
      const auto& post = std::get<KeepoutCylinder>(row.dimensions);
      const double height = dimension(prefix, "height_m", post.height_m) + 2. * margin;
      const double radius = dimension(prefix, "radius_m", post.radius_m) + margin;
      batch.parts.push_back({row.name, ObstacleSpec::Kind::Post, row.centre + .5 * height * rotation.col(2),
                             Eigen::VectorXd::Constant(1, radius), Eigen::Matrix3d::Identity(), height, rotation.col(2)});
    }
    names.insert(row.name);
  }
  if (names.size() != rows.size()) throw std::invalid_argument(source + ": two obstacles share an id");
  return batch;
}

}  // namespace tatbot_motion

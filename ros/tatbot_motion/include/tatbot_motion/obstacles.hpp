#pragma once

#include <Eigen/Core>
#include <string>
#include <variant>
#include <vector>

namespace tatbot_motion {

// A post is specified at its top, extending down along -up. Boxes have
// full side lengths, ellipsoids have semi-axes, spheres and posts one radius.
struct ObstacleSpec {
  enum class Kind { Sphere, Post, Box, Ellipsoid };
  std::string name;
  Kind kind;
  Eigen::Vector3d centre;
  Eigen::VectorXd size;
  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
  double height = 0.;
  Eigen::Vector3d up = Eigen::Vector3d::UnitZ();
  bool touch_probe = false;   // the station's: the collar or the body under the ball that a tool touches

  const char* kind_name() const;
};

// Calibrated workspace rows use the geometric centre for both shapes.
struct KeepoutCylinder {
  double radius_m;
  double height_m;
};

struct KeepoutSpec {
  std::string name;
  Eigen::Vector3d centre;
  Eigen::Vector3d rpy_rad;
  std::variant<Eigen::Vector3d, KeepoutCylinder> dimensions;
  double safety_margin_m = 0.;
  std::vector<double> uncertainty_m;
};

struct ObstacleBatch {
  std::vector<ObstacleSpec> parts;

  ObstacleBatch placed(const Eigen::Matrix4d& world_from_base) const;
  static ObstacleBatch keepouts(const std::vector<KeepoutSpec>& rows, bool inflate,
                                const std::string& source, bool measured_housing = false);
};

}  // namespace tatbot_motion

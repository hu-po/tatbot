#pragma once

#include <Eigen/Core>
#include <string>
#include <vector>

namespace tatbot_motion {

// Owned controller order, frames and posture policy for constructing an independent model.
struct KinematicsSpec {
  std::string arm;
  std::string urdf_xml;
  std::vector<std::string> joint_names;
  std::vector<int> revolute_indices;
  std::string tcp_frame;
  std::string base_frame;
  bool has_posture = false;
  Eigen::VectorXd posture_target;
  Eigen::VectorXd posture_weights;
  double posture_gain_s = 0.;
  double posture_max_rad_s = 0.;
};

}  // namespace tatbot_motion

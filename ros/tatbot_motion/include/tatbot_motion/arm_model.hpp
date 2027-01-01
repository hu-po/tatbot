#pragma once

#include "tatbot_motion/kinematics_spec.hpp"

#include <optional>

namespace tatbot_motion {

// One snapshot of config/arms.json and its tatbot.arm-model/1 document.
// All per-joint data is in controller order. The rendered XML owns geometry
// and limits, which NativeKinematics reads by name, independently of URDF order.
struct ArmModel {
  struct Joint {
    std::string name, role;
  };
  struct Posture {
    double gain_s, max_rad_s;
    Eigen::VectorXd target, weights;
  };

  std::string arm;
  std::vector<Joint> joints;
  std::vector<std::string> joint_names;
  std::vector<int> revolute_indices;
  Eigen::VectorXd rest;
  double command_delay_s = 0.;
  std::optional<Posture> posture;

  static ArmModel load(const std::string& repo, const std::string& arm);
  KinematicsSpec kinematics_spec(std::string urdf_xml, const std::string& base = "") const;
};

KinematicsSpec kinematics_spec(const std::string& repo, const std::string& arm,
                               std::string urdf_xml, const std::string& base = "");

}  // namespace tatbot_motion

#pragma once

#include "tatbot_motion/arm_model.hpp"


namespace tatbot_motion {

struct FittedWorkspace {
  std::string arm, workspace_section, tool_id, tip_frame;
  std::optional<Eigen::Vector3d> tip_m;
  std::optional<Eigen::VectorXd> joint_offsets_rad;
  bool nominal = false;
  // Optical reach belongs to the selected cartridge, not the workspace YAML.
  std::optional<double> measured_reach_mm;

  // Reads the section selected by the arm registry and replaces its tip with
  // the fitted cartridge record, when present. Invalid records always fail.
  static FittedWorkspace load(const std::string& repo, const std::string& arm);
};

Eigen::Matrix4d read_arm_registration(const std::string& path);

}  // namespace tatbot_motion

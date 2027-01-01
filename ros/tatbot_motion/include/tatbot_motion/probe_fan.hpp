#pragma once

#include "tatbot_motion/solver.hpp"

namespace tatbot_motion {

enum class FanMotion { Sweep, Roll, Wobble };

struct ProbeFan {
  MotionPage page;
  TravelConfig travel;
  RowMatX3d points, normals;
  RotationRows rotations;
  Eigen::Vector2d fan, rock;
  double press, pivot_radius, lens_radius, angular_speed, dwell, hop, settle, bin_duration;
  FanMotion motion;
  bool cross, lift;
  double cross_by;
};

struct FanResult {
  SolveResult plan;
  Eigen::Index initial_contact = 0, final_contact = 0;
};

FanResult solve_fan(const NativeKinematics& kin, const Eigen::VectorXd& q, const Eigen::Matrix4d& seed,
                    const SolveConfig& config, const ProbeFan& fan);

}  // namespace tatbot_motion

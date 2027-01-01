#pragma once

#include "tatbot_motion/solver.hpp"

namespace tatbot_motion::legs {

using Point = Eigen::Vector3d;
using Rotation = Eigen::Matrix3d;
using RowRotation = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
using Legs = std::vector<MotionLeg>;
enum Phase { Travel = 2, Descend = 3, Settle = 4, Draw = 5, Lift = 6, Touch = 7 };

RotationRows rotations(const std::vector<double>& data);
MotionLeg make(RowMatX3d p, RotationRows rot, bool pen, int phase, int group);
MotionLeg hold(const Point& p, const Rotation& r, double duration, double dt, int phase, int group);
MotionLeg line(const Point& from, const Point& to, const Rotation& r0, const Rotation& r1, double speed,
               double omega, double dt, int phase, int group);
MotionLeg lift(const Point& from, const Rotation& rot, const Point& to, const TravelConfig& travel,
               double dt, int group, double scale = 1., double clearance = 0., bool gentle = true);
void travel(Legs& legs, const Point& from, const Rotation& r0, const Rotation& r1,
            const std::vector<Point>& points, std::vector<double> caps, const std::vector<int>& phases,
            const TravelConfig& cfg, double dt, int group, double scale, double clearance, bool gentle);
std::vector<Point> clear_path(const Point& from, const Point& to, const MotionPage& page, double height);
Point liftoff(Legs& legs, const Eigen::Matrix4d& seed, const MotionPage& page, const TravelConfig& cfg,
              double dt, RetryGroups& state);
void approach(Legs& legs, const Eigen::Matrix4d& seed, const Point& start, const Rotation& rot, const Point& normal,
              const MotionPage& page, const TravelConfig& cfg, double dt, double settle, double clearance,
              RetryGroups& state);
}  // namespace tatbot_motion::legs

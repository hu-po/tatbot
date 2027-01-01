#pragma once

#include <algorithm>
#include <optional>
#include <tuple>
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/collision_native.hpp"
#include "tatbot_motion/dip_native.hpp"
#include "tatbot_motion/dip_sensor.hpp"
#include "tatbot_motion/solver.hpp"

namespace tatbot_motion {

using Needle = std::tuple<Eigen::Vector3d, double, double, double>;
using Rim = std::tuple<std::string, Eigen::Vector3d, double>;

// Check a measured pose against both the cap envelope and the station. All
// geometry is captured from the current dip and fitted tool. The collision
// query uses an immutable list of station parts and its own Pinocchio data.
class MeasuredDip final : public DipSensor {
 public:
  MeasuredDip(const NativeKinematics& kin, const NativeCollisionScene& scene,
              std::string arm, const std::string& slot, std::vector<ObstaclePart> parts,
              std::vector<Rim> rims, std::optional<Needle> needle, std::vector<std::string> hollow,
              double margin, double step, double top, DipEnvelope limits, DipWatch phase, Eigen::VectorXd times)
      : kin_(kin), scene_(scene), arm_(std::move(arm)), slot_(slot), parts_(std::move(parts)),
        rims_(std::move(rims)), needle_(std::move(needle)), hollow_(std::move(hollow)),
        margin_(margin), step_(step), top_(top), limits_(std::move(limits)), phase_(std::move(phase)),
        times_(std::move(times)) {
    for (const auto& part : parts_) if (part.name != slot_) others_.push_back(part);
  }

  const std::optional<std::string>& fault() const override { return phase_.fault; }

  void sample(size_t index, const Eigen::VectorXd& measured) override {
    if (fault()) return;
    if (index >= static_cast<size_t>(times_.size()) || measured.size() != kin_.joint_count())
      throw std::invalid_argument("invalid dip sample");
    const auto stage = phase_.stage(times_[index]);
    const bool hollow = std::find(hollow_.begin(), hollow_.end(), stage) != hollow_.end();
    try {
      const RowMatXd rows = measured.transpose();
      const auto body = nearest(scene_.parts_clearances(arm_, rows, parts_, {}, {"tool", "tattoo_needle"}, step_));
      const auto tool = nearest(scene_.parts_clearances(arm_, rows, hollow ? others_ : parts_, {}, {}, step_));
      if (body.distance_m < margin_ || tool.distance_m <= 0.) {
        const auto& gap = body.distance_m < margin_ ? body : tool;
        phase_.fail("dip: " + gap.body_a + " cannot clear station part " + gap.body_b);
        return;
      }
      const auto pose = kin_.fk(measured);
      check_rims(stage, pose, hollow);
      limits_.check(stage, pose, top_);
    } catch (const std::invalid_argument& error) {
      phase_.fail(error.what());
    } catch (const std::runtime_error& error) {
      phase_.fail(error.what());
    }
  }

 private:
  static PartGapResult nearest(const std::vector<PartGapResult>& results) {
    PartGapResult best;
    for (const auto& gap : results)
      if (gap.row >= 0 && gap.distance_m < best.distance_m) best = gap;
    return best;
  }

  void check_rims(const std::string& stage, const Eigen::Matrix4d& pose, bool hollow) const {
    if (!needle_) return;
    const auto& [axis, reach, radius, repeat] = *needle_;
    const Eigen::Vector3d direction = pose.topLeftCorner<3, 3>() * axis;
    const double z = direction.z();
    const double below = reach * std::max(0., -z) + radius * std::sqrt(std::max(0., 1. - z * z)) + repeat;
    const Eigen::Vector2d extension = direction.head<2>() * reach;
    const Eigen::Vector2d centre = pose.topRightCorner<2, 1>() + extension / 2.;
    const double width = radius + extension.norm() / 2.;
    for (const auto& [name, at, r] : rims_) {
      if (name == slot_ && hollow && stage != "cap_exit") continue;
      if (pose(2, 3) - below <= at.z() && (centre - at.head<2>()).norm() <= r + width)
        throw std::runtime_error("dip " + stage + ": the needles have not cleared the rim of " + name);
    }
  }

  const NativeKinematics& kin_;
  const NativeCollisionScene& scene_;
  std::string arm_, slot_;
  std::vector<ObstaclePart> parts_, others_;
  std::vector<Rim> rims_;
  std::optional<Needle> needle_;
  std::vector<std::string> hollow_;
  double margin_, step_, top_;
  DipEnvelope limits_;
  DipWatch phase_;
  Eigen::VectorXd times_;
};

}  // namespace tatbot_motion

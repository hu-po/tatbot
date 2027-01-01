#include "dip.hpp"
#include <Eigen/Geometry>
#include "tatbot_motion/measured_dip.hpp"
#include "tatbot_session/registered_guard.hpp"

namespace tatbot::native {
namespace {
constexpr double kFloorClear = 0.0005;                // m: the tool's end and the running needles over the cap's floor
constexpr double kUnderRim = 0.0005;                  // m: a cap filled to its rim is dipped this shallow
constexpr double kLeastSlack = 0.0005;                // m: less than that beside the tool, and it touches the wall
constexpr double kOvershoot = 0.001, kHigh = 0.001;   // m: past and short of the dwell; and either way of the drain
constexpr double kHoverLag = 0.004;                   // m: how far under its hover a way out may end
constexpr double kStationClear = 0.010;               // m: the tool over the palette's top while it crosses, and the arm off it
constexpr double kRimRepeat = 0.0003;                 // m: how well a rim's height is known
const std::vector<std::string> kHollow{"hover", "cap_exit", "drain_rise", "drain", "descend", "dwell", "retract"};   // the tool is over or in its cap

std::string mm(double metres, int digits = 1) {
  char out[32];
  std::snprintf(out, sizeof out, "%.*f mm", digits, metres * 1e3);
  return out;
}
struct Outline { Eigen::VectorXd heights, radii; };   // the tool from its end up
Outline outline(const tatbot_motion::MotionTool& tool) {
  const auto n = Eigen::Index(tool.profile.size());
  Outline out{Eigen::VectorXd(n), Eigen::VectorXd(n)};
  for (Eigen::Index i = 0; i < n; ++i) {
    const auto& [z, radius] = tool.profile[std::size_t(n - 1 - i)];
    out.heights[i] = tool.profile.back().first - z, out.radii[i] = radius;
  }
  return out;
}
double widest(const Outline& tool, double up_to) {    // the outline is straight between its points
  double out = tool.radii[0];
  for (Eigen::Index i = 1; i < tool.heights.size() && tool.heights[i - 1] < up_to; ++i) {
    const double part = std::min(1.0, (up_to - tool.heights[i - 1]) / (tool.heights[i] - tool.heights[i - 1]));
    out = std::max(out, tool.radii[i - 1] + part * (tool.radii[i] - tool.radii[i - 1]));
  }
  return out;
}
double needles_reach(const tatbot_motion::MotionTool& tool) {   // past the tool's end, m; not recorded: the whole stroke
  return tool.pen.needle_reach_mm ? *tool.pen.needle_reach_mm / 1000.0 : tool.pen.stroke_m.value_or(0.0);
}

struct Sensor final : tatbot_motion::DipSensor {      // MeasuredDip only borrows the arm's model and the scene
  std::shared_ptr<const Rig> rig;
  std::shared_ptr<const tatbot_motion::NativeCollisionScene> scene;
  tatbot_motion::MeasuredDip dip;
  Sensor(std::shared_ptr<const Rig> r, std::shared_ptr<const tatbot_motion::NativeCollisionScene> s, const std::string& slot,
         std::vector<tatbot_motion::ObstaclePart> parts, std::vector<tatbot_motion::Rim> rims, std::optional<tatbot_motion::Needle> needle,
         double top, tatbot_motion::DipEnvelope limits, tatbot_motion::DipWatch stage, Eigen::VectorXd times)
      : rig(std::move(r)), scene(std::move(s)),
        dip(*rig->kin, *scene, rig->arm, slot, std::move(parts), std::move(rims), std::move(needle), kHollow, kStationClear,
            rig->motion.collision_step_rad, top, std::move(limits), std::move(stage), std::move(times)) {}
  void sample(std::size_t knot, const Eigen::VectorXd& measured) override { dip.sample(knot, measured); }
  const std::optional<std::string>& fault() const override { return dip.fault(); }
};
}  // namespace

const char* name(Leg leg) {
  switch (leg) {
    case Leg::approach: return "approach";
    case Leg::descend: return "descend";
    case Leg::dwell: return "dwell";
    case Leg::drain: return "drain";
    case Leg::retract: return "retract";
    default: return "return";
  }
}

Depths depths(const Cap& cap, const DipSettings& dip, double level_m, const tatbot_motion::MotionTool& tool) {
  const auto refuse = [&](const std::string& why) { throw Refused(cap.slot + ": " + why); };
  if (!(level_m > 0.0 && level_m < cap.rim_m - cap.floor_m))
    refuse("the ink's level must be over the inner floor and under the rim (tatbot ros palette load " + cap.slot + "=INK --level-mm " + cap.slot + "=MM)");
  Depths out{};
  out.dwell_m = std::min(cap.floor_m + level_m + dip.above_ink_m, cap.rim_m - kUnderRim);
  if (out.dwell_m < cap.floor_m + kFloorClear) refuse("the dwell would put the tool's end on the cap's floor");
  const auto reach = tool.pen.needle_reach_mm ? std::optional(*tool.pen.needle_reach_mm / 1000.0) : std::nullopt;
  if (reach && !(*reach > dip.above_ink_m))
    refuse("the needles reach " + mm(*reach) + " past the tool's end, which the dwell holds " + mm(dip.above_ink_m) + " over the ink: they never touch it");
  out.least_level_m = std::max(reach.value_or(0.0) - dip.above_ink_m, 0.0) + kFloorClear + 1e-5;
  if (reach && out.dwell_m - *reach < cap.floor_m + kFloorClear)
    refuse("the running needles would reach the cap's floor: fill it deeper than " + mm(out.least_level_m));
  const auto shape = outline(tool);
  out.slack_m = cap.bore_m - widest(shape, cap.rim_m - out.dwell_m) - dip.wall_margin_m;
  if (out.slack_m < kLeastSlack)
    refuse("the tool leaves " + mm(out.slack_m, 2) + " of the " + mm(2.0 * cap.bore_m) + " bore beside its wall margin");
  out.hover_m = cap.rim_m + dip.hover_m;
  out.drain_m = cap.rim_m + dip.drain_above_rim_m;
  return out;
}

Dip::Dip(std::shared_ptr<const Rig> rig, const Scene& scene, const Palette& palette, const Palette::Aim& aim, const Cap& cap,
         const Depths& depths)
    : rig_(std::move(rig)), scene_(scene.guard().scene()), cap_(cap), depths_(depths) {
  if (cap.in_holder && !aim.at.base_from_rinse) throw Refused("the overhead camera did not see where the rinse holder stands");
  const Pose& station = cap.in_holder ? *aim.at.base_from_rinse : aim.at.base_from_palette;
  base_from_cap_ = station * cap.station_from_cap;
  cap_from_base_ = Eigen::Isometry3d(base_from_cap_).inverse().matrix();
  if (!(axis().z() > 0.0)) throw Refused("a dip needs a cap that stands upright");
  // The touch's heading only: there an error of the tip across the tool's axis cancels, at another it doubles.
  heading_ = Eigen::Quaterniond::FromTwoVectors(aim.heading.col(2), -axis()).toRotationMatrix() * aim.heading;

  const auto holder = palette.holder(aim.at.base_from_rinse);
  parts_ = tatbot_motion::NativeCollisionScene::compile_parts(tatbot_motion::station_guard(
      palette.shape(), aim.at.base_from_palette, aim.at.ball, scene.guard().base_pose(), holder));
  rims_ = tatbot_motion::cap_rims(palette.shape().caps, aim.at.base_from_palette);
  auto zones = tatbot_motion::palette_zones(palette.shape(), aim.at.base_from_palette, tatbot_motion::cap_rims(palette.shape().caps, aim.at.base_from_palette));
  for (auto& [name, centre, radius] : rims_)          // cap_rims are in the palette's frame, turned only for its lean
    centre = (aim.at.base_from_palette * centre.homogeneous()).head<3>();
  if (!holder.empty()) rims_.emplace_back(std::get<0>(holder[0]), std::get<1>(holder[0]), std::get<2>(holder[0]));
  zones.insert(zones.end(), holder.begin(), holder.end());
  top_z_ = -std::numeric_limits<double>::infinity();
  for (const auto& [name, centre, radius, post] : zones) top_z_ = std::max(top_z_, centre.z() + (post ? 0.0 : radius));

  const auto tool = outline(rig_->tool);
  const Pose hover = at(depths_.hover_m);
  const double down = hover(2, 2), across = std::sqrt(std::max(0.0, 1.0 - down * down));   // how far the body reaches under the tip
  const double lowest = (-(tool.heights.array() * down) - tool.radii.array() * across).minCoeff();
  crossing_z_ = top_z_ + kStationClear + std::max(0.0, -lowest) + YAML::Load(rig_->motion_yaml)["probe"]["clearance_m"].as<double>();

  reach_m_ = needles_reach(rig_->tool);
  const auto& rest = rig_->model.rest;
  needle_axis_ = rig_->kin->fk(rest).topLeftCorner<3, 3>().transpose() * rig_->kin->frame(rest, rig_->arm + "/tattoo_pen").block<3, 1>(0, 2);
}

Pose Dip::at(double height_m) const {
  Pose out = Pose::Identity();
  out.topLeftCorner<3, 3>() = heading_;
  out.topRightCorner<3, 1>() = base_from_cap_.topRightCorner<3, 1>() + height_m * axis();
  return out;
}
double Dip::height(const Pose& tip) const { return (cap_from_base_ * tip.col(3)).z(); }
double Dip::off(const Pose& tip) const { return (cap_from_base_ * tip.col(3)).head<2>().norm(); }

std::shared_ptr<tatbot_motion::DipSensor> Dip::watch(const std::string& stage, const Motion& motion) const {
  const auto tool = outline(rig_->tool);
  tatbot_motion::DipEnvelope limits{cap_from_base_, tool.heights, tool.radii, depths_.hover_m, depths_.slack_m, cap_.floor_m,
                                    depths_.dwell_m, kStationClear, kFloorClear, kOvershoot};
  std::optional<tatbot_motion::Needle> needle;
  if (reach_m_ > 0.0) needle.emplace(needle_axis_, reach_m_, tool.radii[0], kRimRepeat);
  return std::make_shared<Sensor>(rig_, scene_, cap_.slot, parts_, rims_, needle, top_z_, std::move(limits),
                                  tatbot_motion::DipWatch{stage, {}, {}}, motion.plan.times);
}

void Dip::planned(const std::string& stage, const Motion& motion) const {
  const auto check = watch(stage, motion);
  for (Eigen::Index i = 0; i < motion.plan.knots.q.rows() && !check->fault(); ++i)
    check->sample(std::size_t(i), motion.plan.knots.q.row(i).transpose());
  if (check->fault()) throw Refused(*check->fault());
}

std::optional<std::string> Dip::ended(Leg leg, const Pose& tip) const {
  const double up = height(tip), beside = off(tip);
  const auto far = [&](const char* from, double by) { return "the tool's end is " + mm(by, 2) + " from its " + from + " height, " + mm(beside, 2) + " off the cap's axis"; };
  switch (leg) {
    case Leg::descend: case Leg::dwell:
      if (up - depths_.dwell_m >= -kOvershoot && up - depths_.dwell_m <= kHigh) return std::nullopt;
      return far("dwell", up - depths_.dwell_m);
    case Leg::drain:
      if (std::abs(up - depths_.drain_m) <= kHigh && beside <= depths_.slack_m) return std::nullopt;
      return far("drain", up - depths_.drain_m);
    case Leg::retract:
      if (!(up > cap_.rim_m + reach_m_)) return "the needles have not cleared the cap's rim";
      [[fallthrough]];
    case Leg::approach:
      if (up >= depths_.hover_m - kHoverLag && beside <= depths_.slack_m) return std::nullopt;
      return far("hover", up - depths_.hover_m);
    default: return std::nullopt;
  }
}
}  // namespace tatbot::native

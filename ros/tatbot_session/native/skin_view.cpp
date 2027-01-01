#include "skin_view.hpp"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <boost/json.hpp>
#include <opencv2/imgproc.hpp>
#include "eyes.hpp"
#include "lens.hpp"
#include "tatbot_motion/median.hpp"
#include "tatbot_session/gauge.hpp"

namespace tatbot::native {
namespace json = boost::json;
namespace {
constexpr int kBox = 150;                             // px round the pen, of a 1280x720 picture: the skin beside it
constexpr double kSkin = 0.040;                       // m round the tip: past that a raised limb shows the table beside it
constexpr double kBody = 0.008;                       // m round the pen's axis above its end: cartridge and machine, not skin
constexpr double kCore = 0.008;                       // m round the foot: the pen's edges smear into the depth there
constexpr double kPenFrom = -0.015, kPenTo = 0.0025;  // m along the axis from the cone's end: the part that is looked for
constexpr int kPenPoints = 100, kSkinPoints = 300, kCurvedPoints = 500;

// The part of the picture about the pen. Its columns go in pairs, because in YUYV two pixels share their colour.
cv::Rect about(const PenInView& pen, const wrist::Optics& lens) {
  Eigen::Matrix<double, 3, 2> ends;
  ends << pen.cone_end + kPenFrom * pen.axis, pen.cone_end + kPenTo * pen.axis;
  const auto seen = wrist::pixels(lens, ends).cast<int>().eval();
  const int around = int(std::lround(kBox * std::sqrt(double(lens.width) * lens.height / (1280.0 * 720.0))));
  const Eigen::Vector2i low = seen.rowwise().minCoeff().array() - around, high = seen.rowwise().maxCoeff().array() + around;
  const cv::Rect box = cv::Rect(low.x(), low.y(), high.x() - low.x(), high.y() - low.y()) & cv::Rect(0, 0, lens.width, lens.height);
  const int from = box.x & ~1, to = box.br().x & ~1;
  return {from, box.y, to - from, box.height};
}

Eigen::MatrixX3d rows(const Eigen::MatrixX3d& all, const std::vector<Eigen::Index>& kept) { return all(kept, Eigen::all); }
}  // namespace

PenInView PenInView::load(const Rig& rig, wrist::Role camera) {
  base_from_camera(rig, camera, Pose::Identity());    // Refused unless it was measured with the tool that is fitted
  const std::string role = camera == wrist::Role::wrist_1 ? "wrist_1" : "wrist_2";
  const std::string path = std::string(std::getenv("HOME")) + "/tatbot-ros/calib/wrist-gauge-" + rig.arm + "-" + role + ".json";
  PenInView out;
  double ring = 0.0;
  try {
    std::ifstream in(path);
    const auto file = json::parse(in);
    const auto& said = file.as_object();
    const auto three = [&](const char* key) {
      const auto v = json::value_to<std::vector<double>>(said.at(key));
      if (v.size() != 3) throw std::invalid_argument(key);
      return Eigen::Vector3d(v[0], v[1], v[2]);
    };
    out.tip = three("tip_cam_m"), out.cone_end = three("cone_end_cam_m"), out.axis = three("axis_cam").normalized();
    out.offset_m = said.at("offset_m").to_number<double>();
    if (const auto* serial = said.if_contains("serial"); serial && serial->is_string()) out.serial = std::string(serial->as_string());
    if (const auto* end = said.if_contains("end_radius_m"); end && end->is_number()) ring = end->to_number<double>();
    if (!out.tip.allFinite() || !out.cone_end.allFinite() || !out.axis.allFinite() || !std::isfinite(out.offset_m) || out.cone_end.z() < 0.02)
      throw std::invalid_argument("it puts the pen nowhere");
  } catch (const std::exception& error) {
    throw Refused("the calibration of the wrist camera " + role + " cannot be read (" + error.what() +
                  "): measure it with `tatbot ros calib wristcam`");
  }
  if (ring > 0.0) throw Refused("session cannot read the skin under a tool with a ring at its end yet: " + rig.fitted.tool_id);
  return out;
}

std::optional<SkinView> skin_under(const PenInView& pen, const wrist::Frame& picture, const std::vector<std::uint16_t>& depth,
                                   bool pen_known) {
  const auto& lens = picture.optics;
  const cv::Rect box = about(pen, lens);
  const double share = double(lens.width) * lens.height / (1280.0 * 720.0);
  if (box.empty() || depth.size() != std::size_t(lens.width) * lens.height || picture.yuyv.size() != 2 * depth.size()) return std::nullopt;

  // What can be skin by its colour: neither dark nor strongly coloured. Calibration takes the same (gauge.surface_colour).
  const cv::Mat yuyv(lens.height, lens.width, CV_8UC2, const_cast<std::uint8_t*>(picture.yuyv.data()));
  cv::Mat bgr, hsv;
  cv::Mat1b like_skin;
  cv::cvtColor(yuyv(box), bgr, cv::COLOR_YUV2BGR_YUY2);
  cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
  cv::inRange(hsv, cv::Scalar(0, 0, 46), cv::Scalar(255, 149, 255), like_skin);

  // The ray through each pixel, row by row. Neither the box nor the lens changes from picture to picture, so they are kept.
  thread_local struct { cv::Rect box; wrist::Optics lens; Eigen::Matrix3Xd rays; } last;
  if (last.box != box || last.lens.k != lens.k || last.lens.dist != lens.dist) {
    Eigen::Matrix2Xd px(2, box.area());
    for (int i = 0; i < box.area(); ++i) px.col(i) << box.x + i % box.width, box.y + i / box.width;
    last = {box, lens, wrist::rays(lens, px)};
  }

  // Where the depth of each pixel lies.
  Eigen::MatrixX3d all(box.area(), 3);
  std::vector<std::uint8_t> pale;
  Eigen::Index n = 0;
  std::size_t white = 0, blind = 0;
  for (int i = 0; i < box.area(); ++i) {
    const int row = i / box.width, column = i % box.width;
    const std::size_t at = std::size_t(box.y + row) * lens.width + box.x + column;
    white += picture.yuyv[2 * at] >= 235;
    blind += depth[at] == 0;
    const double metres = depth[at] * picture.depth_units_m;
    if (!(metres > 0.04 && metres < 0.40)) continue;
    all.row(n++) = last.rays.col(i).transpose() * ((metres + picture.depth_shift_m) / last.rays.col(i).dot(picture.depth_axis));
    pale.push_back(like_skin(row, column));
  }
  all.conservativeResize(n, Eigen::NoChange);

  // The pen: on its calibrated axis, by its end. Only its nearer side shows.
  const auto masks = tatbot_session::gauge_needle_masks(all, pen.cone_end, pen.tip, pen.axis, kBody, 0.003, kPenFrom, kPenTo);
  std::vector<double> pen_depth;
  for (Eigen::Index i = 0; i < n; ++i)
    if (masks.pen[std::size_t(i)]) pen_depth.push_back(all(i, 2));
  const bool seen = double(pen_depth.size()) >= kPenPoints * share;
  if (!seen && !pen_known) return std::nullopt;
  const double behind = seen ? tatbot_motion::median_or_zero(std::move(pen_depth)) : (pen.cone_end + 0.5 * (kPenFrom + kPenTo) * pen.axis).z();

  // The skin: behind the pen, about its tip, not the pen's own body, and of the right colour.
  std::vector<Eigen::Index> skin;
  for (Eigen::Index i = 0; i < n; ++i)
    if (pale[std::size_t(i)] && !masks.body[std::size_t(i)] && all(i, 2) > behind && (all.row(i).transpose() - pen.tip).norm() < kSkin)
      skin.push_back(i);
  if (double(skin.size()) < kSkinPoints * share) return std::nullopt;

  // A plane through it, then its curve in the ring past what the pen's edges smear. Calibration measures with the same two.
  const auto points = rows(all, skin);
  const auto plane = tatbot_session::fit_plane_irls(points);
  if (!plane) return std::nullopt;
  auto curve = tatbot_session::fit_quadric_curved(points, plane->c, plane->n, pen.tip, kCurvedPoints * share, kCore, pen.axis);
  if (!curve) return std::nullopt;
  return SkinView{(pen.tip - curve->c).dot(curve->n) - pen.offset_m, curve->c, curve->n, std::move(curve->patch), seen,
                  double(white) / box.area(), double(blind) / box.area()};
}
}  // namespace tatbot::native

#pragma once
// One reading of the skin under the pen: what a wrist camera's picture says, before anybody decides anything with it.
// Everything here is in that camera's colour frame, metres.
#include <vector>
#include "rig.hpp"
#include "wrist_feed.hpp"

namespace tatbot::native {
// The pen as this camera sees it: both ride on the arm's last link, so it always stands at one place in the picture. From
// `tatbot ros calib wristcam` and `calib gauge`.
struct PenInView {
  Eigen::Vector3d tip, cone_end, axis;                // axis: along the pen, toward the skin
  double offset_m = 0.0;                              // what the contacts of `calib gauge` read
  std::string serial;                                 // the camera it was measured with, "" when the file does not say
  static PenInView load(const Rig& rig, wrist::Role camera);   // Refused: not calibrated with this tool
};

struct SkinView {
  double height_m;                                    // from the tip to the skin, along the skin's normal
  Eigen::Vector3d foot, normal;                       // the skin under the tip; its normal points to the camera
  Eigen::MatrixX3d points;                            // the skin this was read from
  bool pen_seen;
  double white = 0.0, blind = 0.0;                    // which part of the picture about the pen is burnt out, or has no depth
};

// The skin under the tip in this picture. `depth`: the frame's own, or several of one standstill pooled. none: no skin, or
// no pen where `pen_known` does not let its calibrated place stand in for it.
std::optional<SkinView> skin_under(const PenInView& pen, const wrist::Frame& picture, const std::vector<std::uint16_t>& depth,
                                   bool pen_known);
}  // namespace tatbot::native

#pragma once
// What a camera's lens does to points and to pixels. OpenCV's work: here only our types become its own. Many at a time.
#include "wrist_feed.hpp"

namespace tatbot::native::wrist {
// The cameras call their lens model an inverse one. Its numbers belong in OpenCV's ordinary direction all the same.
Eigen::Matrix2Xd pixels(const Optics& optics, const Eigen::Matrix3Xd& points);   // points before the lens, in the camera's axes
Eigen::Matrix3Xd rays(const Optics& optics, const Eigen::Matrix2Xd& pixels);     // in the camera's axes, z = 1
}  // namespace tatbot::native::wrist

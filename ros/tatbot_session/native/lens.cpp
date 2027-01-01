#include "lens.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>

namespace tatbot::native::wrist {
namespace {
struct Lens {
  cv::Matx33d k;
  cv::Matx<double, 5, 1> dist;
  explicit Lens(const Optics& of) { cv::eigen2cv(of.k, k), cv::eigen2cv(of.dist, dist); }
};
// Eigen keeps these column by column, so each point lies in one piece, as OpenCV wants it: nothing is copied.
template <int Rows> cv::Mat list(const Eigen::Matrix<double, Rows, Eigen::Dynamic>& all) {
  return {int(all.cols()), 1, CV_64FC(Rows), const_cast<double*>(all.data())};
}
}  // namespace

Eigen::Matrix2Xd pixels(const Optics& optics, const Eigen::Matrix3Xd& points) {
  const Lens lens(optics);
  Eigen::Matrix2Xd out(2, points.cols());
  cv::projectPoints(list(points), cv::Vec3d(), cv::Vec3d(), lens.k, lens.dist, list(out));
  return out;
}

Eigen::Matrix3Xd rays(const Optics& optics, const Eigen::Matrix2Xd& pixels) {
  const Lens lens(optics);
  Eigen::Matrix2Xd out(2, pixels.cols());
  cv::undistortPoints(list(pixels), list(out), lens.k, lens.dist);
  return out.colwise().homogeneous();
}
}  // namespace tatbot::native::wrist

#pragma once

#include <Eigen/Dense>
#include <cstdint>
#include <optional>
#include <vector>

namespace tatbot_session {

struct IrlsPlaneResult {
  Eigen::Vector3d c;
  Eigen::Vector3d n;
  Eigen::VectorXd residuals;
  std::vector<uint8_t> keep;
};

struct CurvedQuadricResult {
  Eigen::Vector3d c;
  Eigen::Vector3d n;
  double rms = 0.0;
  Eigen::MatrixX3d patch;
};

// 4-round SVD + 3-MAD iteratively reweighted plane fit (gauge._fit_plane).
std::optional<IrlsPlaneResult> fit_plane_irls(const Eigen::MatrixX3d& q);

// Median-of-nonzero depth frame stack pooling (gauge.pool for uint16 stacks).
void pool_depth_u16(const uint16_t* frames,
                    int n_frames,
                    std::size_t n_pixels,
                    double need,
                    uint16_t* out);

// 6-round weighted IRLS quadric fit over curved skin annulus (gauge._curved).
std::optional<CurvedQuadricResult> fit_quadric_curved(
    const Eigen::MatrixX3d& paper,
    const Eigen::Vector3d& c,
    const Eigen::Vector3d& n,
    const Eigen::Vector3d& tip,
    double min_points,
    double core_m,
    const std::optional<Eigen::Vector3d>& axis_cam,
    double ring_m = 0.012,
    double min_axis_cos = 0.259,
    double max_quad_turn_cos = 0.766,
    double max_k0_m = 0.010);

// Annular skin patch filter around tip foot (gauge.ring).
Eigen::MatrixX3d ring_filter(const Eigen::MatrixX3d& patch,
                             const Eigen::Vector3d& c,
                             const Eigen::Vector3d& n,
                             double inner_m,
                             double outer_m);

struct NeedleMasksResult {
  std::vector<uint8_t> pen;
  std::vector<uint8_t> body;
};

// Single-pass needle pen & body/nozzle exclusion masks (gauge._roi_masks / _needle_body_mask).
NeedleMasksResult gauge_needle_masks(const Eigen::MatrixX3d& pc,
                                     const Eigen::Vector3d& cone_end,
                                     const Eigen::Vector3d& tip_cam,
                                     const Eigen::Vector3d& axis_cam,
                                     double body_radius_m,
                                     double axis_m = 0.003,
                                     double cone_lo_m = -0.015,
                                     double cone_hi_m = 0.0025,
                                     double pen_near_m = 0.17);

}  // namespace tatbot_session

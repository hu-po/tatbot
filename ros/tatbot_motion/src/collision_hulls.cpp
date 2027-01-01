#include "tatbot_motion/collision_hulls.hpp"

#include <array>

namespace tatbot_motion {
namespace {

struct PreparedHull {
  double scale;
  const double* source;
  Eigen::Index count;
  const int* vertices;
  Eigen::Index n_vertices;
  const int* faces;
  Eigen::Index n_faces;
};

#ifdef TATBOT_PREPARED_HULLS
#include "collision_hulls.inc"
#else
constexpr std::array<PreparedHull, 0> prepared{};
#endif

}  // namespace

std::optional<CollisionHull> prepared_hull(const RowMatX3d& points, const Eigen::Vector3d& scale) {
  for (const auto& hull : prepared) {
    if (points.rows() != hull.count || !(scale.array() == hull.scale).all()) continue;
    const Eigen::Map<const RowMatX3d> source(hull.source, hull.count, 3);
    if (!(points.array() == source.array() * hull.scale).all()) continue;
    RowMatX3d vertices(hull.n_vertices, 3);
    for (Eigen::Index i = 0; i < hull.n_vertices; ++i) vertices.row(i) = points.row(hull.vertices[i]);
    return CollisionHull{std::move(vertices), Eigen::Map<const HullFaces>(hull.faces, hull.n_faces, 3)};
  }
  return std::nullopt;
}

}  // namespace tatbot_motion

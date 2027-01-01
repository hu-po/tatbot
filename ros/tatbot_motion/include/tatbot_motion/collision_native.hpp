#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <coal/distance.h>
#include <coal/math/transform.h>
#include <coal/shape/convex.h>
#include <coal/shape/geometric_shapes.h>
#include <pinocchio/algorithm/geometry.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/multibody/geometry.hpp>
#include <pinocchio/parsers/urdf.hpp>

#include "tatbot_motion/collision_hulls.hpp"
#include "tatbot_motion/obstacles.hpp"

namespace tatbot_motion {

struct BodyMeta {
  int idx = 0;
  std::string name;
  std::string arm;
  std::string short_name;
  bool is_fixed_base = false;
  bool is_tool = false;
  bool is_needle = false;
  Eigen::Vector3d aabb_center = Eigen::Vector3d::Zero();
  double aabb_radius = 0.0;
  std::shared_ptr<coal::CollisionGeometry> flat;   // a tool's: the same length and radius with flat ends, so inside the capsule
};

struct ObstaclePart {
  std::string name;
  std::shared_ptr<coal::CollisionGeometry> shape;
  coal::Transform3s where;
  Eigen::Vector3d sphere_center = Eigen::Vector3d::Zero();
  double sphere_radius = 0.0;
  bool touch_probe = false;   // ObstacleSpec's
};

struct PartGapResult {
  double distance_m = std::numeric_limits<double>::infinity();
  std::string body_a;
  std::string body_b;
  int row = -1;
  double raw_m = std::numeric_limits<double>::quiet_NaN();
};

struct PathCheckResult {
  bool self_refused = false;
  double self_dist = std::numeric_limits<double>::infinity();
  double self_raw = std::numeric_limits<double>::quiet_NaN();
  std::string self_body_a;
  std::string self_body_b;
  int self_row = -1;

  bool obs_refused = false;
  double obs_dist = std::numeric_limits<double>::infinity();
  double obs_raw = std::numeric_limits<double>::quiet_NaN();
  std::string obs_body_a;
  std::string obs_name;
  int obs_row = -1;
};

class NativeCollisionScene {
  using PathRows = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

 public:
  explicit NativeCollisionScene(const std::string& urdf_xml) {
    pinocchio::urdf::buildModelFromXML(urdf_xml, model_);
  }

  using Tools = std::vector<std::pair<std::string, std::vector<std::pair<double, double>>>>;
  // A mesh is one of the hulls prepared at the build. Another needs a Coal that has Qhull, which ROS's has not.
  static std::unique_ptr<NativeCollisionScene> from_urdf(const std::string& xml, const Tools& tools = {});
  std::vector<int> configure_arm(const std::string& arm, const std::vector<std::string>& joints,
                                 const std::vector<int>& revolute);
  Eigen::Matrix4d frame_pose(const std::string& name) const;
  std::string body_name(std::size_t i) const { return bodies_.at(i).name; }
  const std::vector<std::pair<int, int>>& self_pairs(const std::string& arm) const { return self_pairs_.at(arm); }

  void add_arm(const std::string& arm, const std::vector<int>& iq, const std::vector<int>& revolute) {
    for (int i : iq) {
      if (i < 0 || i >= model_.nq) throw std::invalid_argument("invalid joint index");
    }
    for (int i : revolute) {
      if (i < 0 || i >= static_cast<int>(iq.size())) throw std::invalid_argument("invalid revolute column");
    }
    arm_iq_[arm] = iq;
    arm_revolute_[arm] = revolute;
    ++version_;
  }

  void add_body(const std::string& name, int parent_joint, int parent_frame,
                const Eigen::Matrix4d& placement, const std::string& kind,
                const Eigen::VectorXd& params,
                const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& verts,
                const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor>& tris) {
    if (parent_joint < 0 || parent_joint >= model_.njoints || !placement.allFinite()) {
      throw std::invalid_argument("invalid collision body placement");
    }
    std::shared_ptr<coal::CollisionGeometry> geom;
    if (kind == "convex") {
      if (!verts.allFinite() || tris.rows() == 0 || tris.minCoeff() < 0 || tris.maxCoeff() >= verts.rows()) {
        throw std::invalid_argument("invalid convex collision mesh");
      }
      auto pts = std::make_shared<std::vector<coal::Vec3s>>();
      pts->reserve(static_cast<std::size_t>(verts.rows()));
      for (Eigen::Index i = 0; i < verts.rows(); ++i) {
        pts->emplace_back(verts(i, 0), verts(i, 1), verts(i, 2));
      }
      auto polygons = std::make_shared<std::vector<coal::Triangle>>();
      polygons->reserve(static_cast<std::size_t>(tris.rows()));
      for (Eigen::Index i = 0; i < tris.rows(); ++i) {
        polygons->emplace_back(static_cast<std::size_t>(tris(i, 0)),
                               static_cast<std::size_t>(tris(i, 1)),
                               static_cast<std::size_t>(tris(i, 2)));
      }
      geom = std::make_shared<coal::Convex<coal::Triangle>>(
          pts, static_cast<unsigned int>(pts->size()),
          polygons, static_cast<unsigned int>(polygons->size()));
    } else {
      geom = primitive(kind, params);
    }

    append_body(name, parent_joint, parent_frame, placement, geom);
  }

  void set_self_pairs(const std::string& arm, const std::vector<std::pair<int, int>>& pairs) {
    const int count = static_cast<int>(bodies_.size());
    for (const auto& [i, j] : pairs) {
      if (i < 0 || i >= count || j < 0 || j >= count) throw std::invalid_argument("invalid self pair");
    }
    self_pairs_[arm] = pairs;
    ++version_;
  }

  // Geometry on the same joint and its two nearest neighbours can overlap
  // at the compact wrist. Preserve body order for tied nearest distances.
  std::vector<std::pair<int, int>> build_self_pairs(const std::string& arm) {
    std::vector<std::pair<int, int>> pairs;
    const auto& parent = model_.parents;
    for (const auto& a : bodies_) {
      if (a.arm != arm) continue;
      const auto i = geom_model_.geometryObjects[a.idx].parentJoint;
      for (const auto& b : bodies_) {
        if (b.idx <= a.idx || b.arm != arm) continue;
        const auto j = geom_model_.geometryObjects[b.idx].parentJoint;
        if (i == j || parent[i] == j || parent[j] == i || parent[i] == parent[j] ||
            parent[parent[i]] == j || parent[parent[j]] == i) continue;
        pairs.emplace_back(a.idx, b.idx);
      }
    }
    set_self_pairs(arm, pairs);
    return pairs;
  }

  void clear_slot(const std::string& slot) {
    std::lock_guard<std::mutex> lk(mu_);
    slots_[slot].clear();
    ++version_;
  }

  static std::vector<ObstaclePart> compile_parts(const ObstacleBatch& batch) {
    std::vector<ObstaclePart> parts;
    parts.reserve(batch.parts.size());
    for (const auto& p : batch.parts) {
      parts.push_back(make_part(p.name, p.kind_name(), p.centre, p.size, p.rotation, p.height, p.up));
      parts.back().touch_probe = p.touch_probe;
    }
    return parts;
  }

  // Compile the entire batch before publishing. In-flight checks retain their old shapes.
  void replace_slot(const std::string& slot, const ObstacleBatch& batch) {
    set_slot_parts(slot, compile_parts(batch));
  }

  void replace_person(const ObstacleBatch& batch) { set_person_parts(compile_parts(batch)); }

  void set_slot_parts(const std::string& slot, std::vector<ObstaclePart> parts) {
    std::lock_guard<std::mutex> lk(mu_);
    slots_[slot] = std::move(parts);
    ++version_;
  }

  void set_person_parts(std::vector<ObstaclePart> parts) {
    std::lock_guard<std::mutex> lk(mu_);
    person_ = std::move(parts);
  }

  static ObstaclePart make_part(const std::string& name, const std::string& kind,
                                const Eigen::Vector3d& centre, const Eigen::VectorXd& size,
                                const Eigen::Matrix3d& rot, double height,
                                const Eigen::Vector3d& up) {
    if (!centre.allFinite() || !rot.allFinite()) throw std::invalid_argument("non-finite part placement");
    ObstaclePart part;
    part.name = name;
    if (kind == "post") {
      if (size.size() != 1 || !std::isfinite(up.norm()) || up.norm() == 0.0) {
        throw std::invalid_argument("expected a post radius and a nonzero direction");
      }
      const Eigen::Vector3d z = up.normalized();
      const Eigen::Vector3d ref = (std::abs(z[0]) < 0.9) ? Eigen::Vector3d(1.0, 0.0, 0.0)
                                                         : Eigen::Vector3d(0.0, 1.0, 0.0);
      const Eigen::Vector3d x = z.cross(ref).normalized();
      Eigen::Matrix3d r;
      r.col(0) = x;
      r.col(1) = z.cross(x);
      r.col(2) = z;
      part.shape = primitive("cylinder", Eigen::Vector2d(size[0], height));
      part.where = coal::Transform3s(r, centre - z * (0.5 * height));
    } else {
      part.shape = primitive(kind, size);
      part.where = coal::Transform3s(rot, centre);
    }
    part.shape->computeLocalAABB();
    part.sphere_center = part.where.getRotation() * part.shape->aabb_center + part.where.getTranslation();
    part.sphere_radius = static_cast<double>(part.shape->aabb_radius);
    return part;
  }

  std::uint64_t version() const {
    std::lock_guard<std::mutex> lk(mu_);
    return version_;
  }

  // `at_probe`: against the touch probe's collar and body alone the tool ends flat, as its datasheet draws it. A capsule's end
  // stands its radius out of the tool, 24 mm under a flat lens, where a touch on the ball leaves the lens 23 mm over the collar.
  PathCheckResult check_path(const std::string& arm,
                             const PathRows& rows,
                             double step_rad,
                             const Eigen::VectorXd& floors,
                             double self_slack_m,
                             double obstacle_margin_m,
                             bool check_tool,
                             bool at_probe = false) const {
    PathCheckResult res;
    if (rows.rows() == 0) return res;

    const auto parts = obstacle_snapshot();

    const auto& pairs = self_pairs_.at(arm);
    require_floors(floors, pairs.size());
    if (!std::isfinite(self_slack_m) || !std::isfinite(obstacle_margin_m)) {
      throw std::invalid_argument("non-finite collision margin");
    }

    std::vector<ActiveBody> active_bodies;
    for (const auto& b : bodies_) {
      if (b.arm != arm || b.is_fixed_base || b.is_needle || (!check_tool && b.is_tool)) continue;
      active_bodies.push_back({&b, 0.0});
    }
    PartGroups groups(parts);
    std::vector<double> start(groups.gaps.size());
    const coal::DistanceRequest req;
    coal::DistanceResult dres;
    double self_start_dist = std::numeric_limits<double>::infinity();
    visit_path(arm, rows, step_rad, [&](int k, const pinocchio::GeometryData& gdata) {
      double row_self_min = std::numeric_limits<double>::infinity();
      for (std::size_t p = 0; p < pairs.size(); ++p) {
        const int i = pairs[p].first;
        const int j = pairs[p].second;
        const double raw = pair_distance(gdata, i, j, req, dres);
        const double left = raw - floors[static_cast<Eigen::Index>(p)];
        if (left < row_self_min) row_self_min = left;
        if (left < res.self_dist) {
          res.self_dist = left;
          res.self_raw = raw;
          res.self_body_a = geom_model_.geometryObjects[i].name;
          res.self_body_b = geom_model_.geometryObjects[j].name;
          res.self_row = k;
        }
      }
      if (k == 0) {
        self_start_dist = row_self_min;
      }

      if (!parts.empty()) {
        measure_parts(gdata, k, active_bodies, parts, groups, req, dres, at_probe);
        if (k == 0) {
          for (std::size_t s = 0; s < start.size(); ++s) start[s] = groups.gaps[s].distance_m;
        }
      }
    });

    if (res.self_dist < 0.0 && res.self_dist < self_start_dist - self_slack_m) {
      res.self_refused = true;
      return res;
    }

    // Test escape from each part separately, retaining the first part on ties.
    for (std::size_t s = 0; s < groups.gaps.size(); ++s) {
      const auto& gap = groups.gaps[s];
      if (gap.distance_m < obstacle_margin_m && gap.distance_m < start[s] - self_slack_m &&
          gap.distance_m < res.obs_dist) {
        res.obs_refused = true;
        res.obs_dist = gap.distance_m;
        res.obs_raw = gap.raw_m;
        res.obs_body_a = gap.body_a;
        res.obs_name = gap.body_b;
        res.obs_row = gap.row;
      }
    }
    return res;
  }

  double pose_clearance_m(const std::string& arm, const Eigen::VectorXd& q,
                          const Eigen::VectorXd& floors, double obstacle_margin_m,
                          bool check_tool) const {
    const auto parts = obstacle_snapshot();
    const auto& pairs = self_pairs_.at(arm);
    require_floors(floors, pairs.size());
    if (!std::isfinite(obstacle_margin_m)) throw std::invalid_argument("non-finite collision margin");
    pinocchio::GeometryData gdata(geom_model_);
    place_pose(arm, q, gdata);
    const coal::DistanceRequest req;
    coal::DistanceResult dres;
    double self_gap = std::numeric_limits<double>::infinity();
    for (std::size_t p = 0; p < pairs.size(); ++p) {
      const int i = pairs[p].first;
      const int j = pairs[p].second;
      const double raw = pair_distance(gdata, i, j, req, dres);
      const double left = raw - floors[static_cast<Eigen::Index>(p)];
      if (left < self_gap) self_gap = left;
    }
    if (self_gap < 0.0 || parts.empty()) return self_gap;

    double obs_best = std::numeric_limits<double>::infinity();
    for (const auto& b : bodies_) {
      if (b.arm != arm || b.is_fixed_base || b.is_needle || (!check_tool && b.is_tool)) continue;
      const auto& placed = gdata.oMg[b.idx];
      const coal::CollisionGeometry* bgeom = geom_model_.geometryObjects[b.idx].geometry.get();
      const coal::Transform3s at(placed.rotation(), placed.translation());
      const Eigen::Vector3d centre = placed.rotation() * b.aabb_center + placed.translation();
      for (const auto& part : parts) {
        if ((centre - part.sphere_center).norm() - b.aabb_radius - part.sphere_radius >= obs_best) continue;
        dres.clear();
        const double raw = coal::distance(bgeom, at, part.shape.get(), part.where, req, dres);
        if (raw < obs_best) obs_best = raw;
      }
    }
    return std::min(self_gap, obs_best - obstacle_margin_m);
  }

  Eigen::VectorXd self_gaps(const std::string& arm, const Eigen::VectorXd& q) const {
    const auto& pairs = self_pairs_.at(arm);
    Eigen::VectorXd out(static_cast<Eigen::Index>(pairs.size()));
    pinocchio::GeometryData gdata(geom_model_);
    place_pose(arm, q, gdata);
    const coal::DistanceRequest req;
    coal::DistanceResult dres;
    for (std::size_t p = 0; p < pairs.size(); ++p) {
      const int i = pairs[p].first;
      const int j = pairs[p].second;
      out[static_cast<Eigen::Index>(p)] = pair_distance(gdata, i, j, req, dres);
    }
    return out;
  }

  std::vector<PartGapResult> parts_clearances(
      const std::string& arm,
      const PathRows& rows,
      const std::vector<ObstaclePart>& parts,
      const std::vector<std::pair<std::string, double>>& pads,
      const std::vector<std::string>& skip_prefixes,
      double max_step_rad) const {
    if (rows.rows() == 0 || parts.empty()) return {};

    for (const auto& pad : pads) {
      if (!std::isfinite(pad.second)) throw std::invalid_argument("non-finite body pad");
    }
    std::vector<ActiveBody> active_bodies;
    active_bodies.reserve(bodies_.size());
    for (const auto& b : bodies_) {
      if (b.arm != arm) continue;
      bool skip = false;
      for (const auto& pref : skip_prefixes) {
        if (b.short_name.rfind(pref, 0) == 0) {
          skip = true;
          break;
        }
      }
      if (skip) continue;
      double pad = 0.0;
      for (const auto& kv : pads) {
        if (b.short_name.rfind(kv.first, 0) == 0) {
          pad = kv.second;
          break;
        }
      }
      active_bodies.push_back({&b, pad});
    }
    if (active_bodies.empty()) return {};

    PartGroups groups(parts);
    const coal::DistanceRequest req;
    coal::DistanceResult dres;
    visit_path(arm, rows, max_step_rad, [&](int k, const pinocchio::GeometryData& gdata) {
      measure_parts(gdata, k, active_bodies, parts, groups, req, dres);
    });
    return std::move(groups.gaps);
  }

  double person_gap_m(
      const std::string& arm,
      const PathRows& rows,
      double max_step_rad) const {
    std::vector<ObstaclePart> person;
    {
      std::lock_guard<std::mutex> lk(mu_);
      person = person_;
    }
    if (person.empty() || rows.rows() == 0) {
      return std::numeric_limits<double>::infinity();
    }
    const std::vector<std::string> skip{"base_link", "tool", "tattoo_needle"};
    const auto gaps = parts_clearances(arm, rows, person, {}, skip, max_step_rad);
    double best = std::numeric_limits<double>::infinity();
    for (const auto& g : gaps) {
      if (g.distance_m < best) best = g.distance_m;
    }
    return best;
  }

 private:
  void append_body(const std::string& name, int parent_joint, int parent_frame,
                   const Eigen::Matrix4d& placement, const std::shared_ptr<coal::CollisionGeometry>& geom) {
    geom->computeLocalAABB();
    pinocchio::SE3 se3(placement.block<3, 3>(0, 0), placement.block<3, 1>(0, 3));
    pinocchio::GeometryObject obj(name, static_cast<pinocchio::JointIndex>(parent_joint),
                                  static_cast<pinocchio::FrameIndex>(parent_frame), se3, geom);
    const int idx = static_cast<int>(geom_model_.addGeometryObject(obj));

    BodyMeta meta;
    meta.idx = idx;
    meta.name = name;
    const auto slash = name.find('/');
    meta.arm = (slash == std::string::npos) ? name : name.substr(0, slash);
    meta.short_name = (slash == std::string::npos) ? name : name.substr(slash + 1);
    meta.is_fixed_base = (meta.short_name.rfind("base_link", 0) == 0);
    meta.is_tool = (meta.short_name.rfind("tool", 0) == 0);
    meta.is_needle = (meta.short_name.rfind("tattoo_needle", 0) == 0);
    meta.aabb_center = geom->aabb_center;
    meta.aabb_radius = static_cast<double>(geom->aabb_radius);
    bodies_.push_back(std::move(meta));
    ++version_;
  }

  static std::shared_ptr<coal::CollisionGeometry> primitive(const std::string& kind, const Eigen::VectorXd& size) {
    if (size.allFinite() && (size.array() >= 0.0).all()) {
      if (size.size() == 3) {
        if (kind == "box") return std::make_shared<coal::Box>(size[0], size[1], size[2]);
        if (kind == "ellipsoid") return std::make_shared<coal::Ellipsoid>(size[0], size[1], size[2]);
      }
      if (size.size() == 2) {
        if (kind == "capsule") return std::make_shared<coal::Capsule>(size[0], size[1]);
        if (kind == "cylinder") return std::make_shared<coal::Cylinder>(size[0], size[1]);
      }
      if (size.size() == 1 && kind == "sphere") return std::make_shared<coal::Sphere>(size[0]);
    }
    throw std::invalid_argument("invalid collision shape or dimensions for " + kind);
  }

  std::vector<ObstaclePart> obstacle_snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<ObstaclePart> parts;
    for (const auto& kv : slots_) parts.insert(parts.end(), kv.second.begin(), kv.second.end());
    return parts;
  }

  struct ActiveBody {
    const BodyMeta* meta;
    double pad;
  };

  // Several shapes may describe a single named part. Keep one running minimum
  // per name, in the order the parts first appeared.
  struct PartGroups {
    std::vector<std::size_t> index;
    std::vector<PartGapResult> gaps;

    explicit PartGroups(const std::vector<ObstaclePart>& parts) {
      std::unordered_map<std::string, std::size_t> names;
      index.reserve(parts.size());
      for (const auto& part : parts) {
        const auto [it, inserted] = names.emplace(part.name, gaps.size());
        if (inserted) gaps.emplace_back().body_b = part.name;
        index.push_back(it->second);
      }
    }
  };

  void measure_parts(const pinocchio::GeometryData& gdata, int row,
                     const std::vector<ActiveBody>& active, const std::vector<ObstaclePart>& parts,
                     PartGroups& groups, const coal::DistanceRequest& req, coal::DistanceResult& dres,
                     bool at_probe = false) const {
    for (const auto& [body, pad] : active) {
      const auto& placed = gdata.oMg[body->idx];
      const auto* geom = geom_model_.geometryObjects[body->idx].geometry.get();
      const coal::Transform3s at(placed.rotation(), placed.translation());
      const Eigen::Vector3d centre = placed.rotation() * body->aabb_center + placed.translation();
      for (std::size_t i = 0; i < parts.size(); ++i) {
        const auto& part = parts[i];
        auto& gap = groups.gaps[groups.index[i]];
        const double lower = (centre - part.sphere_center).norm() - body->aabb_radius - part.sphere_radius - pad;
        if (lower >= gap.distance_m) continue;
        dres.clear();
        const auto* shape = at_probe && part.touch_probe && body->flat ? body->flat.get() : geom;
        const double raw = coal::distance(shape, at, part.shape.get(), part.where, req, dres);
        if (raw - pad < gap.distance_m) {
          gap.distance_m = raw - pad;
          gap.body_a = body->name;
          gap.row = row;
          gap.raw_m = raw;
        }
      }
    }
  }

  static void require_floors(const Eigen::VectorXd& floors, std::size_t count) {
    if (floors.size() != static_cast<Eigen::Index>(count) || !floors.allFinite()) {
      throw std::invalid_argument("expected one finite floor per self pair");
    }
  }

  void place_pose(const std::string& arm, const Eigen::VectorXd& q, pinocchio::GeometryData& gdata) const {
    const auto& iq = arm_iq_.at(arm);
    const int width = static_cast<int>(iq.size());
    if (q.size() < width || !q.head(width).allFinite()) {
      throw std::invalid_argument("expected a finite position for each arm joint");
    }
    pinocchio::Data data(model_);
    Eigen::VectorXd full = pinocchio::neutral(model_);
    for (int i = 0; i < width; ++i) full[iq[i]] = q[i];
    pinocchio::updateGeometryPlacements(model_, data, geom_model_, gdata, full);
  }

  // Check the whole trajectory first. A NaN in a skipped row otherwise disappears
  // from the maximum displacement and a malformed path can be reported clear.
  template <typename Visit>
  void visit_path(const std::string& arm, const PathRows& rows, double step_rad, Visit visit) const {
    const auto& iq = arm_iq_.at(arm);
    const auto& revolute = arm_revolute_.at(arm);
    const int width = static_cast<int>(iq.size());
    if (rows.cols() < width || !rows.leftCols(width).allFinite()) {
      throw std::invalid_argument("expected a finite position for each arm joint in every row");
    }
    if (!std::isfinite(step_rad)) throw std::invalid_argument("non-finite collision step");

    pinocchio::Data data(model_);
    pinocchio::GeometryData gdata(geom_model_);
    Eigen::VectorXd full = pinocchio::neutral(model_);
    int last = -1;
    for (int k = 0; k < rows.rows(); ++k) {
      if (last >= 0 && k < rows.rows() - 1) {
        double delta = 0.0;
        for (int r : revolute) delta = std::max(delta, std::abs(rows(k, r) - rows(last, r)));
        if (delta < step_rad) continue;
      }
      last = k;
      for (int i = 0; i < width; ++i) full[iq[i]] = rows(k, i);
      pinocchio::updateGeometryPlacements(model_, data, geom_model_, gdata, full);
      visit(k, gdata);
    }
  }

  double pair_distance(const pinocchio::GeometryData& gdata, int i, int j,
                       const coal::DistanceRequest& req, coal::DistanceResult& dres) const {
    const auto& mi = gdata.oMg[i];
    const auto& mj = gdata.oMg[j];
    dres.clear();
    return coal::distance(geom_model_.geometryObjects[i].geometry.get(),
                          coal::Transform3s(mi.rotation(), mi.translation()),
                          geom_model_.geometryObjects[j].geometry.get(),
                          coal::Transform3s(mj.rotation(), mj.translation()), req, dres);
  }

  pinocchio::Model model_;
  pinocchio::GeometryModel geom_model_;
  std::vector<BodyMeta> bodies_;
  std::unordered_map<std::string, std::vector<int>> arm_iq_;
  std::unordered_map<std::string, std::vector<int>> arm_revolute_;
  std::unordered_map<std::string, std::vector<std::pair<int, int>>> self_pairs_;

  mutable std::mutex mu_;
  // Match the source guard's keepouts, obstacles, station tie order.
  std::map<std::string, std::vector<ObstaclePart>> slots_;
  std::vector<ObstaclePart> person_;
  std::uint64_t version_ = 0;
};

}  // namespace tatbot_motion

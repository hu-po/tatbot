#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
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
};

struct ObstaclePart {
  std::string name;
  std::shared_ptr<coal::CollisionGeometry> shape;
  coal::Transform3s where;
  Eigen::Vector3d sphere_center = Eigen::Vector3d::Zero();
  double sphere_radius = 0.0;
};

struct PathCheckResult {
  // Self clearance
  bool self_refused = false;
  double self_dist = std::numeric_limits<double>::infinity();
  double self_raw = std::numeric_limits<double>::quiet_NaN();
  std::string self_body_a;
  std::string self_body_b;
  int self_row = -1;

  // Obstacle clearance
  bool obs_refused = false;
  double obs_dist = std::numeric_limits<double>::infinity();
  double obs_raw = std::numeric_limits<double>::quiet_NaN();
  std::string obs_body_a;
  std::string obs_name;
  int obs_row = -1;
};

class NativeCollisionScene {
 public:
  explicit NativeCollisionScene(const std::string& urdf_xml) {
    pinocchio::urdf::buildModelFromXML(urdf_xml, model_);
  }

  void add_arm(const std::string& arm, const std::vector<int>& iq, const std::vector<int>& revolute) {
    arm_iq_[arm] = iq;
    arm_revolute_[arm] = revolute;
  }

  void add_body(const std::string& name, int parent_joint, int parent_frame,
                const Eigen::Matrix4d& placement, const std::string& kind,
                const Eigen::VectorXd& params,
                const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& verts,
                const Eigen::Matrix<int, Eigen::Dynamic, 3, Eigen::RowMajor>& tris) {
    std::shared_ptr<coal::CollisionGeometry> geom;
    if (kind == "convex") {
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
    } else if (kind == "box") {
      geom = std::make_shared<coal::Box>(params[0], params[1], params[2]);
    } else if (kind == "capsule") {
      geom = std::make_shared<coal::Capsule>(params[0], params[1]);
    } else if (kind == "cylinder") {
      geom = std::make_shared<coal::Cylinder>(params[0], params[1]);
    } else if (kind == "sphere") {
      geom = std::make_shared<coal::Sphere>(params[0]);
    } else if (kind == "ellipsoid") {
      geom = std::make_shared<coal::Ellipsoid>(params[0], params[1], params[2]);
    } else {
      throw std::invalid_argument("Unsupported collision body kind: " + kind);
    }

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
  }

  void set_self_pairs(const std::string& arm, const std::vector<std::pair<int, int>>& pairs) {
    self_pairs_[arm] = pairs;
  }

  void clear_slot(const std::string& slot) {
    std::lock_guard<std::mutex> lk(mu_);
    slots_[slot].clear();
    ++version_;
  }

  void set_slot_parts(const std::string& slot, const std::vector<ObstaclePart>& parts) {
    std::lock_guard<std::mutex> lk(mu_);
    slots_[slot] = parts;
    ++version_;
  }

  static ObstaclePart make_part(const std::string& name, const std::string& kind,
                                const Eigen::Vector3d& centre, const Eigen::VectorXd& size,
                                const Eigen::Matrix3d& rot, double height,
                                const Eigen::Vector3d& up) {
    ObstaclePart part;
    part.name = name;
    if (kind == "post") {
      const Eigen::Vector3d z = up.normalized();
      const Eigen::Vector3d ref = (std::abs(z[0]) < 0.9) ? Eigen::Vector3d(1.0, 0.0, 0.0)
                                                         : Eigen::Vector3d(0.0, 1.0, 0.0);
      const Eigen::Vector3d x = z.cross(ref).normalized();
      Eigen::Matrix3d r;
      r.col(0) = x;
      r.col(1) = z.cross(x);
      r.col(2) = z;
      part.shape = std::make_shared<coal::Cylinder>(size[0], height);
      part.where = coal::Transform3s(r, centre - z * (0.5 * height));
    } else if (kind == "ellipsoid") {
      part.shape = std::make_shared<coal::Ellipsoid>(size[0], size[1], size[2]);
      part.where = coal::Transform3s(rot, centre);
    } else if (kind == "box") {
      part.shape = std::make_shared<coal::Box>(size[0], size[1], size[2]);
      part.where = coal::Transform3s(rot, centre);
    } else {
      part.shape = std::make_shared<coal::Sphere>(size[0]);
      part.where = coal::Transform3s(Eigen::Matrix3d::Identity(), centre);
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

  PathCheckResult check_path(const std::string& arm,
                             const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& rows,
                             double step_rad,
                             const Eigen::VectorXd& floors,
                             double self_slack_m,
                             double obstacle_margin_m,
                             bool check_tool) const {
    PathCheckResult res;
    const int n_rows = static_cast<int>(rows.rows());
    if (n_rows == 0) return res;

    // Snapshot obstacle parts under tiny mutex; everything else is lock-free & GIL-free.
    std::vector<ObstaclePart> parts;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (const auto& kv : slots_) {
        parts.insert(parts.end(), kv.second.begin(), kv.second.end());
      }
    }

    const auto& iq = arm_iq_.at(arm);
    const auto& revolute = arm_revolute_.at(arm);
    const auto& pairs = self_pairs_.at(arm);
    const int n_arm_q = static_cast<int>(iq.size());

    // Active arm bodies for obstacle check
    std::vector<const BodyMeta*> active_bodies;
    active_bodies.reserve(bodies_.size());
    for (const auto& b : bodies_) {
      if (b.arm != arm) continue;
      if (b.is_fixed_base || b.is_needle) continue;
      if (!check_tool && b.is_tool) continue;
      active_bodies.push_back(&b);
    }

    // Group obstacle indices by part name (multiple shapes can share one name)
    std::unordered_map<std::string, int> name_to_slot;
    std::vector<std::string> part_names;
    std::vector<int> part_slot(parts.size());
    for (std::size_t idx = 0; idx < parts.size(); ++idx) {
      auto it = name_to_slot.find(parts[idx].name);
      if (it == name_to_slot.end()) {
        const int s = static_cast<int>(part_names.size());
        name_to_slot[parts[idx].name] = s;
        part_names.push_back(parts[idx].name);
        part_slot[idx] = s;
      } else {
        part_slot[idx] = it->second;
      }
    }
    const int n_unique = static_cast<int>(part_names.size());
    std::vector<double> obs_best(n_unique, std::numeric_limits<double>::infinity());
    std::vector<double> obs_start(n_unique, std::numeric_limits<double>::infinity());
    std::vector<int> obs_best_body(n_unique, -1);
    std::vector<int> obs_best_row(n_unique, -1);

    pinocchio::Data data(model_);
    pinocchio::GeometryData gdata(geom_model_);
    Eigen::VectorXd q_full = pinocchio::neutral(model_);
    const coal::DistanceRequest req;
    coal::DistanceResult dres;

    double self_start_dist = std::numeric_limits<double>::infinity();
    int last_row = -1;

    for (int k = 0; k < n_rows; ++k) {
      if (last_row >= 0 && k < n_rows - 1) {
        double max_d = 0.0;
        for (int r : revolute) {
          const double d = std::abs(rows(k, r) - rows(last_row, r));
          if (d > max_d) max_d = d;
        }
        if (max_d < step_rad) continue;
      }
      last_row = k;

      for (int i = 0; i < n_arm_q; ++i) {
        q_full[iq[i]] = rows(k, i);
      }
      pinocchio::updateGeometryPlacements(model_, data, geom_model_, gdata, q_full);

      // 1. Self pairs
      double row_self_min = std::numeric_limits<double>::infinity();
      for (std::size_t p = 0; p < pairs.size(); ++p) {
        const int i = pairs[p].first;
        const int j = pairs[p].second;
        const auto& mi = gdata.oMg[i];
        const auto& mj = gdata.oMg[j];
        dres.clear();
        const double raw = coal::distance(
            geom_model_.geometryObjects[i].geometry.get(),
            coal::Transform3s(mi.rotation(), mi.translation()),
            geom_model_.geometryObjects[j].geometry.get(),
            coal::Transform3s(mj.rotation(), mj.translation()),
            req, dres);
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

      // 2. Obstacles / keep-outs / station parts (same updateGeometryPlacements!)
      if (!parts.empty()) {
        for (const BodyMeta* b : active_bodies) {
          const auto& placed = gdata.oMg[b->idx];
          const coal::CollisionGeometry* bgeom = geom_model_.geometryObjects[b->idx].geometry.get();
          const coal::Transform3s at(placed.rotation(), placed.translation());
          const Eigen::Vector3d centre = placed.rotation() * b->aabb_center + placed.translation();
          for (std::size_t pi = 0; pi < parts.size(); ++pi) {
            const int s = part_slot[pi];
            const auto& part = parts[pi];
            const double cur_best = obs_best[s];
            const double lb = (centre - part.sphere_center).norm() - b->aabb_radius - part.sphere_radius;
            if (k > 0 && lb >= cur_best) continue;
            if (k == 0 && lb >= obs_start[s] && lb >= cur_best) continue;
            dres.clear();
            const double raw = coal::distance(bgeom, at, part.shape.get(), part.where, req, dres);
            if (k == 0 && raw < obs_start[s]) {
              obs_start[s] = raw;
            }
            if (raw < obs_best[s]) {
              obs_best[s] = raw;
              obs_best_body[s] = b->idx;
              obs_best_row[s] = k;
            }
          }
        }
      }
    }

    // Evaluate self refusal
    if (res.self_dist < 0.0 && res.self_dist < self_start_dist - self_slack_m) {
      res.self_refused = true;
      return res;
    }

    // Evaluate obstacle refusal (sorted by tightest gap, matching Guard._obstacle_refusal)
    if (!parts.empty()) {
      std::vector<int> near;
      for (int s = 0; s < n_unique; ++s) {
        if (obs_best[s] < obstacle_margin_m) {
          near.push_back(s);
        }
      }
      std::sort(near.begin(), near.end(), [&](int a, int b) { return obs_best[a] < obs_best[b]; });
      for (int s : near) {
        if (obs_best[s] < obs_start[s] - self_slack_m) {
          res.obs_refused = true;
          res.obs_dist = obs_best[s];
          res.obs_raw = obs_best[s];
          res.obs_body_a = geom_model_.geometryObjects[obs_best_body[s]].name;
          res.obs_name = part_names[s];
          res.obs_row = obs_best_row[s];
          return res;
        }
      }
    }
    return res;
  }

  double pose_clearance_m(const std::string& arm, const Eigen::VectorXd& q,
                          const Eigen::VectorXd& floors, double obstacle_margin_m,
                          bool check_tool) const {
    std::vector<ObstaclePart> parts;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (const auto& kv : slots_) {
        parts.insert(parts.end(), kv.second.begin(), kv.second.end());
      }
    }
    const auto& iq = arm_iq_.at(arm);
    const auto& pairs = self_pairs_.at(arm);
    pinocchio::Data data(model_);
    pinocchio::GeometryData gdata(geom_model_);
    Eigen::VectorXd q_full = pinocchio::neutral(model_);
    for (std::size_t i = 0; i < iq.size(); ++i) {
      q_full[iq[i]] = q[static_cast<Eigen::Index>(i)];
    }
    pinocchio::updateGeometryPlacements(model_, data, geom_model_, gdata, q_full);

    const coal::DistanceRequest req;
    coal::DistanceResult dres;
    double self_gap = std::numeric_limits<double>::infinity();
    for (std::size_t p = 0; p < pairs.size(); ++p) {
      const int i = pairs[p].first;
      const int j = pairs[p].second;
      const auto& mi = gdata.oMg[i];
      const auto& mj = gdata.oMg[j];
      dres.clear();
      const double raw = coal::distance(
          geom_model_.geometryObjects[i].geometry.get(),
          coal::Transform3s(mi.rotation(), mi.translation()),
          geom_model_.geometryObjects[j].geometry.get(),
          coal::Transform3s(mj.rotation(), mj.translation()),
          req, dres);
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

 private:
  pinocchio::Model model_;
  pinocchio::GeometryModel geom_model_;
  std::vector<BodyMeta> bodies_;
  std::unordered_map<std::string, std::vector<int>> arm_iq_;
  std::unordered_map<std::string, std::vector<int>> arm_revolute_;
  std::unordered_map<std::string, std::vector<std::pair<int, int>>> self_pairs_;

  mutable std::mutex mu_;
  std::unordered_map<std::string, std::vector<ObstaclePart>> slots_;
  std::uint64_t version_ = 0;
};

}  // namespace tatbot_motion

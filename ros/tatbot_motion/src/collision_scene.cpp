#include "tatbot_motion/collision_native.hpp"
#include "tatbot_motion/collision_guard.hpp"

#include <coal/BVH/BVH_model.h>
#include <pinocchio/algorithm/frames.hpp>
#include <sstream>

namespace tatbot_motion {
namespace {

std::string local_paths(std::string xml) {
  // Coal opens plain paths. Keep the leading slash of an absolute path.
  for (const std::string prefix : {"filename=\"file://", "filename=\"file:"}) {
    auto i = xml.find(prefix);
    while (i != std::string::npos) {
      xml.replace(i, prefix.size(), "filename=\"");
      i = xml.find(prefix, i + 10);
    }
  }
  return xml;
}

}  // namespace

std::unique_ptr<NativeCollisionScene> NativeCollisionScene::from_urdf(
    const std::string& xml, const Tools& tools) {
  const auto description = local_paths(xml);
  auto scene = std::make_unique<NativeCollisionScene>(description);
  std::istringstream stream(description);
  pinocchio::GeometryModel geometry;
  pinocchio::urdf::buildGeom(scene->model_, stream, pinocchio::COLLISION, geometry);
  for (const auto& body : geometry.geometryObjects) {
    const Eigen::Matrix4d pose = body.placement.toHomogeneousMatrix();
    if (!pose.allFinite()) throw std::invalid_argument("invalid collision body placement");
    auto shape = body.geometry;
    if (auto mesh = std::dynamic_pointer_cast<coal::BVHModelBase>(shape)) {
      RowMatX3d points(mesh->num_vertices, 3);
      for (Eigen::Index i = 0; i < points.rows(); ++i) points.row(i) = mesh->vertices->at(i).transpose();
      if (const auto hull = prepared_hull(points, body.meshScale)) {
        scene->add_body(body.name, body.parentJoint, body.parentFrame, pose, "convex", {}, hull->first, hull->second);
        continue;
      }
      shape.reset(coal::ConvexBase::convexHull(mesh->vertices, mesh->num_vertices, true, "Qt"));
    } else if (auto box = std::dynamic_pointer_cast<coal::Box>(shape)) {
      shape = primitive("box", 2. * box->halfSide);
    } else if (auto sphere = std::dynamic_pointer_cast<coal::Sphere>(shape)) {
      shape = primitive("sphere", Eigen::VectorXd::Constant(1, sphere->radius));
    } else if (auto cylinder = std::dynamic_pointer_cast<coal::Cylinder>(shape)) {
      shape = primitive("cylinder", Eigen::Vector2d(cylinder->radius, 2. * cylinder->halfLength));
    } else if (auto capsule = std::dynamic_pointer_cast<coal::Capsule>(shape)) {
      shape = primitive("capsule", Eigen::Vector2d(capsule->radius, 2. * capsule->halfLength));
    } else if (auto ellipsoid = std::dynamic_pointer_cast<coal::Ellipsoid>(shape)) {
      shape = primitive("ellipsoid", ellipsoid->radii);
    } else {
      throw std::invalid_argument("unsupported collision geometry for " + body.name);
    }
    if (!shape) throw std::invalid_argument("missing collision geometry for " + body.name);
    scene->append_body(body.name, body.parentJoint, body.parentFrame, pose, shape);
  }
  for (const auto& [arm, profile] : tools) {
    const auto name = arm + "/tattoo_pen";
    const auto id = scene->model_.getFrameId(name);
    if (id >= scene->model_.frames.size())
      throw std::invalid_argument("the model has no " + name + " for the " + arm + " arm's tool");
    const auto& frame = scene->model_.frames[id];
    int i = 0;
    for (const auto& [z, length, radius] : tool_capsules(profile)) {
      const pinocchio::SE3 local(Eigen::Matrix3d::Identity(), Eigen::Vector3d(0., 0., z));
      const auto placement = frame.placement * local;
      scene->add_body(arm + "/tool_" + std::to_string(i++), frame.parentJoint, id, placement.toHomogeneousMatrix(),
                      "capsule", Eigen::Vector2d(radius, length), {}, {});
      scene->bodies_.back().flat = primitive("cylinder", Eigen::Vector2d(radius, length));
    }
  }
  return scene;
}

std::vector<int> NativeCollisionScene::configure_arm(
    const std::string& arm, const std::vector<std::string>& joints, const std::vector<int>& revolute) {
  std::vector<int> indices;
  for (const auto& joint : joints) {
    if (!model_.existJointName(joint)) throw std::invalid_argument("unknown collision joint " + joint);
    indices.push_back(model_.idx_qs[model_.getJointId(joint)]);
  }
  add_arm(arm, indices, revolute);
  build_self_pairs(arm);
  return indices;
}

Eigen::Matrix4d NativeCollisionScene::frame_pose(const std::string& name) const {
  pinocchio::Data data(model_);
  const auto id = model_.getFrameId(name);
  if (id >= model_.frames.size()) throw std::invalid_argument("unknown collision frame " + name);
  pinocchio::framesForwardKinematics(model_, data, pinocchio::neutral(model_));
  return data.oMf[id].toHomogeneousMatrix();
}

}  // namespace tatbot_motion

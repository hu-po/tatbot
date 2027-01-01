#include "tatbot_motion/obstacles.hpp"

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace tatbot_motion;

namespace {

Eigen::Vector3d vector3(py::handle value) {
  try {
    return py::cast<Eigen::Vector3d>(value);
  } catch (const py::cast_error&) {
    throw py::value_error("expected three obstacle coordinates");
  }
}

ObstacleSpec descriptor(const py::sequence& row) {
  using Kind = ObstacleSpec::Kind;
  const auto name = row[0].cast<std::string>();
  const auto kind = row[1].cast<std::string>();
  const auto centre = vector3(row[2]);
  if (kind == "box" || kind == "ellipsoid") {
    ObstacleSpec spec{name, kind == "box" ? Kind::Box : Kind::Ellipsoid, centre, vector3(row[3])};
    if (row.size() > 4) spec.rotation = row[4].cast<Eigen::Matrix3d>();
    return spec;
  }
  // Legacy point obstacles can have application-specific labels in the kind field.
  ObstacleSpec spec{name, Kind::Sphere, centre, Eigen::VectorXd::Constant(1, py::float_(row[3]))};
  if (kind == "post") {
    spec.kind = Kind::Post;
    spec.height = py::float_(row[4]);
    spec.up = vector3(row[5]);
  }
  return spec;
}

py::list descriptors(const ObstacleBatch& batch) {
  py::list out;
  for (const auto& p : batch.parts) {
    const auto kind = p.kind_name();
    if (p.kind == ObstacleSpec::Kind::Post)
      out.append(py::make_tuple(p.name, kind, p.centre, p.size[0], p.height, p.up));
    else if (p.kind == ObstacleSpec::Kind::Sphere)
      out.append(py::make_tuple(p.name, kind, p.centre, p.size[0]));
    else
      out.append(py::make_tuple(p.name, kind, p.centre, py::make_tuple(p.size[0], p.size[1], p.size[2]), p.rotation));
  }
  return out;
}

double number(py::handle value, const std::string& prefix, const char* key) {
  if (PyBool_Check(value.ptr()) || !(PyFloat_Check(value.ptr()) || PyLong_Check(value.ptr())))
    throw py::value_error(prefix + " has " + key + " " + py::repr(value).cast<std::string>() + ", not a number");
  return py::cast<double>(value);
}

KeepoutSpec keepout(const py::dict& row, const std::string& source, bool housing) {
  KeepoutSpec spec;
  spec.name = row["id"].cast<std::string>();
  const auto prefix = source + ": obstacle '" + spec.name + "'";
  if (!housing && row.contains("safety_margin_m"))
    spec.safety_margin_m = number(row["safety_margin_m"], prefix, "safety_margin_m");
  if (!housing && row.contains("uncertainty_m"))
    spec.uncertainty_m = row["uncertainty_m"].cast<std::vector<double>>();
  spec.centre = vector3(row["center_m"]);
  spec.rpy_rad = vector3(row["rpy_rad"]);
  const auto kind = row["kind"].cast<std::string>();
  if (kind == "box") {
    const auto size = row.attr("get")("size_m");
    if (!(py::isinstance<py::list>(size) || py::isinstance<py::tuple>(size)) || py::len(size) != 3)
      throw py::value_error(prefix + " has size_m " + py::repr(size).cast<std::string>() + ", not three lengths");
    Eigen::Vector3d lengths;
    for (int i = 0; i < 3; ++i) lengths[i] = number(size[py::int_(i)], prefix, "size_m");
    spec.dimensions = lengths;
  } else if (kind == "cylinder") {
    const double h = number(row.attr("get")("height_m"), prefix, "height_m");
    spec.dimensions = KeepoutCylinder{number(row.attr("get")("radius_m"), prefix, "radius_m"), h};
  } else {
    throw py::value_error(prefix + " is '" + kind + "', not a box or a cylinder");
  }
  return spec;
}

}  // namespace

void bind_obstacles(py::module_& m) {
  py::class_<ObstacleBatch>(m, "ObstacleBatch")
      .def(py::init([](py::iterable parts) {
        ObstacleBatch batch;
        for (auto part : parts) batch.parts.push_back(descriptor(py::tuple(py::reinterpret_borrow<py::object>(part))));
        return batch;
      }))
      .def_static("keepouts", [](py::iterable rows, bool inflate, const std::string& source, bool housing) {
        std::vector<KeepoutSpec> specs;
        for (auto row : rows) specs.push_back(keepout(py::cast<py::dict>(row), source, housing));
        py::gil_scoped_release release;
        return ObstacleBatch::keepouts(specs, inflate, source, housing);
      }, py::arg("rows"), py::arg("inflate"), py::arg("source"), py::arg("measured_housing") = false)
      .def("placed", &ObstacleBatch::placed, py::call_guard<py::gil_scoped_release>())
      .def("descriptors", &descriptors);
}

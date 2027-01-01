#include "tatbot_motion/page_surface.hpp"
#include "tatbot_motion/surface_chart.hpp"

#include <boost/json/src.hpp>
#include <stdexcept>

namespace tatbot_motion {

std::string to_json(const MeasuredField& field) {
  namespace json = boost::json;
  if (!field.coeffs.allFinite()) throw std::invalid_argument("cannot record a nonfinite page value");
  json::array rows;
  for (Eigen::Index i = 0; i < field.coeffs.rows(); ++i) {
    json::array row;
    for (Eigen::Index j = 0; j < field.coeffs.cols(); ++j) row.emplace_back(field.coeffs(i, j));
    rows.emplace_back(std::move(row));
  }
  return json::serialize(json::object{{"extent", json::value_from(field.extent)}, {"coeffs", std::move(rows)}, {"stiffness", field.stiffness}});
}

PlacedSurface surface_of(const MeasuredField& field, const Eigen::Matrix4d& base_from_page) {
  if (!base_from_page.allFinite()) throw std::invalid_argument("expected a finite base_from_page");
  auto chart = unfold_chart(field.extent, field.coeffs);
  return {base_from_page, {chart.x0, chart.y0, chart.step, std::move(chart.u), std::move(chart.v), field.extent, field.coeffs}};
}

}  // namespace tatbot_motion

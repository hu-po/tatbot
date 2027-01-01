#include "tatbot_session/stroke_ticker.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

#include "tatbot_motion/dispatch.hpp"
#include "tatbot_motion/surface_native.hpp"

namespace tatbot_session {

std::vector<StrokeSample> project_stroke_samples(const std::vector<StrokeObservation>& observations,
                                                const tatbot_motion::DispatchModel& model,
                                                const Eigen::Matrix4d& page_from_base,
                                                const tatbot_motion::StrokeSurface* surface) {
  if (observations.empty()) return {};
  tatbot_motion::RowMatX3d local(observations.size(), 3);
  const auto r = page_from_base.topLeftCorner<3, 3>();
  const auto t = page_from_base.topRightCorner<3, 1>();
  for (Eigen::Index i = 0; i < local.rows(); ++i) {
    const Eigen::Vector3d tip = model.tip(observations[i].joints);
    // Use XYZ order for all three rows, including the height driving the normal foot.
    local.row(i) = (r.col(0) * tip.x() + r.col(1) * tip.y() + r.col(2) * tip.z() + t).transpose();
  }
  tatbot_motion::RowMatX2d xy;
  if (surface) {
    const auto& s = *surface;
    const auto feet = tatbot_motion::surface_feet_impl(s.extent, s.coeffs, (s.coeffs.array() == 0.).all(), local);
    xy = tatbot_motion::chart_to_chart_impl(s.x0, s.y0, s.step, s.u, s.v, feet.xy);
  } else {
    xy = local.leftCols<2>();
  }
  std::vector<StrokeSample> result;
  result.reserve(observations.size());
  for (Eigen::Index i = 0; i < xy.rows(); ++i) {
    result.push_back({observations[i].stamp, observations[i].arc, xy.row(i).transpose()});
  }
  return result;
}

InterruptedStroke::InterruptedStroke(Eigen::Ref<const Phases> phase, Eigen::Index draw, Eigen::Index reached) {
  Eigen::Index last = -1;
  for (Eigen::Index i = 0; i < phase.size(); ++i) {
    if (phase[i] != draw) continue;
    last = i;
    if (i <= reached) visited_.push_back(i);
  }
  past_draw_ = last >= 0 && reached > last;
  if (visited_.empty()) witness_ = reached;
}

void InterruptedStroke::observe(Eigen::Ref<const Tips> sent_tip, const Eigen::Vector3d& tcp) {
  if (visited_.empty()) return;
  if (visited_.back() >= sent_tip.rows()) throw std::out_of_range("missing sent draw knot");
  double best = std::numeric_limits<double>::infinity();
  auto nearest = visited_.front();
  for (const auto i : visited_) {
    // Compare the actual norms in XYZ order. Squared distances can differ
    // even when the rounded distances tie. Keep the first such witness.
    const Eigen::Vector3d d = sent_tip.row(i).transpose() - tcp;
    const double distance = std::sqrt(d.x() * d.x() + d.y() * d.y() + d.z() * d.z());
    if (std::isnan(distance)) {
      nearest = i;
      break;
    }
    if (distance < best) {
      best = distance;
      nearest = i;
    }
  }
  witness_ = nearest;
}

StrokeInterruption InterruptedStroke::resolve(Eigen::Ref<const Eigen::VectorXd> sent_arc, double length_m,
                                               std::optional<Eigen::Index> finish_knot,
                                               std::optional<double> reapproach_m) const {
  if (!witness_) throw std::logic_error("missing measured draw witness");
  if (!finish_knot && !reapproach_m) throw std::invalid_argument("missing resume reapproach");
  // Use the last finite design arc through the witness. Before the first
  // finite sample, resume at that first value, which can already be nonzero.
  std::optional<double> finite;
  for (Eigen::Index i = 0; i < sent_arc.size(); ++i) {
    if (i > *witness_ && finite) break;
    if (std::isfinite(sent_arc[i])) finite = sent_arc[i];
  }
  const double arc = finite.value_or(0.);
  const bool near_end = finish_knot ? *witness_ >= *finish_knot : arc >= length_m - *reapproach_m;
  const bool finished = past_draw_ || near_end;
  return {finished, finished ? length_m : arc};
}
}  // namespace tatbot_session

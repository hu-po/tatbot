#include "limb.hpp"
#include <cmath>
#include <filesystem>
#include <boost/json.hpp>
#include "tatbot_motion/json_matrix.hpp"
#include "tatbot_motion/page_surface.hpp"
#include "tatbot_motion/plan_native.hpp"
#include "tatbot_session/journal.hpp"

namespace tatbot::native {
namespace fs = std::filesystem;
namespace json = boost::json;
namespace {
constexpr double kBeside = 0.020;                     // m: so far beside what was measured the skin goes on by its slope. A line may
                                                      // start as far from a hold
constexpr double kRound = 0.150;                      // m: nobody's limb is rounder than this at its crest
constexpr double kOver = 0.060;                       // m: over its highest place, for the tool that hangs lower than a leaning tip
constexpr const char* kSchema = "tatbot.limb/1";
constexpr double kNone = std::numeric_limits<double>::infinity();

using Rows2 = tatbot_motion::RowMatX2d;

// From a place of a limb it goes on rising by the slope that it has there, as a round one does: this far at most.
double rises(const Eigen::Vector3d& up) { return kRound * (1.0 - std::clamp(up.z(), 0.0, 1.0)); }

struct Highest {
  double z = -kNone;
  Eigen::Vector3d up = Eigen::Vector3d::UnitZ();
  void see(const Eigen::Vector3d& point, const Eigen::Vector3d& normal) {
    if (point.z() > z) z = point.z(), up = normal;
  }
  void see(const Eigen::Matrix<double, 4, 3>& sticker) {
    const Eigen::Vector3d normal = (sticker.row(2) - sticker.row(0)).cross(sticker.row(3) - sticker.row(1)).normalized();
    for (const auto& corner : sticker.rowwise()) see(corner.transpose(), normal.cwiseAbs());
  }
  double top() const { return z + rises(up); }
};

double top_of(const Page& page) {
  Highest out;
  const Pose& base = page.skin ? page.skin->base : page.base_from_page;
  const Eigen::Matrix3d turn = base.topLeftCorner<3, 3>();
  out.see(base.topRightCorner<3, 1>(), turn.col(2));
  if (page.skin) {
    const auto& [left, low, right, high] = page.skin->field.extent;
    constexpr int n = 11;
    Rows2 at(n * n, 2);
    for (int i = 0; i < n * n; ++i) at.row(i) << left + (right - left) * (i % n) / (n - 1), low + (high - low) * (i / n) / (n - 1);
    const auto [z, slope] = tatbot_motion::heightfield_eval_grad(page.skin->field.extent, page.skin->field.coeffs, at);
    for (int i = 0; i < n * n; ++i)
      out.see((base * Eigen::Vector4d(at(i, 0), at(i, 1), z[i], 1)).head<3>(), turn * Eigen::Vector3d(-slope(i, 0), -slope(i, 1), 1).normalized());
  }
  // The stickers, each with its own lean: they stand at both ends, often higher than the strip that was measured.
  const auto record = page.record_json.empty() ? json::value() : json::parse(page.record_json);
  boost::system::error_code none;
  if (const auto* seen = record.find_pointer("/constellation/reference/corners_base", none); seen && seen->is_object())
    for (const auto& [id, corners] : seen->as_object()) out.see(tatbot_motion::json_matrix<4, 3>(corners));
  return out.top();
}

json::value rows(const Eigen::Ref<const tatbot_motion::RowMatXd>& m) {
  json::array out;
  for (const auto& row : m.rowwise()) out.push_back(json::array(row.begin(), row.end()));
  return out;
}
}  // namespace

Over over(const Page& page, const Eigen::Vector3d& point) {
  const Pose& base = page.skin ? page.skin->base : page.base_from_page;
  tatbot_motion::MotionPage view{};
  view.base = base, view.inverse = base.inverse();
  if (page.skin) {
    const auto& field = page.skin->field;
    view.curved = !field.coeffs.isZero(0.0);
    const Eigen::Vector3d at = (view.inverse * point.homogeneous()).head<3>();
    const Eigen::Vector2d low(field.extent[0], field.extent[1]), high(field.extent[2], field.extent[3]);
    if (view.curved && ((at.head<2>() - low).minCoeff() < 0.0 || (high - at.head<2>()).minCoeff() < 0.0)) {
      const Eigen::Vector2d near = at.head<2>().cwiseMax(low.array().matrix() - Eigen::Vector2d::Constant(kBeside)).cwiseMin(high + Eigen::Vector2d::Constant(kBeside));
      const auto [z, slope] = tatbot_motion::heightfield_eval_grad(field.extent, field.coeffs, Rows2(near.transpose()));
      const Eigen::Vector3d up = Eigen::Vector3d(-slope(0, 0), -slope(0, 1), 1).normalized();
      return {base.topLeftCorner<3, 3>() * up, (at.z() - z[0]) * up.z()};
    }
    view.extent = field.extent, view.coeffs = field.coeffs;
  }
  const auto [up, height] = view.normal_and_gap(point);
  return {up, height};
}

Rows2 on_plane(const Page& page, const Rows& print_xy) {
  const Rows2 at = print_xy.leftCols<2>();
  if (!page.skin) return at;
  const auto& map = page.skin->field;
  return tatbot_motion::chart_to_plane_impl(map.x0, map.y0, map.step, map.u, map.v, at);
}
Rows2 on_print(const Page& page, const Rows& plane_xy) {
  const Rows2 at = plane_xy.leftCols<2>();
  if (!page.skin) return at;
  const auto& map = page.skin->field;
  return tatbot_motion::chart_to_chart_impl(map.x0, map.y0, map.step, map.u, map.v, at);
}

double over_all_m(const Eigen::Vector3d& up) { return rises(up) + kOver; }

Limb::Limb(std::string file) : file_(std::move(file)) {}

void Limb::read() {
  page_.reset(), lost_.clear(), top_m_ = -kNone;
  try {
    if (!fs::exists(file_)) return;
    const auto record = json::parse(tatbot_session::read_file(file_));
    if (record.at("schema") != kSchema) throw std::runtime_error("it is no " + std::string(kSchema));
    Page page;
    page.base_from_page = tatbot_motion::json_matrix<4, 4>(record.at("base_from_page"));
    if (const auto& field = record.at("field"); !field.is_null()) {
      tatbot_motion::MeasuredField measured{json::value_to<std::array<double, 4>>(field.at("extent")), {}, 0.0};
      const auto coeffs = json::value_to<std::vector<std::vector<double>>>(field.at("coeffs"));
      measured.coeffs.resize(Eigen::Index(coeffs.size()), Eigen::Index(coeffs.at(0).size()));
      for (std::size_t i = 0; i < coeffs.size(); ++i)
        for (std::size_t j = 0; j < coeffs[0].size(); ++j) measured.coeffs(Eigen::Index(i), Eigen::Index(j)) = coeffs[i].at(j);
      page.skin = tatbot_motion::surface_of(measured, page.base_from_page);
    }
    top_m_ = record.at("top_m").to_number<double>();
    if (!std::isfinite(top_m_)) throw std::runtime_error("top_m is no height");
    page_ = std::move(page);
  } catch (const std::exception& error) {
    lost_ = error.what();
  }
}

void Limb::lies(const Page& page) {
  const bool curved = page.skin && !page.skin->field.coeffs.isZero(0.0);
  if (page.source == "fixed" && !curved) return gone();
  const double top = top_of(page);
  json::value field;
  if (page.skin) field = json::object{{"extent", json::value_from(page.skin->field.extent)}, {"coeffs", rows(page.skin->field.coeffs)}};
  // On disk before the arm goes near it.
  tatbot_session::replace_file(file_, tatbot_session::artifact_json(json::object{{"schema", kSchema},
      {"base_from_page", rows(page.base_from_page)}, {"field", std::move(field)}, {"top_m", top}}));
  page_ = page, top_m_ = top, lost_.clear();
}

void Limb::gone() {
  std::error_code stays;                              // then the next read() finds it again
  fs::remove(file_, stays);
  page_.reset(), lost_.clear(), top_m_ = -kNone;
}

void Limb::shows(const Eigen::Matrix<double, 4, 3>& sticker) {
  Highest one;
  one.see(sticker);
  if (!known()) top_m_ = std::max(top_m_, one.top());
}

double Limb::ceiling() const { return lost_.empty() ? top_m_ + kOver : kNone; }

std::optional<double> Limb::height(const Eigen::Vector3d& point) const {
  if (!page_ || !page_->skin) return std::nullopt;
  const Eigen::Vector2d at = (page_->skin->base.inverse() * point.homogeneous()).head<2>();
  const auto& [left, low, right, high] = page_->skin->field.extent;
  if (at.x() < left - kBeside || at.x() > right + kBeside || at.y() < low - kBeside || at.y() > high + kBeside) return std::nullopt;
  return over(*page_, point).height_m;
}

std::string Limb::describe() const {
  char text[160] = "";
  std::snprintf(text, sizeof text, "%s may stand as high as %.3f m", known() ? "a limb lies there that" : "what carries the stickers in view", top_m_);
  if (!known()) return top_m_ == -kNone ? "" : text + std::string(": take it away and ask again a minute later");
  return (lost_.empty() ? text : "a limb lies there and nobody can read where: " + lost_) + ". If none lies there any more, remove " + file_ +
         " on the ros node, then `tatbot ros decide land`";
}
}  // namespace tatbot::native

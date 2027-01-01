#include "sheet.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <sstream>
#include <boost/geometry.hpp>
#include <boost/geometry/geometries/box.hpp>
#include <boost/geometry/geometries/linestring.hpp>
#include <boost/geometry/geometries/point_xy.hpp>
#include <boost/json.hpp>
#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <unsupported/Eigen/LevenbergMarquardt>
#include <tatbot_interfaces/msg/event.hpp>
#include "lens.hpp"
#include "tatbot_motion/json_matrix.hpp"
#include "tatbot_motion/median.hpp"
#include "tatbot_session/constellation.hpp"

namespace tatbot::native {
namespace geometry = boost::geometry;
namespace json = boost::json;
namespace ts = tatbot_session;
using Event = tatbot_interfaces::msg::Event;
using Eigen::Vector2d, Eigen::Vector3d, Eigen::Matrix3d, Eigen::VectorXd;
using tatbot_motion::median_or_zero;

namespace {
using Stickers = std::map<int, Corners>;              // where they lie, base frame

constexpr double kPixel = 0.8;                        // a corner is read this well
constexpr double kMostPixels = 5.0;                   // past this left over, it is not these stickers lying so
constexpr double kSoft = 2.5;                         // a reading worse than so many sigmas pulls less and less
constexpr double kLies = 0.002;                       // m: the sheet lies still while no sticker strays further
constexpr std::size_t kStill = 5;                     // over so many exposures. One alone once stood 63 mm off
constexpr double kWaits = 300.0;                      // s: a sheet that nobody has read yet by then is refused
constexpr double kShows = 0.003;                      // m: a move that has to show before stickers vouch for a sheet
constexpr double kSigmas = 1.5;                       // of a reading are its bound. Still sheets are read twice as well as its sigma says
constexpr double kNow = 1.5;                          // s: what the overhead read so long ago, and has not read since, is not now
constexpr double kNear = 0.16;                        // m: stickers of one sheet lie so close to its middle
constexpr double kRow = 0.025;                        // m long: a row of stickers says which way it runs
constexpr double kWide = 0.010, kSpread = 0.020;      // m across: they say how the sheet leans: read with a prior, and without
constexpr double kOff = 0.006;                        // m: a sticker this far from where the others put it came loose. At 5 mm good ones do
constexpr double kLaid = 0.030, kLimbLaid = 0.004;    // m rms: worse than this, other stickers are lying there
constexpr double kOneSheet = 0.025;                   // m: the overhead's own error stays under it. More: the sheet moved between

Vector3d middle(const Corners& c) { return c.colwise().mean().transpose(); }
Vector3d face(const Corners& c) { return Vector3d((c.row(2) - c.row(0)).transpose().cross((c.row(1) - c.row(0)).transpose())); }
Corners carried(const Pose& by, const Corners& c) {
  return (c * by.topLeftCorner<3, 3>().transpose()).rowwise() + by.topRightCorner<3, 1>().transpose();
}
Pose rigid(const Matrix3d& turn, const Vector3d& shift) {
  Pose out = Pose::Identity();
  out.topLeftCorner<3, 3>() = turn, out.topRightCorner<3, 1>() = shift;
  return out;
}
Pose inverse(const Pose& p) { return Eigen::Isometry3d(p).inverse().matrix(); }
double rms(const Eigen::MatrixX3d& off) { return std::sqrt(off.rowwise().squaredNorm().mean()); }
std::string ids(const std::set<int>& stickers) {
  std::string out;
  for (const int id : stickers) out += (out.empty() ? "" : ", ") + std::to_string(id);
  return out.empty() ? "none" : out;
}
std::string ids(const Stickers& stickers) {
  std::set<int> out;
  for (const auto& [id, at] : stickers) out.insert(id);
  return ids(out);
}
std::string mm(double metres) {
  char out[24];
  std::snprintf(out, sizeof out, "%.1f mm", metres * 1e3);
  return out;
}
Corners median(const std::vector<Corners>& all) {
  Corners out;
  for (int i = 0; i < 12; ++i) {
    std::vector<double> one;
    for (const auto& c : all) one.push_back(c(i / 3, i % 3));
    out(i / 3, i % 3) = median_or_zero(std::move(one));
  }
  return out;
}

// ---- Least squares. Eigen calls a NaN converged, so its answer is looked at.
template <typename Residual> struct Softened : Eigen::DenseFunctor<double> {
  const Residual& each;
  double soft;
  Softened(const Residual& each, int unknowns, int rows, double soft) : DenseFunctor(unknowns, rows), each(each), soft(soft) {}
  int operator()(const VectorXd& x, VectorXd& r) const {
    each(x, r);
    for (double& v : r)
      if (const double a = std::abs(v); a > soft) v = std::copysign(std::sqrt(2.0 * soft * a - soft * soft), v);
    return 0;
  }
};
template <typename Residual> std::optional<double> least(VectorXd& x, int rows, double soft, const Residual& each) {
  using Slopes = Eigen::NumericalDiff<Softened<Residual>, Eigen::Central>;
  Slopes slopes(Softened<Residual>(each, int(x.size()), rows, soft));
  Eigen::LevenbergMarquardt<Slopes> solver(slopes);
  solver.minimize(x);
  if (!x.allFinite() || !solver.fvec().allFinite()) return std::nullopt;
  return 0.5 * solver.fvec().squaredNorm();
}

// ---- Laying one set of stickers on another
struct Spread { double along = 0.0, across = 0.0; Vector3d way = Vector3d::UnitX(); };
Spread spread(const Stickers& stickers) {
  if (stickers.size() < 2) return {};
  Eigen::MatrixX3d at(stickers.size(), 3);
  Eigen::Index i = 0;
  for (const auto& [id, c] : stickers) at.row(i++) = middle(c).transpose();
  const Eigen::JacobiSVD<Eigen::MatrixXd> svd(at.rowwise() - at.colwise().mean(), Eigen::ComputeThinV);
  return {svd.singularValues()[0], svd.singularValues()[1], svd.matrixV().col(0)};
}

// x runs as the base's does, laid into the plane, so that a design keeps its turn to the robot.
Pose facing(const Vector3d& up, const Vector3d& origin) {
  const Vector3d z = up.normalized(), base = std::abs(z.x()) < 0.9 ? Vector3d::UnitX() : Vector3d::UnitY();
  Matrix3d axes;
  axes.col(0) = (base - base.dot(z) * z).normalized(), axes.col(1) = z.cross(axes.col(0)), axes.col(2) = z;
  return rigid(axes, origin);
}

// The page that the stickers alone give: about their middle, on the plane through them. A row says nothing of that plane, so
// then it faces as they do.
Pose fitted(const Stickers& stickers) {
  Vector3d origin = Vector3d::Zero(), up = Vector3d::Zero();
  Eigen::MatrixX3d at(stickers.size(), 3);
  Eigen::Index i = 0;
  for (const auto& [id, c] : stickers) {
    const Vector3d n = face(c).normalized();
    origin += middle(c) / double(stickers.size()), up += n.z() >= 0.0 ? n : Vector3d(-n);
    at.row(i++) = middle(c).transpose();
  }
  if (stickers.size() >= 3) {
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(at.rowwise() - origin.transpose(), Eigen::ComputeFullV);
    if (const Vector3d n = svd.matrixV().col(2); svd.singularValues()[1] > 0.015) up = n.dot(up) >= 0.0 ? n : Vector3d(-n);
  }
  return facing(up, origin);
}

// The move that lays `from` on `onto` by the stickers both have. As much of it as those can say: a flat group its whole pose, a
// row which way it runs, a single one its turn in the plane. `close`: the wrist cameras' corners, good enough that two stickers
// apart say how the skin leans. none: nothing in common, or the stickers there lie otherwise.
std::optional<Pose> laid(const Stickers& from, const Stickers& onto, bool close, double most_rms) {
  Stickers both;
  for (const auto& [id, c] : from)
    if (onto.count(id)) both[id] = c;
  if (both.empty()) return std::nullopt;
  const Eigen::Index n = Eigen::Index(both.size());
  Eigen::MatrixX3d src(4 * n, 3), dst(4 * n, 3), src_mid(n, 3), dst_mid(n, 3);
  Eigen::Index i = 0;
  for (const auto& [id, c] : both) {
    src.middleRows<4>(4 * i) = c, dst.middleRows<4>(4 * i) = onto.at(id);
    src_mid.row(i) = middle(c).transpose(), dst_mid.row(i) = middle(onto.at(id)).transpose();
    ++i;
  }
  if (!src.allFinite() || !dst.allFinite()) return std::nullopt;
  const Spread lie = spread(both);
  const Vector3d up = fitted(from).block<3, 1>(0, 2);
  Pose out;
  if ((n >= 3 && lie.across >= kSpread) || (close && n >= 2 && lie.along >= kRow)) {
    out = Eigen::umeyama(src.transpose(), dst.transpose(), false);
  } else {
    const auto [turn, shift] = lie.along >= kRow ? ts::align_collinear_markers(src_mid, dst_mid, lie.way, lie.along, up)
                                                 : ts::align_in_plane(src, dst, up);
    out = rigid(turn, shift);
  }
  const Matrix3d turn = out.topLeftCorner<3, 3>();
  std::vector<double> agree;                          // the right codes, but lying the other way up or round
  for (const auto& [id, c] : both) {
    const Corners there = carried(out, c), &seen = onto.at(id);
    const Vector3d side = (there.row(1) - there.row(0)).transpose(), its = (seen.row(1) - seen.row(0)).transpose();
    agree.push_back(std::min(face(there).normalized().dot(face(seen).normalized()), side.normalized().dot(its.normalized())));
  }
  if (!turn.allFinite() || !(median_or_zero(agree) >= 0.5)) return std::nullopt;
  const Eigen::MatrixX3d off = (src * turn.transpose()).rowwise() + out.topRightCorner<3, 1>().transpose() - dst;
  if (!(rms(off) <= most_rms)) return std::nullopt;
  return out;
}

// The same, without the one sticker that lies elsewhere than the rest say: it came off, or was stuck on anew. Or without the few that
// do, when the skin under them stayed and the rest went: a page between the two lies on neither. They are added to `aside`, when the
// rest lie as they did and no others could be the ones.
std::optional<Pose> laid_without(const Stickers& from, const Stickers& onto, bool close, double most_rms, std::set<int>& aside) {
  const auto off = [&](const Pose& by, int id) { return rms(carried(by, from.at(id)) - onto.at(id)); };
  const auto as_they_did = [&](const Pose& by, const Stickers& of) {
    return std::all_of(of.begin(), of.end(), [&](const auto& one) { return off(by, one.first) <= 0.5 * kOff; });
  };
  Stickers both;
  for (const auto& [id, c] : from)
    if (onto.count(id)) both[id] = c;
  const auto all = laid(from, onto, close, most_rms);
  if (both.size() < 3 || (all && as_they_did(*all, both))) return all;
  std::vector<int> seen;
  for (const auto& [id, c] : both) seen.push_back(id);
  for (std::size_t few = 1; few == 1 || (2 * few < seen.size() && seen.size() <= 12); ++few) {   // of more there are too many choices
    std::vector<std::pair<std::vector<int>, Pose>> fit;
    std::vector<bool> left(seen.size());
    std::fill_n(left.begin(), few, true);
    do {
      Stickers rest = both;
      std::vector<int> out;
      for (std::size_t i = 0; i < seen.size(); ++i)
        if (left[i]) out.push_back(seen[i]), rest.erase(seen[i]);
      const auto by = laid(rest, onto, close, most_rms);
      if (by && as_they_did(*by, rest) && std::all_of(out.begin(), out.end(), [&](int id) { return off(*by, id) > kOff; })) fit.emplace_back(out, *by);
    } while (std::prev_permutation(left.begin(), left.end()));
    if (fit.size() > 1) return all;
    if (fit.empty()) continue;
    aside.insert(fit.front().first.begin(), fit.front().first.end());
    return fit.front().second;
  }
  return all;
}

// The stickers of one sheet: the most that lie about one of them. An arm or a leg carries them at both ends, so there also about
// the middle between two. Anywhere else that would take in a stray 20 cm away, which pulls the page towards it.
Stickers together(const Stickers& all, bool on_limb) {
  std::vector<Vector3d> centres;
  for (const auto& [a, ca] : all)
    for (const auto& [b, cb] : all)
      if (a == b || (a < b && on_limb)) centres.push_back(0.5 * (middle(ca) + middle(cb)));
  Stickers best;
  double least_far = 0.0;
  for (const auto& centre : centres) {
    Stickers here;
    double far = 0.0;
    for (const auto& [id, c] : all)
      if (const double r = (middle(c) - centre).norm(); r <= kNear) here[id] = c, far += r;
    if (here.size() > best.size() || (here.size() == best.size() && far < least_far)) best = std::move(here), least_far = far;
  }
  return best;
}

// ---- JSON as the page record, the program and the limb's record write it
json::array rows(const Pose& pose) {
  json::array out;
  for (int i = 0; i < 4; ++i) out.push_back(json::array{pose(i, 0), pose(i, 1), pose(i, 2), pose(i, 3)});
  return out;
}
json::object written(const Stickers& stickers) {
  json::object out;
  for (const auto& [id, c] : stickers) {
    json::array four;
    for (int i = 0; i < 4; ++i) four.push_back(json::array{c(i, 0), c(i, 1), c(i, 2)});
    out[std::to_string(id)] = std::move(four);
  }
  return out;
}
const json::value* at(const json::value* from, std::string_view key) {
  return from && from->is_object() ? from->as_object().if_contains(key) : nullptr;
}
Stickers read(const json::value* from) {
  Stickers out;
  if (!from || from->is_null()) return out;
  for (const auto& [id, four] : from->as_object())
    out[std::stoi(std::string(id))] = tatbot_motion::json_matrix<4, 3>(four);
  return out;
}
Pose pose(const json::value& from) {
  const Pose out = tatbot_motion::json_matrix<4, 4>(from);
  const Matrix3d turn = out.topLeftCorner<3, 3>();
  if (!(turn * turn.transpose()).isIdentity(1e-3) || turn.determinant() < 0.0)
    throw std::runtime_error("its frame is not a pose");
  return out;
}

// ---- The person's limb as `tatbot ros constellation` measured it: its stickers and its skin, in a frame along it
bool on_a_limb(const std::string& repo, const std::string& site) {
  std::ifstream file(repo + "/config/body-sites.json");
  const auto body = json::parse(file);
  const auto* measured_at = at(at(at(&body, "kiosk_sites"), site), "setup_site");
  const auto* group = at(at(at(&body, "sim_sites"), measured_at ? std::string_view(measured_at->as_string()) : std::string_view(site)), "group");
  return group && (*group == "arms" || *group == "legs");
}
struct Limb {
  std::string site;
  std::vector<std::vector<int>> patches;              // the stickers at its two ends
  std::set<int> stickers;
  Stickers lie;                                       // in the limb's frame. Empty: it was never measured
  double x0 = 0.0, y0 = 0.0, step = 0.0;
  std::vector<std::vector<double>> skin_m;            // [ny][nx], NaN: not read

  static std::optional<Limb> load(const std::string& site) {
    if (site.empty()) return std::nullopt;
    std::string slug;
    for (const char c : site) {
      if (std::isalnum(static_cast<unsigned char>(c))) slug += char(std::tolower(static_cast<unsigned char>(c)));
      else if (!slug.empty() && slug.back() != '-') slug += '-';
    }
    while (!slug.empty() && slug.back() == '-') slug.pop_back();
    const char* home = std::getenv("HOME");
    const auto path = std::filesystem::path(home ? home : "") / "tatbot-ros/calib/constellations" / (slug + ".json");
    std::ifstream file(path);
    if (!file) return std::nullopt;
    std::stringstream all;
    all << file.rdbuf();
    try {
      const json::value record = json::parse(all.str());
      if (const auto* schema = at(&record, "schema"); !schema || *schema != "tatbot.limb-constellation/1")
        throw std::runtime_error("it is not a limb's record");
      Limb out;
      out.site = site;
      if (const auto* patches = at(&record, "patches"))
        for (const auto& patch : patches->as_array()) out.patches.push_back(json::value_to<std::vector<int>>(patch));
      if (const auto* stickers = at(&record, "stickers"))
        for (const auto& [id, about] : stickers->as_object()) out.stickers.insert(std::stoi(std::string(id)));
      const auto* prior = at(at(&record, "measured"), "prior");
      out.lie = read(at(prior, "stickers"));
      if (const auto* skin = at(prior, "surface"); skin && skin->is_object()) {
        out.x0 = skin->at("x0").to_number<double>(), out.y0 = skin->at("y0").to_number<double>();
        out.step = skin->at("step").to_number<double>();
        for (const auto& row : skin->at("z_mm").as_array()) {
          auto& line = out.skin_m.emplace_back();
          for (const auto& z : row.as_array()) line.push_back(z.is_null() ? std::nan("") : z.to_number<double>() * 1e-3);
        }
      }
      return out;
    } catch (const std::exception& wrong) {
      throw Refused("the limb's record " + path.string() + ": " + wrong.what());
    }
  }

  // Its measured height there, or the nearest that was read.
  double skin(double x, double y) const {
    double best = std::numeric_limits<double>::infinity(), z = 0.0;
    const auto within = [&](double v, double from, std::size_t i) { return v >= from + double(i) * step && v < from + double(i + 1) * step; };
    for (std::size_t j = 0; j < skin_m.size(); ++j)
      for (std::size_t i = 0; i < skin_m[j].size(); ++i) {
        if (std::isnan(skin_m[j][i])) continue;
        if (within(x, x0, i) && within(y, y0, j)) return skin_m[j][i];
        const double far = std::hypot(x0 + (double(i) + 0.5) * step - x, y0 + (double(j) + 0.5) * step - y);
        if (far < best) best = far, z = skin_m[j][i];
      }
    return z;
  }

  // The page: on the skin in the middle between the two patches, or at the program's spot on it. It faces as the limb does there,
  // which the stickers alone do not say: they sit on its round sides, and laid the page 28 degrees over and 20 mm off.
  Pose page(const Pose& base_from_limb, const json::value* spot) const {
    double low = -std::numeric_limits<double>::infinity(), high = -low;
    for (const auto& [id, c] : lie) {
      if (middle(c).x() < 0.0) low = std::max(low, c.col(0).maxCoeff());
      if (middle(c).x() > 0.0) high = std::min(high, c.col(0).minCoeff());
    }
    double x = std::isfinite(low) && std::isfinite(high) ? 0.5 * (low + high) : 0.0, y = 0.0;
    if (spot) {
      double toward = 0.0;
      int named = 0;
      for (const auto& id : spot->at("toward").as_array())
        if (const auto c = lie.find(id.to_number<int>()); c != lie.end()) toward += middle(c->second).x(), ++named;
      if (!named) throw Refused("the program's spot is toward stickers this limb does not carry: choose the spot again");
      const double way = toward > 0.0 ? 1.0 : -1.0;
      x += way * spot->at("along_m").to_number<double>(), y = way * spot->at("across_m").to_number<double>();
    }
    const Eigen::Vector4d origin = base_from_limb * Eigen::Vector4d(x, y, skin(x, y), 1.0);
    return facing(base_from_limb.block<3, 1>(0, 2), origin.head<3>());
  }
};

// ---- What says where the drawing goes: the program, an earlier set-up of it, the limb's record
struct Asked {
  std::string profile = "scalp_rigid";                // for the record only: `session` lays the sheet as one rigid piece
  std::optional<Pose> frame;
  Stickers reference, bias;                           // `frame` belongs to these
  bool again = false;                                 // they are an earlier set-up's
  std::optional<json::value> spot;
  bool on_limb = false;                               // an arm or a leg, measured or not
  std::optional<Limb> limb;                           // as measured
  std::vector<std::pair<std::string, Eigen::MatrixX2d>> strokes;   // page metres
  Eigen::Vector2d size_m{0, 0}, clear_m{0, 0};
};

Asked asked(const Rig& rig, const Job* job, const std::string& before) {
  Asked out;
  json::value program;
  if (job) program = json::parse(job->program->utf8_document());
  const auto* page = at(&program, "page");
  const auto* own = at(page, "constellation");
  try {
    if (const auto* profile = at(own, "profile")) out.profile = std::string(profile->as_string());
    const json::value* place = own;
    json::value earlier;
    if (!before.empty()) {
      earlier = json::parse(before);
      const auto* row = at(&earlier, "page");
      place = at(row ? row : &earlier, "constellation");
      if (!place) throw std::runtime_error("the earlier set-up was not on stickers");
      out.again = true;
    }
    if (const auto* frame = at(place, "frame"); frame && !frame->is_null()) out.frame = pose(*frame);
    out.reference = read(at(at(place, "reference"), "corners_base"));
    out.bias = read(at(at(place, "reference"), "overhead_bias"));
    if (out.again && (!out.frame || out.reference.empty())) throw std::runtime_error("the earlier set-up does not say where its stickers lay");
    if (!out.reference.empty() && !out.frame) out.frame = fitted(out.reference);   // the page those stickers make by themselves
    if (const auto* spot = at(own, "spot"); spot && !spot->is_null() && !out.again) out.spot = *spot;
    out.on_limb = out.profile == "forearm_medium";    // all that a program without a site says of it
    if (const auto* site = at(at(&program, "placement"), "site"); site && site->is_string()) {
      out.limb = Limb::load(std::string(site->as_string()));
      out.on_limb = out.limb || on_a_limb(rig.repo, std::string(site->as_string()));
    }
    if (out.spot && out.frame) throw std::runtime_error("page.constellation.spot is on the limb as measured: it goes with no frame");
    if (out.spot && (!out.limb || out.limb->lie.empty()))
      throw std::runtime_error("the program is for a spot on the limb, and the limb's shape is not measured: tatbot ros constellation measure");
    if (const auto* ops = at(&program, "ops"))
      for (const auto& op : ops->as_array()) {
        const auto *kind = at(&op, "op"), *points = at(&op, "points_m"), *id = at(&op, "id"), *closed = at(&op, "closed");
        if (!kind || !points || !points->is_array() || points->as_array().empty()) continue;
        if (*kind != "stroke" && *kind != "stipple" && *kind != "probe_fan") continue;
        const auto& list = points->as_array();
        const bool shut = closed && closed->is_bool() && closed->as_bool() && list.size() > 1;
        Eigen::MatrixX2d xy(Eigen::Index(list.size()) + shut, 2);
        for (std::size_t i = 0; i < list.size(); ++i)
          xy.row(Eigen::Index(i)) << list[i].at(0).to_number<double>(), list[i].at(1).to_number<double>();
        if (shut) xy.bottomRows<1>() = xy.row(0);
        out.strokes.emplace_back(id && id->is_string() ? std::string(id->as_string()) : "a stroke", std::move(xy));
      }
    const auto size = [&](const char* key) {
      const auto* said = at(page, key);
      const auto two = said && said->is_array() ? json::value_to<std::vector<double>>(*said)
                                                : rig.stack["page"][key].as<std::vector<double>>();
      if (two.size() != 2 || !(two[0] > 0.0) || !(two[1] > 0.0)) throw std::runtime_error(std::string("page.") + key + " is not a size");
      return Eigen::Vector2d(two[0], two[1]);
    };
    out.size_m = size("size_m"), out.clear_m = size("clear_m");
  } catch (const Refused&) {
    throw;
  } catch (const std::exception& wrong) {
    throw Refused(std::string("the page's stickers: ") + wrong.what());
  }
  return out;
}

struct Placed {
  Pose base_from_page;
  Stickers hidden;                                    // on the skin by what was measured before, and read by no camera now
  std::string how;                                    // what the page stands on
  bool by_limb = false;                               // the limb lies as measured
  double limb_rms = 0.0;                              // so well
  std::set<int> aside;                                // seen, and not where the others say
};
// Which of them says it, the first that can: an earlier set-up of this drawing or the program's own stickers, the program's
// frame, the limb as measured, the stickers alone. `close`: `seen` are the wrist cameras' corners, else the overhead's raw ones.
// `limb_rms`: how well the limb's own stickers have to lie as measured.
Placed place_by(const Asked& a, const Stickers& seen, bool close, double limb_rms) {
  Placed out;
  if (!a.reference.empty()) {
    // The overhead reads each sticker a few millimetres off, each by its own much. The wrist does not.
    Stickers from = a.reference;
    if (!close && !a.bias.empty()) {
      Corners mean = Corners::Zero();
      for (const auto& [id, b] : a.bias) mean.rowwise() += (middle(b) / double(a.bias.size())).transpose();
      for (auto& [id, c] : from) c += a.bias.count(id) ? a.bias.at(id) : mean;
    }
    int shared = 0;
    for (const auto& [id, c] : from) shared += int(seen.count(id));
    const auto by = shared >= std::min<int>(2, int(from.size())) ? laid_without(from, seen, close, kLaid, out.aside) : std::nullopt;
    if (!by)
      throw Refused(std::string(a.again ? "the drawing's first set-up" : "the program's page") + " was on stickers " + ids(a.reference) +
                    ", and " + ids(seen) + " are seen: they do not lie as they did, so the drawing cannot go where it belongs");
    out.base_from_page = *by * *a.frame;
    for (const auto& [id, c] : a.reference)
      if (!seen.count(id)) out.hidden[id] = carried(*by, c);
    out.how = a.again ? "on the stickers of its first set-up" : "on the program's own stickers";
  } else if (a.frame) {
    out.base_from_page = *a.frame, out.how = "where the program says";
  }
  if (a.limb && !a.limb->lie.empty()) {
    int shared = 0;
    for (const auto& [id, c] : a.limb->lie) shared += int(seen.count(id));
    Stickers on;
    for (const auto& [id, c] : seen)
      if (a.limb->stickers.count(id)) on[id] = c;
    // All corners count, also of a row: the record's stickers sit round the limb, which their own faces show.
    std::optional<Pose> limb;
    if (shared >= 2) limb = laid(a.limb->lie, on, true, limb_rms);
    if (limb) {
      out.by_limb = true;
      double squares = 0.0;
      for (const auto& [id, c] : a.limb->lie)
        if (const auto seat = on.find(id); seat != on.end()) squares += std::pow(rms(carried(*limb, c) - seat->second), 2) / double(shared);
      out.limb_rms = std::sqrt(squares);
      for (const auto& [id, c] : a.limb->lie)
        if (!seen.count(id)) out.hidden[id] = carried(*limb, c);
      if (out.how.empty()) out.base_from_page = a.limb->page(*limb, a.spot ? &*a.spot : nullptr), out.how = a.spot ? "at the program's spot on the limb" : "on the limb as measured";
    } else if (a.spot) {
      throw Refused("the program is for a spot on the limb, and its stickers do not lie as they were measured: measure the limb again");
    }
  }
  if (out.how.empty()) {
    if (seen.empty()) throw Refused("no sticker of the page is seen");
    out.base_from_page = fitted(seen), out.how = "on the stickers in view";
  }
  return out;
}

// Keeps the needle off the stickers. Kept clear round each is its white edge, a quarter more than the sticker, and 2 mm. A stroke
// that only touches that square is in it (the nanometre says so whatever the rounding), and so is one that lies nowhere.
void clear_of_stickers(const Asked& a, const Pose& base_from_page, const Stickers& all) {
  using Point = geometry::model::d2::point_xy<double>;
  const Pose page_from_base = inverse(base_from_page);
  for (const auto& [id, c] : all) {
    const Eigen::Matrix<double, 4, 2> corners = carried(page_from_base, c).leftCols<2>();
    const Eigen::RowVector2d middle = corners.colwise().mean(), along = (corners.row(1) - corners.row(0)).normalized();
    const Eigen::Matrix2d turn = (Eigen::Matrix2d() << along.x(), -along.y(), along.y(), along.x()).finished();
    const Eigen::Array2d reach = ((corners.rowwise() - middle) * turn).cwiseAbs().colwise().maxCoeff().transpose().array() * 1.25 + 0.002 + 1e-9;
    const geometry::model::box<Point> kept(Point(-reach.x(), -reach.y()), Point(reach.x(), reach.y()));
    for (const auto& [stroke, xy] : a.strokes) {
      const Eigen::MatrixX2d there = (xy.rowwise() - middle) * turn;
      geometry::model::linestring<Point> line;
      for (const auto& p : there.rowwise()) line.emplace_back(p.x(), p.y());
      if (!there.allFinite() || geometry::intersects(line, kept))
        throw Refused(stroke + " would run into the edge kept clear round sticker " + std::to_string(id) + ": put the drawing or the sticker elsewhere");
    }
  }
}

double side_of(const Corners& c, const StickerList& list) {
  const double side = 0.25 * ((c.row(1) - c.row(0)).norm() + (c.row(2) - c.row(1)).norm() + (c.row(3) - c.row(2)).norm() + (c.row(0) - c.row(3)).norm());
  double best = list.edge_m;
  for (const double edge : list.edges_m)
    if (std::abs(edge - side) < std::abs(best - side)) best = edge;
  return std::abs(best - side) <= 0.3 * best ? best : list.edge_m;
}

// ---- A picture of stickers
struct View {
  Pose camera_from_base, base_from_camera;
  wrist::Optics lens;
  std::map<int, Eigen::Matrix<double, 4, 2>> px;
  std::map<int, double> far_m;                        // each along the camera's axis, by the depth image. Missing: it read nothing there
  double ahead(const Vector3d& p) const { return (camera_from_base.topLeftCorner<3, 3>() * p + camera_from_base.topRightCorner<3, 1>()).z(); }
  // Where the camera shows them. What lies behind it is taken as just before it: OpenCV would show it upside down.
  Eigen::Matrix2Xd pixels(const Eigen::Matrix3Xd& at) const {
    Eigen::Matrix3Xd seen = (camera_from_base.topLeftCorner<3, 3>() * at).colwise() + camera_from_base.topRightCorner<3, 1>();
    seen.row(2) = seen.row(2).cwiseMax(1e-3);
    return wrist::pixels(lens, seen);
  }
};
View view_of(const Rig& rig, const wrist::Frame& frame, const Pose& tip, const StickerList& list) {
  View out;
  out.base_from_camera = base_from_camera(rig, frame.role, tip);
  out.camera_from_base = inverse(out.base_from_camera);
  out.lens = frame.optics;
  for (const auto& tag : frame.tags)
    if (tag.hamming <= 1 && list.has(tag.id) && tag.px.allFinite()) out.px[tag.id] = tag.px;
  for (const auto& [id, px] : out.px) {
    const int u = int(std::lround(px.col(0).mean())), v = int(std::lround(px.col(1).mean()));
    std::vector<double> read;
    for (int y = std::max(0, v - 4); y <= std::min(frame.optics.height - 1, v + 4); ++y)
      for (int x = std::max(0, u - 4); x <= std::min(frame.optics.width - 1, u + 4); ++x)
        if (const auto d = frame.depth.at(std::size_t(y) * std::size_t(frame.optics.width) + std::size_t(x))) read.push_back(d * frame.depth_units_m);
    if (!read.empty())
      out.far_m[id] = (median_or_zero(std::move(read)) + frame.depth_shift_m) / wrist::rays(out.lens, px.colwise().mean().transpose()).col(0).dot(frame.depth_axis);
  }
  return out;
}

// A sticker's corners from every picture that shows it, near `start`, which is known this well.
std::optional<Corners> from_pictures(const Corners& start, const std::vector<const View*>& views, int id, double side, double start_sigma) {
  VectorXd x(12);
  for (int i = 0; i < 12; ++i) x[i] = start(i / 3, i % 3);
  const VectorXd x0 = x;
  const auto each = [&](const VectorXd& x, VectorXd& r) {
    Eigen::Index row = 0;
    for (const auto* view : views) {
      r.segment<8>(row) = (view->pixels(x.reshaped(3, 4)) - view->px.at(id).transpose()).reshaped() / kPixel;
      row += 8;
    }
    for (int i = 0; i < 4; ++i) r[row++] = ((x.segment<3>(3 * ((i + 1) % 4)) - x.segment<3>(3 * i)).norm() - side) / 0.0015;
    r.tail<12>() = (x - x0) / start_sigma;
  };
  if (!least(x, int(8 * views.size() + 16), 2.0, each)) return std::nullopt;
  Corners out;
  for (int i = 0; i < 12; ++i) out(i / 3, i % 3) = x[i];
  return out;
}

// ---- How far the sheet has moved: one rigid move of all its stickers
struct Above { Vector3d at, seen; double sigma_m; int id; };                 // `at`: on the page as set up
struct Pixel { Vector3d at; Vector2d seen; int id; };
struct Sight {                                        // what is seen of the sheet at one moment
  const View* view = nullptr;                         // the picture that `pixels` were read in
  std::vector<Pixel> pixels;
  std::vector<Above> above;
  std::set<int> stickers;                             // of these, a sticker that only the bent model read is none
  std::set<int> held;                                 // those of them the overhead holds
  Sight without(int id) const {
    Sight out;
    std::copy_if(pixels.begin(), pixels.end(), std::back_inserter(out.pixels), [id](const auto& p) { return p.id != id; });
    std::copy_if(above.begin(), above.end(), std::back_inserter(out.above), [id](const auto& p) { return p.id != id; });
    out.view = view, out.stickers = stickers, out.held = held;
    out.stickers.erase(id), out.held.erase(id);
    return out;
  }
  // How far each of them is read from where this move puts it, px.
  Eigen::Matrix2Xd missed(const Pose& move) const {
    Eigen::Matrix3Xd at(3, pixels.size());
    Eigen::Matrix2Xd seen(2, pixels.size());
    for (Eigen::Index i = 0; i < at.cols(); ++i) at.col(i) = pixels[std::size_t(i)].at, seen.col(i) = pixels[std::size_t(i)].seen;
    if (pixels.empty()) return seen;
    return view->pixels((move.topLeftCorner<3, 3>() * at).colwise() + move.topRightCorner<3, 1>()) - seen;
  }
};
struct Fit {
  Pose move = Pose::Identity();
  double cost = 0.0, rms_px = 0.0, rms_m = 0.0, worst_m = 0.0;
  std::map<int, double> off_m;                        // each sticker of the whole sight, from where this move puts it
  bool free = false;                                  // the stickers alone said how the sheet leans
};

struct Setup {                                        // the page as set up. Everything here belongs to that one page
  Asked asked;
  Pose base_from_page = Pose::Identity();
  Stickers reference, bias;                           // bias: the overhead's corners less these
  Eigen::MatrixX2d drawing;                           // page metres
  Vector2d centre{0, 0};
  Stickers beside;                                    // seen, no part of the sheet, and kept clear of
  bool wrist = false;                                 // the wrist cameras measured the reference
  Placed placed;
  // Both change with every reading taken: where the next solve starts, and how the sheet leant when that was last seen.
  Pose last = Pose::Identity();
  Matrix3d leant = Matrix3d::Identity();
  Pose own = Pose::Identity();                        // the wrist camera's own error as the tool stands now (Sheet::take_off)
  int doubted = 0, times = 0;                         // which sticker does not fit (-1: nobody can say which), in how many pictures in a row
  double since = 0.0, judged_at = -INFINITY;          // the first of them; the newest picture that was judged
};

std::optional<Fit> solve(const Sight& sight, const Setup& page, const Pose& start) {
  Stickers firm;
  for (const int id : sight.stickers) firm[id] = page.reference.at(id);
  const Vector3d up = fitted(page.reference).block<3, 1>(0, 2);
  // A row does not say how the sheet leans about it, nor two close stickers about anything. That stays as it last was.
  std::vector<Vector3d> held;
  double along = 0.0;
  Vector3d mid = Vector3d::Zero();
  {
    Vector3d way = std::abs(up.x()) < 0.9 ? Vector3d::UnitX() : Vector3d::UnitY();
    if (firm.size() >= 2) way = spread(firm).way;
    way = (way - way.dot(up) * up).normalized();
    const Vector3d side = up.cross(way);
    std::vector<double> u, v;
    for (const auto& [id, c] : firm) u.push_back(middle(c).dot(way)), v.push_back(middle(c).dot(side)), mid += middle(c) / double(firm.size());
    const auto over = [](const std::vector<double>& w) { return w.empty() ? 0.0 : *std::max_element(w.begin(), w.end()) - *std::min_element(w.begin(), w.end()); };
    along = over(u);
    if (over(v) < kWide) held.push_back(side);
    if (along < kRow) held.push_back(way);
  }
  const Vector3d lean = page.leant * up;
  // One picture of one spot does not say how far away it is as well as it says the rest: along its axis the last pose holds.
  const bool hold_depth = sight.above.empty() && !sight.pixels.empty() && firm.size() <= 2 && along < kRow;
  const Vector3d axis = hold_depth ? Vector3d(sight.view->base_from_camera.block<3, 1>(0, 2)) : Vector3d::Zero();
  const Vector3d was = start.topLeftCorner<3, 3>() * mid + start.topRightCorner<3, 1>();

  const Matrix3d from = start.topLeftCorner<3, 3>();
  // About the sheet's own middle: about the base's, a small turn is a large shift, and the two are hard to tell apart.
  const auto move_of = [&](const VectorXd& x) {
    const Vector3d w = x.head<3>();
    const Matrix3d turn = Eigen::AngleAxisd(w.norm(), w.stableNormalized()).toRotationMatrix() * from;
    return rigid(turn, was + x.tail<3>() - turn * mid);
  };
  const auto each = [&](const VectorXd& x, VectorXd& r) {
    const Pose move = move_of(x);
    const Matrix3d R = move.topLeftCorner<3, 3>();
    const Vector3d t = move.topRightCorner<3, 1>();
    Eigen::Index row = 2 * Eigen::Index(sight.pixels.size());
    r.head(row) = sight.missed(move).reshaped() / kPixel;
    for (const auto& p : sight.above) r.segment<3>(row) = (R * p.at + t - p.seen) / p.sigma_m, row += 3;
    for (const auto& d : held) r[row++] = d.dot(R.transpose() * lean) / 0.002;
    if (hold_depth) r[row++] = (R * mid + t - was).dot(axis) / 0.0015;
  };
  const int rows = int(2 * sight.pixels.size() + 3 * sight.above.size() + held.size() + hold_depth);
  if (rows < 6) return std::nullopt;
  VectorXd x = VectorXd::Zero(6);
  const auto cost = least(x, rows, kSoft, each);
  if (!cost) return std::nullopt;
  Fit out;
  out.move = move_of(x), out.cost = *cost, out.free = held.empty() && !hold_depth;
  return out;
}

// How well that move explains a sight, sticker by sticker.
void look_at(Fit& fit, const Sight& sight) {
  std::map<int, std::vector<double>> each;
  double px = 0.0, metres = 0.0;
  const Eigen::Matrix2Xd missed = sight.missed(fit.move);
  for (Eigen::Index i = 0; i < missed.cols(); ++i) {
    const auto& p = sight.pixels[std::size_t(i)];
    const Vector3d there = fit.move.topLeftCorner<3, 3>() * p.at + fit.move.topRightCorner<3, 1>();
    const double off = missed.col(i).norm(), off_m = off * std::max(sight.view->ahead(there), 1e-3) / sight.view->lens.k(0, 0);
    px += off * off, metres += off_m * off_m;
    each[p.id].push_back(off_m);
  }
  std::map<int, std::vector<double>> from_above;
  double high = 0.0;
  for (const auto& p : sight.above) {
    const double off = (fit.move.topLeftCorner<3, 3>() * p.at + fit.move.topRightCorner<3, 1>() - p.seen).norm();
    high += off * off;
    from_above[p.id].push_back(off);
  }
  const auto mean = [](const std::vector<double>& v) { double s = 0.0; for (const double a : v) s += a * a; return std::sqrt(s / double(v.size())); };
  fit.off_m.clear(), fit.worst_m = 0.0;
  for (const auto& [id, v] : each) fit.off_m[id] = mean(v);
  for (const auto& [id, v] : from_above) if (sight.stickers.count(id) && !fit.off_m.count(id)) fit.off_m[id] = mean(v);   // the wrist reads it better
  for (const auto& [id, off] : fit.off_m) fit.worst_m = std::max(fit.worst_m, off);
  if (!sight.pixels.empty()) fit.rms_px = std::sqrt(px / double(sight.pixels.size()));
  fit.rms_m = sight.pixels.empty() ? std::sqrt(high / double(std::max<std::size_t>(sight.above.size(), 1))) : std::sqrt(metres / double(sight.pixels.size()));
}

std::optional<Fit> best(const Sight& sight, const Setup& page) {
  auto out = solve(sight, page, page.last);
  if (!page.last.isIdentity(1e-9))                    // after a jump the last pose can be the wrong valley
    if (const auto other = solve(sight, page, Pose::Identity()); other && (!out || other->cost < out->cost)) out = other;
  if (out) look_at(*out, sight);
  return out;
}

struct Said {                                         // one sight, read
  std::optional<Fit> fit;
  int doubt = 0;                                      // a sticker that is not where the others put it; -1: they disagree among themselves
};
Said weigh(const Sight& sight, const Setup& page) {
  Said out;
  out.fit = best(sight, page);
  // A misfit is shared out among the stickers, so half of it is reason enough to ask what each one says of the others.
  if (!out.fit || out.fit->worst_m <= 0.5 * kOff || sight.stickers.size() < 2) return out;
  bool apart = false;
  std::optional<Fit> rest;
  for (const int id : sight.stickers) {
    auto others = best(sight.without(id), page);
    if (!others) continue;
    const double far = [&] { Fit all = *others; look_at(all, sight); return all.off_m.at(id); }();
    if (far <= kOff) continue;
    apart = true;
    if (sight.stickers.size() < 3 || others->worst_m > 0.5 * kOff || others->rms_px > kMostPixels) continue;
    if (!rest || others->cost < rest->cost) rest = others, out.doubt = id;
  }
  if (rest) out.fit = rest;
  else if (apart) out.doubt = -1;
  return out;
}

Shift shift_of(const Setup& page, const Pose& move) {
  const Pose on = inverse(page.base_from_page) * move * page.base_from_page;
  const double yaw = std::atan2(on(1, 0) - on(0, 1), on(0, 0) + on(1, 1));
  const Eigen::Rotation2Dd turn(yaw);
  const Eigen::Vector4d centre = on * Eigen::Vector4d(page.centre.x(), page.centre.y(), 0.0, 1.0);
  Shift out;
  out.in_plane.topLeftCorner<2, 2>() = turn.toRotationMatrix();
  out.in_plane.topRightCorner<2, 1>() = centre.head<2>() - turn * page.centre;
  out.rise_m = centre.z();
  for (const auto& p : page.drawing.rowwise())
    out.largest_m = std::max(out.largest_m, (turn * p.transpose() + out.in_plane.topRightCorner<2, 1>() - p.transpose()).norm());
  return out;
}

// The places that say whether a sheet moved: the corners of the drawing, and the middle of the stickers. Base frame.
Eigen::Matrix<double, 3, 5> places(const Setup& page) {
  const Vector2d low = page.drawing.colwise().minCoeff(), high = page.drawing.colwise().maxCoeff();
  Eigen::Matrix<double, 2, 5> on;
  on << low.x(), high.x(), high.x(), low.x(), 0.0, low.y(), low.y(), high.y(), high.y(), 0.0;
  Eigen::Matrix<double, 3, 5> at = (page.base_from_page.topLeftCorner<3, 2>() * on).colwise() + page.base_from_page.topRightCorner<3, 1>();
  at.col(4).setZero();
  for (const auto& [id, c] : page.reference) at.col(4) += middle(c) / double(page.reference.size());
  return at;
}
Eigen::Matrix<double, 3, 5> went(const Setup& page, const Pose& move) {
  const Eigen::Matrix<double, 3, 5> at = places(page);
  return page.base_from_page.topLeftCorner<3, 3>().transpose() * (((move.topLeftCorner<3, 3>() * at).colwise() + move.topRightCorner<3, 1>()) - at);
}
// Where the corners alone take the places that count, and within what they can say so, each read as well as its sigma says. What
// holds the fit still where they say little (a row's lean) is left out: it would call a sheet still that nobody can tell of.
void carry(Seen& out, const Setup& page, const Fit& fit, const Sight& sight) {
  const Matrix3d axes = page.base_from_page.topLeftCorner<3, 3>().transpose();
  const Eigen::Matrix<double, 3, 5> at = places(page);
  const Vector3d mid = at.col(4);
  using Lever = Eigen::Matrix<double, 3, 6>;
  const auto lever = [&](const Vector3d& p) {         // how a place goes with a small shift and turn about the middle
    Lever out;
    const Vector3d r = p - mid;
    out << Matrix3d::Identity(), (Matrix3d() << 0.0, r.z(), -r.y(), -r.z(), 0.0, r.x(), r.y(), -r.x(), 0.0).finished();
    return out;
  };
  const auto fitted_to = [&](const Vector3d& p) -> Vector3d { return fit.move.topLeftCorner<3, 3>() * p + fit.move.topRightCorner<3, 1>(); };
  Eigen::Matrix<double, 6, 6> told = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Vector<double, 6> pull = Eigen::Vector<double, 6>::Zero();
  for (const auto& p : sight.above) {
    if (!fit.off_m.count(p.id)) continue;
    const Lever to = lever(p.at) / p.sigma_m;
    told += to.transpose() * to, pull += to.transpose() * (p.seen - fitted_to(p.at)) / p.sigma_m;
  }
  const Eigen::Matrix<double, 6, 6> open = told.ldlt().solve(Eigen::Matrix<double, 6, 6>::Identity());
  const Eigen::Vector<double, 6> rest = open * pull;  // from the fit to where they pull it with nothing holding it
  out.went = went(page, fit.move);
  for (int i = 0; i < 5; ++i) {
    const Lever to = axes * lever(at.col(i));
    out.went.col(i) += to * rest;
    const Matrix3d spread = to * open * to.transpose();
    out.within.col(i) = kSigmas * Vector2d(std::sqrt(spread(0, 0) + spread(1, 1)), std::sqrt(spread(2, 2)));
  }
}
}  // namespace

std::string Both::said() const {
  return "the two cameras contradict each other: the overhead camera sees the stickers " + mm(strays_m) + " from where they lay at the set-up, "
         "and the wrist camera sees the drawing's place " + mm(wrist_m.norm()) + " from where it was";
}

Lies between(const Seen* before, const Seen& now) {
  if (now.verdict == Seen::Verdict::too_few) return Lies::not_seen;
  if (now.verdict == Seen::Verdict::moved) return Lies::moved;
  Eigen::Matrix<double, 3, 5> went = now.went;
  Eigen::Array<double, 2, 5> within = now.within;
  if (before) went -= before->went, within = (within.square() + before->within.array().square()).sqrt();
  Eigen::Array<double, 2, 5> far;
  far << went.topRows<2>().colwise().norm(), went.row(2).cwiseAbs();
  if ((far > within.max(kLies)).any()) return Lies::moved;
  return (within > kShows).any() ? Lies::cannot_tell : Lies::still;
}

struct Sheet::Impl {
  const Eyes& eyes;
  std::shared_ptr<const Rig> rig;
  StickerList list;
  std::string list_wrong;
  mutable std::mutex mutex;                           // the follower reads while the loop asks
  std::optional<Setup> page;
  std::set<int> loose;                                // of the drawing: at its next set-up they say nothing either
  Impl(const Eyes& eyes, std::shared_ptr<const Rig> rig) : eyes(eyes), rig(std::move(rig)) {}

  bool on_stickers() const { return rig->stack["page"]["source"].as<std::string>("") == "constellation"; }
  struct Lying { Stickers sheet, beside; };
  Lying lying_still(const Asked& a, double since, Run& run, const Stopping& stopping) const;
  bool read = false;                                  // in this goal: then it is on its way back, and is waited for as long as it takes
  Page made(const Asked& a, const Placed& placed, const Stickers& corners, const Stickers& bias, double rms_px) const;
  Setup setup(Asked a, Placed placed, Stickers corners, Stickers bias, Stickers beside, bool wrist) const;
  bool steers(int id) const { return page->reference.count(id) && !loose.count(id); }
  void set_aside(Placed& placed, Stickers& sheet, Stickers& beside, Run& run);
  void overhead(Sight& sight, const TagsAbove& reading, bool any = false) const;
  void close(Sight& sight, const View& view) const;
  std::optional<Both> both(const Sight& close, const TagsAbove& reading) const;
  Seen judged(const Sight& close, const TagsAbove* reading, std::optional<Both> both, double taken_at);
};

// Every sticker of the sheet as the overhead sees it, once it lies still: the newest five exposures show two or more of its
// stickers, and none strays. Older exposures of the same still sheet add the stickers that are read only now and then.
// Beside it: what came loose, and what nobody told of. A drawing set up again may be reading its own ink there.
Sheet::Impl::Lying Sheet::Impl::lying_still(const Asked& a, double since, Run& run, const Stopping& stopping) const {
  using Clock = std::chrono::steady_clock;
  const auto began = Clock::now();
  const auto waited = [&] { return std::chrono::duration<double>(Clock::now() - began).count(); };
  const bool by_limb = a.limb && !a.limb->stickers.empty() && a.limb->patches.size() == 2;
  struct Light { Run& run; ~Light() { run.sheet_away = false; } } light{run};
  std::string why, told;
  bool one_end = false;                               // of the limb: a person has to turn it
  double newest = since, said = 0.0;
  while (true) {
    if (stopping && stopping()) throw Cancelled{};
    std::vector<Stickers> shown, others;              // oldest first
    double read = 0.0, looked = 0.0;                  // when it last saw two of them, and when it last looked
    std::set<int> strangers;
    for (const auto& reading : eyes.above(since)) {
      Stickers its, rest;
      for (const auto& [id, c] : reading.corners) {
        const bool wanted = by_limb ? a.limb->stickers.count(id) > 0 : a.reference.empty() || a.limb || a.reference.count(id);
        if (wanted && !loose.count(id)) its[id] = c;
        else if (reading.weight.at(id) >= 1.0) rest[id] = c;
        if (!wanted) strangers.insert(id);
      }
      if (!by_limb && a.reference.empty()) {
        rest.insert(its.begin(), its.end());
        its = together(its, a.on_limb);
        for (const auto& [id, c] : its) rest.erase(id);
      }
      looked = reading.taken_at;
      if (its.size() >= 2) read = looked;
      shown.push_back(std::move(its)), others.push_back(std::move(rest));
    }
    one_end = false;
    std::vector<const Stickers*> last;
    for (auto it = shown.rbegin(); it != shown.rend() && last.size() < kStill; ++it)
      if (it->size() >= 2) last.push_back(&*it);
    if (last.size() < kStill || looked - read > kNow) {
      why = shown.empty() ? "the overhead camera sees none of its stickers" : "the overhead camera sees " + (shown.back().empty() ? std::string("none of its stickers") : "of its stickers only " + ids(shown.back()));
      if (!loose.empty()) why += "; " + ids(loose) + " came loose and does not count";
      if (!strangers.empty() && by_limb) {
        why += "; it reads";
        for (const int id : strangers) why += " " + std::to_string(id);
        why += ", which the record of " + a.limb->site + " does not hold: is this another person's limb?";
      }
    } else {
      const auto medians = [](const std::vector<const Stickers*>& of, std::size_t least = 2) {
        std::map<int, std::vector<Corners>> all;
        for (const auto* one : of)
          for (const auto& [id, c] : *one) all[id].push_back(c);
        Stickers out;
        for (const auto& [id, c] : all)
          if (c.size() >= least) out[id] = median(c);
        return out;
      };
      const auto strays = [](const Stickers& one, const Stickers& from) {
        double sum = 0.0;
        int n = 0;
        for (const auto& [id, c] : one)
          if (const auto at = from.find(id); at != from.end()) sum += (middle(c) - middle(at->second)).squaredNorm(), ++n;
        return n ? std::sqrt(sum / n) : std::numeric_limits<double>::infinity();
      };
      const Stickers lies = medians(last);
      double most_off = 0.0;
      for (const auto* one : last) most_off = std::max(most_off, strays(*one, lies));
      if (lies.size() < 2 || most_off > kLies) {
        why = "the sheet does not lie still yet";
      } else {
        std::vector<const Stickers*> same, with;
        for (std::size_t i = 0; i < shown.size(); ++i)
          if (strays(shown[i], lies) <= kLies) same.push_back(&shown[i]), with.push_back(&others[i]);
        const Stickers out = medians(same);
        why.clear();
        if (by_limb && !a.again) {                    // a limb bends: one end does not place a page between both
          for (const auto& patch : a.limb->patches)
            if (std::none_of(patch.begin(), patch.end(), [&](int id) { return out.count(id) > 0; })) {
              std::string names;
              for (const int id : patch) names += (names.empty() ? "" : ", ") + std::to_string(id);
              why = "the overhead camera sees none of the stickers " + names + " at one end of the limb: turn it so that both ends show";
              one_end = true;
            }
        }
        Stickers beside;                              // read again and again at one place: a misread code is not
        for (const auto& [id, c] : medians(with, 3)) {
          const auto far = [&, id = id, c = c](const auto* one) { return one->count(id) && (middle(one->at(id)) - middle(c)).norm() > kLies; };
          if ((loose.count(id) || !a.again) && std::none_of(with.begin(), with.end(), far)) beside[id] = c;
        }
        if (why.empty()) return {out, beside};
      }
    }
    if (!read && waited() > kWaits) throw Refused(why + ", for " + std::to_string(int(kWaits)) + " s");
    if (waited() > 3.0 && (why != told || waited() - said >= kSays)) {
      run.sheet_away = true;
      run.event(Event::KIND_PAGE, one_end ? "waiting for the limb's other sticker patch: " + why : waits_for(why));
      told = why, said = waited();
    }
    if (const auto one = eyes.wait_above(newest, 1.0, stopping)) newest = one->taken_at;
  }
}

Page Sheet::Impl::made(const Asked& a, const Placed& placed, const Stickers& corners, const Stickers& bias, double rms_px) const {
  Page out;
  out.base_from_page = placed.base_from_page;
  out.size_m = a.size_m, out.clear_m = a.clear_m;
  out.source = "constellation";
  json::array names;
  json::object sizes;
  for (const auto& [id, c] : corners) names.push_back(id), sizes[std::to_string(id)] = side_of(c, list);
  json::object own{{"profile", a.profile}, {"frame", rows(placed.base_from_page)}, {"overhead", rows(placed.base_from_page)},
                   {"reference", {{"corners_base", written(corners)}, {"overhead_bias", written(bias)}}}, {"overhead_bias", written(bias)},
                   {"marker_ids", names}, {"marker_sizes_m", sizes}, {"reproj_rms_px", rms_px > 0.0 ? json::value(rms_px) : json::value()}};
  out.record_json = json::serialize(json::object{{"source", out.source}, {"profile", a.profile}, {"markers", names},
      {"camera_at_setup", rows(placed.base_from_page)}, {"used", rows(placed.base_from_page)}, {"constellation", std::move(own)}});
  return out;
}

Setup Sheet::Impl::setup(Asked a, Placed placed, Stickers corners, Stickers bias, Stickers beside, bool wrist) const {
  Setup out;
  Eigen::Index n = 0;
  for (const auto& [id, xy] : a.strokes) n += xy.rows();
  if (n) {
    out.drawing.resize(n, 2);
    n = 0;
    for (const auto& [id, xy] : a.strokes) out.drawing.middleRows(n, xy.rows()) = xy, n += xy.rows();
  } else {
    const Vector2d h = 0.5 * a.clear_m;
    out.drawing.resize(4, 2);
    out.drawing << -h.x(), -h.y(), h.x(), -h.y(), h.x(), h.y(), -h.x(), h.y();
  }
  out.centre = 0.5 * (out.drawing.colwise().minCoeff() + out.drawing.colwise().maxCoeff()).transpose();
  out.base_from_page = placed.base_from_page;
  out.asked = std::move(a), out.placed = std::move(placed), out.wrist = wrist;
  out.reference = std::move(corners), out.bias = std::move(bias), out.beside = std::move(beside);
  return out;
}

// What does not lie where the others say is no part of the sheet from here on. What lies beside it is not out of view either.
void Sheet::Impl::set_aside(Placed& placed, Stickers& sheet, Stickers& beside, Run& run) {
  for (const int id : placed.aside) {
    run.event(Event::KIND_PAGE, "sticker " + std::to_string(id) + " does not lie where the others say: it came loose, and is only kept clear of");
    loose.insert(id), beside[id] = sheet.at(id), sheet.erase(id);
  }
  for (const auto& [id, c] : beside) placed.hidden.erase(id);
}

void Sheet::Impl::overhead(Sight& sight, const TagsAbove& reading, bool any) const {
  for (const auto& [id, c] : reading.corners)
    if (steers(id) && page->bias.count(id) && (any || reading.weight.at(id) >= 1.0)) sight.held.insert(id);
  for (const auto& [id, c] : reading.corners) {
    if (!steers(id) || !page->bias.count(id)) continue;
    const double sigma = std::max(reading.sigma_m, 1e-4) * (sight.held.size() < 2 ? 3.0 : 1.0) / std::sqrt(std::max(reading.weight.at(id), 1e-3));
    // The overhead's own error comes off it. The other way round the sheet would sit a centimetre too low, and agree with itself.
    const Corners seen = c - page->bias.at(id);
    for (int i = 0; i < 4; ++i) sight.above.push_back({page->reference.at(id).row(i).transpose(), seen.row(i).transpose(), sigma, id});
  }
  sight.stickers.insert(sight.held.begin(), sight.held.end());
}

void Sheet::Impl::close(Sight& sight, const View& view) const {
  sight.view = &view;
  for (const auto& [id, px] : view.px) {
    if (!steers(id)) continue;
    const auto on = page->reference.find(id);
    if (view.ahead(middle(carried(page->last, on->second))) < 0.01) continue;   // behind the camera a point still has a pixel
    for (int i = 0; i < 4; ++i) sight.pixels.push_back({on->second.row(i).transpose(), px.row(i).transpose(), id});
    sight.stickers.insert(id);
  }
}

// Each camera by itself. Where its own stickers disagree one of them came loose, and that is not for this to say.
std::optional<Both> Sheet::Impl::both(const Sight& close, const TagsAbove& reading) const {
  Sight above;
  overhead(above, reading, true);
  std::set<int> at;                                   // where the two are laid side by side: a sticker both see, before one of the overhead's
  std::set_intersection(above.held.begin(), above.held.end(), close.stickers.begin(), close.stickers.end(), std::inserter(at, at.end()));
  const bool one = close.stickers.size() < 2;         // which says how far it went, not how it turned
  if (above.held.size() < 2 || close.stickers.empty() || (one && at.empty())) return std::nullopt;
  const Said high = weigh(above, *page), near = weigh(close, *page);
  if (!high.fit || high.doubt || !near.fit || near.doubt || near.fit->rms_px > kMostPixels) return std::nullopt;
  Both out;
  out.common = !at.empty();
  if (at.empty()) at = above.held;
  out.stickers = above.held, out.at = reading.taken_at, out.wrist = near.fit->move;
  if (one) {
    const Vector3d there = middle(page->reference.at(*at.begin()));
    out.wrist = rigid(Matrix3d::Identity(), (out.wrist * there.homogeneous()).head<3>() - there);
  }
  const Matrix3d axes = page->base_from_page.topLeftCorner<3, 3>().transpose();
  for (const int id : above.held) {
    const Vector3d lay = middle(page->reference.at(id)), lies = middle(reading.corners.at(id) - page->bias.at(id));
    out.above_m += axes * (lies - lay) / double(above.held.size()), out.strays_m += (lies - lay).squaredNorm() / double(above.held.size());
    if (!at.count(id)) continue;
    const Vector3d close_by = (out.wrist * lay.homogeneous()).head<3>();
    out.apart_m += (close_by - lies).squaredNorm() / double(at.size());
  }
  const Vector3d drawing = (page->base_from_page * Eigen::Vector4d(page->centre.x(), page->centre.y(), 0.0, 1.0)).head<3>();
  out.wrist_m = axes * ((out.wrist * drawing.homogeneous()).head<3>() - drawing);
  out.strays_m = std::sqrt(out.strays_m), out.apart_m = std::sqrt(out.apart_m);
  return out;
}

// What a wrist picture says of the sheet, with what the overhead last said of it. Remembers it for the next one.
// The overhead may have said that before the sheet moved, up to ten seconds ago. It vouches for a sheet that lies as it did. Where
// a sticker in the picture lies elsewhere, the picture stands alone until the overhead has looked again: an old reading once
// outvoted a slide of 10 mm, and had a sticker that went with the sheet called loose.
Seen Sheet::Impl::judged(const Sight& close, const TagsAbove* reading, std::optional<Both> both, double taken_at) {
  Seen out;
  out.taken_at = taken_at, out.both = std::move(both);
  Sight above;
  if (reading) overhead(above, *reading);
  const bool held = above.held.size() >= 2;
  Fit known;                                          // where the sheet lay before this picture
  known.move = page->last;
  if (held)
    if (const auto said = weigh(above, *page); said.fit) known = *said.fit;
  look_at(known, close);
  std::set<int> gone;
  for (const auto& [id, off] : known.off_m)
    if (off > kOff) gone.insert(id);
  const bool looked_again = reading && page->times && reading->taken_at > page->since;
  const bool away = !gone.empty() && !looked_again;

  Sight sight = close;
  if (!away) {
    sight.above = above.above, sight.held = above.held;
    sight.stickers.insert(above.stickers.begin(), above.stickers.end());
  }
  out.ids = sight.stickers, out.stickers = int(sight.stickers.size()), out.above = int(sight.held.size());
  const bool one = out.stickers < 2;
  Said said;
  if (!one || away) said = weigh(sight, *page);
  // Two of them that moved alike speak for the sheet, though not against what the overhead held. One alone never does.
  int doubt = away && (one || held) && !said.doubt ? -1 : said.doubt;

  // A loose sticker needs two others that lie as they did now, not before it was doubted. The same old reading counts once.
  // One that the overhead still sees where it lay is not loose: the two cameras contradict each other, and nobody peeled anything.
  const auto lies_there = [&](int id) {
    return reading && reading->corners.count(id) && page->bias.count(id) &&
           middle(reading->corners.at(id) - page->bias.at(id) - page->reference.at(id)).norm() <= 0.5 * kOff;
  };
  const bool in_place = doubt > 0 && lies_there(doubt);
  if (in_place && looked_again) doubt = -1;
  const bool witnessed = looked_again || (close.stickers.size() >= 3 && !in_place);
  const bool again = taken_at <= page->judged_at;     // the same picture, asked about once more: it is not a second one
  if (!again) {
    page->judged_at = taken_at;
    if (!doubt) {
      page->doubted = page->times = 0;
    } else if (!page->times || (doubt > 0 && page->doubted > 0 && doubt != page->doubted)) {
      page->doubted = doubt, page->times = 1, page->since = taken_at;
    } else if (doubt < 0 || witnessed) {
      page->doubted = doubt, ++page->times;
    }
  }
  const bool sure = !again && page->times >= 2 && page->doubted == doubt;   // twice running: not a sticker misread once
  out.doubted = doubt && !sure;

  if (one && !away) return out.why = "one sticker does not say where the sheet is", out;
  if (!said.fit) return out.why = "the stickers' corners give no finite pose", out;
  out.shift = shift_of(*page, said.fit->move), out.move = said.fit->move, out.went = went(*page, said.fit->move);
  out.turn_rad = std::abs(Eigen::AngleAxisd(Matrix3d(said.fit->move.topLeftCorner<3, 3>())).angle());
  out.rms_m = said.fit->rms_m;
  if (doubt < 0) {
    if (in_place) out.why = "the overhead camera sees sticker " + std::to_string(said.doubt) + " where it lay at the set-up, and the wrist camera sees it elsewhere";
    else if (said.doubt < 0) out.why = "the stickers no longer lie to each other as they did";
    else out.why = "sticker " + ids(gone) + " lies " + mm(known.worst_m) + " from where the sheet last lay";
    if (sure) return out.verdict = Seen::Verdict::moved, out;
    if (said.doubt < 0 || gone.size() < std::max<std::size_t>(2, close.stickers.size())) return out.why += ", in one picture", out;
  }
  if (said.fit->rms_px > kMostPixels) return out.why = "the stickers fit no better than " + std::to_string(int(said.fit->rms_px)) + " px", out;
  out.verdict = Seen::Verdict::still;
  if (doubt < 0) return out;
  page->last = said.fit->move;
  if (said.fit->free) page->leant = said.fit->move.topLeftCorner<3, 3>();
  if (!doubt) return out;
  out.ids.erase(doubt), --out.stickers, out.above -= int(sight.held.count(doubt));
  if (!sure) return out;
  loose.insert(doubt), page->doubted = page->times = 0;
  out.verdict = Seen::Verdict::peeled;
  out.why = "sticker " + std::to_string(doubt) + " came loose; the others lie as they did";
  return out;
}

Sheet::Sheet(const Eyes& eyes, std::shared_ptr<const Rig> rig) : impl_(std::make_shared<Impl>(eyes, std::move(rig))) {
  if (!impl_->on_stickers()) return;
  try {
    impl_->list = StickerList::load(impl_->rig->repo);
  } catch (const std::exception& wrong) {
    impl_->list_wrong = wrong.what();
  }
}

std::optional<std::string> Sheet::refuses(const Job* job) const {
  if (!impl_->on_stickers()) return std::nullopt;
  if (!impl_->list_wrong.empty()) return impl_->list_wrong;
  try {
    asked(*impl_->rig, job, "");
  } catch (const Refused& why) {
    return why.what();
  }
  return std::nullopt;
}

Page Sheet::place(const Job* job, double since, Run& run, const Stopping& stopping, const std::string& before) {
  {
    const std::lock_guard lock(impl_->mutex);
    impl_->page.reset();
  }
  if (const auto why = refuses(job)) throw Refused(*why);
  Asked a = asked(*impl_->rig, job, before);
  auto [seen, beside] = impl_->lying_still(a, since, run, stopping);
  impl_->read = true;
  Placed placed = place_by(a, seen, false, kLimbLaid);
  if (a.limb && !a.limb->lie.empty() && !placed.by_limb && !a.again && !a.frame)
    run.event(Event::KIND_PAGE, "the limb's stickers do not lie as they were measured (stuck on anew, or another limb): the page is fitted to those in view");
  impl_->set_aside(placed, seen, beside, run);
  Stickers all = seen;
  all.insert(placed.hidden.begin(), placed.hidden.end()), all.insert(beside.begin(), beside.end());
  clear_of_stickers(a, placed.base_from_page, all);
  run.event(Event::KIND_PAGE, "the page is " + placed.how + ": " + ids(seen) + " seen from above" +
                                  (placed.hidden.empty() ? "" : "; " + ids(placed.hidden) + " out of view, kept clear of") +
                                  (beside.empty() ? "" : "; " + ids(beside) + " no part of it, kept clear of"));
  Page out = impl_->made(a, placed, seen, {}, 0.0);
  Stickers none;
  for (const auto& [id, c] : seen) none[id] = Corners::Zero();
  for (const auto& reading : impl_->eyes.above(since))
    if (!reading.corners.empty()) out.sigma_m = reading.sigma_m, out.seen_at = reading.taken_at;
  const std::lock_guard lock(impl_->mutex);
  impl_->page = impl_->setup(std::move(a), placed, seen, none, beside, false);
  return out;
}

Page Sheet::refine(const Page& rough, const std::vector<wrist::FramePtr>& frames, const std::vector<Pose>& tips, Run& run) {
  if (frames.size() != tips.size()) throw std::invalid_argument("a picture without the tip it was taken from");
  const std::lock_guard lock(impl_->mutex);
  if (!impl_->page) throw std::logic_error("Sheet::refine before Sheet::place");
  const Setup was = *impl_->page;
  const Asked& a = was.asked;
  Stickers above;                                     // as placed: the overhead's corners, its error still in them
  for (const auto& [id, c] : was.reference)           // at a second look without those that only a wrist camera saw at the first
    if (const auto bias = was.bias.find(id); bias != was.bias.end()) above[id] = c + bias->second;

  std::vector<View> views;
  const auto no_part = [&](int id) {
    return impl_->loose.count(id) || was.beside.count(id) || (a.limb && !a.limb->stickers.empty() && !a.limb->stickers.count(id));
  };
  for (std::size_t i = 0; i < frames.size(); ++i) {
    View view = view_of(*impl_->rig, *frames[i], tips[i], impl_->list);
    for (auto it = view.px.begin(); it != view.px.end();) it = no_part(it->first) ? view.px.erase(it) : std::next(it);
    if (!view.px.empty()) views.push_back(std::move(view));
  }
  const auto needs_more = [&](const char* read) {     // the overhead camera only watches: it says nothing of where a sticker lies
    if (overhead_off)
      throw Refused(std::string(read) + " of the sheet's stickers, and the overhead camera is not where it was calibrated: nothing places "
                    "the page. Measure where that camera stands (tatbot ros register), then draw again");
  };
  bool shared = false;
  for (const auto& view : views)
    for (const auto& [id, px] : view.px) shared |= above.count(id) > 0;
  if (!shared) {                                      // nothing of it seen from close by, or another sheet: the overhead alone
    if (above.size() < 2) throw Refused("one sticker seen from above does not place a page, and the wrist cameras saw none");
    needs_more("the wrist cameras saw none");
    run.event(Event::KIND_PAGE, "the wrist cameras saw none of the sheet's stickers: the overhead camera alone places the page");
    Page out = rough;
    out.measured = false;
    return out;
  }

  // Each sticker from all pictures of it. One seen from one side only has no lean of its own: it once came out leaning 45 degrees.
  const auto pictures = [&](int id) {
    std::vector<const View*> of;
    int places = 0;
    for (const auto& view : views) {
      if (!view.px.count(id)) continue;
      const auto near = [&](const View* v) { return (v->base_from_camera - view.base_from_camera).block<3, 1>(0, 3).norm() < 0.010; };
      places += std::none_of(of.begin(), of.end(), near);
      of.push_back(&view);
    }
    return std::pair(of, places);
  };
  // Only the wrist saw it: square to the camera, where the depth image has it.
  const auto by_depth = [](const std::vector<const View*>& of, int id) -> std::optional<Corners> {
    for (const auto* view : of) {
      const auto far = view->far_m.find(id);
      if (far == view->far_m.end()) continue;
      return carried(view->base_from_camera, far->second * wrist::rays(view->lens, view->px.at(id).transpose()).transpose());
    }
    return std::nullopt;
  };
  std::set<int> close;
  for (const auto& view : views)
    for (const auto& [id, px] : view.px) close.insert(id);
  Stickers corners, bias, beside;
  std::vector<int> once;
  for (const int id : close) {
    const auto [of, places] = pictures(id);
    if (places < 2) {
      once.push_back(id);
      continue;
    }
    const auto start = above.count(id) ? std::optional<Corners>(above.at(id)) : by_depth(of, id);
    if (!start) continue;
    if (const auto found = from_pictures(*start, of, id, side_of(*start, impl_->list), 0.005)) corners[id] = *found;
  }
  std::vector<double> dx, dy, dz;                     // how far off the overhead reads them, for those it has to stand in for
  const auto off = [&](int id, const Corners& c) {
    if (!above.count(id)) return;
    const Vector3d d = middle(above.at(id)) - middle(c);
    dx.push_back(d.x()), dy.push_back(d.y()), dz.push_back(d.z());
  };
  const auto count = [&] {
    dx.clear(), dy.clear(), dz.clear();
    for (const auto& [id, c] : corners) off(id, c);
  };
  count();
  if (dx.empty())                                     // none was seen from two sides: then the depth image says it
    for (const int id : once)
      if (const auto there = by_depth(pictures(id).first, id)) off(id, *there);
  const Vector3d typical = dx.empty() ? Vector3d::Zero() : Vector3d(median_or_zero(dx), median_or_zero(dy), median_or_zero(dz));
  for (const int id : once) {
    if (!above.count(id)) {                           // good enough to keep clear of, not to steer by
      if (const auto there = by_depth(pictures(id).first, id)) beside[id] = *there;
      continue;
    }
    const Corners seat = above.at(id).rowwise() - typical.transpose();
    if (const auto found = from_pictures(seat, pictures(id).first, id, side_of(seat, impl_->list), dx.empty() ? 0.005 : 0.0015)) corners[id] = *found;
  }
  count();
  if (dx.empty()) throw SetUpAgain{"the wrist cameras saw the stickers, and none of them could be placed"};
  if (corners.size() < 2) needs_more("the wrist cameras read only one");
  Vector3d mean = Vector3d::Zero();
  for (std::size_t i = 0; i < dx.size(); ++i) mean += Vector3d(dx[i], dy[i], dz[i]) / double(dx.size());
  for (const auto& [id, c] : above) {
    if (corners.count(id)) {
      bias[id] = c - corners.at(id);
      if (middle(bias.at(id)).norm() > kOneSheet && !overhead_off)
        throw SetUpAgain{"sticker " + std::to_string(id) + " lies " + mm(middle(bias.at(id)).norm()) + " from where the overhead camera saw it: the sheet moved while it was looked at"};
    } else if (overhead_off) {
      beside[id] = c.rowwise() - mean.transpose();
    } else {
      corners[id] = c.rowwise() - mean.transpose();
      bias[id] = Corners::Zero().rowwise() + mean.transpose();
    }
  }

  double squares = 0.0;
  int pixels = 0;
  for (const auto& view : views)
    for (const auto& [id, px] : view.px)
      if (const auto c = corners.find(id); c != corners.end())
        squares += (view.pixels(c->second.transpose()) - px.transpose()).squaredNorm(), pixels += 4;
  const double left = std::sqrt(squares / std::max(pixels, 1));
  if (!(left <= kMostPixels))
    throw SetUpAgain{"the wrist cameras' pictures of the stickers do not agree by " + std::to_string(int(std::lround(left))) + " px, and " +
                     std::to_string(int(kMostPixels)) + " are allowed: the sheet moved while it was looked at, or a wrist camera is not where it was calibrated"};
  for (const auto& [id, c] : was.beside) beside[id] = was.wrist ? c : Corners(c.rowwise() - mean.transpose());
  for (const auto& [id, c] : was.reference)
    if (!was.bias.count(id) && !corners.count(id)) beside.emplace(id, c);
  if (!was.placed.by_limb) {                          // a stray that only the wrist sees is no part of it either
    const auto sheet = together(corners, a.on_limb);
    for (auto it = corners.begin(); it != corners.end();)
      if (sheet.count(it->first) || a.reference.count(it->first)) ++it;
      else beside[it->first] = it->second, it = corners.erase(it);
  }

  // The limb that the overhead found as measured is this limb. The wrist's sharper corners do not take the page off it: the
  // stickers alone would lay it elsewhere, up to 20 mm away.
  Placed placed = place_by(a, corners, true, was.placed.by_limb ? kLaid : kLimbLaid);
  if (placed.how != was.placed.how)
    run.event(Event::KIND_PAGE, "seen from close by, the page is " + placed.how + ", not " + was.placed.how + ": it moves " +
                                    mm((placed.base_from_page - was.base_from_page).topRightCorner<3, 1>().norm()));
  if (placed.by_limb && placed.limb_rms > kLimbLaid)
    run.event(Event::KIND_PAGE, "the limb's stickers lie " + mm(placed.limb_rms) + " from where they were measured (up to " + mm(kLimbLaid) + " is usual)");
  impl_->set_aside(placed, corners, beside, run);
  for (auto it = bias.begin(); it != bias.end();) it = corners.count(it->first) ? std::next(it) : bias.erase(it);
  Stickers all = corners;
  all.insert(placed.hidden.begin(), placed.hidden.end()), all.insert(beside.begin(), beside.end());
  clear_of_stickers(a, placed.base_from_page, all);
  Page out = impl_->made(a, placed, corners, bias, left);
  out.sigma_m = 0.001, out.seen_at = frames.back()->exposed_to;
  impl_->page = impl_->setup(a, placed, corners, bias, beside, true);
  return out;
}

Seen Sheet::above(double since, bool any) const {
  Seen out;
  const auto readings = impl_->eyes.above(since);
  const std::lock_guard lock(impl_->mutex);
  if (!impl_->page) return out.why = "no page with stickers is set up", out;
  const auto& page = *impl_->page;
  std::vector<std::pair<Said, const TagsAbove*>> newest;
  std::vector<Sight> sights;
  for (auto it = readings.rbegin(); it != readings.rend() && newest.size() < 2; ++it) {
    Sight sight;
    impl_->overhead(sight, *it, any);
    if (sight.held.size() < 2) continue;
    newest.emplace_back(weigh(sight, page), &*it), sights.push_back(sight);
    if (newest.back().first.doubt != -1) break;       // only a reading that disagrees with itself needs another
    out.above = std::max(out.above, int(sight.held.size()));
  }
  if (newest.empty()) return out.why = "the overhead camera sees fewer than two of the sheet's stickers", out;
  const auto& [said, reading] = newest.front();
  const bool torn = said.doubt == -1;
  if (!said.fit || (torn && (newest.size() < 2 || newest[1].first.doubt != -1)))
    return out.why = "the stickers seen from above do not agree in one reading", out;
  out.verdict = torn ? Seen::Verdict::moved : Seen::Verdict::still;
  if (torn) out.why = "the stickers no longer lie to each other as they did";
  out.shift = shift_of(page, said.fit->move), out.move = said.fit->move;
  out.turn_rad = std::abs(Eigen::AngleAxisd(Matrix3d(said.fit->move.topLeftCorner<3, 3>())).angle());
  out.rms_m = said.fit->rms_m, out.taken_at = reading->taken_at;
  out.stickers = out.above = int(said.fit->off_m.size());
  for (const auto& [id, off] : said.fit->off_m) out.ids.insert(id);
  carry(out, page, *said.fit, sights.front());
  return out;
}

Lies Sheet::lies(double since) const { return between(nullptr, above(since, true)); }

Seen Sheet::wrist(const wrist::Frame& frame, const Pose& tip, bool alone) const {
  Seen out;
  out.taken_at = frame.middle();
  const auto readings = alone ? std::vector<TagsAbove>{} : impl_->eyes.above(frame.middle() - impl_->rig->stack["page"]["max_lost_s"].as<double>(10.0));
  const std::lock_guard lock(impl_->mutex);
  if (!impl_->page) return out.why = "no page with stickers is set up", out;
  if (!impl_->page->wrist) return out.why = "the wrist cameras have not measured this sheet", out;
  View view = view_of(*impl_->rig, frame, tip, impl_->list);
  view.camera_from_base = view.camera_from_base * impl_->page->own, view.base_from_camera = inverse(view.camera_from_base);
  Sight close;
  impl_->close(close, view);
  if (close.pixels.empty()) return out.why = "the camera sees none of the sheet's stickers", out;
  const auto newest = [&](int stickers) {             // that holds so many of the sheet's
    const auto it = std::find_if(readings.rbegin(), readings.rend(), [&](const auto& one) {
      return std::count_if(one.corners.begin(), one.corners.end(), [&](const auto& sticker) { return impl_->steers(sticker.first); }) >= stickers;
    });
    return it == readings.rend() ? nullptr : &*it;
  };
  const auto* two = newest(2);
  return impl_->judged(close, newest(1), two ? impl_->both(close, *two) : std::nullopt, out.taken_at);
}

void Sheet::take_off(const Both& both, double rise_m) {
  const std::lock_guard lock(impl_->mutex);
  if (!impl_->page) return;
  auto& page = *impl_->page;
  const Pose rose = rigid(Matrix3d::Identity(), std::max(0.0, rise_m) * page.base_from_page.block<3, 1>(0, 2));
  page.own = page.own * both.wrist * inverse(rose);
  page.last = rose, page.leant = Matrix3d::Identity(), page.doubted = page.times = 0;
}

Pose Sheet::own_error() const {
  const std::lock_guard lock(impl_->mutex);
  return impl_->page ? impl_->page->own : Pose(Pose::Identity());
}

bool Sheet::active() const {
  const std::lock_guard lock(impl_->mutex);
  return impl_->page.has_value();
}
}  // namespace tatbot::native

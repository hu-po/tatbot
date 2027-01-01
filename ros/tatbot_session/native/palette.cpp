#include "palette.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <boost/json.hpp>
#include <Eigen/Geometry>
#include <pinocchio/parsers/urdf.hpp>
#include "sha256.hpp"
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/json_matrix.hpp"
#include "tatbot_session/journal.hpp"

namespace tatbot::native {
namespace fs = std::filesystem;
namespace json = boost::json;
namespace {
constexpr double kRadian = M_PI / 180.0;
constexpr double kRinseFlare = 0.010, kRinseDeck = 0.046;   // m: the cup's rim outside its bottom; around the holder's tag
constexpr double kBallOff = 0.004;                    // m: a probe ball measured farther from its drawing was misread
// Between the touch and a dip: the tip, the palette, its turn, its lean; and how far the touched ball may stand from the seen
// one in height, more when a camera of the arm's own measured it.
constexpr double kTipMoved = 0.005, kMoved = 0.002, kTurned = 1.0 * kRadian, kLeaned = 1.5 * kRadian;
constexpr double kHeight = 0.004, kHeightMeasured = 0.012;
constexpr double kRepeatM = 0.001, kRepeatRad = 0.5 * kRadian;   // what two fixes of a palette that did not move differ by
constexpr const char* kTouchAgain = ": touch the station again (tatbot ros calib run --station-only)";

using tatbot_session::read_file;

Eigen::Vector3d point(const json::value& row) {
  const auto v = json::value_to<std::vector<double>>(row);
  if (v.size() != 3 || !Eigen::Map<const Eigen::Vector3d>(v.data()).allFinite()) throw std::invalid_argument("a point that is no point");
  return {v[0], v[1], v[2]};
}
Eigen::Vector3d there(const Pose& pose, const Eigen::Vector3d& at) { return pose.topLeftCorner<3, 3>() * at + pose.topRightCorner<3, 1>(); }

std::map<std::string, Pose> links(const fs::path& urdf) {   // each link's place on the root
  pinocchio::Model model;
  pinocchio::urdf::buildModelFromXML(read_file(urdf), model);
  std::map<std::string, Pose> out;
  for (const auto& frame : model.frames)
    if (frame.type == pinocchio::BODY) out[frame.name] = frame.placement.toHomogeneousMatrix();
  return out;
}

struct Seen {                                         // one tatbot.station-fix/1, as its tag's corners ranged the palette
  Pose palette; Eigen::Vector3d ball; std::optional<Pose> rinse; json::value identity, registration; std::string utc;
  explicit Seen(const json::value& fix) : palette(tatbot_motion::json_matrix<4, 4>(fix.at("base_from_palette"))), ball(point(fix.at("ball"))),
                                          utc(json::value_to<std::string>(fix.at("measured_utc"))) {
    if (const auto* holder = fix.as_object().if_contains("rinse"); holder && !holder->is_null()) rinse = tatbot_motion::json_matrix<4, 4>(*holder);
    const auto* detail = fix.as_object().if_contains("detail");
    if (!detail || !detail->is_object()) return;
    const auto& more = detail->as_object();
    if (const auto* v = more.if_contains("palette_identity")) identity = *v;
    if (const auto* v = more.if_contains("registration_sha256")) registration = *v;
    if (const auto* check = more.if_contains("range_check"); check && check->is_object())
      if (const auto* shift = check->as_object().if_contains("placed_minus_corners_m"); shift && !shift->is_null()) {
        const auto by = point(*shift);
        palette.topRightCorner<3, 1>() -= by, ball -= by;
      }
  }
  double yaw() const {                                // after the shortest turn that puts its z upright
    const Eigen::Matrix3d level = Eigen::Quaterniond::FromTwoVectors(palette.block<3, 1>(0, 2), Eigen::Vector3d::UnitZ()).toRotationMatrix() *
                                  palette.topLeftCorner<3, 3>();
    return std::atan2(level(1, 0), level(0, 0));
  }
};

json::object touch_file(const Rig& rig) {
  const char* home = std::getenv("HOME");
  const auto path = fs::path(home ? home : "") / "tatbot-ros/calib" / ("station-touch-" + rig.arm + ".json");
  if (!fs::exists(path)) throw Refused("the station has not been touched: tatbot ros calib run --station-only");
  const auto out = json::parse(read_file(path)).as_object();
  if (out.at("schema") != "tatbot.station-touch/1") throw std::invalid_argument(path.string() + " is no tatbot.station-touch/1");
  return out;
}
Eigen::Vector3d tip_on_mount(const Rig& rig) {        // where the tip stands on the tool's mount, the joints' pose does not matter
  const auto& q = rig.model.rest;
  return there(Pose(rig.kin->frame(q, rig.arm + "/tool_mount").inverse()), rig.kin->fk(q).topRightCorner<3, 1>());
}
bool same_machine(const Rig& rig, const std::string& a, const std::string& b) {   // another cartridge in the same body and mount
  if (a == b) return true;
  const auto body = [&](const std::string& tool) {
    const auto path = fs::path(rig.repo) / "config/tools" / (tool + ".yaml");
    return fs::exists(path) ? YAML::LoadFile(path.string())["body"].as<std::string>("") : std::string{};
  };
  return !body(a).empty() && body(a) == body(b);
}
std::string mm(double metres) {
  char out[32];
  std::snprintf(out, sizeof out, "%.1f mm", metres * 1e3);
  return out;
}
}  // namespace

Palette Palette::fitted(const Rig& rig) try {
  const auto root = fs::canonical(rig.repo), calib = root.parent_path() / "calib";
  const auto all = json::parse(read_file(root / "config/palette_geometry.json")).at("palettes").as_object();
  Palette out;
  out.repo_ = root.string();
  if (const auto chosen = calib / "palette.json"; fs::exists(chosen)) {
    const auto record = json::parse(read_file(chosen));
    if (record.at("schema") != "tatbot.palette-fit/1") throw std::invalid_argument(chosen.string() + " is no tatbot.palette-fit/1");
    out.revision_ = json::value_to<std::string>(record.at("revision"));
  } else {
    for (const auto& [name, entry] : all)
      for (const auto& kind : entry.at("serves").as_array())
        if (kind == json::value(rig.tool_kind)) out.revision_ = name;
  }
  if (!all.contains(out.revision_)) throw std::invalid_argument("no palette serves the " + rig.tool_kind + " (config/palette_geometry.json)");

  const auto urdf = root / json::value_to<std::string>(all.at(out.revision_).at("urdf")), holder = root / "urdf/rinse.urdf";
  const auto file = YAML::LoadFile((root / "config/palette.yaml").string());
  const auto on_palette = links(urdf), on_holder = links(holder);
  auto& shape = out.shape_;
  shape.source = urdf.string();
  for (const auto& [name, pose] : on_palette) shape.frames[name] = pose.topRightCorner<3, 1>();
  const auto cap = [&](const std::string& slot, const std::string& named, const Pose& at, bool in_holder) {
    const auto size = file["sizes"][named];
    const double wide = size["diameter_m"].as<double>(), high = size["height_m"].as<double>(), wall = size["wall_m"].as<double>(),
                 seat = size["seat_m"].as<double>(0.0);
    if (!(wall > 0.0 && high > wall && wide > 2.0 * wall && seat >= 0.0)) throw std::invalid_argument("cap size " + named + " leaves no bore");
    out.caps_[slot] = {slot, at, in_holder, wall + seat, high + seat, 0.5 * wide - wall};
    if (!in_holder) shape.caps.push_back({slot, at, wide, high, seat, true});
    else out.rinse_height_m_ = high, out.rinse_diameter_m_ = wide;
  };
  if (const auto carries = file["palettes"][out.revision_])   // the ultrasound palette carries no caps and is not listed
    for (const auto& slot : carries["slots"]) {
      const auto name = slot.first.as<std::string>();
      cap(name, slot.second["size"].as<std::string>(), on_palette.at(name), false);
    }
  out.rinse_cup_ = on_holder.at("rinse_cup"), out.rinse_tag_ = on_holder.at("rinse_tag");
  cap("rinse_cup", file["slots"]["rinse_cup"]["size"].as<std::string>(), out.rinse_cup_, true);

  if (const auto measured = calib / ("probe-" + urdf.stem().string() + ".json"); fs::exists(measured)) {
    const auto record = json::parse(read_file(measured));
    const auto ball = point(record.at("ball_m"));
    if (record.at("schema") != "tatbot.palette-probe/1" || record.at("urdf_sha256") != json::value(tatbot_motion::sha256_hex(read_file(urdf))) ||
        !((ball - shape.frames.at("palette_probe_ball")).norm() <= kBallOff))
      throw std::invalid_argument(measured.string() + " is not of this palette");
    shape.measured_ball = ball;
  }
  return out;
} catch (const Refused&) {
  throw;
} catch (const std::exception& error) {
  throw Refused(std::string("the palette: ") + error.what());
}

std::vector<tatbot_motion::StationZone> Palette::holder(const std::optional<Pose>& base_from_rinse) const {
  if (!base_from_rinse) return {};
  return tatbot_motion::rinse_zones("rinse_cup", *base_from_rinse, rinse_cup_, rinse_tag_, rinse_height_m_, rinse_diameter_m_,
                                    kRinseFlare, kRinseDeck);
}

Cap Palette::cap(const std::string& slot) const {
  const auto found = caps_.find(slot);
  if (found == caps_.end()) throw Refused("the palette on the rig (" + revision_ + ") has no cap " + slot);
  return found->second;
}

std::optional<Filled> Palette::filled(const std::string& slot) const try {
  const auto said = YAML::LoadFile((fs::path(repo_) / "config/palette_load.yaml").string())["slots"][slot];
  if (!said || !said.IsMap()) return std::nullopt;
  Filled out;
  const auto known = [&](const char* key) { return said[key] && !said[key].IsNull(); };
  if (known("ink")) out.ink = said["ink"].as<std::string>();
  if (out.ink == "none") out.ink.clear();
  if (known("cap_present")) out.present = said["cap_present"].as<bool>();
  if (known("level_lower_bound_m")) out.level_m = said["level_lower_bound_m"].as<double>();
  return out;
} catch (const YAML::Exception& error) {
  throw Refused(std::string("config/palette_load.yaml cannot be read: ") + error.what());
}

void Palette::lowered(const std::string& slot, double level_m) const {
  const auto path = fs::path(repo_) / "config/palette_load.yaml";
  auto text = read_file(path);
  const auto level = YAML::Load(text)["slots"][slot]["level_lower_bound_m"];
  if (!level || !level.IsScalar()) throw std::runtime_error(path.string() + ": no level of " + slot);
  // Only that number: the file is written by hand too, and other readers take no more than its plain form.
  std::size_t at = 0;
  for (int line = level.Mark().line; line > 0; --line) at = text.find('\n', at) + 1;
  at += std::size_t(level.Mark().column);
  if (text.compare(at, level.Scalar().size(), level.Scalar()) != 0) throw std::runtime_error(path.string() + ": cannot find the level of " + slot);
  char number[32];
  std::snprintf(number, sizeof number, "%.6f", level_m);
  text.replace(at, level.Scalar().size(), number);
  tatbot_session::replace_file(path, text);
}

std::optional<std::string> Palette::untouched(const Rig& rig) const try {
  const auto touch = touch_file(rig);
  const auto arm = json::value_to<std::string>(touch.at("arm")), tool = json::value_to<std::string>(touch.at("tool_id"));
  if (arm != rig.arm) return "the touch is the " + arm + " arm's" + kTouchAgain;
  if (!same_machine(rig, tool, rig.fitted.tool_id)) return "the station was touched with " + tool + ", and " + rig.fitted.tool_id + " is fitted" + kTouchAgain;
  const auto then = json::value_to<std::vector<double>>(touch.at("joint_offsets"));
  const Eigen::VectorXd now = rig.fitted.joint_offsets_rad.value_or(Eigen::VectorXd::Zero(rig.model.rest.size()));
  if (Eigen::Index(then.size()) != now.size() ||
      !((Eigen::Map<const Eigen::VectorXd>(then.data(), now.size()) - now).cwiseAbs().maxCoeff() <= 1e-6))
    return std::string("the joint offsets changed since the touch") + kTouchAgain;
  const double tip = (tip_on_mount(rig) - point(touch.at("tcp_m"))).norm();
  if (!(tip <= kTipMoved)) return "the tip moved " + mm(tip) + " since the touch" + kTouchAgain;
  return std::nullopt;
} catch (const std::exception& error) {               // a Refused of touch_file too
  return error.what();
}

Palette::Aim Palette::aimed(const Rig& rig, const Station& fix) const {
  if (const auto why = untouched(rig)) throw Refused(*why);
  try {
    const auto touch = touch_file(rig);
    const Seen then(touch.at("fix")), now(json::parse(fix.record_json));
    const auto refuse = [](const std::string& why) { throw Refused(why + kTouchAgain); };
    if (then.identity != now.identity) refuse("another palette stands there than was touched, or its tag was fitted again");
    if (then.registration != now.registration) refuse("the camera's registration changed since the touch");
    const double shift = (now.ball - then.ball).norm(), turn = std::abs(std::remainder(now.yaw() - then.yaw(), 2.0 * M_PI)),
                 lean = std::acos(std::clamp(now.palette.block<3, 1>(0, 2).dot(then.palette.block<3, 1>(0, 2)), -1.0, 1.0));
    if (!(shift <= kMoved && turn <= kTurned && lean <= kLeaned)) refuse("the palette moved " + mm(shift) + " since the touch of " + then.utc);

    Aim out;
    out.heading = tatbot_motion::json_matrix<3, 3>(touch.at("rotation"));
    Eigen::Vector3d ball = point(touch.at("ball")) + out.heading * (tip_on_mount(rig) - point(touch.at("tcp_m")));
    if (shift > kRepeatM || turn > kRepeatRad || lean > kLeaned) {
      // A shift that the rinse holder shares is the camera's: the palette still stands where it was touched.
      const auto across = [](const Eigen::Vector3d& a, const Eigen::Vector3d& b) { return Eigen::Vector2d((a - b).head<2>()); };
      const bool view = then.rinse && now.rinse &&
          (across(now.ball, then.ball) - across(now.rinse->topRightCorner<3, 1>(), then.rinse->topRightCorner<3, 1>())).norm() <= kRepeatM;
      if (!view) ball.head<2>() += across(now.ball, then.ball);
    }
    const auto* source = touch.if_contains("height_source");
    const auto said = source && source->is_string() ? std::string(source->as_string()) : std::string{};
    const bool measured = said.find("the palette camera") != std::string::npos || said.find("the wrist gauge") != std::string::npos;
    const Eigen::Vector3d seen = fix.ball ? *fix.ball : now.ball;
    if (!(std::abs(ball.z() - seen.z()) <= (measured ? kHeightMeasured : kHeight)))
      throw Refused("the touched ball stands " + mm(ball.z() - seen.z()) + " from the seen one in height: " +
                    (measured ? "touch the station again (tatbot ros calib run --station-only)"
                              : "measure it with the palette camera (tatbot ros calib height). Another touch gives the same height"));

    out.at = fix;
    out.at.record_json.clear();                       // for this goal only: the camera's own is what is known of the palette
    const auto on_palette = shape_.measured_ball.value_or(shape_.frames.at("palette_probe_ball"));
    const Eigen::Vector3d moved = ball - there(fix.base_from_palette, on_palette);
    out.at.base_from_palette.topRightCorner<3, 1>() += moved;
    if (out.at.base_from_rinse) out.at.base_from_rinse->topRightCorner<3, 1>() += moved;
    out.at.ball = ball;
    const Eigen::Vector3d off = 1000.0 * (ball - seen); // station-timeline reads these three
    char said_off[96];
    std::snprintf(said_off, sizeof said_off, "the ball [%.1f, %.1f, %.1f] mm from the overhead fix", off.x(), off.y(), off.z());
    out.said = said_off;
    return out;
  } catch (const Refused&) {
    throw;
  } catch (const std::exception& error) {
    throw Refused(std::string("the station touch cannot be read: ") + error.what() + kTouchAgain);
  }
}
}  // namespace tatbot::native

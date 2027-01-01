#include "scene.hpp"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <boost/json.hpp>
#include "palette.hpp"
#include "tatbot_motion/json_matrix.hpp"
#include "tatbot_motion/median.hpp"
#include "tatbot_session/journal.hpp"
#include "tatbot_session/registered_guard.hpp"
#include "tatbot_session/safety.hpp"

namespace tatbot::native {
namespace fs = std::filesystem;
namespace json = boost::json;
namespace {
constexpr const char* kRoom = "config/sim2/rig-scene-obstacles.yaml";   // the calibrated rig's, when the stack names no other
constexpr int kTravel = 2;                            // Draw.action PHASE_TRAVEL, as the planner numbers its legs
constexpr double kTogether = 2.0, kForgotten = 180.0; // s: turns of the person taken together; then they may have gone

// The file of the room's shapes. none: this arm stands in no room we know. A value that is neither is an error, never "none".
std::optional<std::string> room_file(const Rig& rig) {
  const YAML::Node named = rig.stack["keepouts"];     // the launch has laid `on_rig` over it
  if (!named.IsDefined()) {
    if (!rig.real()) return std::nullopt;             // a fake or simulated arm does not stand where the rig stands
    return kRoom;
  }
  if (named.IsNull()) return std::nullopt;
  if (!named.IsScalar()) throw Refused("stack.yaml keepouts is not a path, nor none");
  std::string text = named.Scalar();
  std::string lower = text;
  for (auto& c : lower) c = char(std::tolower(static_cast<unsigned char>(c)));
  if (lower.empty() || lower == "none" || lower == "null" || lower == "false" || lower == "~") return std::nullopt;
  if (lower == "true") throw Refused("stack.yaml keepouts is not a path, nor none");
  return text;
}

Eigen::Vector3d three(const YAML::Node& node) {
  const auto values = node.as<std::vector<double>>();
  if (values.size() != 3) throw std::invalid_argument("three numbers expected");
  return {values[0], values[1], values[2]};
}

// A file that is named and does not load stops the start: the arm runs with the room it was given, or not at all.
std::vector<tatbot_motion::KeepoutSpec> read_room(const std::string& path, const std::string& arm) {
  try {
    const YAML::Node file = YAML::LoadFile(path);
    if (file["schema"].as<std::string>("") != "tatbot.sim-scene-obstacles/1") throw std::invalid_argument("not a tatbot.sim-scene-obstacles/1 file");
    if (file["frame"].as<std::string>("") != arm + "/base_link") throw std::invalid_argument("its frame is not " + arm + "/base_link");
    // The parts of such a boom follow from the camera's pose. Its list alone would drop them without a word.
    const auto mount = file["overhead_mount"].as<std::string>("post");
    if (mount == "boom") throw std::invalid_argument("session cannot keep off an overhead camera on a boom yet (overhead_mount: boom)");
    if (mount != "post" && mount != "listed") throw std::invalid_argument("overhead_mount " + mount);
    const auto listed = file["obstacles"];             // a room with nothing in it says so with an empty list
    if (!listed.IsDefined() || !listed.IsSequence()) throw std::invalid_argument("it has no list of obstacles");
    std::vector<tatbot_motion::KeepoutSpec> out;
    for (const auto& row : listed) {
      tatbot_motion::KeepoutSpec part;
      part.name = row["id"].as<std::string>();
      part.centre = three(row["center_m"]);
      part.rpy_rad = three(row["rpy_rad"]);
      const auto kind = row["kind"].as<std::string>();
      if (kind == "box") part.dimensions = three(row["size_m"]);
      else if (kind == "cylinder") part.dimensions = tatbot_motion::KeepoutCylinder{row["radius_m"].as<double>(), row["height_m"].as<double>()};
      else throw std::invalid_argument(part.name + " is a " + kind + ", neither box nor cylinder");
      part.safety_margin_m = row["safety_margin_m"].as<double>(0.0);
      if (row["uncertainty_m"]) part.uncertainty_m = row["uncertainty_m"].as<std::vector<double>>();
      out.push_back(std::move(part));
    }
    return out;
  } catch (const std::exception& error) {
    throw Refused("what the arm must not hit: " + path + ": " + error.what());
  }
}

// The palette --------------------------------------------------------------------------------------------------------
Pose place(const json::value& rows) {
  const Pose out = tatbot_motion::json_matrix<4, 4>(rows);
  const Eigen::Matrix3d turn = out.topLeftCorner<3, 3>();
  if (out.row(3) != Eigen::RowVector4d(0, 0, 0, 1) || !turn.isUnitary(1e-3) || turn.determinant() < 0)
    throw std::invalid_argument("a pose that is no turn and place");
  return out;
}

Eigen::Vector3d point(const json::value& row) {
  const auto values = json::value_to<std::vector<double>>(row);
  if (values.size() != 3 || !Eigen::Map<const Eigen::Vector3d>(values.data()).allFinite()) throw std::invalid_argument("a point that is no point");
  return {values[0], values[1], values[2]};
}

// The last one the overhead camera saw, saved by whoever asked it: calibration, or the locate_palette service. Only an arm that
// its own driver moves reads it: the mock and the simulator stand somewhere else. nullopt: no file. Refused: a file that says
// nothing usable, so that a palette stands somewhere and nobody knows where.
std::optional<Station> saved(const Rig& rig) {
  if (rig.hardware != "real" && rig.hardware != "fake") return std::nullopt;
  const char* home = std::getenv("HOME");
  const auto path = fs::path(home ? home : "") / "tatbot-ros/calib" / ("station-guard-" + rig.arm + ".json");
  std::error_code unread;                             // a folder that cannot be read may hold one
  if (fs::status(path, unread).type() == fs::file_type::not_found) return std::nullopt;
  try {
    return Station::parse(tatbot_session::read_file(path), rig.arm);
  } catch (const std::exception& error) {
    throw Refused("nobody knows where the palette stands: " + path.string() + ": " + error.what() + ". `tatbot ros station` measures "
                  "it and writes this file anew. Only if no palette stands there, remove the file");
  }
}
}  // namespace

Station Station::parse(const std::string& record_json, const std::string& arm) {
  const auto record = json::parse(record_json);
  const auto text = [&](const char* key) { return json::value_to<std::string>(record.at(key)); };
  if (text("schema") != "tatbot.station-fix/1" || text("arm") != arm || text("source") != "overhead_tag")
    throw std::invalid_argument("not the overhead camera's tatbot.station-fix/1 for the " + arm);
  Station out;
  out.base_from_palette = place(record.at("base_from_palette"));
  out.ball = point(record.at("ball"));
  if (const auto* rinse = record.as_object().if_contains("rinse"); rinse && !rinse->is_null()) out.base_from_rinse = place(*rinse);
  out.measured_utc = text("measured_utc");
  if (out.measured_utc.size() < 20 || out.measured_utc[10] != 'T') throw std::invalid_argument("measured_utc is no time");
  out.record_json = record_json;
  return out;
}

struct Scene::Impl {
  std::shared_ptr<const Rig> rig;
  tatbot_session::RegisteredGuard guard;
  std::string room = "no room", palette{};            // for the log
  std::optional<Station> known{};
  std::optional<std::string> lost{};
  bool seen = false;                                  // the palette, since read()
  std::string stood_at{};                             // when it stood where it is kept off
  std::vector<std::string> parts{};                   // its, by their names in a refusal
  // The person's bones by when they were seen, and whether each was seen or is the model's guess.
  struct Bone { Eigen::Vector3d at; bool seen; };
  std::map<std::int64_t, std::map<std::string, Bone>> turns{};
  double seen_at = 0.0;

  void keep_off(const Station& station) {
    try {
      const auto fits = Palette::fitted(*rig);
      parts = guard.set_station_from_palette(fits.shape(), station.base_from_palette, station.ball, fits.holder(station.base_from_rinse));
      stood_at = station.measured_utc;
      palette = "the " + fits.revision() + " where it stood at " + stood_at;
    } catch (const std::exception& error) {
      throw Refused(std::string("cannot keep off the palette: ") + error.what());
    }
  }
  // Where nobody saw it since read() it may stand no more: a neck once lay where the palette had stood the day before.
  std::optional<std::string> told(std::optional<std::string> why) const {
    const auto its = [&](const std::string& part) { return why->find(" mm from " + part + ",") != std::string::npos; };
    if (why && !seen && std::any_of(parts.begin(), parts.end(), its))
      *why += ". The overhead camera has not seen the palette since " + stood_at + ", so it counts where it stood then. Lay its sticker "
              "open to the camera, wherever the palette stands now, and start again: a drawing and a scan look for it first, and "
              "`tatbot ros station` measures it at once";
    return why;
  }
};

Scene::Scene(std::shared_ptr<const Rig> rig, const std::optional<Station>& known)
    : impl_(std::make_shared<Impl>(Impl{rig, tatbot_session::RegisteredGuard::from_registered_urdf(
          rig->urdf, rig->kin_spec, rig->model.rest, rig->motion, rig->tool)})) {
  impl_->known = known;
  read();
}

void Scene::read() {
  auto& s = *impl_;
  s.seen = false;
  if (const auto file = room_file(*s.rig)) {
    const auto path = (fs::path(s.rig->repo) / *file).string();   // an absolute one stays as it is
    const auto rows = read_room(path, s.rig->arm);
    s.guard.set_keepouts(tatbot_motion::ObstacleBatch::keepouts(rows, false, path));   // refuses a repeated id and a size not above 0
    s.room = std::to_string(rows.size()) + " shapes of the room (" + fs::path(path).filename().string() + ")";
  }
  s.lost.reset();
  try {
    if (auto file = saved(*s.rig); file && (!s.known || file->measured_utc > s.known->measured_utc)) s.known = std::move(file);
  } catch (const Refused& why) {                      // whoever wrote it knew more than this session, so a place known here is old
    s.lost = why.what();
  }
  if (s.known) s.keep_off(*s.known);
  else if (s.palette.empty()) s.palette = "no palette (none was seen)";   // else one that was handed in still stands there
}

const std::optional<std::string>& Scene::lost() const { return impl_->lost; }
std::optional<std::string> Scene::refusal(const Rows& way, bool with_tool) const {
  return impl_->lost ? impl_->lost : impl_->told(impl_->guard.refusal(way, with_tool, at_probe_));
}
Scene Scene::at_probe() const {
  Scene out = *this;
  out.at_probe_ = true;
  return out;
}
std::optional<std::string> Scene::refusal_in_hops(const Rows& way, const tatbot_motion::LegIds& phase) const {
  for (Eigen::Index from = 0, to; from < phase.size(); from = to) {
    for (to = from + 1; to < phase.size() && phase[to] == phase[from]; ++to) {}
    if (phase[from] != kTravel) continue;             // each hop alone: between two of them the tool is down
    if (auto why = refusal(way.middleRows(from, to - from), true)) return why;
  }
  return std::nullopt;
}
std::optional<std::string> Scene::refusal_hovering(const tatbot_motion::KnotSamples& way, double lowest_m) const {
  return impl_->told(impl_->guard.refusal_hovering(way, impl_->rig->motion.approach_standoff_m, lowest_m));
}
bool Scene::clear(const Joints& q, bool with_tool, double extra_m) const { return impl_->guard.pose_clear(q, with_tool, extra_m); }

void Scene::station(const Station& station) {
  impl_->keep_off(station);
  impl_->seen = true;
  impl_->lost.reset();
  if (!station.record_json.empty()) impl_->known = station;
}
const std::optional<Station>& Scene::station() const { return impl_->known; }

// Each bone where the turns of the last 2 s have its middle, by the ones that saw it when there are any.
void Scene::person(const std::string& body_json, double now) {
  auto& s = *impl_;
  if (!s.rig->world_from_base) return;                // the bones come in the camera's frame
  std::size_t fresh = 0;
  if (!body_json.empty()) {
    const auto body = json::parse(body_json);
    const auto* inner = body.as_object().if_contains("body");
    for (const auto& turn : (inner ? *inner : body).at("turns").as_array()) {
      auto [bones, added] = s.turns.try_emplace(turn.at("stamp_ns").to_number<std::int64_t>());
      if (!added) continue;
      ++fresh;
      s.seen_at = std::max(s.seen_at, now - turn.at("age_s").to_number<double>());
      for (const auto& [name, bone] : turn.at("bones").as_object())
        bones->second[name] = {1e-3 * Eigen::Vector3d(bone.at(0).to_number<double>(), bone.at(1).to_number<double>(), bone.at(2).to_number<double>()),
                               bone.at(3).to_number<double>() > 0.5};
    }
  }
  if (!s.turns.empty() && now - s.seen_at > kForgotten) s.turns.clear();
  else if (!fresh) return;
  tatbot_motion::ObstacleBatch shapes;
  if (!s.turns.empty()) {
    s.turns.erase(s.turns.begin(), s.turns.lower_bound(s.turns.rbegin()->first - std::int64_t(kTogether * 1e9)));
    std::map<std::string, Eigen::Vector3d> bones;
    for (const auto& [name, newest] : s.turns.rbegin()->second) {
      std::vector<double> seen[3], guessed[3];
      for (const auto& [stamp, turn] : s.turns)
        if (const auto bone = turn.find(name); bone != turn.end())
          for (int k = 0; k < 3; ++k) (bone->second.seen ? seen : guessed)[k].push_back(bone->second.at[k]);
      const auto& use = seen[0].empty() ? guessed : seen;
      bones[name] = {tatbot_motion::median_or_zero(use[0]), tatbot_motion::median_or_zero(use[1]), tatbot_motion::median_or_zero(use[2])};
    }
    for (const auto& part : tatbot_session::build_body_shapes(bones, s.rig->world_from_base->inverse())) {
      using Kind = tatbot_motion::ObstacleSpec::Kind;
      const bool post = part.kind == "post";
      auto& shape = shapes.parts.emplace_back(tatbot_motion::ObstacleSpec{part.name, post ? Kind::Post : Kind::Sphere, part.centre,
                                                                         Eigen::VectorXd::Constant(1, part.radius_m)});
      if (post) shape.height = part.length_m, shape.up = part.axis;
    }
  }
  s.guard.set_person(shapes);
}
double Scene::person_gap_m(const Rows& way) const { return impl_->guard.person_gap_m(way); }
const tatbot_session::RegisteredGuard& Scene::guard() const { return impl_->guard; }
std::string Scene::describe() const { return "the arm itself, " + impl_->room + ", " + impl_->lost.value_or(impl_->palette); }
}  // namespace tatbot::native

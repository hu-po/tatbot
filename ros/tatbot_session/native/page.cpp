#include "page.hpp"
#include <algorithm>
#include <thread>
#include <Eigen/Geometry>
#include <tatbot_interfaces/msg/event.hpp>
#include "tatbot_motion/json_matrix.hpp"
#include "tatbot_session/geometry.hpp"
#include "tatbot_session/ready_planner.hpp"

namespace tatbot::native {
namespace json = boost::json;
using Event = tatbot_interfaces::msg::Event;
using End = Moved::End;

namespace {
constexpr double kLook = 0.080;                       // m over the page: both wrist cameras have the stickers in view from there
constexpr double kLookTurn = 25.0 * M_PI / 180.0;     // and see them from more than one side when the tool is turned
constexpr double kFarLook = 0.120;                    // m: more stickers are in view from there
constexpr double kLookRest = 0.5;                     // s: the arm still rings when a way has ended

json::array rows(const Pose& pose) {
  json::array out;
  for (int i = 0; i < 4; ++i) out.push_back(json::array{pose(i, 0), pose(i, 1), pose(i, 2), pose(i, 3)});
  return out;
}
json::array list(const Eigen::VectorXd& values) { return json::array(values.begin(), values.end()); }

std::string source(const Rig& rig) { return rig.stack["page"]["source"].as<std::string>(""); }
bool on_stickers(const Rig& rig) { return source(rig) == "constellation"; }

std::optional<std::string> no_such_page(const Rig& rig) {
  if (on_stickers(rig) && !rig.trim_m.isZero()) return "stack.yaml page.trim moves only a page.source fixed yet";
  if (on_stickers(rig) || source(rig) == "fixed") return std::nullopt;
  return "page.source " + source(rig) + ": there is no such page";
}
std::optional<std::string> no_such_touches(const Rig& rig) {
  const auto touch = rig.stack["touch"];
  if (touch["points"].as<int>(3) == 3) return std::nullopt;
  return "session finds a page with three touches, not " + touch["points"].as<std::string>();
}
bool has_wrist_camera(const Rig& rig) {
  const auto wrist = rig.stack["sensing"]["wrist"].as<std::string>("auto");
  return wrist == "auto" ? rig.real() : wrist != "none";
}

bool gauged(const Rig& rig) { return rig.wrist_gauge && has_wrist_camera(rig); }
bool touches(const Rig& rig) { return rig.stack["touch"]["enabled"].as<bool>(false); }
bool draws(const Job& job) {                          // a scan's skin is touched under every pass by Prober
  return std::any_of(job.ops().begin(), job.ops().end(), [](const auto& op) { return op.kind == "stroke" || op.kind == "stipple"; });
}

json::object page_of(const Job* job) {                // what the program says of its page
  if (job)
    if (const auto program = json::parse(job->program->utf8_document()); program.is_object())
      if (const auto* page = program.as_object().if_contains("page"); page && page->is_object()) return page->as_object();
  return {};
}
// The page as the cameras or stack.yaml put it is skin. Under a gel pad the arm works on the pad's top.
Page padded(Page skin, const Job* job) {
  const double pad = job ? pad_m(*job) : 0.0;
  if (!(pad > 0.0)) return skin;
  skin.base_from_page.topRightCorner<3, 1>() += pad * skin.base_from_page.block<3, 1>(0, 2);
  auto record = skin.record_json.empty() ? json::object{} : json::parse(skin.record_json).as_object();
  record["pad_m"] = pad;
  skin.record_json = json::serialize(record);
  return skin;
}
Wish wish_of(const json::object& page) {
  Wish out;
  if (const auto* heading = page.if_contains("heading_deg"); heading && heading->is_number()) {
    out.heading_rad = heading->to_number<double>() * M_PI / 180.0;
    if (const auto* most = page.if_contains("heading_tolerance_deg")) out.tolerance_rad = most->to_number<double>() * M_PI / 180.0;
  }
  return out;
}

// Where stack.yaml says it lies. The height is nominal, until it is touched.
Page told(const Rig& rig, const Job* job) {
  const auto page = rig.stack["page"], at = page["fixed"][rig.arm];
  if (!at) throw Refused("stack.yaml page.fixed has no page for the " + rig.arm);
  Page out;
  const auto turn = at["rpy"].as<std::vector<double>>(std::vector<double>{0.0, 0.0, 0.0});
  const auto xyz = at["xyz"].as<std::vector<double>>();
  if (xyz.size() != 3 || turn.size() != 3) throw Refused("stack.yaml page.fixed." + rig.arm + ": xyz and rpy are three numbers each");
  out.base_from_page.topLeftCorner<3, 3>() = (Eigen::AngleAxisd(turn[2], Eigen::Vector3d::UnitZ()) *
      Eigen::AngleAxisd(turn[1], Eigen::Vector3d::UnitY()) * Eigen::AngleAxisd(turn[0], Eigen::Vector3d::UnitX())).toRotationMatrix();
  out.base_from_page.topRightCorner<3, 1>() =
      Eigen::Map<const Eigen::Vector3d>(xyz.data()) + out.base_from_page.topLeftCorner<3, 2>() * rig.trim_m;
  const auto own = page_of(job);                      // the program's print, where it says its size
  if (!out.base_from_page.allFinite()) throw Refused("stack.yaml page.fixed." + rig.arm + " is not finite");
  const auto size = [&](const char* key) -> Eigen::Vector2d {
    const auto* said = own.if_contains(key);
    const auto two = said && said->is_array() ? json::value_to<std::vector<double>>(*said) : page[key].as<std::vector<double>>();
    if (two.size() != 2 || !(two[0] > 0.0) || !(two[1] > 0.0)) throw Refused(std::string("page.") + key + " is not a size");
    return {two[0], two[1]};
  };
  out.size_m = size("size_m"), out.clear_m = size("clear_m");
  out.source = "fixed";
  return out;
}

void go(Arm& arm, const Motion& way, const Stopping& stopping) {
  Live live;
  const Moved moved = arm.send(way, {}, live, stopping);
  if (moved.end == End::cancelled) throw Cancelled{};
  if (moved.end == End::latched) throw Latched{moved.why};
  if (!moved.ok()) throw Refused(way.what + ": " + moved.why);
}

// Ready over it, going up first: the tip may stand on the skin. The way is planned before anything moves.
void stand(Arm& arm, const Moves& moves, const Rig& rig, const Page& page, const Stance& stance, const Stopping& stopping, double least_m = 0.0) {
  if (const auto up = moves.off(arm.measured(), page)) go(arm, *up, stopping);
  if ((arm.measured() - stance.q).cwiseAbs().maxCoeff() < 0.001) return;
  const double floor = std::max(least_m, std::min(0.5 * rig.motion.approach_standoff_m + unsure_m(page), 0.5 * stance.height_m));
  for (const auto& way : moves.over_page(arm.measured(), stance.q, page, floor)) go(arm, way, stopping);
}

// Over a page that no touch and no hold has confirmed yet: the cameras read a limb up to 9 mm wrong. Lower when that high is
// out of reach or something hangs there.
Stance high_over(const Moves& moves, const Joints& from, const Page& page, const Rows& drawing_xy, const Wish& wish) {
  for (const double height : {0.060, 0.045}) {
    try {
      return moves.stand(from, page, drawing_xy, wish, height);
    } catch (const Refused&) {
    }
  }
  return moves.stand(from, page, drawing_xy, wish, 0.030);
}

// Over a page seen by a camera that is not where it was calibrated: the skin may stand a hand's breadth higher. As high as the arm
// can: when such a camera put the page 130 mm too low, the pen stood 4 mm in the skin at its first look, 120 mm over that page.
Stance far_over(const Moves& moves, const Joints& from, const Page& page, const Rows& drawing_xy, const Wish& wish) {
  for (const double height : {0.300, 0.250}) {
    try {
      return moves.stand(from, page, drawing_xy, wish, height);
    } catch (const Refused&) {
    }
  }
  return moves.stand(from, page, drawing_xy, wish, 0.200);
}

// What lies on a page that stack.yaml places, a camera never looked: a gel pad the program does not name stands up to 40 mm. A wide
// face waits as high as over stickers, and Toucher takes it down from there under the guard. A pen goes where it is told.
Stance over_told(const Rig& rig, const Moves& moves, const Joints& from, const Page& page, const Rows& drawing_xy, const Wish& wish, bool touched_next) {
  if (!rig.wrist_gauge && touched_next) return high_over(moves, from, page, drawing_xy, wish);
  return moves.stand(from, page, drawing_xy, wish, rig.motion.approach_standoff_m);
}

double turn_between(const Pose& a, const Pose& b) {
  return std::abs(Eigen::AngleAxisd(a.topLeftCorner<3, 3>() * b.topLeftCorner<3, 3>().transpose()).angle());
}

// About the drawing's middle, well inside it: at the corners the tool may not reach.
Rows three_points(const Rig& rig, const Page& page, const Rows& drawing_xy) {
  Eigen::RowVector2d middle(0, 0), half = 0.5 * page.clear_m.transpose();
  if (drawing_xy.rows()) {
    const Eigen::RowVector2d low = drawing_xy.leftCols<2>().colwise().minCoeff(), high = drawing_xy.leftCols<2>().colwise().maxCoeff();
    middle = 0.5 * (low + high), half = 0.5 * (high - low);
  }
  const double s = std::max(0.004, std::min(rig.stack["touch"]["spread_m"].as<double>(0.020), 0.8 * half.minCoeff()));
  Rows out(3, 2);
  out << -s, -s, s, -s, 0.0, s;
  return out.rowwise() + middle;
}

// The page rows of a run, the oldest first.
std::vector<json::object> page_rows(const std::string& ledger, const std::string& arm_name) {
  std::vector<json::object> out;
  for (std::size_t from = 0, to; from < ledger.size(); from = to + 1) {
    to = std::min(ledger.find('\n', from), ledger.size());
    boost::system::error_code torn;                   // a last line the crash cut off
    auto line = json::parse(std::string_view(ledger).substr(from, to - from), torn);
    if (torn || !line.is_object()) continue;
    const auto *event = line.as_object().if_contains("event"), *arm = line.as_object().if_contains("arm"),
               *page = line.as_object().if_contains("page");
    if (event && *event == "page" && page && page->is_object() && (!arm || *arm == json::value(arm_name))) out.push_back(line.as_object());
  }
  return out;
}
// A page that is drawn on lies as it was told, or as its touches fitted it: with those farther apart in height than a known
// paper may be, the pen would ride too deep at one side and in the air at the other.
void lies_flat(const Rig& rig, const Page& page) {
  const auto record = json::parse(page.record_json);
  std::vector<double> heights;
  for (const auto& touch : record.at("touches").as_array()) {
    const auto at = json::value_to<std::vector<double>>(touch.at("contact"));
    heights.push_back((page.base_from_page.inverse() * Eigen::Vector4d(at[0], at[1], at[2], 1))[2]);
  }
  const auto [low, high] = std::minmax_element(heights.begin(), heights.end());
  const double most = YAML::Load(rig.motion_yaml)["touch"]["known_band_m"].as<double>(0.003);
  if (*high - *low <= most) return;
  char why[200];
  std::snprintf(why, sizeof why, "the page leans: its touches lie %.1f mm apart in height, and %.1f may be. Lay it flat, or correct "
                "page.fixed in stack.yaml", (*high - *low) * 1e3, most * 1e3);
  throw Refused(why);
}
std::string source_of(const json::object& row) {
  const auto* source = row.at("page").as_object().if_contains("source");
  return source && source->is_string() ? std::string(source->as_string()) : std::string();
}
}  // namespace

double pad_m(const Job& job) {
  const auto page = page_of(&job);
  const auto* stickers = page.if_contains("constellation");
  const auto* pad = stickers && stickers->is_object() ? stickers->as_object().if_contains("pad") : nullptr;
  return pad && pad->is_object() ? pad->at("thickness_m").to_number<double>() : 0.0;
}

PageFinder::PageFinder(Arm& arm, const Moves& moves, Toucher& toucher, Skinner& skinner, Sheet& sheet, const Eyes& eyes,
                       std::shared_ptr<const Rig> rig)
    : arm_(arm), moves_(moves), toucher_(toucher), skinner_(skinner), sheet_(sheet), eyes_(eyes), rig_(std::move(rig)) {}

std::optional<std::string> PageFinder::refuses(const Job& job) const {
  if (auto why = no_such_page(*rig_)) return why;
  if (auto why = no_such_touches(*rig_)) return why;
  if (!on_stickers(*rig_)) return std::nullopt;
  if (auto why = sheet_.refuses(&job)) return why;
  if (gauged(*rig_)) return skinner_.refuses(job);
  if (draws(job) && !touches(*rig_))                  // the stickers alone put a limb's skin up to 9 mm wrong
    return "nothing finds the skin's height for the " + rig_->fitted.tool_id + ": no wrist camera reads it there, and touch.enabled is off";
  return std::nullopt;
}

Page PageFinder::find(const Job* job, const Rows& drawing_xy, const Rows& left_xy, Run& run, const Stopping& stopping) {
  for (const auto& why : {no_such_page(*rig_), no_such_touches(*rig_), on_stickers(*rig_) ? sheet_.refuses(job) : std::nullopt})
    if (why) throw Refused(*why);
  if (!on_stickers(*rig_)) return by_touch(job, drawing_xy, run, stopping);
  // Set up again after the skin moved: where the first set-up of this drawing put it, on the same stickers. Never the row
  // before this one: each set-up adds its own error.
  const auto before = page_rows(run.ledger(), rig_->arm);
  return by_stickers(job, drawing_xy, left_xy, before.empty() ? "" : json::serialize(before.front()), run, stopping);
}

std::optional<Page> PageFinder::kept(const Job& job, const Rows& drawing_xy, const Rows& left_xy, const std::string& ledger, Run& run,
                                     const Stopping& stopping) {
  const auto saved = page_rows(ledger, rig_->arm);
  if (saved.empty()) return std::nullopt;
  const auto& row = saved.back();
  if (source_of(row) != source(*rig_))
    throw Refused("the run's page was found by " + source_of(row) + ", and stack.yaml now says " + source(*rig_));
  // On skin nothing but the stickers holds the first half in place, so the height is read afresh.
  if (on_stickers(*rig_)) return by_stickers(&job, drawing_xy, left_xy, json::serialize(saved.front()), run, stopping);

  const auto& record = row.at("page").as_object();
  const auto* workspace = row.if_contains("workspace");   // another needle, or the same one calibrated again: touch afresh
  if (!workspace || *workspace != json::value(run.workspace())) return std::nullopt;
  Page page = told(*rig_, &job);
  const auto* used = record.if_contains("used");
  if (!used) throw Refused("the run's page row says no place");
  page.base_from_page = tatbot_motion::json_matrix<4, 4>(*used);
  const auto* plane = record.if_contains("plane");
  page.measured = plane && plane->is_array();
  if (!page.measured && touches(*rig_)) return std::nullopt;   // it was never touched
  rise(run, stopping);
  const auto stance = over_told(*rig_, moves_, arm_.measured(), page, drawing_xy, wish_of(page_of(&job)), touches(*rig_));
  stand(arm_, moves_, *rig_, page, stance, stopping);
  page.seen_at = arm_.now();
  page.record_json = json::serialize(record);
  write(page, page.base_from_page, stance, run);
  return page;
}

// The bridge's nominal page, at the height that three touches find.
Page PageFinder::by_touch(const Job* job, const Rows& drawing_xy, Run& run, const Stopping& stopping) {
  Page page = padded(told(*rig_, job), job);
  const Pose nominal = page.base_from_page;
  Wish wish = wish_of(page_of(job));
  auto stance = over_told(*rig_, moves_, arm_.measured(), page, drawing_xy, wish, !job || touches(*rig_));   // Refused before anything moves
  rise(run, stopping);
  stand(arm_, moves_, *rig_, page, stance, stopping);
  // stack.yaml's switch is for draws. A person who asks for the page to be touched gets it touched. A scan's touches are
  // Prober's: only he knows whether the probe has a picture.
  if (!job || (touches(*rig_) && draws(*job))) {
    touch(page, drawing_xy, stance, run, stopping);
    if (job && draws(*job)) lies_flat(*rig_, page);
    wish.kept = stance;                               // the page moved by millimetres: the same posture over it
    stance = moves_.stand(arm_.measured(), page, drawing_xy, wish, rig_->motion.approach_standoff_m);
    stand(arm_, moves_, *rig_, page, stance, stopping);
  }
  page.seen_at = arm_.now();
  write(page, nominal, stance, run);
  return page;
}

// From above, then from close by, then the skin's height under the pen: each step only as near as the one before allows.
Page PageFinder::by_stickers(const Job* job, const Rows& drawing_xy, const Rows& left_xy, const std::string& before, Run& run,
                             const Stopping& stopping) {
  const auto own = page_of(job);
  const auto stays = [&run](const std::string& why) { run.event(Event::KIND_PAGE, why); };
  rise(run, stopping);
  for (const auto& way : moves_.clear_view(arm_.measured(), stays)) go(arm_, way, stopping);
  Page page = sheet_.place(job, arm_.now(), run, arm_.standing(stopping), before);
  moves_.limb().lies(padded(page, job));
  Wish wish = wish_of(own);

  const double seen = arm_.now();
  const bool astray = sheet_.overhead_off;            // a person said to go on with a camera that was pushed
  // What stands in the way of that page may be far from where the sheet truly lies: then the camera is what has to be put right.
  const auto there = [&](const auto& go_there) {
    try {
      return go_there();
    } catch (const Refused& why) {
      if (!astray) throw;
      throw Refused(std::string(why.what()) + ". The overhead camera is not where it was calibrated, so the sheet may lie elsewhere: measure "
                    "where that camera stands (tatbot ros register), then draw again");
    }
  };
  Stance stance = there([&] {
    return astray ? far_over(moves_, arm_.measured(), padded(page, job), drawing_xy, wish)
                  : high_over(moves_, arm_.measured(), padded(page, job), drawing_xy, wish);
  });
  Lies lies = sheet_.lies(seen);                      // the arm hides nothing: what the camera cannot tell now nobody can
  for (const double until = arm_.now() + 2.0; lies == Lies::not_seen && arm_.now() < until; lies = sheet_.lies(seen)) {
    if (stopping()) throw Cancelled{};                // planning may have been quicker than the camera
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  if (lies == Lies::moved) throw SetUpAgain{"the sheet moved before the arm was over it"};
  if (lies == Lies::not_seen) throw SetUpAgain{"the sheet went out of the overhead camera's sight before the arm was over it"};
  if (astray && !has_wrist_camera(*rig_))
    throw Refused("the overhead camera is not where it was calibrated, and no wrist camera is calibrated that could place the page. "
                  "Measure where the overhead camera stands (tatbot ros register), then draw again");
  there([&] { stand(arm_, moves_, *rig_, padded(page, job), stance, stopping, astray ? 0.8 * stance.height_m : 0.0); });
  if (astray) {                                       // nothing goes lower before the wrist cameras have found the page from up there
    page = look(page, stance, stance.height_m, run, stopping);
    moves_.limb().lies(padded(page, job));
    wish.kept = stance;
    stance = moves_.stand(arm_.measured(), padded(page, job), drawing_xy, wish, kFarLook);
    stand(arm_, moves_, *rig_, padded(page, job), stance, stopping);
  }
  if (has_wrist_camera(*rig_)) page = look(page, stance, astray ? kFarLook : kLook, run, stopping);
  page = padded(page, job);
  moves_.limb().lies(page);
  const Pose camera = page.base_from_page;
  if (!job) {                                         // a person looks where it is: the cameras go on seeing the sheet
    write(page, camera, stance, run);
    for (const auto& way : moves_.clear_view(arm_.measured(), stays)) go(arm_, way, stopping);
    return page;
  }

  wish.kept = stance;
  stance = high_over(moves_, arm_.measured(), page, drawing_xy, wish);   // the look moved the page
  stand(arm_, moves_, *rig_, page, stance, stopping);
  if (draws(*job) && gauged(*rig_)) {
    page = skinner_.fit(page, drawing_xy, left_xy, [this](double since) { return sheet_.lies(since); }, run, stopping);
  } else if (draws(*job)) {
    touch(page, drawing_xy, stance, run, stopping);
    lies_flat(*rig_, page);
  }
  if (draws(*job)) {                                  // on the skin as it is now, the whole drawing must still be in reach
    wish.kept = stance;
    const Stance last = moves_.stand(arm_.measured(), page, drawing_xy, wish, rig_->motion.approach_standoff_m);
    if (turn_between(last.heading, stance.heading) > 0.02) stand(arm_, moves_, *rig_, page, last, stopping);   // a curved skin leans the pen
    stance = last;
  }
  write(page, camera, stance, run);
  return page;
}

// Out along the pen, unless the arm is as good as at rest.
void PageFinder::rise(Run& run, const Stopping& stopping) {
  const Pose tip = arm_.tip();
  if (near_rest(arm_, *rig_) || (risen_ && (tip - *risen_).topRightCorner<3, 1>().norm() < 0.002)) return;
  const Eigen::Vector3d out = -tip.block<3, 1>(0, 2);
  const double metres = YAML::Load(rig_->motion_yaml)["approach"]["withdraw_m"].as<double>(0.030);
  std::string why;
  for (const double part : {1.0, 0.5}) {
    try {
      const auto up = moves_.lift(arm_.measured(), out, part * metres);
      go(arm_, up, stopping);
      risen_ = arm_.tip();
      run.event(Event::KIND_PAGE, "went up along the pen first: the tip may have stood on the skin");
      return;
    } catch (const Refused& no) {
      if (why.empty()) why = no.what();
    }
  }
  throw Refused("the tip may stand on the skin and cannot go up: " + why);
}

Page PageFinder::look(const Page& rough, const Stance& stance, double height_m, Run& run, const Stopping& stopping) {
  std::vector<wrist::Role> cameras;
  std::string why;
  for (const auto camera : {wrist::Role::wrist_1, wrist::Role::wrist_2}) {
    try {
      base_from_camera(*rig_, camera, arm_.tip());
      cameras.push_back(camera);
    } catch (const Refused& no) {                     // the second camera only adds views
      if (why.empty()) why = no.what();
    }
  }
  if (cameras.empty() && rig_->wrist_gauge) throw Refused(why);

  std::vector<wrist::FramePtr> frames;
  std::vector<Pose> tips;
  int views = 0;
  for (const double turn : {0.0, kLookTurn, -kLookTurn}) {
    if (cameras.empty()) break;
    Pose from = tatbot_session::tool_down_pose(rough.base_from_page, {0.0, 0.0}, height_m, stance.heading);
    from.topLeftCorner<3, 3>() *= Eigen::AngleAxisd(turn, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    std::optional<Motion> way;
    try {
      way = moves_.travel(arm_.measured(), from);
    } catch (const Refused&) {                        // a view less: the others may do
      continue;
    }
    go(arm_, *way, stopping);
    ++views;
    const double rest = arm_.now() + kLookRest;
    for (const auto camera : std::vector(cameras)) {
      wrist::FramePtr frame;
      std::optional<Joints> q;
      for (double after = rest; !q; after = frame->exposed_from) {   // the arm's way is known for a second: an older picture has no place
        frame = camera == wrist::Role::wrist_1 ? eyes_.need(camera, after, stopping) : eyes_.frame(camera, after, wrist::patience_s, stopping);
        if (stopping()) throw Cancelled{};
        if (!frame) break;
        if (q = arm_.at(frame->joints_at()); q) continue;
        arm_.measured();                              // throws when nobody hears where the arm stands
        if (arm_.now() - rest < wrist::patience_s) continue;
        if (camera == wrist::Role::wrist_1) throw SetUpAgain{wrist::late};
        break;
      }
      if (!q) {
        cameras.pop_back();                           // wrist_2, the last: it only adds views
        run.event(Event::KIND_PAGE, "goes on without the other wrist camera's views: " + eyes_.why(camera));
        continue;
      }
      frames.push_back(frame);
      tips.push_back(rig_->kin->fk(*q));
    }
  }
  run.event(Event::KIND_PAGE, "looked at the stickers from " + std::to_string(views) + " places, " + std::to_string(frames.size()) +
                                  " wrist pictures" + (frames.empty() ? ": the overhead camera alone places the page" : ""));
  return sheet_.refine(rough, frames, tips, run);
}

void PageFinder::touch(Page& page, const Rows& drawing_xy, const Stance& stance, Run& run, const Stopping& stopping) {
  const Pose told = page.base_from_page;
  const Rows points = three_points(*rig_, page, drawing_xy);
  const auto found = toucher_.page_points(page, points, stance.heading, run, stopping);
  json::array touches;
  Eigen::MatrixX3d contacts(points.rows(), 3);
  for (Eigen::Index i = 0; i < points.rows(); ++i) {
    const auto& at = found[std::size_t(i)];
    contacts.row(i) = at.contact.block<3, 1>(0, 3).transpose();
    touches.push_back({{"xy", {points(i, 0), points(i, 1)}}, {"tcp", rows(rig_->kin->fk(at.q))}, {"q", list(at.q)},
                       {"contact", list(contacts.row(i).transpose())}, {"method", "force"}});
  }
  Eigen::Vector3d up = told.block<3, 1>(0, 2);
  double d = -(contacts * up).mean();                 // the page's own tilt, at the height the touches found
  if (rig_->stack["touch"]["fit_tilt"].as<bool>(false)) std::tie(up, d) = tatbot_session::fit_plane(contacts, up);
  page.base_from_page = tatbot_session::touched_page(told, up, d);
  page.measured = true;
  auto record = page.record_json.empty() ? json::object{} : json::parse(page.record_json).as_object();
  record["plane"] = json::array{up.x(), up.y(), up.z(), d};
  record["touches"] = std::move(touches);
  page.record_json = json::serialize(record);
  char said[160];
  std::snprintf(said, sizeof said, "touched the page %+.2f mm from where it was told to be, the contacts within %.2f mm",
                (page.base_from_page - told).block<3, 1>(0, 3).dot(up) * 1e3,
                ((contacts * up).maxCoeff() - (contacts * up).minCoeff()) * 1e3);
  run.event(Event::KIND_PAGE, said);
}

// What the sheet and the skin wrote of themselves stays. `used` is what everybody else reads.
void PageFinder::write(Page& page, const Pose& seen, const Stance& stance, Run& run) const {
  auto record = page.record_json.empty() ? json::object{} : json::parse(page.record_json).as_object();
  if (!record.contains("source")) record["source"] = page.source;
  if (!record.contains("plane")) record["plane"] = nullptr;
  if (!record.contains("touches")) record["touches"] = json::array{};
  record["setup_index"] = page_rows(run.ledger(), rig_->arm).size();
  record["camera_at_setup"] = rows(seen);
  record["used"] = rows(page.base_from_page);
  record["ready"] = {{"q", list(stance.q)}, {"heading", rows(stance.heading)},
                     {"yaw_rad", tatbot_session::heading_yaw(page.base_from_page, stance.heading)}};
  page.record_json = json::serialize(record);
  moves_.limb().lies(page);
  run.file("page.json", tatbot_session::artifact_json(json::value(std::move(record))));
}
}  // namespace tatbot::native

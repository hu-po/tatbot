#include "run.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#include <unistd.h>
#include <boost/asio/connect.hpp>
#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/udp.hpp>
#include <rclcpp/rclcpp.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include "names.hpp"
#include "recording.hpp"
#include "session_publisher.hpp"
#include "sha256.hpp"

namespace tatbot::native {
namespace fs = std::filesystem;
namespace json = boost::json;
using Event = tatbot_interfaces::msg::Event;
using Trajectory = trajectory_msgs::msg::JointTrajectory;
using tatbot_session::append_log, tatbot_session::read_file, tatbot_session::replace_file;

namespace {
constexpr const char* kDesignArc = "design_page";     // arc_m counts along the design as programmed, wherever the sheet lies
double unix_now() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
double milliseconds(double seconds) { return std::round(seconds * 1e3) / 1e3; }

std::string clock_text(double at, const char* format, bool local = false) {
  const std::time_t whole = std::time_t(std::floor(at));
  std::tm parts{};
  local ? localtime_r(&whole, &parts) : gmtime_r(&whole, &parts);
  char text[64];
  std::strftime(text, sizeof text, format, &parts);
  return text;
}
std::string iso(double at) {
  char tail[8];
  std::snprintf(tail, sizeof tail, ".%03dZ", int((at - std::floor(at)) * 1000.0));
  return clock_text(at, "%Y-%m-%dT%H:%M:%S") + tail;
}

std::string environment(const char* name) {
  const char* value = std::getenv(name);
  return value ? value : "";
}
std::string word(const json::object& row, const char* key) {
  const auto* value = row.if_contains(key);
  return value && value->is_string() ? std::string(value->as_string().c_str()) : "";
}

// As ros/tatbot_description/tatbot_description/names.py bag_topics has them, and the goals as they were sent.
std::vector<std::string> recorded(const std::string& arm) {
  const std::string probe = "/tatbot/ultrasound/", above = "/tatbot/overhead/";
  return {names::joint_states, "/tf", "/tf_static", "/robot_description", names::events, names::safety, names::page, names::head,
          names::stickers_above, names::draw + "/_action/feedback", names::controller_state(arm),
          names::trajectory(arm) + "/_action/feedback", names::trajectory(arm) + "/_action/status", names::safety_states(arm),
          names::end_effector(arm), names::goals, names::probe_status, probe + "lines", probe + "geometry", probe + "volume",
          names::probe_bones, names::probe_profiles, above + "image", above + "depth", above + "info"};
}
}  // namespace

struct Run::Impl {
  struct Last { std::string event; double arc_m = 0.0; };   // an op's last row: how far it got, and where the pen goes on
  std::shared_ptr<const Rig> rig;
  std::shared_ptr<tatbot_session::Publisher> events;
  rclcpp::Clock::SharedPtr clock;
  std::string workflow, id, program;
  fs::path path, index;
  std::string dir;
  double opened = 0.0, epoch = 0.0;                   // epoch: what the simulator's clock is counted from
  mutable std::recursive_mutex mutex;
  std::map<std::string, Last> last;
  std::vector<std::string> strokes;                   // the program's, or a scan's passes: no change of tool and no dip
  bool scans = false;
  std::unique_ptr<tatbot_session::Bag> bag;
  rclcpp::CallbackGroup::SharedPtr goals_group;
  rclcpp::Subscription<Trajectory>::SharedPtr goals;
  bool closed = false;

  double session_now() const {
    return rig->simulated() ? clock->now().nanoseconds() * 1e-9
                            : std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  std::string ledger() const { return (path / "ledger.jsonl").string(); }
  // How far the whole run is, what an earlier goal drew too: the kiosk and `tatbot ros draw --progress` read these words.
  std::string drawn() const {
    const auto done = std::count_if(strokes.begin(), strokes.end(), [this](const std::string& op) {
      const auto at = last.find(op);
      return at != last.end() && at->second.event == "done";
    });
    return std::to_string(done) + " of " + std::to_string(strokes.size()) + (scans ? " passes done" : " strokes done");
  }

  void log(const std::string& kind, const json::object& more) {
    json::object row{{"t", iso(unix_now())}, {"kind", kind}};
    for (const auto& item : more) row[item.key()] = item.value();
    append_log(path / "run.jsonl", json::serialize(row) + "\n");
  }
  void index_row(const std::string& status, const json::object& more) {
    json::object row{{"schema_version", 1}, {"run_id", id}, {"workflow", workflow}, {"node", rig->node}, {"dir", dir},
                     {"status", status}, {"t", iso(unix_now())}};
    for (const auto& item : more) row[item.key()] = item.value();
    append_log(index, json::serialize(row) + "\n");
  }
  void meta(const std::function<void(json::object&)>& change) const {
    const auto file = path / "meta.json";
    auto doc = json::parse(read_file(file)).as_object();
    change(doc);
    replace_file(file, tatbot_session::artifact_json(doc));
  }
  void remember(const json::object& row) {
    const auto event = word(row, "event"), op = word(row, "op");
    if (op.empty() || word(row, "arm") != rig->arm) return;
    if (event != "sent" && event != "aborted" && event != "done" && event != "skipped") return;
    Last now{event, 0.0};
    if (event == "aborted" && word(row, "arc_frame") == kDesignArc) {   // an older run's arc is not the design's
      boost::system::error_code none;
      if (const auto* arc = row.if_contains("arc_m")) now.arc_m = arc->to_number<double>(none);
      if (none || !std::isfinite(now.arc_m) || now.arc_m < 0.0) now.arc_m = 0.0;
    }
    last[op] = now;
  }
  json::object workspace() const {                    // which needle and calibration a page was measured with
    json::object out{{"tool_id", rig->fitted.tool_id}, {"section", rig->fitted.workspace_section}, {"nominal", rig->fitted.nominal}};
    if (const auto& tip = rig->fitted.tip_m) out["tip_m"] = {(*tip)[0], (*tip)[1], (*tip)[2]};
    if (rig->fitted.measured_reach_mm) out["measured_reach_mm"] = *rig->fitted.measured_reach_mm;
    if (const auto& offsets = rig->fitted.joint_offsets_rad) out["joint_offsets_rad"] = json::value_from(std::vector<double>(offsets->begin(), offsets->end()));
    return out;
  }
  void create();
  void resume();
  void log_goals(rclcpp::Node& node);
};

// Every goal as it was sent, where session.goal_log asks for it: the simulator's record of a run takes its drawing times from
// them. The callback holds nothing of the run, for a goal may still come in while the run closes.
void Run::Impl::log_goals(rclcpp::Node& node) {
  goals_group = node.create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  rclcpp::SubscriptionOptions own;
  own.callback_group = goals_group;
  goals = node.create_subscription<Trajectory>(names::goals, 50, [file = path / "goals.jsonl", clock = clock](const Trajectory& goal) {
    json::array t, q, qd;
    for (const auto& point : goal.points) {
      t.push_back(rclcpp::Duration(point.time_from_start).seconds());
      q.push_back(json::value_from(point.positions)), qd.push_back(json::value_from(point.velocities));
    }
    boost::system::error_code none;
    const auto tag = json::parse(goal.header.frame_id, none);
    json::object row{{"op", !none && tag.is_object() ? word(tag.as_object(), "op") : ""}, {"tag", goal.header.frame_id},
                     {"stamp", clock->now().seconds()}, {"start", rclcpp::Time(goal.header.stamp).seconds()}};
    row["t"] = std::move(t), row["q"] = std::move(q), row["qd"] = std::move(qd);
    try {
      append_log(file, json::serialize(row) + "\n");
    } catch (const std::exception& full) {
      RCLCPP_ERROR(rclcpp::get_logger("tatbot_session"), "goal log: %s", full.what());
    }
  }, own);
}

void Run::Impl::create() {
  const auto parent = fs::path(rig->runs) / workflow;
  fs::create_directories(parent);
  std::random_device random;
  do {                                                // one folder, ours alone
    char four[8];
    std::snprintf(four, sizeof four, "%04x", random() & 0xffffu);
    id = clock_text(opened, "%Y%m%dT%H%M%SZ") + "-" + rig->node + "-" + four;
    path = parent / id;
  } while (!fs::create_directory(path));
  dir = path.string();
  const std::string& arm = rig->arm;
  const auto tip = rig->fitted.tip_m.value_or(Eigen::Vector3d::Zero());
  json::object fitted{{"tool", rig->fitted.tool_id}, {"tcp", {{"frame", rig->fitted.tip_frame}, {"xyz", {tip[0], tip[1], tip[2]}}}}};
  if (const auto adopted = rig->stack["registration"][arm]; adopted && adopted.IsScalar() && rig->world_from_base)
    fitted["registration_sha256"] = tatbot_motion::sha256_hex(read_file(adopted.Scalar()));
  json::value revision;                               // the build, as the launch says it. null: not from a deploy
  if (const auto built = setting(rig->stack, {"runs", "revision"}); built && built.IsMap())
    revision = {{"sha", built["sha"].as<std::string>()}, {"dirty", built["dirty"].as<bool>()}};
  const json::array argv{"tatbot_session", workflow, arm};
  // Each of these has a reader: `tatbot logs`, the history, the reports, the simulator's comparison with the rig.
  const json::object doc{{"schema_version", 1}, {"run_id", id}, {"workflow", workflow}, {"status", "running"}, {"exit_code", nullptr},
      {"started_at", iso(opened)}, {"ended_at", nullptr}, {"duration_s", nullptr}, {"node", {{"hostname", rig->node}, {"pid", getpid()}}},
      {"cmd", {{"argv", argv}}}, {"revision", revision}, {"hardware", rig->hardware},
      {"page_source", rig->stack["page"]["source"].as<std::string>("")}, {"arms", {{arm, fitted}}}};
  replace_file(path / "meta.json", tatbot_session::artifact_json(doc));
  index_row("running", {{"started_at", iso(opened)}, {"pid", getpid()}});
  std::ofstream(path / "console.log").close();
  const auto link = parent / (".latest." + id);
  std::error_code none;                               // a convenience: no run fails for want of it
  fs::create_directory_symlink(id, link, none);
  fs::rename(link, parent / "latest", none);
  log("run.start", {{"workflow", workflow}, {"argv", argv}});
  if (!program.empty()) replace_file(path / "program.json", tatbot_session::artifact_json(json::parse(program)));
}

void Run::Impl::resume() {
  // It runs again, in this process. The readers tell a live run from a crashed one by the process it names and by when that
  // started: the run's own start may lie before the machine's last boot.
  meta([&](json::object& doc) {
    doc["status"] = "running", doc["resumed_at"] = iso(opened);
    for (const char* end : {"exit_code", "ended_at", "duration_s", "outcome"}) doc[end] = nullptr;
    if (!doc["node"].is_object()) doc["node"] = json::object{};
    doc["node"].as_object()["pid"] = getpid();
  });
  index_row("running", {{"started_at", iso(opened)}, {"pid", getpid()}, {"exit_code", nullptr}, {"ended_at", nullptr}, {"duration_s", nullptr}});
  log("run.resume", {{"argv", json::array{workflow, id}}});
  json::parse_options lenient;                        // the Python session wrote NaN. No row may be lost for one
  lenient.allow_infinity_and_nan = true;
  lenient.numbers = json::number_precision::precise;  // to the last bit: rounded past a repeated point, the arc skips its fade
  std::istringstream rows(tatbot_session::ledger_snapshot(ledger()));
  for (std::string line; std::getline(rows, line);) {
    boost::system::error_code torn;                   // a crash in the middle of a row
    const auto row = json::parse(line, torn, {}, lenient);
    if (!torn && row.is_object()) remember(row.as_object());
  }
}

std::string Run::saved(const Rig& rig, const std::string& id) {
  const auto parent = fs::path(rig.runs) / "ros-draw";
  std::error_code none;
  if (id.empty() || id.find('/') != std::string::npos || id[0] == '.' || !fs::is_directory(parent / id, none))
    throw Refused("no run " + id + " under " + parent.string());
  if (fs::is_symlink(parent / id, none))              // `latest`: its rows would be written in that name
    throw Refused(id + " is run " + fs::read_symlink(parent / id, none).filename().string() + ": resume it by that name");
  try {
    return read_file(parent / id / "program.json");
  } catch (const std::runtime_error&) {
    throw Refused("run " + id + " has no program.json to go on with");
  }
}

Run::Run(const rclcpp::Node::SharedPtr& node, std::shared_ptr<tatbot_session::Publisher> events, std::shared_ptr<const Rig> rig,
         const std::string& workflow, const Job* job)
    : impl_(std::make_unique<Impl>()) {
  auto& s = *impl_;
  s.rig = rig;
  s.events = std::move(events);
  s.clock = node->get_clock();
  s.workflow = workflow;
  s.opened = unix_now();
  s.epoch = rig->stack["sim"]["epoch_utc"].as<double>(0.0);
  s.index = fs::path(rig->runs) / "index.jsonl";
  if (job) {
    s.program = job->program->utf8_document();
    for (const auto& op : job->ops())
      if (op.kind != "dip" && op.kind != "tool_change") s.strokes.push_back(op.id), s.scans |= op.kind == "probe_fan";
  }
  if (job && job->resume) {
    s.id = job->run_id;
    s.path = fs::path(rig->runs) / workflow / s.id;
    s.dir = s.path.string();
    s.resume();
  } else {
    s.create();
  }
  try {
    const auto stack = fs::path(rig->stack_path).parent_path();
    s.log("stack_run", {{"stack_run", stack.filename().string()}, {"stack_dir", stack.string()}});   // the driver's flight log
    replace_file(s.path / "motion.yaml", rig->motion_yaml);
    s.bag = tatbot_session::start_run_bag(s.dir, recorded(rig->arm), [&s] { return s.events->subscribers(); },
        [&s] { return s.session_now(); });
    s.events->record(s.bag->tail());
    if (rig->stack["session"]["goal_log"].as<bool>(false)) s.log_goals(*node);
    if (job) event(Event::KIND_RUN_START, s.id + " " + std::to_string(job->ops().size()) + " ops, " + s.drawn() + ", arms ['" + rig->arm +
                                              "'] motion.yaml " + tatbot_motion::sha256_hex(rig->motion_yaml).substr(0, 12));
  } catch (...) {
    try {
      finish("fail", 1);
    } catch (...) {
    }
    throw;
  }
}
Run::~Run() {
  try {
    finish("fail", 1);
  } catch (...) {                                     // it may run while something is thrown already
  }
}

const std::string& Run::id() const { return impl_->id; }
const std::string& Run::dir() const { return impl_->dir; }

void Run::event(const std::string& kind, const std::string& text, const std::string& op) {
  auto& s = *impl_;
  std::lock_guard lock(s.mutex);
  const std::string arm = kind == Event::KIND_RUN_START ? "" : s.rig->arm;
  const auto line = s.events->emit_event(arm, kind, op, s.id, text);
  try {
    append_log(s.path / "console.log", clock_text(unix_now(), "%H:%M:%S ", true) + line + "\n");
    s.log("ros_event", {{"arm", arm}, {"event", kind}, {"op", op}, {"text", text}});
  } catch (const std::exception& full) {              // only a row of the ledger is worth stopping a drawing for
    RCLCPP_ERROR(rclcpp::get_logger("tatbot_session"), "run log: %s", full.what());
  }
}

void Run::row(const std::string& event, const std::string& op, std::optional<std::size_t> index, std::optional<double> arc_m,
              const json::object& more) {
  auto& s = *impl_;
  std::lock_guard lock(s.mutex);
  const double clock = s.session_now();
  // Rerun sorts by `t`: Unix time, in the simulator too.
  json::object row{{"t", tatbot_session::ledger_utc(s.rig->simulated() ? clock + s.epoch : unix_now())},
                   {"t_clock", tatbot_session::ledger_clock(clock)}, {"event", event}, {"arm", s.rig->arm}};
  if (!op.empty()) row["op"] = op;
  if (index) row["index"] = std::int64_t(*index);
  if (arc_m) row["arc_frame"] = kDesignArc, row["arc_m"] = *arc_m;   // unrounded: the pen goes on there
  for (const auto& item : more) row[item.key()] = item.value();
  if (event == "page") row["workspace"] = s.workspace();
  tatbot_session::append_ledger(s.ledger(), tatbot_session::ledger_json(row) + "\n");
  s.remember(row);
  const auto reason = word(more, "reason");
  if (event == "done") this->event(Event::KIND_OP_DONE, (reason.empty() ? "" : reason + " after it was drawn, ") + s.drawn(), op);
  if (event == "aborted") {
    char at[48];
    std::snprintf(at, sizeof at, " at arc %.1f mm", arc_m.value_or(0.0) * 1e3);
    this->event(Event::KIND_OP_ABORTED, (reason.empty() ? "stopped" : reason) + at, op);
  }
}

void Run::file(const std::string& name, const std::string& text) {
  std::lock_guard lock(impl_->mutex);
  const auto path = impl_->path / name;
  fs::create_directories(path.parent_path());
  replace_file(path, text);
}
json::object Run::workspace() const { return impl_->workspace(); }
std::string Run::ledger() const { return tatbot_session::ledger_snapshot(impl_->ledger()); }
std::string Run::status(const std::string& op) const {
  std::lock_guard lock(impl_->mutex);
  const auto found = impl_->last.find(op);
  return found == impl_->last.end() ? "" : found->second.event;
}
double Run::arc(const std::string& op) const {
  std::lock_guard lock(impl_->mutex);
  const auto found = impl_->last.find(op);
  return found == impl_->last.end() ? 0.0 : found->second.arc_m;
}
tatbot_session::DrawReport Run::report(const Job& job) const {
  std::lock_guard lock(impl_->mutex);
  tatbot_session::DrawReport out;
  out.run_id = impl_->id, out.run_dir = impl_->dir;
  for (const auto& [op, at] : impl_->last) out.done += at.event == "done", out.skipped += at.event == "skipped";
  for (const auto& op : job.ops())                    // the ones a person will be asked about
    if (const auto at = impl_->last.find(op.id); at != impl_->last.end() && at->second.event == "sent" && op.kind != "dip" && op.kind != "tool_change")
      out.uncertain.push_back(op.id);
  return out;
}

void Run::finish(const std::string& status, int exit_code) {
  auto& s = *impl_;
  std::lock_guard lock(s.mutex);
  if (std::exchange(s.closed, true)) return;
  if (s.bag) s.bag->stop();
  const double ended = unix_now();
  double took = milliseconds(ended - s.opened);
  s.meta([&](json::object& doc) {
    if (doc.contains("resumed_at")) {                 // from its own start, as ended_at says
      std::tm start{};
      const std::string began = word(doc, "started_at");
      if (const char* part = ::strptime(began.c_str(), "%Y-%m-%dT%H:%M:%S", &start))
        took = milliseconds(ended - double(::timegm(&start)) - std::strtod(part, nullptr));
    }
    doc["status"] = status, doc["outcome"] = status, doc["exit_code"] = exit_code;
    doc["ended_at"] = iso(ended), doc["duration_s"] = took;
  });
  s.log("run.end", {{"status", status}, {"exit_code", exit_code}, {"duration_s", took}});
  s.index_row(status, {{"exit_code", exit_code}, {"ended_at", iso(ended)}, {"duration_s", took}});
}

// The lamp ---------------------------------------------------------------------------------------------------------------
using Udp = boost::asio::ip::udp;
struct Light::Impl {
  std::function<json::object()> facts;
  boost::asio::io_context io;
  Udp::socket lamp{io};
  std::mutex mutex;
  std::condition_variable wake;
  bool closing = false;
  std::thread thread;

  // Where the light service listens: TATBOT_LIGHT_ADDR as host:port, else on the real arm's own node. "" is nobody: a fake
  // arm lights no lamp.
  static std::pair<std::string, std::string> address(const Rig& rig) {
    const auto named = environment("TATBOT_LIGHT_ADDR");
    if (const auto colon = named.rfind(':'); colon != std::string::npos) return {named.substr(0, colon), named.substr(colon + 1)};
    if (!rig.real()) return {};
    return {"127.0.0.1", json::serialize(json::parse(read_file(fs::path(rig.repo) / "config/lights.json")).at("service").at("port"))};
  }
  void find(const Rig& rig) {
    const auto [host, port] = address(rig);
    if (host.empty()) return;
    boost::asio::connect(lamp, Udp::resolver(io).resolve(Udp::v4(), host, port));
    lamp.non_blocking(true);
    thread = std::thread([this] { run(); });
  }
  void tell(const char* key, json::value value) {
    json::object said{{"schema", "tatbot.light/1"}, {"op", "facts"}, {"source", "session"}, {key, std::move(value)}};
    if (said.contains("facts")) said["ttl_s"] = 2.0;
    boost::system::error_code missed;
    lamp.send(boost::asio::buffer(json::serialize(said)), 0, missed);
  }
  void run() {
    std::unique_lock lock(mutex);
    while (!wake.wait_for(lock, std::chrono::milliseconds(100), [this] { return closing; })) {
      try {
        tell("facts", facts());
      } catch (const std::exception&) {               // one report missed
      }
    }
    tell("bye", true);
  }
};

Light::Light(std::shared_ptr<const Rig> rig, std::function<json::object()> facts) : impl_(std::make_unique<Impl>()) {
  impl_->facts = std::move(facts);
  try {
    impl_->find(*rig);
  } catch (const std::exception& why) {               // no lamp is a reason not to draw
    RCLCPP_WARN(rclcpp::get_logger("tatbot_session"), "nobody tells the lamp what the session does: %s", why.what());
  }
}
Light::~Light() {
  if (!impl_->thread.joinable()) return;
  {
    std::lock_guard lock(impl_->mutex);
    impl_->closing = true;
  }
  impl_->wake.notify_all();
  impl_->thread.join();
}
}  // namespace tatbot::native

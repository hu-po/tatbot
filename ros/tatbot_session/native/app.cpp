#include "app.hpp"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <map>
#include <mutex>
#include <thread>
#include "draw_progress.hpp"
#include <std_msgs/msg/string.hpp>
#include "machine_link.hpp"
#include "names.hpp"
#include "probe_feed.hpp"
#include "safety_report.hpp"
#include "session_publisher.hpp"
#include "session_run.hpp"
#include "tatbot_motion/clik_native.hpp"
#include "tatbot_motion/json_matrix.hpp"
#include "tatbot_session/registered_guard.hpp"

namespace tatbot::native {
namespace ros = tatbot_session::ros;
using tatbot_session::MachineLink;
using tatbot_session::ProbeFeed;
using tatbot_session::Publisher;
using tatbot_session::SafetyReport;
using tatbot_session::SessionControl;
using Decision = ros::Decide::Request;
using Event = tatbot_interfaces::msg::Event;

Crew::Crew(const rclcpp::Node::SharedPtr& node, Arm& a, Eyes& e, std::shared_ptr<ProbeFeed> probe, std::shared_ptr<MachineLink> machine,
           std::shared_ptr<SessionControl> control, std::shared_ptr<const Rig> rig, std::shared_ptr<Scene> s, std::shared_ptr<Limb> limb)
    : arm(a), eyes(e), scene(std::move(s)), moves(rig, scene, std::move(limb)),
      toucher(arm, moves, rig), lander(arm, moves, machine, rig), ask(arm, std::move(control), machine, rig),
      skinner(arm, moves, eyes, rig), sheet(eyes, rig), pages(arm, moves, toucher, skinner, sheet, eyes, rig),
      follower(arm, sheet, skinner, eyes, rig), prober(node, std::move(probe), arm, moves, toucher, follower, scene, rig),
      needle(machine, arm, moves, eyes, *scene, ask, rig), strokes(rig, scene) {}

struct App::Impl {
  std::shared_ptr<const Rig> rig;
  std::shared_ptr<SessionControl> control = std::make_shared<SessionControl>();
  std::shared_ptr<MachineLink> machine;               // none: this arm switches no machine
  std::unique_ptr<Arm> arm;
  std::unique_ptr<Eyes> eyes;
  std::shared_ptr<ProbeFeed> probe;
  std::shared_ptr<Scene> scene;
  std::shared_ptr<SafetyReport> report;
  std::shared_ptr<Publisher> events;
  rclcpp::CallbackGroup::SharedPtr clock;
  rclcpp::TimerBase::SharedPtr timer;
  std::mutex shown;                                   // the lamp's thread reads the open run
  const native::Run* open = nullptr;
  void show(const native::Run* run) {
    std::lock_guard lock(shown);
    open = run;
  }
  std::unique_ptr<Light> light;
  rclcpp::CallbackGroup::SharedPtr key_group;         // its own: a key waits for no other callback
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr keys;
  std::mutex keys_mutex;
  std::function<void(const std::string&)> pressed;    // the running drawing's. Under the mutex, so that none outlives it
  // From one goal to the next: where a landing that could not lift left the arm, and the page it last worked on.
  std::optional<Held> held;
  std::optional<Page> page;                           // none after a single touch: what that met is on no page
  std::shared_ptr<Limb> limb;
  // What lies under the arm, by its file. At rest nothing does: whoever lay there may be gone, and the next one is seen first. Where no
  // page was made yet the stickers say how high something stands, those of the last minute: the arm hides some of them.
  void look_under() {
    limb->read();
    try {
      if (near_rest(*arm, *rig)) limb->gone();
    } catch (const Refused&) {                        // nobody hears the joints
    }
    for (const auto& seen : eyes->above(arm->now() - 60.0))
      for (const auto& [id, corners] : seen.corners) limb->shows(corners);
  }

  struct Goal;
  // The only way App lands. Never Arm::land itself: it turns the wrist with the pen still on the skin.
  std::optional<std::string> land(const Moves& moves, bool asked, bool clear_of_skin, native::Run* run) {
    const bool known = !rig->other_tool();            // else nobody can say how high its tip stands
    look_under();
    auto why = Lander(*arm, moves, machine, rig).land(known ? page : std::nullopt, clear_of_skin && known, asked, held, run);
    if (!why) limb->gone();
    return why;
  }
  std::optional<std::string> land(bool asked, bool clear_of_skin) {   // no goal of its own: nobody has looked since the last one
    try {
      scene->read();
    } catch (const std::exception& error) {
      return std::string(error.what()) + ". The arm holds there: repair that file, then `tatbot ros decide land`. Nothing has to start again";
    }
    if (const auto& lost = scene->lost(); lost && !InCap::read(rig->arm))   // a tool in a cap comes first: Lander says so
      return *lost + ". Then `tatbot ros decide land`";
    arm->use(rig, scene);
    return land(Moves(rig, scene, limb), asked, clear_of_skin, nullptr);
  }
};

namespace {
std::shared_ptr<MachineLink> machine_from(const YAML::Node& config, bool real, rclcpp::Clock::SharedPtr clock) {
  const auto kind = setting<std::string>(config, {"switch"}, "none");
  if (kind == "none") return nullptr;
  if (kind == "sim" && real) throw Refused("stack.yaml machine.switch is sim on the real arm: it would draw with needles that nobody started");
  if (kind == "sim")
    return std::make_shared<MachineLink>(setting<std::string>(config, {"sim_endpoint"}, ""), [clock] { return clock->now().nanoseconds(); });
  if (kind != "pi") throw Refused("stack.yaml machine.switch is none, pi or sim, not " + kind);
  const auto addr = setting<std::string>(config, {"addr"}, "");
  if (addr.empty()) throw Refused("stack.yaml machine.switch is pi but machine.addr is unset (tatbot ros up resolves it)");
  return std::make_shared<MachineLink>(addr, setting<std::uint16_t>(config, {"port"}, 7642), setting(config, {"period_s"}, 0.02));
}

}  // namespace

// One goal: from its first refusal to the last row of its run. Whatever ended it, an exception too, release() switches the
// machine off and stops the arm, and lands it when that was asked for.
struct App::Impl::Goal final : ros::RunPorts {
  Impl& s;
  rclcpp::Node::SharedPtr node;
  std::shared_ptr<SessionControl> control;
  std::shared_ptr<const Rig> rig;
  std::shared_ptr<Scene> scene;
  std::unique_ptr<native::Run> run;                   // before the crew and longer: the keys write rows
  std::optional<Page> page;
  bool touching = false;
  std::function<bool()> asked_to_stop;                // the client's cancel, or the session closes. Not a landing

  Goal(Impl& impl, rclcpp::Node::SharedPtr n, std::shared_ptr<SessionControl> c) : s(impl), node(std::move(n)), control(std::move(c)) {}
  ~Goal() override { s.show(nullptr); }

  std::string prepare() override { return {}; }

  std::string draw(ros::Action<ros::Draw> call) override {
    const auto& asked = call.request;
    asked_to_stop = call.stopping;
    const bool resume = !asked.run_id.empty();
    const std::string text = resume ? native::Run::saved(*s.rig, asked.run_id) : asked.program_json;
    if (resume && !asked.program_json.empty() && !same_program(text, asked.program_json))
      throw Refused("run " + asked.run_id + " drew another program: resume it with the program it started with");
    const Job job{tatbot_session::ProgramSnapshot::from_bytes(text), asked.from_op, asked.run_id, resume};
    use(&job);
    Crew crew(node, *s.arm, *s.eyes, s.probe, s.machine, control, rig, scene, s.limb);
    const auto why = refusal(crew, job, stopping(call.stopping));
    if (stopping(call.stopping)()) return "cancelled";
    if (why) throw Refused(*why);
    run = std::make_unique<native::Run>(node, s.events, rig, "ros-draw", &job);
    s.show(run.get());
    const auto report = [&] {
      auto told = run->report(job);
      call.result.done = told.done, call.result.skipped = told.skipped;
      call.result.uncertain = std::move(told.uncertain);
      call.result.run_id = run->id(), call.result.run_dir = run->dir();
    };
    ros::DrawProgress progress(call.feedback, rig->arm, std::uint32_t(job.ops().size()));
    const Tell tell = [&](const std::string& op, std::size_t index, int phase, double arc_m) {
      progress.update(std::uint8_t(phase), op, std::uint32_t(index), arc_m);
    };
    struct Keys {                                     // from here on they reach this drawing, and none after it
      Impl& s;
      Keys(Impl& impl, std::function<void(const std::string&)> to) : s(impl) { set(std::move(to)); }
      ~Keys() { set(nullptr); }
      void set(std::function<void(const std::string&)> to) {
        std::lock_guard lock(s.keys_mutex);
        s.pressed = std::move(to);
      }
    } keys(s, [&crew](const std::string& key) {
      if (!crew.strokes.key(key)) crew.needle.key(key);
    });
    std::string status = "complete";
    try {
      if (job.resume) out_of_the_line(crew, job, stopping(call.stopping));
      find_palette(job, stopping(call.stopping));
      native::draw(crew, job, page, *run, tell, stopping(call.stopping));
    } catch (const Cancelled&) {
      status = control->land_requested() ? "stopped to land" : "cancelled";
    } catch (const LandNow& chosen) {
      const auto why = land();                        // what the client reads is what the landing did
      status = why ? "not landed: " + *why : "landed (" + chosen.why + ")";
    } catch (...) {
      report();
      throw;
    }
    report();
    if (const auto runs = s.machine ? s.machine->may_run(rig->confirm_s()) : std::nullopt; runs && status.find(*runs) == std::string::npos)
      throw Refused(status + ", but " + *runs + ": cut its power");   // no goal ends well with the needle running
    return status;
  }

  bool touch(ros::Action<ros::Touch> call) override {
    using Asked = ros::Touch::Goal;
    touching = true;
    asked_to_stop = call.stopping;
    const Asked& asked = call.request;
    auto& result = call.result;
    if (asked.mode > Asked::MODE_VIEW) throw Refused("no touch mode " + std::to_string(asked.mode));
    if (asked.guard > Asked::GUARD_PROBE) throw Refused("no touch guard " + std::to_string(asked.guard));
    if (const auto& frame = asked.start_pose.header.frame_id; asked.mode != Asked::MODE_PAGE && !frame.empty() && frame != names::base_frame(rig_arm()))
      throw Refused("start_pose is in " + frame + ", not in " + names::base_frame(rig_arm()));
    use(nullptr);
    if (const auto& why = scene->lost()) throw Refused(*why);
    Crew crew(node, *s.arm, *s.eyes, s.probe, s.machine, control, rig, scene, s.limb);
    run = std::make_unique<native::Run>(node, s.events, rig, "ros-touch", nullptr);
    s.show(run.get());
    result.run_dir = run->dir();
    if (asked.mode == Asked::MODE_PAGE) s.page.reset();   // until it is found, nothing says where the skin is
    try {
      const auto until = stopping(call.stopping);
      if (asked.mode == Asked::MODE_PAGE) {
        page = crew.pages.find(nullptr, {}, {}, *run, until);
        tell_page(result);
      } else if (asked.mode == Asked::MODE_SINGLE) {
        single(crew.toucher, asked, result, until);
      } else {
        const Joints there = crew.toucher.go(pose(asked.start_pose.pose), Guard(asked.guard), asked.mode == Asked::MODE_VIEW,
                                             s.page, until);
        result.contact_poses.push_back(stamped(rig->kin->fk(there)));
        result.joints.assign(there.begin(), there.end());
        result.message = "holding";
      }
      return true;
    } catch (const Cancelled&) {
      result.message = control->land_requested() ? "stopped to land" : "cancelled";
      return false;
    } catch (const SetUpAgain& why) {
      throw Refused(why.why);
    } catch (const Latched& why) {
      throw Refused(why.why);
    }
  }

  void release(bool) override {
    stop();
    if (const auto runs = s.machine ? s.machine->may_run(s.rig->confirm_s()) : std::nullopt) say(Event::KIND_ERROR, *runs + ": cut its power");
    if (!control->finish_goal()) return;
    land();
    control->finish_action();
  }

  void finish(const std::string& message, ros::Outcome outcome) override {
    const bool good = outcome == ros::Outcome::success;
    const auto end = message.rfind(rig_arm() + ": ", 0) == 0 ? message : rig_arm() + ": " + message;
    if (!run) return say(Event::KIND_RUN_END, end);    // refused before it began: the kiosk reads why from its end
    run->event(Event::KIND_RUN_END, end);
    run->finish(good ? "ok" : outcome == ros::Outcome::cancelled && !touching ? "interrupted" : "fail", good ? 0 : 1);
  }

 private:
  const std::string& rig_arm() const { return s.rig->arm; }
  void stop() {
    if (s.machine) s.machine->set(false);
    s.arm->hold();
    if (page || (run && !touching)) s.page = page;     // none in use any more: a landing then goes the careful way
  }
  std::optional<std::string> land() {                 // a run's own: nobody has looked at the needle. nullopt: at rest
    stop();
    std::optional<std::string> why;
    try {
      // Said with the button pressed, it is done when the button is let go: nobody would say it again then, and the pen
      // would stay down there. A client that gives up, or a session that closes, leaves the arm latched instead.
      const auto pressed = [&] {                      // a driver that says nothing is no pressed button: that refuses the landing
        const auto now = s.arm->status();
        return !s.arm->safety()->silent() && !now.estop_ok && !now.controller_error && !given_up();
      };
      if (pressed()) say(Event::KIND_DECISION, "it lands when the e-stop is released");
      while (pressed()) std::this_thread::sleep_for(std::chrono::milliseconds(50));
      why = scene && !scene->lost() ? s.land(Moves(rig, scene, s.limb), false, false, run.get()) : s.land(false, false);
    } catch (const std::exception& error) {
      why = error.what();
    }
    say(why ? Event::KIND_ERROR : Event::KIND_LANDED, why ? "not landed: " + *why : "landed");
    return why;
  }
  bool given_up() const { return !asked_to_stop || asked_to_stop(); }
  void use(const Job* job) {
    if (const auto why = s.arm->alone()) throw Refused(*why);
    rig = s.rig->for_goal(job);
    auto fresh = rig == s.rig ? s.scene : std::make_shared<Scene>(rig, s.scene->station());
    if (fresh == s.scene) fresh->read();
    scene = std::move(fresh);
    s.arm->use(rig, scene);
    s.look_under();
  }
  // The run ended in the middle of a line, and the pen may still stand in the skin there. It comes up before the palette is looked
  // for and a person is asked, which takes minutes.
  void out_of_the_line(Crew& crew, const Job& job, const Stopping& until) {
    const auto& ops = job.ops();
    if (InCap::read(rig->arm) || std::none_of(ops.begin(), ops.end(), [this](const auto& op) {
          return op.kind != "dip" && op.kind != "tool_change" && run->status(op.id) == "sent";
        })) return;
    std::string why;
    try {
      return crew.pages.rise(*run, until);
    } catch (const Refused& no) {
      why = no.what();
    } catch (const Latched& no) {
      why = no.why;
    }
    run->event(Event::KIND_PAGE, "the pen stays where it stands: " + why);
  }
  // Where the palette stands now, for this goal and the ones after it. Not seen: it stands where it was last seen.
  void find_palette(const Job& job, const Stopping& until) {
    const auto& ops = job.ops();
    const bool dips = std::any_of(ops.begin(), ops.end(), [](const auto& op) { return op.kind == "dip"; });
    const auto seen = s.eyes->station(dips ? 8 : 2, dips ? 20.0 : 10.0, until);
    if (until()) throw Cancelled{};
    if (seen) s.scene->station(*seen);
    if (seen && scene != s.scene) scene->station(*seen);
    if (const auto& why = scene->lost()) throw Refused(*why + ". The overhead camera did not see it just now");
    run->event(Event::KIND_PAGE, "in the way: " + scene->describe() + (seen ? "" : ". The palette was not seen just now"));
  }
  Stopping stopping(std::function<bool()> asked) const {   // a landing that was asked for ends the goal too
    return [asked = std::move(asked), control = control] { return asked() || control->land_requested(); };
  }
  void say(const std::string& kind, const std::string& text) {
    if (run) run->event(kind, text);
    else s.events->emit_event(rig_arm(), kind, "", "", text);
  }
  // The same drawing? What `tatbot ros draw` writes onto the copy it sends does not count: a resume sends the file without it.
  static bool same_program(const std::string& saved, const std::string& sent) {
    auto a = boost::json::parse(saved).as_object(), b = boost::json::parse(sent).as_object();
    const auto place = [](boost::json::object& program) {
      auto* placement = program.if_contains("placement");
      return placement ? placement->if_object() : nullptr;
    };
    const bool site = place(b) && place(b)->contains("site");
    for (auto* program : {&a, &b}) {
      for (const char* key : {"start_trim_m", "depth_hold", "rinse_first", "draw_ends", "draw_pace", "works_on"}) program->erase(key);
      auto* placement = place(*program);
      if (placement && !site) placement->erase("site");
      if (placement && placement->empty()) program->erase("placement");
    }
    return a == b;
  }
  Pose pose(const geometry_msgs::msg::Pose& asked) const {   // no orientation: the tool stays as it stands
    Pose out = s.arm->tip();
    const auto& q = asked.orientation;
    const Eigen::Quaterniond turn(q.w, q.x, q.y, q.z);
    if (turn.norm() >= 0.5) out.topLeftCorner<3, 3>() = turn.normalized().toRotationMatrix();
    out.topRightCorner<3, 1>() << asked.position.x, asked.position.y, asked.position.z;
    if (!out.allFinite()) throw Refused("start_pose is not finite");
    return out;
  }
  geometry_msgs::msg::PoseStamped stamped(const Pose& at) const {
    geometry_msgs::msg::PoseStamped out;
    out.header.frame_id = names::base_frame(rig_arm());
    out.header.stamp = node->get_clock()->now();
    out.pose.position.x = at(0, 3), out.pose.position.y = at(1, 3), out.pose.position.z = at(2, 3);
    const Eigen::Quaterniond turn(at.topLeftCorner<3, 3>());
    out.pose.orientation.x = turn.x(), out.pose.orientation.y = turn.y();
    out.pose.orientation.z = turn.z(), out.pose.orientation.w = turn.w();
    return out;
  }
  static boost::json::array rows(const Pose& pose) {
    boost::json::array out;
    for (const auto& row : pose.rowwise()) out.push_back(boost::json::array{row[0], row[1], row[2], row[3]});
    return out;
  }
  void tell_page(ros::Touch::Result& result) {        // what page.json says of the touches
    const auto record = boost::json::parse(page->record_json).as_object();
    if (const auto* touches = record.if_contains("touches"))
      for (const auto& touch : touches->as_array()) {
        Pose contact = tatbot_motion::json_matrix<4, 4>(touch.at("tcp"));
        for (int i = 0; i < 3; ++i) contact(i, 3) = touch.at("contact").at(i).to_number<double>();   // the trip itself is deeper
        result.contact_poses.push_back(stamped(contact));
        result.joints = boost::json::value_to<std::vector<double>>(touch.at("q"));
      }
    result.tripped = !result.contact_poses.empty();
    if (const auto* plane = record.if_contains("plane"); plane && plane->is_array())
      result.plane = boost::json::value_to<std::vector<double>>(*plane);
    const auto* stickers = record.if_contains("constellation");
    const bool close = stickers && !stickers->at("reproj_rms_px").is_null();
    result.message = result.tripped ? "touched" : close ? "the stickers place the page" :
        "only the overhead camera places the page, up to 9 mm wrong in height: no wrist camera read the stickers";
  }
  void single(Toucher& toucher, const ros::Touch::Goal& asked, ros::Touch::Result& result, const Stopping& until) {
    const Guard guard = asked.guard == ros::Touch::Goal::GUARD_PROBE ? Guard::probe : Guard::tip_lag;
    const Eigen::Vector3d along(asked.direction.x, asked.direction.y, asked.direction.z);
    if (!(along.norm() > 1e-6) || !along.allFinite()) throw Refused("a touch needs a direction");
    const Pose start = pose(asked.start_pose.pose);
    s.page.reset();                                   // whatever it meets there is not the page of an earlier goal
    const auto touched = toucher.down(start, along.normalized(), guard, asked.max_travel_m, asked.speed_m_s, asked.prior_distance_m,
                                      *run, until);
    result.tripped = touched.tripped;
    if (touched.tripped) {
      result.contact_poses.push_back(stamped(touched.contact));
      result.joints.assign(touched.q.begin(), touched.q.end());
    }
    result.message = touched.tripped ? "touched" : "no trip";
    boost::json::object back;
    if (touched.backed_off)
      back = {{"direction", {(*touched.backed_off)[0], (*touched.backed_off)[1], (*touched.backed_off)[2]}},
              {"distance_m", touched.backed_off->norm()}};
    run->file("touch.json", tatbot_session::artifact_json(boost::json::object{{"guard", int(guard)}, {"start", rows(start)},
        {"direction", {along[0], along[1], along[2]}}, {"prior_distance_m", asked.prior_distance_m}, {"tripped", touched.tripped},
        {"contact", touched.tripped ? boost::json::value(rows(touched.contact)) : nullptr},
        {"q", boost::json::value_from(std::vector<double>(touched.q.begin(), touched.q.end()))}, {"travel_m", touched.travel_m},
        {"speed_m_s", touched.speed_m_s}, {"phase", touched.phase}, {"back_off", back}}));
  }
};

ros::Names App::names() {
  return {names::node, names::draw, names::touch, names::land, names::decide, names::machine_pulse};
}

void App::open(rclcpp::Node::SharedPtr node, ros::Failure) {
  node_ = node;
  auto impl = impl_ = std::make_shared<Impl>();
  auto& s = *impl;
  s.rig = Rig::load(node->get_parameter("stack").as_string(), node->declare_parameter<std::string>("motion", ""));
  const auto& rig = *s.rig;
  s.scene = std::make_shared<Scene>(s.rig);
  s.machine = machine_from(rig.stack["machine"], rig.real(), node->get_clock());
  s.arm = std::make_unique<Arm>(node, rig);
  s.arm->use(s.rig, s.scene);
  s.limb = std::make_shared<Limb>(rig.runs + "/limb-" + rig.arm + ".json");
  if (s.machine) s.arm->safety()->set_machine(s.machine);
  s.eyes = std::make_unique<Eyes>(node, s.rig);
  s.probe = tatbot_session::open_probe_feed(node, rig.arm, rig.fitted.tool_id, rig.simulated(), rig.real(), names::probe_status,
                                            names::probe_bones, names::probe_profiles);
  s.events = std::make_shared<Publisher>(node, names::events);
  s.report = std::make_shared<SafetyReport>(node, rig.arm, names::safety, names::trip_joints, s.arm->safety(), s.machine);
  s.arm->on_change([report = s.report] { report->send(); });
  s.clock = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  s.timer = node->create_wall_timer(std::chrono::milliseconds(50), [report = s.report, safety = s.arm->safety()] { safety->look(), report->send(); }, s.clock);

  s.key_group = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  rclcpp::SubscriptionOptions own;
  own.callback_group = s.key_group;
  s.keys = node->create_subscription<std_msgs::msg::String>(names::keys(rig.arm), 10, [impl = std::weak_ptr(impl)](const std_msgs::msg::String& key) {
    const auto s = impl.lock();
    if (!s) return;
    static const std::map<std::string, int> answers{{"enter", Decision::CONTINUE}, {"redraw", Decision::REDRAW}, {"skip", Decision::SKIP}};
    if (const auto said = answers.find(key.data); said != answers.end() && s->control->waiting()) {   // as `tatbot ros decide`
      if (said->second == Decision::CONTINUE && s->control->typed_only()) {
        s->events->emit_event(s->rig->arm, Event::KIND_DECISION, "", "", "a key does not answer this question: read it, then type `tatbot ros decide continue`");
        return;
      }
      if (const auto ticket = s->control->submit(said->second, 15.0)) s->control->result(ticket);
      return;
    }
    std::lock_guard lock(s->keys_mutex);
    if (s->pressed) s->pressed(key.data);
  }, own);

  s.light = std::make_unique<Light>(s.rig, [&s]() -> boost::json::object {
    const auto status = s.arm->status();
    const auto waiting = s.control->waiting();
    // Why it stands: the latch, or what blocks the arm without one. config/lights.json tests for "controller_error".
    const std::string stopped = status.latched ? status.text : status.controller_error ? "controller_error" : !status.estop_ok ? "estop" :
                                waiting == "latched" ? "latched" : "";
    std::lock_guard lock(s.shown);
    return {{"goal", s.control->goal_active()}, {"waiting", waiting ? boost::json::value(*waiting) : nullptr},
            {"stopped", stopped.empty() ? boost::json::value(nullptr) : boost::json::value(stopped)},
            {"latch_reason", status.latched ? status.reason : 0}, {"sheet_away", s.open && s.open->sheet_away},
            {"run_id", s.open ? boost::json::value(s.open->id()) : nullptr}};
  });

  const std::string landed = "goal refused: the " + rig.arm + " arm has landed and stays idle until it is woken: `tatbot ros "
      "draw` and `tatbot ros calib run` wake it, or `ros2 run tatbot_session client wake` on the ros node";
  // Nothing runs: unlatch, or land.
  auto idle = [impl](int decision, bool asked, bool clear_of_skin) -> SessionControl::Reply {
    auto& s = *impl;
    if (s.machine) s.machine->set(false);
    try {
      if (decision == Decision::LAND) {
        const auto why = s.land(asked, clear_of_skin);
        const auto other = s.rig->other_tool();
        // The kiosk warns by "not landing"
        return {!why, why ? "not landing: " + *why : "landed" + (other ? ", out along the pen first because the " + *other : "")};
      }
      if (decision != Decision::CONTINUE) return {false, "no goal waits for that decision"};
      if (!s.arm->status().latched) return {false, "nothing waits for a decision"};
      s.rig->for_goal(nullptr);                       // refused when another tool was fitted since: the kinematics are the old one's
      const auto why = s.arm->unlatch();
      return {!why, why.value_or("unlatched")};
    } catch (const std::exception& error) {
      return {false, (decision == Decision::LAND ? "not landing: " : "") + std::string(error.what())};
    }
  };
  configure({setting(rig.stack, {"safety", "landing", "budget_s"}, 45.0), rig.hardware, {rig.arm}},
      [&](const std::string& name) {
        return ros::Arm::from_driver(s.control, s.arm->safety(), idle, [events = s.events, name, landed] {
          events->emit_event(name, Event::KIND_ERROR, "", "", landed);
        });
      },
      [&](const std::string&) -> std::optional<ros::SessionSwitch> {
        return s.machine ? std::optional(ros::SessionSwitch::from_link(s.machine)) : std::nullopt;
      });
  RCLCPP_INFO(node->get_logger(), "native session: %s, %s hardware, tool %s. In the way: %s", rig.arm.c_str(),
              rig.hardware.c_str(), rig.fitted.tool_id.c_str(), s.scene->describe().c_str());
}

ros::Outcome App::with_run(const std::string&, std::shared_ptr<SessionControl> control, const Run& run) {
  auto impl = impl_;                                  // it lives as long as this goal
  Impl::Goal goal(*impl, node_, std::move(control));
  return run(goal);
}

void App::cancel_trajectories() { if (impl_ && impl_->arm) impl_->arm->finish(3.0); }

void App::close() {
  if (impl_) {
    if (impl_->machine) impl_->machine->close();      // sends off first
    impl_->light.reset();                             // it reads the arm
    if (impl_->timer) impl_->timer->cancel();
    impl_->probe.reset();                             // it listens until the last goal has let go of it
    if (impl_->arm) impl_->arm->close();
  }
  release_ports();
  impl_.reset();
}
}  // namespace tatbot::native

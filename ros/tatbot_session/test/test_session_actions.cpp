#include "../src/session_run.hpp"
// Exercise the actual admission and service handlers with no interpreter,
// transport, controller or relay.
#include <gtest/gtest.h>
#include "../src/session_actions.hpp"
#include "test_pulse.hpp"

namespace tatbot_session::ros {
namespace {
struct Safety {
  bool landed{false}, estop_ok{true};
  bool flag(const std::string& key, double fallback = 0.) const {
    if (key == "landed") return landed;
    EXPECT_EQ(key, "estop_ok");
    EXPECT_EQ(fallback, 1.);
    return estop_ok;
  }
  std::optional<std::string> blocked() const {
    if (!estop_ok) return "stop";
    return {};
  }
};

struct Link {
  unsigned requests{}, offs{};
  bool accept{true};
  bool pulse(double timeout, double duration) {
    EXPECT_EQ(timeout, 1.5);
    EXPECT_EQ(duration, 2.);
    ++requests;
    return accept;
  }
  void set(bool on) {
    EXPECT_FALSE(on);
    ++offs;
  }
  std::string why_off() const { return "no answer"; }
};

struct Fixture : SessionActions {
  std::shared_ptr<SessionControl> control = std::make_shared<SessionControl>();
  std::shared_ptr<Safety> safety = std::make_shared<Safety>();
  std::vector<std::string> startup;
  std::map<std::string, std::shared_ptr<SessionControl>> owners;
  bool asked{false}, clear{false}, fail{false};
  unsigned refusals{}, decisions{};
  RunPorts* ports{};
  std::string selected;

  explicit Fixture(std::vector<std::string> names = {"xarm"}, std::shared_ptr<Link> link = {}) {
    configure({1., "mock", std::move(names)}, [&](const std::string& name) {
      startup.push_back(name);
      auto owner = startup.size() == 1 ? control : std::make_shared<SessionControl>();
      owners.emplace(name, owner);
      Arm::Idle idle = [&, owner](int decision, bool personal, bool cleared) -> SessionControl::Reply {
        ++decisions;
        asked = personal;
        clear = cleared;
        EXPECT_EQ(decision, Decide::Request::LAND);
        EXPECT_TRUE(owner->busy());
        if (fail) throw std::runtime_error("planner failed");
        return {personal || cleared, "decision"};
      };
      return Arm::from_driver(owner, safety, std::move(idle), [&] { ++refusals; });
    }, [&](const std::string& name) -> std::optional<SessionSwitch> {
      startup.push_back("switch:" + name);
      if (!link) return std::nullopt;
      return SessionSwitch::from_link(link);
    });
  }
  Names names() override { return {}; }
  void open(rclcpp::Node::SharedPtr, Failure) override {}
  void close() override { release_ports(); }
  void cancel_trajectories() override {}
  Outcome with_run(const std::string& name, std::shared_ptr<SessionControl> owner, const Run& run) override {
    EXPECT_EQ(owner, owners.at(name));
    selected = name;
    if (!ports) throw std::logic_error("unexpected planner invocation");
    return run(*ports);
  }
};

TEST(SessionActions, SwitchUsesLiveSafetyAndReleasesBeforePorts) {
  auto link = std::make_shared<Link>();
  Fixture session({"xarm"}, link);
  SetBool::Request req;
  SetBool::Response reply;
  req.data = true;
  session.safety->estop_ok = false;
  session.pulse(req, reply);
  EXPECT_FALSE(reply.success);
  EXPECT_EQ(reply.message, "stop");
  EXPECT_EQ(link->requests, 0U);
  session.safety->estop_ok = true;
  link->accept = false;
  session.pulse(req, reply);
  EXPECT_FALSE(reply.success);
  EXPECT_EQ(reply.message, "no answer");
  EXPECT_EQ(link->offs, 1U);
  link->accept = true;
  session.pulse(req, reply);
  ASSERT_TRUE(reply.success);
  EXPECT_FALSE(session.admit(Draw::Goal{}));
  session.disarm();
  EXPECT_EQ(link->offs, 2U);
  EXPECT_FALSE(session.control->busy());
  std::weak_ptr<Link> weak = link;
  link.reset();
  EXPECT_FALSE(weak.expired());
  session.close();
  EXPECT_TRUE(weak.expired());
  session.pulse(req, reply);
  EXPECT_EQ(reply.message, "no machine switch configured");
}

TEST(SessionActions, DrawAndTouchRefuseBusyUnknownAndLandedArms) {
  Fixture session;
  Draw::Goal draw;
  Touch::Goal touch;
  EXPECT_TRUE(session.admit(draw));
  EXPECT_TRUE(session.admit(touch));
  ASSERT_TRUE(session.control->begin_goal());
  EXPECT_FALSE(session.admit(draw));
  EXPECT_FALSE(session.admit(touch));
  session.control->finish_goal();
  touch.arm = "missing";
  EXPECT_FALSE(session.admit(touch));
  session.safety->landed = true;
  touch.arm = "xarm";
  EXPECT_FALSE(session.admit(touch));
  EXPECT_FALSE(session.admit(draw));
  EXPECT_EQ(session.refusals, 2u);
}

TEST(SessionActions, OnlyTheDecisionServiceRepresentsAnOperator) {
  Fixture session;
  Land::Goal goal;
  goal.arms = {"missing", "xarm"};
  for (const bool clear : {false, true}) {
    goal.clear_of_skin = clear;
    Land::Result result;
    std::vector<std::string> reported;
    auto feedback = [&](const Land::Feedback& msg) { reported.push_back(msg.arm); };
    ASSERT_EQ(session.perform(Action<Land>{goal, [] { return false; }, feedback, result}), Outcome::abort);
    EXPECT_EQ(reported, (std::vector<std::string>{"xarm"}));
    EXPECT_EQ(result.landed, (std::vector<bool>{false, clear}));
    EXPECT_EQ(result.message, "missing: unknown arm; xarm: decision");
    EXPECT_FALSE(session.asked);
    EXPECT_EQ(session.clear, clear);
    EXPECT_FALSE(session.control->busy());
  }
  Decide::Request req;
  Decide::Response res;
  req.decision = Decide::Request::LAND;
  session.decide(req, res);
  EXPECT_TRUE(session.asked);
  EXPECT_FALSE(session.clear);
  EXPECT_TRUE(res.accepted);
  session.fail = true;
  EXPECT_THROW(session.decide(req, res), std::runtime_error);
  EXPECT_FALSE(session.control->busy());
}

TEST(SessionActions, LandDuringMotionGoesToTheActiveGoal) {
  Fixture session;
  ASSERT_TRUE(session.control->begin_goal());
  Decide::Request req;
  Decide::Response res;
  req.decision = Decide::Request::LAND;
  session.decide(req, res);
  EXPECT_TRUE(res.accepted);
  EXPECT_TRUE(session.control->land_requested());
  EXPECT_EQ(session.decisions, 0u);
  EXPECT_TRUE(session.control->finish_goal());
  session.control->finish_action();
}
}  // namespace
}  // namespace tatbot_session::ros

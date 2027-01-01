#include "ros_client.hpp"
#include <action_msgs/msg/goal_status.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <tatbot_interfaces/msg/event.hpp>
#include <Eigen/Geometry>
#include <algorithm>
#include <atomic>
#include <tuple>

namespace tatbot_session::client {
namespace {
using action_msgs::msg::GoalStatus;
using tatbot_interfaces::msg::Event;

struct EventCorrelation {
  std::string expected_run_id;
  std::atomic<bool> armed{false};
  std::atomic<bool> matched_run_start{false};
};

bool matches_run_id(const Event& event, const std::string& expected_run_id) {
  if (expected_run_id.empty()) return false;
  if (event.run_id == expected_run_id) return true;
  if (event.text == expected_run_id) return true;
  return event.text.rfind(expected_run_id + " ", 0) == 0;
}

bool is_terminal_status(int8_t status) {
  return status == GoalStatus::STATUS_SUCCEEDED ||
         status == GoalStatus::STATUS_CANCELED ||
         status == GoalStatus::STATUS_ABORTED;
}

std::string status_name(int8_t status) {
  switch (status) {
    case GoalStatus::STATUS_ACCEPTED: return "accepted";
    case GoalStatus::STATUS_EXECUTING: return "executing";
    case GoalStatus::STATUS_CANCELING: return "canceling";
    case GoalStatus::STATUS_SUCCEEDED: return "succeeded";
    case GoalStatus::STATUS_CANCELED: return "canceled";
    case GoalStatus::STATUS_ABORTED: return "aborted";
    default: return "unknown(" + std::to_string(static_cast<int>(status)) + ")";
  }
}

auto events(Client& client, const std::shared_ptr<EventCorrelation>& watch) {
  return client.node->create_subscription<Event>("/tatbot/events", 50, [watch](const Event& e) {
    if (watch && watch->armed.load() && e.kind == Event::KIND_RUN_START &&
        matches_run_id(e, watch->expected_run_id)) {
      watch->matched_run_start.store(true);
    }
    auto line = stamp() + " [" + (e.arm.empty() ? "-" : e.arm) + "] " + e.kind + " " + e.op_id + " " + e.text;
    line.erase(line.find_last_not_of(" \r\n\t") + 1);
    std::cout << line << std::endl;
  });
}

template <class A>
struct Outcome {
  bool ok{false};
  bool cancelled{false};
  std::shared_ptr<typename A::Result> result;
};

template <class A>
struct ResultWait {
  std::optional<typename rclcpp_action::Client<A>::WrappedResult> wrapped;
  std::string error;
};

template <class A>
ResultWait<A> wait_for_result(Client& client, const std::string& name,
                              const typename rclcpp_action::Client<A>::SharedPtr& action,
                              const typename rclcpp_action::ClientGoalHandle<A>::SharedPtr& handle,
                              std::shared_future<typename rclcpp_action::Client<A>::WrappedResult>& result,
                              std::optional<Clock::duration> max_wait, bool honor_interrupt) {
  using Action = rclcpp_action::Client<A>;
  using GetResult = typename A::Impl::GetResultService;
  const auto start = Clock::now();
  typename rclcpp::Client<GetResult>::SharedPtr requery_client;
  std::shared_future<typename GetResult::Response::SharedPtr> requery_future;
  int64_t requery_request_id = 0;
  bool requery_sent = false;
  std::optional<Clock::time_point> terminal_since;
  std::optional<Clock::time_point> server_lost_since;
  bool came_back = false;                             // maybe another session, which knows nothing of this goal
  int8_t terminal_status = GoalStatus::STATUS_UNKNOWN;

  auto cleanup_requery = [&] {
    if (requery_client && requery_sent) {
      requery_client->remove_pending_request(requery_request_id);
      requery_sent = false;
    }
  };

  while (true) {
    if (result.wait_for(0ms) == std::future_status::ready) {
      cleanup_requery();
      return {result.get(), {}};
    }
    if (requery_sent && requery_future.wait_for(0ms) == std::future_status::ready) {
      auto resp = requery_future.get();
      requery_sent = false;
      if (resp && is_terminal_status(resp->status)) {
        typename Action::WrappedResult wrapped;
        wrapped.goal_id = handle->get_goal_id();
        wrapped.code = static_cast<rclcpp_action::ResultCode>(resp->status);
        wrapped.result = std::make_shared<typename A::Result>(resp->result);
        return {std::move(wrapped), {}};
      }
      const int8_t reported = resp ? resp->status : GoalStatus::STATUS_UNKNOWN;
      if (!terminal_since) return {std::nullopt, name + ": the session was started again and does not know this goal"};
      return {std::nullopt,
              name + ": goal reached terminal status (" + status_name(terminal_status) +
              ") but result re-query returned " + status_name(reported)};
    }
    if (honor_interrupt && interrupted) {
      cleanup_requery();
      throw Interrupt{};
    }
    if (!client.ok()) {
      cleanup_requery();
      return {std::nullopt, name + ": middleware shut down while waiting for goal result"};
    }

    const auto now = Clock::now();
    if (max_wait && now - start >= *max_wait) {
      cleanup_requery();
      return {std::nullopt,
              name + ": cancel accepted but the goal has not ended after " +
              format_seconds(*max_wait) + " s"};
    }

    // rclcpp_action::Client::async_get_result is a no-op once a handle is
    // already result-aware, so a lost GetResult reply requires a single
    // read-only GetResult query for the already-accepted goal_id. A session
    // that still runs the goal answers it at the goal's end.
    if (!requery_sent && (came_back || (terminal_since && now - *terminal_since >= client.timeouts.result_requery_delay)) &&
        action->action_server_is_ready()) {
      if (!requery_client) {
        requery_client = client.node->create_client<GetResult>(name + "/_action/get_result");
      }
      if (requery_client->service_is_ready()) {
        auto req = std::make_shared<typename GetResult::Request>();
        req->goal_id.uuid = handle->get_goal_id();
        auto pending = requery_client->async_send_request(req);
        requery_request_id = pending.request_id;
        requery_future = pending.future.share();
        requery_sent = true;
        came_back = false;
      }
    }

    const int8_t status = handle->get_status();
    if (is_terminal_status(status)) {
      if (!terminal_since) {
        terminal_since = now;
        terminal_status = status;
      }
      const auto since_terminal = now - *terminal_since;
      if (since_terminal >= client.timeouts.terminal_result) {
        cleanup_requery();
        return {std::nullopt,
                name + ": goal reached terminal status (" + status_name(terminal_status) +
                ") without a result reply"};
      }
    }

    if (!action->action_server_is_ready()) {
      if (!server_lost_since) server_lost_since = now;
      if (now - *server_lost_since >= client.timeouts.server_lost) {
        cleanup_requery();
        if (terminal_since) {
          return {std::nullopt,
                  name + ": goal reached terminal status (" + status_name(terminal_status) +
                  ") and action server disconnected before result reply"};
        }
        return {std::nullopt, name + ": action server disconnected while waiting for goal result"};
      }
    } else if (server_lost_since) {
      server_lost_since.reset();
      cleanup_requery();
      came_back = true;
    }

    auto slice = std::chrono::nanoseconds(100ms);
    auto clamp_slice = [&](Clock::time_point deadline) {
      const auto left = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now);
      if (left < slice) slice = std::max(left, std::chrono::nanoseconds(1ms));
    };
    if (max_wait) clamp_slice(start + *max_wait);
    if (terminal_since) clamp_slice(*terminal_since + client.timeouts.terminal_result);
    if (server_lost_since) clamp_slice(*server_lost_since + client.timeouts.server_lost);
    client.executor.spin_once(slice);
  }
}

std::string accept_timeout_message(const std::string& name, Clock::duration timeout,
                                   const EventCorrelation& watch, bool server_ready) {
  std::string detail;
  if (watch.matched_run_start.load()) {
    detail = "matching run_start observed on /tatbot/events; check `client status` or `client cancel` before retrying";
  } else if (!server_ready) {
    detail = "action server disconnected; check `client status` or `client cancel` before retrying";
  } else {
    detail = "acceptance not confirmed; check `client status` or `client cancel` before retrying";
  }
  return name + ": acceptance unknown: no goal acceptance reply within " + format_seconds(timeout) +
         " s (" + detail + ")";
}

// The normal interrupt targets just our own handle. A signal while
// acceptance is pending must not orphan an accepted motion or falsely claim
// cancellation succeeded when acceptance was never confirmed.
template <class A>
Outcome<A> run(Client& client, const std::string& name, const typename A::Goal& goal,
               typename rclcpp_action::Client<A>::SendGoalOptions options = {},
               std::string expected_run_id = {}) {
  using Action = rclcpp_action::Client<A>;
  using Code = rclcpp_action::ResultCode;
  if (interrupted) throw Interrupt{};
  if (!client.ok()) throw std::runtime_error(name + ": middleware shut down while waiting for server");
  auto watch = std::make_shared<EventCorrelation>();
  watch->expected_run_id = std::move(expected_run_id);
  auto log = events(client, watch);
  auto action = rclcpp_action::create_client<A>(client.node, name);
  auto until = Clock::now() + client.timeouts.server;
  while (!action->wait_for_action_server(100ms)) {
    if (interrupted) throw Interrupt{};
    if (!client.ok()) throw std::runtime_error(name + ": middleware shut down while waiting for server");
    if (Clock::now() >= until) throw Failure(kUnreachable, name + ": no server (is the stack up?)");
  }
  if (interrupted) throw Interrupt{};
  if (!client.ok()) throw std::runtime_error(name + ": middleware shut down before sending goal");
  watch->armed.store(true);
  auto sent = action->async_send_goal(goal, options);
  std::shared_future<typename Action::WrappedResult> result;
  typename rclcpp_action::ClientGoalHandle<A>::SharedPtr handle;
  try {
    const auto accept_wait = client.wait_status(sent, client.timeouts.accept);
    if (accept_wait == WaitStatus::Shutdown) {
      complain(name + ": middleware shut down while waiting for goal acceptance");
      return {};
    }
    if (accept_wait == WaitStatus::Timeout) {
      // Never speculatively resend a goal on acceptance timeout: the server may
      // have accepted the request whose reply was lost in transport.
      complain(accept_timeout_message(name, client.timeouts.accept, *watch, action->action_server_is_ready()));
      return {};
    }
    handle = sent.get();
    if (!handle) throw rejection(client, name);
    result = action->async_get_result(handle);
    auto waited = wait_for_result<A>(client, name, action, handle, result, std::nullopt, true);
    if (!waited.wrapped) {
      complain(waited.error);
      return {};
    }
    const auto& reply = *waited.wrapped;
    return {reply.code == Code::SUCCEEDED, reply.code == Code::CANCELED, reply.result};
  } catch (const Interrupt&) {
    for (auto signal : {SIGINT, SIGTERM, SIGHUP}) std::signal(signal, SIG_IGN);
    interrupted = 0;
    if (!handle) {
      const auto accept_wait = client.wait_status(sent, client.timeouts.cancel, false);
      if (accept_wait == WaitStatus::Shutdown) {
        std::cerr << name << ": middleware shut down before goal acceptance; cancellation unconfirmed "
                  << "(run `client status` or `client cancel`)" << std::endl;
        return {false, true, {}};
      }
      if (accept_wait != WaitStatus::Ready) {
        std::cerr << name << ": goal acceptance unknown and cancellation unconfirmed after "
                  << format_seconds(client.timeouts.cancel)
                  << " s; run `client status` or `client cancel`" << std::endl;
        return {false, true, {}};
      }
      handle = sent.get();
      if (!handle) {
        std::cerr << name << ": goal was rejected; no accepted goal to cancel" << std::endl;
        return {false, true, {}};
      }
    }
    std::cerr << name << ": cancelling; the arm holds" << std::endl;
    if (!result.valid()) result = action->async_get_result(handle);
    if (result.wait_for(0ms) != std::future_status::ready) {
      auto reply = action->async_cancel_goal(handle);
      const auto cancel_wait = client.wait_status(reply, client.timeouts.cancel, false);
      if (cancel_wait == WaitStatus::Shutdown) {
        std::cerr << name << ": middleware shut down while cancelling; cancellation unconfirmed "
                  << "(run `client status` or `client cancel`)" << std::endl;
        return {false, true, {}};
      }
      if (cancel_wait != WaitStatus::Ready || reply.get()->goals_canceling.empty()) {
        std::cerr << name << ": the cancel was not accepted; run `client cancel` or `client land`" << std::endl;
        if (result.wait_for(0ms) != std::future_status::ready) return {false, true, {}};
      }
      auto waited = wait_for_result<A>(client, name, action, handle, result, client.timeouts.cancel_result, false);
      if (!waited.wrapped) {
        std::cerr << waited.error << std::endl;
        return {false, true, {}};
      }
      const auto& done = *waited.wrapped;
      return {done.code == Code::SUCCEEDED, true, done.result};
    }
    auto done = result.get();
    return {done.code == Code::SUCCEEDED, true, done.result};
  }
}

std::string phase(uint8_t value) {
  using F = Draw::Feedback;
  switch (value) {
    case F::PHASE_PLAN: return "plan";
    case F::PHASE_TRAVEL: return "travel";
    case F::PHASE_DESCEND: return "descend";
    case F::PHASE_SETTLE: return "settle";
    case F::PHASE_DRAW: return "draw";
    case F::PHASE_LIFT: return "lift";
    case F::PHASE_TOUCH: return "touch";
    case F::PHASE_PAUSED: return "paused";
    case F::PHASE_LATCHED: return "latched";
    case F::PHASE_LANDING: return "landing";
    default: return std::to_string(value);
  }
}

const std::string& next(const Args& args, size_t& i) {
  if (++i >= args.size() || args[i].rfind("--", 0) == 0) throw Usage("expected a value after " + args[i-1]);
  return args[i];
}
double number(const Args& args, size_t& i) {
  const std::string& text = next(args, i);
  char* end{};
  double x = std::strtod(text.c_str(), &end);
  if (end == text.c_str() || *end || !std::isfinite(x)) throw Usage("invalid number " + text);
  return x;
}
Eigen::Vector3d triple(const Args& args, size_t& i) {
  return {number(args, i), number(args, i), number(args, i)};
}
}  // namespace

std::pair<Draw::Goal, std::string> draw_goal(const Args& args) {
  Draw::Goal goal;
  goal.arms = {"xarm"};
  std::optional<std::string> path;
  for (size_t i = 0; i < args.size(); ++i) {
    if (args[i] == "--run-id") goal.run_id = next(args, i);
    else if (args[i] == "--from-op") goal.from_op = next(args, i);
    else if (!path && args[i].rfind("-", 0) != 0) path = args[i];
    else throw Usage("unexpected draw argument " + args[i]);
  }
  if (!path) throw Usage("draw requires a program path");
  if (!path->empty()) goal.program_json = read_json_text(*path);
  return {std::move(goal), std::move(*path)};
}

int draw(Client& client, const Args& args) {
  auto [goal, path] = draw_goal(args);
  using Key = std::tuple<std::string, std::string, uint8_t>;
  rclcpp_action::Client<Draw>::SendGoalOptions options;
  options.feedback_callback = [last = std::optional<Key>{}](auto, auto fb) mutable {
    Key key{fb->arm, fb->op_id, fb->phase};
    if (last == key) return;
    last = std::move(key);
    std::cout << stamp() << " [" << fb->arm << "] " << fb->index + 1 << "/" << fb->total
              << " " << fb->op_id << " " << phase(fb->phase) << std::endl;
  };
  auto [ok, cancelled, result] = run<Draw>(client, draw_action, goal, options, goal.run_id);
  if (!result) return 1;
  draw_report(ok, *result);
  if (!ok && !cancelled && !interrupted) return swap(client, *result, path);
  return ok ? 0 : 1;
}

void draw_report(bool ok, const Draw::Result& result) {
  if (ok) {
    std::cout << stamp() << " [xarm] drawing complete (" << result.done << " ops done";
    if (result.skipped) std::cout << ", " << result.skipped << " skipped";
    std::cout << ")" << std::endl;
  }
  print({{"ok", ok}, {"done", result.done}, {"skipped", result.skipped},
         {"uncertain", json::value_from(result.uncertain)}, {"run_id", result.run_id},
         {"run_dir", result.run_dir}, {"message", result.message}});
}

Touch::Goal touch_goal(const Args& args) {
  using Goal = Touch::Goal;
  std::optional<Eigen::Vector3d> start, rpy;
  Eigen::Vector3d direction{0., 0., -1.};
  bool move = false, probe = false;
  double speed = 0., max_travel = 0., prior = 0.;
  for (size_t i = 0; i < args.size(); ++i) {
    const auto& flag = args[i];
    if (flag == "--start") start = triple(args, i);
    else if (flag == "--rpy") rpy = triple(args, i);
    else if (flag == "--direction") direction = triple(args, i);
    else if (flag == "--probe") probe = true;
    else if (flag == "--move") move = true;
    else if (flag == "--speed") speed = number(args, i);
    else if (flag == "--max-travel") max_travel = number(args, i);
    else if (flag == "--prior") prior = number(args, i);
    else throw Usage("unexpected touch option " + flag);
  }
  Goal goal;
  goal.arm = "xarm";
  goal.mode = Goal::MODE_PAGE;
  // Without a start it would be the three touches of the page: a move that was asked for must not press on the skin.
  if (!start && !args.empty()) throw Usage("touch: " + args.front() + " needs --start X Y Z");
  if (!start) return goal;
  goal.mode = move ? Goal::MODE_MOVE : Goal::MODE_SINGLE;
  goal.guard = probe ? Goal::GUARD_PROBE : (move ? 0 : Goal::GUARD_TIP_LAG);
  goal.max_travel_m = max_travel;
  goal.speed_m_s = speed;
  goal.prior_distance_m = prior;
  goal.start_pose.header.frame_id = goal.arm + "/base_link";
  auto& p = goal.start_pose.pose.position;
  p.x = start->x(); p.y = start->y(); p.z = start->z();
  goal.direction.x = direction.x(); goal.direction.y = direction.y(); goal.direction.z = direction.z();
  auto& o = goal.start_pose.pose.orientation;
  o.w = 0.;  // All-zero quaternion keeps the measured TCP orientation.
  if (rpy) {
    Eigen::Quaterniond q = Eigen::AngleAxisd(rpy->z(), Eigen::Vector3d::UnitZ()) *
                           Eigen::AngleAxisd(rpy->y(), Eigen::Vector3d::UnitY()) *
                           Eigen::AngleAxisd(rpy->x(), Eigen::Vector3d::UnitX());
    if (q.w() < 0.) q.coeffs() *= -1.;
    o.x = q.x(); o.y = q.y(); o.z = q.z(); o.w = q.w();
  }
  return goal;
}

int touch(Client& client, const Args& args) {
  auto [ok, cancelled, result] = run<Touch>(client, touch_action, touch_goal(args));
  if (!result) return 1;
  json::array contacts;
  for (const auto& pose : result->contact_poses) {
    const auto& p = pose.pose.position;
    contacts.emplace_back(json::array{p.x, p.y, p.z});
  }
  print({{"ok", ok}, {"tripped", result->tripped}, {"plane", json::value_from(result->plane)},
         {"contacts", contacts}, {"run_dir", result->run_dir}, {"message", result->message}});
  return ok ? 0 : 1;
}

int land(Client& client) {
  if (const auto state = safety(client, 2s); state && state->landed) {
    print({{"ok", true}, {"landed", json::array{true}}, {"message", "already landed"}});
    return 0;
  }
  // Whoever reads this has to hear of it too: an arm that nobody saw land may hold over the skin.
  const auto unknown = [](const std::string& why, int exits = 1) {
    print({{"ok", false}, {"landed", json::array{false}}, {"message", why}});
    return exits;
  };
  Land::Goal goal;
  goal.arms = {"xarm"};
  Outcome<Land> answer;
  try {
    answer = run<Land>(client, land_action, goal);
  } catch (const Failure& error) {
    return unknown(std::string("not landed: ") + error.what(), error.code);
  } catch (const std::runtime_error& error) {
    return unknown(std::string("not landed: ") + error.what());
  }
  const auto& [ok, cancelled, result] = answer;
  if (!result) {
    if (const auto state = safety(client, 2s); !state || !state->landed) return unknown("the landing was not confirmed: look where the arm is");
    print({{"ok", true}, {"landed", json::array{true}}, {"message", "landed"}});
    return 0;
  }
  const bool down = ok && !result->landed.empty() &&
                    std::all_of(result->landed.begin(), result->landed.end(), [](bool arm) { return arm; });
  json::array landed;
  for (const bool arm : result->landed) landed.emplace_back(arm);
  print({{"ok", down}, {"landed", landed}, {"message", result->message}});
  return down ? 0 : 1;
}
}  // namespace tatbot_session::client

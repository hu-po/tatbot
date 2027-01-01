#include "tatbot_session/control.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "tatbot_session/safety.hpp"

namespace tatbot_session {
namespace {
using Clock = SessionControl::Clock;
Clock::time_point deadline(double seconds) {
  const auto now = Clock::now();
  if (!std::isfinite(seconds) || seconds < 0)
    throw std::invalid_argument("invalid decision timeout");
  const auto duration = std::chrono::duration<double>(seconds);
  if (duration >= Clock::time_point::max() - now) return Clock::time_point::max();
  return now + std::chrono::duration_cast<Clock::duration>(duration);
}

constexpr char kTimeout[] = "the executor did not answer";
}  // namespace

std::optional<std::string> ResumeWatch::landing_reason(
    double now, double timeout_s, bool estop_ok, bool estop_latch,
    bool land_on_release, bool controller_error) {
  if (!estop_ok) {
    released_at_.reset();
  } else if (!released_at_) {
    released_at_ = now;
  }
  if (land_on_release && estop_latch && estop_ok) {
    return "e-stop released: landing (session.estop_release)";
  }
  if (resume_expired(released_at_, now, timeout_s)) {
    std::ostringstream reason;
    reason << "no decision " << std::fixed << std::setprecision(0) << timeout_s
           << " s after release: landing";
    return reason.str();
  }
  if (controller_error) {
    return "the controller reports an error: no decision can move the arm "
           "until the stack restarts; ending the run";
  }
  return std::nullopt;
}

bool SessionControl::busy() const {
  std::lock_guard lock(mutex_);
  return owner_ != Owner::idle;
}

bool SessionControl::goal_active() const {
  std::lock_guard lock(mutex_);
  return owner_ == Owner::goal;
}

bool SessionControl::land_requested() const {
  std::lock_guard lock(mutex_);
  return land_;
}

void SessionControl::set_land_requested(bool value) {
  std::lock_guard lock(mutex_);
  land_ = value;
}

std::optional<std::string> SessionControl::waiting() const {
  std::lock_guard lock(mutex_);
  return waiting_;
}

bool SessionControl::begin_goal() {
  std::lock_guard lock(mutex_);
  if (owner_ != Owner::idle || waiting_) return false;
  owner_ = Owner::goal;
  land_ = false;
  return true;
}

bool SessionControl::finish_goal() {
  std::lock_guard lock(mutex_);
  if (owner_ != Owner::goal || waiting_) throw std::logic_error("cannot finish this goal");
  owner_ = land_ ? Owner::action : Owner::idle;
  return land_;
}

bool SessionControl::begin_action() {
  std::lock_guard lock(mutex_);
  if (owner_ != Owner::idle || waiting_) return false;
  owner_ = Owner::action;
  return true;
}

void SessionControl::finish_action() {
  std::lock_guard lock(mutex_);
  if (owner_ != Owner::action) throw std::logic_error("no idle action to release");
  land_ = false;
  owner_ = Owner::idle;
}

void SessionControl::resolve(const Ticket& ticket, Reply reply) {
  ticket->reply = std::move(reply);
  ticket->ready.notify_one();
}

SessionControl::Ticket SessionControl::submit(int decision, double timeout_s) {
  std::lock_guard lock(mutex_);
  auto ticket = std::make_shared<Request>(decision, this, deadline(timeout_s));
  if (waiting_) {
    queue_.push_back(ticket);
    available_.notify_one();
  } else if (owner_ == Owner::goal && decision == kDecideLand) {
    land_ = true;
    resolve(ticket, {true, "landing after the current goal stops"});
  } else if (auto why = check_decision(std::nullopt, decision)) {
    resolve(ticket, {false, *why});
  } else if (owner_ != Owner::idle) {
    resolve(ticket, {false, owner_ == Owner::goal ? "nothing waits for a decision" : "the arm is busy with another decision"});
  } else {
    owner_ = Owner::action;
    return nullptr;
  }
  return ticket;
}

SessionControl::Reply SessionControl::result(const Ticket& ticket) {
  if (!ticket || ticket->source_ != this) throw std::invalid_argument("invalid decision ticket");
  std::unique_lock lock(mutex_);
  const auto ready = [&] { return ticket->reply.has_value(); };
  if (!ticket->ready.wait_until(lock, ticket->deadline_, ready)) {
    // A caller can withdraw only up to the instant the executor takes the request.
    if (!ticket->taken) {
      auto it = std::find(queue_.begin(), queue_.end(), ticket);
      if (it == queue_.end()) throw std::logic_error("unknown decision ticket");
      queue_.erase(it);
      resolve(ticket, {false, kTimeout});
    } else {
      ticket->ready.wait(lock, ready);
    }
  }
  return *ticket->reply;
}

bool SessionControl::typed_only() const {
  std::lock_guard lock(mutex_);
  return waiting_ && typed_only_;
}

void SessionControl::begin_wait(const std::string& kind, bool typed_only) {
  std::lock_guard lock(mutex_);
  if (waiting_ || owner_ == Owner::action) throw std::logic_error("cannot open another wait");
  if (auto why = check_decision(kind, kDecideLand)) throw std::invalid_argument(*why);
  waiting_ = kind;
  typed_only_ = typed_only;
}

void SessionControl::end_wait() {
  std::lock_guard lock(mutex_);
  waiting_.reset();
  ++generation_;
  available_.notify_all();
  if (acting_) {
    resolve(acting_, {false, "the executor failed while acting on it"});
    acting_.reset();
  }
  for (auto& ticket : queue_) resolve(ticket, {false, "nothing waits for that decision now"});
  queue_.clear();
}

bool SessionControl::empty() const {
  std::lock_guard lock(mutex_);
  return queue_.empty() && !acting_;
}

std::optional<int> SessionControl::take(double timeout_s) {
  std::unique_lock lock(mutex_);
  if (!waiting_ || acting_) throw std::logic_error("no decision wait ready");
  const auto generation = generation_;
  const auto until = deadline(timeout_s);
  while (available_.wait_until(lock, until, [&] { return generation != generation_ || !queue_.empty(); })) {
    if (generation != generation_) return std::nullopt;
    auto ticket = queue_.front();
    queue_.pop_front();
    // The service thread may still be asleep after the deadline. Never start
    // acting on a timed-out decision just because its caller lost the race.
    if (Clock::now() >= ticket->deadline_) {
      resolve(ticket, {false, kTimeout});
      continue;
    }
    acting_ = std::move(ticket);
    acting_->taken = true;
    return acting_->decision;
  }
  return std::nullopt;
}

void SessionControl::answer(const std::optional<std::string>& refusal) {
  std::lock_guard lock(mutex_);
  if (!acting_) throw std::logic_error("no decision taken");
  resolve(acting_, {!refusal, refusal.value_or("")});
  acting_.reset();
}

}  // namespace tatbot_session

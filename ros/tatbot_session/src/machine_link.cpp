#include "machine_link.hpp"

#include <algorithm>
#include <boost/asio/connect.hpp>
#include <charconv>
#include <chrono>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace tatbot_session {
namespace {
namespace asio = boost::asio;
using asio::ip::udp;
using Seconds = std::chrono::duration<double>;
using Clock = std::chrono::steady_clock;
double now_s() { return Seconds(Clock::now().time_since_epoch()).count(); }
// A connected UDP socket only receives answers from this relay.
void dial(udp::socket& socket, const std::string& host, const std::string& port) try {
  asio::connect(socket, udp::resolver(socket.get_executor()).resolve(udp::v4(), host, port));
  socket.non_blocking(true);
} catch (const boost::system::system_error& error) {
  throw std::runtime_error("the machine's switch at " + host + ":" + port + ": " + error.code().message());
}
void tell(udp::socket& socket, const std::string& what) {
  boost::system::error_code lost;                     // the next one says it again
  socket.send(asio::buffer(what), 0, lost);
}

bool bit(const std::string& field) { return field == "1" || field == "0"; }
}  // namespace

bool MachineReply::done() const { return answer.wait_for(Seconds(0)) == std::future_status::ready; }
std::optional<bool> MachineReply::result(std::optional<double> seconds) const {
  if (seconds && answer.wait_for(Seconds(*seconds)) != std::future_status::ready) return {};
  return answer.get();
}

MachineState::MachineState(double period) : age_(3 * period) {
  if (!std::isfinite(period) || period <= 0 || !std::isfinite(age_))
    throw std::invalid_argument("machine period must be finite and positive");
}
void MachineState::resolve(bool value) {
  if (pending_) {
    pending_->set_value(value);
    pending_.reset();
  }
}
void MachineState::set(bool on) {
  if (on == on_) return;
  resolve(false);
  until_.reset();
  on_ = on;
  since_ = seq_ + 1;
  if (on) unheard_off_ = true, ran_at_.reset();
}
MachineReply MachineState::request(bool on, double now) {
  set(on);
  if (!pending_) reply_.answer = pending_.emplace().get_future().share();
  acknowledge(now);
  return reply_;
}
std::string MachineState::command(double now) {
  if (until_ && now >= *until_) set(false);
  return "MCH1 " + std::to_string(++seq_) + (on_ ? " 1\n" : " 0\n");
}

void MachineState::take(const std::string& data, double now) {
  std::istringstream in(data);
  std::string tag, number, on, powered, estop, extra;
  if (!(in >> tag >> number >> on >> powered >> estop) || (in >> extra) || tag != "MCS1" ||
      !bit(on) || !bit(powered) || (!bit(estop) && estop != "2")) return;
  uint64_t seq = 0;
  const auto end = number.data() + number.size();
  const auto parsed = std::from_chars(number.data(), end, seq);
  if (parsed.ec != std::errc{} || parsed.ptr != end || seq == 0 || seq > seq_ ||
      (answer_ && seq <= answer_->seq)) return;
  answer_ = MachineAnswer{seq, on == "1", powered == "1", estop[0] - '0', now};
  if (seq >= since_ && answer_->on == on_ && answer_->powered == on_) {
    if (on_) ran_at_ = now;
    else unheard_off_ = false;
  }
  acknowledge(now);
}

std::optional<MachineAnswer> MachineState::fresh(double now) const {
  if (answer_ && answer_->at <= now && now - answer_->at <= age_) return answer_;
  return {};
}
void MachineState::acknowledge(double now) {
  auto reply = fresh(now);
  if (reply && reply->seq >= since_ && reply->on == on_ && reply->powered == on_ &&
      (!on_ || reply->estop == 1)) resolve(true);
}
bool MachineState::is_off(double now) const {
  const auto reply = fresh(now);
  return !on_ && reply && reply->seq >= since_ && !reply->on && !reply->powered;
}
bool MachineState::may_run(double now) const {
  const auto reply = fresh(now);
  return unheard_off_ || (reply && (reply->on || reply->powered));
}
double MachineState::since_ran(double now) const {
  return ran_at_ ? now - *ran_at_ : std::numeric_limits<double>::infinity();
}
void MachineState::close() {
  set(false);
  resolve(false);
}

MachineLink::MachineLink(const std::string& host, uint16_t port, double period)
    : state_(period), at_(host + ":" + std::to_string(port)), period_(period) {
  dial(socket_, host, std::to_string(port));
  worker_ = std::thread(&MachineLink::run, this);
}
MachineLink::MachineLink(const std::string& endpoint, std::function<int64_t()> clock_ns)
    : state_(0.02), at_("the simulator"), period_(0.02), clock_ns_(std::move(clock_ns)) {
  if (!endpoint.empty()) {
    const auto colon = endpoint.rfind(':');
    if (endpoint.rfind("udp://", 0) != 0 || colon < 7 || colon + 1 == endpoint.size()) throw std::invalid_argument("machine.sim_endpoint is udp://host:port, not " + endpoint);
    dial(socket_, endpoint.substr(6, colon - 6), endpoint.substr(colon + 1));
  }
  act();
  worker_ = std::thread(&MachineLink::run, this);
}
MachineLink::~MachineLink() { close(); }
void MachineLink::act() {
  const double now = now_s();
  const auto asked = state_.command(now);             // "MCH1 <seq> <on>\n": the relay's answer repeats both
  const bool on = state_.on();
  state_.take("MCS1" + asked.substr(4, asked.size() - 5) + (on ? " 1 1" : " 0 1"), now);
  if (on == std::exchange(told_, on) || !socket_.is_open()) return;
  tell(socket_, "machine " + std::to_string(on) + " " + std::to_string(++changes_) + " " + std::to_string(clock_ns_()));
}
void MachineLink::set(bool on) {
  std::lock_guard lock(mutex_);
  if (closing_ && on) throw std::runtime_error("machine switch closed");
  state_.set(on);
  if (clock_ns_) act();
}
MachineReply MachineLink::request(bool on) {
  std::lock_guard lock(mutex_);
  if (closing_) throw std::runtime_error("machine switch closed");
  auto reply = state_.request(on, now_s());
  if (clock_ns_) act();
  return reply;
}
bool MachineLink::wait(bool on, double timeout) {
  return request(on).result(timeout).value_or(false);
}
bool MachineLink::off(double timeout) {
  MachineReply reply;
  {
    std::lock_guard lock(mutex_);
    if (closing_) return state_.is_off(now_s());
    reply = state_.request(false, now_s());
    if (clock_ns_) act();
  }
  return reply.result(timeout).value_or(false) && is_off();
}
std::optional<std::string> MachineLink::may_run(double timeout) {
  {
    std::lock_guard lock(mutex_);
    if (!state_.may_run(now_s())) return {};
  }
  if (off(timeout)) return {};
  return "the tattoo machine may still run: its switch does not answer that it is off (" + why_off() + ")";
}
double MachineLink::since_ran() const {
  std::lock_guard lock(mutex_);
  return state_.since_ran(now_s());
}
bool MachineLink::pulse(double timeout, double duration) {
  if (!(timeout > 0 && duration > 0 && std::isfinite(timeout + duration)))
    throw std::invalid_argument("invalid pulse duration");
  MachineReply reply;
  double deadline;
  {
    std::lock_guard lock(mutex_);
    if (closing_) return false;
    const double now = now_s();
    reply = state_.request(true, now);
    // Even a blocked application thread cannot extend a calibration pulse.
    deadline = now + timeout + duration;
    state_.limit(deadline);
    if (clock_ns_) act();
  }
  const bool ok = reply.result(timeout).value_or(false);
  std::lock_guard lock(mutex_);
  const auto now = now_s();
  if (!ok || !state_.on() || now >= deadline) {
    state_.set(false);
    return false;
  }
  state_.limit(std::min(deadline, now + duration));
  return true;
}
std::optional<MachineAnswer> MachineLink::answer() const {
  std::lock_guard lock(mutex_);
  return state_.answer();
}
std::optional<MachineAnswer> MachineLink::fresh() const {
  std::lock_guard lock(mutex_);
  return state_.fresh(now_s());
}
bool MachineLink::is_off() const {
  std::lock_guard lock(mutex_);
  return state_.is_off(now_s());
}
bool MachineLink::on() const {
  std::lock_guard lock(mutex_);
  return state_.on();
}
std::string MachineLink::why_off() const {
  const auto answer = fresh();
  if (!answer) {
    return "its switch at " + at_ + " does not answer (tatbot ros relay-install --machine)";
  }
  if (!answer->on && answer->powered) return "it says that the power is still on";
  if (answer->estop == 0) return "the e-stop is pressed";
  if (answer->estop == 2) return "its switch hears no e-stop frames (tatbot ros relay-install feeds it)";
  return answer->on ? "its switch holds it off until it is asked off after the e-stop" : "it was asked off";
}
void MachineLink::hear() {                            // each answer as it comes, while run() waits
  socket_.async_receive(asio::buffer(heard_), [this](const boost::system::error_code& failed, std::size_t size) {
    if (!failed && size < heard_.size()) {
      std::lock_guard lock(mutex_);
      state_.take({heard_.data(), size}, now_s());
    }
    hear();                                           // after an error, too: nobody listens there yet
  });
}
void MachineLink::run() {
  const auto period = std::chrono::duration_cast<Clock::duration>(Seconds(period_));
  if (!clock_ns_) hear();
  for (auto due = Clock::now(); !stop_.load();) {
    {
      std::lock_guard lock(mutex_);
      clock_ns_ ? act() : tell(socket_, state_.command(now_s()));
    }
    due = std::max(due + period, Clock::now());
    if (clock_ns_) std::this_thread::sleep_until(due);
    else io_.run_until(due);
  }
}
void MachineLink::close() {
  std::lock_guard once(shutdown_);
  if (!worker_.joinable()) return;
  {
    std::lock_guard lock(mutex_);
    closing_ = true;
    state_.close();
  }
  std::this_thread::sleep_for(Seconds(3 * period_));
  stop_.store(true);
  worker_.join();
}
}  // namespace tatbot_session

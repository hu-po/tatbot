#pragma once
// The arm-side endpoint of the machine protocol. A caller waits for one
// transition. A delayed packet cannot authorize a superseding request.
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/udp.hpp>

namespace tatbot_session {
struct MachineAnswer {
  uint64_t seq;
  bool on, powered;
  int estop;
  double at;
};

struct MachineReply {
  std::shared_future<bool> answer;
  bool done() const;
  std::optional<bool> result(std::optional<double> seconds) const;
};

class MachineState {
 public:
  explicit MachineState(double period);
  void set(bool on);
  MachineReply request(bool on, double now);
  void take(const std::string& data, double now);
  std::string command(double now);
  std::optional<MachineAnswer> answer() const { return answer_; }
  std::optional<MachineAnswer> fresh(double now) const;
  bool is_off(double now) const;
  // Asked on and not heard off since, or what it says now is that it runs. One that nobody asked on may stay silent.
  bool may_run(double now) const;
  double since_ran(double now) const;                 // s since it last said that it runs. Endless: not since it was asked on
  bool on() const { return on_; }
  void limit(double until) { until_ = until; }
  void close();
 private:
  void acknowledge(double now);
  void resolve(bool value);
  double age_;
  uint64_t seq_{0}, since_{1};
  bool on_{false}, unheard_off_{false};
  std::optional<double> until_, ran_at_;
  std::optional<MachineAnswer> answer_;
  std::optional<std::promise<bool>> pending_;
  MachineReply reply_;
};

class MachineLink {
 public:
  MachineLink(const std::string& host, uint16_t port, double period);
  // The machine of a fake or simulated arm: it does what it is asked at once. A simulator hears each change at `endpoint`
  // (udp://host:port) as `machine <0|1> <seq> <t_ns>`, by the session's clock. "": nobody listens.
  MachineLink(const std::string& endpoint, std::function<int64_t()> clock_ns);
  ~MachineLink();
  MachineLink(const MachineLink&) = delete;
  MachineLink& operator=(const MachineLink&) = delete;
  void set(bool on);
  MachineReply request(bool on);
  bool wait(bool on, double timeout);
  bool off(double timeout);                           // asked off, and its switch has said that it is
  // Asks it off, and waits that long for the answer. Why it may still run; none: it is off, or nobody asked it on.
  std::optional<std::string> may_run(double timeout);
  double since_ran() const;
  bool pulse(double timeout, double duration);
  std::optional<MachineAnswer> answer() const;
  std::optional<MachineAnswer> fresh() const;
  bool is_off() const;
  bool on() const;
  std::string why_off() const;
  void close();
 private:
  void run();
  void hear();
  void act();                                         // the simulated machine, under the mutex
  mutable std::mutex mutex_;
  std::mutex shutdown_;
  MachineState state_;
  std::string at_;                                    // where the switch is, for a person
  double period_;
  boost::asio::io_context io_;
  boost::asio::ip::udp::socket socket_{io_};          // closed: nobody listens to a simulated machine
  std::array<char, 129> heard_;
  std::function<int64_t()> clock_ns_;                 // of a simulated machine
  bool told_{false};
  uint64_t changes_{0};
  bool closing_{false};
  std::atomic<bool> stop_{false};
  std::thread worker_;
};
}  // namespace tatbot_session

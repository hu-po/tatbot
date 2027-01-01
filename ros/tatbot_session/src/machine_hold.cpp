// Keep the bench hold on the session's existing switch transport. The
// control pipe, acknowledgement freshness and monotonic deadline each
// terminate it independently, even if the sweep client disconnects.
#include "machine_link.hpp"
#include <chrono>
#include <cmath>
#include <csignal>
#include <iostream>
#include <map>
#include <poll.h>
#include <stdexcept>
#include <unistd.h>

namespace {
using tatbot_session::MachineLink;
using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;
volatile std::sig_atomic_t stopped = 0;
void interrupt(int) { stopped = 1; }

bool released() {
  pollfd pipe{STDIN_FILENO, POLLIN, 0};
  const auto n = ::poll(&pipe, 1, 100);
  if (n == 0) return false;
  if (n < 0 || pipe.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
  char byte;
  return ::read(STDIN_FILENO, &byte, 1) < 1;
}

int hold(MachineLink& link, double confirm, double seconds) {
  if (stopped || !link.pulse(confirm, seconds)) {
    std::cout << "refused: " << link.why_off() << std::endl;
    return 3;
  }
  std::cout << "powered" << std::endl;
  auto until = Clock::now() + Seconds(seconds);
  while (!stopped && Clock::now() < until && !released()) {
    auto answer = link.answer();
    if (!answer || !answer->powered || Seconds(Clock::now().time_since_epoch()).count() - answer->at > .5) {
      if (Clock::now() >= until) break;
      std::cout << "stopped: " << link.why_off() << std::endl;
      return 3;
    }
  }
  return stopped ? 3 : 0;
}

double positive(const std::string& arg) {
  size_t n;
  double value = std::stod(arg, &n);
  if (n != arg.size() || !(value > 0.) || !std::isfinite(value)) throw std::invalid_argument("expected a positive number");
  return value;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    std::signal(SIGPIPE, SIG_IGN);
    for (int sig : {SIGHUP, SIGINT, SIGTERM}) std::signal(sig, interrupt);
    std::map<std::string, std::string> args{{"--addr", ""}, {"--port", "7642"}, {"--period", "0.02"},
                                            {"--confirm", "2"}, {"--seconds", ""}};
    for (int i = 1; i < argc; i += 2) {
      if (i + 1 >= argc || !args.count(argv[i])) throw std::invalid_argument("expected --option value");
      args[argv[i]] = argv[i + 1];
    }
    const auto port = positive(args.at("--port"));
    const auto confirm = positive(args.at("--confirm"));
    const auto duration = positive(args.at("--seconds"));
    if (port > 65535 || std::floor(port) != port || args.at("--addr").empty())
      throw std::invalid_argument("expected a switch address and valid port");
    MachineLink link(args.at("--addr"), static_cast<uint16_t>(port), positive(args.at("--period")));
    const int result = hold(link, confirm, duration);
    link.close();
    std::cout << "off" << std::endl;
    return result;
  } catch (const std::exception& error) {
    std::cerr << "refused: " << error.what() << std::endl;
    return 3;
  }
}

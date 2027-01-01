#include "ros_client.hpp"
#include <algorithm>
#include <cstdlib>
#include <unistd.h>

namespace tatbot_session::client {
namespace {
constexpr char help[] = R"(usage: client <verb> [options]

  draw PROGRAM [--run-id ID] [--from-op OP]   run a compiled program
  touch                                       measure the page
  touch --start X Y Z [--rpy R P Y] [--direction DX DY DZ] [--prior M] [--probe]
        [--max-travel M] [--speed M_S]        one touch from a pose in the arm's base
  touch --move --start X Y Z [--rpy R P Y]    travel there and hold, no touch
  decide continue|land|skip|redraw            answer the arm that waits
  land                                        lift, rest and go idle
  wake                                        wake a landed arm
  cancel                                      cancel the running goals: the arm holds
  status [--json]                             what the arm reports
  inspect --help                              photograph a finished drawing
  views --help                                photograph page points

One arm: xarm. Exit codes: 0 done, 1 failed or refused, 2 bad arguments, 5 no stack,
6 the arm is busy, 10 the drawing waits with another cartridge fitted: resume it.
)";

void stop(int) { interrupted = 1; }

// `inspect` and `views` reason about camera views with calibration's Python and ask the session for every move. The
// process is replaced, so a cancel and the remote owner's process checks reach the program that works.
int cameras(const Args& args) {
  Args words{TATBOT_PYTHON, "-m", "tatbot_calib.camera"};
  words.insert(words.end(), args.begin(), args.end());
  std::vector<char*> command;
  for (auto& arg : words) command.push_back(arg.data());
  command.push_back(nullptr);
  execv(command.front(), command.data());
  throw std::system_error(errno, std::generic_category(), "tatbot_calib.camera");
}

int dispatch(const std::string& verb, const Args& args) {
  Client client;
  if (verb == "decide" && args.size() == 1) return decide(client, args.front());
  if (verb == "status" && (args.empty() || args == Args{"--json"})) return status(client, !args.empty());
  if (verb == "wake" && args.empty()) return wake(client);
  if (verb == "cancel" && args.empty()) return cancel_all(client);
  if (verb == "land" && args.empty()) return land(client);
  if (verb == "draw") return draw(client, args);
  if (verb == "touch") return touch(client, args);
  throw Usage("unexpected arguments to " + verb);
}
}  // namespace

int main_client(int argc, char** argv) {
  auto args = rclcpp::remove_ros_arguments(argc, argv);
  if (args.size() < 2) throw Usage(std::string("no verb\n\n") + help);
  args.erase(args.begin());
  const auto verb = args.front();
  if (verb == "inspect" || verb == "views") return cameras(args);
  if (std::find_if(args.begin(), args.end(), [](const auto& arg) { return arg == "--help" || arg == "-h"; }) != args.end()) {
    std::cout << help;
    return 0;
  }
  const Args verbs{"draw", "touch", "decide", "land", "wake", "cancel", "status"};
  if (std::find(verbs.begin(), verbs.end(), verb) == verbs.end())
    throw Usage("no verb '" + verb + "'\n\n" + help);
  for (int signal : {SIGINT, SIGTERM, SIGHUP}) std::signal(signal, stop);
  rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
  args.erase(args.begin());
  // CLI callers can pass --option=value as well as --option value.
  Args separate;
  for (const auto& arg : args) {
    auto equal = arg.find('=');
    if (arg.rfind("--", 0) == 0 && equal != std::string::npos) {
      separate.push_back(arg.substr(0, equal));
      separate.push_back(arg.substr(equal + 1));
    } else {
      separate.push_back(arg);
    }
  }
  return dispatch(verb, separate);
}
}  // namespace tatbot_session::client

int main(int argc, char** argv) {
  using namespace tatbot_session::client;
  int result = 1;
  try {
    result = main_client(argc, argv);
  } catch (const Usage& error) {
    complain(error.what());
    result = 2;
  } catch (const Interrupt&) {
    result = 1;
  } catch (const Failure& error) {
    complain(error.what());
    result = error.code;
  } catch (const std::exception& error) {
    complain(error.what());
  }
  try {
    if (rclcpp::ok()) rclcpp::shutdown();
  } catch (const std::exception& error) {
    std::cerr << "middleware shutdown: " << error.what() << std::endl;
    std::cout.flush();
    std::_Exit(result);                               // a half closed middleware crashes on the way out: a done verb is done
  }
  return result;
}

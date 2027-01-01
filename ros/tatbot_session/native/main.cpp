// The drawing session: one C++ program that runs the arm. Started by stack.launch.py with -p stack:=<stack.yaml>.
#include <iostream>
#include <opencv2/core/utility.hpp>
#include "app.hpp"

int main(int argc, char** argv) {
  cv::setNumThreads(0);                               // no workers of its own: what it gets here is small
  try {
    tatbot::native::App app;
    tatbot_session::ros::run_session({argv, argv + argc}, app);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "session: " << error.what() << '\n';
    return 1;
  }
}

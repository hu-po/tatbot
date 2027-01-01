#pragma once
// Frames from the socket of visiond, the only program that opens the wrist cameras. One reader thread. Both cameras run at
// 1280x720, 5 a second.
// A frame without a `tags` key was not searched for stickers, and that refuses. An empty list means none were found.
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "types.hpp"

namespace tatbot::native::wrist {
// From the middle of an exposure to the joints that belong to it. Measured as nothing on one recorded drawing; the 95 ms of
// the arm model are something else, from a command to its measurement. To be measured again with a sweep of the arm.
constexpr double joint_delay_s = 0.0;
// How long whatever is not a running stroke waits for a picture. In the night of 30 December wrist_2 lost every twelfth picture, sent
// nothing for over 2 s 42 times and for 6.2 s once, and went on by itself each time.
constexpr double patience_s = 10.0;
constexpr const char* mend = "See that its USB cable sits tight at both ends, or unplug it and plug it in again. `tatbot rig check` says how it is linked";
constexpr const char* late = "camera wrist_1 sends its pictures more than a second late";   // the arm's way is known for no longer
enum class Role { wrist_1, wrist_2 };                 // wrist_1 steers, wrist_2 adds views at set-up
struct Optics { Eigen::Matrix3d k; Eigen::Matrix<double, 5, 1> dist; int width, height; };
struct Tag { int id, hamming; double margin; Eigen::Matrix<double, 4, 2> px; };   // top left, right, bottom right, left
struct Frame {
  Role role;
  std::string serial, epoch;                          // epoch changes when the camera was reopened
  std::uint64_t sequence;
  double exposed_from, exposed_to;                    // session clock
  std::int64_t ros_ns;
  Optics optics;
  double depth_units_m;
  std::vector<std::uint8_t> yuyv;
  std::vector<std::uint16_t> depth;                   // aligned to colour, 0: no reading
  // Each value is how far the point lies along the axis of the depth lens, which leans half a degree against the colour one.
  // The point on the ray r through a pixel is r * (value + depth_shift_m) / (r . depth_axis).
  Eigen::Vector3d depth_axis = Eigen::Vector3d::UnitZ();
  double depth_shift_m = 0.0;
  std::vector<Tag> tags;                              // found by visiond
  double middle() const { return 0.5 * (exposed_from + exposed_to); }
  double joints_at() const { return middle() + joint_delay_s; }   // for Arm::at. Nobody adds a delay of his own
};
using FramePtr = std::shared_ptr<const Frame>;

class Feed {
 public:
  Feed(std::string socket, std::map<std::string, Role> serials, std::function<double(std::int64_t ros_ns)> session_clock);
  ~Feed();
  // The newest whose exposure began after `after`: when it arrived proves nothing. null: none came
  FramePtr wait(Role role, double after, double timeout_s, const Stopping& stopping) const;
  std::string why(Role role) const;                   // after a wait for nothing: which camera, since when, and what to do about it
 private:
  struct Impl; std::unique_ptr<Impl> impl_;
};
}  // namespace tatbot::native::wrist

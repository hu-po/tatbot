#pragma once
// The cameras, as data. Frames come from visiond, sticker corners from the bridge. Opens no camera, decides nothing.
#include <map>
#include <memory>
#include <utility>
#include <rclcpp/node.hpp>
#include "scene.hpp"
#include "wrist_feed.hpp"

namespace tatbot::native {
using Corners = Eigen::Matrix<double, 4, 3>;          // of a sticker as printed: top left, top right, bottom right, bottom left

struct TagsAbove {                                    // stickers only, near the arm; base frame, dated by exposure
  std::map<int, Corners> corners;
  std::map<int, double> weight;                       // 1, or 0.1 for a sticker that only the bent model read
  double sigma_m = 0.0, taken_at = 0.0;
};

struct StickerList {                                  // config/fiducials.json: which tags are stickers, and their sizes
  std::vector<std::pair<int, int>> ranges;
  std::vector<int> not_these;
  std::vector<double> edges_m;
  double edge_m = 0.0;                                // when nothing says it
  static StickerList load(const std::string& repo);
  bool has(int id) const;
};

// Where this camera stands with the tip here, by the wrist calibration on this node. Refused: not calibrated. It has to be the
// fitted tool's, except for a tool the camera cannot gauge: for that one a hand-eye measured without any tool will do.
// Sheet and Skinner both use this one.
Pose base_from_camera(const Rig& rig, wrist::Role camera, const Pose& tip);

class Eyes {
 public:
  Eyes(const rclcpp::Node::SharedPtr& node, std::shared_ptr<const Rig> rig);
  ~Eyes();
  std::vector<TagsAbove> above(double since) const;   // exposed after that, oldest first. One without corners: it looked and saw none
  std::optional<TagsAbove> wait_above(double since, double timeout_s, const Stopping& stopping) const;   // the newest that has some
  wrist::FramePtr frame(wrist::Role camera, double after, double timeout_s, const Stopping& stopping) const;   // null: none came
  std::string why(wrist::Role camera) const;          // why none came
  // One that nobody can go on without, waited for as long as a camera that comes back ever took (wrist::patience_s). SetUpAgain: it
  // sent some within the last minute, and visiond resets a camera that went silent. Refused: somebody has to look after it.
  wrist::FramePtr need(wrist::Role camera, double after, const Stopping& stopping) const;
  // Asks the bridge where the palette stands, which has the code. none: its tag is covered, or it could not be measured.
  // Refused: another palette stands there. The arm has to be off the palette's tag.
  std::optional<Station> station(int shots, double timeout_s, const Stopping& stopping = {}) const;
  std::string body() const;                                                 // where the person lies, "" when unknown: Scene::person
 private:
  struct Impl; std::shared_ptr<Impl> impl_;
};
}  // namespace tatbot::native

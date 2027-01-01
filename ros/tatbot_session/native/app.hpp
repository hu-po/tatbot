#pragma once
// The ROS side: builds the crew, admits goals, opens and closes a run around each. main() is `run_session(args, app)`.
// Every goal ends the same way, whatever ended it, an exception too: the machine off, by the link App itself holds, so also
// when no crew was built; arm.hold(); Lander::land when the loop threw LandNow; the run closed.
// Decide `land` on an idle arm (asked) and the Land action (not asked) call the same Lander::land. App keeps its `held`.
// The Run is built before the Crew and goes after it: the keys write rows. A key goes to Strokes::key, and to Needle::key when
// that did not want it. A resume reads its program by Run::saved, before anything of the run is changed.
#include "draw.hpp"
#include "session_actions.hpp"

namespace tatbot::native {
class App final : public tatbot_session::ros::SessionActions {
 public:
  tatbot_session::ros::Names names() override;
  void open(rclcpp::Node::SharedPtr node, tatbot_session::ros::Failure failed) override;
  void cancel_trajectories() override;
  void close() override;
 protected:
  tatbot_session::ros::Outcome with_run(const std::string& name, std::shared_ptr<tatbot_session::SessionControl> control,
                                        const Run& run) override;
 private:
  struct Impl; std::shared_ptr<Impl> impl_;
};
}  // namespace tatbot::native

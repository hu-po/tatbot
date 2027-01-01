#pragma once
// The ultrasound scan: its passes, the contact before each, the best angle, and the rule that a probe without a live picture
// never goes down.
#include "follow.hpp"
#include "moves.hpp"
#include "touch.hpp"

namespace tatbot::native {
class Prober {
 public:
  // `node`: to ask the picture node for the receiver setting. `follower` reads the stickers in the hover, never in a pass: the
  // pressed head hides them.
  Prober(const rclcpp::Node::SharedPtr& node, std::shared_ptr<tatbot_session::ProbeFeed> feed, Arm& arm, const Moves& moves,
         Toucher& toucher, Follower& follower, std::shared_ptr<const Scene> scene, std::shared_ptr<const Rig> rig);
  // No probe, no live picture after some seconds, wrong head, and by name every option of an op or a plan that is not built.
  std::optional<std::string> refuses(const Job& job, const Stopping& stopping) const;
  void prepare(const Job& job, Run& run);                             // receiver setting, lens in the air. Advice: never refuses
  // One probe_fan op, contact to lift, always the whole of it, with its ledger rows and feedback. On a page it has not seen,
  // first one turn of the lens for every pass left, each planned and checked for depth and collisions before the skin is
  // touched, or Refused. A touch moves `page` along its normal. No live picture, or one that shows skin in the air: no way
  // down. Pictures that stop in a pass: Stop pictures_stopped. Nobody rides a pass deeper than its plan.
  Moved pass(Page& page, const Job& job, std::size_t index, Run& run, const Tell& tell, const Stopping& stopping);
 private:
  struct Impl; std::shared_ptr<Impl> impl_;
};
}  // namespace tatbot::native

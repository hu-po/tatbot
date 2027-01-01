#pragma once
// The program loop. Decides the order, does nothing itself.
#include "follow.hpp"
#include "needle.hpp"
#include "page.hpp"
#include "probe.hpp"
#include "stroke.hpp"

namespace tatbot::native {
// One goal's helpers, built fresh for every goal, so nothing of an earlier goal can be left in them. Arm, Eyes, the probe
// feed and the machine link live as long as the session. Ask, Lander and Needle get the machine link: the first two only to
// switch it off.
struct Crew {
  Crew(const rclcpp::Node::SharedPtr& node, Arm& arm, Eyes& eyes, std::shared_ptr<tatbot_session::ProbeFeed> probe,
       std::shared_ptr<tatbot_session::MachineLink> machine, std::shared_ptr<tatbot_session::SessionControl> control,
       std::shared_ptr<const Rig> rig, std::shared_ptr<Scene> scene, std::shared_ptr<Limb> limb);
  Crew(const Crew&) = delete;
  Arm& arm; Eyes& eyes; std::shared_ptr<Scene> scene;
  Moves moves; Toucher toucher; Lander lander; Ask ask; Skinner skinner; Sheet sheet; PageFinder pages; Follower follower;
  Prober prober; Needle needle; Strokes strokes;      // each is given only what stands before it
};

// Every module that a job may need is asked, before any motion. An unfinished one refuses by name here. `stopping`: a scan waits
// here for its first picture.
std::optional<std::string> refusal(const Crew& crew, const Job& job, const Stopping& stopping);
// `page` is the caller's: a landing after a throw needs it.
void draw(Crew& crew, const Job& job, std::optional<Page>& page, Run& run, const Tell& tell, const Stopping& stopping);
}  // namespace tatbot::native

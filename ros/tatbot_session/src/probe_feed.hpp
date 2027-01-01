#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace rclcpp { class Node; }

namespace tatbot_session {

// The ultrasound node, as it was last heard. Any thread.
class ProbeFeed {
 public:
  virtual ~ProbeFeed() = default;
  // Why no live picture of the fitted head can be trusted now, or "". A gap since `down` counts too, also one that ended:
  // the lens was pressed into skin nobody saw. Infinity: it is not down.
  virtual std::string blind(double down) const = 0;
  virtual double pictured_at() const = 0;             // when the newest picture was taken, session clock
  struct Contact {
    double taken_at;                                  // when the picture was taken that it was read from
    int coupled, lines;                               // how many of the lens's lines touch something, of how many
    bool taking_air;                                  // somebody asked what the lens looks like in the air, and it is not known yet
    double rings_mm, looked_mm;                       // this deep the lens rang in the air, looked for down to there
  };
  // none: nobody can tell. No picture yet, no air reference to compare with, not the fitted head.
  virtual std::optional<Contact> contact() const = 0;
  virtual bool simulated() const = 0;                 // pictures without a lens: nothing rings
  struct Echoes {                                     // tatbot.ultrasound-profile/1
    double taken_at, band_mm;
    std::vector<std::uint64_t> lines;                 // of each line, bit k: it hears something in the k-th band down
  };
  virtual std::vector<Echoes> take_echoes() = 0;      // of the pictures that came since the last call
};

// Subscribes until the last pointer to it is gone.
// `tool`: what the arm holds. Pictures of a probe that the node believes is another one count as none.
std::shared_ptr<ProbeFeed> open_probe_feed(const std::shared_ptr<rclcpp::Node>& node, const std::string& arm, const std::string& tool,
                                           bool simulated, bool real, const std::string& status_topic, const std::string& bones_topic,
                                           const std::string& profiles_topic);

}  // namespace tatbot_session

#pragma once

#include <limits>
#include <optional>
#include <string>

namespace tatbot_session {

// Whether the ultrasound probe's picture can be trusted now: blind() is "" or why not. Times are the session's.
struct ProbePictures {
  bool real = false;                                  // the real arm: a simulated picture proves nothing there
  std::string source, head, link;
  std::string holds, tool;                            // the tool on the arm, and the one the ultrasound node believes is on it
  std::optional<bool> mismatch;                       // the other end of the probe is the active one. none: nobody can tell
  std::optional<double> heard;                        // s since the probe's link said anything
  double now = 0.0, down = 0.0;                       // down: since when the lens is on the skin
  double status_at = -std::numeric_limits<double>::infinity(), pictured_at = status_at, back_at = status_at;
  double picture_timeout = 2.0, status_timeout = 1.5, silence = 0.25;
  double word_timeout = 5.0;                          // the status comes once a second, later when the node is busy

  std::string blind() const {
    if (real && (source == "sim" || source == "fake"))
      return "the ultrasound source is set to simulated pictures, not the real probe";
    if (now - pictured_at > picture_timeout) {
      if (now - status_at > status_timeout) return "the ultrasound software is not running";
      if (source == "mirror")
        return "the ultrasound picture is a mirrored screen's, which cannot show that it is live";
      if (link == "not joined" || link == "connecting" || link == "no model" || !heard || *heard > silence)
        return "the ultrasound probe is not linked (it is off, or off its Wi-Fi)";
      return "the ultrasound probe's picture is frozen";
    }
    if (back_at > down) return "the ultrasound pictures stopped on the skin";
    // A picture alone does not say what it is of: the end in the air shows one too, and so does a simulated probe.
    if (now - status_at > word_timeout) return "the ultrasound software sends pictures, but does not say what they are of";
    if (tool != holds)                                // then its word on the active end is about another tool
      return "the ultrasound software believes that " + (tool.empty() ? "no ultrasound probe" : "the " + tool) + " is fitted, but the arm holds the " +
             holds + " (start the stack again: it reads the tool once)";
    if (source == "probe" && !mismatch) return "the ultrasound probe does not say which of its ends is active";
    if (!mismatch.value_or(false)) return "";
    return "the ultrasound probe's " + std::string(head == "linear" ? "convex" : "linear") + " end is active, but its " + head +
           " end is the one fitted to the skin (hold the probe's button about 3 s to switch, "
           "then press it once if the picture freezes)";
  }
};

}  // namespace tatbot_session

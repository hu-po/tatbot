#pragma once
// What a goal leaves on disk: meta.json, program.json, motion.yaml, ledger.jsonl, console.log, run.jsonl, page.json,
// touch.json, bag/, and goals.jsonl where the stack asks for it. The log reader, Rerun, the dose report, the run history and an old run's resume read it.
#include <atomic>
#include <boost/json.hpp>
#include <functional>
#include <memory>
#include <rclcpp/node.hpp>
#include "rig.hpp"
#include "tatbot_session/journal.hpp"

namespace tatbot_session { class Publisher; }

namespace tatbot::native {
// Any thread may write a row, an event or a file: the keys and the follower do.
class Run {
 public:
  // The program.json of a run, before there is a Job. Refused: no such run. Changes nothing.
  static std::string saved(const Rig& rig, const std::string& id);
  // "ros-draw" or "ros-touch". Resuming: the same directory, and the program saved in it. `events`: the session's only one.
  Run(const rclcpp::Node::SharedPtr& node, std::shared_ptr<tatbot_session::Publisher> events, std::shared_ptr<const Rig> rig,
      const std::string& workflow, const Job* job);
  ~Run();                                             // closes the bag and marks an unfinished run as failed
  const std::string& id() const;
  const std::string& dir() const;
  void event(const std::string& kind, const std::string& text, const std::string& op = "");   // topic, log and run
  // Ledger, one append, on disk when it returns. `done` and `aborted` are also said as op_done, with how many strokes of the
  // run are done, and op_aborted. A `page` row gets the workspace that measured it: a resume keeps the page only for the same one.
  void row(const std::string& event, const std::string& op, std::optional<std::size_t> index = {},
           std::optional<double> arc_m = {}, const boost::json::object& more = {});
  void file(const std::string& name, const std::string& text);        // page.json, touch.json, station/...
  std::string ledger() const;                                         // the file so far
  boost::json::object workspace() const;                              // which needle and calibration a page is measured with
  std::string status(const std::string& op) const;                    // "", sent, aborted, done, skipped: its last row
  double arc(const std::string& op) const;                            // where to go on along it, design metres
  tatbot_session::DrawReport report(const Job& job) const;
  void finish(const std::string& status, int exit_code);      // events after it still go out: run_end, a landing
  std::atomic<bool> sheet_away{false};                // somebody waits for the sheet to come back or lie still: the light shows it
 private:
  struct Impl; std::unique_ptr<Impl> impl_;
};

// Tells the lamp what the session does, every 0.1 s for as long as the session lives, also between goals. Its own thread;
// a lamp that does not answer changes nothing. `facts`: App's, any thread: goal, waiting, stopped, latch_reason, sheet_away, run_id.
class Light {
 public:
  Light(std::shared_ptr<const Rig> rig, std::function<boost::json::object()> facts);
  ~Light();
 private:
  struct Impl; std::unique_ptr<Impl> impl_;
};
}  // namespace tatbot::native

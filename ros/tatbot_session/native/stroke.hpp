#pragma once
// One stroke's plan, the next one prepared while it is drawn, and the person's depth keys.
#include <functional>
#include "live.hpp"
#include "moves.hpp"
#include "run.hpp"

namespace tatbot::native {
struct StrokeAsk {
  std::string op;
  Page page;
  Shift shift;
  Joints from;
  double from_arc_m = 0.0, raise_m = 0.0;
  // `from` is this knot of the running plan (fly_splice), in the air: planned with hop_from_fly. none: from rest
  std::optional<Eigen::Index> joins_at;
};
struct Drawn {                                        // what a stroke's ledger row says when its motion has ended
  bool finished = true;                               // a stop in the last lift finds the line drawn: done, not to be gone on with
  double arc_m = 0.0;                                 // its whole length when finished, never less than where it started
  boost::json::object row;                            // line, line_t, line_arc: the track, pen down. reason, when it was stopped
};

class Strokes {
 public:
  Strokes(std::shared_ptr<const Rig> rig, std::shared_ptr<const Scene> scene);
  std::optional<std::string> refuses(const Job& job) const;           // off the print, a tool or pen mode it cannot ride
  // The pen, and the trims a resumed run had. Keeps `run`, for the pen_trim rows of the keys: it outlives this. A needle trimmed
  // deeper than its cap goes back to the cap on every page set up afresh, and that is written down too.
  void begin(const Job& job, Run& run);
  Rows drawing(const Job& job) const;                                 // every op's points, a scan's too, page metres
  Rows left(const Job& job, const Run& run) const;                    // of them what is still to draw, the next point first
  Rows points(const std::string& op, double from_arc_m = 0.0) const;  // one op's, from there on
  bool joined(const Job& job, std::size_t stroke, double ink_left_m) const;   // the next one is hopped to without stopping
  Motion hover(const StrokeAsk& ask);                                 // up first, then to a standoff over where it starts
  // This stroke's cartridge has no depth yet and wants one from the person: the program asks for it, or it is a needle on a person.
  bool holds(const std::string& op) const;
  // The depth hold: down to the next point and standing there, for one window, so that the person sets the depth with the keys and
  // takes it (Stop depth_taken). Bounded and checked as a plan is. A needle stands clear of the skin. none: holds() says no.
  std::optional<Motion> hold(const StrokeAsk& ask);
  // Its ledger row: `holding` with no `ended`, then `taken` or `left`.
  boost::json::object held(const std::string& op, const Moved* ended) const;
  // Depth bound and collisions inside, or Refused. Every plan keeps its own lift at the end. Fills in room_down_m and shift.
  Motion plan(const StrokeAsk& ask);
  // Plan the stroke that joins on, on a thread of its own, and put it in live->next. `now`: the skin's correction there, none
  // when nothing was read since the running stroke began. Asked for the plan and until the arm takes it: when it is none or has
  // moved by more than page.track.replan_m, the offer is taken back. Without an offer the running stroke ends with the pen up.
  void prepare(StrokeAsk following, std::shared_ptr<Live> live, std::function<std::optional<Shift>()> now);
  // For the ledger, as the viewer and the dose report read it (journal.hpp: StrokeCorrection, StrokeAdjustments, MeasuredLine).
  boost::json::object sent(const std::string& op) const;              // print_from_page and the raises it was planned with
  std::string said(const std::string& op) const;                      // op_sent's text: "302 knots, 3.0 s from arc 0.0 mm; ends ..."
  Drawn drawn(const std::string& op, const Page& page, const Moved& moved) const;
  void live(const Motion& running, std::shared_ptr<Live> live);       // the keys ride on this motion's own raise from now on
  // /tatbot/keys/<arm>; any thread. true: it was meant for the depth hold, and the needle must not get it.
  bool key(const std::string& name);
  double raise() const;                                               // the keys' trim for the cartridge on the arm
 private:
  struct Impl; std::shared_ptr<Impl> impl_;
};

// A scan's rows say these the same way (journal.hpp: StrokeCorrection, MeasuredLine).
// The points are the design's own, on its flat print, and so is what comes out: the skin carried them in the page's plane.
tatbot_motion::RowMatX2d carried(const Page& page, const Rows& points_xy, const Shift& shift);
boost::json::object correction(const Page& page, const Shift& shift, const Rows& points_xy);   // "sent": empty when it did not move
boost::json::object drawn_line(const Rig& rig, const Page& page, const Track& track);   // line, line_t, line_arc
}  // namespace tatbot::native

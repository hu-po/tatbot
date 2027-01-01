#pragma once
// Everything a needle adds: the machine, its ink, the snag guard, the dips and the cartridge changes.
#include "ask.hpp"
#include "eyes.hpp"
#include "moves.hpp"

namespace tatbot::native {
class Needle {
 public:
  Needle(std::shared_ptr<tatbot_session::MachineLink> machine, Arm& arm, const Moves& moves, const Eyes& eyes, Scene& scene,
         Ask& ask, std::shared_ptr<const Rig> rig);
  std::optional<std::string> refuses(const Job& job) const;           // switch silent, cap not declared, needle depth, ...
  // The palette is read, for a marker too: the scene keeps off it. A tool left in a cap is withdrawn: may move and may ask.
  void begin(const Job& job, Run& run, const Tell& tell, const Stopping& stopping);
  enum class Next { ready, again, land };                             // again: look at the skin afresh. A dip, or a person was asked
  using Asks = std::function<Answer(const std::string& why)>;         // over the skin: whoever asks there has it watched meanwhile
  // Dip when dry or when asked to. Leaves the machine off: looks and hovers come next. While its switch does not say so, a person is asked.
  Next before(const Job& job, std::size_t stroke, Run& run, const Tell& tell, const Stopping& stopping, const Asks& asks);
  // Before the pen stands over the skin for a person to set this stroke's depth: its cartridge is the one that is on the arm, and
  // its machine has answered that it is off. Refused: no.
  void rests(std::size_t stroke);
  // Before any way through the air with this needle: its machine has answered that it is off. Refused: no.
  void stands_still(const std::string& before);
  // Hovering over the start, right before the plan: machine on and confirmed. Asks the switch each time, because any wait for a
  // person has turned it off.
  Next start(const Job& job, std::size_t stroke, Run& run, const Tell& tell, const Stopping& stopping, const Asks& asks);
  // The program's own dip, and a rinse, or landing so that a person changes the cartridge. Both write their rows. A dip knows
  // no page: it ends high, over the place it left, and the next hover comes down on a page read since.
  Next dip(const Job& job, std::size_t index, Run& run, const Tell& tell, const Stopping& stopping);
  Next change(const Job& job, std::size_t index, Run& run, const Tell& tell, const Stopping& stopping);
  struct Dead { std::string why; double since; };                      // session clock
  std::optional<Dead> dead() const;                                   // the machine was started, and its switch no longer says that it runs
  Guard guard() const;                                                // snag while a needle may be in the work, else none
  double metres_left() const;                                         // of ink; infinite for a pen
  void live(double from_arc_m, std::shared_ptr<Live> live);           // this stroke runs: it stops where the ink ends (Live::until)
  void drew(double metres);
  void key(const std::string& name);                                  // dip, fewer_dips. Any thread. After Strokes::key
  // After a snag, at once, whoever else wants to stop: machine off, freed, a standoff out along the needle with the guard still
  // on. false: it is still held there, and a person has to free the needle.
  bool withdraw(Run& run);
  void off();                                                         // machine off. Waits 0.1 s at most for its switch to say so
 private:
  bool powered() const;                                               // the cartridge on the arm: a machine drives it
  Next dip_for(const std::string& resource, const std::string& op, std::size_t index, const Tell& tell, const Stopping& stopping);
  struct Impl; std::shared_ptr<Impl> impl_;
};
}  // namespace tatbot::native

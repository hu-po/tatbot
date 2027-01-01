#pragma once
// What the adapter needs from an arm: the xArm SDK (sdk=real), the built-in fake (sdk=fake) or, where it is
// built, the simulator's lockstep backend (sdk=sim).
// read() and command() run on the control thread (UDP on the SDK); set_position_mode(),
// disconnect() and error() are TCP round trips (~1.5 ms) and run only on the 10 Hz aux thread or
// during lifecycle transitions, serialized by the adapter. connect() may follow disconnect().
#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <utility>

#include "tatbot_hardware/core.hpp"

namespace tatbot_hardware
{

class Backend
{
public:
  virtual ~Backend() = default;
  virtual void connect() = 0;                                // may throw; on the real-time helper thread
  virtual Feedback read() = 0;
  virtual void command(const Vec7 & q, const Vec7 & qd) = 0;  // position mode, velocity feed-forward
  virtual void set_position_mode() = 0;
  virtual void disconnect() = 0;                             // close the session: the controller idles
  virtual std::string error() = 0;                           // "" when healthy or not connected
  // Non-blocking error check safe on the 400 Hz control thread (reads already-parsed report state, never blocks on
  // TCP I/O). Backends whose error() needs TCP keep the default empty return and rely on the aux thread.
  virtual std::string fast_error() {return "";}
  // Hardware settings applied at connect, for the flight log.
  virtual std::string describe() const {return "";}
  // What the controller holds after connect(), read back as one JSON object (versions, gains per mode, joint
  // characteristics, joint limits) for the run; empty for the fake. A TCP round trip per getter.
  virtual std::string snapshot() {return "";}
  // Once per control cycle, at the end of write(): the trajectory controller's command, what the core sent and its
  // state. A simulator steps its world here; the fake and the SDK do nothing.
  virtual void tick(const Commands &, const Output &, Phase, bool /*latched*/) {}
  // The backend's own clock (s), when it owns time (a simulator); NaN: the adapter's steady clock.
  virtual double clock_s() const {return std::numeric_limits<double>::quiet_NaN();}
};

// The simulator's lockstep backend (sim_wire.hpp): its server's endpoint (tcp://host:port), the arm, and the wall
// times that bound it: keepalive_s without a tick before it steps on its own, reply_timeout_s for one STATE, and
// connect_timeout_s for the server to accept. loop_now_ns, when set, reads the control loop's own clock (the
// controller manager's): a step returns once that clock has the time it published, so the loop's sleep until
// the next cycle never has to be woken by /clock.
struct SimOptions
{
  std::string endpoint, arm;
  double keepalive_s = 0.1, reply_timeout_s = 30, connect_timeout_s = 30;
  std::function<int64_t()> loop_now_ns;
};

// nullptr when built without the sim backend (src/sim_backend.cpp absent). Throws when another sim arm in this
// process already owns the clock.
std::unique_ptr<Backend> make_sim_backend(const SimOptions & options);

// sdk=real on a UFACTORY xArm (src/xarm_backend.cpp): the controller's address, the load on its flange (the end
// effector and tool; a NaN mass keeps the controller's), its collision sensitivity (0-5; -1 keeps the controller's)
// and the rate the sender thread resends the latest command at.
struct XArmOptions
{
  std::string ip;
  double payload_mass_kg = std::numeric_limits<double>::quiet_NaN();
  std::array<double, 3> payload_com_m{};
  int collision_sensitivity = -1;
  double send_rate_hz = 250.0;
};

// nullptr when built without UFACTORY's SDK (TATBOT_XARM_SDK off or no fetch possible).
std::unique_ptr<Backend> make_xarm_backend(const XArmOptions & options);

struct FakeOptions
{
  double dt = 0.0025;           // one command() advances the model by dt (the 400 Hz tick)
  double tau = 0.02;            // first-order tracking time constant
  // A pure delay before the tracking lag. The xArm's fake plant supplies this from the arm model.
  double delay_s = 0.0;
  Vec7 start{0, 0, 0, 0, 0, 1.5707963267948966, 0};
  int zero_reads = 0;           // report an all-zero pose for this many reads (SDK start-up)
  TipFk fk;                     // with page_z: the tip may not go below page_z (base frame)
  double page_z = -std::numeric_limits<double>::infinity();
  // > 0: the page gives like the arm and EE mount under load (~1500 N/m) instead of stopping the tip: the tip passes
  // below page_z and the joints report the external torques J^T f of f = k * depth along tcp +z.
  double page_stiffness_n_m = 0;
  // With that: what a joint's effort says of its own motion while it is told to go faster than friction_rad_s. Its friction, against
  // its way, goes as it slows, and a touch guard takes that for a push. On top the effort wanders by wander_nm (one sigma, over
  // kWanders_s), and a guard may take that for one, too. The joint's own speed would not do: on a busy computer that trembles about
  // the limit, and the friction fades instead.
  Vec7 friction_nm{}, wander_nm{};
  double friction_rad_s = 0;
  // The page goes down this fast from a unix time on, as a person sinks into a chair.
  double page_sinks_m_s = 0, page_sinks_from = 0;
};

// The xArm's own, from its 400 Hz flight records of 2026-12-23 and 31. At rest, and under 0.010 rad/s, its efforts stand still.
// Along the tool it is 1.6 N (one sigma) at 3 to 8 mm/s with nothing touched, and a 2 N touch guard trips in the air.
inline constexpr Vec7 kXArmFriction_nm{1.2, 1.1, 1.0, 0.9, 0.9, 0.1, 0.2}, kXArmWander_nm{0.3, 0.42, 0.2, 0.33, 0.15, 0.18, 0.3};
inline constexpr double kXArmFrictionFrom_rad_s = 0.010, kWanders_s = 0.05;

// First-order tracking of the position target plus the velocity feed-forward; a page plane that
// blocks the tip; error, effort, velocity and freeze injection for the interlock tests.
class FakeBackend : public Backend
{
public:
  explicit FakeBackend(FakeOptions options = {});
  void connect() override;
  Feedback read() override;
  void command(const Vec7 & q, const Vec7 & qd) override;
  void set_position_mode() override;
  void disconnect() override;
  std::string error() override;
  std::string fast_error() override;

  void set_idle();
  void inject_error(const std::string & text);
  void refuse_connect(bool refuse);   // connect() throws, as at a controller that does not answer
  void set_effort(size_t joint, double value);
  void set_velocity_offset(size_t joint, double value);
  void set_frozen(bool frozen);
  // What the last command() received, and whether the motors are idle.
  Vec7 last_q() const;
  Vec7 last_qd() const;
  bool idle() const;
  bool connected() const;
  int commands() const;
  int connects() const;

private:
  mutable std::mutex mutex_;
  std::mt19937 chance_{1};
  Vec7 wander_{};
  FakeOptions o_;
  Feedback state_;
  Vec7 last_q_{}, last_qd_{}, velocity_offset_{};
  std::deque<std::pair<Vec7, Vec7>> delayed_;   // the commands still in flight, oldest first
  std::string error_;
  bool idle_ = true, frozen_ = false, connected_ = false, refuse_connect_ = false;
  int reads_ = 0, commands_ = 0, connects_ = 0;
};

}  // namespace tatbot_hardware

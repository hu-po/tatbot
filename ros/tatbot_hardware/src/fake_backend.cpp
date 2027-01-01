#include "tatbot_hardware/backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <tuple>

namespace tatbot_hardware
{

FakeBackend::FakeBackend(FakeOptions options)
: o_(std::move(options))
{
  state_.q = o_.start;
}

void FakeBackend::connect()
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (refuse_connect_) {throw std::runtime_error("fake arm: the controller does not answer");}
  connected_ = true;
  ++connects_;
}

Feedback FakeBackend::read()
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (!connected_) {throw std::runtime_error("fake arm: not connected");}
  Feedback fb = state_;
  for (size_t i = 0; i < kJoints; ++i) {fb.qd[i] += velocity_offset_[i];}
  if (reads_++ < o_.zero_reads) {return Feedback{};}
  return fb;
}

void FakeBackend::command(const Vec7 & q, const Vec7 & qd)
{
  std::lock_guard<std::mutex> lock(mutex_);
  last_q_ = q;
  last_qd_ = qd;
  ++commands_;
  if (idle_ || frozen_ || !error_.empty()) {
    state_.qd.fill(0.0);
    return;
  }
  // The command delay_s ago: until one is that old, the arm holds where it stands.
  Vec7 target = q, feed = qd;
  if (o_.delay_s > 0) {
    delayed_.emplace_back(q, qd);
    if (delayed_.size() <= static_cast<size_t>(std::lround(o_.delay_s / o_.dt))) {
      target = state_.q;
      feed.fill(0.0);
    } else {
      std::tie(target, feed) = delayed_.front();
      delayed_.pop_front();
    }
  }
  const double now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
  const double page_z = o_.page_z - o_.page_sinks_m_s * std::max(0.0, now - o_.page_sinks_from);
  Vec7 next = state_.q;
  for (size_t i = 0; i < kJoints; ++i) {
    next[i] += o_.dt * (feed[i] + (target[i] - state_.q[i]) / o_.tau);
  }
  if (o_.page_stiffness_n_m > 0 && o_.fk) {
    // A sprung page: the tip goes through, and the joints feel J^T f (finite-difference Jacobian).
    const TipPose tip = o_.fk(next);
    const double depth = std::max(0.0, page_z - tip.p[2]);
    for (size_t j = 0; j < kJoints; ++j) {
      Vec7 dq = next;
      dq[j] += 1e-6;
      const TipPose pj = o_.fk(dq);
      double tau = 0;
      for (size_t i = 0; i < 3; ++i) {tau += (pj.p[i] - tip.p[i]) / 1e-6 * o_.page_stiffness_n_m * depth * tip.z[i];}
      const double keeps = std::exp(-o_.dt / kWanders_s);
      wander_[j] = keeps * wander_[j] + std::sqrt(1.0 - keeps * keeps) * std::normal_distribution<double>(0.0, 1.0)(chance_);
      if (std::fabs(feed[j]) > o_.friction_rad_s) {tau += o_.wander_nm[j] * wander_[j] - std::copysign(o_.friction_nm[j], feed[j]);}
      state_.effort[j] = tau;
    }
  } else if (o_.fk && o_.fk(next).p[2] < page_z && o_.fk(next).p[2] < o_.fk(state_.q).p[2]) {
    next = state_.q;   // the paper stops the tip; the commanded pose runs ahead of it
  }
  for (size_t i = 0; i < kJoints; ++i) {state_.qd[i] = (next[i] - state_.q[i]) / o_.dt;}
  state_.q = next;
}

void FakeBackend::set_position_mode()
{
  std::lock_guard<std::mutex> lock(mutex_);
  idle_ = false;
}

void FakeBackend::disconnect()
{
  std::lock_guard<std::mutex> lock(mutex_);
  idle_ = true;   // the SDK's cleanup() idles every motor
  connected_ = false;
  delayed_.clear();   // an idle arm drops what was in flight
}

void FakeBackend::set_idle()
{
  std::lock_guard<std::mutex> lock(mutex_);
  idle_ = true;
  delayed_.clear();
}

std::string FakeBackend::error()
{
  std::lock_guard<std::mutex> lock(mutex_);
  return connected_ ? error_ : "";
}

std::string FakeBackend::fast_error()
{
  return error();
}

void FakeBackend::inject_error(const std::string & text)
{
  std::lock_guard<std::mutex> lock(mutex_);
  error_ = text;
}

void FakeBackend::refuse_connect(bool refuse)
{
  std::lock_guard<std::mutex> lock(mutex_);
  refuse_connect_ = refuse;
}

void FakeBackend::set_effort(size_t joint, double value)
{
  std::lock_guard<std::mutex> lock(mutex_);
  state_.effort.at(joint) = value;
}

void FakeBackend::set_velocity_offset(size_t joint, double value)
{
  std::lock_guard<std::mutex> lock(mutex_);
  velocity_offset_.at(joint) = value;
}

void FakeBackend::set_frozen(bool frozen)
{
  std::lock_guard<std::mutex> lock(mutex_);
  frozen_ = frozen;
}

Vec7 FakeBackend::last_q() const {std::lock_guard<std::mutex> lock(mutex_); return last_q_;}
Vec7 FakeBackend::last_qd() const {std::lock_guard<std::mutex> lock(mutex_); return last_qd_;}
bool FakeBackend::idle() const {std::lock_guard<std::mutex> lock(mutex_); return idle_;}
bool FakeBackend::connected() const {std::lock_guard<std::mutex> lock(mutex_); return connected_;}
int FakeBackend::commands() const {std::lock_guard<std::mutex> lock(mutex_); return commands_;}
int FakeBackend::connects() const {std::lock_guard<std::mutex> lock(mutex_); return connects_;}

}  // namespace tatbot_hardware

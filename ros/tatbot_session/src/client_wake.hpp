#pragma once
#include <exception>

namespace tatbot_session::client {
// A failed deactivation never licenses a hardware transition. Once both
// controllers are off, attempt to restore them even if the cycle fails: the
// hardware first, because no controller starts on hardware that is inactive.
template <class Device>
void cycle(Device& device) {
  device.controllers(false);
  try {
    device.hardware(false);
    device.hardware(true);
  } catch (...) {
    const auto why = std::current_exception();
    try { device.hardware(true, true); } catch (...) {}
    try { device.controllers(true); } catch (...) {}
    std::rethrow_exception(why);
  }
  device.controllers(true);
}
}  // namespace tatbot_session::client

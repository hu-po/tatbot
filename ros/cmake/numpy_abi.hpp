#pragma once

#include <pybind11/pybind11.h>

#include <string>

namespace tatbot {

// Older pybind11 reads NumPy 1 array structs directly. Import can succeed
// under NumPy 2 and then crash on the first array or Eigen conversion.
inline void check_numpy_abi() {
#if PYBIND11_VERSION_HEX < 0x020C0000 || defined(PYBIND11_NUMPY_1_ONLY)
  const auto version = pybind11::module_::import("numpy").attr("__version__").cast<std::string>();
  if (version.rfind("1.", 0) != 0) {
    throw pybind11::import_error(
        "This Tatbot binding requires NumPy 1.x, found " + version +
        ". Use the ROS interpreter or rebuild with pybind11 >= 2.12 and NumPy 2 support.");
  }
#endif
}

}  // namespace tatbot

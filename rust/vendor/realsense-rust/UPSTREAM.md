This directory copies the Apache-2.0 `realsense-rust` 1.3.0 crate from
crates.io, archive SHA-256
`7595b5cfd3d9c7f11419904869f85aa1813ac501bdb8a519ed34a8ba2b463609`
(upstream revision `e7aacc112d435e72c23e86de46f83dbcdfd2e14c`). The original
`LICENSE`, `AUTHORS.md`, and `README.md` are retained.

Tatbot's functional changes are limited to the package manifest and build
script, a feature-gated `Device::raw_device_time_ms` method and SDK-version
constant, and `Context::with_settings`. The overhead owner uses
`Context::with_settings` to enable DDS for its Ethernet camera through
`rs2_create_context_ex`. No workspace feature enables the vendored raw-clock
method. Enabling it directly requires librealsense2 SDK 2.58.4 or newer.
`AUTHORS.md` has its trailing blank line removed to pass the repository
whitespace check.
The upstream inline unit tests are left out.

#pragma once

namespace tatbot_session {
// Private child descriptor installed by posix_spawn, after stdin/out/err.
inline constexpr int receipt_fd = 3;
}

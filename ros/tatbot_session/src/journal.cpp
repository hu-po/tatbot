#include "tatbot_session/journal.hpp"
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <boost/json.hpp>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <system_error>

#include "tatbot_session/stroke_ticker.hpp"

namespace tatbot_session {
namespace {
[[noreturn]] void fail(int code, const std::string& path) {
  throw std::system_error(code, std::generic_category(), path);
}
class File {
 public:
  explicit File(const std::string& path, bool reading = false) : path_(path) {
    const int flags = reading ? O_RDONLY | O_NONBLOCK : O_RDWR | O_APPEND | O_CREAT;
    do { fd_ = ::open(path.c_str(), flags | O_CLOEXEC, 0666); }
    while (fd_ == -1 && errno == EINTR);
    if (reading && fd_ == -1 && errno == ENOENT) return;
    if (fd_ < 0) fail(errno, path_);
  }
  ~File() { if (fd_ >= 0) ::close(fd_); }
  File(const File&) = delete;
  File& operator=(const File&) = delete;

  std::string snapshot() const {
    if (fd_ < 0) return {};
    struct stat info;
    while (::flock(fd_, LOCK_SH) < 0) if (errno != EINTR) fail(errno, path_);
    if (::fstat(fd_, &info) < 0) fail(errno, path_);
    if (!S_ISREG(info.st_mode)) return {};
    std::string bytes(info.st_size, '\0');
    for (std::size_t offset = 0; offset < bytes.size();) {
      auto n = ::read(fd_, bytes.data() + offset, bytes.size() - offset);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) fail(n < 0 ? errno : EIO, path_);
      offset += n;
    }
    return bytes;
  }

  void append(std::string_view text, bool sync) {
    // Lock the actual inode so two handles cannot both repair a torn tail.
    while (::flock(fd_, LOCK_EX) < 0) if (errno != EINTR) fail(errno, path_);
    struct stat mine, there;                          // `tatbot logs compact` may have put a new index in its place meanwhile
    if (::fstat(fd_, &mine) < 0) fail(errno, path_);
    if (::stat(path_.c_str(), &there) < 0 || mine.st_ino != there.st_ino) return File(path_).append(text, sync);
    const auto size = ::lseek(fd_, 0, SEEK_END);
    if (size < 0) fail(errno, path_);
    if (size) {
      char last;
      ssize_t read;
      do { read = ::pread(fd_, &last, 1, size - 1); } while (read < 0 && errno == EINTR);
      if (read != 1) fail(read < 0 ? errno : EIO, path_);
      if (last != '\n') write_all("\n");
    }
    write_all(text);
    if (sync) {
      while (::fsync(fd_) < 0) if (errno != EINTR) fail(errno, path_);
    }
    const int result = ::close(fd_);
    fd_ = -1;
    if (result != 0) fail(errno, path_);
  }

 private:
  void write_all(std::string_view data) {
    while (!data.empty()) {
      const auto n = ::write(fd_, data.data(), data.size());
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) fail(n < 0 ? errno : EIO, path_);
      data.remove_prefix(static_cast<size_t>(n));
    }
  }
  const std::string& path_;
  int fd_{-1};
};

// Round the original binary value as Python round(x, digits) does. Scaling
// first can manufacture a tie. Fixed conversion also preserves negative zero.
double recorded(double value, int digits) {
  if (!std::isfinite(value)) return value;
  char buffer[std::numeric_limits<double>::max_exponent10 + 16];
  const auto end = std::to_chars(buffer, buffer + sizeof buffer, value, std::chars_format::fixed, digits);
  double result;
  if (end.ec != std::errc{} || std::from_chars(buffer, end.ptr, result).ec != std::errc{})
    throw std::runtime_error("cannot round ledger value");
  return result;
}
}  // namespace

double ledger_utc(double seconds) { return recorded(seconds, 3); }
double ledger_clock(double seconds) { return recorded(seconds, 6); }

double ledger_distance(double metres) { return recorded(metres, 6); }

boost::json::object StrokeCorrection::row() const {
  auto page = print_from_page;
  for (auto& axis : page)
    for (auto& x : axis) x = ledger_distance(x);
  return {{"correction_m", {ledger_distance(mean[0]), ledger_distance(mean[1])}},
          {"correction_max_m", ledger_distance(maximum)},
          {"print_from_page", boost::json::value_from(page)}};
}

boost::json::object MeasuredLine::row() const {
  boost::json::object out{{"line", boost::json::value_from(line)}, {"line_t", boost::json::value_from(line_t)},
                          {"line_arc", boost::json::value_from(line_arc)}};
  if (line_start_s) out["line_start_s"] = *line_start_s;
  return out;
}

void append_stroke_samples(MeasuredLine& line, const std::vector<StrokeSample>& samples) {
  if (samples.empty()) return;
  if (!line.line_start_s) line.line_start_s = samples.front().stamp;
  for (const auto& p : samples) {
    line.line.push_back({p.xy.x(), p.xy.y()});
    line.line_t.push_back(recorded(p.stamp - *line.line_start_s, 3));
    line.line_arc.push_back(recorded(p.arc, 7));
  }
}

std::string ledger_snapshot(const std::string& path) {
  return File(path, true).snapshot();
}

void append_ledger(const std::string& path, std::string_view lines) {
  if (lines.empty()) return;
  File(path).append(lines, true);
}
void append_log(const std::string& path, std::string_view lines) { File(path).append(lines, false); }

std::string read_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  return {std::istreambuf_iterator<char>(in), {}};    // a read that fails on the way throws too: half a file is never the file
}
void replace_file(const std::string& path, std::string_view text) {
  const auto fresh = path + "." + std::to_string(::getpid()) + ".tmp";
  std::ofstream out(fresh, std::ios::trunc);
  out << text;
  out.close();
  if (!out) throw std::runtime_error("cannot write " + fresh);
  std::filesystem::rename(fresh, path);
}

std::string artifact_json(const boost::json::value& document) { return boost::json::serialize(document) + "\n"; }
std::string ledger_json(const boost::json::object& row) { return boost::json::serialize(row); }
}  // namespace tatbot_session

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <boost/json.hpp>

namespace tatbot_session {

// The whole ledger, or "" when there is none yet.
std::string ledger_snapshot(const std::string& path);
// Whole lines in one write, under a lock and synced. A torn last line of an earlier crash is closed first.
void append_ledger(const std::string& path, std::string_view lines);
// The same without the sync, for the log and the index: no resume stands on those.
void append_log(const std::string& path, std::string_view lines);
// A whole file. Throws when it cannot be read.
std::string read_file(const std::string& path);
// All of the new text or the old file: written beside it, then renamed over it.
void replace_file(const std::string& path, std::string_view text);

double ledger_utc(double seconds);
double ledger_clock(double seconds);
double ledger_distance(double metres);

// What a stroke was moved by when it was sent, against its design.
struct StrokeCorrection {
  std::array<double, 2> mean;
  double maximum;
  std::array<std::array<double, 3>, 2> print_from_page;
  boost::json::object row() const;
};

// A file of the run, and one row of its ledger without the newline.
std::string artifact_json(const boost::json::value& document);
std::string ledger_json(const boost::json::object& row);

// The drawn line as the arm's joints told it.
struct StrokeSample;
struct MeasuredLine {
  std::vector<std::array<double, 2>> line;
  std::vector<double> line_t, line_arc;
  std::optional<double> line_start_s;
  boost::json::object row() const;
};
void append_stroke_samples(MeasuredLine& line, const std::vector<StrokeSample>& samples);

struct DrawReport {
  uint32_t done = 0, skipped = 0;
  std::vector<std::string> uncertain;
  std::string run_id, run_dir;
};
}  // namespace tatbot_session

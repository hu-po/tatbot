#include "tatbot_bridge/tracking.hpp"

#include <algorithm>
#include <stdexcept>
#include "tatbot_bridge/fixed_page.hpp"

namespace tatbot_bridge {
namespace {

template <typename T>
void append(std::deque<T>& queue, T value, std::size_t limit = 64) {
  if (queue.size() == limit) queue.pop_front();
  queue.push_back(std::move(value));
}

TrackingPose placed(const Mat4d& frame_from_world, const std::string& frame, const std::string& arm,
                    const PoseSample& sample) {
  const Mat4d pose = frame_from_world * sample.world_from_it;
  return {arm, frame, sample.stamp_ns, {pose(0, 3), pose(1, 3), pose(2, 3)},
          matrix_to_quat_xyzw(pose.topLeftCorner<3, 3>()), make_covariance(sample.sigma_m, sample.sigma_rad)};
}

}  // namespace

TrackingQueue::TrackingQueue(const Registrations& registrations) {
  for (const auto& [arm, world_from_base] : registrations) {
    if (!world_from_base.allFinite() || std::abs(world_from_base.determinant()) < 1e-12)
      throw std::invalid_argument("invalid world_from_arm_base for " + arm);
    base_from_world_.emplace_back(arm, world_from_base.inverse());
  }
}

void TrackingQueue::push_ee(std::string arm, std::string data) {
  std::lock_guard lock(mutex_);
  append(ee_, std::make_pair(std::move(arm), std::move(data)));
}

void TrackingQueue::push_head(std::string data) {
  std::lock_guard lock(mutex_);
  append(heads_, std::move(data));
}

void TrackingQueue::push_page(std::string data) {
  std::lock_guard lock(mutex_);
  append(pages_, std::move(data));
}

void TrackingQueue::push_body(std::string_view data) {
  if (auto turn = parse_body(data)) {
    std::lock_guard lock(mutex_);
    append(turns_, std::move(*turn), 16);
  }
}

TrackingBatch TrackingQueue::drain(int64_t now_ns) {
  decltype(ee_) ee;
  decltype(heads_) heads, pages;
  decltype(turns_) turns;
  {
    std::lock_guard lock(mutex_);
    ee.swap(ee_);
    heads.swap(heads_);
    pages.swap(pages_);
    // A turn may appear in multiple page messages within the recency window.
    if (!pages.empty()) turns = turns_;
  }

  TrackingBatch batch;
  const bool registered = !base_from_world_.empty();
  const std::string frame = registered ? base_frame(base_from_world_.front().first) : "world";
  const Mat4d frame_from_world = registered ? base_from_world_.front().second : Mat4d(Mat4d::Identity());
  for (const auto& [arm, data] : ee) {
    const auto it = std::find_if(base_from_world_.begin(), base_from_world_.end(),
                                 [&, name = arm](const auto& item) { return item.first == name; });
    if (it == base_from_world_.end()) continue;
    if (auto sample = parse_ee(data)) batch.poses.push_back(placed(it->second, base_frame(arm), arm, *sample));
  }
  for (const auto& data : heads)
    if (auto sample = parse_head(data)) batch.poses.push_back(placed(frame_from_world, frame, "", *sample));
  const auto body = recent_turns(turns, now_ns);
  for (const auto& data : pages) {
    auto page = parse_constellation(data);
    if (!page) continue;
    page->corners = transformed(frame_from_world, page->corners);
    page->curved = transformed(frame_from_world, page->curved);
    batch.pages.push_back(constellation_message(*page, frame, body));
  }
  return batch;
}

}  // namespace tatbot_bridge

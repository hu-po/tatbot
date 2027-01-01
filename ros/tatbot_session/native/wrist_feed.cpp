#include "wrist_feed.hpp"
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <boost/asio/io_context.hpp>
#include <boost/asio/local/stream_protocol.hpp>
#include <boost/asio/read.hpp>
#include <boost/endian/buffers.hpp>
#include <boost/json.hpp>

namespace tatbot::native::wrist {
namespace asio = boost::asio;
namespace json = boost::json;
namespace {
using Clock = std::chrono::steady_clock;
using Socket = asio::local::stream_protocol::socket;
const char* name(Role role) { return role == Role::wrist_1 ? "wrist_1" : "wrist_2"; }

// visiond writes every attribute as text.
const json::string& text(const json::object& attributes, const char* key) { return attributes.at(key).as_string(); }
double number(const json::object& attributes, const char* key) { return json::parse(text(attributes, key)).to_number<double>(); }

Optics optics(const json::object& attributes) {
  const auto said = json::parse(text(attributes, "intrinsics"));
  Optics out;
  const auto at = [&](const char* key) { return said.at(key).to_number<double>(); };
  out.k << at("fx"), 0, at("ppx"), 0, at("fy"), at("ppy"), 0, 0, 1;
  for (int i = 0; i < 5; ++i) out.dist[i] = said.at("distortion_coefficients").at(i).to_number<double>();
  out.width = said.at("width").to_number<int>(), out.height = said.at("height").to_number<int>();
  if (!out.k.allFinite() || !out.dist.allFinite() || out.k(0, 0) <= 0.0 || out.k(1, 1) <= 0.0) throw std::runtime_error("no lens");
  return out;
}

std::vector<Tag> tags(const json::object& attributes) {
  std::vector<Tag> out;
  const auto rows = json::parse(text(attributes, "tags"));
  for (const auto& row : rows.as_array()) {
    Tag tag{row.at("id").to_number<int>(), row.at("hamming").to_number<int>(), row.at("margin").to_number<double>(), {}};
    for (int i = 0; i < 4; ++i)
      for (int k = 0; k < 2; ++k) tag.px(i, k) = row.at("px").at(i).at(k).to_number<double>();
    out.push_back(std::move(tag));
  }
  return out;
}
}  // namespace

struct Feed::Impl {
  std::string socket;
  std::map<std::string, Role> serials;
  std::function<double(std::int64_t)> session_clock;
  mutable std::mutex mutex;
  mutable std::condition_variable came;
  struct Camera { FramePtr newest; Clock::time_point at; std::string ill; };   // when its last picture came, and what was wrong with that
  std::map<Role, Camera> cameras;
  std::string trouble = "visiond has not answered yet";   // of the whole connection. "" while it is up
  const Clock::time_point began = Clock::now();
  bool over = false;
  std::thread thread;
  asio::io_context io;
  Socket visiond{io};                                   // the thread's own. Closing the feed only shuts it down, and that ends a read

  void take(void* into, std::size_t bytes) {            // all of them, or it throws
    boost::system::error_code failed;
    asio::read(visiond, asio::buffer(into, bytes), failed);
    if (failed) throw std::runtime_error(failed == asio::error::eof ? "visiond closed the connection" : "reading from visiond: " + failed.message());
  }

  // One message: a length, that much JSON, then the bytes of each frame in their order. What breaks the stream throws.
  // What is only a bad picture is said for its camera, and the stream goes on.
  void message() {
    boost::endian::big_uint32_buf_t length;
    take(&length, sizeof length);
    const std::size_t size = length.value();
    if (size == 0 || size > (4u << 20)) throw std::runtime_error("visiond sent a header of " + std::to_string(size) + " bytes");
    std::string header(size, '\0');
    take(header.data(), size);
    const auto set = json::parse(header);
    if (set.at("magic") != "tatbot-vision-frame-set" || set.at("version") != 1)
      throw std::runtime_error("what answers on the socket is not this visiond");
    auto frame = std::make_shared<Frame>();
    const json::object *color = nullptr, *depth = nullptr;
    for (const auto& one : set.at("frames").as_array()) {
      const auto& payload = one.at("payload").as_object();
      const auto* video = payload.if_contains("Video");
      const auto* ranged = payload.if_contains("Depth");
      const auto& said = video ? *video : ranged ? *ranged : throw std::runtime_error("visiond sent a frame of another kind");
      const auto bytes = said.at("bytes").to_number<std::size_t>();
      if (bytes > (64u << 20) || bytes % 2) throw std::runtime_error("visiond sent a frame of " + std::to_string(bytes) + " bytes");
      if (video) {
        frame->yuyv.resize(bytes);
        take(frame->yuyv.data(), bytes);
        color = &one.at("metadata").as_object();
        if (said.at("format") != "yuyv") color = nullptr;
      } else {
        frame->depth.resize(bytes / 2);               // both ends are little-endian
        take(frame->depth.data(), bytes);
        depth = &one.at("metadata").as_object();
      }
    }
    if (!color) throw std::runtime_error("visiond sent a set without a yuyv picture");
    std::string ill;
    std::optional<Role> role;
    try {
      const auto& attributes = color->at("attributes").as_object();
      frame->serial = text(attributes, "device_serial");
      const auto known = serials.find(frame->serial);
      if (known == serials.end()) {
        std::lock_guard lock(mutex);
        stranger = "visiond sends a camera that is not this arm's: " + frame->serial;
        return;
      }
      role = frame->role = known->second;
      if (!attributes.contains("tags")) throw std::runtime_error("its pictures were not searched for stickers: visiond is too old");
      frame->tags = tags(attributes);
      frame->epoch = text(attributes, "capture_epoch");
      frame->sequence = color->at("sequence").to_number<std::uint64_t>();
      frame->optics = optics(attributes);
      frame->ros_ns = color->at("timestamps").at("normalized_unix_ns").to_number<std::int64_t>();   // the end of the exposure
      // A date that cannot be: joined to the arm's way it puts the picture where the arm was not, or nowhere. Seen for a minute
      // after the camera's own clock turned over, up to 1.4 s too old and 0.2 s in the future. The others came 0.01 to 0.38 s old.
      const double age = 1e-9 * double(color->at("timestamps").at("host_unix_ns").to_number<std::int64_t>() - frame->ros_ns);
      if (age < -0.05 || age > 0.7) {
        char said[120];
        std::snprintf(said, sizeof said, "its pictures carry a wrong time (%.2f s old as they came). This passes within two minutes: then start again", age);
        throw std::runtime_error(said);
      }
      const double exposure = number(attributes, "actual_exposure_us") * 1e-6;
      if (!(exposure > 0.0 && exposure <= 0.1)) throw std::runtime_error("its pictures do not say how long they were exposed");
      if (!depth) throw std::runtime_error("its pictures come without depth");
      const auto& ranged = depth->at("attributes").as_object();
      if (text(ranged, "aligned_to") != color->at("sensor_name").as_string()) throw std::runtime_error("its depth is not laid on its colour");
      frame->depth_units_m = number(ranged, "depth_units_m");
      const auto* laid = ranged.if_contains("alignment_calibration");       // how the depth lens stands in the colour lens's frame
      if (!laid) throw std::runtime_error("its depth does not say how its lens stands: update visiond");
      const auto said = json::parse(laid->as_string());
      if (said.at("schema") != "tatbot.realsense-native-alignment/1" || said.at("aligned_depth_value_axis") != "native_depth_z")
        throw std::runtime_error("its depth is laid on its colour in a way this program does not know");
      const auto turn = json::value_to<std::vector<double>>(said.at("rotation")), shift = json::value_to<std::vector<double>>(said.at("translation"));
      if (turn.size() != 9 || shift.size() != 3) throw std::runtime_error("its depth does not say how its lens stands");
      frame->depth_axis = {turn[6], turn[7], turn[8]};               // arm-model: not joints. Column by column, so its last column
      frame->depth_shift_m = frame->depth_axis.dot(Eigen::Vector3d(shift[0], shift[1], shift[2]));
      if (!(std::abs(frame->depth_axis.norm() - 1.0) < 1e-3)) throw std::runtime_error("its depth does not say how its lens stands");
      const auto pixels = std::size_t(frame->optics.width) * std::size_t(frame->optics.height);
      if (frame->depth.size() != pixels || frame->yuyv.size() != 2 * pixels) throw std::runtime_error("its pictures have another size than its lens");
      frame->exposed_to = session_clock(frame->ros_ns);
      frame->exposed_from = frame->exposed_to - exposure;
    } catch (const std::exception& error) {
      ill = error.what();
    }
    if (!role) throw std::runtime_error("a picture from visiond names no camera: " + ill);
    std::lock_guard lock(mutex);
    auto& camera = cameras[*role];
    camera.ill = ill, camera.at = Clock::now();
    if (!ill.empty()) return;
    // A camera that was opened again starts afresh: its frames before that are not to be mixed with these.
    if (camera.newest && camera.newest->epoch == frame->epoch && camera.newest->exposed_from >= frame->exposed_from) return;
    camera.newest = std::move(frame);
    came.notify_all();
  }

  // visiond throws out a reader that was once 20 ms late. That costs one picture: it is asked again at once. A visiond that
  // does not answer, or hangs up before its first set is through, is asked again after half a second.
  void read() {
    while (true) {
      bool served = false;
      std::string why;
      try {
        Socket fresh(io);
        try {
          fresh.connect(socket);
        } catch (const boost::system::system_error& error) {
          throw std::runtime_error("visiond does not answer on " + socket + " (" + error.code().message() + ")");
        }
        {
          std::lock_guard lock(mutex);
          if (over) return;
          visiond = std::move(fresh), trouble.clear();
        }
        for (;; served = true) message();
      } catch (const std::exception& error) {
        why = error.what();
      }
      std::unique_lock lock(mutex);
      visiond = Socket(io);
      trouble = why;
      if (!served) came.wait_for(lock, std::chrono::milliseconds(500), [this] { return over; });
      if (over) return;
    }
  }
  std::string stranger;
};

Feed::Feed(std::string socket, std::map<std::string, Role> serials, std::function<double(std::int64_t)> session_clock)
    : impl_(std::make_unique<Impl>()) {
  impl_->socket = std::move(socket), impl_->serials = std::move(serials), impl_->session_clock = std::move(session_clock);
  impl_->thread = std::thread([impl = impl_.get()] { impl->read(); });
}

Feed::~Feed() {
  {
    std::lock_guard lock(impl_->mutex);
    impl_->over = true;
    boost::system::error_code unconnected;
    impl_->visiond.shutdown(Socket::shutdown_both, unconnected);
  }
  impl_->came.notify_all();
  impl_->thread.join();
}

FramePtr Feed::wait(Role role, double after, double timeout_s, const Stopping& stopping) const {
  const auto until = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(timeout_s));
  std::unique_lock lock(impl_->mutex);
  while (true) {
    const auto found = impl_->cameras.find(role);
    if (found != impl_->cameras.end() && found->second.newest && found->second.newest->exposed_from > after) return found->second.newest;
    const auto now = Clock::now();
    if (now >= until || impl_->over) return nullptr;
    impl_->came.wait_until(lock, std::min(until, now + std::chrono::milliseconds(50)));
    if (stopping) {                                   // it may ask a lock of its own
      lock.unlock();
      if (stopping()) return nullptr;
      lock.lock();
    }
  }
}

std::string Feed::why(Role role) const {
  std::lock_guard lock(impl_->mutex);
  std::string camera = std::string("camera ") + name(role);
  for (const auto& [serial, whose] : impl_->serials)
    if (whose == role) camera += " (serial " + serial + ")";
  camera += ": ";
  const auto found = impl_->cameras.find(role);
  const bool any = found != impl_->cameras.end();
  const double silent = std::chrono::duration<double>(Clock::now() - (any ? found->second.at : impl_->began)).count();
  const std::string ill = any && silent < patience_s ? found->second.ill : "";
  if (!impl_->trouble.empty()) return camera + ill + (ill.empty() ? "" : ". ") + impl_->trouble + ". `tatbot rig check` says whether visiond runs";
  if (!ill.empty()) return camera + ill;
  char said[80];
  std::snprintf(said, sizeof said, "no picture for %.*f s", silent < 10.0, silent);
  if (silent < patience_s) return camera + said;
  return camera + said + ". " + (impl_->stranger.empty() ? "" : impl_->stranger + ". ") + mend;
}
}  // namespace tatbot::native::wrist

// Run the standard recorder in its own process. A session that starts it gets
// a receipt for each event, once rosbag has taken it, and it ends with that
// session, also with one that was killed. The stack's launch starts it with no
// session behind it: then there is nobody to tell.
#include <cstdio>
#include <poll.h>
#include <sys/socket.h>
#include <thread>
#include <rclcpp/rclcpp.hpp>
#include <rosbag2_cpp/writers/sequential_writer.hpp>
#include <rosbag2_transport/config_options_from_node_params.hpp>
#include <rosbag2_transport/recorder.hpp>
#include "recording_channel.hpp"

namespace {
bool receipts = false;

class SessionWriter final : public rosbag2_cpp::writers::SequentialWriter {
 public:
  void write(std::shared_ptr<const rosbag2_storage::SerializedBagMessage> message) override {
    SequentialWriter::write(message);
    if (receipts && message->topic_name == "/tatbot/events") {
      const auto& data = *message->serialized_data;
      // The writer must never wait for the session, even if it disappeared.
      send(tatbot_session::receipt_fd, data.buffer, data.buffer_length, MSG_NOSIGNAL | MSG_DONTWAIT);
    }
  }
};
}  // namespace

int main(int argc, char** argv) {
  // Check the inherited endpoint before ROS can open any descriptors.
  int type = 0;
  socklen_t length = sizeof(type);
  receipts = getsockopt(tatbot_session::receipt_fd, SOL_SOCKET, SO_TYPE, &type, &length) == 0 &&
             type == SOCK_SEQPACKET;
  rclcpp::init(argc, argv);
  try {
    auto options = std::make_shared<rclcpp::Node>("recorder_options",
        rclcpp::NodeOptions().start_parameter_services(false).start_parameter_event_publisher(false));
    auto storage = rosbag2_transport::get_storage_options_from_node_params(*options);
    auto record = rosbag2_transport::get_record_options_from_node_params(*options);
    options.reset();
    auto writer = std::make_shared<rosbag2_cpp::Writer>(std::make_unique<SessionWriter>());
    auto recorder = std::make_shared<rosbag2_transport::Recorder>(writer, storage, record);
    recorder->record();
    if (receipts)
      std::thread([] {                               // the session never writes there: the end of it is all there is to hear
        pollfd session{tatbot_session::receipt_fd, POLLIN, 0};
        while (poll(&session, 1, -1) < 0) {}
        rclcpp::shutdown();
      }).detach();
    rclcpp::spin(recorder);
    recorder->stop();
  } catch (const std::exception& error) {
    fprintf(stderr, "Recorder failed: %s\n", error.what());
    return 1;
  }
  rclcpp::shutdown();
}

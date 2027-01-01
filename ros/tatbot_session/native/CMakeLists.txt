find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(joint_trajectory_controller REQUIRED)
find_package(OpenCV COMPONENTS core imgproc calib3d)
if(NOT OpenCV_FOUND)
  message(FATAL_ERROR "session needs OpenCV's C++ libraries: install the apt package libopencv-dev")
endif()

# The session: one C++ program with no Python in it. Launch, client and tests start it as `session`.
add_executable(session main.cpp app.cpp draw.cpp rig.cpp scene.cpp live.cpp arm.cpp limb.cpp moves.cpp run.cpp ask.cpp touch.cpp
  wrist_feed.cpp lens.cpp eyes.cpp skin_view.cpp skin.cpp sheet.cpp page.cpp follow.cpp probe.cpp palette.cpp dip.cpp needle.cpp stroke.cpp
  ../src/machine_link.cpp ../src/probe_feed.cpp ../src/probe_json.cpp)
target_include_directories(session PRIVATE . ../src)
target_compile_options(session PRIVATE -Wall -Wextra)
target_link_libraries(session PRIVATE session_server tatbot_session_core Boost::headers tf2_ros::tf2_ros yaml-cpp::yaml-cpp OpenSSL::Crypto
  opencv_core opencv_imgproc opencv_calib3d ament_index_cpp::ament_index_cpp joint_trajectory_controller::joint_trajectory_controller
  ${std_msgs_TARGETS} ${geometry_msgs_TARGETS} ${rcl_interfaces_TARGETS} ${control_msgs_TARGETS} ${trajectory_msgs_TARGETS}
  ${sensor_msgs_TARGETS} ${tatbot_interfaces_TARGETS} ${std_srvs_TARGETS})
install(TARGETS session DESTINATION lib/${PROJECT_NAME})

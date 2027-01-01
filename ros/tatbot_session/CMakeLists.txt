cmake_minimum_required(VERSION 3.16)
project(tatbot_session CXX)

include(../cmake/TatbotNative.cmake)
find_package(ament_index_cpp REQUIRED)
find_package(Threads REQUIRED)
find_package(controller_manager_msgs REQUIRED)
find_package(lifecycle_msgs REQUIRED)
find_package(action_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(yaml_cpp_vendor QUIET)
find_package(yaml-cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(rosbag2_transport REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(std_srvs REQUIRED)
find_package(control_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tatbot_interfaces REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tatbot_motion REQUIRED)

add_library(tatbot_session_core SHARED
  src/journal.cpp
  src/geometry.cpp
  src/constellation.cpp
  src/page.cpp
  src/hold_checks.cpp
  src/page_touch.cpp
  src/stroke_ticker.cpp
  src/gauge.cpp
  src/safety.cpp
  src/control.cpp
  src/trajectory_plan.cpp
)
find_package(Boost 1.75 REQUIRED)
target_sources(tatbot_session_core PRIVATE src/pace.cpp src/program.cpp
  src/measured_page.cpp src/ready_planner.cpp src/registered_guard.cpp)
target_link_libraries(tatbot_session_core PRIVATE Boost::headers)
target_link_libraries(tatbot_session_core PUBLIC
  Eigen3::Eigen
  tatbot_motion::tatbot_motion_core
)
tatbot_install_native(${PROJECT_NAME})

add_library(session_server STATIC src/session_ros.cpp src/session_actions.cpp src/session_run.cpp src/recording.cpp src/recording_tail.cpp)
set_target_properties(session_server PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(session_server PUBLIC tatbot_session_core rclcpp::rclcpp rclcpp_action::rclcpp_action
  ${tatbot_interfaces_TARGETS} ${std_srvs_TARGETS} PRIVATE ament_index_cpp::ament_index_cpp)
target_compile_options(session_server PRIVATE -Wall -Wextra)

add_executable(recorder src/recorder_main.cpp)
target_link_libraries(recorder PRIVATE rosbag2_transport::rosbag2_transport rosbag2_cpp::rosbag2_cpp rclcpp::rclcpp)
target_compile_options(recorder PRIVATE -Wall -Wextra)
install(TARGETS recorder DESTINATION lib/${PROJECT_NAME})

add_subdirectory(native)

add_executable(machine_hold src/machine_hold.cpp src/machine_link.cpp)
target_compile_options(machine_hold PRIVATE -Wall -Wextra)
target_link_libraries(machine_hold PRIVATE Threads::Threads Boost::headers)
install(TARGETS machine_hold DESTINATION lib/${PROJECT_NAME})

add_executable(keypad
  src/keypad_node.cpp
)
target_link_libraries(keypad PRIVATE
  tatbot_session_core
  rclcpp::rclcpp
  ament_index_cpp::ament_index_cpp
  yaml-cpp::yaml-cpp
  Boost::headers
  ${std_msgs_TARGETS}
)
target_compile_options(keypad PRIVATE -Wall -Wextra -O3 -ffp-contract=off)
install(TARGETS keypad DESTINATION lib/${PROJECT_NAME})

add_library(session_client STATIC src/client_actions.cpp src/client_services.cpp src/client_wake.cpp
  src/client_swap.cpp src/client_json.cpp)
target_compile_options(session_client PRIVATE -Wall -Wextra)
target_link_libraries(session_client PUBLIC rclcpp::rclcpp rclcpp_action::rclcpp_action
  ${controller_manager_msgs_TARGETS} ${lifecycle_msgs_TARGETS}
  ament_index_cpp::ament_index_cpp Eigen3::Eigen Boost::headers yaml-cpp::yaml-cpp
  ${tatbot_interfaces_TARGETS} ${std_msgs_TARGETS} ${action_msgs_TARGETS})
add_executable(client src/client_main.cpp)
target_compile_definitions(client PRIVATE TATBOT_PYTHON="${Python3_EXECUTABLE}")
target_compile_options(client PRIVATE -Wall -Wextra)
target_link_libraries(client PRIVATE session_client)
install(TARGETS client DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  ament_add_gtest(test_session_cpp test/test_session_cpp.cpp TIMEOUT 60)
  target_link_libraries(test_session_cpp tatbot_session_core)
  ament_add_gtest(test_stroke_planner_cpp test/test_stroke_planner_cpp.cpp TIMEOUT 60)
  target_link_libraries(test_stroke_planner_cpp tatbot_session_core)
  target_compile_definitions(test_stroke_planner_cpp PRIVATE
    TATBOT_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/../.."
  )
  ament_add_gtest(test_session_actions_cpp test/test_session_actions.cpp TIMEOUT 30)
  target_link_libraries(test_session_actions_cpp session_server)
  ament_add_gtest(test_session_client_cpp test/test_session_client.cpp TIMEOUT 30)
  target_link_libraries(test_session_client_cpp session_client)
  tatbot_add_pytests()
endif()

ament_export_dependencies(Eigen3 tatbot_motion rclcpp std_msgs ament_index_cpp yaml-cpp)
ament_package()

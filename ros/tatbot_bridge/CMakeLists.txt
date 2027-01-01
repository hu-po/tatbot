cmake_minimum_required(VERSION 3.16)
project(tatbot_bridge CXX)

include(../cmake/TatbotNative.cmake)
find_package(ament_index_cpp REQUIRED)
find_package(Boost 1.75 REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rcl REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(rcl_yaml_param_parser REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tatbot_interfaces REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(zenoh_cpp_vendor REQUIRED)
find_package(zenohc REQUIRED)
find_package(zenohcxx REQUIRED)

# The overhead camera's stickers, head, body and end effector, from the bus into ROS. No Python in it.
add_executable(bridge
  src/bridge_core.cpp
  src/bridge_main.cpp
  src/constellation_node.cpp
  src/fixed_page.cpp
  src/fixed_page_node.cpp
  src/tracking.cpp
  src/tracking_bus.cpp
  src/tracking_config.cpp
)
target_include_directories(bridge PRIVATE include src)
target_compile_options(bridge PRIVATE -Wall -Wextra)
target_link_libraries(bridge PRIVATE
  ament_index_cpp::ament_index_cpp
  Boost::headers
  Eigen3::Eigen
  rcl::rcl
  rcl_yaml_param_parser::rcl_yaml_param_parser
  rclcpp::rclcpp
  tf2_ros::tf2_ros
  yaml-cpp::yaml-cpp
  zenohcxx::zenohc
  ${builtin_interfaces_TARGETS}
  ${geometry_msgs_TARGETS}
  ${rcl_interfaces_TARGETS}
  ${std_msgs_TARGETS}
  ${tatbot_interfaces_TARGETS}
)
install(TARGETS bridge DESTINATION lib/${PROJECT_NAME})

ament_python_install_package(${PROJECT_NAME})
tatbot_python_command(arm_state tatbot_bridge.arm_state_node)
tatbot_python_command(locate_palette tatbot_bridge.locate_palette_node)
tatbot_python_command(overhead_log tatbot_bridge.overhead_log_node)
tatbot_python_command(page_watch tatbot_bridge.watch)
tatbot_python_command(sim_bridge tatbot_bridge.sim_bridge_node)

if(BUILD_TESTING)
  tatbot_add_pytests()
endif()

ament_package()

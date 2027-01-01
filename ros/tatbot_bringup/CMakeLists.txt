cmake_minimum_required(VERSION 3.16)
project(tatbot_bringup CXX)

find_package(ament_cmake REQUIRED)
find_package(controller_manager_msgs REQUIRED)
find_package(rclcpp REQUIRED)

add_executable(activate_controllers src/activate_controllers.cpp)
target_compile_features(activate_controllers PRIVATE cxx_std_17)
ament_target_dependencies(activate_controllers controller_manager_msgs rclcpp)
install(TARGETS activate_controllers DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY launch config systemd scripts DESTINATION share/${PROJECT_NAME} USE_SOURCE_PERMISSIONS)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  # Appended when a test runs: the path at configure time lacks every package this one does not declare
  set(_env TATBOT_REPO=${CMAKE_CURRENT_SOURCE_DIR}/../..)
  set(_path APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/../tatbot_description)
  foreach(test_name IN ITEMS test_activation test_stack_launch test_flight_summary test_replay_run test_scan_report)
    ament_add_pytest_test(${test_name} test/${test_name}.py ENV ${_env} ${_path})
  endforeach()
  # The whole launch on TatbotArm with its fake SDK, in its own zenoh router on a free port (scripts/mock_check.py): the
  # driver's interlocks wired through the launch.
  ament_add_pytest_test(test_mock_stack test/test_mock_stack.py ENV ${_env} TATBOT_CHECK_HARDWARE=fake TIMEOUT 240 ${_path})
endif()

ament_package()

cmake_minimum_required(VERSION 3.16)
project(tatbot_rerun NONE)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS scripts/rerun_bridge DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_ultrasound_view test/test_ultrasound_view.py
    ENV TATBOT_REPO=${CMAKE_CURRENT_SOURCE_DIR}/../..)
endif()

ament_package()

cmake_minimum_required(VERSION 3.16)
project(tatbot_ink NONE)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  foreach(test_name IN ITEMS test_ink_order test_ink_program)
    ament_add_pytest_test(${test_name} test/${test_name}.py
      ENV TATBOT_REPO=${CMAKE_CURRENT_SOURCE_DIR}/../..)
  endforeach()
endif()

ament_package()

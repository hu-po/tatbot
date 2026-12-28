cmake_minimum_required(VERSION 3.16)
project(tatbot_motion CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(pybind11_vendor QUIET)
find_package(pybind11 REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(coal REQUIRED)
find_package(pinocchio REQUIRED)

ament_python_install_package(${PROJECT_NAME})

pybind11_add_module(_native src/native.cpp)
target_include_directories(_native PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(_native PRIVATE pinocchio::pinocchio coal::coal Eigen3::Eigen)
target_compile_options(_native PRIVATE -Wall -Wextra -O3 -ffp-contract=off)

install(TARGETS _native DESTINATION ${PYTHON_INSTALL_DIR}/${PROJECT_NAME})
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  file(GLOB _tests "${CMAKE_CURRENT_SOURCE_DIR}/test/test_*.py")
  foreach(_test IN LISTS _tests)
    get_filename_component(_name "${_test}" NAME_WE)
    ament_add_pytest_test(${_name} "${_test}"
      ENV TATBOT_REPO=${CMAKE_CURRENT_SOURCE_DIR}/../..)
  endforeach()
endif()

ament_package()

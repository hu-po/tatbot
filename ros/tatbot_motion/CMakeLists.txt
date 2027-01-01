cmake_minimum_required(VERSION 3.16)
project(tatbot_motion CXX)

include(../cmake/TatbotNative.cmake)
if(NOT TATBOT_STANDALONE OR TATBOT_WITH_PINOCCHIO)
  find_package(coal REQUIRED)
  find_package(pinocchio REQUIRED)
endif()
if(NOT TATBOT_STANDALONE)
  find_package(yaml_cpp_vendor QUIET)
endif()
find_package(yaml-cpp REQUIRED)
find_package(Boost REQUIRED)

add_library(tatbot_motion_core SHARED
  src/timelaw.cpp
  src/surface.cpp
  src/surface_chart.cpp
  src/height_fit.cpp
  src/page_surface.cpp
  src/plan.cpp
  src/stroke_geometry.cpp
  src/stroke_inputs.cpp
  src/stroke_ends.cpp
  src/solve_result.cpp
  src/dispatch.cpp
  src/trim.cpp
  src/dip.cpp
  src/least_squares.cpp
  src/motion_config.cpp
  src/arm_model.cpp
  src/obstacles.cpp
  src/guard_geometry.cpp
)
target_link_libraries(tatbot_motion_core PUBLIC
  Eigen3::Eigen
  yaml-cpp::yaml-cpp
  PRIVATE Boost::headers
)
if(NOT TATBOT_STANDALONE OR TATBOT_WITH_PINOCCHIO)
  target_sources(tatbot_motion_core PRIVATE src/fitted_workspace.cpp
    src/stroke_program.cpp src/stroke_resource.cpp src/stroke_settings.cpp
    src/collision_guard.cpp src/collision_scene.cpp src/collision_hulls.cpp
    src/solver.cpp src/pen_up.cpp src/stroke.cpp src/stroke_planner.cpp src/probe_fan.cpp)
  if(NOT TATBOT_STANDALONE)
    # ROS Coal lacks Qhull. Prepare the same hulls once, outside the runtime.
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(meshes "${CMAKE_CURRENT_SOURCE_DIR}/../../urdf/meshes")
    file(GLOB_RECURSE collision_assets CONFIGURE_DEPENDS
      "${meshes}/*/collision/*.obj" "${meshes}/ee/*.stl" "${meshes}/wxai/*.stl")
    # Track membership too. Make otherwise misses removed files and added files
    # whose timestamps predate the generated hulls.
    set(manifest "${CMAKE_CURRENT_BINARY_DIR}/collision_assets.txt")
    file(GENERATE OUTPUT "${manifest}" CONTENT "${collision_assets}\n")
    if(NOT collision_assets)
      message(STATUS "No collision meshes to prepare. Mesh URDFs need a Coal with Qhull.")
    endif()
    set(hulls "${CMAKE_CURRENT_BINARY_DIR}/collision_hulls.inc")
    add_custom_command(OUTPUT "${hulls}"
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/prepare_hulls.py" "${hulls}" ${collision_assets}
      DEPENDS cmake/prepare_hulls.py "${manifest}" ${collision_assets}
      VERBATIM)
    target_sources(tatbot_motion_core PRIVATE "${hulls}")
    target_include_directories(tatbot_motion_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_compile_definitions(tatbot_motion_core PRIVATE TATBOT_PREPARED_HULLS)
  endif()
  target_link_libraries(tatbot_motion_core PUBLIC pinocchio::pinocchio coal::coal)
endif()
tatbot_install_native(${PROJECT_NAME} src/obstacle_bindings.cpp)
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  ament_add_gtest(test_motion_cpp test/test_motion_cpp.cpp TIMEOUT 60)
  target_sources(test_motion_cpp PRIVATE test/test_collision_guard_cpp.cpp)
  target_link_libraries(test_motion_cpp tatbot_motion_core)
  target_compile_definitions(test_motion_cpp PRIVATE
    TATBOT_MOTION_CONFIG="${CMAKE_CURRENT_SOURCE_DIR}/config/motion.yaml"
  )
  tatbot_add_pytests()
endif()

ament_export_dependencies(Eigen3 pinocchio coal yaml-cpp)
ament_package()

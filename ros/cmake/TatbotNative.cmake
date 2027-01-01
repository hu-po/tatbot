# The ROS native packages install a C++ core and a Python extension together.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The standalone parent supplies the install macro and its non-ROS dependencies.
if(TATBOT_STANDALONE)
  return()
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11_vendor QUIET)
find_package(pybind11 REQUIRED)
find_package(Eigen3 REQUIRED)

# ament records environment hooks and exports in the caller's directory scope.
macro(tatbot_install_native module)
  # An old ament_python symlink in the build tree can shadow the install.
  if(IS_SYMLINK "${CMAKE_CURRENT_BINARY_DIR}/${module}")
    file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/${module}")
  endif()
  ament_python_install_package(${module})
  # NO_EXTRAS: no link-time optimization, which cost minutes a binding and which the standalone build leaves out too.
  pybind11_add_module(_native NO_EXTRAS src/native.cpp ${ARGN})
  target_link_libraries(_native PRIVATE ${PROJECT_NAME}_core)
  target_include_directories(${PROJECT_NAME}_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
  )
  # Keep floating-point contraction consistent across the core and its bindings.
  foreach(target ${PROJECT_NAME}_core _native)
    target_compile_options(${target} PRIVATE -Wall -Wextra -O3 -ffp-contract=off)
  endforeach()

  install(TARGETS ${PROJECT_NAME}_core EXPORT export_${PROJECT_NAME}
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
  )
  install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
  install(TARGETS _native DESTINATION ${PYTHON_INSTALL_DIR}/${module})
  ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
  ament_export_include_directories(include/${PROJECT_NAME})
endmacro()

function(tatbot_python_command name module)
  set(out "${CMAKE_CURRENT_BINARY_DIR}/entrypoints/${name}")
  file(WRITE "${out}" "#!/usr/bin/env python3\nimport sys\nfrom ${module} import main\nif __name__ == '__main__':\n    sys.exit(main())\n")
  file(CHMOD "${out}" PERMISSIONS
    OWNER_READ OWNER_WRITE OWNER_EXECUTE
    GROUP_READ GROUP_EXECUTE
    WORLD_READ WORLD_EXECUTE)
  install(PROGRAMS "${out}" DESTINATION lib/${PROJECT_NAME})
endfunction()

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_pytest REQUIRED)

  function(tatbot_add_pytests)
    # Run away from the package sources so tests exercise the installed bindings.
    set(workdir "${CMAKE_CURRENT_BINARY_DIR}/ament_cmake_pytest")
    file(MAKE_DIRECTORY "${workdir}")
    file(GLOB tests CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test/test_*.py")
    foreach(test IN LISTS tests)
      get_filename_component(name "${test}" NAME_WE)
      ament_add_pytest_test(${name} "${test}" WORKING_DIRECTORY "${workdir}"
        ENV TATBOT_REPO=${CMAKE_CURRENT_SOURCE_DIR}/../.. ${ARGN})
    endforeach()
  endfunction()
endif()

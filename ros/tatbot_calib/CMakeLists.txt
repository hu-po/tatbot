cmake_minimum_required(VERSION 3.16)
project(tatbot_calib NONE)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# An old ament_python symlink in the build tree can shadow the install.
if(IS_SYMLINK "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}")
  file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}")
endif()
ament_python_install_package(${PROJECT_NAME})

# What `ros2 run` and the CLI start: <program>=<its module>.
foreach(command IN ITEMS station=cli calib=program register=register sweep=sweep chain=chain wristcam=wristcam
                         gaugecal=gaugecal overhead=overhead swap=swap)
  string(REPLACE "=" ";" command "${command}")
  list(GET command 0 name)
  list(GET command 1 module)
  set(script "${CMAKE_CURRENT_BINARY_DIR}/entrypoints/${name}")
  file(WRITE "${script}" "#!/usr/bin/env python3\nimport sys\nfrom ${PROJECT_NAME}.${module} import main\nsys.exit(main())\n")
  # A symlink install runs this file itself.
  file(CHMOD "${script}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  install(PROGRAMS "${script}" DESTINATION lib/${PROJECT_NAME})
endforeach()

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  # Away from the sources, so the tests exercise the install. The program tests can exceed the default 60 seconds.
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/ament_cmake_pytest")
  file(GLOB tests CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/test/test_*.py")
  foreach(test IN LISTS tests)
    get_filename_component(name "${test}" NAME_WE)
    ament_add_pytest_test(${name} "${test}" TIMEOUT 600
      WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/ament_cmake_pytest"
      ENV TATBOT_REPO=${CMAKE_CURRENT_SOURCE_DIR}/../..)
  endforeach()
endif()

ament_package()

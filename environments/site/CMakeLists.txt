cmake_minimum_required(VERSION 3.8)
project(indoor_site)
find_package(ament_cmake REQUIRED)
install(DIRECTORY worlds config docs launch models assets DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE)
install(PROGRAMS scripts/generate_campus.py scripts/generate_site.py scripts/check_layout.py scripts/render_preview.py
  scripts/generate_landmarks.py scripts/import_maniskill_ycb.py scripts/import_maniskill_articulated.py
  DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/props_support.py DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/props_support.py DESTINATION share/${PROJECT_NAME}/scripts)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
file(GLOB ycb_inputs models/ms_ycb_*/model.sdf models/ms_ycb_*/provenance.json)
foreach(profile indoor_site indoor_site_near_texture)
  set(source "${CMAKE_CURRENT_SOURCE_DIR}/worlds/${profile}.sdf")
  set(output "${CMAKE_CURRENT_BINARY_DIR}/worlds/${profile}_fast.sdf")
  set(generator "${CMAKE_CURRENT_SOURCE_DIR}/scripts/fast_world.py")
  add_custom_command(OUTPUT "${output}"
    COMMAND "${Python3_EXECUTABLE}" "${generator}" "${source}" "${output}"
    DEPENDS "${source}" "${generator}" ${ycb_inputs}
    VERBATIM)
  add_custom_target(${profile}_fast ALL DEPENDS "${output}")
  install(FILES "${output}" DESTINATION share/${PROJECT_NAME}/worlds)
endforeach()
if(BUILD_TESTING)
  add_test(NAME campus_world COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_campus.py" --check
    "${CMAKE_CURRENT_SOURCE_DIR}/worlds/relnav_campus.sdf")
  add_test(NAME fast_world COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_fast_world.py")
endif()
ament_package()

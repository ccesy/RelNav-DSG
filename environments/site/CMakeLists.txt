cmake_minimum_required(VERSION 3.8)
project(indoor_site)
find_package(ament_cmake REQUIRED)
install(DIRECTORY worlds config docs launch models assets DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE)
install(PROGRAMS scripts/generate_site.py scripts/check_layout.py scripts/render_preview.py
  scripts/generate_landmarks.py scripts/import_maniskill_ycb.py scripts/import_maniskill_articulated.py
  DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/props_support.py DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/props_support.py DESTINATION share/${PROJECT_NAME}/scripts)
ament_package()

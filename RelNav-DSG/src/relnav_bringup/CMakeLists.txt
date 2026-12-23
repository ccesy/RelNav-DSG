cmake_minimum_required(VERSION 3.16)
project(relnav_bringup)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)

install(FILES scripts/go2_stereo.py DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/gazebo_view.py scripts/cuvslam_odom.py scripts/patrol.py DESTINATION lib/${PROJECT_NAME})

ament_package()

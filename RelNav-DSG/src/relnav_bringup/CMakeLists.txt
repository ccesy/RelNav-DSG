cmake_minimum_required(VERSION 3.16)
project(relnav_bringup)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
ament_python_install_package(${PROJECT_NAME})

install(DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)

install(FILES scripts/go2_stereo.py DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/click_goal.py scripts/gazebo_view.py scripts/cuvslam_odom.py scripts/patrol.py DESTINATION lib/${PROJECT_NAME})

ament_package()

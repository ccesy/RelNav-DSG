"""Site-wide Nav2 navigation alongside the Go2 VIO + Hydra stack."""
from pathlib import Path

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    tools = Path(__file__).resolve().parent
    config = str(tools / 'click_nav.yaml')
    return LaunchDescription([
        Node(package='nav2_planner', executable='planner_server',
             name='planner_server', parameters=[config], output='screen'),
        Node(package='nav2_bt_navigator', executable='bt_navigator',
             name='bt_navigator', output='screen',
             remappings=[('/goal_pose', '/relnav/checked_goal')],
             parameters=[config, {
                 'default_nav_to_pose_bt_xml': str(tools / 'click_nav.xml'),
                 'default_nav_through_poses_bt_xml': str(tools / 'click_nav_through.xml'),
             }]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_click', output='screen', parameters=[{
                 'use_sim_time': True,
                 'autostart': True,
                 'node_names': ['controller_server', 'behavior_server',
                                'planner_server', 'bt_navigator'],
             }]),
    ])

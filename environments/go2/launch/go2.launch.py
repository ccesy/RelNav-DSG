"""Spawn a dynamically standing Unitree Go2 with head-mounted D435i."""
from pathlib import Path
import math
import xacro

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def spawn_go2(context):
    share = Path(get_package_share_directory('indoor_go2'))
    def value(key):
        return LaunchConfiguration(key).perform(context)
    mappings = {key: value(key) for key in ('camera_width','camera_height','camera_rate','imu_rate')}
    if value('velocity_policy'):
        mappings['velocity_policy'] = str(Path(value('velocity_policy')).expanduser().resolve(strict=True))
    mappings['locomotion'] = value('locomotion')
    mappings['joint_damping'] = '0.0' if value('locomotion').lower() == 'true' else '0.15'
    description = xacro.process_file(str(share/'urdf/go2.urdf.xacro'), mappings=mappings).toxml()
    # z is additional clearance over the standing contact configuration.
    height = float(value('standing_height')) + float(value('z'))
    if not math.isfinite(height) or height < 0.1:
        raise ValueError('Go2 spawn height must be finite and above the ground')
    sim_time = value('use_sim_time').lower() == 'true'
    spawn = Node(package='ros_gz_sim', executable='create', name='spawn_go2',
                 arguments=['-world', value('world'), '-name', 'unitree_go2',
                            '-topic', '/robot_description', '-x', value('x'),
                            '-y', value('y'), '-z', str(height), '-Y', value('yaw')],
                 output='screen')
    def check_spawn(event, context):
        if event.returncode != 0:
            return [EmitEvent(event=Shutdown(reason=f'Go2 spawn failed ({event.returncode})'))]
        return []
    return [
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             name='robot_state_publisher', output='screen',
             parameters=[{'robot_description': description, 'use_sim_time': sim_time}]),
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=check_spawn)),
        spawn,
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='go2_bridge',
             parameters=[{'config_file':str(share/'config/bridge.yaml'),'use_sim_time':sim_time}],
             remappings=[('/odom', '/simulation/odom'), ('/tf', '/simulation/tf')]
             if value('ground_truth_topics').lower() == 'true' else [],
             output='screen'),
        # Humble's bridge ignores override_frame_id. Keep the public topic
        # reserved for the relay so consumers never receive mislabeled points.
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='go2_cloud_bridge',
             parameters=[{'config_file': str(share/'config/cloud_bridge.yaml'),
                          'use_sim_time': sim_time}],
             remappings=[('/go2/camera/depth/points', '/go2_cloud_bridge/raw')],
             output='screen'),
        Node(package='indoor_go2', executable='go2_cloud_frame',
             parameters=[{'use_sim_time': sim_time}],
             output='screen'),
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='go2_clock_bridge',
             condition=IfCondition(LaunchConfiguration('bridge_clock')),
             arguments=[f'/world/{value("world")}/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock'],
             remappings=[(f'/world/{value("world")}/clock','/clock')], output='screen'),
    ]


def generate_launch_description():
    defaults = {'world':'indoor_site','x':'0','y':'0','z':'0.05','yaw':'0',
                'standing_height':'0.3188','use_sim_time':'true','bridge_clock':'false',
                'camera_width':'848','camera_height':'480','camera_rate':'30','imu_rate':'500','velocity_policy':'',
                'locomotion':'false','ground_truth_topics':'false'}
    return LaunchDescription([
        *[DeclareLaunchArgument(k,default_value=v) for k,v in defaults.items()],
        OpaqueFunction(function=spawn_go2),
    ])

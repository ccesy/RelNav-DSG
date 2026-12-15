"""Spawn the car in an already-running indoor_site world and bridge its topics."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = Path(get_package_share_directory('indoor_car'))
    description = ParameterValue(Command([
        'xacro ', str(share / 'urdf/car.urdf.xacro'),
        ' camera_width:=', LaunchConfiguration('camera_width'),
        ' camera_height:=', LaunchConfiguration('camera_height'),
        ' camera_rate:=', LaunchConfiguration('camera_rate'),
        ' lidar_samples:=', LaunchConfiguration('lidar_samples'),
        ' lidar_channels:=', LaunchConfiguration('lidar_channels'),
        ' lidar_rate:=', LaunchConfiguration('lidar_rate'),
        ' lidar_min_angle:=', LaunchConfiguration('lidar_min_angle'),
        ' lidar_max_angle:=', LaunchConfiguration('lidar_max_angle'),
    ]), value_type=str)
    args = [('bridge_clock', 'false'), ('use_sim_time', 'true'),
            ('world', 'indoor_site'), ('x', '0'), ('y', '0'), ('z', '0.05'),
            ('yaw', '0'), ('camera_width', '640'), ('camera_height', '480'),
            ('camera_rate', '30'), ('lidar_samples', '720'),
            ('lidar_channels', '64'), ('lidar_rate', '10'),
            ('lidar_min_angle', '-0.7853981633974483'),
            ('lidar_max_angle', '0.5235987755982988')]
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    spawn = Node(package='ros_gz_sim', executable='create', arguments=[
        '-world', LaunchConfiguration('world'), '-name', 'indoor_car',
        '-topic', '/robot_description', '-x', LaunchConfiguration('x'),
        '-y', LaunchConfiguration('y'), '-z', LaunchConfiguration('z'),
        '-Y', LaunchConfiguration('yaw')], output='screen')

    def check_spawn(event, context):
        if event.returncode != 0:
            return [EmitEvent(event=Shutdown(reason=f'Car spawn failed ({event.returncode})'))]
        return []

    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=value) for name, value in args],
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             name='car_standalone_clock_bridge',
             condition=IfCondition(LaunchConfiguration('bridge_clock')),
             arguments=[['/world/', LaunchConfiguration('world'),
                         '/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock']],
             remappings=[(['/world/', LaunchConfiguration('world'), '/clock'], '/clock')],
             output='screen'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': description, 'use_sim_time': use_sim_time}],
             output='screen'),
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=check_spawn)),
        spawn,
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             parameters=[{'config_file': str(share / 'config/bridge.yaml'),
                          'use_sim_time': use_sim_time}], output='screen'),
    ])

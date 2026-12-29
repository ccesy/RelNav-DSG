"""Run the Go2 simulator and OpenVINS without TensorRT, Hydra or an LLM."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    root = Path(__file__).resolve().parents[1]
    sim = Path(get_package_share_directory('indoor_bringup')) / 'launch/simulation.launch.py'
    config = root / 'src/relnav_bringup/config/go2_openvins.yaml'
    return LaunchDescription([
        DeclareLaunchArgument('world_profile', default_value='fast'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('headless_rendering', default_value='false'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(sim)),
            launch_arguments={
                'robot': 'go2', 'locomotion': 'true', 'ground_truth_topics': 'true',
                'world_profile': LaunchConfiguration('world_profile'),
                'camera_width': '848', 'camera_height': '480', 'camera_rate': '30',
                'imu_rate': '500', 'gui': LaunchConfiguration('gui'),
                'headless_rendering': LaunchConfiguration('headless_rendering'),
            }.items()),
        Node(package='ov_msckf', executable='run_subscribe_msckf',
             remappings=[('/ov_msckf/odom_base', '/relnav/odom_base')],
             namespace='ov_msckf', name='ov_msckf', output='screen',
             on_exit=Shutdown(reason='OpenVINS exited'),
             parameters=[{
                 'use_sim_time': True, 'config_path': str(config),
                 'odom_frame_id': 'odom', 'base_frame_id': 'base_link',
                 'T_base_imu_xyz_m': [0.327, 0.0, 0.055],
                 'T_base_imu_quat_xyzw': [0.0, 0.1305261922, 0.0, 0.9914448614],
                 'publish_global_to_imu_tf': True, 'publish_calibration_tf': False,
             }]),
    ])

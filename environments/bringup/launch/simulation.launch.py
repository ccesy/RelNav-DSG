"""Launch the complete local Gazebo Fortress scene and ROS 2 sensor car."""
from pathlib import Path
import os
import fcntl
import tempfile
import uuid

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess,
                            IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler, SetEnvironmentVariable, LogInfo)
from launch.condition import Condition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def claim_simulation_domain(context):
    """One project simulation per DDS domain; flock releases on launcher exit."""
    domain = int(os.environ.get('ROS_DOMAIN_ID', '0'))
    path = Path(tempfile.gettempdir()) / f'indoor-simulation-{os.getuid()}-{domain}.lock'
    handle = path.open('a+')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError(
            f'当前 ROS_DOMAIN_ID={domain} 已运行本项目仿真。请先关闭原启动终端；'
            '并行实验请为所有相关节点设置另一个 ROS_DOMAIN_ID。') from None
    # Keep the descriptor until the entire LaunchService has stopped its children.
    context._indoor_simulation_lock = handle
    return domain


def launch_simulation(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    def enabled(name):
        setting = value(name).lower()
        if setting not in ('true', 'false'):
            raise ValueError(f'{name} must be true or false, received {setting!r}')
        return setting == 'true'

    site = Path(get_package_share_directory('indoor_site'))
    robot = value('robot')
    if robot not in ('car', 'go2', 'ri4438'):
        raise ValueError('robot must be car, go2 or ri4438')
    domain = claim_simulation_domain(context)
    # A fresh transport partition also protects against orphaned servers from
    # earlier launches. Honor an explicitly chosen partition for external tools.
    partition = os.environ.get('IGN_PARTITION') or f'indoor_{os.getuid()}_{domain}_{uuid.uuid4().hex[:12]}'
    robot_share = Path(get_package_share_directory('indoor_' + ('go2' if robot=='ri4438' else robot)))
    bringup = Path(get_package_share_directory('indoor_bringup'))
    # Supervise server and GUI separately. The combined CLI forks children;
    # killing that wrapper can otherwise leave its server publishing /clock.
    command = ['ign', 'gazebo', '-s', '-v', '3']
    if not enabled('paused'):
        command.append('-r')
    if enabled('headless_rendering'):
        command.append('--headless-rendering')
    variants = {
        'standard': 'indoor_site.sdf',
        'campus': 'relnav_campus.sdf',
        'near_texture': 'indoor_site_near_texture.sdf',
        'fast': 'indoor_site_fast.sdf',
        'near_texture_fast': 'indoor_site_near_texture_fast.sdf',
    }
    profile = value('world_profile')
    if profile not in variants:
        raise ValueError(f'world_profile must be one of {list(variants)}')
    world_name = 'relnav_campus' if profile == 'campus' else 'indoor_site'
    world = site / 'worlds' / variants[profile]
    if not world.is_file():
        raise FileNotFoundError(f'{world} missing. Run ./environments/run.sh build')
    if robot == 'ri4438':
        # 仿真资源与插件属于环境工作区。RI 直接嵌入场景，避免重复生成 Go2。
        import sys
        scripts = Path(__file__).resolve().parents[2] / 'ri/scripts'
        sys.path.insert(0, str(scripts))
        try:
            from ri_stack import prepare
            world, robot_actions = prepare(context, world, value, robot_share)
        finally:
            sys.path.pop(0)
    else:
        robot_actions = [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(robot_share / 'launch' / (robot + '.launch.py'))),
                launch_arguments={
                    'world': world_name, 'use_sim_time': 'true',
                    'locomotion': value('locomotion'),
                    'ground_truth_topics': value('ground_truth_topics'),
                    **{name: value(name) for name in ('x', 'y', 'z', 'yaw',
                       'camera_width', 'camera_height', 'camera_rate', 'imu_rate', 'velocity_policy',
                       'lidar_samples', 'lidar_channels', 'lidar_rate',
                       'lidar_min_angle', 'lidar_max_angle')},
                    # z is a ground-clearance offset; Go2 launch adds standing height.
                }.items())
        ]
    command.append(str(world))
    resources = os.pathsep.join([str(site / 'models'),str(robot_share.parent),
                                os.environ.get('IGN_GAZEBO_RESOURCE_PATH', '')])
    server = ExecuteProcess(cmd=command, output='screen', additional_env={
        'IGN_GAZEBO_RESOURCE_PATH': resources, 'GZ_SIM_RESOURCE_PATH': resources},
        sigterm_timeout='8', sigkill_timeout='5')
    actions = [
        SetEnvironmentVariable('IGN_PARTITION', partition),
        SetEnvironmentVariable('GZ_PARTITION', partition),
        LogInfo(msg=f'Gazebo transport partition: {partition}; ROS_DOMAIN_ID={domain}'),
        # Process exit also follows SIGINT; do not close the ROS adapter twice.
        RegisterEventHandler(OnProcessExit(
            target_action=server,
            on_exit=[EmitEvent(event=Shutdown(reason='Gazebo exited'),
                              condition=Condition(predicate=lambda context: not context.is_shutdown))])),
        server,
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             name='props_bridge', output='screen',
             parameters=[{'config_file': str(bringup / 'config' / 'props_bridge.yaml'),
                          'use_sim_time': True}]),
        Node(package='ros_gz_bridge', executable='parameter_bridge',
             name='simulation_clock_bridge', output='screen',
             # Bridge only this world's clock, including the isolated campus.
             arguments=[f'/world/{world_name}/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock'],
             remappings=[(f'/world/{world_name}/clock', '/clock')]),
        *robot_actions,
    ]
    if enabled('gui'):
        gui = ExecuteProcess(cmd=['ign','gazebo','-g','-v','2'],output='screen',
                             additional_env={'IGN_GAZEBO_RESOURCE_PATH': resources,
                                             'GZ_SIM_RESOURCE_PATH': resources},
                             sigterm_timeout='8',sigkill_timeout='5')
        actions.extend([
            RegisterEventHandler(OnProcessExit(target_action=gui,
                on_exit=[EmitEvent(event=Shutdown(reason='Gazebo GUI exited'),
                                  condition=Condition(predicate=lambda context: not context.is_shutdown))])),
            gui,
        ])
    if enabled('rviz'):
        actions.append(Node(package='rviz2', executable='rviz2',
                            name='indoor_rviz', output='screen',
                            arguments=['-d', str((robot_share / 'config' / 'go2.rviz')
                                                if robot == 'go2' else (bringup / 'config' / 'indoor.rviz'))],
                            parameters=[{'use_sim_time': True}]))
    return actions


def generate_launch_description():
    defaults = {
        'robot': ('car', 'Robot model: car, go2 or ri4438'),
        'ri_display': ('false', 'RI corridor landmark: false or chair'),
        'ri_actor': ('false', 'Add an unlabelled walking actor to the RI test corridor'),
        'ri_camera_pitch_deg': ('10', 'RI simulated camera downward tilt'),
        'locomotion_backend': ('sm50k', 'RI policy: sm50k or trot25k'),
        'world_profile': ('standard', 'Indoor world: standard, fast, near_texture, near_texture_fast or campus'),
        'locomotion': ('false', 'Enable the Go2 joint-torque velocity policy'),
        'ground_truth_topics': ('false', 'Publish Go2 simulator odometry/TF only under /simulation for estimator evaluation'),
        'gui': ('true', 'Display the Gazebo GUI'),
        'headless_rendering': ('false', 'Use Ogre2 EGL rendering without an X server'),
        'rviz': ('false', 'Open RViz with the car, lidar and camera views'),
        'paused': ('false', 'Start physics paused'),
        'x': ('0', 'Spawn X in metres'), 'y': ('0', 'Spawn Y in metres'),
        'z': ('0.05', 'Initial ground clearance in metres'),
        'yaw': ('0', 'Initial heading in radians'),
        'velocity_policy': ('', 'Optional compatible Go2 ONNX locomotion policy path'),
        'camera_width': ('848', 'RGB, depth and stereo image width'),
        'camera_height': ('480', 'RGB, depth and stereo image height'),
        'camera_rate': ('30', 'Camera update rate in simulation Hz'),
        'imu_rate': ('500', 'Go2 IMU update rate in simulation Hz'),
        'lidar_samples': ('720', 'Azimuth samples per lidar revolution'),
        'lidar_channels': ('64', 'Vertical lidar channels'),
        'lidar_rate': ('10', 'Lidar update rate in simulation Hz'),
        'lidar_min_angle': ('-0.7853981633974483', 'Lowest lidar elevation in radians (-45 deg)'),
        'lidar_max_angle': ('0.5235987755982988', 'Highest lidar elevation in radians (+30 deg)'),
    }
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=default, description=description)
          for name, (default, description) in defaults.items()],
        OpaqueFunction(function=launch_simulation),
    ])

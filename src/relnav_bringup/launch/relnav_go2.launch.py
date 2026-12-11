"""Gazebo Go2 sensors -> OpenVINS -> Hydra -> Places/Nav2 -> articulated gait."""
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode, ParameterFile
from nav2_common.launch import RewrittenYaml


def build_actions(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    share = Path(get_package_share_directory('relnav_bringup'))
    semseg = Path(get_package_share_directory('trt_semseg_ros'))
    reasoner = Path(get_package_share_directory('dsg_reasoner_bridge'))
    hydra_ros = Path(get_package_share_directory('hydra_ros'))
    hydra = Path(get_package_share_directory('hydra'))
    actions = []
    if value('start_simulation').lower() == 'true':
        sim = Path(get_package_share_directory('indoor_bringup'))
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(sim / 'launch/simulation.launch.py')),
            launch_arguments={'robot': 'go2', 'locomotion': 'true',
                              'ground_truth_topics': 'true', 'gui': value('gui'),
                              'headless_rendering': 'true' if value('gui') == 'false' else 'false',
                              'camera_width': '424', 'camera_height': '240',
                              'camera_rate': '15', 'imu_rate': '500'}.items()))

    server = value('llama_server_bin')
    if server:
        actions.append(ExecuteProcess(
            cmd=[server, '-m', value('llama_model_path'), '--host', '127.0.0.1',
                 '--port', '8080', '-c', '2048', '-ngl', '99', '--parallel', '1',
                 '--flash-attn', 'on', '-t', '2'],
            additional_env={'LD_LIBRARY_PATH': str(Path(server).parent) + ':' + os.environ.get('LD_LIBRARY_PATH', '')},
            output='screen'))

    actions.append(Node(
        package='ov_msckf', executable='run_subscribe_msckf', name='ov_msckf',
        namespace='ov_msckf', output='screen', parameters=[{
            'use_sim_time': True, 'config_path': value('openvins_config_path'),
            'odom_frame_id': 'odom', 'base_frame_id': 'base_link',
            'T_base_imu_xyz_m': [0.327, 0.0, 0.055],
            'T_base_imu_quat_xyzw': [0.0, 0.0, 0.0, 1.0],
            'publish_global_to_imu_tf': True, 'publish_calibration_tf': False}]))

    def component(package, plugin, name, parameters):
        return ComposableNode(package=package, plugin=plugin, name=name,
                              parameters=[{'use_sim_time': True}, parameters])

    actions.append(ComposableNodeContainer(
        name='relnav_perception_container', namespace='', package='rclcpp_components',
        executable='component_container_mt', output='screen', composable_node_descriptions=[
            component('trt_semseg_ros', 'trt_semseg_ros::TrtSegComponent', 'trt_seg_node', {
                'engine_path': value('yolo_engine_path'),
                'label_space_yaml': str(semseg / 'config/label_space.yaml'),
                'rgb_topic': '/go2/camera/color/image_raw',
                'depth_topic': '/go2/camera/depth/image_rect_raw'}),
            component('dsg_reasoner_bridge', 'dsg_reasoner_bridge::KeyframeBowComponent', 'keyframe_bow_node', {
                'image_topic': '/semantic/synced_rgb',
                'depth_topic': '/semantic/synced_depth',
                'camera_info_topic': '/go2/camera/color/camera_info',
                'vocabulary_path': value('bow_vocabulary_path')})]))

    configs = [str(share / 'config/hydra_orin_indoor.yaml'),
               str(share / 'config/hydra_label_space.yaml'),
               str(hydra_ros / 'config/sinks/mesh_segmenter_sinks.yaml') + '@frontend/objects',
               str(hydra_ros / 'config/sinks/gvd_places_sinks.yaml') + '@frontend/freespace_places',
               str(hydra_ros / 'config/sinks/active_window_sinks.yaml') + '@active_window',
               str(hydra / 'config/lcd/default.yaml')]
    hydra_args = []
    for path in configs:
        hydra_args += ['--config-utilities-file', path]
    hydra_args += ['--config-utilities-yaml',
                  '{enable_lcd: true, robot_id: 0, odom_frame: odom, robot_frame: base_link, map_frame: map}',
                  '--config-utilities-yaml', '{log_path: "' + value('hydra_log_path') + '", glog_verbosity: 2}']
    actions.append(Node(package='hydra_ros', executable='hydra_ros_node', name='hydra',
                        parameters=[{'use_sim_time': True}], arguments=hydra_args, output='screen',
                        remappings=[('/hydra/input/camera/rgb/image_raw', '/semantic/synced_rgb'),
                                    ('/hydra/input/camera/depth_registered/image_rect', '/semantic/synced_depth'),
                                    ('/hydra/input/camera/semantic/image_raw', '/semantic/label_image'),
                                    ('/hydra/input/camera/rgb/camera_info', '/go2/camera/color/camera_info')]))

    # OpenVINS initializes its origin at the IMU. The simulated floor is about
    # 0.374 m below it; height filtering must use that odom-frame convention.
    nav_parameters = ParameterFile(RewrittenYaml(
        source_file=str(share / 'config/nav2_local_odom_only.yaml'), root_key='',
        param_rewrites={'use_sim_time': 'true', 'topic': '/go2/camera/depth/points',
                        'min_obstacle_height': '-0.29', 'robot_radius': '0.36',
                        'vx_max': '0.35', 'vx_min': '-0.15'},
        convert_types=True), allow_substs=True)
    controls = [Node(package=package, executable=executable, name=name,
                     parameters=[nav_parameters], output='screen',
                     remappings=[('/odom', '/ov_msckf/odom_base')])
                for package, executable, name in [('nav2_controller', 'controller_server', 'controller_server'),
                                                  ('nav2_behaviors', 'behavior_server', 'behavior_server'),
                                                  ('nav2_lifecycle_manager', 'lifecycle_manager', 'lifecycle_manager_control')]]
    controls.append(ComposableNodeContainer(
        name='relnav_control_container', namespace='', package='rclcpp_components',
        executable='component_container_mt', output='screen', composable_node_descriptions=[
            component('topo_planner_exec', 'topo_planner_exec::TopoPlannerNode', 'topo_planner_node', {'robot_radius_m': 0.36}),
            component('topo_planner_exec', 'topo_planner_exec::Nav2GoalBridgeNode', 'nav2_goal_bridge_node', {})]))
    controls.append(ComposableNodeContainer(
        name='relnav_reasoner_container', namespace='', package='rclcpp_components',
        executable='component_container_mt', output='screen', composable_node_descriptions=[
            component('dsg_reasoner_bridge', 'dsg_reasoner_bridge::ReasonerBridgeNode', 'reasoner_bridge_node', {
                'robot_radius_m': 0.36, 'label_space_yaml': str(semseg / 'config/label_space.yaml'),
                'schema_and_prompt_yaml': str(reasoner / 'config/schema_and_prompt.yaml')})]))
    actions.append(TimerAction(period=8.0, actions=controls))
    return actions


def generate_launch_description():
    cache = Path.home() / '.cache/relnav-dsg'
    defaults = {'start_simulation': 'true', 'gui': 'true',
                'openvins_config_path': str(Path(get_package_share_directory('relnav_bringup')) / 'config/go2_openvins.yaml'),
                'yolo_engine_path': str(cache / 'yolov8n-seg-480x640-rtx5060ti-fp16.engine'),
                'bow_vocabulary_path': str(cache / 'ORBvoc.yml.gz'),
                'llama_server_bin': '',
                'llama_model_path': str(cache / 'qwen2.5-3b-instruct-q4_k_m.gguf'),
                'hydra_log_path': '/tmp/relnav_go2_hydra'}
    return LaunchDescription([*[DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()],
                              OpaqueFunction(function=build_actions)])

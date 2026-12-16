"""Gazebo Go2 sensors -> OpenVINS -> Hydra -> Places/Nav2 -> articulated gait."""
import math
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

    use_taskset = value('use_taskset').lower() == 'true'
    enable_vio = value('enable_vio').lower() == 'true'
    enable_control = value('enable_control').lower() == 'true'

    def pin(cores):
        return f'taskset -c {cores}' if use_taskset else ''

    vx_max = float(value('vx_max'))
    if not math.isfinite(vx_max) or vx_max <= 0:
        raise ValueError('vx_max must be a positive finite speed in m/s')

    share = Path(get_package_share_directory('relnav_bringup'))
    cpu = value('segmentation') == 'cpu'
    if not cpu and value('segmentation') != 'trt':
        raise ValueError('segmentation must be cpu or trt')
    semseg = Path(get_package_share_directory('relnav_cpu_semseg' if cpu else 'trt_semseg_ros'))
    reasoner = Path(get_package_share_directory('dsg_reasoner_bridge'))
    hydra_ros = Path(get_package_share_directory('hydra_ros'))
    hydra_config = str(share / 'config/hydra_orin_indoor.yaml')
    label_config = str(share / 'config/hydra_label_space.yaml')
    actions = []
    if value('start_simulation').lower() == 'true':
        sim = Path(get_package_share_directory('indoor_bringup'))
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(sim / 'launch/simulation.launch.py')),
            launch_arguments={'robot': 'go2', 'locomotion': 'true',
                              'world_profile': value('world_profile'),
                              'ground_truth_topics': 'true', 'gui': value('gui'),
                              'headless_rendering': 'true' if value('gui') == 'false' else 'false',
                              'camera_width': '640', 'camera_height': '480',
                              'camera_rate': '30', 'imu_rate': '500'}.items()))

        actions.append(Node(package='relnav_bringup', executable='gazebo_view.py',
                            output='screen', parameters=[{'use_sim_time': True}]))

    click_tools = value('click_tools')
    server = '' if (click_tools or not enable_control) else value('llama_server_bin')
    if server:
        actions.append(ExecuteProcess(
            cmd=[server, '-m', value('llama_model_path'), '--host', '127.0.0.1',
                 '--port', '8080', '-c', '2048', '-ngl', '99', '--parallel', '1',
                 '--flash-attn', 'on', '-t', '2'],
            additional_env={'LD_LIBRARY_PATH': str(Path(server).parent) + ':' + os.environ.get('LD_LIBRARY_PATH', '')},
            output='screen'))

    if enable_vio:
        actions.append(Node(
            package='ov_msckf', executable='run_subscribe_msckf', name='ov_msckf',
            namespace='ov_msckf', prefix=pin('0,1'), output='screen', parameters=[{
                'use_sim_time': True, 'config_path': value('openvins_config_path'),
                'odom_frame_id': 'odom', 'base_frame_id': 'base_link',
                'T_base_imu_xyz_m': [0.327, 0.0, 0.055],
                'T_base_imu_quat_xyzw': [0.0, 0.0, 0.0, 1.0],
                'publish_global_to_imu_tf': True, 'publish_calibration_tf': False}]))

    actions.append(Node(package='relnav_pgo', executable='relnav_pgo_node',
                        prefix=pin('5'), parameters=[{'use_sim_time': True}], output='screen'))

    def component(package, plugin, name, parameters):
        return ComposableNode(package=package, plugin=plugin, name=name,
                              parameters=[{'use_sim_time': True}, parameters])

    seg_params = {
        'label_space_yaml': str(semseg / 'config/label_space.yaml'),
        'rgb_topic': '/go2/camera/color/image_raw',
        'depth_topic': '/go2/camera/depth/image_rect_raw',
    }
    perception = []
    if cpu:
        # Separate process keeps OpenCV DNN 4.8 isolated from Humble's cv_bridge 4.5.
        actions.append(Node(package='relnav_cpu_semseg', executable='cpu_seg',
                            name='cpu_seg_node', prefix=pin('6,7'), output='screen', parameters=[
                                seg_params, {'use_sim_time': True, 'onnx_path': value('onnx_path')}]))
    else:
        seg_params['engine_path'] = value('yolo_engine_path')
        perception.append(component('trt_semseg_ros', 'trt_semseg_ros::TrtSegComponent',
                                    'trt_seg_node', seg_params))
    actions.append(ComposableNodeContainer(
        name='relnav_perception_container', prefix=pin('6,7'), namespace='', package='rclcpp_components',
        executable='component_container_mt', output='screen', composable_node_descriptions=perception + [
            component('dsg_reasoner_bridge', 'dsg_reasoner_bridge::KeyframeBowComponent', 'keyframe_bow_node', {
                'image_topic': '/semantic/synced_rgb',
                'depth_topic': '/semantic/synced_depth',
                'camera_info_topic': '/go2/camera/color/camera_info',
                # Sample turns densely enough and allow oblique/mid-turn revisits once cumulative
                # distance (>= 1.5 m) or cumulative yaw excursion (>= 90 deg) separates views.
                'loop_min_time_s': 3.5, 'loop_min_score': 0.012, 'min_keyframe_yaw_rad': math.radians(10.0),
                'camchain_path': str(share / 'config/go2_camchain.yaml'),
                'T_base_imu_xyz_m': [0.327, 0.0, 0.055],
                'color_offset_from_left_m': -0.025,
                'hydra_config_path': hydra_config, 'hydra_label_path': label_config,
                'hydra_log_path': value('hydra_log_path'),
                'vocabulary_path': value('bow_vocabulary_path')})]))

    configs = [hydra_config, label_config,
               str(hydra_ros / 'config/sinks/mesh_segmenter_sinks.yaml') + '@frontend/objects',
               str(hydra_ros / 'config/sinks/gvd_places_sinks.yaml') + '@frontend/freespace_places',
               str(hydra_ros / 'config/sinks/active_window_sinks.yaml') + '@active_window']
    hydra_args = []
    for path in configs:
        hydra_args += ['--config-utilities-file', path]
    hydra_args += ['--config-utilities-yaml',
                  '{enable_lcd: false, robot_id: 0, odom_frame: odom, robot_frame: base_link, map_frame: map}',
                  '--config-utilities-yaml', '{log_path: "' + value('hydra_log_path') + '/online", glog_verbosity: 2}']
    actions.append(Node(package='hydra_ros', executable='hydra_ros_node', name='hydra', prefix=pin('2,3,4'),
                        parameters=[{'use_sim_time': True}], arguments=hydra_args, output='screen',
                        remappings=[('/hydra/backend/dsg', '/relnav/online/dsg'),
                                    ('/hydra/backend/pose_graph', '/relnav/online/pose_graph'),
                                    ('/hydra/input/camera/rgb/image_raw', '/semantic/synced_rgb'),
                                    ('/hydra/input/camera/depth_registered/image_rect', '/semantic/synced_depth'),
                                    ('/hydra/input/camera/semantic/image_raw', '/relnav/online/label_image'),
                                    ('/hydra/input/camera/rgb/camera_info', '/go2/camera/color/camera_info')]))

    if not enable_control:
        return actions

    # OpenVINS initializes its origin at the IMU. The simulated floor is about
    # 0.374 m below it; height filtering must use that odom-frame convention.
    nav_parameters = ParameterFile(RewrittenYaml(
        source_file=str(share / 'config/nav2_local_odom_only.yaml'), root_key='',
        param_rewrites={'use_sim_time': 'true', 'topic': '/go2/camera/depth/points',
                        'min_obstacle_height': '-0.29', 'robot_radius': '0.36',
                        'vx_max': str(vx_max), 'vx_min': '-0.15'},
        convert_types=True), allow_substs=True)
    controls = [Node(package=package, executable=executable, name=name, prefix=pin('5'),
                     parameters=[nav_parameters], output='screen',
                     remappings=[('/odom', '/ov_msckf/odom_base')])
                for package, executable, name in [('nav2_controller', 'controller_server', 'controller_server'),
                                                  ('nav2_behaviors', 'behavior_server', 'behavior_server'),
                                                  ('nav2_lifecycle_manager', 'lifecycle_manager', 'lifecycle_manager_control')]
                if not (click_tools and name == 'lifecycle_manager_control')]
    if click_tools:
        # click_nav runs one lifecycle manager so FollowPath is configured before BT navigation.
        tools = Path(click_tools)
        visualizer = Path(get_package_share_directory('hydra_visualizer'))
        actions.append(Node(
            package='hydra_visualizer', executable='hydra_visualizer_node', name='hydra_visualizer',
            parameters=[{'use_sim_time': True}], output='screen',
            remappings=[('/hydra_visualizer/dsg', '/hydra/backend/dsg')],
            arguments=['--config-utilities-file', str(visualizer / 'config/visualizer_config.yaml'),
                       '--config-utilities-yaml',
                       '{graph: {type: GraphFromRos, frame_id: map}, plugins: {mesh: {type: MeshPlugin}}}']))
        for script in ('vio_tracks.py', 'click_goal.py'):
            actions.append(ExecuteProcess(
                cmd=['/usr/bin/python3', str(tools / script), '--ros-args', '-p', 'use_sim_time:=true'],
                output='screen'))
        controls.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(tools / 'click_nav.launch.py'))))
    else:
        controls.append(ComposableNodeContainer(
            name='relnav_control_container', prefix=pin('5'), namespace='', package='rclcpp_components',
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
    defaults = {'world_profile': 'fast', 'vx_max': '0.35', 'click_tools': '', 'start_simulation': 'true', 'gui': 'true',
                'enable_vio': 'true', 'enable_control': 'true', 'use_taskset': 'true',
                'openvins_config_path': str(Path(get_package_share_directory('relnav_bringup')) / 'config/go2_openvins.yaml'),
                'segmentation': 'trt',
                'onnx_path': str(cache / 'yolov8n-seg.onnx'),
                'yolo_engine_path': str(cache / 'yolov8n-seg-480x640-rtx5060ti-fp16.engine'),
                'bow_vocabulary_path': str(cache / 'ORBvoc.yml.gz'),
                'llama_server_bin': '',
                'llama_model_path': str(cache / 'qwen2.5-3b-instruct-q4_k_m.gguf'),
                'hydra_log_path': '/tmp/relnav_go2_hydra'}
    return LaunchDescription([*[DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()],
                              OpaqueFunction(function=build_actions)])

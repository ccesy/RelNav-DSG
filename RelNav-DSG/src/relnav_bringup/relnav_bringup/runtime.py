"""Shared simulation and hardware topology. Mode selects maps, task selects one goal producer."""
import json
import math
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import yaml

def resolve_imu_extrinsics(mount_link: str, mount_xyz: list, pitch: float, camchain_path: str = ''):
    c_half, s_half = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    optical_imu = False
    p_imu_cam0 = (0.0, 0.0, 0.0)
    if camchain_path and Path(camchain_path).is_file():
        raw = Path(camchain_path).read_text(encoding='utf-8').removeprefix('%YAML:1.0')
        T = ((yaml.safe_load(raw) or {}).get('cam0') or {}).get('T_imu_cam')
        if T:
            optical_imu = (float(T[0][0]) + float(T[1][1]) + float(T[2][2])) > 2.0
            p_imu_cam0 = (float(T[0][3]), float(T[1][3]), float(T[2][3]))
    cp, sp = math.cos(pitch), math.sin(pitch)
    if optical_imu:
        # R_base_imu = Ry(pitch) @ R_FLU_RDF for RealSense optical IMU frames.
        R = ((0.0, -sp, cp), (-1.0, 0.0, 0.0), (0.0, -cp, -sp))
        quat_xyzw = [-0.5 * (c_half + s_half), 0.5 * (c_half + s_half),
                     0.5 * (s_half - c_half), 0.5 * (c_half - s_half)]
    else:
        R = ((cp, 0.0, sp), (0.0, 1.0, 0.0), (-sp, 0.0, cp))
        quat_xyzw = [0.0, s_half, 0.0, c_half]
    if mount_link == 'camera_link':
        imu_xyz = [mount_xyz[i] - sum(R[i][j] * p_imu_cam0[j] for j in range(3)) for i in range(3)]
    else:
        imu_xyz = list(mount_xyz)
    return imu_xyz, quat_xyzw


def resolve_hw_rig(urdf_path: Path, xyz_override: str = '', pitch_deg_override: str = '',
                   camchain_path: str = ''):
    root = ET.fromstring(urdf_path.read_text(encoding='utf-8'))
    target_origin = None
    matched_link = ''
    for target in ('camera_link', 'imu_link'):
        for joint in root.findall('joint'):
            parent, child = joint.find('parent'), joint.find('child')
            if (parent is not None and child is not None
                    and parent.get('link') == 'base_link' and child.get('link') == target):
                target_origin = joint.find('origin')
                if target_origin is None:
                    target_origin = ET.SubElement(joint, 'origin')
                matched_link = target
                break
        if target_origin is not None:
            break
    if target_origin is None:
        raise ValueError(f'No base_link -> camera_link (or imu_link) joint in {urdf_path}')
    xyz = [float(v) for v in (xyz_override.strip() or target_origin.get('xyz', '0 0 0')).split()]
    rpy = [float(v) for v in target_origin.get('rpy', '0 0 0').split()]
    if len(xyz) != 3 or len(rpy) != 3 or not all(math.isfinite(v) for v in (*xyz, *rpy)):
        raise ValueError(f'Invalid base->camera origin in {urdf_path}')
    pitch = math.radians(float(pitch_deg_override)) if pitch_deg_override.strip() else rpy[1]
    if not math.isfinite(pitch) or abs(rpy[0]) > 1e-4 or abs(rpy[2]) > 1e-4:
        raise ValueError(f'Expected pure pitch mount (roll=0, yaw=0), got rpy={rpy}')
    target_origin.set('xyz', f'{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f}')
    target_origin.set('rpy', f'0.0 {pitch:.9f} 0.0')
    imu_xyz, imu_quat = resolve_imu_extrinsics(matched_link, xyz, pitch, camchain_path)
    return ET.tostring(root, encoding='unicode'), imu_xyz, pitch, imu_quat

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, TimerAction, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode, ParameterFile
from launch_ros.parameter_descriptions import ParameterValue
from nav2_common.launch import RewrittenYaml


def resolve_vx_max(task, requested):
    # Resolve the effective task first, including implicit odom_only follow.
    requested_speed = requested.strip().lower()
    vx_max = (0.80 if task == 'follow' else 0.35) if requested_speed == 'auto' else float(requested_speed)
    if not math.isfinite(vx_max) or vx_max <= 0:
        raise ValueError('vx_max must be a positive finite speed in m/s')
    return vx_max


def controller_rewrites(sim, task, radius, vx_max):
    nav_rewrites = {'use_sim_time': str(sim).lower(), 'robot_radius': str(radius),
                    'controller_server.ros__parameters.FollowPath.vx_max': str(vx_max),
                    'controller_server.ros__parameters.DisambigFollowPath.vx_max': str(min(0.20, vx_max)),
                    'vx_min': '0.0' if task == 'follow' else '-0.15'}
    if task == 'follow':
        # Seven 100 ms waypoints cover 14 samples at 20 Hz. A longer MPPI
        # horizon would optimize most samples beyond the final prediction.
        nav_rewrites.update({
            'controller_server.ros__parameters.FollowPath.time_steps': '14',
            # The reference endpoint moves. Keep the terminal penalty local.
            'controller_server.ros__parameters.FollowPath.GoalCritic.cost_weight': '1.5',
            'controller_server.ros__parameters.FollowPath.GoalCritic.threshold_to_consider': '0.15',
            'controller_server.ros__parameters.FollowPath.PathFollowCritic.threshold_to_consider': '0.10',
            'controller_server.ros__parameters.FollowPath.PathFollowCritic.offset_from_furthest': '2'})
    return nav_rewrites


def _resolve_localization_binding(map_package_root: str, map_version_arg: str, floor_id_arg: str):
    if not map_package_root:
        raise ValueError('localization mode requires map_package_root')
    root = Path(map_package_root)
    manifest_path = root / 'manifest.json' if (root / 'manifest.json').is_file() else None
    if manifest_path is None and (root / 'active_version.json').is_file():
        active = json.loads((root / 'active_version.json').read_text(encoding='utf-8')).get('active_version', '')
        if active:
            for cand in (root / 'versions' / active / 'manifest.json', root / active / 'manifest.json'):
                if cand.is_file():
                    manifest_path = cand
                    break
    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        pkg_ver = str(manifest.get('map_version', ''))
        pkg_floor = str(manifest.get('floor_id', ''))
        if map_version_arg and pkg_ver and map_version_arg != pkg_ver:
            raise ValueError(f"map_version '{map_version_arg}' mismatches package '{pkg_ver}'")
        if floor_id_arg and pkg_floor and floor_id_arg != pkg_floor:
            raise ValueError(f"floor_id '{floor_id_arg}' mismatches package '{pkg_floor}'")
        return pkg_ver or map_version_arg, pkg_floor or floor_id_arg
    if map_version_arg and floor_id_arg:
        return map_version_arg, floor_id_arg
    raise ValueError('Cannot resolve map_version/floor_id from map_package_root')


def _should_start_foxglove_viz(mode: str, viz_arg: str, cfg_path: str) -> bool:
    if mode not in ('mapping', 'localization'):
        return False
    flag = viz_arg.strip().lower()
    if flag == 'false':
        return False
    if flag == 'true':
        return True
    if flag != 'auto':
        raise ValueError("foxglove_viz must be 'auto', 'true', or 'false'")
    if not cfg_path:
        return True
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding='utf-8')) or {}
    if not isinstance(cfg, dict):
        raise ValueError('foxglove_viz_config must contain a YAML mapping')
    if not bool(cfg.get('enabled', True)):
        return False
    key = 'publish_in_mapping' if mode == 'mapping' else 'publish_in_localization'
    return bool(cfg.get(key, True))


def build_actions(context, *, sim):
    """Use the same task arbitration and sensor contracts on Go2 and Orin."""
    def value(name):
        return LaunchConfiguration(name).perform(context)

    mode = value('mode').strip().lower()
    task = resolve_task(mode, value('task_mode'))
    is_loc = mode == 'localization'
    mapping = mode == 'mapping'
    mapped = mode != 'odom_only'
    route_path = value('patrol_route_path').strip() if task == 'patrol' else ''
    odom_topic = value('odom_topic')
    alignment = {name: float(value(name)) for name in
                 ('alignment_indoor_m', 'alignment_stair_m', 'alignment_outdoor_m', 'max_valid_speed_mps')}
    alignment['outdoor_tiles'] = value('outdoor_tiles').lower() == 'true'
    raw_session = int(value('session_id'))
    session_id = raw_session if raw_session > 0 else time.time_ns()

    map_package_root = value('map_package_root').strip()
    resolved_ver = value('map_version').strip()
    resolved_floor = value('floor_id').strip()
    if is_loc:
        resolved_ver, resolved_floor = _resolve_localization_binding(
            map_package_root, resolved_ver, resolved_floor)
    else:
        resolved_ver = resolved_ver or 'F1_v1'
        resolved_floor = resolved_floor or 'F1'

    if task == 'patrol' and not route_path:
        # A localization-only deployment can start without a mission. Never auto-run
        # the example waypoints in a real map. A route can be supplied by the package.
        bundled = Path(map_package_root) / 'patrol_route.json'
        if map_package_root and bundled.is_file():
            route_path = str(bundled)
    if task == 'patrol' and not route_path and value('run_immediately').lower() == 'true':
        raise ValueError('run_immediately requires patrol_route_path or a bundled patrol_route.json')
    if route_path:
        route = json.loads(Path(route_path).read_text(encoding='utf-8'))
        if (route['map_version'], route['floor_id']) != (resolved_ver, resolved_floor):
            raise ValueError('Patrol route does not match the map and floor')
    # A default F1 in a multi-floor atlas is not a verified lock. Only
    # permit active disambiguation on a single floor or after a tracking fix.
    multi_floor = False
    if is_loc:
        root = Path(map_package_root)
        folder = root if (root/'manifest.json').exists() else root/'versions'/resolved_ver
        atlas = folder/'atlas_manifest.json'
        if atlas.is_file():
            index = json.loads(atlas.read_text(encoding='utf-8'))
            multi_floor = len({m['floor_id'] for m in index['submaps']}) > 1
            if any(m.get('outdoor') for m in index['submaps']):
                alignment['outdoor_tiles'] = True
        # Evidence, logs and ledgers must never be placed inside the read-only map tree.
        root = Path(map_package_root).resolve()
        outputs = ['change_evidence_dir']
        if task == 'follow':
            outputs.append('follow_evidence_dir')
        if task == 'patrol':
            outputs += ['patrol_evidence_dir', 'patrol_ledger_path']
        for key in outputs:
            if value(key) and Path(value(key)).resolve().is_relative_to(root):
                raise ValueError(f'{key} must be outside map_package_root')
    use_taskset = value('use_taskset').lower() == 'true'
    enable_vio = value('enable_vio').lower() == 'true'
    enable_control = value('enable_control').lower() == 'true'
    total_cores = os.cpu_count() or 8
    active_nav = enable_control and task != 'manual'
    vio_cores = '0,1'
    ctrl_cores = '5' if total_cores > 5 else str(max(0, total_cores - 1))
    if total_cores <= 4:
        work_cores = f'0-{total_cores - 1}'
    elif active_nav and total_cores > 6:
        work_cores = f'2-4,6-{total_cores - 1}'
    else:
        work_cores = f'2-{total_cores - 1}'

    def pin(cores, rt_cmd=''):
        prefix = rt_cmd if value('enable_realtime_affinity').lower() == 'true' else ''
        return prefix + (f'taskset -c {cores}' if use_taskset else '')

    vx_max = resolve_vx_max(task, value('vx_max'))

    share = Path(get_package_share_directory('relnav_bringup'))
    cpu = value('segmentation') == 'cpu'
    if not cpu and value('segmentation') != 'trt':
        raise ValueError('segmentation must be cpu or trt')
    if cpu and task == 'follow':
        raise ValueError('TrackWAM requires TensorRT person instances')
    semseg = Path(get_package_share_directory('trt_semseg_ros'))
    # 两款仿真机器人共用 D435i 内参、左右目相对外参和 ROS 话题。
    # 这里只切换相机支架的 base_link → IMU 变换，与仿真 TF 保持一致。
    robot = value('robot') if sim else ''
    ri = robot == 'ri4438'
    if sim:
        imu_xyz = [0.170, 0.0, 0.040] if ri else [0.327, 0.0, 0.055]
        pitch = math.radians(float(value('ri_camera_pitch_deg')) if ri else 15)
        imu_quat = [0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0)]
        hw_urdf_xml = ''
    else:
        hw_urdf_xml, imu_xyz, pitch, imu_quat = resolve_hw_rig(
            Path(value('sensor_rig_urdf')), value('base_camera_xyz_m'),
            value('base_camera_pitch_deg'), value('camchain_path'))
    rig = {'T_base_imu_xyz_m': imu_xyz, 'T_base_imu_pitch_rad': pitch}
    # RI 平地站稳后约 0.25 m。显式高度覆盖仍同时应用于高程、PCT 和跟随。
    height_arg = value('base_height_m')
    base_height = (0.25 if ri else 0.319) if height_arg == 'auto' else float(height_arg)
    camera = value('bow_camera_info_topic')
    # RI 站姿后膝的水平包络约 0.349 m，保留 0.36 m 的仿真规划半径。
    radius = float(value('robot_radius_m'))
    hydra = mapping and value('start_hydra').lower() == 'true'
    hydra_config = str(share / 'config/hydra_orin_indoor.yaml')
    label_config = str(share / 'config/hydra_label_space.yaml')
    actions = []
    # Fast DDS defaults can drop multi-megabyte images in local shared memory.
    # Respect explicit site profiles, including the newer Fast DDS variable.
    if not any(context.environment.get(k) for k in
               ('FASTRTPS_DEFAULT_PROFILES_FILE', 'FASTDDS_DEFAULT_PROFILES_FILE')):
        actions.append(SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE',
                                              str(share/'config/fastdds_image_transport.xml')))
    if not sim:
        actions.append(Node(package='robot_state_publisher', executable='robot_state_publisher',
                            parameters=[{'robot_description': hw_urdf_xml}]))
    elif value('start_simulation').lower() == 'true':
        sim_share = Path(get_package_share_directory('indoor_bringup'))
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(sim_share / 'launch/simulation.launch.py')),
            launch_arguments={'robot': robot, 'locomotion': 'true',
                              'locomotion_backend': value('locomotion_backend'),
                              'ri_camera_pitch_deg': value('ri_camera_pitch_deg'),
                              'ri_actor': value('ri_actor'),
                              'ri_display': value('ri_display'),
                              'world_profile': value('world_profile'),
                              **{k: value(k) for k in ('x', 'y', 'z', 'yaw')},
                              'ground_truth_topics': 'true', 'gui': value('gui'),
                              'headless_rendering': 'true' if value('gui') == 'false' else 'false',
                              'velocity_policy': value('velocity_policy'),
                              'camera_width': '848', 'camera_height': '480',
                              'camera_rate': '30', 'imu_rate': '500'}.items()))

        actions.append(Node(package='relnav_bringup', executable='gazebo_view.py',
                            output='screen', parameters=[{'use_sim_time': sim}]))

    server = value('llama_server_bin') if task == 'reasoner' and enable_control else ''
    if server:
        actions.append(ExecuteProcess(
            cmd=[server, '-m', value('llama_model_path'), '--host', '127.0.0.1',
                 '--port', '8080', '-c', '2048', '-ngl', '99', '--parallel', '1',
                 '--flash-attn', 'on', '-t', '2'],
            additional_env={'LD_LIBRARY_PATH': str(Path(server).parent) + ':' + os.environ.get('LD_LIBRARY_PATH', '')},
            output='screen'))

    frontend = value('frontend')
    if enable_vio and frontend == 'cuvslam':
        packages = Path(value('cuvslam_site_packages'))
        libraries = [str(packages / 'nvidia' / name / 'lib')
                     for name in ('cublas', 'cusolver', 'cusparse', 'nvjitlink', 'cuda_runtime')]
        actions.append(Node(
            package='relnav_bringup', executable='cuvslam_odom.py', prefix=pin(vio_cores, 'chrt -f 70 '), output='screen',
            remappings=[('/relnav/odom_base', odom_topic)],
            additional_env={'PYTHONPATH': str(packages) + ':' + os.environ.get('PYTHONPATH', ''),
                            'LD_LIBRARY_PATH': ':'.join(libraries + [os.environ.get('LD_LIBRARY_PATH', '')]),
                            'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'},
            parameters=[{'use_sim_time': sim, 'camchain_path': value('camchain_path'), **rig,
                         'inertial': value('cuvslam_imu').lower() == 'true', 'imu_topic': value('imu_topic'),
                         'imu_calibration_path': value('imu_calibration_path')}]))
    elif enable_vio and frontend == 'openvins':
        actions.append(Node(
            package='ov_msckf', executable='run_subscribe_msckf', name='ov_msckf',
            remappings=[('/ov_msckf/odom_base', odom_topic)],
            namespace='ov_msckf', prefix=pin(vio_cores, 'chrt -f 70 '), output='screen', parameters=[{
                'use_sim_time': sim, 'config_path': value('openvins_config_path'),
                'odom_frame_id': 'odom', 'base_frame_id': 'base_link',
                'T_base_imu_xyz_m': imu_xyz,
                'T_base_imu_quat_xyzw': imu_quat,
                'publish_global_to_imu_tf': True, 'publish_calibration_tf': False}]))

    elif enable_vio:
        raise ValueError('frontend must be cuvslam or openvins')

    pgo_params = {**alignment, 'use_sim_time': sim, 'mode': mode, 'session_id': session_id}
    if mapped:
        # A live mapping task uses the same session/map/floor checks as localization.
        pgo_params.update({'map_version': resolved_ver, 'floor_id': resolved_floor})
        actions.append(Node(package='relnav_pgo', executable='relnav_pgo_node',
                        prefix=pin(ctrl_cores, 'chrt -f 50 '), remappings=[('/relnav/odom_base', odom_topic)], parameters=[pgo_params], output='screen'))

    def component(package, plugin, name, parameters):
        return ComposableNode(package=package, plugin=plugin, name=name,
                              remappings=[('/relnav/odom_base', odom_topic)],
                              parameters=[{'use_sim_time': sim}, parameters])

    # Keep the relay alive independently of TensorRT deserialization and inference.
    actions.append(Node(package='trt_semseg_ros', executable='rgbd_sync_relay_node',
                        prefix=pin(work_cores), output='screen', parameters=[{
                            'use_sim_time': sim, 'rgb_topic': value('raw_image_topic'),
                            'depth_topic': value('raw_depth_topic'), 'max_sync_error_ns': 8000000}]))
    perception = []
    low_rate_person = is_loc and task != 'follow' and value('enable_person_seg_in_loc').lower() == 'true'
    if mapping or low_rate_person or (task == 'follow' and enable_control):
        seg_params = {'publish_static_labels': mapping, 'label_space_yaml': str(semseg / 'config/label_space.yaml'),
                      'rgb_topic': '/perception/synced_rgb', 'target_rate_hz': 5.0 if low_rate_person else 10.0}
        if cpu:
            actions.append(Node(package='relnav_cpu_semseg', executable='cpu_seg',
                                prefix=pin(work_cores), output='screen', parameters=[seg_params, {
                                    'use_sim_time': sim, 'onnx_path': value('onnx_path'),
                                    'depth_topic': '/perception/synced_depth'}]))
        else:
            seg_params.update(engine_path=value('yolo_engine_path'), publish_static_labels=mapping)
            perception.append(component('trt_semseg_ros', 'trt_semseg_ros::TrtSegComponent',
                                        'trt_seg_node', seg_params))

    if mapped:
        perception.append(component(
            'dsg_reasoner_bridge', 'dsg_reasoner_bridge::KeyframeBowComponent', 'keyframe_bow_node', {
                'mode': mode, 'session_id': session_id, 'map_package_root': map_package_root,
                'change_evidence_dir': value('change_evidence_dir'),
                'map_version': resolved_ver, 'floor_id': resolved_floor,
                'image_topic': value('bow_image_topic'), 'depth_topic': value('bow_depth_topic'),
                'camera_info_topic': camera, 'dino_engine_path': value('dino_engine_path'),
                'plnet_engine_path': value('plnet_engine_path'), 'salad_engine_path': value('salad_engine_path'),
                'apriltag_size_m': float(value('apriltag_size_m')),
                'floor_height_m': float(value('floor_height_m')),
                **alignment,
                # Sample turns densely enough and allow oblique/mid-turn revisits once cumulative
                # distance (>= 1.5 m) or cumulative yaw excursion (>= 90 deg) separates views.
                'loop_min_time_s': 3.5, 'loop_min_score': 0.012, 'min_keyframe_yaw_rad': math.radians(10.0),
                'camchain_path': value('camchain_path'), **rig,
                'color_offset_from_left_m': -0.025 if sim else 0.015,
                'hydra_config_path': hydra_config if hydra else '',
                'hydra_label_path': label_config, 'hydra_log_path': value('hydra_log_path'),
                'vocabulary_path': value('bow_vocabulary_path')}))
    if task == 'follow' and enable_control:
        # Both consumers live in this container so a single DINOv2 context can serve them.
        perception.append(component('relnav_trackwam', 'relnav_trackwam::TrackWamFollowNode',
                                    'trackwam_follow_node', {
                                        'dino_engine_path': value('dino_engine_path'),
                                        'trackwam_engine_path': value('trackwam_engine_path'),
                                        'follow_backend': value('follow_backend'),
                                        'follow_speed_mps': vx_max,
                                        'follow_horizon_s': float(value('follow_horizon_s')),
                                        'base_height_m': base_height,
                                        'standoff_m': float(value('standoff_m')),
                                        'follow_evidence_dir': value('follow_evidence_dir'),
                                        'follow_mode': value('follow_mode'), 'camera_info_topic': camera}))
    if perception:
        actions.append(ComposableNodeContainer(
            name='relnav_perception_container', prefix=pin(work_cores), namespace='', package='rclcpp_components',
            executable='component_container_mt', output='screen', composable_node_descriptions=perception))
    if hydra:
        hydra_ros = Path(get_package_share_directory('hydra_ros'))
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
        actions.append(Node(package='hydra_ros', executable='hydra_ros_node', name='hydra', prefix=pin(work_cores),
                            parameters=[{'use_sim_time': sim}], arguments=hydra_args, output='screen',
                            remappings=[('/hydra/backend/dsg', '/relnav/online/dsg'),
                                        ('/hydra/backend/pose_graph', '/relnav/online/pose_graph'),
                                        ('/hydra/input/camera/rgb/image_raw', '/relnav/online/static_rgb'),
                                        ('/hydra/input/camera/depth_registered/image_rect', '/relnav/online/static_depth'),
                                        ('/hydra/input/camera/semantic/image_raw', '/relnav/online/label_image'),
                                        ('/hydra/input/camera/rgb/camera_info', camera)]))

    if _should_start_foxglove_viz(mode, value('foxglove_viz'), value('foxglove_viz_config')):
        viz_params = {'use_sim_time': sim,
                      'config_path': value('foxglove_viz_config'),
                      'label_space_yaml': label_config}
        if value('foxglove_viz').strip().lower() == 'true':
            viz_params['enabled'] = True
        actions.append(Node(
            package='dsg_reasoner_bridge', executable='foxglove_dsg_viz_node',
            name='foxglove_dsg_viz_node', prefix=pin(work_cores), output='screen',
            parameters=[viz_params]))

    # RI 原始加速度含落足冲击。高程节点可选用自身已有的曝光时刻 VIO 姿态，
    # 此时仅将其可选重力输入隔离到私有话题。原始 IMU 仍按标定供前端订阅。
    terrain_imu = value('imu_topic')
    if ri and value('ri_elevation_attitude') == 'vio':
        terrain_imu = '~/unused_raw_accel'
    if ri and value('ri_elevation_attitude') not in ('vio', 'imu'):
        raise ValueError('ri_elevation_attitude must be vio or imu')
    if enable_vio or enable_control:
        actions.append(Node(
            package='trt_semseg_ros', executable='cuda_elevation_node', output='screen',
            parameters=[{'use_sim_time': sim, 'base_height_m': base_height, 'half_width_m': radius,
                         'braking_distance_m': float(value('braking_distance_m'))}],
            remappings=[('depth', '/perception/synced_depth'),
                        ('camera_info', camera),
                        ('imu', terrain_imu)]))

    if not enable_control or task == 'manual':
        return actions

    nav_rewrites = controller_rewrites(sim, task, radius, vx_max)
    nav_parameters = ParameterFile(RewrittenYaml(
        source_file=str(share / 'config/nav2_local_odom_only.yaml'), root_key='',
        param_rewrites=nav_rewrites,
        convert_types=True), allow_substs=True)
    controls = [Node(package=package, executable=executable, name=name, prefix=pin(ctrl_cores, 'chrt -f 50 '),
                     parameters=[nav_parameters], output='screen',
                     remappings=[('/odom', odom_topic), ('/cmd_vel', '/relnav/controller_cmd_vel')])
                for package, executable, name in [('nav2_controller', 'controller_server', 'controller_server'),
                                                  ('nav2_behaviors', 'behavior_server', 'behavior_server'),
                                                  ('nav2_lifecycle_manager', 'lifecycle_manager', 'lifecycle_manager_control')]
                ]
    control_nodes = []
    if task != 'follow':
        control_nodes.append(component(
            'topo_planner_exec', 'topo_planner_exec::TopoPlannerNode', 'topo_planner_node', {
                'robot_radius_m': radius, 'base_height_m': base_height,
                'map_package_root': map_package_root if is_loc else '',
                'patrol_route_path': route_path, 'multi_floor': multi_floor}))
    control_nodes.append(component(
        'topo_planner_exec', 'topo_planner_exec::Nav2GoalBridgeNode', 'nav2_goal_bridge_node', {
            'goal_z_tolerance_m': float(value('goal_z_tolerance_m')),
            'standoff_m': float(value('standoff_m')), 'gate_controller_output': True, 'projection_rate_hz': 20.0,
            'braking_deceleration_mps2': float(value('braking_deceleration_mps2')),
            'require_follow_localization': is_loc and task == 'follow', 'multi_floor': multi_floor,
            'nominal_speed_mps': vx_max, 'follow_mode': task == 'follow'}))
    controls.append(ComposableNodeContainer(
        name='relnav_control_container', prefix=pin(ctrl_cores, 'chrt -f 50 '), namespace='', package='rclcpp_components',
        executable='component_container_mt', output='screen', composable_node_descriptions=control_nodes))
    if task == 'click':
        controls.append(Node(package='relnav_bringup', executable='click_goal.py',
                             output='screen', parameters=[{'use_sim_time': sim,
                                'target_floor_id': value('click_floor_id'),
                                'target_submap_id': value('click_submap_id')}]))
    elif task == 'reasoner':
        reasoner = Path(get_package_share_directory('dsg_reasoner_bridge'))
        controls.append(ComposableNodeContainer(
            name='relnav_reasoner_container', namespace='', package='rclcpp_components',
            executable='component_container_mt', output='screen', composable_node_descriptions=[
                component('dsg_reasoner_bridge', 'dsg_reasoner_bridge::ReasonerBridgeNode', 'reasoner_bridge_node', {
                    'robot_radius_m': radius, 'label_space_yaml': str(semseg / 'config/label_space.yaml'),
                    'schema_and_prompt_yaml': str(reasoner / 'config/schema_and_prompt.yaml')})]))
    elif task == 'patrol':
        controls.append(Node(
            package='relnav_bringup', executable='patrol.py', name='relnav_patrol_node',
            output='screen', parameters=[{
                'use_sim_time': sim,
                'route_path': route_path, 'expected_checkpoint_count': 0,
                'run_immediately': ParameterValue(LaunchConfiguration('run_immediately'), value_type=bool),
                'scheduled_slot': ParameterValue(LaunchConfiguration('scheduled_slot'), value_type=str),
                'ledger_db_path': value('patrol_ledger_path'),
                'evidence_dir': value('patrol_evidence_dir'),
                'image_topic': '/perception/synced_rgb',
                'max_disambig_attempts': int(value('max_disambig_attempts')),
                'multi_floor': multi_floor, 'odom_topic': odom_topic}]))
    actions.append(TimerAction(period=8.0, actions=controls))
    return actions


def resolve_task(mode, task):
    defaults = {'mapping': 'manual', 'localization': 'patrol', 'odom_only': 'follow'}
    if mode not in defaults:
        raise ValueError(f'Unknown map mode {mode}')
    task = task.strip().lower() or defaults[mode]
    if task not in ('manual', 'patrol', 'reasoner', 'follow', 'click'):
        raise ValueError(f'Unknown task_mode {task}')
    if mode == 'odom_only' and task not in ('manual', 'follow'):
        raise ValueError(f'{task} requires a map')
    return task


def description(sim):
    cache = Path.home() / '.cache/relnav-dsg'
    share = Path(get_package_share_directory('relnav_bringup'))
    cuv = next((parent / 'benchmark/cuv/.venv' for parent in share.parents
                if (parent / 'benchmark/cuv/.venv').is_dir()), Path(os.sys.prefix))
    # Resolve each model separately. A partially populated local install can
    # share the remaining user cache without hiding its engines.
    local = next((p/'.runtime/models' for p in (Path.cwd(), *share.parents)
                  if (p/'.runtime/models').is_dir()), Path.cwd()/'.runtime/models')
    def asset(name):
        return local/name if (local/name).is_file() else cache/name
    def model(name):
        path = asset(name + '.engine')
        return str(path) if path.is_file() else ''
    config = share / 'config'
    camera = '/go2/camera' if sim else '/camera'
    yolo = model('yolov8n-seg-fp16')
    if not yolo and sim:
        yolo = model('yolov8n-seg-480x640-rtx5060ti-fp16')
    defaults = {'task_mode': '', 'mode': 'mapping', 'session_id': '0',
                'map_package_root': os.getenv('RELNAV_MAP_ROOT', str(cache / 'maps')),
                'map_version': '', 'floor_id': '',
                'patrol_route_path': '', 'patrol_ledger_path': '.runtime/patrol/ledger/patrol.sqlite3',
                'patrol_evidence_dir': '.runtime/patrol/evidence',
                'run_immediately': 'false', 'scheduled_slot': '',
                'change_evidence_dir': '',
                'max_valid_speed_mps': '1.8', 'follow_horizon_s': '1.2',
                'alignment_indoor_m': '8.0', 'alignment_stair_m': '12.0', 'alignment_outdoor_m': '25.0',
                'enable_person_seg_in_loc': 'true', 'max_disambig_attempts': '2',
                'standoff_m': '1.5', 'follow_backend': 'wam', 'follow_evidence_dir': '.runtime/follow',
                'click_floor_id': '', 'click_submap_id': '', 'goal_z_tolerance_m': '0.35',
                'x': '0', 'y': '0', 'z': '0.05', 'yaw': '0',
                'odom_topic': '/relnav/odom_base', 'braking_deceleration_mps2': '0.30', 'braking_distance_m': '0.85', 'robot_radius_m': '0.36' if sim else '0.25',
                'raw_image_topic': camera+'/color/image_raw',
                'raw_depth_topic': camera+('/depth/image_rect_raw' if sim else '/aligned_depth_to_color/image_raw'),
                'bow_image_topic': '/perception/synced_rgb', 'bow_depth_topic': '/perception/synced_depth',
                'bow_camera_info_topic': camera+'/color/camera_info',
                'imu_topic': camera+'/imu', 'cuvslam_imu': 'false' if sim else 'true',
                'imu_calibration_path': str(config / ('go2_imu.yaml' if sim else 'kalibr_imu_noise.yaml')),
                'base_height_m': 'auto' if sim else '0.319', 'enable_realtime_affinity': 'false', 'start_hydra': 'true',
                'velocity_policy': '', 'follow_mode': 'rgb', 'outdoor_tiles': 'false',
                'apriltag_size_m': '0.16', 'floor_height_m': '3.0',
                'dino_engine_path': model('dinov2'), 'trackwam_engine_path': model('trackwam'),
                'salad_engine_path': model('salad'), 'plnet_engine_path': model('plnet'),
                'sensor_rig_urdf': str(config / 'relnav_sensor_rig.urdf'),
                'base_camera_xyz_m': '', 'base_camera_pitch_deg': '',
                'camchain_path': str(config / ('go2_camchain.yaml' if sim else 'kalibr_camchain_imucam.yaml')), 'frontend': 'cuvslam', 'cuvslam_site_packages': str(cuv / 'lib/python3.10/site-packages'),
                'world_profile': 'fast', 'vx_max': 'auto', 'start_simulation': 'true' if sim else 'false', 'gui': 'true',
                'enable_vio': 'true', 'enable_control': 'true', 'use_taskset': 'true',
                'openvins_config_path': str(config / ('go2_openvins.yaml' if sim else 'openvins_estimator.yaml')),
                'segmentation': 'trt',
                'onnx_path': str(asset('yolov8n-seg.onnx')),
                'yolo_engine_path': yolo,
                'bow_vocabulary_path': str(asset('ORBvoc.yml.gz')),
                'llama_server_bin': os.getenv('LLAMA_SERVER_BIN', ''),
                'llama_model_path': str(asset('qwen2.5-3b-instruct-q4_k_m.gguf')),
                'hydra_log_path': '/tmp/relnav_go2_hydra',
                'foxglove_viz': 'auto',
                'foxglove_viz_config': str(config / 'foxglove_viz.yaml')}
    if sim:
        defaults.update(robot='go2', locomotion_backend='sm50k', ri_camera_pitch_deg='10', ri_actor='false', ri_display='false',
                        ri_elevation_attitude='vio')
    help_text = {
        'robot': 'Gazebo robot model: go2 or ri4438.',
        'ri_camera_pitch_deg': 'Downward pitch of the simulated RI camera and its calibrated rig.',
        'ri_elevation_attitude': 'RI elevation roll and pitch from odometry TF (vio) or raw accelerometer (imu).',
        'ri_display': 'Add the RI corridor exhibit for semantic navigation.',
        'ri_actor': 'Add a simulated walking subject for follow tests.',
        'locomotion_backend': 'RI-4438 walking policy: sm50k or trot25k.',
        'base_height_m': 'Base height above ground. Simulation auto selects 0.25 m for RI-4438 or 0.319 m for Go2.',
        'mode': 'mapping | localization | odom_only',
        'task_mode': 'manual | patrol | reasoner | follow | click. Defaults by mode: manual, patrol, follow.',
        'vx_max': 'auto selects 0.80 m/s for follow and 0.35 m/s for other tasks. Positive overrides apply to both planner and bridge.',
        'follow_horizon_s': 'Moving target lookahead in seconds, from 1.0 to 1.5.',
        'frontend': 'cuvslam (default) or openvins',
        'cuvslam_imu': 'Fuse timestamped IMU into the stereo tracker.',
        'map_package_root': 'Writable atlas root in mapping, read-only root in localization.',
        'patrol_route_path': 'Route JSON. Patrol stays idle if no route is available.',
        'braking_deceleration_mps2': 'Positive braking deceleration for the forward range speed cap.',
        'foxglove_viz': 'Foxglove 3D mesh/DSG visualizer: auto (follow foxglove_viz.yaml), true, or false.',
        'foxglove_viz_config': 'YAML file controlling Foxglove 3D mesh and DSG layer switches.',
    }
    return LaunchDescription([*[DeclareLaunchArgument(k, default_value=v, description=help_text.get(k, ''))
                                for k, v in defaults.items()],
                              OpaqueFunction(function=build_actions, kwargs={'sim': sim})])

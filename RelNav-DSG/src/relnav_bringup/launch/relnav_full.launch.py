import json
import os
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue


def _resolve_localization_binding(map_package_root: str, map_version_arg: str, floor_id_arg: str):
    if not map_package_root:
        raise ValueError("localization mode requires map_package_root")
    root = Path(map_package_root)
    manifest_path = root / "manifest.json" if (root / "manifest.json").is_file() else None
    if manifest_path is None and (root / "active_version.json").is_file():
        active = json.loads((root / "active_version.json").read_text(encoding="utf-8")).get(
            "active_version", ""
        )
        if active:
            for cand in (
                root / "versions" / active / "manifest.json",
                root / active / "manifest.json",
            ):
                if cand.is_file():
                    manifest_path = cand
                    break
    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        pkg_ver = str(manifest.get("map_version", ""))
        pkg_floor = str(manifest.get("floor_id", ""))
        if map_version_arg and pkg_ver and map_version_arg != pkg_ver:
            raise ValueError(f"map_version '{map_version_arg}' mismatches package '{pkg_ver}'")
        if floor_id_arg and pkg_floor and floor_id_arg != pkg_floor:
            raise ValueError(f"floor_id '{floor_id_arg}' mismatches package '{pkg_floor}'")
        return pkg_ver or map_version_arg, pkg_floor or floor_id_arg
    if map_version_arg and floor_id_arg:
        return map_version_arg, floor_id_arg
    raise ValueError("Cannot resolve map_version/floor_id from map_package_root")


def _build_staged_actions(context, *args, **kwargs):
    bringup_share = get_package_share_directory("relnav_bringup")
    semseg_share = get_package_share_directory("trt_semseg_ros")
    reasoner_share = get_package_share_directory("dsg_reasoner_bridge")

    mode = LaunchConfiguration("mode").perform(context).strip().lower()
    if mode not in ("mapping", "localization"):
        raise ValueError("mode must be 'mapping' or 'localization'")
    is_loc = mode == "localization"
    raw_session = int(LaunchConfiguration("session_id").perform(context))
    session_id = raw_session if raw_session > 0 else time.time_ns()
    map_package_root = LaunchConfiguration("map_package_root").perform(context).strip()
    resolved_ver = LaunchConfiguration("map_version").perform(context).strip()
    resolved_floor = LaunchConfiguration("floor_id").perform(context).strip()
    if is_loc:
        resolved_ver, resolved_floor = _resolve_localization_binding(
            map_package_root, resolved_ver, resolved_floor
        )
        route_path = LaunchConfiguration("patrol_route_path").perform(context).strip()
        if route_path:
            route = json.loads(Path(route_path).read_text(encoding="utf-8"))
            if (route["map_version"], route["floor_id"]) != (resolved_ver, resolved_floor):
                raise ValueError("Patrol route does not match the localization map and floor")
    else:
        resolved_ver = resolved_ver or "F1_v1"
        resolved_floor = resolved_floor or "F1"

    enable_rt = LaunchConfiguration("enable_realtime_affinity").perform(context).lower() == "true"
    engine_path = LaunchConfiguration("yolo_engine_path").perform(context)
    robot_radius_m = float(LaunchConfiguration("robot_radius_m").perform(context))
    llama_server_bin = LaunchConfiguration("llama_server_bin").perform(context)
    llama_model_path = LaunchConfiguration("llama_model_path").perform(context)
    vocabulary_path = LaunchConfiguration("bow_vocabulary_path").perform(context)

    urdf_path = os.path.join(bringup_share, "config", "relnav_sensor_rig.urdf")
    with open(urdf_path, "r", encoding="utf-8") as f:
        robot_description = f.read()

    ov_config_path = os.path.join(bringup_share, "config", "openvins_estimator.yaml")
    nav2_config_path = os.path.join(bringup_share, "config", "nav2_local_odom_only.yaml")
    label_space_path = os.path.join(semseg_share, "config", "label_space.yaml")
    schema_prompt_path = os.path.join(reasoner_share, "config", "schema_and_prompt.yaml")

    prefix_vio = "chrt -f 70 taskset -c 0,1" if enable_rt else "taskset -c 0,1"
    prefix_mapping = "nice -n -5 taskset -c 2,3,4" if enable_rt else "taskset -c 2,3,4"
    prefix_ctrl = "chrt -f 50 taskset -c 5" if enable_rt else "taskset -c 5"
    prefix_io = "taskset -c 6,7"
    hydra_config_path = os.path.join(bringup_share, "config", "hydra_orin_indoor.yaml")
    hydra_labelspace_path = os.path.join(bringup_share, "config", "hydra_label_space.yaml")

    depth_topic = LaunchConfiguration("bow_depth_topic").perform(context)
    start_hydra = LaunchConfiguration("start_hydra").perform(context).lower() == "true"
    log_path = LaunchConfiguration("hydra_log_path").perform(context)
    actions = []

    # Stage T+0s: Static Single-Parent URDF (base_link -> sensors) + optional llama-server warmup
    actions.append(
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="robot_state_publisher",
            output="screen",
            parameters=[{"robot_description": robot_description}],
        )
    )

    if not is_loc and llama_server_bin and llama_model_path:
        actions.append(
            ExecuteProcess(
                cmd=[
                    "taskset", "-c", "6,7",
                    llama_server_bin,
                    "-m", llama_model_path,
                    "--host", "127.0.0.1",
                    "--port", "8080",
                    "-c", "2048",
                    "-ngl", "99",
                    "--parallel", "1",
                    "--flash-attn", "on",
                    "-t", "2",
                ],
                output="screen",
            )
        )

    # Stage T+3s: L1 OpenVINS high-rate smooth VIO (natively broadcasting odom -> base_link)
    openvins_node = Node(
        package="ov_msckf",
        executable="run_subscribe_msckf",
        name="ov_msckf",
        namespace="ov_msckf",
        output="screen",
        prefix=prefix_vio,
        parameters=[
            {
                "config_path": ov_config_path,
                "odom_frame_id": "odom",
                "base_frame_id": "base_link",
                "T_base_imu_xyz_m": [0.120, 0.000, 0.250],
                "T_base_imu_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                "publish_global_to_imu_tf": True,
                "publish_calibration_tf": False,
            }
        ],
    )
    actions.append(TimerAction(period=3.0, actions=[openvins_node]))

    pgo_params = {"mode": mode, "session_id": session_id}
    if is_loc:
        pgo_params.update({"map_version": resolved_ver, "floor_id": resolved_floor})
    actions.append(Node(package="relnav_pgo", executable="relnav_pgo_node",
                        prefix=prefix_ctrl, parameters=[pgo_params], output="screen"))

    raw_image_topic = LaunchConfiguration("raw_image_topic").perform(context)
    raw_depth_topic = LaunchConfiguration("raw_depth_topic").perform(context)
    imu_topic = LaunchConfiguration("imu_topic").perform(context)
    bow_img = LaunchConfiguration("bow_image_topic").perform(context)
    if bow_img == "/semantic/synced_rgb":
        bow_img = raw_image_topic
    if depth_topic == "/semantic/synced_depth":
        depth_topic = raw_depth_topic

    actions.append(
        Node(
            package="trt_semseg_ros",
            executable="cuda_elevation_node",
            output="screen",
            parameters=[
                {
                    "base_height_m": float(LaunchConfiguration("base_height_m").perform(context)),
                    "half_width_m": robot_radius_m,
                    "braking_distance_m": float(
                        LaunchConfiguration("braking_distance_m").perform(context)
                    ),
                }
            ],
            remappings=[
                ("depth", raw_depth_topic),
                ("camera_info", LaunchConfiguration("bow_camera_info_topic").perform(context)),
                ("imu", imu_topic),
            ],
        )
    )

    perception_nodes = []
    if not is_loc:
        perception_nodes.append(
            ComposableNode(
                package="trt_semseg_ros",
                plugin="trt_semseg_ros::TrtSegComponent",
                name="trt_seg_node",
                parameters=[
                    {
                        "engine_path": engine_path,
                        "label_space_yaml": label_space_path,
                        "score_thresh": 0.40,
                        "nms_iou_thresh": 0.45,
                        "target_rate_hz": 10.0,
                        "max_sync_error_ns": 8000000,
                    }
                ],
            )
        )
    perception_nodes.append(
        ComposableNode(
            package="dsg_reasoner_bridge",
            plugin="dsg_reasoner_bridge::KeyframeBowComponent",
            name="keyframe_bow_node",
            parameters=[
                {
                    "mode": mode,
                    "session_id": session_id,
                    "map_package_root": map_package_root,
                    "change_evidence_dir": LaunchConfiguration("change_evidence_dir").perform(context),
                    "map_version": resolved_ver,
                    "floor_id": resolved_floor,
                    "odom_frame_id": "odom",
                    "base_frame_id": "base_link",
                    "image_topic": bow_img,
                    "depth_topic": depth_topic,
                    "camera_info_topic": LaunchConfiguration("bow_camera_info_topic").perform(context),
                    "min_keyframe_translation_m": 0.35,
                    "min_keyframe_yaw_rad": 0.174533,
                    "num_orb_features": 500,
                    "vocabulary_path": vocabulary_path,
                    "camchain_path": os.path.join(bringup_share, "config", "kalibr_camchain_imucam.yaml"),
                    "T_base_imu_xyz_m": [0.120, 0.0, 0.250],
                    "color_offset_from_left_m": 0.015,
                    "hydra_config_path": hydra_config_path if (start_hydra and not is_loc) else "",
                    "hydra_label_path": hydra_labelspace_path,
                    "hydra_log_path": log_path,
                }
            ],
        )
    )

    # Stage T+6s: L2 NITROS / IntraProcess MultiThreaded ComponentContainer
    perception_container = ComposableNodeContainer(
        name="relnav_perception_container",
        namespace="",
        package="rclcpp_components",
        executable="component_container_mt",
        prefix=prefix_io,
        output="screen",
        composable_node_descriptions=perception_nodes,
    )
    actions.append(TimerAction(period=6.0, actions=[perception_container]))

    # Stage T+6s: L2-B Hydra (mapping mode only), pinned to cores 2-4.
    if start_hydra and not is_loc:
        hydra_ros_share = get_package_share_directory("hydra_ros")
        sinks_dir = os.path.join(hydra_ros_share, "config", "sinks")
        hydra_node = Node(
            package="hydra_ros",
            executable="hydra_ros_node",
            name="hydra",
            output="screen",
            prefix=prefix_mapping,
            arguments=[
                "--config-utilities-file", hydra_config_path,
                "--config-utilities-file", hydra_labelspace_path,
                "--config-utilities-file", os.path.join(sinks_dir, "mesh_segmenter_sinks.yaml") + "@frontend/objects",
                "--config-utilities-file", os.path.join(sinks_dir, "gvd_places_sinks.yaml") + "@frontend/freespace_places",
                "--config-utilities-file", os.path.join(sinks_dir, "active_window_sinks.yaml") + "@active_window",
                "--config-utilities-yaml", ' {enable_lcd: false, log_path: "' + log_path + '/online"}',
                "--config-utilities-yaml",
                "{robot_id: 0, odom_frame: odom, robot_frame: base_link, map_frame: map}",
            ],
            remappings=[
                *([("/hydra/backend/dsg", "/relnav/online/dsg")] if depth_topic else []),
                ("/hydra/backend/pose_graph", "/relnav/online/pose_graph"),
                ("/hydra/input/camera/rgb/image_raw", "/semantic/synced_rgb"),
                ("/hydra/input/camera/depth_registered/image_rect", "/semantic/synced_depth"),
                ("/hydra/input/camera/semantic/image_raw",
                 "/relnav/online/label_image" if depth_topic else "/semantic/label_image"),
                ("/hydra/input/camera/rgb/camera_info", "/camera/color/camera_info"),
            ],
        )
        actions.append(TimerAction(period=6.0, actions=[hydra_node]))

    # Stage T+9s: L4 Trimmed odom-only Nav2 + Places A* + Goal Bridge + L3 Async Reasoner Bridge
    stage_l3_l4 = [
        Node(
            package="nav2_controller",
            executable="controller_server",
            name="controller_server",
            output="screen",
            prefix=prefix_ctrl,
            parameters=[nav2_config_path],
            remappings=[("/odom", "/ov_msckf/odom_base")],
        ),
        Node(
            package="nav2_behaviors",
            executable="behavior_server",
            name="behavior_server",
            output="screen",
            prefix=prefix_ctrl,
            parameters=[nav2_config_path],
            remappings=[("/odom", "/ov_msckf/odom_base")],
        ),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_control",
            output="screen",
            prefix=prefix_io,
            parameters=[nav2_config_path],
        ),
        ComposableNodeContainer(
            name="relnav_control_container",
            namespace="",
            package="rclcpp_components",
            executable="component_container_mt",
            prefix=prefix_ctrl,
            output="screen",
            composable_node_descriptions=[
                ComposableNode(
                    package="topo_planner_exec",
                    plugin="topo_planner_exec::TopoPlannerNode",
                    name="topo_planner_node",
                    parameters=[
                        {
                            "robot_radius_m": robot_radius_m,
                            "preferred_clearance_m": 0.60,
                            "clearance_penalty_weight_m": 0.25,
                            "map_package_root": map_package_root,
                            "patrol_route_path": LaunchConfiguration("patrol_route_path")
                            .perform(context)
                            .strip(),
                        }
                    ],
                ),
                ComposableNode(
                    package="topo_planner_exec",
                    plugin="topo_planner_exec::Nav2GoalBridgeNode",
                    name="nav2_goal_bridge_node",
                    parameters=[
                        {
                            "projection_rate_hz": 10.0,
                            "waypoint_reach_radius_m": 0.45,
                            "goal_xy_tolerance_m": 0.25,
                            "goal_yaw_tolerance_rad": 0.20,
                        }
                    ],
                ),
            ],
        ),
    ]
    if not is_loc:
        stage_l3_l4.append(
            ComposableNodeContainer(
                name="relnav_reasoner_container",
                namespace="",
                package="rclcpp_components",
                executable="component_container_mt",
                prefix=prefix_io,
                output="screen",
                composable_node_descriptions=[
                    ComposableNode(
                        package="dsg_reasoner_bridge",
                        plugin="dsg_reasoner_bridge::ReasonerBridgeNode",
                        name="reasoner_bridge_node",
                        parameters=[
                            {
                                "robot_radius_m": robot_radius_m,
                                "query_walk_radius_m": 25.0,
                                "near_object_dist_m": 1.5,
                                "label_space_yaml": label_space_path,
                                "schema_and_prompt_yaml": schema_prompt_path,
                            }
                        ],
                    ),
                ],
            )
        )
    elif LaunchConfiguration("patrol_route_path").perform(context).strip():
        stage_l3_l4.append(
            Node(
                package="relnav_bringup",
                executable="patrol.py",
                name="relnav_patrol_node",
                output="screen",
                parameters=[
                    {
                        "route_path": LaunchConfiguration("patrol_route_path").perform(context).strip(),
                        "run_immediately": ParameterValue(LaunchConfiguration("run_immediately"), value_type=bool),
                        "scheduled_slot": ParameterValue(LaunchConfiguration("scheduled_slot"), value_type=str),
                        "ledger_db_path": LaunchConfiguration("patrol_ledger_path").perform(context),
                        "evidence_dir": LaunchConfiguration("patrol_evidence_dir").perform(context),
                        "image_topic": raw_image_topic,
                        "odom_topic": "/ov_msckf/odom_base",
                    }
                ],
            )
        )
    actions.append(TimerAction(period=9.0, actions=stage_l3_l4))

    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("mode", default_value="mapping"),
            DeclareLaunchArgument("session_id", default_value="0"),
            DeclareLaunchArgument("map_package_root", default_value=""),
            DeclareLaunchArgument("map_version", default_value=""),
            DeclareLaunchArgument("floor_id", default_value=""),
            DeclareLaunchArgument("patrol_route_path", default_value=""),
            DeclareLaunchArgument("run_immediately", default_value="false"),
            DeclareLaunchArgument("scheduled_slot", default_value=""),
            DeclareLaunchArgument("change_evidence_dir", default_value=""),
            DeclareLaunchArgument(
                "patrol_ledger_path", default_value=".runtime/patrol/ledger/patrol.sqlite3"
            ),
            DeclareLaunchArgument("patrol_evidence_dir", default_value=".runtime/patrol/evidence"),
            DeclareLaunchArgument("raw_image_topic", default_value="/camera/color/image_raw"),
            DeclareLaunchArgument(
                "raw_depth_topic", default_value="/camera/aligned_depth_to_color/image_raw"
            ),
            DeclareLaunchArgument("imu_topic", default_value="/camera/imu"),
            DeclareLaunchArgument("base_height_m", default_value="0.319"),
            DeclareLaunchArgument("braking_distance_m", default_value="0.95"),
            DeclareLaunchArgument(
                "enable_realtime_affinity",
                default_value="false",
                description="Enable SCHED_FIFO chrt priorities (requires CAP_SYS_NICE / root on Jetson Orin).",
            ),
            DeclareLaunchArgument(
                "yolo_engine_path",
                default_value="",
                description="Path to TensorRT FP16 YOLOv8-Seg .engine file.",
            ),
            DeclareLaunchArgument(
                "bow_vocabulary_path",
                description="Path to a trained DBoW2 ORB vocabulary (.yml or .yml.gz), with L1 scoring.",
            ),
            DeclareLaunchArgument(
                "start_hydra",
                default_value="true",
                description="Start hydra_ros_node (requires Hydra stack built in the workspace).",
            ),
            DeclareLaunchArgument("hydra_log_path", default_value="/tmp/relnav_hydra"),
            DeclareLaunchArgument("bow_image_topic", default_value="/semantic/synced_rgb"),
            DeclareLaunchArgument("bow_depth_topic", default_value="/semantic/synced_depth",
                                  description="Registered depth topic; empty selects the mono/NITROS path."),
            DeclareLaunchArgument("bow_camera_info_topic", default_value="/camera/color/camera_info"),
            DeclareLaunchArgument(
                "robot_radius_m",
                default_value="0.25",
                description="Physical robot inscribed collision radius in meters.",
            ),
            DeclareLaunchArgument(
                "llama_server_bin",
                default_value="",
                description="Optional path to compiled llama-server binary.",
            ),
            DeclareLaunchArgument(
                "llama_model_path",
                default_value="",
                description="Optional path to Qwen2.5-3B-Instruct-Q4_K_M.gguf.",
            ),
            OpaqueFunction(function=_build_staged_actions),
        ]
    )

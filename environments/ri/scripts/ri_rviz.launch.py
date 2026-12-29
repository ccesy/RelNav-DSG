"""RI 建图显示。所有辅助进程随 RViz 退出，不影响独立的仿真与建图进程。"""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import ExecuteProcess, Shutdown
from launch_ros.actions import Node


def generate_launch_description():
    ri = Path(__file__).resolve().parents[1]
    tracks = ri.parents[1] / 'RelNav-DSG/tools/vio_tracks.py'
    # 使用地图端发布的完整 DSG。显示节点不接管 TF 或底盘控制。
    mesh = Node(
        package='hydra_visualizer', executable='hydra_visualizer_node',
        name='hydra_visualizer', output='screen',
        arguments=['--config-utilities-yaml',
                   '{graph: {type: GraphFromRos}, plugins: {mesh: {type: MeshPlugin, '
                   'use_color_adapter: false}}, glog_level: 1, glog_verbosity: 0}'],
        parameters=[{'use_sim_time': True}],
        remappings=[('/hydra_visualizer/dsg', '/hydra/backend/dsg')])
    paths = ExecuteProcess(
        cmd=['/usr/bin/python3', '-B', str(tracks), '--ros-args', '-p', 'use_sim_time:=true'],
        output='screen')
    viewer = Node(
        package='rviz2', executable='rviz2', name='ri_rviz', output='screen',
        arguments=['-d', str(ri / 'ri_mapping.rviz')],
        parameters=[{'use_sim_time': True}], on_exit=Shutdown())
    return LaunchDescription([mesh, paths, viewer])

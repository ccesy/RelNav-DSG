"""Launch the indoor site on its own with the installed Fortress executable."""
from launch import LaunchDescription
from pathlib import Path
import shlex
import os

from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def launch_site(context):
    world = Path(get_package_share_directory('indoor_site')) / 'worlds/indoor_site.sdf'
    args = shlex.split(LaunchConfiguration('gz_args').perform(context))
    resources = str(world.parent.parent / 'models') + os.pathsep + os.environ.get('IGN_GAZEBO_RESOURCE_PATH', '')
    return [ExecuteProcess(cmd=['ign', 'gazebo', *args, str(world)], output='screen',
                           additional_env={'IGN_GAZEBO_RESOURCE_PATH': resources,
                                           'GZ_SIM_RESOURCE_PATH': resources})]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('gz_args', default_value='-r',
                              description='Use -r -s for server only'),
        OpaqueFunction(function=launch_site),
    ])

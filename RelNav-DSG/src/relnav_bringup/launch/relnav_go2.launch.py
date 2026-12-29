"""ReLNav v2.1 Gazebo Go2 entry point. Use the common mode/task_mode topology."""
from relnav_bringup.runtime import description


def generate_launch_description():
    return description(sim=True)

"""将 RI 模型装入现有 Fortress 世界，全栈和独立运控共享同一个关节插件。"""
import hashlib
import math
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import yaml
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from build_model import build_model, put
from gazebo_check import POLICIES, ROOT, HERE
from sensors import add_sensors, sensor_urdf


def prepare(context, source, value, go2):
    backend=value('locomotion_backend')
    if backend not in POLICIES:
        raise ValueError('RI locomotion_backend must be sm50k or trot25k')
    if value('velocity_policy'):
        raise ValueError('RI uses locomotion_backend, not a Go2 velocity_policy')
    if tuple(int(value(k)) for k in ('camera_width','camera_height','camera_rate','imu_rate'))!=(848,480,30,500):
        raise ValueError('RI sensor calibration requires 848x480 at 30 Hz and 500 Hz IMU')
    path, digest=POLICIES[backend]
    plugin_path=HERE/'.build/libri_locomotion.so'
    if not plugin_path.exists() or not path.exists():
        raise FileNotFoundError('Build the RI simulator first with environments/run.sh build-ri')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('Unexpected RI policy digest')
    context._ri_files=tempfile.TemporaryDirectory(prefix='ri_stack_',dir=HERE/'.build')
    temp=Path(context._ri_files.name)
    # 在临时副本中添加机器人，原世界和其他平台的物理步长不受影响。
    tree=ET.parse(source)
    world=tree.find('world')
    world.find('physics/max_step_size').text='0.001'
    for uri in world.findall('include/uri'):
        if uri.text.startswith('../'):
            uri.text=(source.parent/uri.text).resolve(strict=True).as_uri()
    model=build_model(ROOT).find('model')
    model.find('pose').text=f"{float(value('x'))} {float(value('y'))} {0.24378+float(value('z'))} 0 0 {float(value('yaw'))}"
    # 同一支架角同时进入物理相机和 TF。地图包保存该外参，跨日复用时不得换角。
    pitch=math.radians(float(value('ri_camera_pitch_deg')))
    if not math.isfinite(pitch) or not 0 <= pitch <= math.pi/4:
        raise ValueError('Expected RI camera downward tilt between 0 and 45 degrees')
    add_sensors(model,pitch)
    if value('ri_display')=='chair':
        import os
        from ri_prop import add_chair
        add_chair(world,os.environ['RI_PROCTHOR_MODEL'])
    elif value('ri_display').lower()!='false':
        raise ValueError('Expected ri_display:=chair or false')
    if value('ri_actor').lower()=='true':
        from ri_actor import add_actor
        add_actor(world)
    plugin=model.find('plugin')
    plugin.set('filename',str(plugin_path))
    put(plugin,'policy_path',path)
    states=ET.SubElement(model,'plugin',filename='ignition-gazebo-joint-state-publisher-system',
                        name='ignition::gazebo::systems::JointStatePublisher')
    put(states,'topic','/ri/joint_states')
    for joint in model.findall("joint[@type='revolute']"):
        put(states,'joint_name',joint.attrib['name'])
    model.append(ET.fromstring("""<plugin filename="ignition-gazebo-odometry-publisher-system"
       name="ignition::gazebo::systems::OdometryPublisher"><odom_frame>odom</odom_frame>
       <robot_base_frame>base_link</robot_base_frame><dimensions>3</dimensions>
       <odom_topic>/ri/odom</odom_topic><tf_topic>/ri/tf</tf_topic>
       <odom_publish_frequency>30</odom_publish_frequency></plugin>"""))
    world.append(model)
    tree.write(temp/'world.sdf',encoding='utf-8')
    # 只复用相机接口，关节力矩由进程内控制器独占。真值隔离到 /simulation。
    config=go2/'config'
    interfaces=yaml.safe_load((config/'bridge.yaml').read_text())
    channels=[]
    for item in interfaces:
        topic=item['ros_topic_name']
        if topic.startswith('/go2/camera/'):
            channels.append(item)
        elif topic in ('/cmd_vel','/joint_states','/odom','/tf'):
            item['gz_topic_name']='/ri'+topic
            if topic in ('/odom','/tf'):
                item['ros_topic_name']='/simulation'+topic
            channels.append(item)
    (temp/'bridge.yaml').write_text(yaml.safe_dump(channels))
    actions=[
        Node(package='robot_state_publisher',executable='robot_state_publisher',output='screen',
             parameters=[{'robot_description':ParameterValue(sensor_urdf(pitch),value_type=str),
                          'use_sim_time':True}]),
        Node(package='ros_gz_bridge',executable='parameter_bridge',name='ri_bridge',output='screen',
             parameters=[{'config_file':str(temp/'bridge.yaml'),'use_sim_time':True}]),
        Node(package='ros_gz_bridge',executable='parameter_bridge',name='ri_points_bridge',output='screen',
             parameters=[{'config_file':str(config/'cloud_bridge.yaml'),'use_sim_time':True}],
             remappings=[('/go2/camera/depth/points','/go2_cloud_bridge/raw')]),
        Node(package='indoor_go2',executable='go2_cloud_frame',parameters=[{'use_sim_time':True}])
    ]
    return temp/'world.sdf',actions

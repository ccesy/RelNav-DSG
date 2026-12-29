#!/usr/bin/env python3
"""Generate the Fortress Go2 from vendored official Unitree URDF.

The 12 revolute coordinates are offsets from a standing reference. Original
hardware angles = reported joint position + standing_joint_offsets.json.
This preserves the full kinematic shape while spawning bent legs at q=0;
JointPositionController's initial_position only sets its target, not geometry.
"""
from pathlib import Path
import argparse, json, hashlib, math
import xml.etree.ElementTree as ET

X='http://www.ros.org/wiki/xacro'; ET.register_namespace('xacro',X)

def add(container,tag,text=None,**attrs):
 e=ET.SubElement(container,tag,attrs)
 if text is not None:e.text=str(text)
 return e

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);a=ap.parse_args();root=a.root
 robot=ET.parse(root/'assets/go2_upstream.urdf').getroot();robot.set('name','unitree_go2')
 # Published URDF uses a torso called base; standardize to base_link.
 for link in robot.findall('link'):
  if link.get('name')=='base':link.set('name','base_link')
  inertial=link.find('inertial')
  if inertial is not None and float(inertial.find('mass').get('value')) == 0:
   assert link.find('visual') is None and link.find('collision') is None
   link.remove(inertial)  # Source IMU frame is a frame, not a zero-mass body.
 for joint in robot.findall('joint'):
  for tag in ('parent','child'):
   if joint.find(tag).get('link')=='base':joint.find(tag).set('link','base_link')
  joint.attrib.pop('dont_collapse',None)
 for mesh in robot.findall('.//mesh'):
  mesh.set('filename','$(arg mesh_root)/'+Path(mesh.get('filename')).name)
 # COLLADA embeds source materials. URDF permits one material per visual.
 for visual in robot.findall('.//visual'):
  for mat in visual.findall('material'):visual.remove(mat)
 args=[('mesh_root','file://$(find indoor_go2)/meshes'),('camera_width','848'),('camera_height','480'),('camera_rate','30'),('imu_rate','500'),('standing_p_gain','180'),('standing_d_gain','5'),('locomotion','false'),('velocity_policy','$(find indoor_go2)/assets/go2_velocity.onnx'),('joint_damping','0.15')]
 for name,default in reversed(args):robot.insert(0,ET.Element('{'+X+'}arg',name=name,default=default))
 offsets={}
 for joint in robot.findall('joint'):
  if joint.get('type')!='revolute':continue
  name=joint.get('name');offset=.8 if 'thigh' in name else (-1.6 if 'calf' in name else 0.)
  origin=joint.find('origin');rpy=list(map(float,origin.get('rpy','0 0 0').split()))
  assert all(abs(v)<1e-10 for v in rpy),'unexpected source dynamic joint rotation'
  origin.set('rpy',f'0 {offset} 0')
  limit=joint.find('limit')
  for key in ('lower','upper'):limit.set(key,str(float(limit.get(key))-offset))
  add(joint,'dynamics',damping='$(arg joint_damping)',friction='0.0')
  offsets[name]=offset
  gaz=add(add(robot,'{'+X+'}unless',value='$(arg locomotion)'),'gazebo');plugin=add(gaz,'plugin',filename='ignition-gazebo-joint-position-controller-system',name='ignition::gazebo::systems::JointPositionController')
  for tag,val in [('joint_name',name),('topic','/go2/joints/'+name+'/cmd_pos'),('p_gain','$(arg standing_p_gain)'),('i_gain',0),('d_gain','$(arg standing_d_gain)'),('cmd_min',-float(limit.get('effort'))),('cmd_max',limit.get('effort')),('initial_position',0)]:add(plugin,tag,val)
 gaz=add(add(robot,'{'+X+'}if',value='$(arg locomotion)'),'gazebo')
 plugin=add(gaz,'plugin',filename='$(find indoor_go2)/../../lib/libgo2_locomotion.so',name='indoor_go2::VelocityPolicy')
 add(plugin,'policy_path','$(arg velocity_policy)')
 add(plugin,'command_timeout_s',0.5)
 for side in ('FL','FR','RL','RR'):
  gaz=add(robot,'gazebo',reference=side+'_foot');add(gaz,'mu1',1.0);add(gaz,'mu2',1.0)
 gaz=add(robot,'gazebo');plugin=add(gaz,'plugin',filename='ignition-gazebo-joint-state-publisher-system',name='ignition::gazebo::systems::JointStatePublisher');add(plugin,'topic','/go2/joint_states')
 for name in offsets:add(plugin,'joint_name',name)
 plugin=add(gaz,'plugin',filename='ignition-gazebo-odometry-publisher-system',name='ignition::gazebo::systems::OdometryPublisher')
 for tag,val in [('odom_frame','odom'),('robot_base_frame','base_link'),('dimensions',3),('odom_publish_frequency',30),('odom_topic','/go2/odom'),('tf_topic','/go2/tf')]:add(plugin,tag,val)
 # Front native camera reference x=.32715,z=.04297. Pitch the entire camera and IMU down by 15 degrees.
 add(robot,'{'+X+'}include',filename='$(arg camera_macro)')
 robot.insert(0,ET.Element('{'+X+'}arg',name='camera_macro',default='$(find indoor_go2)/urdf/d435i.xacro'))
 add(robot,'{'+X+'}d435i',parent='base_link',xyz='0.327 0 0.055',rpy='0 0.261799387799 0',width='$(arg camera_width)',height='$(arg camera_height)',rate='$(arg camera_rate)',imu_rate='$(arg imu_rate)')
 ET.indent(robot,space='  ');ET.ElementTree(robot).write(root/'urdf/go2.urdf.xacro',encoding='utf-8',xml_declaration=True)
 (root/'config/standing_joint_offsets.json').write_text(json.dumps(offsets,indent=2)+'\n')
 manifest={'upstream':'https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2_description','source_urdf':'assets/go2_upstream.urdf','source_sha256':hashlib.sha256((root/'assets/go2_upstream.urdf').read_bytes()).hexdigest(),'files':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'meshes').glob('*')},'modifications':['Rename torso base to base_link','Standing-reference joint coordinates: hardware q = reported q + standing_joint_offsets.json','Shift corresponding mechanical joint limits to standing reference','Preserve original meshes, masses and collisions; foot friction 1.0; standing joint damping 0.15, zero passive damping during learned PD control','Remove invalid zero-mass inertia on source IMU coordinate-only frame','Fortress standing PD or learned joint-torque velocity policy, odometry truth, joint state plugins','D435i functional model at front eyes x=.327,z=.055; not real firmware'],'standing_torso_height_m':2*.213*math.cos(.8)+.022,'limitation':'Velocity locomotion requires locomotion:=true; simulated contacts only, no physical Go2 validation.'}
 (root/'assets/provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
 contract={'package':'indoor_go2','xacro':'urdf/go2.urdf.xacro','spawn':'URDF via ros_gz_sim create -topic /robot_description','base_frame':'base_link','standing_torso_height_m':round(2*.213*math.cos(.8)+.022,5),'spawn_z_recommended':.34,'z_semantics':'Root launch should add standing_torso_height_m to requested ground clearance z','mesh_root_arg':'file://$(find indoor_go2)/meshes','camera_macro_arg':'$(find indoor_go2)/urdf/d435i.xacro','joint_coordinate':'reported joint q=0 at stand; original/hardware q = q + offset','offsets':offsets,'interfaces':{'joint_states':'/go2/joint_states','odom':'/go2/odom','tf':'/go2/tf','commands':'/go2/joints/<joint>/cmd_pos'},'walking':True,'walking_enable_arg':'locomotion:=true','velocity_command':'/cmd_vel','velocity_policy_provenance':'assets/velocity_policy_provenance.json'}
 (root/'MODEL_CONTRACT.json').write_text(json.dumps(contract,indent=2)+'\n');print(json.dumps(contract,indent=2))
if __name__=='__main__':main()

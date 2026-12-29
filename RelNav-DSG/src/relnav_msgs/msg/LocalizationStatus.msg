# header.stamp: latest propagated odometry timestamp (<= 0.5 s liveness).
std_msgs/Header header
# last_alignment_stamp: latest verified map alignment observation time (distance budget and odometry freshness checked separately).
builtin_interfaces/Time last_alignment_stamp
uint64 session_id
string map_version
string floor_id
bool valid
uint8 STATE_UNINITIALIZED = 0
uint8 STATE_AMBIGUOUS = 1
uint8 STATE_TRACKING = 2
uint8 STATE_LOST = 3
uint8 STATE_VIO_DEGRADED = 4
uint8 state
float32 joint_coverage
float32 xy_uncertainty_m
string reason
geometry_msgs/Transform t_map_odom
string submap_id

std_msgs/Header header                  # frame_id fixed to "map"
uint64 request_id
uint8 action_type
uint64[] place_node_ids
geometry_msgs/Point[] waypoints_map
float32[] clearance_radii_m
geometry_msgs/Pose final_goal_pose_map
float32 total_length_m
uint64 session_id
string map_version
string floor_id
uint64[] raw_place_node_ids
uint32[] waypoint_raw_indices
string submap_id
bool allow_stair_traversal
# One flag per waypoint, empty for legacy routes.
bool[] stair_segments

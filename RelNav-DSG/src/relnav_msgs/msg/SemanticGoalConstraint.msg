std_msgs/Header header                  # frame_id fixed to "map"

uint8 ACTION_GOTO_PLACE = 0
uint8 ACTION_EXPLORE_FRONTIER = 1
uint8 ACTION_STOP = 2
uint8 ACTION_CLARIFY = 3
uint8 ACTION_DISAMBIGUATE_ODOM = 4
uint8 ACTION_FOLLOW_TARGET = 5  # Dynamic references are expressed in odom.

uint8 action_type
uint64 request_id
uint64 target_place_id
uint64[] anchor_object_ids
geometry_msgs/Pose goal_pose_map
float32 required_clearance_m
string reason_summary
uint64 session_id
string map_version
string floor_id
string submap_id
bool allow_stair_traversal

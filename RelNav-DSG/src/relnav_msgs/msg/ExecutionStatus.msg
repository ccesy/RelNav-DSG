std_msgs/Header header
uint64 request_id

uint8 STATUS_IDLE = 0
uint8 STATUS_EXECUTING = 1
uint8 STATUS_SUBGOAL_REACHED = 2
uint8 STATUS_GOAL_REACHED = 3
uint8 STATUS_TOPO_BLOCKED = 4
uint8 STATUS_SYSTEM_FAULT = 5

uint8 status
uint64 current_nearest_place_id
string detail

uint8 STATUS_WAITING_SERVER = 6
uint8 STATUS_ACCEPTED = 7
uint8 STATUS_REJECTED = 8
uint8 STATUS_CANCELING = 9
uint8 STATUS_CANCELED = 10
uint8 STATUS_TIMEOUT = 11
uint8 STATUS_LOCALIZATION_LOST = 12
uint8 STATUS_TERRAIN_HAZARD = 13

uint64 session_id
string map_version
uint64 blocked_edge_from
uint64 blocked_edge_to
geometry_msgs/Point blocked_point_map

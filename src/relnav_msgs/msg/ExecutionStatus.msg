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

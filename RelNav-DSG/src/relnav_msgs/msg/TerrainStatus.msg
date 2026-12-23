std_msgs/Header header
uint8 TERRAIN_FLAT = 0
uint8 TERRAIN_RAMP = 1
uint8 TERRAIN_STAIR_UP = 2
uint8 TERRAIN_STAIR_DOWN = 3
uint8 TERRAIN_CLIFF_HAZARD = 4
uint8 terrain_mode
bool emergency_stop_cliff
float32 max_slope_deg
float32 nearest_hazard_dist_m
float32 stair_step_height_m
float32 stair_axis_yaw_rad

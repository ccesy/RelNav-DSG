std_msgs/Header header                  # frame_id 固定为 "odom"
uint64 session_id
uint8 STATE_STABLE = 0
uint8 STATE_OCCLUDED_PREDICTING = 1
uint8 STATE_LOST_HALT = 2               # 触发硬停机, 严禁继续跟进
uint8 tracking_state
float32 identity_confidence             # [0.0, 1.0] 外观模板余弦相似度门控得分
float32 est_target_range_m
float32 est_target_bearing_rad
geometry_msgs/Pose[] poses_odom         # 7 步 (0.7s, dt=0.1s) SE(2) 局部参考位姿

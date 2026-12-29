std_msgs/Header header                  # frame_id 固定为 "odom"
float32 resolution_m                    # 0.04 m
uint32 width_cells                      # 150 (覆盖 6.0 m × 6.0 m)
uint32 height_cells                     # 150
float32 origin_x_odom                   # 网格左下角在 odom 系的 X (m)
float32 origin_y_odom                   # 网格左下角在 odom 系的 Y (m)
float32 valid_forward_range_m           # 正前方连续有效地面支撑视距 (供强光动态限速)
bool emergency_stop_cliff               # 刹车距离内出现未授权断崖/塌陷

# 以下四个数组长度均为 width_cells * height_cells (行优先 y * width + x):
float32[] elevation_m                   # odom 系融合支撑面高度 (NaN 表示未观测)
float32[] cost                          # <0 未观测 | 0.0~0.8 连续可通行代价 | >=1.0 致命不可通行
float32[] gradient_yaw_rad              # odom 系主梯度方向角 (楼梯/陡坡爬升方向)
float32[] anisotropy                    # 0.0 各向同性(平地) ~ 1.0 强方向约束(楼梯只许沿梯度走)

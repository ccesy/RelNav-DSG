# Internal companion to pose_graph_raw. Same acquisition stamp, optical frame.
std_msgs/Header header
bool velocity_jump
# Minimum bidirectional surface overlap, in LOOPCLOSE edge order.
# Zero marks a stereo-only candidate that requires independent loop confirmation.
float64[] loop_overlaps

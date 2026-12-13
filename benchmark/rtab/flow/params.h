// F2M forces descriptor matching. F2F supports Lucas-Kanade optical flow.
const ParametersMap params{
    {"Odom/Strategy","1"}, {"Reg/Strategy","0"}, {"Vis/CorType","1"},
    {"Vis/FeatureType","8"}, {"GFTT/MinDistance","4"},
    {"Vis/MinInliers","10"}, {"Odom/KeyFrameThr","0.7"}
};

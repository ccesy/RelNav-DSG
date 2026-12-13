#include <rtabmap/core/Odometry.h>
#include <rtabmap/core/OdometryInfo.h>
#include <rtabmap/core/SensorData.h>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <cmath>

int main(int argc, char **argv) try {
    using namespace rtabmap;
    if (argc != 3) throw std::runtime_error("usage: odometry DATA_DIR OUTPUT_STEM");
    const std::string dir = std::string(argv[1]) + "/", stem = argv[2];
    std::ifstream frames(dir+"frames.txt"), rgb(dir+"rgb.bin", std::ios::binary),
                  depth(dir+"depth.bin", std::ios::binary);
    std::ofstream tum(stem+".tum"), status(stem+".status.csv");
    if (!frames || !rgb || !depth || !tum || !status) throw std::runtime_error("cannot open inputs or outputs");
    status << "timestamp,tracked,inliers,matches,process_ms\n" << std::fixed << std::setprecision(9);
    tum << std::fixed << std::setprecision(9);
    cv::setNumThreads(1);
    const cv::Size size(424,240);
    const Transform base_T_camera(0,0,1,0.343f, -1,0,0,0, 0,-1,0,0.055f);
    const CameraModel model(223.401386559564,223.401386559564,212,120,base_T_camera,0,size);
#ifdef RTAB_FLOW
#include "flow/params.h"
#else
    const ParametersMap params{{"Odom/Strategy","0"},{"Reg/Strategy","0"}};
#endif
    std::unique_ptr<Odometry> odom(Odometry::create(params));
    double t, prev=-1;
    int n=0, valid=0;
    while (frames >> t) {
        if (!std::isfinite(t) || t <= prev) throw std::runtime_error("invalid timestamp");
        prev=t;
        cv::Mat raw(size,CV_8UC3), bgr, d(size,CV_32FC1);
        if (!rgb.read(reinterpret_cast<char*>(raw.data),raw.total()*raw.elemSize()) ||
            !depth.read(reinterpret_cast<char*>(d.data),d.total()*d.elemSize()))
            throw std::runtime_error("short input");
        cv::cvtColor(raw,bgr,cv::COLOR_RGB2BGR);
        for (auto &v : cv::Mat_<float>(d)) if (!std::isfinite(v) || v<=0) v=0;
        SensorData data(bgr,d,model,++n,t);
        OdometryInfo info;
        auto start = std::chrono::steady_clock::now();
        Transform pose=odom->process(data,&info);
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        bool ok=!pose.isNull();
        status << t << ',' << ok << ',' << info.reg.inliers << ',' << info.reg.matches << ',' << ms << '\n';
        if (!ok) continue;
        auto q=pose.getQuaterniond().normalized();
        tum << t << ' ' << pose.x() << ' ' << pose.y() << ' ' << pose.z() << ' '
            << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';
        ++valid;
    }
    if (!n || !frames.eof() || rgb.peek()!=EOF || depth.peek()!=EOF || !tum.flush() || !status.flush())
        throw std::runtime_error("inconsistent input sizes or output failed");
    std::cout << dir << " tracked " << valid << "/" << n << '\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

#include <rtabmap/core/Odometry.h>
#include <rtabmap/core/OdometryEvent.h>
#include <rtabmap/core/OdometryInfo.h>
#include <rtabmap/core/Rtabmap.h>
#include <rtabmap/core/SensorData.h>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <cmath>
#include <vector>

static void writePose(std::ostream &out, double t, const rtabmap::Transform &pose) {
    auto q=pose.getQuaterniond().normalized();
    out << t << ' ' << pose.x() << ' ' << pose.y() << ' ' << pose.z() << ' '
        << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';
}

// Odometry is not deterministic across runs, so both trajectories must share its outputs.
// Replay the exact front-end events in order and report only the correction available at each frame.
static void mapSequence(const std::vector<rtabmap::OdometryEvent> &events, const std::string &stem,
                        const std::string &database) {
    using namespace rtabmap;
    std::ofstream tum(stem+".tum"), graph(stem+".graph.csv");
    if (!tum || !graph) throw std::runtime_error("cannot open mapping outputs");
    tum << std::fixed << std::setprecision(9);
    graph << "timestamp,mapped,map_id,node_id,nodes,links,loop_id,proximity_id,optimizer_iterations,correction_m\n"
          << std::fixed << std::setprecision(9);
    Rtabmap slam;
    slam.init(ParametersMap{{"RGBD/CreateOccupancyGrid","true"}});
    for (const auto &event : events) {
        const double t=event.data().stamp();
        graph << t;
        if (!slam.process(event.data(),event.pose(),event.covariance(),event.velocity())) {
            graph << ",0,,,,,,,,\n";
            continue;
        }
        const auto correction=slam.getMapCorrection();
        writePose(tum,t,correction*event.pose());
        const auto &stats=slam.getStatistics();
        graph << ",1," << stats.refImageMapId() << ',' << stats.refImageId()
              << ',' << stats.poses().size() << ',' << stats.constraints().size()
              << ',' << stats.loopClosureId() << ',' << stats.proximityDetectionId()
              << ',' << stats.data().at(Statistics::kLoopOptimization_iterations())
              << ',' << correction.getNorm() << '\n';
    }
    if (!tum.flush() || !graph.flush()) throw std::runtime_error("mapping output failed");
    slam.close(true,database);
}

int main(int argc, char **argv) try {
    using namespace rtabmap;
    if (argc != 3 && argc != 4) throw std::runtime_error("usage: odometry DATA_DIR OUTPUT_STEM [MAP.db]");
    const std::string dir = std::string(argv[1]) + "/", stem = argv[2];
    std::ifstream frames(dir+"frames.txt"), rgb(dir+"rgb.bin", std::ios::binary),
                  depth(dir+"depth.bin", std::ios::binary);
    const bool mapping=argc==4;
    std::ofstream tum(stem+(mapping ? ".odom.tum" : ".tum")), status(stem+".status.csv");
    std::vector<OdometryEvent> events;
    if (!frames || !rgb || !depth || !tum || !status) throw std::runtime_error("cannot open inputs or outputs");
    status << "timestamp,tracked,inliers,matches,process_ms\n" << std::fixed << std::setprecision(9);
    tum << std::fixed << std::setprecision(9);
    cv::setNumThreads(1);
    const cv::Size size(640,480);
    const Transform base_T_camera(0,0,1,0.343f, -1,0,0,0, 0,-1,0,0.055f);
    const CameraModel model(337.209640089908,337.209640089908,320,240,base_T_camera,0,size);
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
        writePose(tum,t,pose);
        if (mapping) events.emplace_back(data,pose,info.copyWithoutData());
        ++valid;
    }
    if (!n || !frames.eof() || rgb.peek()!=EOF || depth.peek()!=EOF || !tum.flush() || !status.flush())
        throw std::runtime_error("inconsistent input sizes or output failed");
    if (mapping) mapSequence(events,stem,argv[3]);
    std::cout << dir << " tracked " << valid << "/" << n << '\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

// Replay one RGB-D stream with recorded VIO. No reference trajectory is read here.
#include "dsg_reasoner_bridge/map_localizer.hpp"
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>

using namespace dsg_reasoner_bridge;
using Pose = Eigen::Isometry3d;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) try {
  if (argc != 2) throw std::invalid_argument("Expected vocabulary and stdin rows: map data odometry output");
  cv::setNumThreads(1);
  OrbVocabulary voc;
  voc.load(argv[1]);
  if (voc.empty()) throw std::runtime_error("Empty vocabulary");
  std::string map, data, odometry, output;
  uint64_t session = 0;
  while (std::cin >> map >> data >> odometry >> output) {
    MapLocalizer loc(load_map_package_dir(map));
    loc.reset_session(++session);
    const auto& c = loc.map_package().calibration;
    const auto orb = cv::ORB::create(c.num_orb_features);
    std::map<int64_t, Pose> poses;
    std::ifstream trajectory(odometry), times(data + "/frames.txt");
    std::ifstream rgb(data + "/rgb.bin", std::ios::binary);
    std::ifstream depth(data + "/depth.bin", std::ios::binary);
    double t, x, y, z, qx, qy, qz, qw;
    while (trajectory >> t >> x >> y >> z >> qx >> qy >> qz >> qw) {
      poses[std::llround(t * 1e9)] = Eigen::Translation3d(x,y,z) * Eigen::Quaterniond(qw,qx,qy,qz).normalized();
    }
    std::ofstream out(output);
    out << std::setprecision(12) << "stamp_ns,state,valid,x,y,yaw,latency_ms\n";
    int64_t last = 0, index = -1;
    cv::Mat img(c.height,c.width,CV_8UC3), d(c.height,c.width,CV_32F), gray;
    while (times >> t) {
      ++index;
      const auto stamp = std::llround(t * 1e9);
      if (!poses.count(stamp) || (last && stamp - last < 250000000)) continue;
      for (auto [stream, mat] : {std::make_pair(&rgb, img), std::make_pair(&depth, d)}) {
        const auto bytes = mat.total() * mat.elemSize();
        stream->seekg(index * bytes);
        if (!stream->read(reinterpret_cast<char*>(mat.data), bytes)) throw std::runtime_error("Short input");
      }
      const auto start = Clock::now();
      LocalizerQueryFrame f;
      f.stamp_ns = stamp;
      f.session_id = session;
      f.T_odom_base = poses.at(stamp);
      f.depth_full_or_lowres_m = d.clone();
      if (last) {
        for (auto it = poses.upper_bound(last); it->first < stamp; ++it)
          f.intermediate_odom_positions.push_back(it->second.translation());
      }
      last = stamp;
      cv::cvtColor(img, gray, cv::COLOR_RGB2GRAY);
      orb->detectAndCompute(gray, cv::noArray(), f.keypoints, f.orb_descriptors);
      std::vector<cv::Mat> features;
      for (int i = 0; i < f.orb_descriptors.rows; ++i) features.push_back(f.orb_descriptors.row(i));
      voc.transform(features, f.bow_words);
      f.global_descriptor = spatial_gradient_descriptor(img);
      const auto r = loc.observe(f);
      const auto p = r.T_map_odom * f.T_odom_base;
      const double ms = std::chrono::duration<double,std::milli>(Clock::now() - start).count();
      out << stamp << ',' << int(r.state) << ',' << (r.publish_alignment && r.valid) << ','
          << p.translation().x() << ',' << p.translation().y() << ','
          << std::atan2(p.linear()(1,0), p.linear()(0,0)) << ',' << ms << '\n';
    }
    if (!last || !out) throw std::runtime_error("Missing samples or replay output");
  }
} catch (const std::exception& ex) {
  std::cerr << ex.what() << '\n';
  return 1;
}

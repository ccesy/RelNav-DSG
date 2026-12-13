// Convert the original ORB-SLAM text vocabulary on stdin to a DBoW2 .yml.gz file.
// Build from the project root after dbow2 is installed:
// g++ -O2 -std=c++17 tools/convert_orbvoc.cpp -Iinstall/dbow2/include -I/usr/include/opencv4 -Linstall/dbow2/lib -Wl,-rpath,$PWD/install/dbow2/lib -lDBoW2 /usr/lib/x86_64-linux-gnu/libopencv_core.so -o .runtime/voc_convert
// tar -xOzf ORBvoc.txt.tar.gz ORBvoc.txt | .runtime/voc_convert .runtime/voc.yml.gz
#include <DBoW2/DBoW2.h>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) try {
  if (argc != 2 || std::filesystem::exists(argv[1]))
    throw std::runtime_error("Provide a new output .yml.gz path");
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  int k, depth, scoring, weighting;
  if (!(std::cin >> k >> depth >> scoring >> weighting) || k != 10 || depth != 6 ||
      scoring != DBoW2::L1_NORM || weighting != DBoW2::TF_IDF)
    throw std::runtime_error("Expected the original 10x6 ORBvoc L1 TF-IDF header");

  cv::FileStorage out(argv[1], cv::FileStorage::WRITE);
  if (!out.isOpened()) throw std::runtime_error("Cannot write vocabulary");
  out << "vocabulary" << "{" << "k" << k << "L" << depth
      << "scoringType" << scoring << "weightingType" << weighting << "nodes" << "[";
  std::vector<int> leaves;
  std::vector<bool> is_leaf{false};
  std::string line;
  cv::Mat descriptor(1, 32, CV_8UC1);
  std::getline(std::cin, line);
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::istringstream row(line);
    int parent, leaf;
    const int id = static_cast<int>(is_leaf.size());
    if (!(row >> parent >> leaf) || parent < 0 || parent >= id || is_leaf[parent] ||
        (leaf != 0 && leaf != 1))
      throw std::runtime_error("Invalid tree at node " + std::to_string(id));
    for (int i = 0; i < 32; ++i) {
      int byte;
      if (!(row >> byte) || byte < 0 || byte > 255)
        throw std::runtime_error("Invalid ORB descriptor at node " + std::to_string(id));
      descriptor.at<unsigned char>(0, i) = static_cast<unsigned char>(byte);
    }
    double weight;
    std::string extra;
    if (!(row >> weight) || !std::isfinite(weight) || row >> extra)
      throw std::runtime_error("Invalid weight at node " + std::to_string(id));
    out << "{:" << "nodeId" << id << "parentId" << parent << "weight" << weight
        << "descriptor" << DBoW2::FORB::toString(descriptor) << "}";
    if (leaf) leaves.push_back(id);
    is_leaf.push_back(leaf);
  }
  if (std::cin.bad() || leaves.empty()) throw std::runtime_error("Input read failed");
  out << "]" << "words" << "[";
  for (size_t i = 0; i < leaves.size(); ++i)
    out << "{:" << "wordId" << static_cast<int>(i) << "nodeId" << leaves[i] << "}";
  out << "]" << "}";
  out.release();

  OrbVocabulary voc;
  voc.load(argv[1]);
  if (voc.size() != leaves.size() || voc.getScoringType() != DBoW2::L1_NORM)
    throw std::runtime_error("DBoW2 load verification failed");
  DBoW2::BowVector bow;
  voc.transform(std::vector<cv::Mat>{voc.getWord(0), voc.getWord(voc.size() - 1)}, bow);
  if (bow.empty() || std::abs(voc.score(bow, bow) - 1.) > 1e-6)
    throw std::runtime_error("DBoW2 transform verification failed");
  std::cout << "Verified " << voc << std::endl;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}

#include "dsg_reasoner_bridge/keyframe_store.hpp"
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <system_error>
#include <fstream>
#include <nlohmann/json.hpp>
#include <fcntl.h>
#include <unistd.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace dsg_reasoner_bridge {
namespace {
constexpr uint16_t kFarFreeSpaceSentinel = 12000;  // 6.0 m: open ray >= 5.5 m max range
std::shared_ptr<CompressedKeyframe> compress(int64_t stamp_ns, const Eigen::Isometry3d& odom_T_base,
                           const cv::Mat& rgb, const cv::Mat& depth_m, const cv::Mat& labels,
                           bool skip_tsdf) {
  auto frame = std::make_shared<CompressedKeyframe>();
  frame->stamp_ns = stamp_ns;
  frame->skip_tsdf = skip_tsdf;
  frame->odom_T_base = odom_T_base;
  cv::Mat bgr;
  cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
  cv::Mat quantized(depth_m.rows, depth_m.cols, CV_16UC1);
  size_t far = 0;
  for (int r = 0; r < depth_m.rows; ++r) {
    const float* src = depth_m.ptr<float>(r);
    uint16_t* dst = quantized.ptr<uint16_t>(r);
    for (int c = 0; c < depth_m.cols; ++c) {
      const float z = src[c];
      if (std::isnan(z) || z <= 0.25f) {
        dst[c] = 0;
      } else if (std::isinf(z) || z >= 5.5f) {
        dst[c] = kFarFreeSpaceSentinel;
        if (far % 8 == 0) frame->far_finite.push_back(0);
        if (std::isfinite(z)) {
          frame->far_finite.back() |= 1u << (far % 8);
          frame->far_depth_m.push_back(z);
        }
        ++far;
      } else {
        dst[c] = static_cast<uint16_t>(std::lround(z * 2000.0f));
      }
    }
  }
  if (!cv::imencode(".jpg", bgr, frame->rgb_jpeg, {cv::IMWRITE_JPEG_QUALITY, 90}) ||
      !cv::imencode(".png", quantized, frame->depth_png) ||
      !cv::imencode(".png", labels, frame->label_png)) {
    throw std::runtime_error("Keyframe compression failed");
  }
  return frame;
}
}  // namespace

void KeyframeStore::insertMappingFrame(int64_t stamp_ns, const Eigen::Isometry3d& odom_T_base,
                                       const cv::Mat& rgb, const cv::Mat& depth_m, const cv::Mat& labels) {
  pending_.push_back(compress(stamp_ns, odom_T_base, rgb, depth_m, labels, false));
}

void KeyframeStore::insert(int64_t stamp_ns, const Eigen::Isometry3d& odom_T_base,
                           const cv::Mat& rgb, const cv::Mat& depth_m, const cv::Mat& labels,
                           bool skip_tsdf) {
  auto frame = compress(stamp_ns, odom_T_base, rgb, depth_m, labels, skip_tsdf);
  // Never interpolate through a velocity discontinuity or beyond the last PGO pose.
  if (!frames_.empty() && !skip_tsdf && !frames_.back()->skip_tsdf) {
    frame->mapping_before = std::move(pending_);
  }
  pending_.clear();
  // Leave the newest group open for its asynchronous semantic observation.
  seal_latest();
  frames_.push_back(std::move(frame));
}

void KeyframeStore::attachLabels(int64_t stamp_ns, const cv::Mat& labels) {
  if (frames_.empty() || frames_.back()->stamp_ns != stamp_ns ||
      !frames_.back()->archive.empty()) return;
  auto updated = std::make_shared<CompressedKeyframe>(*frames_.back());
  if (!cv::imencode(".png", labels, updated->label_png)) {
    throw std::runtime_error("Cannot encode keyframe labels");
  }
  frames_.back() = std::move(updated);
}

void KeyframeStore::seal_latest() {
  finish_writer();
  if (archive_.empty() || frames_.empty() || !frames_.back()->archive.empty()) return;
  writing_index_ = frames_.size() - 1;
  const auto path = archive_ / (std::to_string(writing_index_) + ".cbor");
  writer_ = std::async(std::launch::async, [frame = frames_.back(), path] { frame->write(path); });
}

cv::Mat CompressedKeyframe::depth_m() const {
  if (!archive.empty()) return read(archive)->depth_m();
  cv::Mat depth;
  const auto quantized = cv::imdecode(depth_png, cv::IMREAD_UNCHANGED);
  if (quantized.type() != CV_16UC1) throw std::runtime_error("Invalid depth PNG");
  quantized.convertTo(depth, CV_32F, 0.0005);
  return depth;
}

void CompressedKeyframe::decode(cv::Mat& rgb, cv::Mat& depth, cv::Mat& labels) const {
  if (!archive.empty()) return read(archive)->decode(rgb, depth, labels);
  cv::cvtColor(cv::imdecode(rgb_jpeg, cv::IMREAD_COLOR), rgb, cv::COLOR_BGR2RGB);
  depth = depth_m();
  // Only the mapping path needs the original free-space rays. Leave loop verification unchanged.
  size_t far = 0, finite = 0;
  for (auto& z : cv::Mat_<float>(depth)) {
    if (std::lround(z * 2000.0f) != kFarFreeSpaceSentinel) continue;
    z = (far_finite.at(far / 8) & (1u << (far % 8))) ? far_depth_m.at(finite++)
                                                      : std::numeric_limits<float>::infinity();
    ++far;
  }
  if (finite != far_depth_m.size() || (far + 7) / 8 != far_finite.size()) {
    throw std::runtime_error("Far depth bitmap mismatch");
  }
  labels = cv::imdecode(label_png, cv::IMREAD_UNCHANGED);
  if (labels.type() != CV_16UC1 || labels.size() != depth.size() || rgb.size() != depth.size()) {
    throw std::runtime_error("Invalid registered keyframe images");
  }
}

namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;

// CBOR v1: row-major 3x4 transform, LSB-first bitmap, finite IEEE-754 values in little endian.
Json encode_frame(const CompressedKeyframe& frame) {
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
  std::array<double, 12> pose;
  for (int i = 0; i < 12; ++i) pose[i] = frame.odom_T_base.matrix()(i / 4, i % 4);
  std::vector<uchar> finite;
  finite.reserve(frame.far_depth_m.size() * 4);
  for (float z : frame.far_depth_m) {
    uint32_t bits;
    std::memcpy(&bits, &z, sizeof(bits));
    for (int shift = 0; shift < 32; shift += 8) finite.push_back(bits >> shift);
  }
  return {{"stamp_ns", frame.stamp_ns}, {"skip_tsdf", frame.skip_tsdf}, {"odom_T_base", pose},
          {"rgb_jpeg", Json::binary(frame.rgb_jpeg)}, {"depth_png", Json::binary(frame.depth_png)},
          {"label_png", Json::binary(frame.label_png)}, {"far_finite", Json::binary(frame.far_finite)},
          {"far_f32le", Json::binary(std::move(finite))}};
}

std::shared_ptr<CompressedKeyframe> decode_frame(const Json& record) {
  auto frame = std::make_shared<CompressedKeyframe>();
  record.at("stamp_ns").get_to(frame->stamp_ns);
  record.at("skip_tsdf").get_to(frame->skip_tsdf);
  const auto pose = record.at("odom_T_base").get<std::array<double, 12>>();
  frame->odom_T_base.setIdentity();
  for (int i = 0; i < 12; ++i) frame->odom_T_base.matrix()(i / 4, i % 4) = pose[i];
  frame->rgb_jpeg = record.at("rgb_jpeg").get_binary();
  frame->depth_png = record.at("depth_png").get_binary();
  frame->label_png = record.at("label_png").get_binary();
  frame->far_finite = record.at("far_finite").get_binary();
  const auto& finite = record.at("far_f32le").get_binary();
  if (finite.size() % 4) throw std::runtime_error("Truncated far depth");
  frame->far_depth_m.resize(finite.size() / 4);
  size_t index = 0;
  for (float& z : frame->far_depth_m) {
    uint32_t bits = 0;
    for (int shift = 0; shift < 32; shift += 8) bits |= uint32_t(finite[index++]) << shift;
    std::memcpy(&z, &bits, sizeof(z));
  }
  return frame;
}

void sync_path(const fs::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::system_error(errno, std::generic_category(), path.string());
  const int error = ::fsync(fd) == 0 ? 0 : errno;
  ::close(fd);
  if (error) throw std::system_error(error, std::generic_category(), path.string());
}
}  // namespace

void CompressedKeyframe::write(const fs::path& path) const {
  if (!archive.empty()) return read(archive)->write(path);
  Json group = {{"version", 1}, {"keyframe", encode_frame(*this)}, {"mapping_before", Json::array()}};
  for (const auto& frame : mapping_before) group["mapping_before"].push_back(encode_frame(*frame));
  const fs::path partial = path.string() + ".partial";
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(partial, std::ios::binary);
  Json::to_cbor(group, out);
  out.close();
  sync_path(partial);
  // Publish without replacing any group still referenced by a previous snapshot.
  fs::create_hard_link(partial, path);
  fs::remove(partial);
  sync_path(path.has_parent_path() ? path.parent_path() : fs::path("."));
}

std::shared_ptr<CompressedKeyframe> CompressedKeyframe::read(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Cannot read keyframe group " + path.string());
  const auto group = Json::from_cbor(in);
  if (group.at("version") != 1) throw std::runtime_error("Unknown keyframe group version");
  auto frame = decode_frame(group.at("keyframe"));
  for (const auto& item : group.at("mapping_before")) frame->mapping_before.push_back(decode_frame(item));
  return frame;
}

void KeyframeStore::set_archive(const fs::path& path) {
  flush();
  if (!path.empty()) fs::create_directories(path);
  archive_ = path;
}

void KeyframeStore::flush() {
  seal_latest();
  finish_writer();
}

void KeyframeStore::finish_writer() {
  if (!writer_.valid()) return;
  writer_.get();
  const auto& frame = *frames_[writing_index_];
  auto index = std::make_shared<CompressedKeyframe>();
  index->stamp_ns = frame.stamp_ns;
  index->skip_tsdf = frame.skip_tsdf;
  index->odom_T_base = frame.odom_T_base;
  index->archive = archive_ / (std::to_string(writing_index_) + ".cbor");
  frames_[writing_index_] = std::move(index);
}
}  // namespace dsg_reasoner_bridge

#include "dsg_reasoner_bridge/map_package.hpp"
#include "places_coverage.hpp"
#include "submap_manager.hpp"
#include <topo_planner_exec/places_astar.hpp>

#include <fcntl.h>
#include <unistd.h>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <spark_dsg/node_attributes.h>
#include <spark_dsg/serialization/graph_binary_serialization.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <unordered_map>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace dsg_reasoner_bridge {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

constexpr int kFormatVersion = 1;
constexpr uint16_t kFarDepthSentinel = 12000;  // 6.0 m open ray sentinel

constexpr std::array<uint32_t, 64> kSha256K = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

void sync_path(const fs::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::system_error(errno, std::generic_category(), path.string());
  const int err = ::fsync(fd) == 0 ? 0 : errno;
  ::close(fd);
  if (err) throw std::system_error(err, std::generic_category(), path.string());
}

void write_bytes_synced(const fs::path& path, const void* ptr, size_t size) {
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(path, std::ios::binary | std::ios::trunc);
  if (size > 0) out.write(static_cast<const char*>(ptr), static_cast<std::streamsize>(size));
  out.close();
  sync_path(path);
}

std::vector<uint8_t> read_all_bytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("Missing or unreadable map package file: " + path.string());
  const auto end = in.tellg();
  if (end < 0) throw std::runtime_error("Cannot determine file size: " + path.string());
  std::vector<uint8_t> buf(static_cast<size_t>(end));
  in.seekg(0);
  if (!buf.empty() && !in.read(reinterpret_cast<char*>(buf.data()), end)) {
    throw std::runtime_error("Truncated read on map package file: " + path.string());
  }
  return buf;
}

std::array<double, 12> encode_isometry(const Eigen::Isometry3d& T) {
  std::array<double, 12> out{};
  for (int i = 0; i < 12; ++i) out[i] = T.matrix()(i / 4, i % 4);
  return out;
}

Eigen::Isometry3d decode_isometry(const std::array<double, 12>& arr) {
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  for (int i = 0; i < 12; ++i) {
    if (!std::isfinite(arr[i])) throw std::runtime_error("Non-finite transform element in map package");
    T.matrix()(i / 4, i % 4) = arr[i];
  }
  return T;
}

std::vector<uint8_t> pack_f32le(const float* values, size_t count) {
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
  std::vector<uint8_t> out;
  out.reserve(count * 4);
  for (size_t i = 0; i < count; ++i) {
    uint32_t bits = 0;
    std::memcpy(&bits, &values[i], sizeof(bits));
    for (int shift = 0; shift < 32; shift += 8) {
      out.push_back(static_cast<uint8_t>((bits >> shift) & 0xFFu));
    }
  }
  return out;
}

std::vector<float> unpack_f32le(const std::vector<uint8_t>& bytes) {
  if (bytes.size() % 4 != 0) throw std::runtime_error("Corrupted f32le byte array length");
  std::vector<float> out(bytes.size() / 4);
  for (size_t i = 0; i < out.size(); ++i) {
    uint32_t bits = 0;
    for (int b = 0; b < 4; ++b) bits |= static_cast<uint32_t>(bytes[4 * i + b]) << (8 * b);
    std::memcpy(&out[i], &bits, sizeof(float));
  }
  return out;
}

std::vector<uint8_t> encode_lowres_depth_png(const cv::Mat& depth_m, int width) {
  if (depth_m.empty()) return {};
  cv::Mat resized;
  if (depth_m.cols == width && depth_m.rows == 120 && depth_m.type() == CV_32FC1) {
    resized = depth_m;
  } else {
    cv::Mat float_depth;
    if (depth_m.type() == CV_32FC1) float_depth = depth_m;
    else depth_m.convertTo(float_depth, CV_32FC1);
    cv::resize(float_depth, resized, cv::Size(width, 120), 0, 0, cv::INTER_NEAREST);
  }
  cv::Mat quantized(120, width, CV_16UC1);
  for (int r = 0; r < 120; ++r) {
    const float* src = resized.ptr<float>(r);
    uint16_t* dst = quantized.ptr<uint16_t>(r);
    for (int c = 0; c < width; ++c) {
      const float z = src[c];
      if (std::isnan(z) || z <= 0.25f) dst[c] = 0;
      else if (std::isinf(z) || z >= 5.5f) dst[c] = kFarDepthSentinel;
      else dst[c] = static_cast<uint16_t>(std::lround(z * 2000.0f));
    }
  }
  std::vector<uint8_t> png;
  if (!cv::imencode(".png", quantized, png)) {
    throw std::runtime_error("Failed to PNG-encode lowres localization depth");
  }
  return png;
}

cv::Mat decode_lowres_depth_png(const std::vector<uint8_t>& png) {
  if (png.empty()) return {};
  const cv::Mat quantized = cv::imdecode(png, cv::IMREAD_UNCHANGED);
  if (quantized.type() != CV_16UC1 || quantized.rows != 120 || (quantized.cols != 160 && quantized.cols != 212)) {
    throw std::runtime_error("Invalid 160x120 or 212x120 localization depth PNG in map package");
  }
  cv::Mat out;
  quantized.convertTo(out, CV_32FC1, 0.0005);
  return out;
}

void validate_package_invariants(const MapPackageData& data, double robot_radius_m) {
  if (data.map_version.empty() || data.floor_id.empty()) {
    throw std::invalid_argument("MapPackage requires non-empty map_version and floor_id");
  }
  if (!data.dsg || !data.dsg->hasLayer(spark_dsg::DsgLayers::PLACES)) {
    throw std::invalid_argument("MapPackage DSG must contain PLACES layer");
  }
  const auto& places = data.dsg->getLayer(spark_dsg::DsgLayers::PLACES);
  for (const auto& cp : data.checkpoints) {
    if (cp.checkpoint_id.empty()) throw std::invalid_argument("Empty checkpoint_id");
    const Eigen::Vector3d p = cp.T_map_goal.translation();
    for (const auto& zone : data.forbidden_zones) {
      if ((p - zone.center_map_m).norm() <= zone.radius_m + robot_radius_m) {
        throw std::invalid_argument("Checkpoint " + cp.checkpoint_id + " violates forbidden zone");
      }
    }
    bool covered = false;
    for (const auto& [nid, nptr] : places.nodes()) {
      (void)nid;
      if (!nptr) continue;
      const auto* attrs = nptr->tryAttributes<spark_dsg::PlaceNodeAttributes>();
      if (!attrs || attrs->distance <= robot_radius_m) continue;
      if ((nptr->attributes().position - p).head<2>().norm() + robot_radius_m <= attrs->distance + 0.5) {
        covered = true;
        break;
      }
    }
    if (!covered) {
      throw std::invalid_argument("Checkpoint " + cp.checkpoint_id + " has no traversable Place");
    }
  }
  // 重融表允许包含未进入视觉索引的帧。反过来，每条视觉记录都必须能按 ID 找到同一曝光，
  // 并且时间戳和地图位姿一致，避免替换后把新图像与旧相机位姿组合使用。
  std::unordered_map<uint64_t, const FusionFrame*> fusion;
  for (const auto& frame : data.fusion_order) {
    if (!frame.T_map_base.matrix().allFinite() || !fusion.emplace(frame.keyframe_id, &frame).second) {
      throw std::invalid_argument("Invalid or duplicate fusion record");
    }
  }
  std::set<uint64_t> seen_ids;
  for (const auto& kf : data.keyframes) {
    if (!fusion.empty()) {
      const auto it = fusion.find(kf.keyframe_id);
      if (it == fusion.end() || it->second->stamp_ns != kf.stamp_ns ||
          !it->second->T_map_base.isApprox(kf.T_map_base)) {
        throw std::invalid_argument("Visual record does not match its fusion frame");
      }
    }
    if (!seen_ids.insert(kf.keyframe_id).second) {
      throw std::invalid_argument("Duplicate keyframe_id in MapPackage visual index");
    }
    if (!kf.orb_descriptors.empty() &&
        (kf.orb_descriptors.type() != CV_8UC1 || kf.orb_descriptors.cols != 32) &&
        (kf.orb_descriptors.type() != CV_32FC1 || kf.orb_descriptors.cols != 257)) {
      throw std::invalid_argument("Expected ORB or PLNet descriptors");
    }
    if (static_cast<size_t>(kf.orb_descriptors.rows) != kf.camera_points.size()) {
      throw std::invalid_argument("ORB descriptor row count does not match camera_points size");
    }
  }
}

}  // namespace

std::string sha256_hex(const void* data, size_t size) {
  std::array<uint32_t, 8> h = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                               0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  const auto* bytes = static_cast<const uint8_t*>(data);
  const uint64_t bit_len = static_cast<uint64_t>(size) * 8ULL;
  const size_t padded_len = ((size + 9 + 63) / 64) * 64;
  std::vector<uint8_t> msg(padded_len, 0);
  if (size > 0) std::memcpy(msg.data(), bytes, size);
  msg[size] = 0x80u;
  for (int i = 0; i < 8; ++i) {
    msg[padded_len - 1 - i] = static_cast<uint8_t>((bit_len >> (8 * i)) & 0xFFu);
  }
  for (size_t offset = 0; offset < padded_len; offset += 64) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      const size_t j = offset + 4 * i;
      w[i] = (uint32_t(msg[j]) << 24) | (uint32_t(msg[j + 1]) << 16) |
             (uint32_t(msg[j + 2]) << 8) | uint32_t(msg[j + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t temp1 = hh + S1 + ch + kSha256K[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t temp2 = S0 + maj;
      hh = g; g = f; f = e; e = d + temp1;
      d = c; c = b; b = a; a = temp1 + temp2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (uint32_t v : h) oss << std::setw(8) << v;
  return oss.str();
}

fs::path stage_map_package(const fs::path& root_dir, const MapPackageData& data,
                           double robot_radius_m, const KeyframeStore::Snapshot& archive,
                           const AtlasFiles& atlas) {
  validate_package_invariants(data, robot_radius_m);
  const auto coverage = detail::places_coverage(data, robot_radius_m);
  detail::require_connected_places(coverage);
  if (fs::path(data.map_version).has_parent_path() || data.map_version == "." || data.map_version == "..") {
    throw std::invalid_argument("Expected a map version, not a path");
  }
  const fs::path versions_dir = root_dir / "versions";
  fs::create_directories(versions_dir);
  const fs::path final_dir = versions_dir / data.map_version;
  if (fs::exists(final_dir)) {
    throw std::runtime_error("Map version directory already exists (immutable): " + final_dir.string());
  }
  const fs::path staging_dir =
      versions_dir / (".staging_" + data.map_version + "_" + std::to_string(::getpid()));
  fs::remove_all(staging_dir);
  fs::create_directories(staging_dir);

  try {
    const auto summary = coverage.dump(2);
    write_bytes_synced(staging_dir / "places_summary.json", summary.data(), summary.size());
    if (!archive.empty()) {
      // archive[i] 与重融顺序一一对应。视觉索引可能已去重或替换，用它的第 i 项命名文件会写错归档 ID。
      // 仅对缺少独立顺序表的旧格式，沿用视觉索引的长度和次序。
      const bool separate = !data.fusion_order.empty();
      if (archive.size() != (separate ? data.fusion_order.size() : data.keyframes.size())) {
        throw std::invalid_argument("Archive size mismatch");
      }
      const auto directory = staging_dir / "keyframes";
      fs::create_directory(directory);
      for (size_t i = 0; i < archive.size(); ++i) {
        const auto id = separate ? data.fusion_order[i].keyframe_id : data.keyframes[i].keyframe_id;
        const auto stamp = separate ? data.fusion_order[i].stamp_ns : data.keyframes[i].stamp_ns;
        if (archive[i]->stamp_ns != stamp) {
          throw std::invalid_argument("Archive timestamp mismatch");
        }
        archive[i]->write(directory / (std::to_string(id) + ".cbor"));
      }
    }
    // 1. Serialize DSG with full mesh.
    std::vector<uint8_t> dsg_bytes;
    spark_dsg::io::binary::writeGraph(*data.dsg, dsg_bytes, true);
    write_bytes_synced(staging_dir / "dsg_with_mesh.bin", dsg_bytes.data(), dsg_bytes.size());

    // 2. Serialize navigation metadata (checkpoints, forbidden zones, ambiguous corridors).
    Json nav = {{"map_version", data.map_version}, {"floor_id", data.floor_id},
                {"checkpoints", Json::array()}, {"forbidden_zones", Json::array()},
                {"ambiguous_corridors", Json::array()}};
    for (const auto& cp : data.checkpoints) {
      nav["checkpoints"].push_back({{"checkpoint_id", cp.checkpoint_id},
                                    {"T_map_goal", encode_isometry(cp.T_map_goal)},
                                    {"dwell_s", cp.dwell_s},
                                    {"require_photo", cp.require_photo}});
    }
    auto encode_zones = [](const std::vector<SpatialZoneSpec>& zones) {
      Json arr = Json::array();
      for (const auto& z : zones) {
        arr.push_back({{"center_map_m", {z.center_map_m.x(), z.center_map_m.y(), z.center_map_m.z()}},
                       {"radius_m", z.radius_m}, {"label", z.label}});
      }
      return arr;
    };
    nav["forbidden_zones"] = encode_zones(data.forbidden_zones);
    nav["ambiguous_corridors"] = encode_zones(data.ambiguous_corridors);
    const std::string nav_str = nav.dump(2);
    write_bytes_synced(staging_dir / "navigation_meta.json", nav_str.data(), nav_str.size());

    // 3. Serialize visual_index.cbor with explicit endianness and raw ORB bytes.
    Json vindex = {{"format_version", kFormatVersion},
                   {"map_version", data.map_version},
                   {"floor_id", data.floor_id},
                   {"keyframes", Json::array()}};
    for (const auto& kf : data.keyframes) {
      std::vector<uint8_t> orb_bytes;
      if (!kf.orb_descriptors.empty()) {
        const cv::Mat contig = kf.orb_descriptors.isContinuous()
                                   ? kf.orb_descriptors
                                   : kf.orb_descriptors.clone();
        if (contig.type() == CV_32F) orb_bytes = pack_f32le(contig.ptr<float>(), contig.total());
        else orb_bytes.assign(contig.data, contig.data + contig.total());
      }
      std::vector<float> flat_pts;
      flat_pts.reserve(kf.camera_points.size() * 3);
      for (const auto& pt : kf.camera_points) {
        flat_pts.push_back(pt.x);
        flat_pts.push_back(pt.y);
        flat_pts.push_back(pt.z);
      }
      Json bow_ids = Json::array(), bow_weights = Json::array();
      for (const auto& [wid, w] : kf.bow_words) {
        bow_ids.push_back(static_cast<uint32_t>(wid));
        bow_weights.push_back(static_cast<double>(w));
      }
      const auto pts_le = pack_f32le(flat_pts.data(), flat_pts.size());
      const auto gdesc_le = pack_f32le(kf.global_descriptor.data(), kf.global_descriptor.size());
      const auto depth_png = encode_lowres_depth_png(kf.depth_lowres_m, data.calibration.width == 848 ? 212 : 160);
      vindex["keyframes"].push_back({
          {"keyframe_id", kf.keyframe_id},
          {"stamp_ns", kf.stamp_ns},
          {"T_map_base", encode_isometry(kf.T_map_base)},
          {"local_type", kf.orb_descriptors.type() == CV_32F ? "plnet_f32le" : "orb"},
          {"orb_rows", kf.orb_descriptors.rows},
          {"orb_bytes", Json::binary(std::move(orb_bytes))},
          {"camera_points_f32le", Json::binary(pts_le)},
          {"bow_word_ids", std::move(bow_ids)},
          {"bow_word_weights", std::move(bow_weights)},
          {"global_desc_f32le", Json::binary(gdesc_le)},
          {data.calibration.width == 848 ? "depth_212x120_png" : "depth_160x120_png", Json::binary(depth_png)},
          {"is_identity_anchor", kf.is_identity_anchor},
      });
    }
    // 将重融顺序和会话信息写入同一份受校验的 CBOR 文件。这里只存归档元数据，
    // 不为仅参与重融的帧复制 ORB、词袋或深度图，定位时也无需加载原始图像。
    for (const auto& f : data.fusion_order) {
      vindex["fusion_order"].push_back({{"keyframe_id", f.keyframe_id}, {"stamp_ns", f.stamp_ns},
                                       {"T_map_base", encode_isometry(f.T_map_base)},
                                       {"session_id", f.session_id}});
    }
    const std::vector<uint8_t> cbor_bytes = Json::to_cbor(vindex);
    write_bytes_synced(staging_dir / "visual_index.cbor", cbor_bytes.data(), cbor_bytes.size());

    // 4. Write manifest.json with file sizes and SHA-256 digests.
    Json manifest = {
        {"format_version", kFormatVersion},
        {"map_version", data.map_version},
        {"floor_id", data.floor_id},
        {"parent_version", data.parent_version},
        {"depth_unit", "meters"},
        {"transform_convention", "T_A_B_transforms_B_to_A"},
        {"calibration",
         {{"width", data.calibration.width},
          {"height", data.calibration.height},
          {"K", data.calibration.K},
          {"T_base_camera", encode_isometry(data.calibration.T_base_camera)},
          {"vocabulary_size", data.calibration.vocabulary_size},
          {"num_orb_features", data.calibration.num_orb_features}}},
        {"files",
         {{"dsg_with_mesh.bin",
           {{"bytes", dsg_bytes.size()},
            {"sha256", sha256_hex(dsg_bytes.data(), dsg_bytes.size())}}},
          {"navigation_meta.json",
           {{"bytes", nav_str.size()},
            {"sha256", sha256_hex(nav_str.data(), nav_str.size())}}},
          {"visual_index.cbor",
           {{"bytes", cbor_bytes.size()},
            {"sha256", sha256_hex(cbor_bytes.data(), cbor_bytes.size())}}}}}};
    // Package the exact same supported slices used by online planning.
    // A combined atlas may have extra adjacent meshes at runtime, so its
    // planner rasterizes that immutable snapshot again without disk writes.
    if (const auto mesh = data.dsg->mesh(); mesh && mesh->numFaces()) {
      const auto rows = topo_planner_exec::pack_tomogram(*mesh, robot_radius_m);
      if (!rows.empty()) {
        const auto bytes = pack_f32le(rows.data(), rows.size());
        write_bytes_synced(staging_dir / "tomogram.f32le", bytes.data(), bytes.size());
        manifest["files"]["tomogram.f32le"] = {
          {"bytes", bytes.size()}, {"sha256", sha256_hex(bytes.data(), bytes.size())},
          {"resolution_m", 0.08}, {"pre_erosion", true}, {"robot_radius_m", robot_radius_m},
          {"columns", {"x", "y", "slice_idx", "ground_z", "ceiling_z", "trav_cost", "grad_yaw"}}};
      }
    }
    // Stage both atlas files before publishing the immutable directory. In
    // particular, a lost index must never downgrade a multi-floor atlas to F1.
    auto stage_file = [&](const std::string& name, const auto& bytes) {
      if (bytes.empty()) return;
      write_bytes_synced(staging_dir / name, bytes.data(), bytes.size());
      manifest["files"][name] = {{"bytes", bytes.size()}, {"sha256", sha256_hex(bytes.data(), bytes.size())}};
    };
    stage_file("retrieval.cbor", atlas.retrieval);
    stage_file("atlas_manifest.json", atlas.index);
    const std::string manifest_str = manifest.dump(2);
    write_bytes_synced(staging_dir / "manifest.json", manifest_str.data(), manifest_str.size());
    sync_path(staging_dir);

    // 5. Read-back self-verification before publishing.
    (void)load_map_package_dir(staging_dir, data.calibration, robot_radius_m);

    // 6. Make the verified package visible without touching the running session.
    fs::rename(staging_dir, final_dir);
    sync_path(versions_dir);
    return final_dir;
  } catch (...) {
    std::error_code ec;
    fs::remove_all(staging_dir, ec);
    throw;
  }
}

static std::vector<uint8_t> read_verified_file(const fs::path& dir, const Json& files,
                                               const std::string& name) {
  const auto& spec = files.at(name);
  auto bytes = read_all_bytes(dir / name);
  if (bytes.size() != spec.at("bytes").get<size_t>() ||
      sha256_hex(bytes.data(), bytes.size()) != spec.at("sha256").get<std::string>())
    throw std::runtime_error("MapPackage integrity check failed for " + name);
  return bytes;
}

std::optional<std::string> verified_atlas(const fs::path& version_dir) {
  const auto manifest = Json::parse(read_all_bytes(version_dir / "manifest.json"));
  const auto& files = manifest.at("files");
  if (!files.contains("atlas_manifest.json")) {
    if (files.contains("retrieval.cbor") || fs::exists(version_dir / "atlas_manifest.json"))
      throw std::runtime_error("Cannot use an unverified atlas or standalone neighbour as a map root");
    return std::nullopt;
  }
  const auto bytes = read_verified_file(version_dir, files, "atlas_manifest.json");
  return std::string(bytes.begin(), bytes.end());
}

static void write_active_version(const fs::path& root_dir, const std::string& version) {
  const auto ptr_path = root_dir / "active_version.json";
  std::string previous;
  if (fs::exists(ptr_path)) {
    previous = Json::parse(read_all_bytes(ptr_path)).at("active_version").get<std::string>();
    if (version == previous) return;
  }
  // Rebuild the human-readable root mirror on activation and rollback. Readers
  // always resolve the active pointer and verify the authoritative version copy.
  const auto atlas = verified_atlas(root_dir / "versions" / version);
  const auto mirror = root_dir / "atlas_manifest.json";
  if (atlas) {
    const auto temp = root_dir / ("atlas_manifest.json.tmp." + std::to_string(::getpid()));
    write_bytes_synced(temp, atlas->data(), atlas->size());
    fs::rename(temp, mirror);
  } else if (!previous.empty() && fs::exists(root_dir / "versions" / previous / "atlas_manifest.json")) {
    fs::remove(mirror);
  }
  const Json ptr = {{"active_version", version}, {"previous_version", previous}};
  const auto bytes = ptr.dump(2);
  const auto tmp = root_dir / ("active_version.json.tmp." + std::to_string(::getpid()));
  write_bytes_synced(tmp, bytes.data(), bytes.size());
  fs::rename(tmp, ptr_path);
  sync_path(root_dir);
}

fs::path publish_map_package(const fs::path& root_dir, const MapPackageData& data,
                             double robot_radius_m) {
  const auto path = stage_map_package(root_dir, data, robot_radius_m);
  write_active_version(root_dir, data.map_version);
  return path;
}

void activate_map_package(const fs::path& root_dir, const std::string& version) {
  if (fs::path(version).has_parent_path() || version == "." || version == ".." || version.empty()) {
    throw std::invalid_argument("Invalid target map version");
  }
  const auto pkg = load_map_package_dir(root_dir / "versions" / version);
  if (pkg.map_version != version) throw std::invalid_argument("Invalid target map version");
  detail::require_connected_places(detail::places_coverage(pkg, 0.36));
  SubmapManager(root_dir / "versions" / version).verify_members(pkg.calibration);
  write_active_version(root_dir, version);
}

MapPackageData load_map_package_dir(const fs::path& version_dir,
                                    const std::optional<MapCalibrationSpec>& expected,
                                    double robot_radius_m) {
  const auto manifest_bytes = read_all_bytes(version_dir / "manifest.json");
  const Json manifest = Json::parse(manifest_bytes.begin(), manifest_bytes.end());
  if (manifest.at("format_version").get<int>() != kFormatVersion ||
      manifest.at("depth_unit").get<std::string>() != "meters") {
    throw std::runtime_error("Unsupported MapPackage format version or depth unit");
  }

  MapPackageData out;
  out.map_version = manifest.at("map_version").get<std::string>();
  out.floor_id = manifest.at("floor_id").get<std::string>();
  out.parent_version = manifest.value("parent_version", "");

  const auto& cal = manifest.at("calibration");
  out.calibration.width = cal.at("width").get<uint32_t>();
  out.calibration.height = cal.at("height").get<uint32_t>();
  out.calibration.K = cal.at("K").get<std::array<double, 9>>();
  out.calibration.T_base_camera = decode_isometry(cal.at("T_base_camera").get<std::array<double, 12>>());
  out.calibration.vocabulary_size = cal.at("vocabulary_size").get<uint32_t>();
  out.calibration.num_orb_features = cal.at("num_orb_features").get<int>();

  if (expected) {
    if (expected->vocabulary_size != 0 &&
        expected->vocabulary_size != out.calibration.vocabulary_size) {
      throw std::runtime_error("MapPackage vocabulary_size mismatch");
    }
    if (expected->width != out.calibration.width || expected->height != out.calibration.height) {
      throw std::runtime_error("MapPackage camera resolution mismatch");
    }
    for (size_t i = 0; i < 9; ++i) {
      if (std::abs(expected->K[i] - out.calibration.K[i]) > 1e-3) {
        throw std::runtime_error("MapPackage camera intrinsics mismatch");
      }
    }
    if (!expected->T_base_camera.matrix().isApprox(out.calibration.T_base_camera.matrix(), 1e-4)) {
      throw std::runtime_error("MapPackage camera extrinsics mismatch");
    }
  }

  const auto& files = manifest.at("files");
  auto check_and_read = [&](const std::string& name) {
    return read_verified_file(version_dir, files, name);
  };
  if (files.contains("atlas_manifest.json")) {
    const auto index = Json::parse(check_and_read("atlas_manifest.json"));
    if (index.at("map_version") != out.map_version || !files.contains("retrieval.cbor"))
      throw std::runtime_error("Atlas manifest version or retrieval mismatch");
  }
  if (files.contains("retrieval.cbor")) (void)check_and_read("retrieval.cbor");
  if (files.contains("tomogram.f32le") && check_and_read("tomogram.f32le").size() % (7*sizeof(float)))
    throw std::runtime_error("Invalid tomogram row length");
  const auto dsg_bytes = check_and_read("dsg_with_mesh.bin");
  const auto nav_bytes = check_and_read("navigation_meta.json");
  const auto idx_bytes = check_and_read("visual_index.cbor");

  out.dsg = spark_dsg::io::binary::readGraph(dsg_bytes);
  if (!out.dsg) throw std::runtime_error("Failed to deserialize MapPackage DSG");

  const Json nav = Json::parse(nav_bytes.begin(), nav_bytes.end());
  if (nav.at("map_version").get<std::string>() != out.map_version ||
      nav.at("floor_id").get<std::string>() != out.floor_id) {
    throw std::runtime_error("Mixed map_version/floor_id in navigation_meta.json");
  }
  for (const auto& item : nav.at("checkpoints")) {
    PatrolCheckpointSpec cp;
    cp.checkpoint_id = item.at("checkpoint_id").get<std::string>();
    cp.T_map_goal = decode_isometry(item.at("T_map_goal").get<std::array<double, 12>>());
    cp.dwell_s = item.at("dwell_s").get<double>();
    cp.require_photo = item.at("require_photo").get<bool>();
    out.checkpoints.push_back(std::move(cp));
  }
  auto decode_zones = [](const Json& arr) {
    std::vector<SpatialZoneSpec> zones;
    for (const auto& z : arr) {
      const auto c = z.at("center_map_m").get<std::array<double, 3>>();
      zones.push_back({Eigen::Vector3d(c[0], c[1], c[2]),
                       z.at("radius_m").get<double>(),
                       z.value("label", "")});
    }
    return zones;
  };
  out.forbidden_zones = decode_zones(nav.at("forbidden_zones"));
  out.ambiguous_corridors = decode_zones(nav.at("ambiguous_corridors"));

  const Json vindex = Json::from_cbor(idx_bytes);
  if (vindex.at("map_version").get<std::string>() != out.map_version ||
      vindex.at("floor_id").get<std::string>() != out.floor_id) {
    throw std::runtime_error("Mixed map_version/floor_id in visual_index.cbor");
  }
  // 兼容没有 fusion_order 的旧地图。缺失的会话号读作 0，重建时不把它当作有效复核会话参与去重。
  if (vindex.contains("fusion_order")) {
    for (const auto& f : vindex.at("fusion_order")) {
      out.fusion_order.push_back({f.at("keyframe_id").get<uint64_t>(), f.at("stamp_ns").get<int64_t>(),
                                  decode_isometry(f.at("T_map_base").get<std::array<double, 12>>()),
                                  f.value("session_id", uint64_t{0})});
    }
  }
  for (const auto& item : vindex.at("keyframes")) {
    MapKeyframeRecord kf;
    kf.keyframe_id = item.at("keyframe_id").get<uint64_t>();
    kf.stamp_ns = item.at("stamp_ns").get<int64_t>();
    kf.T_map_base = decode_isometry(item.at("T_map_base").get<std::array<double, 12>>());
    const int rows = item.at("orb_rows").get<int>();
    const auto& orb_bytes = item.at("orb_bytes").get_binary();
    const auto type = item.value("local_type", std::string("orb"));
    const bool plnet = type == "plnet_f32le";
    if ((!plnet && type != "orb") || rows < 0 ||
        orb_bytes.size() != static_cast<size_t>(rows) * (plnet ? 257 * sizeof(float) : 32)) {
      throw std::runtime_error("Corrupted ORB descriptor table in visual_index.cbor");
    }
    if (rows > 0 && plnet) {
      const auto values = unpack_f32le(orb_bytes);
      kf.orb_descriptors = cv::Mat(values).reshape(1, rows).clone();
      if (!cv::checkRange(kf.orb_descriptors)) throw std::runtime_error("Nonfinite PLNet index");
    } else if (rows > 0) {
      kf.orb_descriptors = cv::Mat(rows, 32, CV_8UC1);
      std::memcpy(kf.orb_descriptors.data, orb_bytes.data(), orb_bytes.size());
    }
    const auto pts = unpack_f32le(item.at("camera_points_f32le").get_binary());
    if (pts.size() != static_cast<size_t>(rows) * 3) {
      throw std::runtime_error("Mismatched camera_points_f32le length in visual_index.cbor");
    }
    kf.camera_points.reserve(rows);
    for (int r = 0; r < rows; ++r) {
      kf.camera_points.emplace_back(pts[3 * r], pts[3 * r + 1], pts[3 * r + 2]);
    }
    const auto& bow_ids = item.at("bow_word_ids");
    const auto& bow_weights = item.at("bow_word_weights");
    if (bow_ids.size() != bow_weights.size()) {
      throw std::runtime_error("Mismatched BoW arrays in visual_index.cbor");
    }
    for (size_t i = 0; i < bow_ids.size(); ++i) {
      kf.bow_words[bow_ids[i].get<uint32_t>()] = bow_weights[i].get<double>();
    }
    kf.global_descriptor = unpack_f32le(item.at("global_desc_f32le").get_binary());
    kf.depth_lowres_m = decode_lowres_depth_png(item.at(item.contains("depth_212x120_png") ? "depth_212x120_png" : "depth_160x120_png").get_binary());
    kf.is_identity_anchor = item.value("is_identity_anchor", false);
    out.keyframes.push_back(std::move(kf));
  }

  validate_package_invariants(out, robot_radius_m);
  return out;
}

MapPackageData load_active_map_package(const fs::path& root_dir,
                                       const std::optional<MapCalibrationSpec>& expected,
                                       double robot_radius_m) {
  const auto ptr_bytes = read_all_bytes(root_dir / "active_version.json");
  const Json ptr = Json::parse(ptr_bytes.begin(), ptr_bytes.end());
  const std::string active = ptr.at("active_version").get<std::string>();
  if (active.empty()) throw std::runtime_error("active_version is empty");
  return load_map_package_dir(root_dir / "versions" / active, expected, robot_radius_m);
}

MapPackageData rollback_map_package(const fs::path& root_dir,
                                    const std::optional<MapCalibrationSpec>& expected,
                                    double robot_radius_m) {
  const fs::path ptr_path = root_dir / "active_version.json";
  const auto ptr_bytes = read_all_bytes(ptr_path);
  const Json ptr = Json::parse(ptr_bytes.begin(), ptr_bytes.end());
  const std::string previous = ptr.value("previous_version", "");
  if (previous.empty() || fs::path(previous).has_parent_path() || previous == "." || previous == "..") {
    throw std::runtime_error("No previous_version available for rollback");
  }
  auto verified = load_map_package_dir(root_dir / "versions" / previous, expected, robot_radius_m);
  if (verified.map_version != previous) throw std::runtime_error("Rollback version mismatch");
  SubmapManager(root_dir / "versions" / previous).verify_members(verified.calibration);
  write_active_version(root_dir, previous);
  return verified;
}

}  // namespace dsg_reasoner_bridge

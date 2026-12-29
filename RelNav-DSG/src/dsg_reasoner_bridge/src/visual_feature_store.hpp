#pragma once
#include "dsg_reasoner_bridge/map_package.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <list>
#include <stdexcept>
#include <unistd.h>

namespace dsg_reasoner_bridge {

// Single writer, accessed only by the component's mutually exclusive callbacks.
// The online BoW table stays in memory; bulky PLNet, metric and SALAD data use
// a session-local scratch file. The durable map has its own portable CBOR format.
class VisualFeatureStore {
 public:
  static constexpr size_t capacity = 8;
  struct Features {
    cv::Mat descriptors;
    std::vector<cv::Point3f> points;
    std::vector<float> global;
  };
  using Ptr = std::shared_ptr<const Features>;

  explicit VisualFeatureStore(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    auto pattern = (directory / "visual-XXXXXX").string();
    const int fd = ::mkstemp(pattern.data());
    if (fd < 0) throw std::runtime_error("Cannot create visual feature scratch file");
    // No persistent scratch path to leak on restart or contaminate localization.
    if (::unlink(pattern.c_str()) != 0 || !file_.reset_from_fd(fd)) {
      ::close(fd);
      throw std::runtime_error("Cannot open visual feature scratch file");
    }
  }

  void append(uint64_t key, int64_t stamp, const cv::Mat& descriptors,
              std::vector<cv::Point3f> points, std::vector<float> global) {
    if (key != offsets_.size() || points.size() != size_t(descriptors.rows) ||
        (!descriptors.empty() && !((descriptors.type() == CV_32F && descriptors.cols == 257) ||
                                   (descriptors.type() == CV_8U && descriptors.cols == 32))))
      throw std::invalid_argument("Visual feature key or shape mismatch");
    auto data = std::make_shared<Features>(Features{descriptors.clone(), std::move(points), std::move(global)});
    auto* out = file_.handle;
    if (::fseeko(out, 0, SEEK_END)) throw std::runtime_error("Cannot append visual features");
    const auto offset = ::ftello(out);
    if (offset < 0) throw std::runtime_error("Cannot locate visual feature record");
    Entry entry{stamp, offset, descriptors.rows, descriptors.type(), data->global.size()};
    transfer(*data, true);
    if (std::fflush(out)) throw std::runtime_error("Cannot flush visual features");
    offsets_.push_back(entry);
    remember(key, std::move(data));
  }

  Ptr read(uint64_t key, int64_t stamp) {
    const auto& entry = offsets_.at(key);
    if (entry.stamp != stamp) throw std::runtime_error("Visual feature timestamp mismatch");
    for (auto it = cache_.begin(); it != cache_.end(); ++it) {
      if (it->first != key) continue;
      cache_.splice(cache_.begin(), cache_, it);
      return cache_.front().second;
    }
    auto data = std::make_shared<Features>();
    if (entry.rows) data->descriptors.create(entry.rows, entry.type == CV_32F ? 257 : 32, entry.type);
    data->points.resize(entry.rows);
    data->global.resize(entry.global_size);
    if (::fseeko(file_.handle, entry.offset, SEEK_SET)) throw std::runtime_error("Cannot seek visual features");
    transfer(*data, false);
    remember(key, data);
    return data;
  }

  size_t cached() const { return cache_.size(); }

 private:
  struct Entry {
    int64_t stamp;
    off_t offset;
    int rows, type;
    size_t global_size;
  };
  struct Scratch {
    std::FILE* handle{nullptr};
    bool reset_from_fd(int fd) { return (handle = ::fdopen(fd, "w+b")) != nullptr; }
    ~Scratch() { if (handle) std::fclose(handle); }
    Scratch() = default;
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
  } file_;
  std::vector<Entry> offsets_;
  std::list<std::pair<uint64_t, Ptr>> cache_;

  void remember(uint64_t key, Ptr data) {
    cache_.emplace_front(key, std::move(data));
    if (cache_.size() > capacity) cache_.pop_back();
  }
  void transfer(Features& data, bool write) {
    auto io = [&](void* ptr, size_t bytes) {
      if (!bytes) return;
      const auto count = write ? std::fwrite(ptr, 1, bytes, file_.handle)
                               : std::fread(ptr, 1, bytes, file_.handle);
      if (count != bytes) throw std::runtime_error("Incomplete visual feature record");
    };
    io(data.descriptors.data, data.descriptors.total() * data.descriptors.elemSize());
    io(data.points.data(), data.points.size() * sizeof(cv::Point3f));
    io(data.global.data(), data.global.size() * sizeof(float));
  }
};
}  // namespace dsg_reasoner_bridge

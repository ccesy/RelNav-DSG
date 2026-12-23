#pragma once

#include <cstdint>
#include <ctime>
#include <stdexcept>
#include <string>

namespace dsg_reasoner_bridge {

// Keep the UTC day stable across replay hosts and across midnight in a bag.
inline std::string observation_day_utc(int64_t stamp_ns) {
  const std::time_t seconds = stamp_ns == 0 ? std::time(nullptr) : stamp_ns / 1000000000LL;
  std::tm utc{};
  char date[11];
  if (!gmtime_r(&seconds, &utc) || !std::strftime(date, sizeof(date), "%F", &utc)) {
    throw std::runtime_error("Cannot format observation time as UTC date");
  }
  return date;
}

}  // namespace dsg_reasoner_bridge

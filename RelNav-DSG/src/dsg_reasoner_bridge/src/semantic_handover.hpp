#pragma once

#include <relnav_msgs/msg/localization_status.hpp>

namespace dsg_reasoner_bridge::detail {

enum class InstructionUpdate { Ignore, Revoke, Handover, Continue };

// A location is a snapshot of a mission, not its identity. Both stair landings
// and outdoor tile changes can legitimately occur during a single instruction.
inline InstructionUpdate instruction_update(
    const relnav_msgs::msg::LocalizationStatus& current,
    const relnav_msgs::msg::LocalizationStatus& next) {
  if (next.session_id < current.session_id) return InstructionUpdate::Ignore;
  if (next.session_id != current.session_id || next.map_version != current.map_version ||
      !next.valid) return InstructionUpdate::Revoke;
  if (next.floor_id != current.floor_id || next.submap_id != current.submap_id)
    return InstructionUpdate::Handover;
  return InstructionUpdate::Continue;
}

}  // namespace dsg_reasoner_bridge::detail

#include <nav2_mppi_controller/critic_function.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <relnav_msgs/msg/traversability_grid.hpp>

#include "motion_guard.hpp"

#include <atomic>
#include <cmath>
#include <memory>

namespace mppi::critics {

// Humble's CriticManager prefixes every configured name with mppi::critics::.
// Both candidate trajectories and the elevation field live in odom.
class StairAnisotropicCritic final : public CriticFunction {
  using Grid = relnav_msgs::msg::TraversabilityGrid;

 public:
  void initialize() override {
    auto node = parent_.lock();
    auto get = parameters_handler_->getParamGetter(name_);
    get(cost_weight_, "cost_weight", 1.0);
    get(yaw_weight_, "yaw_weight", 12.0);
    get(lateral_weight_, "lateral_weight", 45.0);
    get(turn_weight_, "turn_weight", 8.0);
    get(blind_weight_, "blind_weight", 30.0);
    // Keep the snapshot slot alive if the controller unloads during a callback.
    subscription_ = node->create_subscription<Grid>(
        "/relnav/traversability_grid", rclcpp::QoS(1).reliable(),
        [slot = snapshot_](Grid::ConstSharedPtr grid) {
          const size_t n = size_t(grid->width_cells) * grid->height_cells;
          if (grid->header.frame_id != "odom" || n == 0 ||
              !(grid->resolution_m > 0) || !std::isfinite(grid->resolution_m) ||
              grid->cost.size() != n || grid->gradient_yaw_rad.size() != n ||
              grid->anisotropy.size() != n || grid->elevation_m.size() != n) {
            grid.reset();
          }
          std::atomic_store(slot.get(), std::move(grid));
        });
  }

  void score(CriticData& data) override {
    if (!enabled_) return;
    auto node = parent_.lock();
    const auto grid = std::atomic_load(snapshot_.get());
    if (!node || !grid || grid->emergency_stop_cliff ||
        !topo_planner_exec::fresh_grid(node->now().nanoseconds(), rclcpp::Time(grid->header.stamp).nanoseconds())) {
      data.fail_flag = true;
      return;
    }
    const auto& tr = data.trajectories;
    const auto index = [&](float x, float y) -> size_t {
      const float col = (x - grid->origin_x_odom) / grid->resolution_m;
      const float row = (y - grid->origin_y_odom) / grid->resolution_m;
      if (!(col >= 0 && col < grid->width_cells && row >= 0 && row < grid->height_cells))
        return grid->cost.size();
      return size_t(row) * grid->width_cells + size_t(col);
    };
    size_t collisions = 0;
    for (size_t i = 0; i < tr.x.shape()[0]; ++i) {
      float total = 0;
      for (size_t t = 0; t < tr.x.shape()[1]; ++t) {
        const float x = tr.x(i,t), y = tr.y(i,t), yaw = tr.yaws(i,t);
        const float vy = data.state.vy(i,t), wz = data.state.wz(i,t);
        const size_t j = index(x, y);
        if (j == grid->cost.size() || !std::isfinite(grid->cost[j]) ||
            grid->cost[j] >= 1.f || !std::isfinite(grid->anisotropy[j]) ||
            !std::isfinite(grid->gradient_yaw_rad[j])) {
          total += 1e6f;
          ++collisions;
          break;
        }
        // sin² accepts both ascent and descent along the same stair axis.
        const float s = std::sin(yaw - grid->gradient_yaw_rad[j]);
        // The blind area under the chassis must not score better than level ground.
        total += cost_weight_ * (grid->cost[j] < 0.f ? .10f : grid->cost[j]) + grid->anisotropy[j] *
                 (yaw_weight_ * s*s + lateral_weight_ * vy*vy + turn_weight_ * wz*wz);
        if (std::abs(vy) > 0.001f) {
          const float offset = std::copysign(0.60f, vy);
          const size_t side = index(x - offset * std::sin(yaw), y + offset * std::cos(yaw));
          if (side == grid->cost.size() || !(grid->cost[side] >= 0.f && grid->cost[side] < 1.f))
            total += blind_weight_ * vy*vy;
        }
      }
      data.costs(i) += total;
    }
    if (collisions == tr.x.shape()[0]) data.fail_flag = true;
  }

 private:
  float cost_weight_, yaw_weight_, lateral_weight_, turn_weight_, blind_weight_;
  std::shared_ptr<Grid::ConstSharedPtr> snapshot_{std::make_shared<Grid::ConstSharedPtr>()};
  rclcpp::Subscription<Grid>::SharedPtr subscription_;
};

}  // namespace mppi::critics
PLUGINLIB_EXPORT_CLASS(mppi::critics::StairAnisotropicCritic, mppi::critics::CriticFunction)

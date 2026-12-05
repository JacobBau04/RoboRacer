#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace opponent_perception
{
struct ScanTimes
{
  double first;
  double middle;
  double last;
};

inline ScanTimes scanTimes(double stamp, std::size_t count, double time_increment,
                          bool stamp_at_end, double time_offset)
{
  if (!std::isfinite(stamp) || stamp <= 0.0 || !std::isfinite(time_increment) ||
      time_increment < 0.0 || !std::isfinite(time_offset)) {
    throw std::invalid_argument("invalid LiDAR timestamp or beam interval");
  }
  const double duration = (count > 0 ? count - 1 : 0) * time_increment;
  if (duration > 0.3) {
    throw std::invalid_argument("LiDAR sweep exceeds 0.3 seconds");
  }
  const double first = stamp + time_offset - (stamp_at_end ? duration : 0.0);
  if (first <= 0.0) {
    throw std::invalid_argument("LiDAR first-beam time must be positive");
  }
  return {first, first + 0.5 * duration, first + duration};
}
}  // namespace opponent_perception

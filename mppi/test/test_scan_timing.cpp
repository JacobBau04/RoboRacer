#include "../scripts/shafaa_scan_timing.hpp"

#include <stdexcept>
#include <limits>

using opponent_perception::scanTimes;

void require(bool condition)
{
  if (!condition) throw std::runtime_error("scan timing regression");
}

int main()
{
  const auto first = scanTimes(10.0, 101, 0.001, false, 0.0);
  const auto last = scanTimes(10.1, 101, 0.001, true, 0.0);
  require(std::abs(first.first - 10.0) < 1e-12);
  require(std::abs(first.middle - 10.05) < 1e-12);
  require(std::abs(first.last - 10.1) < 1e-12);
  require(std::abs(last.first - first.first) < 1e-12);
  require(std::abs(last.middle - first.middle) < 1e-12);
  const auto offset = scanTimes(10.0, 101, 0.001, true, 0.04);
  require(std::abs(offset.first - 9.94) < 1e-12);
  require(std::abs(offset.last - 10.04) < 1e-12);
  const auto instant = scanTimes(10.0, 100, 0.0, true, 0.0);
  require(instant.first == 10.0 && instant.last == 10.0);
  require(scanTimes(10.0, 0, 0.0, false, 0.0).middle == 10.0);
  for (const double bad_interval : {-0.01, 0.01, std::numeric_limits<double>::quiet_NaN()}) {
    bool rejected = false;
    try { scanTimes(10.0, 101, bad_interval, true, 0.0); }
    catch (const std::invalid_argument &) { rejected = true; }
    require(rejected);
  }
  bool rejected = false;
  try { scanTimes(0.0, 101, 0.001, false, 0.0); }
  catch (const std::invalid_argument &) { rejected = true; }
  require(rejected);
}

// BSD-3-Clause
#pragma once

namespace crocoddyl {
// Marker for [q, v, z] states whose Euclidean tail integrates the leading
// controls directly. Only Euler currently supports this integration rule.
struct StateRateAugmented {
  virtual ~StateRateAugmented() = default;
};
}  // namespace crocoddyl

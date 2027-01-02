#pragma once
#include <algorithm>

namespace xq {
constexpr int clock_reserve = 50;

constexpr int game_budget(int left, int increment, int movetime) {
  // A large UCI increment can overflow 32-bit arithmetic before the clamp.
  const auto budget = left / 28 + 3LL * increment / 4;
  const auto cap = static_cast<long long>(left) - clock_reserve;
  const int ms = int(std::max(1LL, std::min(cap, budget)));
  return movetime ? std::min(movetime, ms) : ms;
}

// A fresh budget per root. Each adjustment starts from the original budget
// so that repeated changes of plan never compound the extra time.
struct AdaptiveBudget {
  int base, cap, choices;
  bool stable = false;

  constexpr int after_depth(int depth, bool changed, int drop) {
    const bool was_stable = stable;
    stable = !changed && drop >= -35 && drop <= 35;
    if (depth < 5)
      return base;
    if (changed || drop >= 90)
      return std::min(cap, base + base / 8);
    if (choices <= 25 && stable && was_stable)
      return base - base / 5;
    return base;
  }
};
} // namespace xq

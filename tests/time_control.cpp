#include "time_control.hpp"
#include <iostream>
#include <limits>

using xq::AdaptiveBudget;

int main() {
  AdaptiveBudget b{125, 1350, 25};
  int errors = 0;
  auto check = [&](int actual, int expected) {
    if (actual != expected) {
      std::cerr << "Expected " << expected << " ms, got " << actual << " ms\n";
      ++errors;
    }
  };
  check(xq::game_budget(1400, 100, 0), 125);
  check(xq::game_budget(1400, 100, 20), 20);
  check(xq::game_budget(1400, 100, 400), 125);
  check(xq::game_budget(1400, std::numeric_limits<int>::max(), 0), 1350);
  check(xq::game_budget(20, 100, 0), 1);
  check(b.after_depth(3, true, 90), 125);
  check(b.after_depth(4, false, -35), 125);
  check(b.after_depth(5, false, 35), 100);
  check(b.after_depth(6, false, 36), 125);
  check(b.after_depth(7, false, 0), 125);
  check(b.after_depth(8, false, 0), 100);
  check(b.after_depth(9, true, 0), 140);
  check(b.after_depth(10, false, 90), 140);
  check(b.after_depth(11, false, 89), 125);
  check(b.after_depth(12, false, -90), 125);
  check(AdaptiveBudget{123, 1350, 2, true}.after_depth(5, false, 0), 99);
  check(AdaptiveBudget{125, 1350, 26, true}.after_depth(5, false, 0), 125);
  check(AdaptiveBudget{125, 1350, 26}.after_depth(5, true, 0), 140);
  check(AdaptiveBudget{1350, 1350, 2}.after_depth(5, true, 0), 1350);
  return errors != 0;
}

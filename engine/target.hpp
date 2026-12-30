#pragma once
#include "game.hpp"
// Generate attackers to one occupied square for static exchange analysis.
// The caller supplies the same valuation as the full capture generator.
namespace xq {
template <class Cost>
Move targeted_recapture(const Position &p, int to, Cost cost) {
  Move best{-1, -1};
  const auto &b = p.piece;
  if (!b[to] || (b[to] | 32) == 'k' || (b[to] >= 'a') == (p.turn == Black))
    return best;
  int price = 0;
  int x = to % 9, y = to / 9;
  auto on = [](int f, int r) { return f >= 0 && f < 9 && r >= 0 && r < 10; };
  auto own = [&](int a, char type) {
    return b[a] == (p.turn == Red ? type : type + 32);
  };
  auto offer = [&](int a) {
    int v = cost(b[a]);
    if (best.from >= 0 && (v > price || (v == price && a >= best.from)))
      return;
    Move m{a, to};
    if (!p.after(m).attacked(p.turn)) {
      price = v;
      best = m;
    }
  };
  int rank = p.turn == Red ? y : 9 - y;
  int step = p.turn == Red ? 1 : -1;
  if (rank > 0 && own(to - 9 * step, 'P'))
    offer(to - 9 * step);
  if (rank >= 5) {
    if (x > 0 && own(to - 1, 'P'))
      offer(to - 1);
    if (x < 8 && own(to + 1, 'P'))
      offer(to + 1);
  }
  if (best.from >= 0)
    return best;
  bool palace = rank <= 2 && x >= 3 && x <= 5;
  for (int a : {-1, 1})
    for (int d : {-1, 1}) {
      if (palace && on(x + a, y + d) && own(to + a + 9 * d, 'A'))
        offer(to + a + 9 * d);
      if (rank <= 4 && on(x + 2 * a, y + 2 * d) && !b[to + a + 9 * d] &&
          own(to + 2 * a + 18 * d, 'B'))
        offer(to + 2 * a + 18 * d);
    }
  if (best.from >= 0)
    return best;
  constexpr int horse[][2] = {{1, 2},   {2, 1},   {2, -1}, {1, -2},
                              {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
  for (const auto &[a, d] : horse) {
    if (!on(x + a, y + d))
      continue;
    int src = to + a + 9 * d;
    if (own(src, 'N') && !b[src - a / 2 - 9 * (d / 2)])
      offer(src);
  }
  if (best.from >= 0)
    return best;
  p.rays(to, [&](int a, int b, int space, int) {
    if (a >= 0 && (own(a, 'R') || (palace && !space && own(a, 'K'))))
      offer(a);
    if (b >= 0 && own(b, 'C'))
      offer(b);
  });
  return best;
}
} // namespace xq

#pragma once
#include "game.hpp"

namespace xq {
namespace recapture {
// A square outside the board means no horse leg or elephant eye to test.
constexpr uint8_t unblocked = 90;
struct Source {
  char piece;
  uint8_t from, block;
};
struct List {
  // Home half: 1 pawn + 4 advisors + 4 elephants + 8 horses.
  // Across the river only the 3 pawn and 8 horse origins are possible.
  std::array<Source, 17> entries{};
  int count = 0;
};

inline constexpr auto sources = [] {
  std::array<std::array<List, 90>, 2> out{};
  // Static exchange values: pawn 100, advisor and elephant 200, horse
  // 400. Within each price scan in board order, including both defenders
  // together. All remaining attackers cost at least a cannon (450).
  enum Group { Pawn, Defenders, Horse };
  for (Side side : {Red, Black})
    for (int to = 0; to < 90; ++to) {
      auto &row = out[side][to];
      const int x = to % 9, y = to / 9;
      const int rank = side == Red ? y : 9 - y;
      const bool palace = rank <= 2 && x >= 3 && x <= 5;
      for (Group group : {Pawn, Defenders, Horse})
        for (int dy = -2; dy <= 2; ++dy)
          for (int dx = -2; dx <= 2; ++dx) {
            if (x + dx < 0 || x + dx >= 9 || y + dy < 0 || y + dy >= 10)
              continue;
            const int from = to + 9 * dy + dx;
            auto add = [&](char piece, int block = unblocked) {
              row.entries[row.count++] = {
                  char(side == Red ? piece : piece + 32), uint8_t(from),
                  uint8_t(block)};
            };
            const int d = dx * dx + dy * dy;
            if (group == Pawn && d == 1 &&
                (dy == (side == Red ? -1 : 1) || (!dy && rank >= 5)))
              add('P');
            if (group == Defenders && palace && d == 2)
              add('A');
            if (group == Defenders && rank <= 4 && d == 8)
              add('B', (from + to) / 2);
            if (group == Horse && d == 5)
              add('N', from - dx / 2 - 9 * (dy / 2));
          }
    }
  return out;
}();
} // namespace recapture

// Generate attackers to one occupied square for static exchange analysis.
// The caller supplies the same valuation as the full capture generator.
template <class Cost>
Move targeted_recapture(const Position &p, int to, Cost cost) {
  Move best{-1, -1};
  const auto &b = p.piece;
  if (!b[to] || (b[to] | 32) == 'k' || (b[to] >= 'a') == (p.turn == Black))
    return best;
  const auto &row = recapture::sources[p.turn][to];
  for (int i = 0; i < row.count; ++i) {
    auto [piece, from, block] = row.entries[i];
    if (b[from] == piece && (block == recapture::unblocked || !b[block]) &&
        !p.attacked_after({from, to}, p.turn))
      return {from, to};
  }

  int price = 0;
  int x = to % 9, y = to / 9;
  auto own = [&](int a, char type) {
    return b[a] == (p.turn == Red ? type : type + 32);
  };
  auto offer = [&](int a) {
    int v = cost(b[a]);
    if (best.from >= 0 && (v > price || (v == price && a >= best.from)))
      return;
    Move m{a, to};
    if (!p.attacked_after(m, p.turn)) {
      price = v;
      best = m;
    }
  };
  int rank = p.turn == Red ? y : 9 - y;
  bool palace = rank <= 2 && x >= 3 && x <= 5;
  p.rays(to, [&](int a, int b, int space, int) {
    if (a >= 0 && (own(a, 'R') || (palace && !space && own(a, 'K'))))
      offer(a);
    if (b >= 0 && own(b, 'C'))
      offer(b);
  });
  return best;
}
} // namespace xq

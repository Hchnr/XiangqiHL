#include "model.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace xq {
namespace {
constexpr int kind(char c) {
  switch (c | 32) {
  case 'r':
    return 0;
  case 'n':
    return 1;
  case 'c':
    return 2;
  case 'p':
    return 3;
  case 'a':
    return 4;
  case 'b':
    return 5;
  default:
    return 6;
  }
}
constexpr int files[] = {1, -1, 0, 0};
constexpr int ranks[] = {0, 0, 1, -1};
constexpr int horse[][2] = {{1, 2},  {2, 1},  {-1, 2},  {2, -1},
                            {1, -2}, {-2, 1}, {-1, -2}, {-2, -1}};
constexpr bool on(int f, int r) { return f >= 0 && f < 9 && r >= 0 && r < 10; }

struct Material {
  int counts[2][7]{}, major = 0;
  int list[32], n = 0;

  void record(int i, int side, int t) {
    ++counts[side][t];
    major += t == 0 ? 2 : t <= 2;
    list[n++] = i;
  }
};

template <class Add>
void terms(const Position &p, Material &material, bool mobility, bool tactical,
           Add add) {
  const auto &b = p.piece;
  for (int i = 0; i < 90; ++i) {
    char c = b[i];
    if (!c)
      continue;
    int side = c >= 'a', sign = side ? -1 : 1;
    int t = kind(c), f = i % 9, r = i / 9, y = side ? 9 - r : r;
    material.record(i, side, t);
    add(bin(c, i), sign);
    add(350 + t, sign);
    int enemy = p.king[1 - side];
    int dist = std::abs(enemy % 9 - f) + std::abs(enemy / 9 - r);
    if (t <= 2)
      add(357 + t, sign * std::max(0, 7 - dist));
    if (t == 3 && y >= 5) {
      add(360, sign * std::max(0, 5 - dist));
      if (f < 8 && b[i + 1] == c)
        add(361, sign);
    }
    if (!mobility || t > 2)
      continue;
    int freedom = 0;
    auto attack = [&](int dst) {
      if (!b[dst]) {
        ++freedom;
        return;
      }
      bool own = (b[dst] >= 'a') == side;
      if (!own)
        ++freedom;
      if (!tactical)
        return;
      if (own && kind(b[dst]) <= 2)
        add(372, sign);
      if (!own && kind(b[dst]) < 3)
        add(373 + kind(b[dst]), sign);
      if (!own && dst == enemy)
        add(376, sign);
    };
    if (t == 1) {
      for (auto const &[dx, dy] : horse)
        if (on(f + dx, r + dy) && !b[i + dx / 2 + 9 * (dy / 2)])
          attack(i + dx + 9 * dy);
    } else {
      p.rays(i, [&](int a, int b, int space, int) {
        freedom += space;
        int dst = t == 0 ? a : b;
        if (dst >= 0)
          attack(dst);
      });
    }
    add(362 + t, sign * (freedom - (t == 0 ? 8 : 4)));
    if (freedom < 2)
      add(365 + t, sign);
  }
  for (int s = 0; s < 2; ++s) {
    int sign = s ? -1 : 1;
    const auto &own = material.counts[s], &enemy = material.counts[1 - s];
    if (own[0] == 2)
      add(368, sign);
    if (!own[0] && enemy[0])
      add(369, -sign);
    if (2 * enemy[0] + enemy[1] + enemy[2] >= 3)
      add(370, sign * (own[4] + own[5] - 4));
    else
      add(371, sign * own[3]);
  }
}
// Red-centric signed features. Only construct the dependency groups with
// nonzero weights when evaluating a deployed model.
template <class Add>
void relations_for(const Position &p, const Material &material, int mask,
                   Add add) {
  const auto &b = p.piece;
  const auto &[counts, major, list, n] = material;
  // At most 16 friendly attackers per square, with costs up to 20.
  uint8_t ctrl[2][90]{}, cheapest[2][90]{};
  constexpr int cost[] = {9, 4, 5, 1, 2, 2, 20};
  if (mask & 2) {
    // The first six columns are signed cross-products of piece counts.
    // The final column counts all pieces of a type with a matching partner.
    for (int t = 0; t < 7; ++t) {
      int red = counts[Red][t], black = counts[Black][t];
      for (int a = 0; a < 6; ++a)
        add(350 + t * 7 + a, red * counts[Black][a] - black * counts[Red][a]);
      add(350 + t * 7 + 6, (red > 1 ? red : 0) - (black > 1 ? black : 0));
    }
  }
  for (int k = 0; k < n; ++k) {
    int i = list[k];
    char c = b[i];
    int u = c >= 'a', v = 1 - u, sgn = u ? -1 : 1;
    int t = kind(c), x = i % 9, y = i / 9, adv = u ? 9 - y : y,
        step = u ? -1 : 1;
    if ((mask & 1) && major <= 8)
      add(bin(c, i), sgn);
    const int enemy = p.king[v], dx = std::abs(x - enemy % 9),
              dy = std::abs(y - enemy / 9);
    if (mask & 8) {
      add(497 + 7 * t + std::min(6, dx + dy), sgn);
      if (adv >= 5)
        add(588 + t, sgn * (5 - std::abs(x - 4)));
      if (t < 4 && dx <= 1 && dy <= 2)
        add(595 + t, sgn);
      if (adv >= 5 && dx <= 2)
        add(599 + t, sgn * (4 - counts[v][4] - counts[v][5]));
      if (t == 3) {
        if (x > 0 && b[i - 1] == c)
          add(606 + std::min(4, adv - 3), sgn);
        if (adv >= 5 && adv < 9 && !b[i + 9 * step])
          add(611 + adv - 5, sgn);
        if (adv >= 5 && adv < 9 && y == enemy / 9)
          add(615, sgn);
        if (adv >= 5 && !counts[v][0])
          add(616, sgn);
      }
      if (t == 0 || t == 2) {
        if (!dx || !dy) {
          int delta = dx ? (enemy > i ? 1 : -1) : (enemy > i ? 9 : -9);
          int blockers = 0;
          for (int j = i + delta; j != enemy; j += delta)
            blockers += !!b[j];
          add(617 + (t ? 4 : 0) + std::min(3, blockers), sgn);
        }
      }
      if (t == 6) {
        add(625 + std::min(2, adv),
            sgn * (counts[v][0] + counts[v][1] + counts[v][2]));
        if (x == 4)
          add(628, sgn);
      }
      if (t <= 2 && adv >= 5 && counts[u][0] + counts[u][2] >= 2)
        add(629 + t, sgn);
      if (t <= 2 && major <= 8)
        add(632 + t, sgn * std::max(0, 7 - dx - dy));
      if (t == 1) {
        int legs = 0;
        for (int j = 0; j < 4; ++j)
          if (on(x + files[j], y + ranks[j]) && !b[i + files[j] + 9 * ranks[j]])
            ++legs;
        add(635 + legs, sgn);
      }
    }
    if (!(mask & 4))
      continue;
    // Geometric support is a feature only. Pinned recaptures are checked
    // separately by the legal exchange search.
    auto hit = [&](int j) {
      if (!b[j])
        return;
      ++ctrl[u][j];
      if (!cheapest[u][j] || cost[t] < cheapest[u][j])
        cheapest[u][j] = cost[t];
      add(((b[j] >= 'a') == u ? 399 : 448) + 7 * t + kind(b[j]), sgn);
    };
    auto at = [&](int a, int d) {
      if (on(x + a, y + d))
        hit(i + a + 9 * d);
    };
    if (t == 0 || t == 2) {
      p.rays(i, [&](int a, int b, int, int) {
        int dst = t == 0 ? a : b;
        if (dst >= 0)
          hit(dst);
      });
    } else if (t == 1) {
      for (auto const &[a, d] : horse)
        if (on(x + a, y + d) && !b[i + a / 2 + 9 * (d / 2)])
          hit(i + a + 9 * d);
    } else if (t == 3) {
      at(0, step);
      if (adv >= 5) {
        at(1, 0);
        at(-1, 0);
      }
    } else if (t == 5 || t == 4) {
      int h = t == 5 ? 2 : 1;
      for (int a : {-h, h})
        for (int d : {-h, h}) {
          if (!on(x + a, y + d))
            continue;
          if (t == 5 && (adv + step * d > 4 || b[i + a / 2 + 9 * (d / 2)]))
            continue;
          if (t == 4 && (adv + step * d > 2 || std::abs(x + a - 4) > 1))
            continue;
          hit(i + a + 9 * d);
        }
    } else
      for (int j = 0; j < 4; ++j)
        if (adv + step * ranks[j] <= 2 && std::abs(x + files[j] - 4) <= 1)
          at(files[j], ranks[j]);
  }
  if (mask & 4)
    for (int k = 0; k < n; ++k) {
      int i = list[k], u = b[i] >= 'a', t = kind(b[i]), sgn = u ? -1 : 1;
      int own = ctrl[u][i], opp = ctrl[1 - u][i];
      if (own)
        add(546 + t, sgn);
      if (!own && opp)
        add(553 + t, sgn);
      if (opp > own)
        add(560 + t, sgn);
      if (opp && cheapest[1 - u][i] < cost[t])
        add(567 + t, sgn);
      if (own >= 2)
        add(574 + t, sgn);
      if (opp >= 2)
        add(581 + t, sgn);
    }
}
} // namespace
std::array<int, relations> describe(const Position &p) {
  std::array<int, relations> x{};
  Material material;
  for (int i = 0; i < 90; ++i)
    if (char c = p.piece[i])
      material.record(i, c >= 'a', kind(c));
  relations_for(p, material, 15, [&](int i, int a) { x[i] += a; });
  return x;
}
int direction(char c, Move m) {
  int df = std::abs(m.to % 9 - m.from % 9),
      dy = (m.to / 9 - m.from / 9) * (c >= 'a' ? -1 : 1);
  int category = (!df       ? 0
                  : dy == 0 ? 1
                            : 2) *
                     4 +
                 (dy < 0 ? 2 : 0) + (df + std::abs(dy) >= 3);
  return kind(c) * 16 + category;
}
int bin(char c, int i) {
  return kind(c) * 50 + (c >= 'a' ? 9 - i / 9 : i / 9) * 5 +
         std::min(i % 9, 8 - i % 9);
}
std::array<int, features> extract(const Position &p) {
  std::array<int, features> v{};
  Material material;
  terms(p, material, true, true, [&](int k, int x) { v[k] += x; });
  return v;
}
int Model::score(const Position &p) const {
  int sum = 0;
  Material material;
  terms(p, material, opt[Mobility], opt[Tactical],
        [&](int k, int x) { sum += x * weights[k]; });
  if (active)
    relations_for(p, material, active,
                  [&](int k, int x) { sum += interaction[k] * x; });
  return std::clamp(p.turn == Red ? sum : -sum, -27000, 27000);
}
int Model::order(const Position &p, Move m) const {
  if (!opt[PositionOrder] && !opt[Policy] && !directional)
    return 0;
  char c = p.piece[m.from];
  int to = bin(c, m.to), from = bin(c, m.from);
  return std::clamp(
      opt[PositionOrder] * (weights[to] - weights[from]) +
          opt[Policy] * policy[to] +
          (directional ? source[from] + directions[direction(c, m)] : 0),
      -6000, 6000);
}
void Model::set(const std::vector<int> &v) {
  if (v.empty()) {
    *this = Model{};
    return;
  }
  if (v.size() != v4size && v.size() != v5size && v.size() != v6size &&
      v.size() != v7size)
    throw std::invalid_argument("model shape");
  for (int n : v)
    if (n > 2000 || n < -2000)
      throw std::invalid_argument("model range");
  if (v[QDepth] < 0 || v[QDepth] > 16 || v[LateStart] < 1 || v[LMR] < 0 ||
      v[LMR] > 2)
    throw std::invalid_argument("search settings");
  if (v.size() != v4size) {
    auto it = v.begin() + v4size;
    for (int i = 0; i < Methods; ++i)
      if (it[i] != 0 && it[i] != 1)
        throw std::invalid_argument("method");
  }
  if (v.size() > v5size) {
    auto t = v.begin() + v5size;
    if (t[RootLate] < 0 || t[RootLate] > 64 ||
        (t[RootLate] ? t[RootDepth] < 2 || t[RootDepth] > 8 : t[RootDepth] != 0) ||
        t[QuietTail] < 0 || t[QuietTail] > 64 || t[QCount] < 0 || t[QCount] > 1)
      throw std::invalid_argument("search tuning");
  }
  if (v.size() == v7size) {
    auto e = v.begin() + v6size;
    if (e[MateProbe] < 0 || e[MateProbe] > 4 ||
        e[SearchedPenalty] < 0 || e[SearchedPenalty] > 1)
      throw std::invalid_argument("search experiment");
  }
  *this = Model{};
  enabled = true;
  if (v.size() != v4size) {
    auto it = v.begin() + v4size;
    std::copy_n(it, Methods, use.begin());
    it += Methods;
    std::copy_n(it, relations, interaction.begin());
    it += relations;
    std::copy_n(it, squares, source.begin());
    it += squares;
    std::copy_n(it, direction_bins, directions.begin());
    for (int i = 0; i < relations; ++i)
      if (interaction[i])
        active |= i < 350                              ? 1
                  : i < 399                            ? 2
                  : (i < 497 || (i >= 546 && i < 588)) ? 4
                                                       : 8;
    directional = std::any_of(v.begin() + v4size + Methods + relations, v.begin() + v5size,
                              [](int n) { return n != 0; });
    if (v.size() > v5size)
      std::copy_n(v.begin() + v5size, TuningSize, tuning.begin());
    if (v.size() == v7size)
      std::copy_n(v.begin() + v6size, ExperimentSize, experiment.begin());
  }
  std::copy_n(v.begin(), Options, opt.begin());
  std::copy_n(v.begin() + Options, features, weights.begin());
  std::copy_n(v.begin() + Options + features, squares, policy.begin());
}
std::vector<int> load_model(const std::string &path) {
  std::ifstream in(path);
  std::vector<int> v;
  int n;
  while (in >> n)
    v.push_back(n);
  if (!in.eof() || v.empty())
    throw std::invalid_argument("model file");
  return v;
}
} // namespace xq

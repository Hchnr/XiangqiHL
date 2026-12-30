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
template <class Add>
void terms(const Position &p, bool mobility, bool tactical, Add add) {
  const auto &b = p.piece;
  int guards[2]{}, force[2]{}, rook[2]{}, pawns[2]{};
  for (int i = 0; i < 90; ++i) {
    char c = b[i];
    if (!c)
      continue;
    int side = c >= 'a', sign = side ? -1 : 1;
    int t = kind(c), f = i % 9, r = i / 9, y = side ? 9 - r : r;
    add(bin(c, i), sign);
    add(350 + t, sign);
    if (t == 4 || t == 5)
      ++guards[side];
    if (t == 0)
      ++rook[side];
    if (t == 3)
      ++pawns[side];
    if (t <= 2)
      force[side] += t ? 1 : 2;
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
      for (int j = 0; j < 4; ++j) {
        bool screen = false;
        for (int x = f + files[j], z = r + ranks[j]; on(x, z);
             x += files[j], z += ranks[j]) {
          int dst = z * 9 + x;
          if (!b[dst]) {
            if (!screen)
              ++freedom;
            continue;
          }
          if (t == 2 && !screen) {
            screen = true;
            continue;
          }
          attack(dst);
          break;
        }
      }
    }
    add(362 + t, sign * (freedom - (t == 0 ? 8 : 4)));
    if (freedom < 2)
      add(365 + t, sign);
  }
  for (int s = 0; s < 2; ++s) {
    int sign = s ? -1 : 1;
    if (rook[s] == 2)
      add(368, sign);
    if (!rook[s] && rook[1 - s])
      add(369, -sign);
    if (force[1 - s] >= 3)
      add(370, sign * (guards[s] - 4));
    if (force[1 - s] <= 2)
      add(371, sign * pawns[s]);
  }
}
} // namespace
int bin(char c, int i) {
  return kind(c) * 50 + (c >= 'a' ? 9 - i / 9 : i / 9) * 5 +
         std::min(i % 9, 8 - i % 9);
}
std::array<int, features> extract(const Position &p) {
  std::array<int, features> v{};
  terms(p, true, true, [&](int k, int x) { v[k] += x; });
  return v;
}
int Model::score(const Position &p) const {
  int sum = 0;
  terms(p, opt[Mobility], opt[Tactical],
        [&](int k, int x) { sum += x * weights[k]; });
  return std::clamp(p.turn == Red ? sum : -sum, -27000, 27000);
}
int Model::order(const Position &p, Move m) const {
  char c = p.piece[m.from];
  int to = bin(c, m.to), from = bin(c, m.from);
  return std::clamp(opt[PositionOrder] * (weights[to] - weights[from]) +
                        opt[Policy] * policy[to],
                    -6000, 6000);
}
void Model::set(const std::vector<int> &v) {
  if (v.empty()) {
    *this = Model{};
    return;
  }
  if (v.size() != Options + features + squares)
    throw std::invalid_argument("model shape");
  for (int n : v)
    if (n > 2000 || n < -2000)
      throw std::invalid_argument("model range");
  if (v[QDepth] < 0 || v[QDepth] > 16 || v[LateStart] < 1 || v[LMR] < 0 ||
      v[LMR] > 2)
    throw std::invalid_argument("search settings");
  enabled = true;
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

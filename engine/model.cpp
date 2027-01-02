#include "model.hpp"
#include <algorithm>
#include <bit>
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

// Both feature passes use the distances to the opposing general.
struct Distance {
  uint8_t dx, dy;
};
constexpr auto distances = [] {
  std::array<std::array<Distance, 90>, 90> table{};
  for (int k = 0; k < 90; ++k)
    for (int i = 0; i < 90; ++i) {
      int x = i % 9 - k % 9, y = i / 9 - k / 9;
      table[k][i] = {uint8_t(x < 0 ? -x : x), uint8_t(y < 0 ? -y : y)};
    }
  return table;
}();

// Keep the original traversal order. The intermediate square matters
// only for a horse leg or an elephant eye. Check occupancy at evaluation.
template <int N> struct Steps {
  struct Target {
    uint8_t to, block;
  };
  Target moves[N];
  uint8_t count = 0;

  constexpr void add(int i, int dx, int dy) {
    if (on(i % 9 + dx, i / 9 + dy))
      moves[count++] = {uint8_t(i + dx + 9 * dy),
                        uint8_t(i + dx / 2 + 9 * (dy / 2))};
  }
};

constexpr auto jumps = [] {
  std::array<Steps<8>, 90> table{};
  for (int i = 0; i < 90; ++i)
    for (const auto &[dx, dy] : horse)
      table[i].add(i, dx, dy);
  return table;
}();

template <class Visit>
void jump(const Position &p, int i, Visit visit) {
  const auto &row = jumps[i];
  for (int j = 0; j < row.count; ++j)
    if (!p.piece[row.moves[j].block])
      visit(row.moves[j].to);
}

// Pawns, advisors, elephants and generals (types 3–6) have at most
// four destinations each, fixed by the side, palace and river.
constexpr auto steps = [] {
  std::array<std::array<std::array<Steps<4>, 90>, 4>, 2> table{};
  for (int u = 0; u < 2; ++u)
    for (int i = 0; i < 90; ++i) {
      const int x = i % 9, y = i / 9;
      const int step = u ? -1 : 1, adv = u ? 9 - y : y;
      auto add = [&](int t, int dx, int dy) {
        table[u][t - 3][i].add(i, dx, dy);
      };
      auto palace = [&](int dx, int dy) {
        return adv + step * dy <= 2 && x + dx >= 3 && x + dx <= 5;
      };
      add(3, 0, step);
      if (adv >= 5) {
        add(3, 1, 0);
        add(3, -1, 0);
      }
      for (int dx : {-1, 1})
        for (int dy : {-1, 1}) {
          if (palace(dx, dy))
            add(4, dx, dy);
          if (adv + step * dy * 2 <= 4)
            add(5, dx * 2, dy * 2);
        }
      for (int j = 0; j < 4; ++j)
        if (palace(files[j], ranks[j]))
          add(6, files[j], ranks[j]);
    }
  return table;
}();

constexpr int piece_bin(int t, int y, int file) {
  return t * 50 + y * 5 + std::min(file, 8 - file);
}

template <class Visit>
void for_each_piece(const Position &p, Visit visit) {
  for (int r = 0; r < 10; ++r)
    for (unsigned row = p.ranks[r]; row; row &= row - 1) {
      int f = std::countr_zero(row);
      visit(9 * r + f, f, r);
    }
}

// For each crossed attacker, score the exposed wing positively and the
// opposite wing negatively. Mirroring reverses both gap and file signs.
int wing_score(const Position &p, const std::array<int, wing_bins> &table) {
  int sum = 0;
  for (Side us : {Red, Black}) {
    const char *back = p.piece.data() + (us == Red ? 81 : 0);
    char a = us == Red ? 'a' : 'A', b = us == Red ? 'b' : 'B';
    int advisor = (back[3] == a) - (back[5] == a);
    int elephant = (back[2] == b) - (back[6] == b);
    if (!advisor && !elephant)
      continue;
    for (int y = 5; y < 10; ++y) {
      int r = us == Red ? y : 9 - y;
      for (unsigned row = p.ranks[r] & ~(1u << 4); row; row &= row - 1) {
        int f = std::countr_zero(row);
        char c = p.piece[9 * r + f];
        if ((c >= 'a') != (us == Black))
          continue;
        int t = kind(c);
        if (t >= 4)
          continue;
        int k = 2 * t + (y >= 7);
        int sign = (us == Red) == (f > 4) ? 1 : -1;
        sum += sign * (advisor * table[k] + elephant * table[k + 8]);
      }
    }
  }
  return sum;
}

struct Material {
  int counts[2][7]{}, major = 0;
  struct Piece {
    int square, side, type, bin;
  };
  Piece list[32];
  int n = 0;
  // Nonempty mobility targets, in piece order. Each side has at most
  // two rooks, two cannons (four rays each) and two horses (eight jumps).
  uint8_t targets[64], end[32];

  int balance_index(Side us) const {
    const auto &own = counts[us], &opp = counts[other(us)];
    const int officers = 5 * own[0] + own[1] + own[2];
    return 5 * (3 * officers + std::min(2, own[3])) + opp[4] + opp[5];
  }

  int force(Side side) const {
    const auto &c = counts[side];
    return std::min(4, 2 * c[0] + c[1] + c[2]);
  }

  int scale_index(Side ahead) const {
    return 3 * (5 * force(ahead) + force(other(ahead))) +
           std::min(2, counts[ahead][3]);
  }

  int phase_score(const std::array<int, phase_bins> &table) const {
    const int red = force(Red), black = force(Black);
    const int r = 7 * (5 * red + black), b = 7 * (5 * black + red);
    int score = 0;
    for (int t = 0; t < 7; ++t)
      score += counts[Red][t] * table[r + t] - counts[Black][t] * table[b + t];
    return score;
  }

  void record(int i, int side, int t, int index) {
    ++counts[side][t];
    major += t == 0 ? 2 : t <= 2;
    list[n++] = {i, side, t, index};
  }
};

template <bool related, class Add>
void terms(const Position &p, Material &material, bool mobility, bool tactical,
           Add add) {
  const auto &b = p.piece;
  int used = 0;
  for_each_piece(p, [&](int i, int f, int r) {
    char c = b[i];
    int side = c >= 'a', sign = side ? -1 : 1;
    int t = kind(c), y = side ? 9 - r : r;
    int index = piece_bin(t, y, f);
    if constexpr (related)
      material.record(i, side, t, index);
    else
      ++material.counts[side][t];
    add(index, sign);
    add(350 + t, sign);
    int enemy = p.king[1 - side];
    const auto d = distances[enemy][i];
    int dist = d.dx + d.dy;
    if (t <= 2)
      add(357 + t, sign * std::max(0, 7 - dist));
    if (t == 3 && y >= 5) {
      add(360, sign * std::max(0, 5 - dist));
      if (f < 8 && b[i + 1] == c)
        add(361, sign);
    }
    if (!mobility || t > 2)
      return;
    int freedom = 0;
    auto attack = [&](int dst) {
      if (!b[dst]) {
        ++freedom;
        return;
      }
      if constexpr (related)
        material.targets[used++] = dst;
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
      jump(p, i, attack);
    } else {
      p.rays(i, [&](int a, int b, int space, int) {
        freedom += space;
        int dst = t == 0 ? a : b;
        if (dst >= 0)
          attack(dst);
      });
    }
    if constexpr (related)
      material.end[material.n - 1] = used;
    add(362 + t, sign * (freedom - (t == 0 ? 8 : 4)));
    if (freedom < 2)
      add(365 + t, sign);
  });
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
// Geometric control ignores pins. A cannon controls destinations beyond
// its screen, whereas its ordinary non-capturing moves stop before it.
constexpr int tier[] = {5, 3, 4, 1, 2, 2, 6};

template <bool include_empty, class Visit>
void control(const Position &p, int i, int t, Visit visit, int from = -1) {
  const auto &b = p.piece;
  if (t == 0 || t == 2) {
    if constexpr (include_empty) {
      int x = i % 9, y = i / 9;
      for (int j = 0; j < 4; ++j) {
        int screens = t == 2;
        for (int f = x + files[j], r = y + ranks[j]; on(f, r);
             f += files[j], r += ranks[j]) {
          int dst = r * 9 + f;
          if (!screens)
            visit(dst);
          if (b[dst]) {
            if (!screens)
              break;
            --screens;
          }
        }
      }
    } else {
      p.rays(i, [&](int a, int next, int, int) {
        int dst = t == 0 ? a : next;
        if (dst >= 0)
          visit(dst);
      });
    }
  } else if (t == 1) {
    jump(p, i, [&](int to) {
      if (include_empty || b[to])
        visit(to);
    });
  } else {
    // For a hypothetical quiet move the piece is still at its source.
    const bool black = b[from < 0 ? i : from] >= 'a';
    const auto &row = steps[black][t - 3][i];
    for (int j = 0; j < row.count; ++j) {
      auto [to, eye] = row.moves[j];
      if ((include_empty || b[to]) && (t != 5 || !b[eye]))
        visit(to);
    }
  }
}

// In the deployed lower triangle each row has a fixed number of products.
// Row six (general) still needs all six. Column six counts partners.
template <bool deployed, int t = 0, class Add>
void material_rows(const Material &material, Add add) {
  const auto &counts = material.counts;
  const int red = counts[Red][t], black = counts[Black][t];
  for (int a = 0; a < (deployed ? t : 6); ++a)
    add(350 + t * 7 + a, red * counts[Black][a] - black * counts[Red][a]);
  add(350 + t * 7 + 6, (red > 1 ? red : 0) - (black > 1 ? black : 0));
  if constexpr (t < 6)
    material_rows<deployed, t + 1>(material, add);
}

// Count each side's geometric attacks before comparing the full counts.
// The fourth feature (a cheaper attacker) depends on the target's type.
constexpr auto control_flags = [] {
  std::array<std::array<uint8_t, 17>, 17> flags{};
  for (int own = 0; own <= 16; ++own)
    for (int opp = 0; opp <= 16; ++opp)
      flags[own][opp] = (own > 0) | ((!own && opp) << 1) |
                        ((opp > own) << 2) | ((own >= 2) << 4) |
                        ((opp >= 2) << 5);
  return flags;
}();

// Red-centric signed features. Only construct the dependency groups with
// nonzero weights when evaluating a deployed model.
template <bool deployed, class Add, class Support>
void relations_for(const Position &p, const Material &material, int mask,
                   bool mobility, Add add, Support support) {
  const auto &b = p.piece;
  const auto &[counts, major, list, n, targets, end] = material;
  int next = 0;
  // At most 16 friendly attackers per square, with costs up to 20.
  uint8_t ctrl[2][90]{}, cheapest[2][90];
  constexpr uint8_t cost[] = {9, 4, 5, 1, 2, 2, 20};
  // An unattacked square has a cost above all seven piece values.
  for (auto &side : cheapest)
    std::fill_n(side, 90, 21);
  if (mask & 2)
    material_rows<deployed>(material, add);
  for (int k = 0; k < n; ++k) {
    auto [i, u, t, index] = list[k];
    char c = b[i];
    int v = 1 - u, sgn = u ? -1 : 1;
    int x = i % 9, y = i / 9, adv = u ? 9 - y : y, step = u ? -1 : 1;
    if ((mask & 1) && major <= 8)
      add(index, sgn);
    const int enemy = p.king[v];
    const auto [dx, dy] = distances[enemy][i];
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
        if (adv >= 5 && adv < 9 && !dy)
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
      ++ctrl[u][j];
      cheapest[u][j] = std::min(cheapest[u][j], cost[t]);
      add(((b[j] >= 'a') == u ? 399 : 448) + 7 * t + kind(b[j]), sgn);
    };
    if (mobility && t <= 2) {
      while (next < end[k])
        hit(targets[next++]);
    } else
      control<false>(p, i, t, hit);
  }
  if (mask & 4)
    for (int k = 0; k < n; ++k) {
      const auto &piece = list[k];
      int i = piece.square, u = piece.side, t = piece.type, sgn = u ? -1 : 1;
      int own = ctrl[u][i], opp = ctrl[1 - u][i];
      bool cheaper = cheapest[1 - u][i] < cost[t];
      if constexpr (deployed) {
        support(t, control_flags[own][opp] | (cheaper << 3), sgn);
      } else {
        add(546 + t, sgn * (own > 0));
        add(553 + t, sgn * (!own && opp));
        add(560 + t, sgn * (opp > own));
        add(567 + t, sgn * cheaper);
        add(574 + t, sgn * (own >= 2));
        add(581 + t, sgn * (opp >= 2));
      }
    }
}
} // namespace
void QuietMap::prepare(const Position &p) {
  friends.fill(0);
  enemy.fill(0);
  for_each_piece(p, [&](int i, int, int) {
    char c = p.piece[i];
    int t = kind(c);
    if ((c >= 'a') == (p.turn == Black))
      control<true>(p, i, t, [&](int j) { ++friends[j]; });
    else
      control<true>(p, i, t, [&](int j) {
        if (!enemy[j] || tier[t] < enemy[j])
          enemy[j] = tier[t];
      });
  });
}

std::array<int, 2> QuietMap::safety(const Position &p, Move m) const {
  const int t = kind(p.piece[m.from]);
  // Every legal quiet mover except a cannon controls its own destination.
  // Subtract that contribution. Other rays and legs use the original board.
  return {14 * t + 2 * enemy[m.from] + (friends[m.from] > 0),
          98 + 14 * t + 2 * enemy[m.to] + (friends[m.to] > (t != 2))};
}

static std::array<int, 3> contact_ranks(const Position &p, Move m) {
  int t = kind(p.piece[m.from]);
  int first = 0, second = 0, support = 0;
  // The source is now empty. For a horse or elephant it cannot be a
  // blocking leg or eye on any move from the new square.
  auto hit = [&](int j) {
    if (j == m.from)
      return;
    char target = p.piece[j];
    int rank = tier[kind(target)];
    if ((target >= 'a') == (p.turn == Black))
      support = std::max(support, rank);
    else if (rank > first) {
      second = first;
      first = rank;
    } else
      second = std::max(second, rank);
  };
  if (t == 0 || t == 2) {
    const int x = m.to % 9, y = m.to / 9;
    auto line = [&](int i, unsigned mask, int base, int stride) {
      const auto &r = Position::lines[1024 * i + mask];
      auto offer = [&](Position::Ray ray) {
        int at = t == 0 ? ray.first : ray.second;
        if (at != 10)
          hit(base + stride * at);
      };
      offer(r.pos);
      offer(r.neg);
    };
    // Along the move, clear the source. On the perpendicular line this
    // clears the destination, which was already empty.
    line(x, p.ranks[y] & ~(1u << (m.from % 9)), 9 * y, 1);
    line(y, p.files[x] & ~(1u << (m.from / 9)), x, 9);
  } else
    control<false>(p, m.to, t, hit, m.from);
  return {first, second, support};
}

bool attacks_major(const Position &p, Move m) {
  // The moving piece might give check directly, or uncover a different
  // checker. Ignore the general and look for a rook, cannon or horse.
  auto [first, second, support] = contact_ranks(p, m);
  return (first == tier[6] ? second : first) >= tier[1];
}

std::array<int, 2> contacts(const Position &p, Move m) {
  int t = kind(p.piece[m.from]);
  auto [first, second, support] = contact_ranks(p, m);
  return {196 + 49 * t + 7 * first + second, 539 + 7 * t + support};
}
std::array<int, relations> describe(const Position &p) {
  std::array<int, relations> x{};
  Material material;
  for_each_piece(p, [&](int i, int f, int r) {
    int side = p.piece[i] >= 'a', t = kind(p.piece[i]);
    material.record(i, side, t, piece_bin(t, side ? 9 - r : r, f));
  });
  relations_for<false>(p, material, 15, false, [&](int i, int a) { x[i] += a; },
                       nullptr);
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
  return piece_bin(kind(c), c >= 'a' ? 9 - i / 9 : i / 9, i % 9);
}
std::array<int, features> extract(const Position &p) {
  std::array<int, features> v{};
  Material material;
  terms<false>(p, material, true, true, [&](int k, int x) { v[k] += x; });
  return v;
}
std::array<int, 2> balance_indices(const Position &p) {
  Material material;
  for_each_piece(p, [&](int i, int, int) {
    char c = p.piece[i];
    ++material.counts[c >= 'a'][kind(c)];
  });
  return {material.balance_index(Red), material.balance_index(Black)};
}
int Model::score(const Position &p) const {
  int sum = 0;
  Material material;
  auto add = [&](int k, int x) { sum += x * weights[k]; };
  if (active) {
    // With geometric control enabled, hit() also scores the tactical terms.
    terms<true>(p, material, opt[Mobility], opt[Tactical] && !(active & 4), add);
    relations_for<true>(
        p, material, active, opt[Mobility],
        [&](int k, int x) { sum += interaction[k] * x; },
        [&](int t, int flags, int sign) { sum += sign * control_scores[t][flags]; });
  } else
    terms<false>(p, material, opt[Mobility], opt[Tactical], add);
  if (use_balance)
    sum += balance[material.balance_index(Red)] -
           balance[material.balance_index(Black)];
  if (use_phase)
    sum += material.phase_score(phase);
  if (use_wing)
    sum += wing_score(p, wing);
  // Pick the stronger side from the corrected red-centric score.
  // The same board must give opposite values for opposite turns.
  if (use_scale) {
    int delta = scale[material.scale_index(sum < 0 ? Black : Red)];
    sum = int(int64_t(sum) * (256 + delta) / 256);
  }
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
      -order_limit, order_limit);
}
void Model::set(const std::vector<int> &v) {
  if (v.empty()) {
    *this = Model{};
    return;
  }
  if (v.size() != v4size && v.size() != v5size && v.size() != v6size &&
      v.size() != v7size && v.size() != v8size && v.size() != v9size &&
      v.size() != v10size && v.size() != v11size && v.size() != v12size &&
      v.size() != v13size && v.size() != v14size && v.size() != v15size &&
      v.size() != v16size && v.size() != v17size && v.size() != v18size)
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
        t[QuietTail] < 0 || t[QuietTail] > 64 || t[QCount] < 0 || t[QCount] > 2)
      throw std::invalid_argument("search tuning");
  }
  if (v.size() >= v7size) {
    auto e = v.begin() + v6size;
    if (e[MateProbe] < NoProbe || e[MateProbe] > SwitchAfterAnyEvasion ||
        e[SearchedPenalty] < 0 || e[SearchedPenalty] > 1)
      throw std::invalid_argument("search experiment");
  }
  if (v.size() >= v8size) {
    auto s = v.begin() + v7size;
    if (s[CaptureReduction] < 0 || s[CaptureReduction] > 3 ||
        s[QuietCount] < 0 || s[QuietCount] > 3)
      throw std::invalid_argument("search selectivity");
  }
  if (v.size() >= v11size && v[v10size] != 0 && v[v10size] != 1)
    throw std::invalid_argument("root pvs");
  if (v.size() >= v12size &&
      std::any_of(v.begin() + v11size, v.begin() + v12size,
                  [](int n) { return n < -256 || n > 256; }))
    throw std::invalid_argument("material scale");
  if (v.size() >= v14size &&
      (v[v13size] < 0 || v[v13size] > 3 ||
       v[v13size + 1] < 0 || v[v13size + 1] > 2))
    throw std::invalid_argument("scout settings");
  if (v.size() >= v16size && (v[v15size] < -64 || v[v15size] > 64))
    throw std::invalid_argument("tempo");
  if (v.size() >= v17size && (v[v16size] < 0 || v[v16size] > 64))
    throw std::invalid_argument("continuation rate");
  if (v.size() >= v18size) {
    // Each side starts with two rooks, horses and cannons plus five pawns.
    const int threshold = v[v17size], discount = v[v17size + 1];
    if ((threshold || discount) &&
        (threshold < 1 || threshold > 22 || discount < 1 || discount > v[v15size]))
      throw std::invalid_argument("tempo discount");
  }
  *this = Model{};
  enabled = true;
  if (v.size() >= v16size)
    tempo = v[v15size];
  if (v.size() >= v17size)
    continuation_rate = v[v16size];
  if (v.size() >= v18size) {
    tempo_threshold = v[v17size];
    tempo_discount = v[v17size + 1];
  }
  root_pvs = v.size() >= v11size && v[v10size];
  if (v.size() >= v12size) {
    std::copy_n(v.begin() + v11size, scale_bins, scale.begin());
    use_scale = std::any_of(scale.begin(), scale.end(),
                            [](int n) { return n != 0; });
  }
  if (v.size() >= v15size) {
    std::copy_n(v.begin() + v14size, wing_bins, wing.begin());
    use_wing = std::any_of(wing.begin(), wing.end(),
                           [](int n) { return n != 0; });
  }
  if (v.size() >= v14size) {
    scout_depth = v[v13size];
    guard_reduction = v[v13size + 1];
  }
  if (v.size() >= v13size) {
    std::copy_n(v.begin() + v12size, phase_bins, phase.begin());
    use_phase = std::any_of(phase.begin(), phase.end(),
                            [](int n) { return n != 0; });
  }
  if (v.size() != v4size) {
    auto it = v.begin() + v4size;
    std::copy_n(it, Methods, use.begin());
    it += Methods;
    std::copy_n(it, relations, interaction.begin());
    it += relations;
    std::copy_n(it, squares, source.begin());
    it += squares;
    std::copy_n(it, direction_bins, directions.begin());
    // X(t,a) = -X(a,t) for the six non-general types. Fold before
    // computing the active mask so a symmetric table needs no work.
    for (int t = 0; t < 6; ++t) {
      interaction[350 + 7 * t + t] = 0;
      for (int a = 0; a < t; ++a) {
        auto &upper = interaction[350 + 7 * a + t];
        interaction[350 + 7 * t + a] -= upper;
        upper = 0;
      }
    }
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
    if (v.size() >= v7size)
      std::copy_n(v.begin() + v6size, ExperimentSize, experiment.begin());
    if (v.size() >= v8size)
      std::copy_n(v.begin() + v7size, SelectivitySize, selectivity.begin());
    if (v.size() >= v10size) {
      std::copy_n(v.begin() + v9size, balance_bins, balance.begin());
      use_balance = std::any_of(balance.begin(), balance.end(),
                                [](int n) { return n != 0; });
    }
    if (v.size() >= v9size) {
      std::copy_n(v.begin() + v8size, context_bins, context.begin());
      auto used = [](int n) { return n != 0; };
      auto split = context.begin() + safety_bins;
      safety_order = std::any_of(context.begin(), split, used);
      contact_order = std::any_of(split, context.end(), used);
    }
  }
  std::copy_n(v.begin(), Options, opt.begin());
  std::copy_n(v.begin() + Options, features, weights.begin());
  std::copy_n(v.begin() + Options + features, squares, policy.begin());
  // Each subset adds its lowest set bit to a previously computed sum.
  if (active & 4)
    for (int t = 0; t < 7; ++t)
      for (unsigned bits = 1; bits < 64; ++bits)
        control_scores[t][bits] =
            control_scores[t][bits & (bits - 1)] +
            interaction[546 + 7 * std::countr_zero(bits) + t];
  // Rooks, horses and cannons use the same occupied targets for mobility
  // and control. Fold their five tactical bonuses into the control weights
  // only when the input model already requests that group.
  if ((active & 4) && opt[Mobility] && opt[Tactical]) {
    for (int t = 0; t < 3; ++t) {
      for (int j = 0; j < 3; ++j) {
        interaction[399 + 7 * t + j] += weights[372];
        interaction[448 + 7 * t + j] += weights[373 + j];
      }
      interaction[448 + 7 * t + 6] += weights[376];
    }
  }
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

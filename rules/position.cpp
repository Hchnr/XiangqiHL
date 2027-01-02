#include "game.hpp"
#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace xq {
namespace {
constexpr int sq(int f, int r) { return r * 9 + f; }
constexpr int file(int i) { return i % 9; }
constexpr int rank(int i) { return i / 9; }
constexpr bool on(int f, int r) { return f >= 0 && f < 9 && r >= 0 && r < 10; }
constexpr bool crossed(Side s, int r) { return s == Red ? r >= 5 : r <= 4; }
constexpr bool palace(Side s, int f, int r) {
  return f >= 3 && f <= 5 && (s == Red ? r <= 2 : r >= 7);
}
constexpr Side color(char p) { return p >= 'a' ? Black : Red; }
char type(char p) { return p >= 'a' ? p - 32 : p; }
constexpr int straight[][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
constexpr int diag[][2] = {{1, 1}, {-1, 1}, {1, -1}, {-1, -1}};
constexpr int horse[][2] = {{1, 2}, {-1, 2}, {1, -2}, {-1, -2},
                            {2, 1}, {-2, 1}, {2, -1}, {-2, -1}};

bool force_piece(char c) {
  switch (type(c)) {
  case 'R':
  case 'C':
  case 'N':
  case 'P':
    return true;
  default:
    return false;
  }
}
// A cheap additive placement fingerprint. Every hit checks the entire board.
constexpr uint64_t token(int i, char c) {
  auto x = (uint64_t(i) * 128 + static_cast<unsigned>(c) + 1) *
           0x9e3779b97f4a7c15ULL;
  return (x ^ (x >> 32)) * 0xd6e8feb86659fd93ULL;
}
void relocate(Position &b, Move m) {
  b.ranks[m.from / 9] &= ~(1u << (m.from % 9));
  b.files[m.from % 9] &= ~(1u << (m.from / 9));
  b.occupy(m.to);
  char p = b.piece[m.from];
  if (type(p) == 'K')
    b.king[color(p)] = m.to;
  b.piece[m.to] = p;
  b.piece[m.from] = 0;
  b.id[m.to] = b.id[m.from];
  b.id[m.from] = 0;
}

// A move can uncover a rook, cannon or flying general along a rank/file,
// or free a horse's leg on a diagonal neighbour of the general. A quiet
// destination can also supply a cannon screen. Captures keep that square
// occupied. The general's own square is always marked.
constexpr auto sensitive = [] {
  std::array<std::array<bool, 90>, 90> result{};
  for (int k = 0; k < 90; ++k)
    for (int i = 0; i < 90; ++i) {
      int dx = file(i) - file(k), dy = rank(i) - rank(k);
      result[k][i] = !dx || !dy || (dx * dx == 1 && dy * dy == 1);
    }
  return result;
}();

// In a batch of quiet checks we can narrow the candidates once per
// position. Only a horse can check from off the general's rank and file.
// Any piece can serve as a cannon screen or uncover a check.
enum CheckMask { Uncover = 1, Line = 2, Knight = 4, Pawn = 8, Screen = 16 };
constexpr auto check_squares = [] {
  std::array<std::array<uint8_t, 90>, 90> out{};
  for (int k = 0; k < 90; ++k)
    for (int i = 0; i < 90; ++i) {
      int dx = file(i) - file(k), dy = rank(i) - rank(k);
      int d = dx * dx + dy * dy;
      out[k][i] = (!dx || !dy ? Line : 0) | (d == 5 ? Knight : 0) |
                  (d == 2 ? Uncover : 0) | (d == 1 ? Pawn : 0);
    }
  return out;
}();

constexpr auto check_types = [] {
  std::array<uint8_t, 128> out{};
  out['R'] = out['r'] = out['C'] = out['c'] = out['K'] = out['k'] = Line;
  out['N'] = out['n'] = Knight;
  out['P'] = out['p'] = Pawn;
  return out;
}();

// Keep the possible discoveries and cannon screens around one general.
// Also mark its own square: a moving general must always be checked.
auto check_mask(const Position &p, Side victim) {
  const int k = p.king[victim];
  auto mask = check_squares[k];
  mask[k] = Uncover;
  p.rays(k, [&](int a, int b, int space, int step) {
    // Only the first two blockers can uncover a line attack. With no
    // second piece there is nothing to uncover on this ray.
    if (a >= 0 && b >= 0)
      mask[a] = mask[b] = Uncover;
    if (a >= 0 && p.piece[a] == (victim == Black ? 'C' : 'c'))
      for (int i = 1; i <= space; ++i)
        mask[k + i * step] |= Screen;
  });
  return mask;
}

// Return one checking piece on this ray. In double check every legal
// reply must still neutralize this attacker.
int ray_checker(const Position &p, Side victim, int a, int b, int space,
                int step) {
  if (a < 0)
    return -1;
  const char offset = victim == Red ? 32 : 0;
  const bool vertical = std::abs(step) == 9;
  char t = p.piece[a];
  if (t == 'R' + offset || (t == 'K' + offset && vertical) ||
      (t == 'P' + offset && !space &&
       (!vertical || step == (victim == Red ? 9 : -9))))
    return a;
  return b >= 0 && p.piece[b] == 'C' + offset ? b : -1;
}

bool can_check(int k, Move m) {
  return sensitive[k][m.from] || (check_squares[k][m.to] & (Line | Knight));
}

bool attacked_if_moved(const Position &p, Side victim, Move m) {
  auto b = p;
  relocate(b, m);
  return b.attacked(victim);
}

bool exposes_general(const Position &p, Side mover, bool checked, Move m) {
  const auto &near = sensitive[p.king[mover]];
  if (!checked && !near[m.from] && (p.piece[m.to] || !near[m.to]))
    return false;
  return attacked_if_moved(p, mover, m);
}

template <bool captures = false, class Emit>
void generate(const Position &b, int from, Emit emit) {
  int x = file(from), y = rank(from);
  Side us = color(b.piece[from]);
  auto add = [&](int f, int r) {
    if (!on(f, r))
      return;
    int dst = sq(f, r);
    char p = b.piece[dst];
    if (captures && !p)
      return;
    if (!p || (color(p) != us && type(p) != 'K'))
      emit(Move{from, dst});
  };
  char t = type(b.piece[from]);
  switch (t) {
  case 'R':
  case 'C':
    b.rays(from, [&](int first, int second, int space, int step) {
      if constexpr (!captures)
        for (int k = 1; k <= space; ++k)
          emit(Move{from, from + step * k});
      int to = t == 'C' ? second : first;
      if (to >= 0 && color(b.piece[to]) != us && type(b.piece[to]) != 'K')
        emit(Move{from, to});
    });
    break;
  case 'N':
    for (const auto &[a, d] : horse)
      if (on(x + a, y + d) && !b.piece[sq(x + a / 2, y + d / 2)])
        add(x + a, y + d);
    break;
  case 'B':
    for (const auto &[a, d] : diag)
      if (on(x + 2 * a, y + 2 * d) && !crossed(us, y + 2 * d) &&
          !b.piece[sq(x + a, y + d)])
        add(x + 2 * a, y + 2 * d);
    break;
  case 'K':
    for (const auto &[a, d] : straight)
      if (palace(us, x + a, y + d))
        add(x + a, y + d);
    break;
  case 'A':
    for (const auto &[a, d] : diag)
      if (palace(us, x + a, y + d))
        add(x + a, y + d);
    break;
  case 'P':
    add(x, y + (us == Red ? 1 : -1));
    if (crossed(us, y)) {
      add(x + 1, y);
      add(x - 1, y);
    }
    break;
  }
}

template <bool captures, class Emit>
void generate_side(const Position &p, Side mover, Emit emit) {
  p.each_occupied([&](int i) {
    if (color(p.piece[i]) == mover)
      generate<captures>(p, i, emit);
  });
}
} // namespace

const std::array<Position::Rays, 10240> Position::lines = [] {
  std::array<Position::Rays, 10240> out{};
  for (int j = 0; j < 10; ++j)
    for (int m = 0; m < 1024; ++m) {
      auto scan = [&](int d) {
        Ray r{10, 10, 0};
        for (int k = j + d; k >= 0 && k < 10; k += d) {
          if (m & (1 << k)) {
            if (r.first < 10) {
              r.second = k;
              break;
            }
            r.first = k;
          } else if (r.first == 10)
            ++r.space;
        }
        return r;
      };
      out[j * 1024 + m] = {scan(1), scan(-1)};
    }
  return out;
}();

Move Move::parse(std::string_view s) {
  auto decode = [](char f, char r) {
    if (!on(f - 'a', r - '0'))
      throw std::invalid_argument("bad UCI square");
    return sq(f - 'a', r - '0');
  };
  if (s.size() != 4)
    throw std::invalid_argument("expected UCI move");
  return {decode(s[0], s[1]), decode(s[2], s[3])};
}
std::string Move::uci() const {
  return {char('a' + file(from)), char('0' + rank(from)), char('a' + file(to)),
          char('0' + rank(to))};
}

Position Position::parse(std::string_view fen) {
  Position b;
  std::istringstream in{std::string(fen)};
  std::string ranks, side, flags, ep, tail;
  if (!(in >> ranks >> side) || (side != "w" && side != "b"))
    throw std::invalid_argument("bad FEN side");
  if (in >> flags) {
    if (!(in >> ep >> b.clock >> b.fullmove) || flags != "-" || ep != "-" ||
        in >> tail || b.clock < 0 || b.clock > 120 || b.fullmove < 1 ||
        b.fullmove > 100000000)
      throw std::invalid_argument("bad FEN metadata");
  }
  b.turn = side == "w" ? Red : Black;
  b.king = {-1, -1};
  std::array<int, 128> counts{};
  std::array<std::array<bool, 9>, 2> home_pawn{};
  int f = 0, r = 9;
  for (char p : ranks) {
    if (p == '/') {
      if (f != 9 || r == 0)
        throw std::invalid_argument("wrong FEN dimensions");
      --r;
      f = 0;
    } else if (p >= '1' && p <= '9')
      f += p - '0';
    else {
      if (!on(f, r) ||
          std::string_view("rnbakcpRNBAKCP").find(p) == std::string_view::npos)
        throw std::invalid_argument("bad FEN piece");
      const int y = color(p) == Red ? r : 9 - r;
      const char t = type(p);
      if (++counts[static_cast<unsigned char>(p)] > (t == 'P' ? 5 : 2))
        throw std::invalid_argument("too many pieces");
      if (t == 'A' && !(palace(color(p), f, r) && ((f + y) % 2 == 1)))
        throw std::invalid_argument("bad guard square");
      if (t == 'B' && !(((y == 0 || y == 4) && (f == 2 || f == 6)) ||
                        (y == 2 && f % 4 == 0)))
        throw std::invalid_argument("bad elephant square");
      if (t == 'P' && y < 5) {
        if (y < 3 || f % 2 || home_pawn[color(p)][f])
          throw std::invalid_argument("bad soldier square");
        home_pawn[color(p)][f] = true;
      }
      int i = sq(f, r);
      if (type(p) == 'K') {
        if (b.king[color(p)] != -1 || !palace(color(p), f, r))
          throw std::invalid_argument("bad general");
        b.king[color(p)] = i;
      }
      b.occupy(i);
      b.piece[i] = p;
      b.placement ^= token(i, p);
      ++b.pieces;
      b.attackers += force_piece(p);
      b.id[i] = static_cast<uint8_t>(i + 1);
      ++f;
    }
  }
  if (r || f != 9 || b.king[Red] < 0 || b.king[Black] < 0)
    throw std::invalid_argument("incomplete FEN");
  if (b.attacked(other(b.turn)))
    throw std::invalid_argument("nonmoving general is in check");
  b.in_check = b.attacked(b.turn);
  return b;
}

std::string Position::fen() const {
  std::string ranks;
  for (int y = 9; y >= 0; --y) {
    int blanks = 0;
    for (int x = 0; x < 9; ++x) {
      char p = piece[sq(x, y)];
      if (!p) {
        ++blanks;
        continue;
      }
      if (blanks)
        ranks += char('0' + blanks);
      blanks = 0;
      ranks += p;
    }
    if (blanks)
      ranks += char('0' + blanks);
    if (y)
      ranks += '/';
  }
  return ranks + (turn == Red ? " w - - " : " b - - ") + std::to_string(clock) +
         " " + std::to_string(fullmove);
}

// Inspect rays outwards from the general. A pinned enemy still controls its
// geometric check squares. Legal recaptures for chase are tested separately.
bool Position::attacked(Side victim) const {
  const int y = rank(king[victim]);
  const int k = king[victim];
  const char offset = victim == Red ? 32 : 0;
  bool check = false;
  rays(k, [&](int a, int b, int space, int delta) {
    check |= ray_checker(*this, victim, a, b, space, delta) >= 0;
  });
  if (check)
    return true;
  // Both possible horses beyond a diagonal neighbour share its leg.
  // A general stays in the palace, so its file always has room for ±2.
  const char knight = 'N' + offset;
  auto from_rank = [&](int stride, bool deep) {
    for (int f : {-1, 1}) {
      int leg = k + stride + f;
      if (!piece[leg] && (piece[leg + f] == knight ||
                         (deep && piece[leg + stride] == knight)))
        return true;
    }
    return false;
  };
  return (y > 0 && from_rank(-9, y >= 2)) ||
         (y < 9 && from_rank(9, y <= 7));
}

bool Position::attacked_after(Move m, Side victim) const {
  if (victim == turn)
    return exposes_general(*this, victim, in_check, m);
  if (!can_check(king[victim], m))
    return false;
  return attacked_if_moved(*this, victim, m);
}

std::vector<Move> Position::legal(Side mover) const {
  std::vector<Move> moves;
  legal(mover, moves);
  return moves;
}

void Position::legal(Side mover, std::vector<Move> &moves) const {
  moves.clear();
  moves.reserve(64);
  generate_side<false>(*this, mover, [&](Move m) { moves.push_back(m); });
  // Chase analysis also calls legal() for the other side and on temporary
  // boards changed by relocate(), which does not maintain in_check.
  const bool checked = attacked(mover);
  if (checked) {
    // A non-general evasion must capture a checking piece, interpose on a
    // checking line or horse leg, or remove the screen of a checking cannon.
    const int k = king[mover];
    int screen = -1;
    bool line = false;
    std::array<bool, 90> target{};
    rays(k, [&](int a, int b, int space, int step) {
      if (line)
        return;
      int attacker = ray_checker(*this, mover, a, b, space, step);
      if (attacker < 0)
        return;
      if (attacker == b)
        screen = a;
      line = true;
      for (int i = attacker; i != k; i -= step)
        target[i] = true;
    });
    std::erase_if(moves, [&](Move m) {
      if (m.from != k && m.from != screen &&
          !(line ? target[m.to] : check_squares[k][m.to] & (Knight | Uncover)))
        return true;
      return attacked_if_moved(*this, mover, m);
    });
  } else {
    const auto mask = check_mask(*this, mover);
    std::erase_if(moves, [&](Move m) {
      if (!(mask[m.from] & Uncover) && !(mask[m.to] & Screen))
        return false;
      return attacked_if_moved(*this, mover, m);
    });
  }
}

bool Position::has_legal() const {
  bool found = false;
  auto try_piece = [&](int i) {
    generate(*this, i, [&](Move m) {
      if (!found && !exposes_general(*this, turn, in_check, m))
        found = true;
    });
    return found;
  };
  // Only existence matters. A general move often answers a check directly.
  if (in_check && try_piece(king[turn]))
    return true;
  // Probe the two home-side pawn ranks first. A forward step there
  // often supplies a legal witness. Move lists keep their board order.
  for (int r : {3, 4, 2, 1, 0, 5, 6, 7, 8, 9}) {
    const int y = turn == Red ? r : 9 - r;
    for (unsigned row = ranks[y]; row; row &= row - 1) {
      int i = sq(std::countr_zero(row), y);
      if (color(piece[i]) == turn && !(in_check && i == king[turn]) &&
          try_piece(i))
        return true;
    }
  }
  return false;
}

void Position::mark_threats(const std::array<int, 128> &cost,
                            std::array<bool, 90> &targets) const {
  // A legal position always leaves the nonmoving general safe. Check
  // for a pin only if the capture would mark a new valuable target.
  const Side enemy = other(turn);
  generate_side<true>(*this, enemy, [&](Move m) {
    if (!targets[m.to] &&
        cost[unsigned(piece[m.to])] > cost[unsigned(piece[m.from])] &&
        !exposes_general(*this, enemy, false, m))
      targets[m.to] = true;
  });
}

std::vector<Move> Position::tactical(bool &has_legal) const {
  std::vector<Move> moves;
  tactical(has_legal, moves);
  return moves;
}

void Position::tactical(bool &has_legal, std::vector<Move> &moves) const {
  moves.clear();
  moves.reserve(12);
  generate_side<true>(*this, turn, [&](Move m) { moves.push_back(m); });
  std::erase_if(moves, [&](Move m) {
    return exposes_general(*this, turn, in_check, m);
  });
  has_legal = !moves.empty() || this->has_legal();
}

std::vector<Move> Position::captures_and_checks(bool &has_legal) const {
  std::vector<Move> moves;
  captures_and_checks(has_legal, moves);
  return moves;
}

void Position::captures_and_checks(bool &has_legal,
                                   std::vector<Move> &moves) const {
  moves.clear();
  moves.reserve(12);
  const auto mask = check_mask(*this, other(turn));
  generate_side<false>(*this, turn, [&](Move m) {
    if (!piece[m.to]) {
      int direct = check_types[static_cast<unsigned char>(piece[m.from])];
      if (!(mask[m.from] & Uncover) && !(mask[m.to] & (direct | Screen)))
        return;
      if (!attacked_after(m, other(turn)))
        return;
    }
    if (!exposes_general(*this, turn, in_check, m))
      moves.push_back(m);
  });
  has_legal = !moves.empty() || this->has_legal();
}

Position Position::after(Move m) const {
  Position b = *this;
  b.apply(m);
  return b;
}

void Position::apply(Move m) noexcept {
  const Side mover = turn;
  const char victim = piece[m.to];
  placement ^= token(m.from, piece[m.from]) ^ token(m.to, piece[m.from]);
  if (victim) {
    placement ^= token(m.to, victim);
    --pieces;
    attackers -= force_piece(victim);
  }
  relocate(*this, m);
  turn = other(mover);
  fullmove += (mover == Black);
  in_check = can_check(king[turn], m) && attacked(turn);
  if (victim) {
    clock = 0;
    checks = {};
    exempt_reply = false;
  } else {
    const bool was_exempt = exempt_reply;
    exempt_reply = in_check && ++checks[mover] > 10;
    if (!was_exempt && !exempt_reply)
      ++clock;
  }
}

std::bitset<91> Position::chased(Side mover) const {
  std::bitset<91> targets;
  auto captures = legal(mover);
  auto replies = legal(other(mover));
  for (auto m : captures) {
    if (!piece[m.to])
      continue;
    char a = type(piece[m.from]), v = type(piece[m.to]);
    if (a == 'K' || a == 'P' ||
        (v == 'P' && !crossed(other(mover), rank(m.to))))
      continue;
    if (a == v && std::find(replies.begin(), replies.end(),
                            Move{m.to, m.from}) != replies.end())
      continue;
    bool exception =
        ((a == 'C' || a == 'N') && v == 'R') ||
        ((a == 'A' || a == 'B') && (v == 'N' || v == 'C' || v == 'R'));
    if (!exception) {
      auto b = *this;
      relocate(b, m);
      const auto retakes = b.legal(other(mover));
      if (std::any_of(retakes.begin(), retakes.end(),
                      [&](Move n) { return n.to == m.to; }))
        continue;
    }
    targets.set(id[m.to]);
  }
  return targets;
}

uint64_t perft(const Position &b, int depth) {
  if (depth < 0)
    throw std::invalid_argument("negative depth");
  if (!depth)
    return 1;
  auto moves = b.legal(b.turn);
  if (depth == 1)
    return moves.size();
  uint64_t n = 0;
  for (auto m : moves)
    n += perft(b.after(m), depth - 1);
  return n;
}
} // namespace xq

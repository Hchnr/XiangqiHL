#pragma once
#include <array>
#include <bit>
#include <bitset>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xq {
inline constexpr char start[] =
    "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1";
enum Side { Red, Black };
constexpr Side other(Side s) { return s == Red ? Black : Red; }
struct Move {
  int from, to;
  bool operator==(const Move &) const = default;
  static Move parse(std::string_view);
  std::string uci() const;
};

// a0 = 0, i9 = 89. IDs travel with pieces, but never enter the repetition key.
struct Position {
  std::array<char, 90> piece{};
  std::array<uint8_t, 90> id{};
  std::array<int, 2> king{};
  Side turn = Red;
  int clock = 0, fullmove = 1;
  std::array<int, 2> checks{};
  bool exempt_reply = false;
  bool in_check = false;
  // Derived fields for early exits. They never decide a repetition by hash.
  int pieces = 0, attackers = 0;
  uint64_t placement = 0;
  // Occupancy only, always refreshed by relocate(). Each byte of a ray
  // entry is a coordinate, with 10 denoting the edge of the board.
  std::array<uint16_t, 10> ranks{};
  std::array<uint16_t, 9> files{};
  void occupy(int i) {
    ranks[i / 9] |= 1u << (i % 9);
    files[i % 9] |= 1u << (i / 9);
  }
  // Scan occupied squares in the same order as the board array. Five
  // nine-bit ranks fit in a single word, including a completely full half.
  template <class Visit> void each_occupied(Visit visit) const {
    for (int r : {0, 5}) {
      uint64_t bits = ranks[r];
      for (int j = 1; j < 5; ++j)
        bits |= uint64_t(ranks[r + j]) << (9 * j);
      for (; bits; bits &= bits - 1)
        visit(r * 9 + std::countr_zero(bits));
    }
  }
  struct Ray {
    int8_t first, second, space;
  };
  struct Rays {
    Ray pos, neg;
  };
  static const std::array<Rays, 10240> lines;
  template <class F> void rays(int i, F fn) const {
    const int x = i % 9, y = i / 9;
    auto translate = [](int a, int base, int step) {
      return a == 10 ? -1 : base + a * step;
    };
    auto emit = [&](Ray a, int base, int step, int delta) {
      fn(translate(a.first, base, step), translate(a.second, base, step),
         int(a.space), delta);
    };
    // The horizontal line is one square shorter than a file.
    auto h = lines[x * 1024 + ranks[y]];
    if (h.pos.first == 10)
      --h.pos.space;
    emit(h.pos, 9 * y, 1, 1);
    emit(h.neg, 9 * y, 1, -1);
    const auto &v = lines[y * 1024 + files[x]];
    emit(v.pos, x, 9, 9);
    emit(v.neg, x, 9, -9);
  }
  static Position parse(std::string_view);
  std::string fen() const;
  bool attacked(Side victim) const;
  // Check after a pseudo-legal move by turn, using the current in_check.
  bool attacked_after(Move m, Side victim) const;
  // Overloads with an output vector replace its contents, retaining capacity.
  std::vector<Move> legal(Side mover) const;
  void legal(Side mover, std::vector<Move> &moves) const;
  // In quiet positions the search needs captures plus a legal-move witness.
  std::vector<Move> tactical(bool &has_legal) const;
  void tactical(bool &has_legal, std::vector<Move> &moves) const;
  // Mark our pieces that a cheaper opponent can legally capture.
  void mark_threats(const std::array<int, 128> &cost,
                    std::array<bool, 90> &targets) const;
  // In a quiet position, include quiet checks to probe immediate mates.
  std::vector<Move> captures_and_checks(bool &has_legal) const;
  void captures_and_checks(bool &has_legal, std::vector<Move> &moves) const;
  bool has_legal() const;
  Position after(Move) const; // caller supplies a legal move
  std::bitset<91> chased(Side mover) const;
  bool operator==(const Position &) const = default;

private:
  friend class Game;
  void apply(Move) noexcept;
};

struct Verdict {
  std::string result = "*", reason = "ongoing";
  int cycle_start = -1;
  std::array<std::string, 2> conduct{"", ""};
  bool operator==(const Verdict &) const = default;
};

class Game {
public:
  explicit Game(std::string_view fen = start);
  const Position &position() const { return history.back(); }
  const std::vector<Move> &moves() const { return path; }
  std::vector<Move> legal() const { return position().legal(position().turn); }
  Verdict verdict() const;
  void push(Move); // public boundary: reject illegal and post-terminal moves
  Move pop();
  bool operator==(const Game &) const = default;
  uint64_t verify_undo() const;

private:
  friend class Search;
  // The common non-terminal case needs no result or reason strings.
  std::optional<Verdict> adjudicate(bool has_legal) const;
  std::vector<Position> history;
  std::vector<Move> path;
  void advance(Move);
  Verdict cycle(int first) const;
};
uint64_t perft(const Position &, int depth);
} // namespace xq

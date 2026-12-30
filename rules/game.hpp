#pragma once
#include <array>
#include <bitset>
#include <cstdint>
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
  static Position parse(std::string_view);
  std::string fen() const;
  bool attacked(Side victim) const;
  std::vector<Move> legal(Side mover) const;
  // In quiet positions the search needs captures plus a legal-move witness.
  std::vector<Move> tactical(bool &has_legal) const;
  bool has_legal() const;
  Position after(Move) const; // caller supplies a legal move
  std::bitset<91> chased(Side mover) const;
  bool operator==(const Position &) const = default;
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
  Verdict adjudicate(bool has_legal) const;
  std::vector<Position> history;
  std::vector<Move> path;
  void advance(Move);
  Verdict cycle(int first) const;
};
uint64_t perft(const Position &, int depth);
} // namespace xq

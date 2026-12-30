#pragma once
#include "game.hpp"
#include <chrono>
#include <limits>
namespace xq {
constexpr int win = 30000, infinity = 32000;
struct Limits {
  uint64_t nodes = 0; // 0 means unlimited
  int depth = 64, millis = 0, multi = 1;
  bool prune = true, iterative = true, ordering = true, table = true,
       qsearch = true;
  Move only{-1, -1};
};
struct Line {
  int score = 0;
  std::vector<Move> pv;
  bool exact = true;
};
struct Report {
  uint64_t nodes = 0, qnodes = 0, hints = 0;
  int depth = 0;
  std::vector<Line> lines;
};
int evaluate(const Position &);

class Search {
public:
  explicit Search(int mib = 1);
  void clear();
  Report run(Game game, Limits limits);

private:
  using Clock = std::chrono::steady_clock;
  struct Entry {
    uint64_t key = 0;
    Move move{-1, -1};
  };
  std::vector<Entry> table;
  Limits opt;
  Report stats;
  Clock::time_point stop;
  std::vector<Move> previous;
  std::vector<Line> working;
  void visit(bool q);
  int solve(Game &, int depth, int ply, int alpha, int beta,
            std::vector<Move> &pv, bool follow);
};
} // namespace xq

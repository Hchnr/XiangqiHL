#pragma once
#include "model.hpp"
#include <chrono>
#include <deque>
#include <limits>
namespace xq {
constexpr int win = 30000, infinity = 32000;
struct Limits {
  uint64_t nodes = 0; // 0 means unlimited
  int depth = 64, millis = 0, multi = 1;
  bool prune = true, iterative = true, ordering = true, table = true,
       qsearch = true;
  Move only{-1, -1};
  bool fast_reply = false; // automatic game clock only
  int adaptive_cap = 0; // milliseconds after reserving clock overhead, 0 disables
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
  int adaptive_ms = 0;
};
int evaluate(const Position &);
int exchange(const Position &, Move);
int verify_exchange(const Position &);

class Search {
public:
  explicit Search(int mib = 1);
  void clear();
  void configure(const std::vector<int> &v) {
    model.set(v);
    clear();
  }
  Report run(Game game, Limits limits);

private:
  using Clock = std::chrono::steady_clock;
  struct Entry {
    uint64_t key = 0;
    Move move{-1, -1};
  };
  std::vector<Entry> table;
  // Pure static evaluation only. No scores from the search tree are cached.
  struct Cached {
    std::array<char, 90> board{};
    int red = 0;
  };
  std::vector<Cached> eval_cache;
  int static_eval(const Position &);
  // Cache only the model prior. Threats, history and checks are position-dependent.
  static constexpr int move_pairs = 90 * 90;
  std::array<int16_t, 7 * move_pairs> quiet_prior{};
  int quiet_order(const Position &, Move);
  Limits opt;
  Model model;
  using HistoryTable = std::array<std::array<int, 90>, 90>;
  std::array<HistoryTable, 2> history{};
  std::array<Move, 512> killers{}, second{};
  std::array<HistoryTable, 2> take_history{}, sequence{};
  HistoryTable effort{};
  std::array<int, 512> static_path{};
  std::array<Move, 90> counters{};
  Report stats;
  Clock::time_point stop;
  std::vector<Move> previous;
  std::vector<Line> working;
  // Adding a deeper ply must preserve references in active parent calls.
  struct Scratch {
    std::vector<Move> moves, child;
  };
  std::deque<Scratch> scratch;
  void visit(bool q);
  bool forced_mate(const Game &, const std::vector<Move> &, std::vector<Move> &);
  int solve(Game &, int depth, int ply, int alpha, int beta,
            std::vector<Move> &pv, bool follow, int extensions = 2,
            bool probe_after_evasion = false, bool reduced_entry = false);
};
} // namespace xq

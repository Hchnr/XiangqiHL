#include "search.hpp"
#include <algorithm>
#include <stdexcept>

namespace xq {
namespace {
struct Finished {};
constexpr int value(char c) {
  switch (c | 32) {
  case 'r':
    return 900;
  case 'c':
    return 450;
  case 'n':
    return 400;
  case 'a':
  case 'b':
    return 200;
  case 'p':
    return 100;
  case 'k':
    return 10000;
  default:
    return 0;
  }
}
// This is a move table. A collision can suggest an ordering hint only.
// Scores, bounds, terminal flags and PV tails never cross paths.
uint64_t key(const Position &p) {
  uint64_t k = 1 + p.turn;
  for (char c : p.piece)
    k = (k ^ c) * 1099511628211ULL;
  return k;
}
void prepend(std::vector<Move> &pv, Move m, const std::vector<Move> &tail) {
  pv.clear();
  pv.push_back(m);
  pv.insert(pv.end(), tail.begin(), tail.end());
}
} // namespace
int evaluate(const Position &p) {
  int sum = 0;
  for (int i = 0; i < 90; ++i) {
    char c = p.piece[i];
    if (!c)
      continue;
    int y = c >= 'a' ? 9 - i / 9 : i / 9, center = 4 - std::abs(i % 9 - 4);
    int v = value(c);
    switch (c | 32) {
    case 'p':
      v += (y >= 5 ? 70 + 5 * center : 0) + 3 * y;
      break;
    case 'n':
      v += 6 * center + 4 * std::min(y, 9 - y);
      break;
    case 'r':
    case 'c':
      v += 2 * center + std::min(y, 5);
      break;
    case 'k':
      v -= 20 * y + 8 * (4 - center);
      break;
    }
    sum += c >= 'a' ? -v : v;
  }
  return p.turn == Red ? sum : -sum;
}
Search::Search(int mib) {
  if (mib < 1 || mib > 256)
    throw std::invalid_argument("hash size");
  eval_cache.resize(4096);
  table.resize((mib * 1024 * 1024) / sizeof(Entry));
}
void Search::clear() {
  std::fill(eval_cache.begin(), eval_cache.end(), Cached{});
  history = {};
  killers.fill({-1, -1});
  counters.fill({-1, -1});
  std::fill(table.begin(), table.end(), Entry{});
}
int Search::static_eval(const Position &p) {
  if (!model.enabled)
    return evaluate(p);
  auto &slot = eval_cache[p.placement % eval_cache.size()];
  if (slot.board != p.piece) {
    slot.board = p.piece;
    int s = model.score(p);
    slot.red = p.turn == Red ? s : -s;
  }
  return p.turn == Red ? slot.red : -slot.red;
}
void Search::visit(bool q) {
  if ((opt.nodes && stats.nodes >= opt.nodes) ||
      (opt.millis && !(stats.nodes % 32) && Clock::now() >= stop))
    throw Finished{};
  ++stats.nodes;
  stats.qnodes += q;
}

int Search::solve(Game &g, int d, int ply, int alpha, int beta,
                  std::vector<Move> &pv, bool follow) {
  const bool q = d <= 0 && opt.qsearch;
  visit(q);
  pv.clear();
  // advance() may relocate history. Never retain a Position reference across
  // recursion.
  const auto &p = g.position();
  const bool quiet = d <= 0 && !p.in_check;
  const bool tuned = model.enabled;
  const auto &o = model.opt;
  int stand = quiet ? static_eval(p) : 0;
  bool any = false;
  bool stop_quiet =
      quiet && (!q || stand >= beta || d <= -(tuned ? o[QDepth] : 4));
  std::vector<Move> moves;
  if (stop_quiet)
    any = p.has_legal();
  else
    moves = quiet ? p.tactical(any) : g.legal();
  auto v = g.adjudicate(quiet ? any : !moves.empty());
  if (v.result != "*") {
    if (v.result == "1/2-1/2")
      return 0;
    return ((v.result == "1-0") == (p.turn == Red)) ? win - ply : ply - win;
  }
  if (!ply && opt.only.from >= 0) {
    if (std::find(moves.begin(), moves.end(), opt.only) == moves.end())
      throw std::invalid_argument("illegal forced root");
    moves = {opt.only};
  }
  if (stop_quiet)
    return stand;
  if (d <= 0 && !q)
    return static_eval(p);
  int best = -infinity;
  if (q && !p.in_check) {
    best = stand;
    // Extend checked nodes even beyond this horizon. Never stand pat in check.
    if (best >= beta || d <= -(tuned ? o[QDepth] : 4) || moves.empty())
      return best;
    if (opt.prune)
      alpha = std::max(alpha, best);
  }
  uint64_t k = 0;
  Move hint{-1, -1}, last{-1, -1};
  if (opt.table && d > 0) {
    k = key(p);
    auto e = table[k % table.size()];
    if (e.key == k &&
        std::find(moves.begin(), moves.end(), e.move) != moves.end()) {
      hint = e.move;
      ++stats.hints;
    }
  }
  if (follow && ply < int(previous.size()))
    last = previous[ply];
  int us = p.turn;
  const bool checked = p.in_check;
  int prev = g.moves().empty() ? -1 : g.moves().back().to;
  if (tuned && opt.ordering) {
    struct Ranked {
      Move move;
      int score;
    };
    std::vector<Ranked> ranked;
    ranked.reserve(moves.size());
    for (auto m : moves) {
      int merit;
      if (m == last)
        merit = 1000000;
      else if (m == hint)
        merit = 900000;
      else if (p.piece[m.to])
        merit = 30000 + 16 * value(p.piece[m.to]) - value(p.piece[m.from]) +
                (m.to == prev ? o[Recapture] : 0);
      else {
        merit = model.order(p, m);
        if (o[History])
          merit += history[us][m.from][m.to];
        if (ply < int(killers.size()) && m == killers[ply])
          merit += o[Killer];
        if (prev >= 0 && m == counters[prev])
          merit += o[Counter];
        if (o[CheckOrder] && p.after(m).in_check)
          merit += o[CheckOrder];
      }
      ranked.push_back({m, merit});
    }
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](auto a, auto b) { return a.score > b.score; });
    for (size_t j = 0; j < moves.size(); ++j)
      moves[j] = ranked[j].move;
  } else if (opt.ordering || hint.from >= 0) {
    auto merit = [&](Move m) {
      if (opt.ordering && m == last)
        return 1000000;
      if (m == hint)
        return 900000;
      return opt.ordering && p.piece[m.to]
                 ? 20000 + 16 * value(p.piece[m.to]) - value(p.piece[m.from])
                 : 0;
    };
    std::stable_sort(moves.begin(), moves.end(),
                     [&](Move a, Move b) { return merit(a) > merit(b); });
  }
  std::vector<Move> child;
  int index = 0;
  for (auto m : moves) {
    const char victim = g.position().piece[m.to];
    const bool late = tuned && opt.prune && index > 0;
    ++index;
    g.advance(m);
    const bool gives = g.position().in_check;
    if (late && q && o[Delta] > 0 && !checked && !gives &&
        best + value(victim) + o[Delta] < alpha && std::abs(alpha) < 20000 &&
        g.adjudicate(g.position().has_legal()).result == "*") {
      g.pop();
      continue;
    }
    auto child_score = [&](int depth, int upper) {
      return -solve(g, depth, ply + 1, -upper, -alpha, child,
                    follow && m == last);
    };
    // Reduce only late interior quiet moves. Any improvement triggers a
    // full-depth search.
    bool reduce = late && ply > 0 && d >= 3 && o[LMR] && index > o[LateStart] &&
                  !checked && !gives && !victim;
    int s;
    if (reduce)
      s = child_score(d - 2 - (o[LMR] == 2 && d >= 5 && index > 12), alpha + 1);
    if (!reduce || s > alpha) {
      if (late && o[PVS] && d > 0 && alpha > -infinity && beta > alpha + 1) {
        s = child_score(d - 1, alpha + 1);
        if (s > alpha && s < beta)
          s = child_score(d - 1, beta);
      } else
        s = child_score(d - 1, beta);
    }
    g.pop();
    if (s > best) {
      best = s;
      prepend(pv, m, child);
    }
    if (!ply) {
      Line candidate;
      candidate.score = s;
      candidate.exact = s > alpha;
      prepend(candidate.pv, m, child);
      working.push_back(std::move(candidate));
      // Only the top K need exact scores. Fail-low results are upper bounds.
      std::stable_sort(
          working.begin(), working.end(),
          [](const auto &a, const auto &b) { return a.score > b.score; });
      if (opt.prune && int(working.size()) >= opt.multi)
        alpha = working[opt.multi - 1].score;
    } else if (opt.prune) {
      alpha = std::max(alpha, best);
      if (alpha >= beta) {
        if (tuned && d > 0 && !victim) {
          if (ply < int(killers.size()))
            killers[ply] = m;
          if (prev >= 0)
            counters[prev] = m;
          if (o[History]) {
            auto &h = history[us][m.from][m.to];
            int bonus = std::min(2000, d * d * o[History]);
            h += bonus - h * bonus / 6000;
          }
        }
        break;
      }
    }
  }
  if (opt.table && d > 0 && !pv.empty())
    table[k % table.size()] = {k, pv.front()};
  return best;
}

Report Search::run(Game g, Limits l) {
  if (l.depth < 1 || l.depth > 128 || l.multi < 1 || l.millis < 0)
    throw std::invalid_argument("bad limits");
  if (model.enabled && model.opt[History])
    for (auto &side : history)
      for (auto &row : side)
        for (auto &h : row)
          h /= 2;
  opt = l;
  stats = {};
  previous.clear();
  const auto roots = g.legal();
  stop = Clock::now() + std::chrono::milliseconds(l.millis);
  std::vector<Move> pv;
  for (int d = opt.iterative ? 1 : l.depth; d <= l.depth; ++d) {
    working.clear();
    try {
      int s = solve(g, d, 0, -infinity, infinity, pv, true);
      if (working.empty())
        working.push_back({s, {}});
      stats.lines = working;
      stats.depth = d;
      previous = pv;
      if (pv.empty() || (!opt.nodes && opt.millis && std::abs(s) > win - 1000))
        break;
    } catch (const Finished &) {
      if (!stats.depth) {
        if (working.empty()) {
          auto first = opt.only.from >= 0 ? opt.only : roots.at(0);
          stats.lines = {{0, {first}, false}};
        } else
          stats.lines = working;
      }
      break;
    }
  }
  return stats;
}
} // namespace xq

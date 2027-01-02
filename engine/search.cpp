#include "search.hpp"
#include "time_control.hpp"
#ifdef XQ_TARGETED_EXCHANGE
#include "target.hpp"
#endif
#include <algorithm>
#include <bit>
#include <stdexcept>

namespace xq {
namespace {
struct Finished {};
// A static score is valid only after the full placement compares equal.
constexpr size_t eval_slots = 16384;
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
constexpr auto piece_cost = [] {
  std::array<int, 128> cost{};
  for (int i = 0; i < 128; ++i)
    cost[i] = value(char(i));
  return cost;
}();
// This is a move table. A collision can suggest an ordering hint only.
// Scores, bounds, terminal flags and PV tails never cross paths.
uint64_t key(const Position &p) {
  // Fold runs of empty squares into the original multiplier. The gap
  // after a piece includes the multiply for that piece's own square.
  static constexpr auto powers = [] {
    std::array<uint64_t, 91> a{};
    a[0] = 1;
    for (int i = 1; i <= 90; ++i)
      a[i] = a[i - 1] * 1099511628211ULL;
    return a;
  }();
  uint64_t k = 1 + p.turn;
  int prev = 0;
  p.each_occupied([&](int i) {
    k = k * powers[i - prev] ^ p.piece[i];
    prev = i;
  });
  return k * powers[90 - prev];
}
void prepend(std::vector<Move> &pv, Move m, const std::vector<Move> &tail) {
  pv.clear();
  pv.push_back(m);
  pv.insert(pv.end(), tail.begin(), tail.end());
}
} // namespace
// Bounded least-attacker estimate. Recompute rays, legs and legality
// after every capture. No search scores or adjudications are reused.
static Move least_attacker(const Position &p, int to) {
#ifdef XQ_TARGETED_EXCHANGE
  Move best = targeted_recapture(p, to, value);
#else
  bool witness;
  Move best{-1, -1};
  for (auto m : p.tactical(witness)) {
    if (m.to != to)
      continue;
    if (best.from < 0 || value(p.piece[m.from]) < value(p.piece[best.from]))
      best = m;
  }
#endif
  return best;
}
static int reply_gain(const Position &p, int to, int left) {
  if (!left || !p.piece[to] || value(p.piece[to]) >= 10000)
    return 0;
  Move best = least_attacker(p, to);
  return best.from < 0
             ? 0
             : std::max(0, value(p.piece[to]) -
                               reply_gain(p.after(best), to, left - 1));
}
// For a nonnegative limit, max(0, victim - reply) > limit is
// equivalent to reply <= victim - limit - 1. A cheap attacker
// can already prove the result without making the next capture.
static bool gain_over(const Position &p, int to, int left, int limit) {
  if (limit < 0)
    return true;
  const int victim = value(p.piece[to]);
  if (!left || victim <= limit || victim >= 10000)
    return false;
  Move best = least_attacker(p, to);
  if (best.from < 0)
    return false;
  int bound = victim - limit - 1;
  return left == 1 || value(p.piece[best.from]) <= bound ||
         !gain_over(p.after(best), to, left - 1, bound);
}
// Filter by the moving piece before constructing a temporary position.
static bool can_lose(const Position &p, Move m, int limit) {
  const int mover = value(p.piece[m.from]);
  return mover > limit && mover < 10000 && gain_over(p.after(m), m.to, 5, limit);
}
int exchange(const Position &p, Move m) {
  return value(p.piece[m.to]) - reply_gain(p.after(m), m.to, 5);
}
// Diagnostic for the Python regression suite, outside the search path.
int verify_exchange(const Position &p) {
  std::array<bool, 90> expected_targets{}, marked{};
  for (auto m : p.legal(other(p.turn)))
    if (value(p.piece[m.to]) > value(p.piece[m.from]))
      expected_targets[m.to] = true;
  p.mark_threats(piece_cost, marked);
  if (marked != expected_targets)
    throw std::logic_error("threat map mismatch");
  auto moves = p.legal(p.turn);
  // The legal generator gives an independent reference, including the
  // first source square when several equally cheap attackers are legal.
  std::array<Move, 90> sources;
  sources.fill({-1, -1});
  for (auto m : moves) {
    auto &best = sources[m.to];
    if (p.piece[m.to] &&
        (best.from < 0 || value(p.piece[m.from]) < value(p.piece[best.from])))
      best = m;
  }
  for (int to = 0; to < 90; ++to)
    if (sources[to] != least_attacker(p, to))
      throw std::logic_error("recapture source mismatch at " +
                             std::to_string(to));
  for (auto m : moves) {
    auto next = p.after(m);
    int victim = value(p.piece[m.to]);
    for (int left = 0; left <= 5; ++left) {
      int exact = reply_gain(next, m.to, left);
      for (int limit : {exact - 1, exact, exact + 1, 130, 399, victim - 101,
                        victim - 1,
                        victim, victim + 30}) {
        bool expected = exact > limit;
        if (gain_over(next, m.to, left, limit) != expected ||
            (left == 5 && limit >= 0 && can_lose(p, m, limit) != expected))
          throw std::logic_error("exchange threshold mismatch " + m.uci() +
                                 " depth " + std::to_string(left) + " limit " +
                                 std::to_string(limit));
      }
    }
  }
  return int(moves.size());
}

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
  eval_cache.resize(eval_slots);
  table.resize((mib * 1024 * 1024) / sizeof(Entry));
}
void Search::clear() {
  quiet_prior.fill(0);
  std::fill(eval_cache.begin(), eval_cache.end(), Cached{});
  history = {};
  take_history = {};
  sequence = {};
  second.fill({-1, -1});
  killers.fill({-1, -1});
  counters.fill({-1, -1});
  std::fill(table.begin(), table.end(), Entry{});
}
int Search::quiet_order(const Position &p, Move m) {
  static constexpr auto offsets = [] {
    std::array<int, 128> result{};
    for (int i = 0; i < 7; ++i) {
      const char c = "RNCPABK"[i];
      result[c] = result[c + 32] = move_pairs * i;
    }
    return result;
  }();
  const unsigned char c = p.piece[m.from];
  const int index = 90 * m.from + m.to;
  // Rotating both squares preserves relative rank, mirrored file and direction.
  auto &slot = quiet_prior[offsets[c] + (c >= 'a' ? move_pairs - 1 - index : index)];
  // Encode the clamped score as a positive integer. Zero means no cached value.
  constexpr int bias = order_limit + 1;
  static_assert(order_limit + bias <= std::numeric_limits<int16_t>::max());
  if (!slot)
    slot = int16_t(model.order(p, m) + bias);
  return slot - bias;
}
int Search::static_eval(const Position &p) {
  if (!model.enabled)
    return evaluate(p);
  auto &slot = eval_cache[p.placement % eval_slots];
  if (slot.board != p.piece) {
    slot.board = p.piece;
    int s = model.score(p);
    slot.red = p.turn == Red ? s : -s;
  }
  // The cache key omits the side to move. Apply tempo after changing sides.
  const int score = p.turn == Red ? slot.red : -slot.red;
  const int tempo = model.tempo -
                    (p.attackers <= model.tempo_threshold ? model.tempo_discount : 0);
  return std::clamp(score + tempo, -27000, 27000);
}
void Search::visit(bool q) {
  if ((opt.nodes && stats.nodes >= opt.nodes) ||
      (opt.millis && !(stats.nodes % 32) && Clock::now() >= stop))
    throw Finished{};
  ++stats.nodes;
  stats.qnodes += q;
}

// At a quiet leaf, try one non-capturing check followed by the only legal
// evasion and a mating check. Never recurse or reset the capture horizon.
bool Search::forced_mate(const Game &g, const std::vector<Move> &moves,
                         std::vector<Move> &pv) {
  const auto &p = g.position();
  for (auto m : moves) {
    if (p.piece[m.to])
      continue;
    visit(true);
    auto check = p.after(m);
    auto evasions = check.legal(check.turn);
    if (evasions.size() != 1)
      continue;
    visit(true);
    auto next = check.after(evasions.front());
    bool any;
    for (auto finish : next.captures_and_checks(any)) {
      if (next.piece[finish.to] && !next.attacked_after(finish, other(next.turn)))
        continue;
      if (next.after(finish).has_legal())
        continue;
      // Only copy the history for a geometric mate. Both intermediate
      // positions have a legal witness, but either may end the game.
      Game line = g;
      line.advance(m);
      if (line.adjudicate(true))
        break;
      line.advance(evasions.front());
      if (line.adjudicate(true))
        break;
      visit(true);
      pv = {m, evasions.front(), finish};
      return true;
    }
  }
  return false;
}

int Search::solve(Game &g, int d, int ply, int alpha, int beta,
                  std::vector<Move> &pv, bool follow, int extensions,
                  bool probe_after_evasion, bool reduced_entry) {
  const bool q = d <= 0 && opt.qsearch;
  visit(q);
  pv.clear();
  // advance() may relocate history. Never retain a Position reference across
  // recursion.
  const auto &p = g.position();
  const int probe = model.experiment[MateProbe];
  bool any = false;
  // With no capture or check exemption, every legal move at 119 ends
  // the game. Search the replies just as for an evasion, even beyond
  // QDepth. The child's normal verdict handles mate and repetition first.
  const bool last_quiet = q && probe == LimitHorizon && p.clock == 119 &&
                          !p.in_check && !p.exempt_reply && p.checks[p.turn] < 10 &&
                          p.tactical(any).empty();
  const bool quiet = d <= 0 && !p.in_check && !last_quiet;
  const bool tuned = model.enabled;
  const auto &o = model.opt;
  const auto &f = model.use;
  const auto &t = model.tuning;
  int stand = quiet ? static_eval(p) : 0;
  bool stop_quiet =
      quiet && (!q || stand >= beta || d <= -(tuned ? o[QDepth] : 4));
  // Test the incoming window before stand pat raises alpha. Modes 5–16
  // each extend the all-window probe without resetting the capture depth.
  const bool probe_entry =
      probe == AllWindows || probe >= AfterOnlyEvasion ||
      ((probe == WideOnly || probe == WideOrRazor) && beta > alpha + 1);
  const bool extra_forks = probe == ExtraForkChecks;
  const bool probe_leaf =
      quiet && !stop_quiet &&
      ((d == 0 && probe_entry) ||
       (d == -1 && (probe_after_evasion || probe == ExtraQply || extra_forks)));
  // Modes 14–16 keep the entry forks of mode 12. Only mode 13 adds
  // another layer of quiet checks at depth -1.
  const bool forks = probe_leaf && probe >= ForkChecks;
  const bool probe_stalemate =
      probe_leaf && probe == SparseStalemate && p.pieces <= 5;
  // A shallow null-window cutoff needs a legal witness for adjudication
  // but usually no move list. Keep the full list for a Razor mate probe.
  const bool checked = p.in_check || last_quiet;
  const bool cut = d > 0 && opt.prune && ply > 0 && !checked &&
                   beta == alpha + 1 && std::abs(alpha) < 20000;
  const bool evaluate_node =
      d > 0 && (f[Reverse] || f[Futility] || f[Razor] || f[Improve]);
  const int estimate = evaluate_node ? static_eval(p) : 0;
  const bool reverse = cut && d <= 3 && f[Reverse] &&
                       estimate >= beta + 125 * d && p.attackers > 3;
  const bool razor = cut && d <= 2 && f[Razor] && opt.qsearch &&
                     estimate + 300 * d < alpha;
  const bool razor_probe = probe == RazorOnly || probe == WideOrRazor;
  const bool witness_only = reverse || (razor && !razor_probe);
  // Razor returns the same-ply re-search directly, so the caller never
  // reads the overwritten list. Each child clears its PV on entry.
  if (ply == int(scratch.size()))
    scratch.emplace_back();
  auto &[moves, child] = scratch[ply];
  if (stop_quiet || witness_only) {
    moves.clear();
    any = p.has_legal();
  } else if (quiet && !probe_stalemate) {
    if (probe_leaf)
      p.captures_and_checks(any, moves);
    else
      p.tactical(any, moves);
  } else {
    p.legal(p.turn, moves);
    any = !moves.empty();
  }
  if (auto v = g.adjudicate(any)) {
    if (v->result == "1/2-1/2")
      return 0;
    return ((v->result == "1-0") == (p.turn == Red)) ? win - ply : ply - win;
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
  auto quiet_win = [&] {
    for (auto m : moves) {
      // A Razor probe must filter quiet non-checks here. At a sparse leaf
      // we deliberately keep them: stalemating the opponent also wins.
      if (p.piece[m.to] ||
          (!probe_leaf && !p.attacked_after(m, other(p.turn))))
        continue;
      // No legal reply takes precedence over repetition and the quiet clock.
      // Debit one terminal qnode before exposing the winning PV.
      if (!p.after(m).has_legal()) {
        visit(true);
        pv.push_back(m);
        return true;
      }
    }
    return false;
  };
  int best = -infinity;
  if (probe_leaf) {
    if (quiet_win())
      return win - ply - 1;
    const bool longer = probe == ForcedMate ||
                        (probe == WideForcedMate && beta > alpha + 1);
    if (longer && forced_mate(g, moves, pv))
      best = win - ply - 3;
    // At a fork probe, keep a quiet check if the mover also attacks
    // a rook, cannon or horse. The ordinary search verifies each evasion.
    std::erase_if(moves, [&](Move m) {
      return !p.piece[m.to] && !(forks && attacks_major(p, m));
    });
  }
  if (q && quiet) {
    // A capture can still deliver a shorter mate.
    best = std::max(best, stand);
    // Extend checked nodes even beyond this horizon. Never stand pat in check.
    if (best >= beta || d <= -(tuned ? o[QDepth] : 4) || moves.empty())
      return best;
    if (opt.prune)
      alpha = std::max(alpha, best);
  }
  uint64_t k = 0;
  Move hint{-1, -1}, last{-1, -1};
  const bool use_table = opt.table && (d > 0 || f[QHint]);
  if (use_table) {
    k = key(p);
    auto e = table[k % table.size()];
    if (e.key == k) {
      // Count only verified hints, even if this node will soon return.
      if (witness_only)
        p.legal(p.turn, moves);
      if (std::find(moves.begin(), moves.end(), e.move) != moves.end()) {
        hint = e.move;
        ++stats.hints;
      }
    }
  }
  if (follow && ply < int(previous.size()))
    last = previous[ply];
  int us = p.turn;
  int prev = g.moves().empty() ? -1 : g.moves().back().to;
  if (evaluate_node && ply < int(static_path.size()))
    static_path[ply] = estimate;
  if (reverse)
    return estimate;
  if (razor) {
    if (razor_probe && quiet_win())
      return win - ply - 1;
    return solve(g, 0, ply, alpha, beta, pv, false, 0);
  }
  bool improving = ply >= 2 && ply < int(static_path.size()) &&
                   estimate > static_path[ply - 2];
  // On entry to a reduced scout, optionally keep its remaining depth
  // even with a cold move table or a late reply. This lasts one ply.
  const bool guarded = reduced_entry && (model.guard_reduction == 2 ||
                                        (model.guard_reduction == 1 && ply == 1));
  if (cut && f[IID] && d >= 3 && hint.from < 0 && !guarded)
    --d;
  std::array<bool, 90> threatened{};
  if (moves.size() > 1 && f[Escape] && d > 0 && opt.ordering)
    p.mark_threats(piece_cost, threatened);
  if (tuned && opt.ordering && moves.size() > 1) {
    // 2*(17 rook + 17 cannon + 8 horse + 4 elephant + 4 advisor)
    // + 5*3 soldier + 4 general is an upper bound before blocking.
    QuietMap map;
    if (model.safety_order && (!quiet || forks))
      map.prepare(p);
    std::array<int, 119> scores;
    if (moves.size() > scores.size())
      throw std::logic_error("too many moves for a Xiangqi position");
    for (size_t i = 0; i < moves.size(); ++i) {
      Move m = moves[i];
      int merit;
      if (m == last)
        merit = 1000000;
      else if (m == hint)
        merit = 900000;
      else if (p.piece[m.to]) {
        merit = 30000 + 16 * value(p.piece[m.to]) - value(p.piece[m.from]) +
                (m.to == prev ? o[Recapture] : 0);
        if (f[CaptureHistory])
          merit += take_history[us][m.from][m.to];
        if (f[SEEOrder] && can_lose(p, m, value(p.piece[m.to])))
          merit -= 52000;
        if (f[KExchange] && m.to == prev)
          merit += 24000;
      } else {
        merit = quiet_order(p, m);
        if (model.safety_order) {
          auto [from, to] = map.safety(p, m);
          merit += model.context[from] + model.context[to];
        }
        if (model.contact_order) {
          auto [attack, support] = contacts(p, m);
          merit += model.context[attack] + model.context[support];
        }
        if (o[History])
          merit += history[us][m.from][m.to];
        if (ply < int(killers.size()) && m == killers[ply])
          merit += o[Killer];
        if (prev >= 0 && m == counters[prev])
          merit += o[Counter];
        const bool central = f[CenterCheck] &&
                             std::abs(m.to % 9 - p.king[1 - us] % 9) <= 1;
        const bool root = f[RootCheck] && !ply;
        if ((o[CheckOrder] || central || root) &&
            p.attacked_after(m, other(p.turn)))
          merit += o[CheckOrder] + 3200 * central + 4500 * root;
        if (f[DualKiller] && ply < int(second.size()) && second[ply] == m)
          merit += 950;
        if (f[Continuation] && prev >= 0)
          merit += sequence[us][prev][m.to];
        if (threatened[m.from])
          merit += 2600;
        if (f[Passed] && (p.piece[m.from] | 32) == 'p' &&
            (us == Red ? m.to >= 45 : m.to < 45))
          merit += 1200;
        if (f[QuietSEE] && d > 0 &&
            (m == killers[std::min(ply, 511)] || merit > 0) &&
            can_lose(p, m, 130))
          merit -= 5000;
      }
      if (!ply && m != last && m != hint) {
        if (f[RootEffort])
          merit += std::bit_width(unsigned(effort[m.from][m.to])) * 4200;
        if (f[FastRoot])
          for (int i = 0; i < std::min(5, int(stats.lines.size())); ++i)
            if (!stats.lines[i].pv.empty() && stats.lines[i].pv[0] == m)
              merit += 200000 - i * 15000;
      }
      // Stable insertion: move only strictly worse choices to the right.
      auto j = i;
      while (j && scores[j - 1] < merit) {
        scores[j] = scores[j - 1];
        moves[j] = moves[j - 1];
        --j;
      }
      scores[j] = merit;
      moves[j] = m;
    }
  } else if (moves.size() > 1 && (opt.ordering || hint.from >= 0)) {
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
  int index = 0, captures_searched = 0, quiets_searched = 0;
  const int quiet_mode = model.selectivity[QuietCount];
  const bool count_quiets = quiet_mode == 1 && ply > 0 &&
                            d > 0 && d <= 2 && !checked;
  int escape_probes = quiet_mode >= 2 && d == 1 ? 2 : 0;
  const bool track_quiets = model.experiment[SearchedPenalty] && f[Penalty] &&
                            d > 0 && ply > 0 && opt.prune;
  int quiet_count = 0;
  const bool unique = moves.size() == 1;
  const bool probe_reply =
      checked && ((d == 0 && (probe == AfterAnyEvasion ||
                              (probe == AfterOnlyEvasion && unique))) ||
                  (d == -1 && (extra_forks || probe == SwitchAfterAnyEvasion ||
                               probe == SwitchAfterKingEvasion ||
                               (probe == SwitchAfterOnlyEvasion && unique))));
  // The checking side may switch targets for one ply. After a king
  // move no ordinary recapture can possibly land on the last destination.
  const bool after_check =
      d == -2 && probe_after_evasion &&
      (probe != SwitchAfterKingEvasion || prev == p.king[1 - us]);
  for (auto m : moves) {
    const auto before = stats.nodes;
    const char victim = g.position().piece[m.to];
    const char mover = g.position().piece[m.from];
    const bool late = tuned && opt.prune && index > 0;
    ++index;
    g.advance(m);
    const bool gives = g.position().in_check;
    bool protected_move = (m == hint || m == last ||
                           (ply < int(killers.size()) && m == killers[ply]));
    bool skip = false;
    if (opt.prune && !checked && !gives && std::abs(alpha) < 20000) {
      if (q) {
        // At the third qsearch ply a different rook, horse or cannon may
        // be hanging. Change target only for a gain of more than a pawn
        // after a short sequence of legal recaptures.
        const bool gain = t[QCount] == 2 && f[QRecap] && d == -2 &&
                          m.to != prev && value(victim) >= value('n') &&
                          !gain_over(g.position(), m.to, 3,
                                     value(victim) - value('p') - 1);
        skip =
            (late && o[Delta] > 0 && best + value(victim) + o[Delta] < alpha) ||
            (f[QRecap] && d <= -2 && m.to != prev && !gain && !after_check) ||
            (f[QLimit] && m.to != prev &&
             (t[QCount] ? captures_searched >= 2 : index > 2)) ||
            (f[QFutility] && stand + value(victim) + 85 < alpha);
        if (!skip && f[QReject] && value(mover) > value(victim))
          skip = gain_over(g.position(), m.to, 5, value(victim) + 30);
        if (!skip && f[QSafety] && d < 0 && m.to != prev &&
            value(mover) >= value(victim))
          skip = gain_over(g.position(), m.to, 2, value(victim) - 1);
      } else if (late && ply > 0 && !victim && !protected_move) {
        // In count mode, captures and checking moves consume no quiet slots.
        const int rank = count_quiets ? quiets_searched + 1 : index;
        skip =
            (f[Futility] && d <= 2 && estimate + 100 * d < alpha) ||
            (f[LMP] && d <= 2 && rank > 4 + 4 * d * d && beta == alpha + 1) ||
            (t[QuietTail] && d == 1 && rank > t[QuietTail]) ||
            (f[Drop] && d == 1 && index > 6 && value(mover) >= 400 &&
             gain_over(g.position(), m.to, 1, 399));
      }
    }
    if (skip && !g.adjudicate(g.position().has_legal())) {
      // At depth one only late non-checking quiets reach this point.
      // Try at most two landings and restore one safe escape per node.
      if (escape_probes && threatened[m.from] && value(mover) >= value('n') &&
          value(mover) < value('k')) {
        --escape_probes;
        if (!gain_over(g.position(), m.to, 3, 130)) {
          escape_probes = 0;
          skip = false;
        }
      }
      if (skip) {
        g.pop();
        continue;
      }
    }
    // Ordering is complete. Mode 2 only rescues a piece if no quiet
    // retreat from its square has already entered the search.
    if (escape_probes && quiet_mode == 2 && !victim && !gives)
      threatened[m.from] = false;
    if (q && victim && m.to != prev)
      ++captures_searched;
    if (count_quiets && !victim && !gives)
      ++quiets_searched;
    bool extend = opt.prune && extensions > 0 && d > 0 &&
                  ((f[OneReply] && unique && ply > 0) ||
                   (f[CheckExtend] && gives && d <= 2) ||
                   (f[ReTake] && victim && m.to == prev &&
                    value(victim) >= 400 && d == 1));
    // Quiet fork checks preserve the current depth. Each evasion still
    // consumes a ply, so a check at -1 cannot trigger another fork probe.
    int full = d - 1 + int(extend || (forks && !victim));
    auto child_score = [&](int depth, int upper) {
      return -solve(g, depth, ply + 1, -upper, -alpha, child,
                    follow && m == last, extensions - int(extend), probe_reply,
                    depth < full);
    };
    bool reducible =
        late && ply > 0 && !checked && !gives && !victim && !extend;
    int reduction = 0;
    // Only probe late, quiet root alternatives when a completed iteration
    // already supplies a move. A score above alpha always gets a full search
    // below before the move can replace the leader, even on interruption.
    if (!ply && t[RootLate] && opt.multi == 1 && opt.ordering && late &&
        stats.depth && d >= t[RootDepth] && index > t[RootLate] &&
        !checked && !gives && !victim && !protected_move && !extend &&
        std::abs(alpha) < 20000)
      reduction = 1;
    if (reducible && !guarded) {
      if (d >= 3 && o[LMR] && index > o[LateStart])
        reduction = 1 + (o[LMR] == 2 && d >= 5 && index > 12);
      if (f[Reduce] && d >= 2 && index > 4 && !protected_move)
        reduction = 1 + (d >= 4 && index > 10 && beta == alpha + 1);
      if (f[Improve] && !improving && d >= 2 && index > 7)
        reduction = std::max(1, reduction);
      if (f[ProtectPV] && (protected_move || history[us][m.from][m.to] > 900))
        reduction = 0;
    }
    // Probe unpromising captures at reduced depth. Checking moves and
    // replies on the last destination always keep their full search.
    const int mode = model.selectivity[CaptureReduction];
    if (mode && !guarded && late && victim && d >= 2 && !checked && !gives && !extend &&
        !protected_move && m.to != prev && std::abs(alpha) < 20000 &&
        opt.ordering && opt.multi == 1 &&
        (ply || (mode == 2 && stats.depth && d >= 3))) {
      const int threshold = mode == 3 && index > 3 ? 1 : 0;
      // The recapture gain cannot exceed the value of the moving piece.
      if (value(victim) - value(mover) < threshold &&
          gain_over(g.position(), m.to, 5, value(victim) - threshold))
        reduction = 1;
    }
    int s = 0;
    if (reduction)
      s = child_score(full - reduction, alpha + 1);
    if (!reduction || s > alpha) {
      // Probe unreduced alternatives after two completed depths.
      // Finish an improving move's re-search before adding it to working.
      const bool eligible = !ply ? model.root_pvs
                                 : model.scout_depth && d >= model.scout_depth;
      const bool scout = eligible && !reduction && stats.depth >= 2 &&
                         opt.multi == 1 && opt.ordering && std::abs(alpha) < 20000;
      if (late && (o[PVS] || scout) && d > 0 && alpha > -infinity &&
          beta > alpha + 1) {
        s = child_score(full, alpha + 1);
        if (s > alpha && s < beta)
          s = child_score(full, beta);
      } else
        s = child_score(full, beta);
    }
    if (!ply && f[RootEffort])
      effort[m.from][m.to] =
          int(std::min<uint64_t>(stats.nodes - before, 1000000000));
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
      // The prefix is already ranked. Insert after ties so a fail-low bound
      // equal to an earlier exact score never displaces the exact line.
      auto pos = std::upper_bound(
          working.begin(), working.end(), s,
          [](int score, const Line &a) { return score > a.score; });
      working.insert(pos, std::move(candidate));
      if (opt.prune && int(working.size()) >= opt.multi)
        alpha = working[opt.multi - 1].score;
    } else if (opt.prune) {
      // Compare with the incoming alpha. Even a re-searched move is
      // excluded if it first received a reduced probe.
      if (model.continuation_rate && f[Continuation] && prev >= 0 && d > 0 &&
          !checked && !gives && !victim && !reduction && s <= alpha) {
        auto &h = sequence[us][prev][m.to];
        const int penalty = std::min(350, model.continuation_rate * d * d);
        h -= penalty * (4000 + h) / 4000;
      }
      alpha = std::max(alpha, best);
      if (alpha >= beta) {
        if (tuned && d > 0 && victim && f[CaptureHistory]) {
          auto &h = take_history[us][m.from][m.to];
          h += std::min(600, d * d * 50) * (6000 - h) / 6000;
        }
        if (tuned && d > 0 && !victim) {
          if (f[Continuation] && prev >= 0) {
            auto &h = sequence[us][prev][m.to];
            h += std::min(700, d * d * 90) * (4000 - h) / 4000;
          }
          if (f[DualKiller] && ply < int(killers.size()) &&
              !(m == killers[ply]))
            second[ply] = killers[ply];
          if (f[Penalty]) {
            const int end = track_quiets ? quiet_count : index - 1;
            for (int j = 0; j < end; ++j) {
              auto n = moves[j];
              if (!g.position().piece[n.to]) {
                auto &h = history[us][n.from][n.to];
                h -= std::min(1000, 20 * d * d) * (h + 6000) / 6000;
              }
            }
          }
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
    // Reuse only the consumed prefix: skipped moves continued above, and a
    // cutoff already broke out. Keep index unchanged for LMP and reductions.
    if (track_quiets && !victim)
      moves[quiet_count++] = m;
  }
  if (use_table && !pv.empty())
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
  if (model.use[RootEffort])
    effort = {};
  stats = {};
  previous.clear();
  const auto roots = g.legal();
  // A genuine forced reply needs no further root comparison. Still finish
  // one iteration to adjudicate the history and produce a normal score/PV.
  if (l.fast_reply && roots.size() == 1 && l.only.from < 0)
    l.depth = 1;
  working.reserve(roots.size());
  const bool adapt = l.adaptive_cap && l.millis && !l.nodes && l.iterative &&
                     l.multi == 1 && l.only.from < 0 && roots.size() > 1 &&
                     !g.position().in_check;
  AdaptiveBudget budget{l.millis, l.adaptive_cap, int(roots.size())};
  if (adapt)
    stats.adaptive_ms = l.millis;
  const auto started = Clock::now();
  stop = started + std::chrono::milliseconds(l.millis);
  std::vector<Move> pv;
  for (int d = opt.iterative ? 1 : l.depth; d <= l.depth; ++d) {
    working.clear();
    try {
      int s = solve(g, d, 0, -infinity, infinity, pv, true);
      if (working.empty())
        working.push_back({s, {}});
      // Compare only completed iterations. A partial root ranking can still
      // supply the final move in the timeout handler below.
      int target = l.millis;
      if (adapt && !previous.empty() && !pv.empty())
        target = budget.after_depth(
            d, previous.front() != pv.front(), stats.lines.front().score - s);
      stats.lines = working;
      stats.depth = d;
      previous = pv;
      if (pv.empty() || (!opt.nodes && opt.millis && std::abs(s) > win - 1000))
        break;
      if (adapt && d >= 5) {
        const auto now = Clock::now();
        if (now >= stop)
          break;
        stats.adaptive_ms = target;
        stop = started + std::chrono::milliseconds(target);
        if (now >= stop)
          break;
      }
    } catch (const Finished &) {
      // A partial iteration can suggest a better root move, but it cannot
      // certify a complete ranking. Expose the unfinished bound to clients.
      if (model.use[Partial] && stats.depth && opt.multi == 1 &&
          working.size() > 1 && !previous.empty() && !working[0].pv.empty() &&
          working[0].pv.front() != previous.front() && working[0].exact &&
          working[0].score > -win + 1000) {
        stats.lines = working;
        for (auto &line : stats.lines)
          line.exact = false;
      }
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

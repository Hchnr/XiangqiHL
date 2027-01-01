#include "game.hpp"
#include <algorithm>
#include <stdexcept>

namespace xq {
namespace {
std::string loses(Side s) { return s == Red ? "0-1" : "1-0"; }
} // namespace
Game::Game(std::string_view fen) : history{Position::parse(fen)} {}

void Game::advance(Move m) {
  // Copy directly into the undo stack. Reallocation may invalidate
  // the source, so use only the new back() after push_back returns.
  history.push_back(position());
  try {
    path.push_back(m);
  } catch (...) {
    history.pop_back();
    throw;
  }
  history.back().apply(m);
}

void Game::push(Move m) {
  const auto list = legal();
  if (adjudicate(!list.empty()))
    throw std::invalid_argument("game already ended");
  if (std::find(list.begin(), list.end(), m) == list.end())
    throw std::invalid_argument("illegal move " + m.uci());
  advance(m);
}

Move Game::pop() {
  if (path.empty())
    throw std::out_of_range("empty game");
  auto m = path.back();
  history.pop_back();
  path.pop_back();
  return m;
}

// Repeat only at equal board AND turn. Classify the entire interval from the
// first to the third occurrence, including cases with two different loops.
Verdict Game::cycle(int first) const {
  int last = static_cast<int>(path.size());
  bool any_check = false;
  std::array<bool, 2> all{true, true};
  for (int i = first + 1; i <= last; ++i) {
    if (history[i].in_check)
      any_check = true;
    else
      all[history[i - 1].turn] = false;
  }
  std::array<int, 2> grade{};
  for (auto side : {Red, Black}) {
    if (any_check) {
      grade[side] = all[side] ? 2 : 0;
      continue;
    }
    // One physical target must be chased after every attack and free
    // after every reply, even if two pieces of the same type swap places.
    std::bitset<91> common;
    common.set();
    common.reset(0);
    for (int k = first; k <= last && common.any(); ++k) {
      auto caught = history[k].chased(side);
      common &= history[k].turn == side ? ~caught : caught;
    }
    grade[side] = common.any();
  }
  static constexpr const char *label[]{"free", "chase", "check"};
  std::string result = grade[Red] == grade[Black]
                           ? "1/2-1/2"
                           : loses(grade[Red] > grade[Black] ? Red : Black);
  return {
      result, "repetition", first, {label[grade[Red]], label[grade[Black]]}};
}
Verdict Game::verdict() const {
  if (auto v = adjudicate(position().has_legal()))
    return *v;
  return {};
}

std::optional<Verdict> Game::adjudicate(bool has_legal) const {
  const auto &p = position();
  if (!has_legal)
    return Verdict{loses(p.turn), p.in_check ? "checkmate" : "stalemate"};
  if (!p.attackers)
    return Verdict{"1/2-1/2", "insufficient"};
  int hits = 1;
  for (int i = static_cast<int>(path.size()) - 2; i >= 0; i -= 2) {
    // Captures are irreversible, including when exempt checks stop the clock.
    if (history[i].pieces != p.pieces)
      break;
    if (history[i].placement == p.placement && history[i].piece == p.piece &&
        ++hits == 3)
      return cycle(i);
  }
  if (p.clock >= 120)
    return Verdict{"1/2-1/2", "limit"};
  return std::nullopt;
}

// Exercise every legal branch, not just the sampled playout. Equality covers
// every prior snapshot, IDs, generals, counters, exemptions and move history.
uint64_t Game::verify_undo() const {
  auto copy = *this;
  auto choices = legal();
  std::vector<Move> expected;
  for (auto m : choices) {
    if (Move::parse(m.uci()) != m)
      throw std::logic_error("UCI round trip");
    copy.advance(m);
    const auto &child = copy.position();
    const bool check = child.attacked(child.turn);
    if (child.in_check != check ||
        position().attacked_after(m, child.turn) != check)
      throw std::logic_error("check mismatch " + m.uci());
    if (check || position().piece[m.to])
      expected.push_back(m);
    if (copy.pop() != m || copy != *this)
      throw std::logic_error("undo mismatch " + m.uci());
  }
  bool any;
  if (position().captures_and_checks(any) != expected || any != !choices.empty())
    throw std::logic_error("captures and checks mismatch");
  return choices.size();
}
} // namespace xq

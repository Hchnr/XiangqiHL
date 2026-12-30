#pragma once
#include "game.hpp"
#include <array>
#include <string>
namespace xq {
// Flat integer format. The first 350 bins are side-relative, file-mirrored
// piece/square bonuses, shared with the quiet-move prior.
constexpr int squares = 350, features = 377;
enum Option {
  QDepth,
  PVS,
  History,
  Killer,
  LMR,
  Delta,
  CheckOrder,
  PositionOrder,
  Policy,
  Mobility,
  LateStart,
  Recapture,
  Counter,
  Tactical,
  Options
};
struct Model {
  bool enabled = false;
  std::array<int, Options> opt{};
  std::array<int, features> weights{};
  std::array<int, squares> policy{};
  void set(const std::vector<int> &);
  int score(const Position &) const;
  int order(const Position &, Move) const;
};
int bin(char, int);
std::array<int, features> extract(const Position &);
std::vector<int> load_model(const std::string &);
} // namespace xq

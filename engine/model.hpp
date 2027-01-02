#pragma once
#include "game.hpp"
#include <array>
#include <string>
namespace xq {
// Flat integer format. The first 350 bins are side-relative, file-mirrored
// piece/square bonuses, shared with the quiet-move prior.
constexpr int squares = 350, features = 377;
constexpr int order_limit = 6000;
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
// Optional v5 suffix. Indices are shared with hl/layout.py.
constexpr int v4size = Options + features + squares, relations = 640,
              direction_bins = 112;
enum Method {
  Partial,
  RootEffort,
  QReject,
  SEEOrder,
  QRecap,
  Futility,
  Reverse,
  LMP,
  Reduce,
  OneReply,
  CheckExtend,
  ReTake,
  QLimit,
  Penalty,
  DualKiller,
  CaptureHistory,
  Continuation,
  Escape,
  Drop,
  CenterCheck,
  Passed,
  Razor,
  IID,
  QHint,
  QFutility,
  FastRoot,
  Improve,
  ProtectPV,
  KExchange,
  QuietSEE,
  QSafety,
  RootCheck,
  Methods
};
constexpr int v5size = v4size + Methods + relations + squares + direction_bins;
// Optional v6 search parameters. Zero preserves the v5 search in each case.
enum Tuning { RootLate, RootDepth, QuietTail, QCount, TuningSize };
constexpr int v6size = v5size + TuningSize;
// Optional v7 suffix. Older models never enable either experiment.
enum Experiment { MateProbe, SearchedPenalty, ExperimentSize };
enum ProbeScope {
  NoProbe,
  RazorOnly,
  WideOnly,
  AllWindows,
  WideOrRazor,
  AfterOnlyEvasion,
  AfterAnyEvasion,
  ExtraQply,
  SparseStalemate,
  ForcedMate,
  WideForcedMate,
  LimitHorizon,
  ForkChecks,
  ExtraForkChecks,
  SwitchAfterOnlyEvasion,
  SwitchAfterKingEvasion,
  SwitchAfterAnyEvasion
};
constexpr int v7size = v6size + ExperimentSize;
// Optional v8 suffix. Zero keeps the v7 search.
enum Selectivity { CaptureReduction, QuietCount, SelectivitySize };
constexpr int v8size = v7size + SelectivitySize;
// Optional v9 quiet move context. Two 98-bin safety tables, then 343
// attack and 49 support bins, all conditioned on the moving piece type.
constexpr int safety_bins = 196, context_bins = 588;
constexpr int v9size = v8size + context_bins;
// Optional v10 material matchup: rooks, horses + cannons, up to two
// pawns, and the opposing advisors + elephants.
constexpr int balance_bins = 3 * 5 * 3 * 5, v10size = v9size + balance_bins;
// Optional v11 zero-window probes for unreduced root alternatives.
constexpr int v11size = v10size + 1;
// v12: signed adjustment to a multiplier of 256, by attacking material.
constexpr int scale_bins = 5 * 5 * 3, v12size = v11size + scale_bins;
// v13: one adjustment per piece type for each pair of attacking forces.
constexpr int phase_bins = 5 * 5 * 7, v13size = v12size + phase_bins;
// v14: minimum internal scout depth and protection from a second reduction.
constexpr int v14size = v13size + 2;
// v15: crossed attackers relative to missing back-rank advisors and elephants.
constexpr int wing_bins = 2 * 4 * 2, v15size = v14size + wing_bins;
// v16: a search-only tempo bonus for the side to move.
constexpr int v16size = v15size + 1;
// v17: negative feedback for replies in the continuation history.
constexpr int v17size = v16size + 1;
// v18: discount the search tempo at or below a total attacking piece count.
constexpr int v18size = v17size + 2;
std::array<int, 2> balance_indices(const Position &);
struct QuietMap {
  std::array<uint8_t, 90> friends, enemy;
  void prepare(const Position &);
  std::array<int, 2> safety(const Position &, Move) const;
};
std::array<int, 2> contacts(const Position &, Move);
bool attacks_major(const Position &, Move);
struct Model {
  bool enabled = false;
  std::array<int, Options> opt{};
  std::array<int, features> weights{};
  std::array<int, squares> policy{};
  std::array<int, Methods> use{};
  std::array<int, relations> interaction{};
  std::array<int, squares> source{};
  std::array<int, direction_bins> directions{};
  std::array<int, TuningSize> tuning{};
  std::array<int, ExperimentSize> experiment{};
  std::array<int, SelectivitySize> selectivity{};
  std::array<int, context_bins> context{};
  std::array<int, balance_bins> balance{};
  bool use_balance = false, root_pvs = false;
  std::array<int, scale_bins> scale{};
  bool use_scale = false;
  std::array<int, phase_bins> phase{};
  bool use_phase = false;
  int scout_depth = 0, guard_reduction = 0;
  std::array<int, wing_bins> wing{};
  bool use_wing = false;
  int tempo = 0, continuation_rate = 0;
  int tempo_threshold = 0, tempo_discount = 0;
  bool safety_order = false, contact_order = false;
  int active = 0;
  bool directional = false;
  // Six support and threat flags, each worth at most 2,000 points.
  std::array<std::array<int16_t, 64>, 7> control_scores{};
  void set(const std::vector<int> &);
  int score(const Position &) const;
  int order(const Position &, Move) const;
};
int bin(char, int);
int direction(char, Move);
std::array<int, relations> describe(const Position &);
std::array<int, features> extract(const Position &);
std::vector<int> load_model(const std::string &);
} // namespace xq

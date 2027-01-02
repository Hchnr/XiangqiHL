#include "search.hpp"
#include "time_control.hpp"
#include <algorithm>
#include <iostream>
#include <sstream>
#include <stdexcept>
using namespace xq;
int main(int argc, char **argv) {
  Game g;
  Search search;
  std::vector<int> profile;
  if (argc == 3 && std::string(argv[1]) == "--model") {
    profile = load_model(argv[2]);
    search.configure(profile);
  } else if (argc != 1)
    return 2;
  Limits defaults;
  bool adaptive_time = false;
  std::string cmd;
  while (std::getline(std::cin, cmd)) {
    std::istringstream in(cmd);
    std::string op, key, val;
    if (!(in >> op))
      continue;
    try {
      if (op == "quit")
        break;
      if (op == "uci") {
        std::cout << "id name XiangqiHL "
                  << (profile.empty()
                          ? "B0 v0.0.3"
                          : profile.size() == v4size ? "HL v0.0.4"
                          : profile.size() == v5size ? "HL v0.0.5"
                          : profile.size() == v6size ? "HL v0.0.6"
                          : profile.size() == v7size ? "HL v0.0.7"
                          : profile.size() == v8size ? "HL v0.0.8"
                          : profile.size() == v9size ? "HL v0.0.9"
                          : profile.size() == v10size ? "HL v0.0.10"
                          : profile.size() == v11size ? "HL v0.0.11"
                          : profile.size() == v12size ? "HL v0.0.12"
                          : profile.size() == v13size ? "HL v0.0.13"
                          : profile.size() == v14size ? "HL v0.0.14"
                          : profile.size() == v15size ? "HL v0.0.15"
                          : profile.size() == v16size ? "HL v0.0.16"
                          : profile.size() == v17size ? "HL v0.0.17"
                                                      : "HL v0.0.18")
                  << "\nid author XiangqiHL\n"
                     "option name Hash type spin default 1 min 1 max 256\n"
                     "option name MultiPV type spin default 1 min 1 max 128\n"
                     "option name Ordering type check default true\n"
                     "option name Table type check default true\n"
                     "option name FastReply type check default false\n"
                     "option name AdaptiveTime type check default false\n"
                     "option name QSearch type check default true\nuciok\n";
      } else if (op == "isready")
        std::cout << "readyok\n";
      else if (op == "ucinewgame") {
        g = Game{};
        search.clear();
      } else if (op == "setoption") {
        std::string name, value;
        if (!(in >> name >> key >> value >> val) || name != "name" ||
            value != "value")
          throw std::invalid_argument("option");
        if (key == "Hash") {
          search = Search(std::stoi(val));
          search.configure(profile);
        } else if (key == "MultiPV")
          defaults.multi = std::stoi(val);
        else if (key == "Ordering")
          defaults.ordering = val == "true";
        else if (key == "Table")
          defaults.table = val == "true";
        else if (key == "FastReply")
          defaults.fast_reply = val == "true";
        else if (key == "AdaptiveTime")
          adaptive_time = val == "true";
        else if (key == "QSearch")
          defaults.qsearch = val == "true";
        else
          throw std::invalid_argument("unknown option");
      } else if (op == "position") {
        in >> key;
        std::string fen = start;
        if (key == "fen") {
          fen.clear();
          for (int i = 0; i < 6; ++i) {
            if (!(in >> val))
              throw std::invalid_argument("short fen");
            fen += val + " ";
          }
        } else if (key != "startpos")
          throw std::invalid_argument("position");
        Game next(fen);
        if (in >> key) {
          if (key != "moves")
            throw std::invalid_argument("moves");
          while (in >> val)
            next.push(Move::parse(val));
        }
        g = std::move(next);
      } else if (op == "go") {
        auto l = defaults;
        int left = -1, inc = 0;
        bool fixed_depth = false;
        const bool red = g.position().turn == Red;
        while (in >> key >> val) {
          if (key == "nodes") {
            l.nodes = std::stoull(val);
          } else if (key == "movetime") {
            l.millis = std::max(1, std::stoi(val));
          } else if (key == "depth") {
            l.depth = std::stoi(val);
            fixed_depth = true;
          } else if (key == (red ? "wtime" : "btime"))
            left = std::stoi(val);
          else if (key == (red ? "winc" : "binc"))
            inc = std::stoi(val);
        }
        const bool bounded = l.nodes || l.millis || fixed_depth;
        const bool automatic = !bounded && left >= 0 && l.multi == 1;
        l.fast_reply = defaults.fast_reply && automatic;
        if (left >= 0)
          l.millis = game_budget(left, inc, l.millis);
        if (adaptive_time && automatic && left >= 1400 && left <= 5000)
          l.adaptive_cap = left - clock_reserve;
        if (!bounded && !l.millis)
          throw std::invalid_argument("bounded go required");
        auto r = search.run(g, l);
        for (int i = 0; i < std::min(l.multi, int(r.lines.size())); ++i) {
          auto &a = r.lines[i];
          std::cout << "info depth " << r.depth << " multipv " << i + 1
                    << " score ";
          if (std::abs(a.score) > win - 1000)
            std::cout << "mate "
                      << (a.score > 0 ? 1 : -1) *
                             ((win - std::abs(a.score) + 1) / 2);
          else
            std::cout << "cp " << a.score;
          std::cout << " nodes " << r.nodes << " pv";
          for (auto m : a.pv)
            std::cout << " " << m.uci();
          std::cout << "\n";
        }
        if (r.adaptive_ms)
          std::cout << "info string adaptive_ms " << r.adaptive_ms << "\n";
        auto &pv = r.lines.front().pv;
        std::cout << "info string qnodes " << r.qnodes << " hints " << r.hints
                  << "\nbestmove " << (pv.empty() ? "0000" : pv.front().uci())
                  << "\n";
      } else
        throw std::invalid_argument("command");
    } catch (const std::exception &e) {
      std::cout << "CRITICAL ERROR " << e.what() << "\n";
    }
    std::cout.flush();
  }
}

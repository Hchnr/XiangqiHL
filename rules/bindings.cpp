#include "game.hpp"
#include "search.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace pybind11::literals;
using namespace xq;

PYBIND11_MODULE(xq_native, m) {
  m.attr("START") = start;
  py::class_<Game>(m, "Game")
      .def(py::init<std::string_view>(), py::arg("fen") = start)
      .def("fen", [](const Game &g) { return g.position().fen(); })
      .def("state",
           [](const Game &g) {
             auto &p = g.position();
             return py::make_tuple(p.fen(), p.id, p.king, p.in_check, p.checks,
                                   p.exempt_reply);
           })
      .def("legal",
           [](const Game &g) {
             std::vector<std::string> out;
             for (auto m : g.legal())
               out.push_back(m.uci());
             return out;
           })
      .def("push",
           [](Game &g, const std::string &s) { g.push(Move::parse(s)); })
      .def("pop", [](Game &g) { return g.pop().uci(); })
      .def("verdict",
           [](const Game &g) {
             auto v = g.verdict();
             return py::make_tuple(v.result, v.reason, v.cycle_start,
                                   v.conduct[Red], v.conduct[Black]);
           })
      .def("captures",
           [](const Game &g) {
             bool witness;
             auto &p = g.position();
             std::vector<std::string> ms;
             for (auto m : p.tactical(witness))
               ms.push_back(m.uci());
             return py::make_tuple(ms, witness, p.has_legal(), p.pieces,
                                   p.attackers, p.placement);
           })
      .def("verify_undo", &Game::verify_undo)
      .def("perft",
           [](const Game &g, int d) { return perft(g.position(), d); });
  m.def("roundtrip", [](std::string s) { return Move::parse(s).uci(); });
  m.def("features", [](const Game &g) { return extract(g.position()); });
  m.def("relations", [](const Game &g) { return describe(g.position()); });
  m.attr("BALANCE_BINS") = balance_bins;
  m.def("balance_indices",
        [](const Game &g) { return balance_indices(g.position()); });
  m.attr("CONTEXT_BINS") = context_bins;
  m.def("quiet_context", [](const Game &g) {
    const auto &p = g.position();
    QuietMap map;
    map.prepare(p);
    py::dict out;
    for (Move move : g.legal()) {
      if (p.piece[move.to])
        continue;
      auto [from, to] = map.safety(p, move);
      auto [attack, support] = contacts(p, move);
      out[py::str(move.uci())] = py::make_tuple(from, to, attack, support);
    }
    return out;
  });
  m.def("direction",
        [](char c, std::string m) { return direction(c, Move::parse(m)); });
  m.def("bin", &bin);
  m.def("model_score", [](const Game &g, const std::vector<int> &v) {
    Model model;
    model.set(v);
    return model.score(g.position());
  });
  m.def("verify_exchange",
        [](const Game &g) { return verify_exchange(g.position()); });
  m.def("exchange", [](const Game &g, const std::string &s) {
    auto m = Move::parse(s);
    auto ms = g.legal();
    if (std::find(ms.begin(), ms.end(), m) == ms.end())
      throw std::invalid_argument("move");
    return exchange(g.position(), m);
  });
  m.def("evaluate", [](const Game &g) { return evaluate(g.position()); });
  py::class_<Search>(m, "Search")
      .def(py::init<int>(), py::arg("mib") = 1)
      .def("clear", &Search::clear)
      .def("configure", &Search::configure)
      .def(
          "run",
          [](Search &e, const Game &g, uint64_t nodes, int depth, int multi,
             bool prune, bool iterative, bool ordering, bool table,
             bool qsearch, std::string force) {
            Limits l{nodes,     depth,    0,     multi,  prune,
                     iterative, ordering, table, qsearch};
            if (!force.empty())
              l.only = Move::parse(force);
            auto r = e.run(g, l);
            py::list lines;
            for (auto &a : r.lines) {
              std::vector<std::string> pv;
              for (auto m : a.pv)
                pv.push_back(m.uci());
              lines.append(py::make_tuple(a.score, pv, a.exact));
            }
            return py::dict("nodes"_a = r.nodes, "depth"_a = r.depth,
                            "qnodes"_a = r.qnodes, "hints"_a = r.hints,
                            "lines"_a = lines);
          },
          py::arg("game"), py::arg("nodes") = 0, py::arg("depth") = 3,
          py::arg("multi") = 1, py::arg("prune") = true,
          py::arg("iterative") = true, py::arg("ordering") = true,
          py::arg("table") = true, py::arg("qsearch") = true,
          py::arg("force") = "");
}

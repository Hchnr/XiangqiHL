#include "game.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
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
      .def("verify_undo", &Game::verify_undo)
      .def("perft",
           [](const Game &g, int d) { return perft(g.position(), d); });
}

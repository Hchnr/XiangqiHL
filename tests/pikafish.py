"""Live acceptance test against the pinned Linux release, never a strength test."""

import argparse
import hashlib
import json
from pathlib import Path

from xq_native import Game

from arena.referee import START, Referee
from arena.replay import canonical, record, replay
from arena.uci import UCI, position_command
from tests.vectors import PERFT, A, B

ENGINE = "Pikafish-Linux-x86-64-universal"
NNUE = "pikafish.nnue"
HASHES = {
    ENGINE: "727828293830de8082a80b224bf47b32700c2d1a441908ea11b3c9197178c20c",
    NNUE: "7d13d73569a9b571ba0eb20cf1596247bc2a42738967e61afef6482b231e900e",
}


def require(condition, details):
    if not condition:
        raise AssertionError(details)


def run(folder, out):
    folder = folder.resolve()
    out.mkdir(exist_ok=True, parents=True)
    for name, expected in HASHES.items():
        path = folder / name
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == expected,
            f"digest mismatch: {path}",
        )
    u = UCI([str(folder / ENGINE)], timeout=30)
    try:
        with u:
            require(u.name == "Pikafish 2026-09-06", u.name)
            u.configure(Threads=1, Hash=128, Ponder=False, EvalFile=folder / NNUE)
            for fen, expected in PERFT.items():
                u.new_game()
                for depth, n in enumerate(expected, 1):
                    total, branches = u.perft(Referee(fen), depth)
                    require(n == total, (fen, depth, n, total))
                    require(set(branches) == set(Game(fen).legal()), (fen, branches))
                    for m, leaves in branches.items():
                        g = Game(fen)
                        g.push(m)
                        require(g.perft(depth - 1) == leaves, (fen, m, depth, leaves))
            for fen, expected in [(A, "a4e4"), (B, "b6e6")]:
                u.new_game()
                ref = Referee(fen)
                if fen == B:
                    ref.push("a4e4")
                move = u.bestmove(ref, 4096)
                require(move == expected, (fen, move))
            records = []
            for _ in range(2):
                u.new_game()
                ref = Referee(START)
                g = Game()
                for i in range(12):
                    expected = "> " + position_command(ref)
                    before = len(u.log)
                    m = u.bestmove(ref, 2048)
                    require(u.log[before] == expected, "incorrect position command")
                    ref.push(m)
                    g.push(m)
                    require(ref.state.fen() == g.fen(), (i, m))
                data = record(START, ref.moves)
                replay(data)
                records.append(data)
            require(records[0] == records[1], "different single-thread opening replay")
            (out / "sample.json").write_text(canonical(records[0]) + "\n")
            return {
                "engine": u.name,
                "sha256": HASHES,
                "perft": 12,
                "searches": 26,
                "repeat_moves": ref.moves,
                "options": sorted(u.options),
            }
    finally:
        (out / "uci.log").write_text("\n".join(u.log) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.folder, args.out), sort_keys=True))

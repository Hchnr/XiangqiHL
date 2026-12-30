"""Stratified differential perft, comparing every root edge with Pikafish."""

import argparse, json, random
from pathlib import Path
from xq_native import Game
from arena.referee import Referee
from arena.uci import UCI
from tests.pikafish import ENGINE, NNUE


def run(pk, paths):
    rng = random.Random(34173)
    rows = json.loads(paths.read_text())
    groups = {k: [] for k in ("opening", "middle", "end")}
    for i, row in enumerate(rows):
        g = Game()
        for j, m in enumerate(row["moves"]):
            g.push(m)
            if g.verdict()[0] != "*":
                break
            count = sum(c.isalpha() for c in g.fen().split()[0])
            group = (
                "opening"
                if j in range(7, 16) and count >= 28
                else "middle"
                if 14 <= count <= 24
                else "end"
                if count <= 10 and len(g.legal()) <= 9
                else None
            )
            if group:
                groups[group].append((i, j + 1))
    with UCI([str(pk / ENGINE)], timeout=90) as u:
        u.configure(Threads=1, Hash=128, Ponder=False, EvalFile=pk / NNUE)
        for stage, samples in groups.items():
            rng.shuffle(samples)
            chosen = set()
            for i, length in samples:
                if i in chosen:
                    continue
                chosen.add(i)
                g, r = Game(), Referee()
                seq = rows[i]["moves"][:length]
                for m in seq:
                    g.push(m)
                    r.push(m)
                assert g.verdict() == r.verdict() and sorted(g.legal()) == sorted(
                    r.legal()
                )
                for depth in [4, 5] if stage == "end" else [4]:
                    total, branches = u.perft(r, depth)
                    actual = {}
                    for m in g.legal():
                        g.push(m)
                        actual[m] = g.perft(depth - 1)
                        g.pop()
                    assert branches == actual and total == sum(actual.values()), (
                        stage,
                        seq,
                        depth,
                        branches,
                        actual,
                    )
                    print(
                        json.dumps(
                            dict(
                                stage=stage,
                                depth=depth,
                                fen=g.fen(),
                                moves=seq,
                                total=total,
                                branches=actual,
                            )
                        ),
                        flush=True,
                    )
                if len(chosen) == 4:
                    break
            assert len(chosen) == 4, (stage, len(chosen))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pk", type=Path)
    ap.add_argument("paths", type=Path)
    args = ap.parse_args()
    run(args.pk.resolve(), args.paths)

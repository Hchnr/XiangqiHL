"""Training traces and cold-table probes. No opponent or test-set feedback."""

import random
import time

from xq_native import Game, Search

from bench.match import header


def probe(e, g, n, identity, ply, variant, force="", multi=1):
    e.clear()
    t = time.monotonic_ns()
    r = e.run(g, nodes=n, depth=64, multi=multi, force=force)
    elapsed = (time.monotonic_ns() - t) // 1000
    lines = r["lines"][:3]
    s, pv, exact = lines[0]
    assert pv and 0 < r["nodes"] <= n and (r["nodes"] == n or r["depth"] == 64)
    return dict(
        probe_id=f"{identity}/{ply}/{variant}/{n}/{force}",
        game_id=identity,
        ply=ply,
        history_ref=f"{identity}:{ply}",
        variant=variant,
        root_move=pv[0],
        nodes_limit=n,
        nodes=r["nodes"],
        qnodes=r["qnodes"],
        elapsed_us=elapsed,
        depth_done=r["depth"],
        score_kind="mate" if abs(s) > 29000 else "cp",
        score=s,
        bound=("exact" if exact else "upper") if r["depth"] else "partial",
        pv=pv,
        best_reply=pv[1] if len(pv) > 1 else None,
        top_moves=lines,
        rule_hits=[],
        multi=multi,
    )


def train(opening, pair):
    data = header(opening, pair, "self", ["B0", "B0"], [0, 0])
    rng = random.Random(data["seed"])
    g = Game()
    e = Search()
    for m in data["moves"]:
        g.push(m)
    while (v := g.verdict())[0] == "*":
        ply = len(data["moves"])
        early = ply - data["prefix"] < 6
        row = probe(e, g, 2000, data["game_id"], ply, "self", multi=3 if early else 1)
        m = row["root_move"]
        if early and row["depth_done"]:
            close = [
                pv[0]
                for s, pv, exact in row["top_moves"]
                if exact and s >= row["score"] - 25
            ]
            m = rng.choice(close)
        g.push(m)
        row.update(played=m, exploration=m != row["root_move"])
        data["trace"].append(row)
        data["moves"].append(m)
    data.update(result=v[0], reason=v[1], final=g.fen())
    return data

"""Paired fixed-node games. Each independent process runs one search at a time."""

from collections import Counter
from statistics import mean
import xq_native as xq
from learn.model import engine

NODES = 2000


def game(op, players, nodes=NODES):
    g = xq.Game()
    for move in op["moves"]:
        g.push(move)
    engines = list(map(engine, players))
    moves = []
    trace = []
    while (v := g.verdict())[0] == "*":
        i = (len(op["moves"]) + len(moves)) % 2
        r = engines[i].run(g, nodes=nodes, depth=64)
        s, pv, _ = r["lines"][0]
        if not pv or not (
            0 < r["nodes"] <= nodes and (r["nodes"] == nodes or r["depth"] == 64)
        ):
            raise RuntimeError("bad root search")
        moves.append(pv[0])
        trace.append([r["nodes"], r["qnodes"], r["depth"], s])
        g.push(pv[0])
    return dict(moves=moves, result=v[0], reason=v[1], trace=trace, final=g.fen())


def pair(job):
    op, candidate, opponent, role = job
    games = [None, None]
    for side in (op["seed"] % 2, 1 - op["seed"] % 2):
        games[side] = game(op, [candidate, opponent][:: 1 if side == 0 else -1])
    return dict(family=op["family_id"], role=role, games=games)


def score(g, side):
    if g["result"] == "1/2-1/2":
        return 0.5
    return float((g["result"] == "1-0") == (side == 0))


def aggregate(pairs):
    if len(set(p["family"] for p in pairs)) != len(pairs):
        raise ValueError("duplicate family")
    red, black = zip(*[[score(g, i) for i, g in enumerate(p["games"])] for p in pairs])
    counts = Counter(red + black)
    changed = sum(p["games"][0]["moves"] != p["games"][1]["moves"] for p in pairs)
    return dict(
        w=counts[1],
        d=counts[0.5],
        l=counts[0],
        score=mean(red + black),
        red=mean(red),
        black=mean(black),
        different=changed,
    )

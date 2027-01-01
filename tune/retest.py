"""Independent 4k-node development checks. These do not consume timed pools."""

import argparse
import gzip
import json
from multiprocessing import Pool
from pathlib import Path

import xq_native as xq

from arena.referee import Referee
from bench.archive import digest, encoded
from learn.duel import aggregate, game, score
from learn.model import identity
from learn.run import save
from tools.confirm600 import pieces_of, resample
from tune.openings import SHA
from tune.recipes import PARENT, variants
from tune.screen import jobs, verify_record

# Exclusive 256-family blocks, counted from the end of screen. Choose each
# block once before playing it. Never allocate the same families to a pilot.
BLOCKS = {41: 96, 44: 92, 46: 88, 48: 84}
NODES = 4000
COUNT = 256


def play(task):
    op, candidate, parent = task
    games = [None, None]
    for side in (op["seed"] % 2, 1 - op["seed"] % 2):
        g = game(op, [candidate, parent][:: 1 if side == 0 else -1], nodes=NODES)
        ref = Referee()
        for move in op["moves"] + g["moves"]:
            ref.push(move)
        if ref.state.fen() != g["final"] or ref.verdict()[:2] != (
            g["result"],
            g["reason"],
        ):
            raise ValueError("independent referee disagrees")
        games[side] = g
    return dict(family=op["family_id"], role="retest", games=games)


def run(root, slot, pool):
    if digest(root / "pools.json") != SHA:
        raise ValueError("unexpected opening pool")
    pools = json.loads((root / "pools.json").read_bytes())
    base, recipes = variants()
    label, v = recipes[slot]
    source = root / f"pilot{slot:02}.gz"
    pilot = json.loads(gzip.decompress(source.read_bytes()))
    first = jobs(pools, slot, v, base)
    if not verify_record(pilot, slot, first)["passed"]:
        raise ValueError("candidate did not pass screening")
    start = BLOCKS[slot] * 64
    ops = pools["screen"][start : start + COUNT]
    if len(ops) != COUNT or len({x["family_id"] for x in ops}) != COUNT:
        raise ValueError("incomplete or repeated retest families")
    if {x["family_id"] for x in ops} & {t[0]["family_id"] for t in first}:
        raise ValueError("overlapping pilot and retest")
    folder = root / f"retest{slot:02}"
    folder.mkdir()
    cfg = dict(
        slot=slot,
        label=label,
        model=identity(v),
        parent=PARENT,
        nodes=NODES,
        pilot=digest(source),
        pools=SHA,
        first=start,
        count=COUNT,
        native=digest(Path(xq.__file__)),
    )
    save(folder / "config.json", encoded(cfg))
    save(folder / "trial.txt", (" ".join(map(str, v)) + "\n").encode())
    games = pool.map(play, [(op, v, base) for op in ops], chunksize=1)
    path = folder / "pairs.gz"
    save(path, gzip.compress(encoded(games), compresslevel=2, mtime=0))
    values = [sum(score(g, c) for c, g in enumerate(p["games"])) / 2 for p in games]
    lo, lower, hi = resample(values, pieces_of(ops), [0.025, 0.05, 0.975])
    report = dict(
        **aggregate(games), pairs_sha=digest(path), lower95=lower, ci95=[lo, hi]
    )
    save(folder / "report.json", encoded(report))
    print(slot, label, report, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("slot", type=int, choices=BLOCKS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with Pool(args.workers) as pool:
        run(args.root, args.slot, pool)

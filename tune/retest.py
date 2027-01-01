"""Independent 4k-node development checks. These do not consume timed pools."""

import argparse
import fcntl
import gzip
import json
from multiprocessing import Pool
from pathlib import Path

import xq_native as xq

from arena.referee import Referee
from bench.archive import digest, encoded
from learn.duel import aggregate, game, score
from learn.model import identity
from tools.confirm600 import model_bytes, pieces_of, resample, write_once
from tune.openings import SHA
from tune.recipes import PARENT, variants
from tune.screen import jobs, verify_record

# Exclusive 256-family blocks, counted from the end of screen. Choose each
# block once before playing it. Never allocate the same families to a pilot.
BLOCKS = {41: 96, 44: 92, 46: 88, 48: 84}
NODES = 4000
COUNT = 256


def config(root, slot, label, v):
    return dict(
        slot=slot,
        label=label,
        model=identity(v),
        parent=PARENT,
        nodes=NODES,
        pilot=digest(root / f"pilot{slot:02}.gz"),
        pools=SHA,
        first=BLOCKS[slot] * 64,
        count=COUNT,
        native=digest(Path(xq.__file__)),
    )


def validate(op, pair, *, replay=False):
    if (
        pair["family"] != op["family_id"]
        or pair["role"] != "retest"
        or len(pair["games"]) != 2
    ):
        raise ValueError("unexpected validation pairs")
    for g in pair["games"]:
        if (
            g["result"] not in {"1-0", "0-1", "1/2-1/2"}
            or not g["moves"]
            or len(g["moves"]) != len(g["trace"])
        ):
            raise ValueError("incomplete game")
        for n, q, depth, _ in g["trace"]:
            if not (
                0 <= q <= n
                and 0 < n <= NODES
                and 0 <= depth <= 64
                and (n == NODES or depth == 64)
            ):
                raise ValueError("wrong node budget")
        if replay:
            ref = Referee()
            for move in op["moves"] + g["moves"]:
                ref.push(move)
            if ref.state.fen() != g["final"] or ref.verdict()[:2] != (
                g["result"],
                g["reason"],
            ):
                raise ValueError("independent referee disagrees")


def play(task):
    op, candidate, parent, path = task
    if not path.exists():
        games = [None, None]
        for side in (op["seed"] % 2, 1 - op["seed"] % 2):
            games[side] = game(
                op, [candidate, parent][:: 1 if side == 0 else -1], nodes=NODES
            )
        pair = dict(family=op["family_id"], role="retest", games=games)
        write_once(path, gzip.compress(encoded(pair), compresslevel=2, mtime=0))
    result = json.loads(gzip.decompress(path.read_bytes()))
    validate(op, result, replay=True)
    return result


def summarize(ops, games, path):
    values = [sum(score(g, c) for c, g in enumerate(p["games"])) / 2 for p in games]
    lo, lower, hi = resample(values, pieces_of(ops), [0.025, 0.05, 0.975])
    return dict(
        **aggregate(games), pairs_sha=digest(path), lower95=lower, ci95=[lo, hi]
    )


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
    folder.mkdir(exist_ok=True)
    with (folder / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (folder / "config.json").exists() and (
            any(folder.glob("*.gz")) or (folder / "report.json").exists()
        ):
            raise ValueError("retest archive has no config")
        write_once(folder / "config.json", config(root, slot, label, v))
        write_once(folder / "trial.txt", model_bytes(v))
        path = folder / "pairs.gz"
        if (folder / "report.json").exists():
            frozen = json.loads((folder / "report.json").read_bytes())
            if not path.is_file() or digest(path) != frozen["pairs_sha"]:
                raise ValueError("published retest lost or changed")
        if path.exists():
            games = json.loads(gzip.decompress(path.read_bytes()))
            for op, p in zip(ops, games, strict=True):
                validate(op, p, replay=True)
        else:
            tasks = [
                (op, v, base, folder / f"pair-{i:03}.gz") for i, op in enumerate(ops)
            ]
            games = pool.map(play, tasks, chunksize=1)
            write_once(path, gzip.compress(encoded(games), compresslevel=2, mtime=0))
        report = summarize(ops, games, path)
        write_once(folder / "report.json", report)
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

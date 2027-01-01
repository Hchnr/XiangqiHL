"""Independent 4k-node development checks. These do not consume timed pools."""

import argparse
import fcntl
import gzip
import json
from multiprocessing import Pool
from pathlib import Path

import xq_native as xq

from bench.archive import digest, encoded
from learn.duel import aggregate, game, score
from learn.model import identity
from tools.confirm600 import model_bytes, pieces_of, resample, write_once
from tune.recipes import NEXT, PARENT, PROBES, S46
from tune.screen import (
    jobs,
    load_series,
    pool_sha,
    replay_pair,
    validate_games,
    verify_record,
)

# Exclusive 256-family blocks, counted from the end of screen. Choose each
# block once before playing it. Never allocate the same families to a pilot.
BLOCKS = {41: 96, 44: 92, 46: 88, 48: 84}
REFINEMENTS = range(NEXT, PROBES.start)
RESERVED = (80, 76, 72, 68)
# S68–83 use a dedicated retest split. Block units are still 64 families.
PROBE_BLOCKS = (0, 4, 8, 12)
NODES = 4000
COUNT = 256


def allocate(scores, *, probes=False):
    """Only rank complete development slates, never partial results."""
    if set(scores) != set(PROBES if probes else REFINEMENTS):
        raise ValueError("incomplete S46 screening results")
    qualified = sorted(
        (i for i, r in scores.items() if r["passed"]),
        key=lambda i: (-scores[i]["screen"]["score"], -scores[i]["anchor"]["score"], i),
    )
    return dict(zip(qualified, PROBE_BLOCKS if probes else RESERVED))


def plan(root, pool, *, probes=False):
    slots = PROBES if probes else REFINEMENTS
    pools, base, recipes = load_series(root, probes)
    scores, inputs, plies = {}, {}, {}
    paths = {slot: root / f"pilot{slot:02}.gz" for slot in slots}
    if not all(path.is_file() for path in paths.values()):
        raise ValueError("incomplete S46 screening results")
    for slot, path in paths.items():
        inputs[slot] = digest(path)
        pilot = json.loads(gzip.decompress(path.read_bytes()))
        tasks = jobs(pools, slot, recipes[slot][1], base)
        scores[slot] = verify_record(pilot, slot, tasks)
        counts = pool.map(
            replay_pair, list(zip(tasks, pilot["pairs"], strict=True)), chunksize=1
        )
        plies[slot] = sum(counts)
        print(slot, "rechecked", plies[slot], "plies", flush=True)
    if any(digest(path) != inputs[slot] for slot, path in paths.items()):
        raise ValueError("pilot changed during selection")
    blocks = allocate(scores, probes=probes)
    write_once(
        root / "refinements.json",
        dict(
            pools=pool_sha(slots.start),
            parent=S46,
            pilots=inputs,
            plies=plies,
            blocks=blocks,
        ),
    )
    return blocks


def config(root, slot, label, v, *, block=None):
    return dict(
        slot=slot,
        label=label,
        model=identity(v),
        parent=PARENT if slot < NEXT else S46,
        nodes=NODES,
        pilot=digest(root / f"pilot{slot:02}.gz"),
        pools=pool_sha(slot),
        first=(BLOCKS[slot] if block is None else block) * 64,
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
    validate_games(op, pair, NODES, replay=replay)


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


def run(root, slot, pool, *, block=None):
    pools, base, recipes = load_series(root, slot in PROBES)
    label, v = recipes[slot]
    source = root / f"pilot{slot:02}.gz"
    pilot = json.loads(gzip.decompress(source.read_bytes()))
    first = jobs(pools, slot, v, base)
    if not verify_record(pilot, slot, first)["passed"]:
        raise ValueError("candidate did not pass screening")
    cfg = config(root, slot, label, v, block=block)
    if slot >= NEXT:
        selection = json.loads((root / "refinements.json").read_bytes())
        if (
            selection["pools"] != cfg["pools"]
            or selection["parent"] != cfg["parent"]
            or selection["pilots"][str(slot)] != cfg["pilot"]
            or selection["blocks"].get(str(slot)) != block
        ):
            raise ValueError("retest does not match verified selection")
    opponent = first[0][2]
    if identity(opponent) != cfg["parent"]:
        raise ValueError("wrong retest opponent")
    start = cfg["first"]
    split = "retest" if slot in PROBES else "screen"
    ops = pools[split][start : start + COUNT]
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
        write_once(folder / "config.json", cfg)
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
                (op, v, opponent, folder / f"pair-{i:03}.gz")
                for i, op in enumerate(ops)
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
    parser.add_argument("slot", choices=[*map(str, BLOCKS), "refinements", "probes"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with Pool(args.workers) as pool:
        if args.slot in ("refinements", "probes"):
            blocks = plan(args.root, pool, probes=args.slot == "probes")
            print("S46 validation blocks", blocks, flush=True)
            for slot, block in blocks.items():
                run(args.root, slot, pool, block=block)
        else:
            run(args.root, int(args.slot), pool)

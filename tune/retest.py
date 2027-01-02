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
from tune.openings import (
    DIRECT225_SHA,
    DIRECT244_SHA,
    DIRECT259_SHA,
    DIRECT266_SHA,
    rebuild,
)
from tune.recipes import (
    NEXT,
    PARENT,
    PROBES,
    S70,
    S156,
    S225,
    S244,
    S259,
    S266,
    parent_sha,
    read,
)
from tune.screen import (
    SERIES,
    jobs,
    load_series,
    pool_sha,
    replay_pair,
    slot_series,
    validate_games,
    verify_record,
)

# Exclusive 256-family blocks, counted from the end of screen. Choose each
# block once before playing it. Never allocate the same families to a pilot.
BLOCKS = {41: 96, 44: 92, 46: 88, 48: 84}
REFINEMENTS = range(NEXT, PROBES.start)
RESERVED = (80, 76, 72, 68)
# S68 and later use dedicated retest splits in units of 64 families.
PROBE_BLOCKS = (0, 4, 8, 12)
NODES = 4000
COUNT = 256
BASELINES = {70: S70, 156: S156, 225: S225, 244: S244, 259: S259, 266: S266}
DIRECT_POOLS = {225: DIRECT225_SHA, 244: DIRECT244_SHA, 259: DIRECT259_SHA, 266: DIRECT266_SHA}


def slate(group):
    if group == "refinements":
        return REFINEMENTS, RESERVED
    spec = SERIES[group]
    return spec.slots, PROBE_BLOCKS[: spec.sizes["retest"] // COUNT]


def allocate(scores, *, group="refinements"):
    """Only rank complete development slates, never partial results."""
    slots, blocks = slate(group)
    if set(scores) != set(slots):
        raise ValueError("incomplete screening results")
    qualified = sorted(
        (i for i, r in scores.items() if r["passed"]),
        key=lambda i: (-scores[i]["screen"]["score"], -scores[i]["anchor"]["score"], i),
    )
    return dict(zip(qualified, blocks))


def plan(root, pool, *, group="refinements"):
    slots, _ = slate(group)
    pools, base, recipes = load_series(root, group)
    scores, inputs, plies = {}, {}, {}
    paths = {slot: root / f"pilot{slot:02}.gz" for slot in slots}
    if not all(path.is_file() for path in paths.values()):
        raise ValueError("incomplete screening results")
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
    blocks = allocate(scores, group=group)
    write_once(
        root / "refinements.json",
        dict(
            pools=pool_sha(slots.start),
            parent=parent_sha(slots.start),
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
        parent=parent_sha(slot),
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
    group = slot_series(slot)
    pools, base, recipes = load_series(root, group)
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
    split = "screen" if group == "refinements" else "retest"
    ops = pools[split][start : start + COUNT]
    if {x["family_id"] for x in ops} & {t[0]["family_id"] for t in first}:
        raise ValueError("overlapping pilot and retest")
    run_block(root / f"retest{slot:02}", cfg, ops, v, opponent, pool)


def baseline(root, pool, *, slot=70):
    """Post-selection check against R595, outside the candidate ranking."""
    if slot not in BASELINES:
        raise ValueError("unknown baseline")
    pools, base, recipes = load_series(root, slot_series(slot))
    sha = BASELINES[slot]
    v = read(f"models/dev595/s{slot}.txt", sha, len(recipes[slot][1]))
    if v != recipes[slot][1] or identity(base) != PARENT:
        raise ValueError("wrong baseline models")
    selection = root / "refinements.json"
    blocks = {}
    if selection.exists() or slot != 70:
        selected = json.loads(selection.read_bytes())
        blocks = selected["blocks"]
        if slot != 70 and (
            selected["pools"] != pool_sha(slot)
            or selected["parent"] != parent_sha(slot)
            or str(slot) not in blocks
        ):
            raise ValueError("inconsistent selection")
    if slot in DIRECT_POOLS:
        # Candidate selection consumed both retest blocks in these series.
        pools = json.loads(rebuild(pool, group=f"direct{slot}"))
        pool_id, first = DIRECT_POOLS[slot], 0
    else:
        pool_id, first = pool_sha(slot), len(pools["retest"]) - COUNT
        if any(64 * b + COUNT > first for b in blocks.values()):
            raise ValueError("baseline overlaps a retest")
    cfg = dict(
        slot=slot,
        label=f"S{slot} vs R595",
        model=sha,
        parent=PARENT,
        nodes=NODES,
        pools=pool_id,
        first=first,
        count=COUNT,
        native=digest(Path(xq.__file__)),
    )
    ops = pools["retest"][first : first + COUNT]
    run_block(root / f"baseline{slot}", cfg, ops, v, base, pool)


def run_block(folder, cfg, ops, v, opponent, pool):
    if len(ops) != COUNT or len({x["family_id"] for x in ops}) != COUNT:
        raise ValueError("incomplete or repeated retest families")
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
    print(cfg["slot"], cfg["label"], report, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    baselines = {"baseline" if i == 70 else f"baseline{i}": i for i in BASELINES}
    parser.add_argument("slot", choices=[*map(str, BLOCKS), *SERIES, *baselines])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with Pool(args.workers) as pool:
        if args.slot in baselines:
            baseline(args.root, pool, slot=baselines[args.slot])
        elif args.slot in SERIES:
            blocks = plan(args.root, pool, group=args.slot)
            print(args.slot, "validation blocks", blocks, flush=True)
            for slot, block in blocks.items():
                run(args.root, slot, pool, block=block)
        else:
            run(args.root, int(args.slot), pool)

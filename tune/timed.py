"""Single-host, resumable 10+0.1 UCI comparison with the original R595 build."""

import argparse
import fcntl
import gzip
import json
import os
from functools import partial
from multiprocessing import Pool, Queue
from pathlib import Path

import xq_native as xq
from arena.uci import UCI
from bench import batch
from bench.archive import digest, encoded
from bench.confirm import check
from learn.duel import aggregate, score
from learn.model import identity
from learn.run import save
from tools.confirm600 import (
    BUILD_SHA,
    CLOCK,
    NODES as MATCH_NODES,
    model_bytes,
    pieces_of,
    play,
    resample,
    start_engine,
    write_once,
)
from tune.openings import SHA, SIZES
from tune.recipes import PARENT, S46, read, variants
from tune.retest import BLOCKS, COUNT, config, summarize, validate

STAGES = ("smoke", "pre", "confirm")
ROLES = ["Trial", "R595"]
ALL_STAGES = (*STAGES, "ablate")
CONTROL_ROLES = ["Trial", "Control"]
NAMES = {
    "Trial": "XiangqiHL HL v0.0.6",
    "Control": "XiangqiHL HL v0.0.6",
    "R595": "XiangqiHL HL v0.0.5",
}


def connect(stack, role, cpu, mib, commands, *, names=NAMES, options=None):
    if role == "pika":
        return start_engine(stack, role, cpu, mib, commands)
    argv = ["taskset", "-c", str(cpu), *commands[role]]
    u = stack.enter_context(UCI(argv, timeout=45))
    expected = names[role]
    if u.name != expected:
        raise ValueError(f"{role}: got {u.name!r}, expected {expected!r}")
    u.configure(Hash=mib, **(options or {}).get(role, {}))
    u.new_game()
    return u


def select(root, pools):
    """Choose once on disjoint 4k games. Timed results cannot change this choice."""
    _, recipes = variants()
    return select_retests(root, pools["screen"], recipes, BLOCKS)


def select_retests(root, openings, recipes, blocks, *, pool=None):
    """Require all allocated blocks. Optionally replay each game before ranking."""
    if not blocks:
        raise ValueError("no qualifying candidates")
    reports = {}
    for slot, block in blocks.items():
        folder = root / f"retest{slot:02}"
        cfg = json.loads((folder / "config.json").read_bytes())
        report = json.loads((folder / "report.json").read_bytes())
        path = folder / "pairs.gz"
        label, v = recipes[slot]
        if (
            cfg != config(root, slot, label, v, block=block)
            or (folder / "trial.txt").read_bytes() != model_bytes(v)
            or digest(path) != report["pairs_sha"]
        ):
            raise ValueError(f"unexpected validation inputs: {slot}")
        pairs = json.loads(gzip.decompress(path.read_bytes()))
        ops = openings[64 * block : 64 * block + COUNT]
        if len(ops) != COUNT or len(pairs) != COUNT:
            raise ValueError("incomplete validation pairs")
        tasks = zip(ops, pairs, strict=True)
        if pool is None:
            for op, p in tasks:
                validate(op, p)
        else:
            pool.starmap(partial(validate, replay=True), tasks)
        if report != summarize(ops, pairs, path):
            raise ValueError(f"unexpected validation pairs: {slot}")
        reports[slot] = report
    winner = max(sorted(reports), key=lambda s: reports[s]["score"])
    if reports[winner]["score"] <= 0.5:
        raise ValueError("no candidate ahead on the independent 4k development games")
    return winner, recipes[winner][1], reports


def verify(op, key, games, *, roles=ROLES, mode="timed"):
    if [g["color"] for g in games] != ["w", "b"]:
        raise ValueError("incomplete swapped pair")
    for i, g in enumerate(games):
        if (
            g["engine_ids"] != roles[:: 1 if i == 0 else -1]
            or g["pair_id"] != key
            or g["family_id"] != op["family_id"]
            or g["seed"] != op["seed"]
            or g["moves"][: g["prefix"]] != op["moves"]
            or g["clock"] != (list(CLOCK) if mode == "timed" else [0, 0])
        ):
            raise ValueError(f"bad game header {key}")
        check(g)
        if mode != "timed":
            for ply, t in enumerate(g["trace"], g["prefix"]):
                external = g["engine_ids"][ply % 2] == "pika"
                budget = int(mode) if external else MATCH_NODES
                if t["go"] != f"go nodes {budget}":
                    raise ValueError("wrong UCI node command")
                # The external engine may overrun a small node limit.
                if not external and not (
                    0 < t["nodes"] <= budget
                    and (t["nodes"] == budget or t["depth"] == 64)
                ):
                    raise ValueError("unexpected node count")
    return dict(family=op["family_id"], games=games)


def work(task, *, roles=ROLES, mode="timed", names=NAMES, options=None):
    op, key, directory, commands = task
    path = directory / f"{key}.gz"
    if not path.exists():
        colors = "wb" if op["seed"] % 2 else "bw"
        connector = partial(connect, names=names, options=options)
        games = [
            play(op, key, color, mode, batch.cores, roles, commands, connect=connector)
            for color in colors
        ]
        games.sort(key=lambda g: g["color"] != "w")
        save(path, gzip.compress(encoded(games), compresslevel=2, mtime=0))
    games = json.loads(gzip.decompress(path.read_bytes()))
    pair = verify(op, key, games, roles=roles, mode=mode)
    if options:
        for game in games:
            for role, log in zip(game["engine_ids"], game["uci"], strict=True):
                for name, value in options[role].items():
                    prefix = f"> setoption name {name} value "
                    text = str(value).lower() if isinstance(value, bool) else str(value)
                    if [s for s in log if s.startswith(prefix)] != [prefix + text]:
                        raise ValueError(f"unexpected UCI setting {key} {role} {name}")
    return pair, digest(path)


def summary(ops, records):
    pairs, digests = zip(*records)
    values = [sum(score(g, c) for c, g in enumerate(p["games"])) / 2 for p in pairs]
    lo, lower, hi = resample(values, pieces_of(ops), [0.025, 0.05, 0.975])
    nodes = [0, 0]
    moves = [0, 0]
    faults = 0
    for pair in pairs:
        for c, g in enumerate(pair["games"]):
            faults += "failure" in g
            for ply, t in enumerate(g["trace"], g["prefix"]):
                role = (ply % 2) ^ c
                nodes[role] += t["nodes"]
                moves[role] += 1
    return dict(
        **aggregate(pairs),
        lower95=lower,
        ci95=[lo, hi],
        faults=faults,
        nodes=nodes,
        moves=moves,
        files=list(digests),
    )


def preflight(dest, stages=ALL_STAGES, sizes=SIZES):
    """Never regenerate the inputs to a published stage or relabel orphan games."""
    if not (dest / "manifest.json").exists() and (
        any(dest.glob("*.gz")) or any(dest.glob("*.json"))
    ):
        raise ValueError("timed archive has no manifest")
    if not (dest / "control.json").exists() and (
        any(dest.glob("ablate-*.gz")) or (dest / "ablate.json").exists()
    ):
        raise ValueError("ablation archive has no control binding")
    for stage in stages:
        report = dest / f"{stage}.json"
        if report.exists():
            hashes = json.loads(report.read_bytes())["files"]
            if len(hashes) != sizes[stage]:
                raise ValueError(f"incomplete {stage} report")
            for i, sha in enumerate(hashes):
                path = dest / f"{stage}-{i:03}.gz"
                if not path.is_file() or digest(path) != sha:
                    raise ValueError(f"published pair lost or changed: {path}")


def control_model(v, base):
    """Remove exactly the learned prior from S46, retaining all search parameters."""
    if identity(v) != S46 or identity(base) != PARENT:
        raise ValueError("unexpected ablation inputs")
    return base + v[-4:]


def run(root, trial, parent, workers, stages):
    if digest(root / "pools.json") != SHA or digest(parent) != BUILD_SHA:
        raise ValueError("expected the frozen opening pool and original build/6/b0")
    pools = json.loads((root / "pools.json").read_bytes())
    slot, v, reports = select(root, pools)
    base = Path("models/hl600/selected.txt").resolve()
    parent_model = read(base, PARENT)
    dest = root / "timed"
    dest.mkdir(exist_ok=True)
    with (dest / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight(dest)
        candidate = dest / "trial.txt"
        write_once(candidate, model_bytes(v))
        commands = dict(
            Trial=[str(trial), "--model", str(candidate)],
            R595=[str(parent), "--model", str(base)],
        )
        binaries = [trial, parent, candidate, base, Path(xq.__file__)]
        frozen = [digest(p) for p in binaries]
        cfg = dict(
            slot=slot,
            model=identity(v),
            parent=PARENT,
            files=frozen,
            pools=SHA,
            clock=CLOCK,
            reports=reports,
            stages=STAGES,
            host=os.uname().nodename,
            roles=ROLES,
        )
        write_once(dest / "manifest.json", cfg)
        if stages == "ablate":
            control = dest / "control.txt"
            profile = control_model(v, parent_model)
            write_once(control, model_bytes(profile))
            write_once(
                dest / "control.json",
                dict(
                    manifest=digest(dest / "manifest.json"),
                    model=identity(profile),
                    binary=digest(trial),
                    file=digest(control),
                    roles=CONTROL_ROLES,
                    stage="ablate",
                    pairs=SIZES["ablate"],
                ),
            )
            commands["Control"] = [str(trial), "--model", str(control)]
            binaries.append(control)
            # The original manifest covers only the parent comparison.
            frozen = [*frozen, digest(control)]
        run_stages(
            pools,
            dest,
            commands,
            binaries,
            frozen,
            workers,
            ALL_STAGES[: ALL_STAGES.index(stages) + 1],
        )


def run_stages(
    pools,
    dest,
    commands,
    binaries,
    frozen,
    workers,
    stages,
    *,
    roles=ROLES,
    names=NAMES,
    sizes=SIZES,
    options=None,
):
    cpus = batch.slots()
    if workers < 1 or 2 * workers > len(cpus):
        raise ValueError("each match needs two CPU slots")
    queue = Queue()
    for i in range(workers):
        queue.put(cpus[2 * i : 2 * i + 2])
    with Pool(workers, initializer=batch.init, initargs=(queue,)) as pool:
        for stage in stages:
            ops = pools[stage]
            if len(ops) != sizes[stage]:
                raise ValueError(stage)
            tasks = [
                (op, f"{stage}-{i:03}", dest, commands) for i, op in enumerate(ops)
            ]
            rows = []
            players = CONTROL_ROLES if stage == "ablate" else roles
            worker = partial(work, roles=players, names=names, options=options)
            for record in pool.imap(worker, tasks, chunksize=1):
                rows.append(record)
                if len(rows) % 8 == 0:
                    print(stage, len(rows), "pairs checked", flush=True)
            if frozen != [digest(p) for p in binaries]:
                raise ValueError("binary or model changed during timed play")
            result = summary(ops, rows)
            write_once(dest / f"{stage}.json", result)
            print(stage, {k: v for k, v in result.items() if k != "files"}, flush=True)
            if result["faults"]:
                raise RuntimeError("faults during timed play; inspect archived pairs")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--parent", type=Path, default=Path("build/6/b0"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--through", choices=ALL_STAGES, default="smoke")
    args = parser.parse_args()
    run(
        args.root.resolve(),
        args.trial.resolve(),
        args.parent.resolve(),
        args.workers,
        args.through,
    )

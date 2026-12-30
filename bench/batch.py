"""Register first. Workers publish locally atomic shards, never append to a shared log."""

import argparse
import json
import multiprocessing as mp
import os
import random
import socket
import time
from pathlib import Path

from bench import archive
from bench.match import play
from bench.selfplay import train


def slots():
    bycore = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        core = (
            Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            .read_text()
            .strip()
        )
        bycore.setdefault(core, []).append(cpu)
    return [group[i] for i in range(2) for group in bycore.values() if len(group) > i]


def tasks(kind):
    if kind in ("pilot", "rest", "train"):
        ix = {"pilot": range(256), "rest": range(256, 2000), "train": range(2000)}[kind]
        return [(f"s{i:04d}", "self", i) for i in ix]
    if kind == "ladder":
        return [
            (f"{m}-{i:02d}", m, i)
            for i in range(64)
            for m in ("plain", "1000", "10000", "100000")
        ]
    if kind == "smoke":
        return [(f"smoke-{i}", "smoke", i) for i in range(64, 74)]
    if kind == "timed":
        return [(f"timed-{i}", "timed", i) for i in range(74, 90)]
    raise ValueError(kind)


def init(q):
    global cores
    cores = q.get()
    if len(cores) == 1:
        os.sched_setaffinity(0, cores)


def work(task):
    pair, mode, i = task
    opening = pool[i]
    t = time.monotonic()
    if mode == "self":
        games = [train(opening, pair)]
    else:
        colors = list("wb")
        random.Random(opening["seed"]).shuffle(colors)
        games = [play(opening, pair, c, mode, cores) for c in colors]
    archive.publish(root, socket.gethostname(), pair, games)
    return (
        pair,
        round(time.monotonic() - t, 3),
        sum(len(g["trace"]) for g in games),
        [g.get("failure") for g in games if "failure" in g],
    )


def main():
    global root, pool
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "kind", choices=["smoke", "ladder", "timed", "pilot", "rest", "train"]
    )
    ap.add_argument("root", type=Path)
    ap.add_argument("jobs", type=int)
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    args = ap.parse_args()
    root = args.root
    items = tasks(args.kind)
    training = items[0][1] == "self"
    split = "train" if training else "dev"
    path = Path("pools") / (split + ".jsonl")
    pool = [json.loads(x) for x in path.read_text().splitlines()]
    cfg = dict(
        expected=[i[0] for i in items],
        colors=["self"] if training else ["b", "w"],
        version="v0.0.3",
        schema=1,
        pool_sha=archive.digest(path),
        binary_sha=archive.digest(Path("build/b0")),
        source_sha=archive.digest(Path("freeze.sha256")),
        rules_sha=archive.digest(Path("rules/game.cpp")),
        parent_id="v0.0.2",
        search_config=args.kind,
        seed=2026123003,
        parts=args.parts,
    )
    if args.register:
        archive.create(root, cfg)
        return
    assert json.loads((root / "run.json").read_text()) == dict(cfg, run_id=root.name)
    cpus = slots()
    width = 1 if training else 2
    assert args.jobs * width <= len(cpus)
    q = mp.Queue()
    for i in range(args.jobs):
        q.put(cpus[width * i : width * (i + 1)])
    t = time.monotonic()
    with mp.Pool(args.jobs, initializer=init, initargs=(q,)) as workers:
        for rec in workers.imap_unordered(work, items[args.part :: args.parts]):
            print(round(time.monotonic() - t, 3), *rec, flush=True)


if __name__ == "__main__":
    main()

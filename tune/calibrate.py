"""Paired external calibration, using only the post-R595 target openings."""

import argparse
import fcntl
import json
import os
from multiprocessing import Pool, Queue
from pathlib import Path

from bench import batch
from bench.archive import digest
from hl.layout import SIZE
from learn.duel import aggregate, score
from tests.pikafish import HASHES
from tools.confirm600 import BUILD_SHA, NODES, paired_diff, pieces_of, write_once
from tune.openings import SHA, SIZES
from tune.recipes import PARENT, S46, read
from tune.timed import ROLES, work

BUDGET = "300"


def summarize(ops, records):
    result, values = {}, []
    families = [op["family_id"] for op in ops]
    for role in ROLES:
        pairs, files = zip(*records[role])
        if [p["family"] for p in pairs] != families:
            raise ValueError("unpaired external comparison")
        if any("failure" in g for p in pairs for g in p["games"]):
            raise ValueError("fault during calibration")
        values.append(
            [sum(score(g, i) for i, g in enumerate(p["games"])) / 2 for p in pairs]
        )
        result[role] = dict(**aggregate(pairs), files=list(files))
    result["difference"] = paired_diff(*values, pieces_of(ops))
    return result


def init_worker(queue):
    cpu = queue.get()
    os.sched_setaffinity(0, {cpu})
    batch.cores = [cpu, cpu]  # Alternating turns, fixed-node search.


def family(task):
    i, op, dest, commands, expected = task
    result = {}
    for role in ROLES[:: 1 if i % 2 == 0 else -1]:
        key = f"{role}-{i:03}"
        if expected is not None and expected[role] != digest(dest / f"{key}.gz"):
            raise ValueError(f"changed pair {key}")
        pair, sha = work((op, key, dest, commands), roles=[role, "pika"], mode=BUDGET)
        if any("failure" in g for g in pair["games"]):
            raise RuntimeError(f"inspect failed pair {key}")
        # Keep full traces on disk. The parent only needs results and real moves
        # to calculate scores and the count of distinct swapped games.
        games = [dict(result=g["result"], moves=g["moves"]) for g in pair["games"]]
        result[role] = (dict(family=pair["family"], games=games), sha)
    return result


def run(root, trial, parent, cpus):
    if (
        not cpus
        or len(cpus) != len(set(cpus))
        or not set(cpus) <= os.sched_getaffinity(0)
    ):
        raise ValueError("choose distinct available CPUs for fixed-node play")
    pk = Path(os.environ["PK"]).resolve()
    a = Path("models/dev595/s46.txt").resolve()
    b = Path("models/hl600/selected.txt").resolve()
    read(a, S46, SIZE + 4)
    read(b, PARENT)
    paths = [trial, parent, a, b]
    frozen = [digest(p) for p in paths]
    binding = json.loads((root / "timed/manifest.json").read_bytes())
    if (
        digest(root / "pools.json") != SHA
        or frozen[1] != BUILD_SHA
        or frozen != binding["files"][:4]
        or binding["model"] != S46
        or any(digest(pk / name) != sha for name, sha in HASHES.items())
    ):
        raise ValueError("wrong engines, models or opening pools")
    ops = json.loads((root / "pools.json").read_bytes())["target"]
    if len(ops) != SIZES["target"]:
        raise ValueError("incomplete target pool")
    dest = root / "calibration"
    dest.mkdir(exist_ok=True)
    commands = dict(
        Trial=[str(trial), "--model", str(a)], R595=[str(parent), "--model", str(b)]
    )
    with (dest / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = dest / "manifest.json"
        if not manifest.exists() and (
            any(dest.glob("*.gz")) or (dest / "report.json").exists()
        ):
            raise ValueError("missing calibration manifest")
        write_once(
            manifest,
            dict(
                files=frozen,
                pika=HASHES,
                pools=SHA,
                roles=ROLES,
                nodes=[NODES, int(BUDGET)],
                families=len(ops),
            ),
        )
        records = {role: [] for role in ROLES}
        report = dest / "report.json"
        previous = json.loads(report.read_bytes()) if report.exists() else None
        queue = Queue()
        for cpu in cpus:
            queue.put(cpu)
        tasks = []
        for i, op in enumerate(ops):
            expected = (
                None
                if previous is None
                else {role: previous[role]["files"][i] for role in ROLES}
            )
            tasks.append((i, op, dest, commands, expected))
        with Pool(len(cpus), initializer=init_worker, initargs=(queue,)) as pool:
            for n, row in enumerate(pool.imap(family, tasks, chunksize=1), 1):
                for role in ROLES:
                    records[role].append(row[role])
                if n % 8 == 0:
                    print(n, "families checked", flush=True)
        if frozen != [digest(p) for p in paths] or any(
            digest(pk / name) != sha for name, sha in HASHES.items()
        ):
            raise ValueError("engine or model changed during calibration")
        result = summarize(ops, records)
        write_once(report, result)
        print(
            {k: {x: y for x, y in v.items() if x != "files"} for k, v in result.items()}
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--parent", type=Path, default=Path("build6/b0"))
    parser.add_argument("--cpu", type=int, required=True, nargs="+")
    args = parser.parse_args()
    run(args.root.resolve(), args.trial.resolve(), args.parent.resolve(), args.cpu)

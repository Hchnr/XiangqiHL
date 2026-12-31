"""Second season data. Generate independent families and train with frozen R096."""

import argparse
import gzip
import json
import random
from hashlib import sha256
from multiprocessing import Pool
from pathlib import Path

import xq_native as xq

from bench.archive import digest, encoded
from bench.openings import keys, sample
from learn.model import engine, identity
from learn.run import save

BASE = list(map(int, Path("models/hl100/selected.txt").read_text().split()))
SEED = 81520301
SIZES = dict(
    train=4096,
    screen=6400,
    anchor=1600,
    smoke=64,
    pre=256,
    confirm=256,
    ablate=256,
    ladder=64,
    splits=256,
    speed=128,
    reserve=1024,
)


def prepare(pool, previous, m1, out, *, newer=(), sizes=SIZES, start=SEED):
    seen = set()

    def exclude(seq):
        states = list(keys(seq))
        assert states and seen.isdisjoint(states)
        seen.update(states)

    for file in sorted((m1 / "pools").glob("*.jsonl")):
        for line in file.read_text().splitlines():
            exclude(json.loads(line)["moves"])
    for ops in json.loads((previous / "pools.json").read_bytes()).values():
        for op in ops:
            exclude(op["moves"])
    for op in json.loads((previous / "extra-openings.json").read_bytes()):
        exclude(op["moves"])
    for root in newer:
        for ops in json.loads((root / "pools.json").read_bytes()).values():
            for op in ops:
                exclude(op["moves"])
    todo = [k for k, v in sizes.items() for _ in range(v)]
    random.Random(start).shuffle(todo)
    splits = {k: [] for k in sizes}
    for seed, m in enumerate(
        pool.imap(sample, range(start, start + len(todo) * 2), chunksize=48), start
    ):
        if not m:
            continue
        states = list(keys(m))
        if not seen.isdisjoint(states):
            continue
        seen.update(states)
        name = todo.pop()
        splits[name].append(
            dict(
                seed=seed,
                moves=m,
                origin="quiet-v1",
                split="train" if name == "train" else "dev",
                family_id=sha256(states[0].encode()).hexdigest()[:24],
            )
        )
        if not todo:
            break
    assert {k: len(v) for k, v in splits.items()} == sizes
    save(out / "pools.json", encoded(splits))
    print(sizes, digest(out / "pools.json"))


def choose(trace, rng):
    valid = [
        i for i, t in enumerate(trace) if t[4] > 1 and abs(t[0]) < 2000 and t[2] > 0
    ]
    picked = {}

    def pick(ids, tag, n):
        for i in ids:
            if i not in picked:
                picked[i] = tag
                n -= 1
                if not n:
                    break

    for j in range(4):
        ids = valid[len(valid) * j // 4 : len(valid) * (j + 1) // 4]
        rng.shuffle(ids)
        pick(ids, "phase", 3)
    swings = sorted(
        (i for i in valid if i + 1 < len(trace)),
        key=lambda i: -abs(trace[i][0] + trace[i + 1][0]),
    )
    pick(swings, "swing", 4)
    pick(sorted(valid, key=lambda i: -abs(trace[i][0] - trace[i][3])), "tension", 4)
    return picked


def generate(task, *, base=BASE, pick=choose, augment=None):
    i, op = task
    rng = random.Random(op["seed"])
    g = xq.Game()
    for m in op["moves"]:
        g.push(m)
    players = [engine(base), engine(base)]
    trace = []
    moves = []
    while (v := g.verdict())[0] == "*":
        opening = len(moves) < 10
        n = 3000 if opening else (2400 if i % 2 == 0 else 3600)
        r = players[len(moves) % 2].run(g, n, 64, multi=3 if opening else 1)
        s, pv, _ = r["lines"][0]
        m = pv[0]
        if opening and r["depth"]:
            m = rng.choice(
                [line[1][0] for line in r["lines"][:3] if line[2] and line[0] >= s - 32]
            )
        trace.append(
            [
                s,
                pv[0],
                r["depth"],
                xq.model_score(g, base),
                len(r["lines"]),
                r["nodes"],
                r["qnodes"],
            ]
        )
        moves.append(m)
        g.push(m)
    picked = pick(trace, rng)
    g = xq.Game()
    for m in op["moves"]:
        g.push(m)
    teacher = engine(base)
    records = []
    tests = []
    for j, m in enumerate(moves):
        if j in picked:
            hard = picked[j] != "phase"
            teacher.clear()
            n = 96000 if hard else 48000
            r = teacher.run(g, n, 64, multi=2 if hard else 1)
            assert r["lines"][0][1] and 0 < r["nodes"] <= n
            records.append(
                [
                    j,
                    picked[j],
                    r["nodes"],
                    r["depth"],
                    r["lines"][:2] if hard else r["lines"][:1],
                ]
            )
            if augment:
                augment(tests, j, trace[j], r, g, teacher)
        g.push(m)
    assert g.verdict() == v
    return dict(
        index=i,
        family=op["family_id"],
        moves=moves,
        trace=trace,
        labels=records,
        result=v[0],
        reason=v[1],
        final=g.fen(),
        **({"probes": tests} if augment else {}),
    )


def collect(pool, root, part, generator=generate):
    training = json.loads((root / "pools.json").read_bytes())["train"]
    assert (
        identity(BASE)
        == "72107d8fb6857a263015c467742d0ca2401d8744290d2a1693295e5dfb3d6564"
    )
    for k in range(part, 16, 2):
        f = root / f"train-{k:02}.gz"
        if f.exists():
            continue
        results = pool.map(
            generator,
            [(i, training[i]) for i in range(k * 256, (k + 1) * 256)],
            chunksize=1,
        )
        save(f, gzip.compress(encoded(results), mtime=0))
        print(
            k,
            len(results),
            sum(len(r["moves"]) for r in results),
            sum(len(r["labels"]) for r in results),
            digest(f),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--exclude", type=Path, nargs=2)
    p.add_argument("--part", type=int, choices=(0, 1))
    args = p.parse_args()
    with Pool(88) as pool:
        if args.exclude:
            prepare(pool, *args.exclude, args.root)
        if args.part is not None:
            collect(pool, args.root, args.part)

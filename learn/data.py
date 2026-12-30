"""Isolate new development families and distill deep search from training games only."""

import argparse
import gzip
import json
from multiprocessing import Pool
import random
from pathlib import Path
from xq_native import Game, Search
from bench.archive import encoded, digest, read, durable
from bench.openings import keys, sample
from hashlib import sha256

SEED = 41903001
SIZES = dict(
    screen=6400, anchor=1600, smoke=64, pre=256, confirm=256, ablate=256, ladder=64
)


def openings(pool, source, out):
    seen = set()
    roots = source / "pools"
    for file in sorted(roots.glob("*.jsonl")):
        for line in file.read_text().splitlines():
            states = list(keys(json.loads(line)["moves"]))
            assert seen.isdisjoint(states)
            seen.update(states)
    needed = sum(SIZES.values())
    data = {name: [] for name in SIZES}
    schedule = [name for name, count in SIZES.items() for _ in range(count)]
    random.Random(SEED).shuffle(schedule)
    for seed, moves in enumerate(
        pool.imap(sample, range(SEED, SEED + 2 * needed), chunksize=32), SEED
    ):
        if not moves:
            continue
        states = list(keys(moves))
        if not seen.isdisjoint(states):
            continue
        seen.update(states)
        name = schedule.pop()
        data[name].append(
            dict(
                seed=seed,
                family_id=sha256(states[0].encode()).hexdigest()[:24],
                moves=moves,
                split="dev",
                origin="quiet-v1",
            )
        )
        if not schedule:
            break
    assert not schedule
    durable(out, encoded(data))
    print(SIZES, len(seen), digest(out))


def examples(job):
    folder, pair, entry = job
    meta, games = read(folder, folder / entry["path"])
    assert meta["sha256"] == entry["sha256"]
    game = games[0]
    assert (
        game["split"] == "train"
        and game["pair_id"] == pair
        and game["start_fen"] == Game().fen()
    )
    seq = game["moves"]
    rng = random.Random(SEED + game["seed"])
    picks = set(
        rng.sample(range(game["prefix"], len(seq)), min(12, len(game["trace"])))
    )
    g = Game()
    e = Search()
    samples = []
    for j, m in enumerate(seq):
        if j in picks and len(g.legal()) > 1:
            e.clear()
            r = e.run(g, nodes=32000, depth=64)
            s, pv, _ = r["lines"][0]
            samples.append([j, s, pv, r["nodes"], r["depth"]])
        g.push(m)
    assert g.verdict()[0] == game["result"]
    return dict(
        id=pair,
        family=game["family_id"],
        moves=seq,
        result=game["result"],
        teacher=samples,
        prefix=game["prefix"],
    )


def teachers(pool, source, out):
    jobs = []
    for sub in ("pilot2", "rest2"):
        folder = source / sub
        assert (
            digest(folder / "index.json")
            == json.loads((folder / "pass.json").read_text())["index"]
        )
        jobs.extend(
            (folder, k, v)
            for k, v in sorted(json.loads((folder / "index.json").read_text()).items())
        )
    games = list(pool.imap(examples, jobs))
    assert len({r["family"] for r in games}) == 2000
    durable(out, gzip.compress(encoded(games), mtime=0))
    print(len(games), sum(len(g["teacher"]) for g in games), digest(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["teachers", "openings"])
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    with Pool(64) as p:
        (teachers if a.task == "teachers" else openings)(p, a.source, a.out)

"""Rebuild the post-R595 development pools without the historical game archives."""

import argparse
import random
from hashlib import sha256
from multiprocessing import Pool
from pathlib import Path

from bench.archive import encoded
from bench.openings import keys, sample
from learn.run import save

START = 137532001
SIZES = dict(
    screen=6400,
    anchor=1600,
    smoke=64,
    pre=256,
    confirm=256,
    ablate=256,
    speed=128,
    ladder=64,
    target=256,
)
SHA = "11077462a59c7b0c34950430da848a05e344e29bad73cddaaf2fa318311e1fdf"

# These otherwise valid seeds were rejected by the canonical-prefix check
# against M1, HL100–600 and earlier draws. No old positions are needed to
# reproduce the resulting pool. The final digest covers all moves and splits.
EXCLUDED = {
    137532814,
    137533029,
    137533066,
    137533289,
    137533629,
    137533753,
    137534107,
    137534701,
    137536036,
    137536238,
    137536612,
    137537099,
    137537196,
    137537350,
    137537644,
    137538317,
    137538461,
    137538477,
    137538558,
    137538714,
    137539069,
    137539084,
    137539101,
    137539353,
    137539359,
    137540323,
    137540392,
    137540986,
    137541488,
    137541782,
    137542506,
    137543629,
    137543639,
    137543990,
    137545016,
}


def rebuild(pool):
    todo = [name for name, n in SIZES.items() for _ in range(n)]
    random.Random(START).shuffle(todo)
    groups = {name: [] for name in SIZES}
    seen = set()
    seeds = range(START, START + 2 * len(todo))
    for seed, moves in enumerate(pool.imap(sample, seeds, chunksize=24), START):
        if not moves or seed in EXCLUDED:
            continue
        states = list(keys(moves))
        if not states or not seen.isdisjoint(states):
            raise ValueError(f"unexpected overlap at seed {seed}")
        seen.update(states)
        groups[todo.pop()].append(
            dict(
                seed=seed,
                moves=moves,
                origin="quiet-v1",
                split="dev",
                family_id=sha256(states[0].encode()).hexdigest()[:24],
            )
        )
        if not todo:
            break
    data = encoded(groups)
    if sha256(data).hexdigest() != SHA:
        raise ValueError("unexpected opening pool digest")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with Pool(args.workers) as pool:
        save(args.output, rebuild(pool))

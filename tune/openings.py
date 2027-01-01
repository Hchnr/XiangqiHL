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


# S68–83 have their own pilot, retest and clock splits. These draws also
# exclude every canonical prefix in the original 9,280-family development pool.
PROBE_START = 147532001
PROBE_SIZES = dict(screen=1024, anchor=256, retest=1024, pre=256, confirm=256)
PROBE_SHA = "604cb4ec11779bb17d90364228bf1c30106ad5119400e8d9b7b82579fcd4255f"
PROBE_EXCLUDED = {
    147532436,
    147533192,
    147533244,
    147533546,
    147533851,
    147534426,
    147534530,
    147534691,
    147534879,
    147535101,
    147535705,
}


# S84–87 additionally exclude both previous development pools.
FOLLOWUP_START = 157532001
FOLLOWUP_SIZES = dict(screen=256, anchor=64, retest=512, pre=256, confirm=256)
FOLLOWUP_SHA = "ea29bef707f9ba0d66a74ef3bf5de3f1a6466495c88150356c24d4e007e90271"
FOLLOWUP_EXCLUDED = {
    157532006,
    157532071,
    157532266,
    157532309,
    157532675,
    157532757,
    157533014,
    157533389,
    157533545,
}


# S88–111 exclude all earlier official and development openings.
FRONTIER_START = 167532001
FRONTIER_SIZES = dict(screen=1536, anchor=384, retest=1024, pre=256, confirm=256)
FRONTIER_SHA = "8ff5f8e9cdd334253172efe49f2f1255e9310c4bb7e59e2d3c31022d255e33c7"
FRONTIER_EXCLUDED = {
    167532534,
    167533583,
    167533617,
    167533877,
    167534435,
    167535539,
    167535663,
    167535817,
    167536091,
    167536161,
    167536342,
}

POOLS = {
    "refinements": (START, SIZES, EXCLUDED, SHA),
    "probes": (PROBE_START, PROBE_SIZES, PROBE_EXCLUDED, PROBE_SHA),
    "followups": (FOLLOWUP_START, FOLLOWUP_SIZES, FOLLOWUP_EXCLUDED, FOLLOWUP_SHA),
    "frontier": (FRONTIER_START, FRONTIER_SIZES, FRONTIER_EXCLUDED, FRONTIER_SHA),
}


def rebuild(pool, *, probes=False, followups=False, frontier=False):
    choices = {"probes": probes, "followups": followups, "frontier": frontier}
    enabled = [name for name, active in choices.items() if active]
    if len(enabled) > 1:
        raise ValueError("mixed opening pools")
    start, sizes, excluded, expected = POOLS[enabled[0] if enabled else "refinements"]
    todo = [name for name, n in sizes.items() for _ in range(n)]
    random.Random(start).shuffle(todo)
    groups = {name: [] for name in sizes}
    seen = set()
    seeds = range(start, start + 2 * len(todo))
    for seed, moves in enumerate(pool.imap(sample, seeds, chunksize=24), start):
        if not moves or seed in excluded:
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
    if sha256(data).hexdigest() != expected:
        raise ValueError("unexpected opening pool digest")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    groups = parser.add_mutually_exclusive_group()
    groups.add_argument(
        "--probes", action="store_true", help="generate the separate S68–83 pool"
    )
    groups.add_argument(
        "--followups", action="store_true", help="generate the separate S84–87 pool"
    )
    groups.add_argument(
        "--frontier", action="store_true", help="generate the separate S88–111 pool"
    )
    args = parser.parse_args()
    with Pool(args.workers) as pool:
        data = rebuild(
            pool, probes=args.probes, followups=args.followups, frontier=args.frontier
        )
        save(args.output, data)

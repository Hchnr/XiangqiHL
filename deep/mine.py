"""R196 hard negative mining. The parent, not an external engine, supplies labels."""

import argparse
from functools import partial
from pathlib import Path
from multiprocessing import Pool

import xq_native as xq
from bench.archive import digest
from hl import samples, verify_data
from learn.model import identity

BASE = list(map(int, Path("models/hl200/selected.txt").read_text().split()))
PARENT = "611773c2440d9b6dc6a7d31e091f4159385ff7b76434b9226bb38a117ccdfc6c"
SIZES = dict(samples.SIZES, target=256)
START = 91532001


def choose(trace, rng):
    candidates = [
        j
        for j, t in enumerate(trace)
        if j >= 10 and t[4] > 1 and t[2] and abs(t[0]) < 1800
    ]
    chosen = {}

    def add(ids, tag, n):
        for j in ids:
            if j in chosen:
                continue
            chosen[j] = tag
            n -= 1
            if not n:
                break

    for k in range(4):
        block = candidates[k * len(candidates) // 4 : (k + 1) * len(candidates) // 4]
        rng.shuffle(block)
        add(block, "phase", 2)
    # The side to move experiences an adverse swing if the next side's
    # score is high relative to the prior forecast.
    swings = sorted(
        (j for j in candidates if j + 1 < len(trace)),
        key=lambda j: -(trace[j][0] + trace[j + 1][0]),
    )
    add(swings, "swing", 4)
    add(sorted(candidates, key=lambda j: -abs(trace[j][0] - trace[j][3])), "tension", 3)
    # Include the ply before a predicted tactical collapse and expensive
    # quiescence subtrees, including misses where static score looks normal.
    add((j - 1 for j in swings[:12] if j - 1 in candidates), "setup", 2)
    add(sorted(candidates, key=lambda j: -trace[j][6] / trace[j][5]), "horizon", 3)
    return chosen


def contrast(tests, j, fast, r, g, teacher):
    s, pv, exact = r["lines"][0]
    if (
        len(tests) >= 5
        or not exact
        or not r["depth"]
        or pv[0] == fast[1]
        or abs(s) > 25000
    ):
        return
    # Re-search the two alternatives separately, to exactly the same
    # completed depth. No table state leaks between forced searches.
    d = min(6, r["depth"] + 1)
    choices = []
    for move in [pv[0], fast[1]]:
        teacher.clear()
        z = teacher.run(g, 64000, d, force=move)
        if z["depth"] != d or not z["lines"][0][2]:
            return
        score, line, _ = z["lines"][0]
        assert line[0] == move
        choices.append([score, line, z["nodes"]])
    tests.append(dict(j=j, depth=d, gap=choices[0][0] - choices[1][0], choices=choices))


generate = partial(samples.generate, base=BASE, pick=choose, augment=contrast)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("action", choices=["play", "verify"])
    ap.add_argument("part", type=int, choices=[0, 1])
    ap.add_argument("--exclude", type=Path, nargs=3, metavar=("HL100", "M1", "HL200"))
    a = ap.parse_args()
    assert __debug__ and identity(BASE) == PARENT
    assert (
        digest(Path(xq.__file__))
        == "52e2e1dbc05b84ba1f2c4d952f9006d3054be4063061c87f8ea845eb433380ee"
    )
    with Pool(96) as pool:
        if a.exclude:
            h, m, j = a.exclude
            samples.prepare(pool, h, m, a.root, newer=[j], sizes=SIZES, start=START)
        if a.action == "play":
            samples.collect(pool, a.root, a.part, generate)
        else:
            verify_data.run(
                a.root, a.part, pool, partial(verify_data.verify, generator=generate)
            )

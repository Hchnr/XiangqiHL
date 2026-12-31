"""R397 hard negative mining. The parent, not an external engine, supplies labels."""

import argparse
import json
import random
from functools import partial
from hashlib import sha256
from pathlib import Path
from multiprocessing import Pool

import xq_native as xq
from bench.archive import digest, encoded
from bench.openings import keys, sample
from b6.config import BASE, NATIVE, PARENT, SIZES, START
from deep.mine import choose, contrast
from hl import samples, verify_data
from learn.model import identity
from learn.run import save

generate = partial(samples.generate, base=BASE, pick=choose, augment=contrast)


def prepare(pool, previous, m1, out, *, newer=(), sizes=SIZES, start=START):
    """Exclude the union of all earlier pools; tolerate overlaps among them."""
    seen = set()

    def exclude(seq):
        states = list(keys(seq))
        assert states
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

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("action", choices=["pools", "play", "verify"])
    ap.add_argument("part", type=int, nargs="?", choices=[0, 1])
    ap.add_argument(
        "--exclude",
        type=Path,
        nargs=6,
        metavar=("HL100", "M1", "HL200", "HL300", "HL400", "HL500"),
    )
    a = ap.parse_args()
    assert __debug__ and identity(BASE) == PARENT
    assert digest(Path(xq.__file__)) == NATIVE
    if a.action != "pools":
        assert a.part in (0, 1)
    with Pool(96) as pool:
        if a.action == "pools":
            assert a.exclude
            h, m, j, k, l, n = a.exclude
            prepare(pool, h, m, a.root, newer=[j, k, l, n], sizes=SIZES, start=START)
        elif a.action == "play":
            samples.collect(pool, a.root, a.part, generate)
        else:
            verify_data.run(
                a.root, a.part, pool, partial(verify_data.verify, generator=generate)
            )

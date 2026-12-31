"""R294 hard negative mining. The parent, not an external engine, supplies labels."""

import argparse
from functools import partial
from pathlib import Path
from multiprocessing import Pool

import xq_native as xq
from bench.archive import digest
from b4.config import BASE, NATIVE, PARENT, SIZES, START
from deep.mine import choose, contrast
from hl import samples, verify_data
from learn.model import identity

generate = partial(samples.generate, base=BASE, pick=choose, augment=contrast)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("action", choices=["pools", "play", "verify"])
    ap.add_argument("part", type=int, nargs="?", choices=[0, 1])
    ap.add_argument("--exclude", type=Path, nargs=4, metavar=("HL100", "M1", "HL200", "HL300"))
    a = ap.parse_args()
    assert __debug__ and identity(BASE) == PARENT
    assert digest(Path(xq.__file__)) == NATIVE
    if a.action != "pools":
        assert a.part in (0, 1)
    with Pool(96) as pool:
        if a.action == "pools":
            assert a.exclude
            h, m, j, k = a.exclude
            samples.prepare(pool, h, m, a.root, newer=[j, k], sizes=SIZES, start=START)
        elif a.action == "play":
            samples.collect(pool, a.root, a.part, generate)
        else:
            verify_data.run(
                a.root, a.part, pool, partial(verify_data.verify, generator=generate)
            )

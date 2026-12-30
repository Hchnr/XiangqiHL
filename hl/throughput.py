"""Use on one isolated core with old and new extensions. No clock truncation."""

import argparse
import json
import time
from pathlib import Path
import xq_native as xq
from bench.archive import encoded, digest
from learn.model import engine
from learn.run import save


def bench(root, model, dest):
    ops = json.loads((root / "pools.json").read_bytes())["speed"]
    e = engine(list(map(int, model.read_text().split())))
    results = []
    for op in ops:
        g = xq.Game()
        for m in op["moves"]:
            g.push(m)
        e.clear()
        t = time.perf_counter_ns()
        r = e.run(g, nodes=32000, depth=64)
        results.append([time.perf_counter_ns() - t, r])
    save(dest, encoded(results))
    print(
        dest,
        digest(Path(xq.__file__)),
        sum(r["nodes"] for t, r in results) * 1e9 / sum(t for t, r in results),
        sum(r["depth"] for t, r in results) / len(results),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    bench(args.root, args.model, args.out)

"""Cross-host regeneration of the original R096 games, probes and final verdicts."""

import argparse
import json
import gzip
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from arena.referee import Referee
from bench.archive import digest, encoded
from hl.samples import generate
from learn.run import save


def verify(pair, generator=generate):
    op, game = pair
    assert encoded(generator((game["index"], op))) == encoded(game)
    r = Referee()
    for move in op["moves"] + game["moves"]:
        r.push(move)
    assert r.state.fen() == game["final"] and r.verdict()[:2] == (
        game["result"],
        game["reason"],
    )
    stats = Counter(games=1, moves=len(game["trace"]), labels=len(game["labels"]))
    stats[game["result"]] += 1
    for j, group, n, d, lines in game["labels"]:
        stats[group] += 1
        stats["disagree"] += lines[0][1][0] != game["trace"][j][1]
    for probe in game.get("probes", []):
        stats["probed"] += 1
        stats["confirmed"] += probe["gap"] >= 90
    return stats


def run(root, part, pool, checker=verify):
    ops = json.loads((root / "pools.json").read_bytes())["train"]
    summary = Counter()
    inputs = {}
    for n in range(part, 16, 2):
        f = root / f"train-{n:02}.gz"
        for _ in range(120):
            if f.exists():
                break
            time.sleep(1)
        data = json.loads(gzip.decompress(f.read_bytes()))
        assert [x["index"] for x in data] == list(range(n * 256, n * 256 + 256))
        rows = pool.map(checker, [(ops[r["index"]], r) for r in data], chunksize=1)
        inputs[f.name] = digest(f)
        for row in rows:
            summary.update(row)
        print(n, summary, flush=True)
    save(root / f"checked-{part}.json", encoded(dict(inputs=inputs, stats=summary)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("part", type=int, choices=(0, 1))
    a = p.parse_args()
    with Pool(88) as pool:
        run(a.root, a.part, pool)

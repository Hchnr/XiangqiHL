"""Root, principal-variation leaf, temporal targets and pairwise quiet decisions."""

import argparse
import gzip
import json
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import xq_native as xq

from arena.referee import State, decode
from bench.archive import digest, encoded
from learn.run import save


def features(g):
    return xq.features(g) + xq.relations(g)


def bins(board, m):
    a, b = decode(m)
    c = board[a]
    return [xq.bin(c, b), 350 + xq.bin(c, a), 700 + xq.direction(c, m)]


def transform(item):
    op, r = item
    g = xq.Game()
    for m in op["moves"]:
        g.push(m)
    assert op["family_id"] == r["family"]
    rng = random.Random(op["seed"] + 501)
    y = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}[r["result"]]
    target = {j: (tag, d, lines) for j, tag, n, d, lines in r["labels"]}
    rows = []
    for j, m in enumerate(r["moves"]):
        if j in target:
            tag, depth, lines = target[j]
            score, pv, exact = lines[0]
            fen = g.fen()
            s = 1 if fen.split()[1] == "w" else -1
            if exact and depth and abs(score) < 1800 and not g.state()[3]:
                board = State.parse(fen).board
                legal = g.legal()
                fast = r["trace"][j]
                nxt = (
                    r["trace"][min(j + 4, len(r["trace"]) - 1)][0]
                    if j + 4 < len(r["trace"])
                    else y * s * 800
                )
                gap = (
                    min(400, score - lines[1][0])
                    if len(lines) > 1 and lines[1][2]
                    else 0
                )
                meta = [
                    r["index"],
                    j,
                    s,
                    score * s,
                    y,
                    fast[0] * s,
                    fast[3] * s,
                    int(pv[0] != fast[1]),
                    ["phase", "swing", "tension"].index(tag),
                    depth,
                    nxt * s,
                    gap,
                    sum(c in list("RNCrnc") for c in board),
                ]
                x = features(g)
                # Pair the teacher's quiet choice with the shallow miss, the
                # runner-up and a uniform legal alternative, when available.
                choice = [-1] * 12
                if not board[decode(pv[0])[1]]:
                    choice[:3] = bins(board, pv[0])
                    quiet = [a for a in legal if a != pv[0] and not board[decode(a)[1]]]
                    if quiet:
                        choice[9:] = bins(board, rng.choice(quiet))
                        if fast[1] in quiet:
                            choice[3:6] = bins(board, fast[1])
                        if len(lines) > 1 and lines[1][1][0] in quiet:
                            choice[6:9] = bins(board, lines[1][1][0])
                for a in pv:
                    g.push(a)
                leaf = (
                    features(g)
                    if g.verdict()[0] == "*" and not g.state()[3]
                    else [0] * len(x)
                )
                for _ in pv:
                    g.pop()
                rows.append((meta, x, leaf, choice))
        g.push(m)
    return rows


def run(root, output):
    ops = json.loads((root / "pools.json").read_bytes())["train"]
    parts = []
    for k in range(2):
        check = json.loads((root / f"checked-{k}.json").read_bytes())
        assert len(check["inputs"]) == 8
        for file, sha in check["inputs"].items():
            assert digest(root / file) == sha
            parts.extend(json.loads(gzip.decompress((root / file).read_bytes())))
    parts.sort(key=lambda r: r["index"])
    assert [r["index"] for r in parts] == list(range(4096))
    output.mkdir()
    manifest = {}
    with Pool(64) as pool:
        for i in range(0, len(parts), 512):
            data = pool.map(
                transform,
                list(zip(ops[i : i + 512], parts[i : i + 512], strict=True)),
                chunksize=2,
            )
            cols = zip(*(row for batch in data for row in batch))
            f = output / f"tensor{i // 512}.npz"
            meta, root_x, leaf, choice = [np.array(col, dtype=np.int16) for col in cols]
            np.savez_compressed(f, meta=meta, x=root_x, leaf=leaf, choice=choice)
            manifest[f.name] = digest(f)
            print(i, len(meta), flush=True)
    save(output / "manifest.json", encoded(manifest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.root, a.output)

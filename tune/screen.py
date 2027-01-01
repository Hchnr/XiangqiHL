"""Run or replay a fixed opening slot with a fixed main opponent and R595 anchor."""

import argparse
import gzip
import json
from multiprocessing import Pool
from pathlib import Path

import xq_native as xq

from bench.archive import digest, encoded
from bench.audit_hl import verify_pair
from learn.duel import NODES, aggregate, pair
from learn.model import engine, identity
from learn.run import save
from tune.openings import SHA
from tune.recipes import NEXT, PARENT, S46, primary, variants


def jobs(pools, slot, candidate, base):
    if slot < 0:
        raise ValueError("negative slot")
    result = []
    for role, width in (("screen", 64), ("anchor", 16)):
        group = pools[role][slot * width : (slot + 1) * width]
        if len(group) != width:
            raise ValueError("incomplete opening block")
        opponent = primary(slot, base) if role == "screen" else base
        result.extend((op, candidate, opponent, role) for op in group)
    if len({job[0]["family_id"] for job in result}) != len(result):
        raise ValueError("duplicate opening family")
    return result


def summarize(tasks, pairs):
    if len(tasks) != 80:
        raise ValueError("expected 64 screen and 16 anchor pairs")
    for (op, _, _, role), p in zip(tasks, pairs, strict=True):
        if p["family"] != op["family_id"] or p["role"] != role or len(p["games"]) != 2:
            raise ValueError("wrong opening, role or pair size")
    p, a = aggregate(pairs[:64]), aggregate(pairs[64:])
    passed = bool(p["different"] and p["score"] >= 0.546875 and a["score"] >= 0.4375)
    return dict(screen=p, anchor=a, passed=passed)


def verify_record(data, slot, tasks):
    scores = summarize(tasks, data["pairs"])
    expected = dict(i=slot, model=identity(tasks[0][1]), **scores)
    # The initial development run predates the combined CLI. Replaying its
    # moves verifies the search budget even when the header omits it.
    for k in ("i", "model", "screen", "anchor"):
        if data[k] != expected[k]:
            raise ValueError(f"mismatched {k} for experiment {slot}")
    if slot >= NEXT and (
        data.get("parent") != S46 or data.get("anchor_model") != PARENT
    ):
        raise ValueError("wrong S46 or R595 binding")
    for k, value in dict(
        parent=identity(tasks[0][2]),
        anchor_model=PARENT,
        pools=SHA,
        nodes=NODES,
        passed=scores["passed"],
        v=tasks[0][1],
    ).items():
        if k in data and data[k] != value:
            raise ValueError(f"mismatched {k} for experiment {slot}")
    return scores


def run(root, pool, slots, audit):
    if digest(root / "pools.json") != SHA:
        raise ValueError("unexpected opening pool")
    pools = json.loads((root / "pools.json").read_bytes())
    base, recipes = variants()
    for i in slots:
        if not 0 <= i < len(recipes):
            raise ValueError(f"unknown candidate {i}")
        label, v = recipes[i]
        engine(v)  # Reject unsupported formats before launching worker jobs.
        tasks = jobs(pools, i, v, base)
        path = root / f"pilot{i:02}.gz"
        if audit:
            data = json.loads(gzip.decompress(path.read_bytes()))
            pairs = data["pairs"]
            scores = verify_record(data, i, tasks)
            counts = pool.map(
                verify_pair, list(zip(tasks, pairs, strict=True)), chunksize=1
            )
            print(i, "verified", sum(counts), "plies", flush=True)
        else:
            if path.exists():
                raise FileExistsError(path)
            pairs = pool.map(pair, tasks, chunksize=1)
            scores = summarize(tasks, pairs)
            data = dict(
                i=i,
                changes=label,
                model=identity(v),
                parent=identity(tasks[0][2]),
                anchor_model=PARENT,
                nodes=NODES,
                pools=SHA,
                native=digest(Path(xq.__file__)),
                pairs=pairs,
                **scores,
            )
            save(path, gzip.compress(encoded(data), compresslevel=2, mtime=0))
        print(i, label, scores, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("replay requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("slots", nargs="+", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    with Pool(args.workers) as pool:
        run(args.root, pool, args.slots, args.audit)

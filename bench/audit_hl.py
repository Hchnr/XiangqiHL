"""Second-host verification of proposal lineage, whole game traces and rules."""

import argparse
import gzip
import json
import time
from pathlib import Path
from multiprocessing import Pool
from arena.referee import Referee
from bench.archive import digest, encoded
from learn.duel import aggregate, pair
from learn.run import inputs, load, jobs, accept, save
from learn.model import identity
from learn.propose import seed, propose


def verify_pair(entry):
    job, stored = entry
    op = job[0]
    assert pair(job) == stored, (op["family_id"], "mismatched search")
    count = 0
    for g in stored["games"]:
        r = Referee()
        for m in op["moves"] + g["moves"]:
            r.push(m)
        assert (
            r.verdict()[:2] == (g["result"], g["reason"])
            and r.state.fen() == g["final"]
        )
        count += len(g["moves"])
    return count


def wait_for(path):
    deadline = time.monotonic() + 900
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(path)
        time.sleep(1)


def audit(root, out, pool):
    config = json.loads((root / "config.json").read_text())
    assert inputs() == config["inputs"]
    openings = json.loads(Path("pools.json").read_bytes())
    families = [op["family_id"] for group in openings.values() for op in group]
    assert len(families) == len(set(families))
    parent = seed()
    seen = {identity(parent["v"])}
    todo = []
    stats = []
    for n in range(1, 101):
        folder = root / f"r{n:03}"
        wait_for(folder / "round.json")
        r = load(folder)
        fit = root / f"fit{(n - 1) // 20}.json"
        assert r["fit"] == digest(fit)
        model = json.loads(fit.read_bytes())
        candidate, meta = propose(parent, model, n, seen, r["proposal"]["attempt"])
        assert (
            candidate == r["candidate"]
            and meta == r["proposal"]
            and parent["id"] == r["parent"]
        )
        pairs = json.loads(gzip.decompress((folder / "pairs.gz").read_bytes()))
        p = aggregate(pairs[:64])
        a = aggregate(pairs[64:])
        assert p == r["parent_score"] and p["different"] and a == r["anchor_score"]
        assert r["n"] == n and accept(p, a) == r["kept"] and r["sha"] not in seen
        todo.extend(zip(jobs(openings, n, candidate, parent), pairs, strict=True))
        if r["kept"]:
            parent = candidate
        seen.add(r["sha"])
        stats.append(
            dict(
                n=n,
                sha=r["sha"],
                manifest=digest(folder / "round.json"),
                games=len(pairs) * 2,
            )
        )
        if n % 5 == 0:
            counts = pool.map(verify_pair, todo, chunksize=1)
            for i in range(5):
                stats[n - 5 + i]["plies"] = sum(counts[80 * i : 80 * (i + 1)])
            print(
                n,
                len(seen) - 1,
                parent["id"],
                sum(s["plies"] for s in stats),
                flush=True,
            )
            todo = []
    wait_for(root / "winner.json")
    assert (
        parent == json.loads((root / "winner.json").read_bytes()) and len(seen) == 101
    )
    save(
        out,
        encoded(
            dict(
                winner=parent["id"], games=sum(s["games"] for s in stats), rounds=stats
            )
        ),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    with Pool(84) as p:
        audit(args.root, args.out, p)

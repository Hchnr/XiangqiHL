"""Replay every decision on the second host; validate interventions and lineage."""

import argparse
import gzip
import json
from multiprocessing import Pool
from pathlib import Path

from bench.archive import digest
from bench.audit_hl import verify_pair, wait_for
from hl.series import (
    BASE,
    NODES,
    accept,
    apply,
    control,
    initial,
    inputs,
    jobs,
    load,
    read,
    schedule,
    validate,
    variant_id,
    write_once,
)


def run(root, pool):
    source = root / "series"
    cfg = read(source / "config.json")
    assert (
        inputs() == cfg["inputs"]
        and cfg["nodes"] == NODES
        and cfg["parent"] == variant_id(BASE)
    )
    recipes = schedule()
    assert [list(x) for x in recipes] == cfg["recipes"]
    rows = read(Path("catalog.json"))["rows"]
    pools = read(Path("pools.json"))
    validate(pools)
    parent = initial()
    pid = 96
    cursor = 0
    seen = {variant_id(BASE)}
    meta = []
    pending = []
    from learn.duel import aggregate

    for n in range(101, 201):
        folder = source / f"r{n}"
        wait_for(folder / "round.json")
        r = load(folder)
        assert r["n"] == n and r["parent"] == pid
        for step, reason, *proof in r["skipped"]:
            spec = recipes[cursor]
            cursor += 1
            assert step == cursor
            trial = apply(parent, spec, rows)
            if reason == "duplicate":
                assert variant_id(trial) in seen
            else:
                file = source / f"unused-{cursor}.gz"
                assert reason == "identical" and proof == [digest(file)]
                raw = json.loads(gzip.decompress(file.read_bytes()))
                assert not aggregate(raw[:64])["different"]
                pool.map(
                    verify_pair,
                    list(zip(jobs(pools, n, trial, parent), raw, strict=True)),
                    chunksize=1,
                )
        spec = recipes[cursor]
        cursor += 1
        assert r["cursor"] == cursor and r["recipe"] == list(spec)
        v = apply(parent, spec, rows)
        sha = variant_id(v)
        assert v == r["candidate"]["v"] and r["candidate"]["id"] == n
        assert sha == r["sha"] and sha not in seen
        assert r["changed"] == sum(a != b for a, b in zip(v, parent, strict=True)) > 0
        seen.add(sha)
        pairs = json.loads(gzip.decompress((folder / "pairs.gz").read_bytes()))
        p, a = aggregate(pairs[:64]), aggregate(pairs[64:])
        assert p["different"] and p == r["parent_score"] and a == r["anchor_score"]
        assert accept(p, a) == r["kept"]
        pending.extend(zip(jobs(pools, n, v, parent), pairs, strict=True))
        if r["kept"]:
            parent, pid = v, n
        meta.append(
            dict(n=n, sha=sha, manifest=digest(folder / "round.json"), games=160)
        )
        if n % 5 == 0:
            counts = pool.map(verify_pair, pending, chunksize=1)
            for offset in range(5):
                meta[-5 + offset]["plies"] = sum(
                    counts[80 * offset : 80 * (offset + 1)]
                )
            pending = []
            print(n, pid, sum(t["plies"] for t in meta), flush=True)
    wait_for(source / "winner.json")
    assert read(source / "winner.json") == dict(
        id=pid, v=parent, manual=control(parent)
    )
    write_once(root / "audit.json", dict(winner=pid, games=16000, rounds=meta))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    with Pool(88) as pool:
        run(args.root, pool)

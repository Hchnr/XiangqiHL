"""Independently replay every R301–R400 game and verify the selection chain."""

import argparse
import gzip
import json
from multiprocessing import Pool
from pathlib import Path

from bench.archive import digest
from bench.audit_hl import verify_pair, wait_for
from b4.config import BASE, FIRST, LAST, PARENT
from b4.series import accept, apply, inputs, jobs, read, schedule, shards, validate, validate_training, write_once
from learn.duel import NODES, aggregate
from learn.model import identity


def run(root, pool):
    source = root / 'series'
    wait_for(source / 'config.json')
    cfg = read(source / 'config.json')
    pools = read(root / 'pools.json')
    validate(pools)
    validate_training(root)
    rows = read(root / 'catalog.json')['rows']
    recipes = schedule(rows)
    assert cfg == dict(inputs=inputs(root), nodes=NODES, recipes=json.loads(json.dumps(recipes)), parent=PARENT, rounds=100)
    assert identity(BASE) == PARENT
    parent, pid, cursor, seen, meta = BASE, FIRST - 1, 0, {PARENT}, []
    for n in range(FIRST, LAST + 1):
        folder = source / f'r{n}'
        wait_for(folder / 'round.json')
        r = read(folder / 'round.json')
        assert r['n'] == n and r['parent'] == pid
        for step, reason in r['skipped']:
            spec = recipes[cursor]
            cursor += 1
            assert step == cursor
            v = apply(parent, spec, rows)
            if reason == 'duplicate':
                assert identity(v) in seen
            else:
                assert reason == 'identical' and identity(v) not in seen
                alljobs = jobs(pools, n, v, parent)
                pairs = shards(source, n, cursor, v, parent, alljobs)
                assert not aggregate(pairs[:64])['different']
                pool.map(verify_pair, list(zip(alljobs, pairs, strict=True)), chunksize=1)
        spec = recipes[cursor]
        cursor += 1
        v = apply(parent, spec, rows)
        sha = identity(v)
        assert r['cursor'] == cursor and r['recipe'] == json.loads(json.dumps(spec))
        assert r['candidate'] == dict(id=n, v=v) and r['sha'] == sha and sha not in seen
        assert r['changed'] == sum(a != b for a, b in zip(v, parent, strict=True)) > 0
        assert digest(folder / 'pairs.gz') == r['games']
        pairs = json.loads(gzip.decompress((folder / 'pairs.gz').read_bytes()))
        alljobs = jobs(pools, n, v, parent)
        assert pairs == shards(source, n, cursor, v, parent, alljobs)
        p, a = aggregate(pairs[:64]), aggregate(pairs[64:])
        assert p['different'] and p == r['parent_score'] and a == r['anchor_score']
        assert accept(p, a) == r['kept']
        counts = pool.map(verify_pair, list(zip(alljobs, pairs, strict=True)), chunksize=1)
        meta.append(dict(n=n, sha=sha, manifest=digest(folder / 'round.json'), games=160, plies=sum(counts)))
        seen.add(sha)
        if r['kept']:
            parent, pid = v, n
        print(n, pid, sum(x['plies'] for x in meta), flush=True)
    wait_for(source / 'winner.json')
    assert read(source / 'winner.json') == dict(id=pid, v=parent)
    write_once(root / 'audit.json', dict(winner=pid, games=16000, rounds=meta))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--workers', type=int, default=80)
    a = p.parse_args()
    with Pool(a.workers) as pool:
        run(a.root, pool)

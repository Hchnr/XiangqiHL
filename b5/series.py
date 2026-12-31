"""Resumable R401–R500 paired trials with frozen inputs and atomic shards."""

import argparse
import fcntl
import gzip
import itertools
import json
import os
import tempfile
from multiprocessing import Pool
from pathlib import Path

import xq_native as xq
from bench.archive import digest, durable, encoded, sync_dir
from b5.config import BASE, FIRST, LAST, PARENT, SIZES
from hl.layout import EXTRA, METHODS, PRIOR, SOURCE, V4, W, flags
from learn.duel import NODES, aggregate, pair
from learn.model import identity
from learn.run import save

TAG = '<!-- hl500:r401 -->'
HEAD = '''\n## R401–R500 逐轮开发记录

每轮以 64 对父版、16 对固定 R397 换色，每方每着 2,000 节点。两项得分至少 54.6875% 和 43.75% 才暂留。重复版本与未改变父版对照实走的提案不计轮。以下均为候选视角，独立重搜完成前为暂定结果。

| 轮 | 父 | 实验 | 摘要 | 对父胜/和/负 | 得分 | 执红/执黑 | 差异对数 | 对 R397 胜/和/负 | 得分 | 决定 |
|---:|---:|---|---|---|---:|---|---:|---|---:|---|'''


def read(path):
    return json.loads(path.read_bytes())


def write_once(path, value):
    raw = encoded(value)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f'conflicting archive: {path}')
    else:
        save(path, raw)


DEPTH = ('checkextend', 'onereply', 'retake', 'iid', 'improve', 'protectpv',
         'reduce', 'futility', 'razor', 'lmp', 'reverse', 'drop')
OBJECTIVES = ('难例残差', '时序', '胜负', '分歧胜负', '反例排序', '叶子胜负')
FIRST_GROUP = '全特征联合'


def schedule(rows):
    # Three fitted tables per search flip. Objectives rotate starting with
    # hard-case residuals and time-weighted targets, feature groups rotate
    # starting with the joint full-feature row, and switches that are off in
    # R397 are tried before anything that would turn off a working switch.
    # Proposals operate on the current retained parent.
    objectives = [m for m in OBJECTIVES if any(k.startswith(m) for k in rows)]
    if objectives:
        parsed = {}
        for k in rows:
            m = next((m for m in objectives if k.startswith(m)), None)
            if m is not None:
                parsed[m + k[len(m):]] = (m, k[len(m):])
        groups = sorted({g for _, g in parsed.values()})
        if FIRST_GROUP in groups:
            groups.remove(FIRST_GROUP)
            groups.insert(0, FIRST_GROUP)
        fits = [('fit', m + g) for g in groups for m in objectives if m + g in rows]
    else:
        fits = [('fit', name) for name in sorted(rows)]
    enabled = set(flags(BASE))
    off = [m for m in METHODS if m not in enabled]
    depth = [m for m in DEPTH if m in off] + [m for m in off if m not in DEPTH]
    off_singles = [('search', [m]) for m in depth]
    on_singles = [('search', [m]) for m in METHODS if m in enabled]
    pairs = [('search', list(p)) for p in itertools.combinations(depth, 2)]
    pairs += [('search', list(p)) for p in itertools.combinations(METHODS, 2)
              if not set(p) <= set(off)]
    searches = off_singles + pairs + on_singles
    out = []
    fi = si = 0
    while fi < len(fits) or si < len(searches):
        for _ in range(3):
            if fi < len(fits):
                out.append(fits[fi])
                fi += 1
        if si < len(searches):
            out.append(searches[si])
            si += 1
    return out


def apply(parent, spec, rows):
    v = parent.copy()
    kind, key = spec
    if kind == 'search':
        for name in key:
            i = V4 + METHODS.index(name)
            if v[i] not in (0, 1):
                raise ValueError(f'nonbinary search switch: {name}')
            v[i] = 1 - v[i]
    elif kind == 'fit':
        fit = rows[key]
        for j in fit['scope']:
            i = W + j if j < 377 else EXTRA + j - 377
            v[i] = BASE[i]
        for i, d in fit['weights']:
            v[i] += d
    else:
        raise ValueError(kind)
    return v


def inputs(root):
    files = [root / 'pools.json', root / 'catalog.json', root / 'tensors/manifest.json',
             root / 'checked-0.json', root / 'checked-1.json',
             Path('models/hl400/selected.txt')]
    for directory in ('b5', 'deep', 'hl', 'learn', 'arena', 'bench'):
        files.extend(sorted(Path(directory).glob('*.py')))
    result = {str(p): digest(p) for p in files}
    result['xq_native'] = digest(Path(xq.__file__))
    return result


def validate_training(root):
    checked = {}
    for part in range(2):
        manifest = read(root / f'checked-{part}.json')['inputs']
        expected = {f'train-{i:02}.gz' for i in range(part, 16, 2)}
        if set(manifest) != expected or set(checked) & set(manifest):
            raise ValueError('incomplete or overlapping verification manifests')
        checked.update(manifest)
    for name, sha in checked.items():
        if digest(root / name) != sha:
            raise ValueError(f'training shard digest mismatch: {name}')
    manifest = root / 'tensors/manifest.json'
    tensors = read(manifest)
    if set(tensors) != {f'rows{i:02}.npz' for i in range(16)}:
        raise ValueError('incomplete tensor manifest')
    for name, sha in tensors.items():
        if digest(manifest.parent / name) != sha:
            raise ValueError(f'tensor digest mismatch: {name}')
    if read(root / 'catalog.json')['manifest'] != digest(manifest):
        raise ValueError('catalog was fitted from a different tensor manifest')


def validate(pools):
    if {k: len(v) for k, v in pools.items()} != SIZES:
        raise ValueError('opening pool sizes changed')
    ids = [op['family_id'] for group in pools.values() for op in group]
    if len(ids) != len(set(ids)):
        raise ValueError('overlapping opening families')


def jobs(pools, n, candidate, parent):
    k = n - FIRST
    return [(op, candidate, opp, role)
            for role, count, opp in [('screen', 64, parent), ('anchor', 16, BASE)]
            for op in pools[role][k * count:(k + 1) * count]]


def accept(p, a):
    return p['score'] >= 0.546875 and a['score'] >= 0.4375


def row(r):
    p, a = r['parent_score'], r['anchor_score']
    name = r['recipe'][1]
    if isinstance(name, list):
        name = '搜索：' + '+'.join(name)
    def wdl(s):
        return f"{s['w']}/{s['d']}/{s['l']}"
    return (f"| {r['n']} | {r['parent']} | {name} | `{r['sha'][:10]}` | "
            f"{wdl(p)} | {p['score']:.2%} | {p['red']:.2%}/{p['black']:.2%} | "
            f"{p['different']} | {wdl(a)} | {a['score']:.2%} | "
            f"{'暂留' if r['kept'] else '退回'} |")


def record(ledger, history):
    old = ledger.read_text() if ledger.exists() else ''
    new = old.partition(TAG)[0].rstrip() + '\n\n' + TAG + HEAD + '\n' + '\n'.join(map(row, history)) + '\n'
    if old.startswith(new):
        return
    if TAG in old and not new.startswith(old):
        raise ValueError('divergent ledger')
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=ledger.parent, delete=False) as f:
        f.write(new)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, ledger)
    sync_dir(ledger.parent)


def attempt(root, n, cursor, candidate, parent, pools, pool):
    folder = root / 'attempts' / f'{cursor:04}'
    folder.mkdir(parents=True, exist_ok=True)
    write_once(folder / 'config.json', dict(n=n, cursor=cursor, candidate=identity(candidate), parent=identity(parent)))
    alljobs = jobs(pools, n, candidate, parent)
    parts = []
    for part in range(2):
        indices = list(range(part * 32, (part + 1) * 32)) + list(range(64 + part * 8, 64 + (part + 1) * 8))
        file = folder / f'part-{part}.gz'
        if not file.exists():
            games = pool.map(pair, [alljobs[i] for i in indices], chunksize=1)
            save(file, gzip.compress(encoded(games), compresslevel=2, mtime=0))
        games = json.loads(gzip.decompress(file.read_bytes()))
        if len(games) != len(indices) or any(g['family'] != alljobs[i][0]['family_id'] or g['role'] != alljobs[i][3] for i, g in zip(indices, games, strict=True)):
            raise ValueError(f'invalid shard {file}')
        parts.append(games)
    return parts[0][:32] + parts[1][:32] + parts[0][32:] + parts[1][32:]


def shards(root, n, cursor, candidate, parent, alljobs):
    folder = root / 'attempts' / f'{cursor:04}'
    if read(folder / 'config.json') != dict(n=n, cursor=cursor, candidate=identity(candidate), parent=identity(parent)):
        raise ValueError('attempt configuration mismatch')
    parts = []
    for part in range(2):
        games = json.loads(gzip.decompress((folder / f'part-{part}.gz').read_bytes()))
        indices = list(range(part * 32, (part + 1) * 32)) + list(range(64 + part * 8, 64 + (part + 1) * 8))
        if len(games) != len(indices) or any(g['family'] != alljobs[i][0]['family_id'] or g['role'] != alljobs[i][3] for i, g in zip(indices, games, strict=True)):
            raise ValueError('invalid attempt shard')
        parts.append(games)
    return parts[0][:32] + parts[1][:32] + parts[0][32:] + parts[1][32:]


def check_round(root, r, n, parent, pid, cursor, seen, recipes, rows, pools):
    if r['n'] != n or r['parent'] != pid:
        raise ValueError('round lineage mismatch')
    for step, reason in r['skipped']:
        if cursor >= len(recipes):
            raise ValueError('invalid proposal cursor')
        v = apply(parent, recipes[cursor], rows)
        cursor += 1
        if step != cursor:
            raise ValueError('invalid skipped proposal cursor')
        if reason == 'duplicate':
            if identity(v) not in seen:
                raise ValueError('invalid duplicate proposal')
        elif reason == 'identical':
            pairs = shards(root, n, cursor, v, parent, jobs(pools, n, v, parent))
            if identity(v) in seen or aggregate(pairs[:64])['different']:
                raise ValueError('invalid identical proposal')
        else:
            raise ValueError('unknown skip reason')
    if cursor >= len(recipes):
        raise ValueError('invalid proposal cursor')
    spec = recipes[cursor]
    cursor += 1
    v = apply(parent, spec, rows)
    sha = identity(v)
    if (r['cursor'] != cursor or r['recipe'] != json.loads(json.dumps(spec)) or
            r['candidate'] != dict(id=n, v=v) or r['sha'] != sha or sha in seen or
            r['changed'] != sum(a != b for a, b in zip(v, parent, strict=True)) or not r['changed']):
        raise ValueError('candidate mismatch')
    file = root / f'r{n}' / 'pairs.gz'
    if digest(file) != r['games']:
        raise ValueError('round game digest mismatch')
    pairs = json.loads(gzip.decompress(file.read_bytes()))
    if pairs != shards(root, n, cursor, v, parent, jobs(pools, n, v, parent)):
        raise ValueError('round games differ from shards')
    p, a = aggregate(pairs[:64]), aggregate(pairs[64:])
    if not p['different'] or p != r['parent_score'] or a != r['anchor_score'] or accept(p, a) != r['kept']:
        raise ValueError('round scores or decision mismatch')
    return cursor


def run(root, ledger, pool, limit=LAST):
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pools = read(root.parent / 'pools.json')
        validate(pools)
        validate_training(root.parent)
        rows = read(root.parent / 'catalog.json')['rows']
        recipes = schedule(rows)
        if identity(BASE) != PARENT:
            raise ValueError('unexpected R397 model')
        write_once(root / 'config.json', dict(inputs=inputs(root.parent), nodes=NODES, recipes=recipes, parent=PARENT, rounds=100))
        parent, pid, cursor, seen, history = BASE, FIRST - 1, 0, {PARENT}, []
        for n in range(FIRST, limit + 1):
            folder = root / f'r{n}'
            if folder.exists():
                r = read(folder / 'round.json')
                cursor = check_round(root, r, n, parent, pid, cursor, seen, recipes, rows, pools)
            else:
                skipped = []
                while True:
                    if cursor >= len(recipes):
                        raise RuntimeError(f'candidate schedule exhausted before round {n}')
                    spec = recipes[cursor]
                    cursor += 1
                    v = apply(parent, spec, rows)
                    sha = identity(v)
                    if sha in seen:
                        skipped.append([cursor, 'duplicate'])
                        continue
                    pairs = attempt(root, n, cursor, v, parent, pools, pool)
                    p, a = aggregate(pairs[:64]), aggregate(pairs[64:])
                    if p['different']:
                        break
                    skipped.append([cursor, 'identical'])
                tmp = Path(tempfile.mkdtemp(dir=root, prefix='.building-'))
                durable(tmp / 'pairs.gz', gzip.compress(encoded(pairs), compresslevel=2, mtime=0))
                r = dict(n=n, parent=pid, candidate=dict(id=n, v=v), recipe=spec, cursor=cursor,
                         changed=sum(a != b for a, b in zip(v, parent, strict=True)), sha=sha,
                         skipped=skipped, parent_score=p, anchor_score=a, kept=accept(p, a), games=digest(tmp / 'pairs.gz'))
                durable(tmp / 'round.json', encoded(r))
                sync_dir(tmp)
                tmp.rename(folder)
                sync_dir(root)
            seen.add(r['sha'])
            if r['kept']:
                parent, pid = r['candidate']['v'], n
            history.append(r)
            if not (root / f'r{n + 1}').exists():
                record(ledger, history)
            print(row(r), flush=True)
        if limit == LAST:
            write_once(root / 'winner.json', dict(id=pid, v=parent))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path, help='series directory under the frozen archive')
    p.add_argument('--ledger', type=Path, required=True)
    p.add_argument('--workers', type=int, default=80)
    p.add_argument('--limit', type=int, default=LAST, choices=range(FIRST, LAST + 1))
    a = p.parse_args()
    with Pool(a.workers) as pool:
        run(a.root, a.ledger, pool, a.limit)

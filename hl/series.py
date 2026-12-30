"""Restartable ordered trials, with an atomic round archive and a single writer."""

import argparse
import gzip
import json
import os
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

from bench.archive import digest, durable, encoded, sync_dir
from bench.ledger import LEDGER
from hl.layout import initial, variant_id
from hl.recipes import apply, schedule, without_fit, without_search
from hl.samples import BASE, SIZES
from learn.duel import NODES, aggregate, pair
from learn.run import load, save

TAG = "<!-- hl200:r101 -->"
HEAD = """
## v0.0.5 · R101–R200 逐轮记录

2026-12-30。以 R096 为起点，公共提速不计轮。每轮使用不同的新开局，对上一暂留版 64 对、固定 R096 16 对，均换色，每方每着 2,000 节点。得分率分别至少为 54.6875% 与 43.75% 才暂留。空改动、重复版本和没有改变父版对照实走的尝试不计轮。各列均从候选视角报告。差异为父版对照中换色后实走不同的对数。参数摘要取 SHA-256 前 10 位。

| 轮 | 父 | 类别 | 实验 | 变动项 | 摘要 | 对父胜/和/负 | 得分 | 执红/执黑 | 差异 | 对 R096 胜/和/负 | 得分 | 决定 |
|---:|---:|---|---|---:|---|---|---:|---|---:|---|---:|---|"""


def row(r):
    p, a = r["parent_score"], r["anchor_score"]
    decision = "暂留" if r["kept"] else "退回"
    kind, key, title = r["recipe"]
    category = "搜索" if kind == "search" else "学习"

    def wdl(s):
        return f"{s['w']}/{s['d']}/{s['l']}"

    return f"| {r['n']} | {r['parent']} | {category} | {title} | {r['changed']} | `{r['sha'][:10]}` | {wdl(p)} | {p['score']:.2%} | {p['red']:.2%}/{p['black']:.2%} | {p['different']} | {wdl(a)} | {a['score']:.2%} | {decision} |"


def record(ledger, history):
    old = ledger.read_text() if ledger.exists() else ""
    new = (
        old.partition(TAG)[0].rstrip()
        + "\n\n"
        + TAG
        + HEAD
        + "\n"
        + "\n".join(map(row, history))
        + "\n"
    )
    if old.startswith(new):
        return
    if TAG in old and not new.startswith(old):
        raise ValueError("divergent ledger")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=ledger.parent, delete=False) as tmp:
        tmp.write(new)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, ledger)
    sync_dir(ledger.parent)


def inputs():
    files = [
        Path("catalog.json"),
        Path("pools.json"),
        Path("build/b0"),
        Path("models/hl100/selected.txt"),
        *Path("build").glob("xq_native*.so"),
        *Path("hl").glob("*.py"),
        Path("hl/PROTOCOL.md"),
        *Path("learn").glob("*.py"),
        *Path("arena").glob("*.py"),
    ]
    return {str(f): digest(f) for f in files}


def jobs(pools, n, candidate, parent):
    start = n - 101
    return [
        (op, candidate, opp, k)
        for k, count, opp in [("screen", 64, parent), ("anchor", 16, BASE)]
        for op in pools[k][start * count : (start + 1) * count]
    ]


def accept(p, a):
    return p["score"] >= 0.546875 and a["score"] >= 0.4375


def control(v):
    c = without_fit(v)
    return c if c != v else without_search(v)


def validate(pools):
    assert {k: len(v) for k, v in pools.items()} == SIZES
    families = [r["family_id"] for group in pools.values() for r in group]
    assert len(set(families)) == len(families)


def read(f):
    return json.loads(f.read_bytes())


def write_once(f, obj):
    if f.exists():
        assert f.read_bytes() == encoded(obj)
    else:
        save(f, encoded(obj))


def run(root, ledger, pool):
    root.mkdir(exist_ok=True)
    recipes = schedule()
    rows = read(Path("catalog.json"))["rows"]
    pools = read(Path("pools.json"))
    validate(pools)
    write_once(
        root / "config.json",
        dict(
            inputs=inputs(),
            nodes=NODES,
            recipes=recipes,
            parent=variant_id(BASE),
            rounds=100,
        ),
    )
    parent = initial()
    parent_id = 96
    seen = {variant_id(BASE)}
    history = []
    cursor = 0
    for n in range(101, 201):
        folder = root / f"r{n}"
        if folder.exists():
            r = load(folder)
            assert r["parent"] == parent_id and r["n"] == n and r["sha"] not in seen
            cursor = r["cursor"]
        else:
            skipped = []
            t = time.monotonic()
            while True:
                recipe = recipes[cursor]
                cursor += 1
                v = apply(parent, recipe, rows)
                sha = variant_id(v)
                if sha in seen:
                    skipped.append([cursor, "duplicate"])
                    continue
                pairs = pool.map(pair, jobs(pools, n, v, parent), chunksize=1)
                p, a = aggregate(pairs[:64]), aggregate(pairs[64:])
                if p["different"]:
                    break
                file = root / f"unused-{cursor}.gz"
                if not file.exists():
                    save(file, gzip.compress(encoded(pairs), mtime=0))
                skipped.append([cursor, "identical", digest(file)])
            data = gzip.compress(encoded(pairs), compresslevel=2, mtime=0)
            tmp = Path(tempfile.mkdtemp(dir=root, prefix=".building-"))
            durable(tmp / "pairs.gz", data)
            r = dict(
                n=n,
                parent=parent_id,
                candidate=dict(id=n, v=v),
                recipe=recipe,
                cursor=cursor,
                changed=sum(x != y for x, y in zip(v, parent, strict=True)),
                sha=sha,
                skipped=skipped,
                parent_score=p,
                anchor_score=a,
                kept=accept(p, a),
                games=digest(tmp / "pairs.gz"),
                seconds=round(time.monotonic() - t, 3),
            )
            durable(tmp / "round.json", encoded(r))
            sync_dir(tmp)
            tmp.rename(folder)
            sync_dir(root)
        seen.add(r["sha"])
        if r["kept"]:
            parent = r["candidate"]["v"]
            parent_id = n
        history.append(r)
        if not (root / f"r{n + 1}").exists():
            record(ledger, history)
        print(row(r), r["seconds"], flush=True)
    write_once(
        root / "winner.json", dict(id=parent_id, v=parent, manual=control(parent))
    )
    print("provisional", parent_id, variant_id(parent), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--ledger", type=Path, default=LEDGER)
    a = p.parse_args()
    with Pool(80) as pool:
        run(a.root, a.ledger, pool)

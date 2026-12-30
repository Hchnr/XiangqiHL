"""Sequential selection with a resumable, append-only evidence directory."""

import argparse
import gzip
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path
from bench.archive import encoded, durable, digest, sync_dir
from bench.ledger import LEDGER
from learn.model import O, identity
from learn.propose import seed, propose
from learn.duel import pair, aggregate, NODES

TAG = "<!-- hl100:20261230 -->"
HEAD = """

<!-- hl100:20261230 -->
## v0.0.4 · HL100 逐轮开发记录

2026-12-30 启动。每轮一个新候选，双方每着最多 2,000 节点。对当前父版 64 对，再对固定 B0 16 对，每对交换红黑。各轮使用互不相交的新开发族。父版栏为 0 时使用等价的 B0 参数。胜和负从候选视角看。第一个整数是轮次，摘要是模型 SHA-256 前 10 位。差异对数表示父版对照中两局实走不相同的开局数。

每轮父版得分至少 54.6875% 且对 B0 至少 37.5% 才暂留为下一轮比较对象。开发筛选允许负结果，未改变实走或重复模型不计轮。每 20 轮刷新一次训练集的深搜标签。最终提强须另验等时赛。

| 轮 | 父 | 改动与参数 | 变动项 | 摘要 | 对父胜/和/负 | 得分 | 执红/执黑 | 差异对数 | 对 B0 胜/和/负 | 得分 | 决定 |
|---:|---:|---|---:|---|---|---:|---|---:|---|---:|---|"""


def row(r):
    p, a = r["parent_score"], r["anchor_score"]
    info = r["proposal"]
    opts = " ".join(
        f"{k}={v}" for k, v in sorted(info["settings"].items(), key=lambda kv: O[kv[0]])
    )
    wdl = lambda t: f"{t['w']}/{t['d']}/{t['l']}"
    decision = "暂留" if r["kept"] else "退回"
    return f"| {r['n']} | {r['parent']} | {info['label']} {opts} | {info['changed']} | `{r['sha'][:10]}` | {wdl(p)} | {p['score']:.2%} | {p['red']:.2%}/{p['black']:.2%} | {p['different']} | {wdl(a)} | {a['score']:.2%} | {decision} |"


def record(ledger, results):
    old = ledger.read_text()
    text = (
        old.partition(TAG)[0].rstrip()
        + HEAD
        + "\n"
        + "\n".join(map(row, results))
        + "\n"
    )
    if old.startswith(text):
        return
    if TAG in old and not text.startswith(old):
        raise ValueError("concurrent ledger edit")
    if text != old:
        tmp = ledger.with_name(".hl100-" + str(os.getpid()))
        durable(tmp, text.encode())
        os.replace(tmp, ledger)
        sync_dir(ledger.parent)


def inputs():
    files = sorted(
        [
            *Path("learn").glob("*.py"),
            Path("pools.json"),
            Path("train.gz"),
            *Path("build").glob("xq_native*.so"),
            Path("build/b0"),
        ]
    )
    return {str(p): digest(p) for p in files}


def jobs(pools, n, candidate, parent):
    return [
        (op, candidate["v"], opponent, role)
        for role, width, opponent in (("screen", 64, parent["v"]), ("anchor", 16, None))
        for op in pools[role][(n - 1) * width : n * width]
    ]


def accept(p, a):
    return p["score"] >= 0.546875 and a["score"] >= 0.375


def save(path, data):
    tmp = path.with_suffix(".tmp." + str(os.getpid()))
    durable(tmp, data)
    if path.exists():
        raise FileExistsError(path)
    tmp.rename(path)
    sync_dir(path.parent)


def run(root, ledger, pool, limit):
    from learn.fit import fit

    root.mkdir(exist_ok=True)
    cfg = encoded(
        dict(inputs=inputs(), rounds=100, nodes=NODES, seed=41903001, scope="dev")
    )
    config = root / "config.json"
    if not config.exists():
        save(config, cfg)
    assert config.read_bytes() == cfg
    pools = json.loads(Path("pools.json").read_bytes())
    parent = seed()
    seen = {identity(parent["v"])}
    history = []
    for n in range(1, limit + 1):
        block = (n - 1) // 20
        if (n - 1) % 20 == 0:
            fitfile = root / f"fit{block}.json"
            if not fitfile.exists():
                model = fit(pool, "train.gz", parent["v"] if block else None, block)
                save(fitfile, encoded(model))
            model = json.loads(fitfile.read_bytes())
        folder = root / f"r{n:03}"
        if folder.exists():
            r = load(folder)
            assert r["parent"] == parent["id"] and r["sha"] not in seen
        else:
            t = time.monotonic()
            skip = 0
            while True:
                candidate, meta = propose(parent, model, n, seen, skip)
                pairs = pool.map(pair, jobs(pools, n, candidate, parent), chunksize=1)
                p = aggregate(pairs[:64])
                a = aggregate(pairs[64:])
                if p["different"]:
                    break
                skip = meta["attempt"] + 1
                save(
                    root / f"unused-{n}-{skip}.gz",
                    gzip.compress(encoded([candidate, meta, pairs]), mtime=0),
                )
                if skip > 12:
                    raise RuntimeError("ineffective proposals")
            payload = gzip.compress(encoded(pairs), compresslevel=2, mtime=0)
            tmp = root / f".staging-{n}-{os.getpid()}"
            tmp.mkdir()
            data = tmp / "pairs.gz"
            durable(data, payload)
            r = dict(
                n=n,
                parent=parent["id"],
                sha=identity(candidate["v"]),
                candidate=candidate,
                parent_score=p,
                anchor_score=a,
                proposal=meta,
                kept=accept(p, a),
                block=block,
                fit=digest(fitfile),
                games=digest(data),
                seconds=round(time.monotonic() - t, 3),
            )
            durable(tmp / "round.json", encoded(r))
            sync_dir(tmp)
            tmp.rename(folder)
            sync_dir(root)
        history.append(r)
        if r["kept"]:
            parent = r["candidate"]
        seen.add(r["sha"])
        if n == limit or not (root / f"r{n + 1:03}").exists():
            record(ledger, history)
        print(row(r), r["seconds"], flush=True)
    if limit == 100:
        if (root / "winner.json").exists():
            assert (root / "winner.json").read_bytes() == encoded(parent)
        else:
            save(root / "winner.json", encoded(parent))
        print("winner", parent["id"], identity(parent["v"]))


def load(folder):
    r = json.loads((folder / "round.json").read_bytes())
    assert digest(folder / "pairs.gz") == r["games"] and r["sha"] == identity(
        r["candidate"]["v"]
    )
    return r


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--ledger", type=Path, default=LEDGER)
    ap.add_argument("--jobs", type=int, default=80)
    ap.add_argument("--limit", type=int, default=100, choices=range(1, 101))
    args = ap.parse_args()
    with Pool(args.jobs) as pool:
        run(args.root, args.ledger, pool, args.limit)

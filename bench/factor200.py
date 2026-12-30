"""Optional post-freeze diagnostics. Repeat fixed-node games with the target scanner."""

import argparse
import gzip
import json
import os
from multiprocessing import Pool
from pathlib import Path

import xq_native as xq
from arena.referee import State, START, decode
from bench.archive import digest, encoded
from bench.audit_hl import verify_pair
from bench.paired import intervals
from bench.ledger import append, LEDGER
from hl.layout import initial, variant_id
from hl.recipes import without_search, without_fit
from hl.series import read, write_once
from learn.duel import pair, aggregate, score
from learn.run import save

MATCHES = [
    ("full", "base"),
    ("full", "search"),
    ("full", "fit"),
    ("search", "base"),
    ("fit", "base"),
]
NAMES = {"base": "R096", "search": "仅新增搜索", "fit": "仅新增拟合", "full": "R196"}


def setup(root):
    w = read(root / "series/winner.json")
    assert read(root / "audit.json")["winner"] == w["id"] == 196
    cfg = read(root / "series/config.json")["inputs"]
    assert cfg["pools.json"] == digest(root / "pools.json")
    ops = read(root / "pools.json")["splits"]
    assert len({o["family_id"] for o in ops}) == len(ops) == 256
    v = w["v"]
    models = dict(full=v, base=initial(), fit=without_search(v), search=without_fit(v))
    assert (
        len({variant_id(x) for x in models.values()}) == 4
        and w["manual"] == models["search"]
    )
    return ops, models


def work(root, part, pool, verify):
    ops, models = setup(root)
    cfg = read(root / "series/config.json")["inputs"]
    module = Path(xq.__file__)
    native = digest(module)
    if verify:
        assert native != cfg[f"build/{module.name}"]
    else:
        assert native == cfg[f"build/{module.name}"]
    stats = []
    for a, b in MATCHES:
        tag = a + "-" + b
        pairs = [(ops[i], models[a], models[b], tag) for i in range(part, 256, 2)]
        path = root / f"{tag}.{part}.gz"
        if verify:
            data = json.loads(gzip.decompress(path.read_bytes()))
            assert data["host"] != os.uname().nodename
            assert data["native"] == cfg[f"build/{module.name}"]
            counts = pool.map(
                verify_pair, list(zip(pairs, data["games"], strict=True)), chunksize=1
            )
            stats.append(
                dict(file=path.name, sha=digest(path), plies=sum(counts), native=native)
            )
        elif not path.exists():
            games = pool.map(pair, pairs, chunksize=1)
            data = dict(host=os.uname().nodename, native=native, games=games)
            save(path, gzip.compress(encoded(data), mtime=0))
        print("verified" if verify else "played", tag, part, flush=True)
    if verify:
        write_once(root / f"factor-{part}.json", stats)


def report(root, ledger):
    ops, _ = setup(root)
    counts = [x for part in range(2) for x in read(root / f"factor-{part}.json")]
    assert len(counts) == len(set(x["file"] for x in counts)) == 10
    files = {x["file"]: x["sha"] for x in counts}
    rows = {}
    text = [
        "### R196 · 搜索与拟合分开补测",
        "",
        "在 256 个未参与选型的开局上换色，每场 512 局，双方每着 2,000 节点。四个版本共享公共提速与 R096 旧权重。仅新增搜索保留本批的搜索改动，取消本批拟合。仅新增拟合保留本批学到的权重，取消本批搜索改动。每行从左侧版本视角报告。",
        "",
        "| 左侧版本 | 对手 | 胜 | 和 | 负 | 得分率 | 执红 | 执黑 | 双侧 95% 区间 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for a, b in MATCHES:
        tag = a + "-" + b
        halves = []
        for n in range(2):
            path = root / f"{tag}.{n}.gz"
            assert digest(path) == files[path.name]
            halves.append(json.loads(gzip.decompress(path.read_bytes()))["games"])
        games = [halves[i % 2][i // 2] for i in range(256)]
        groups = {}
        for op, p in zip(ops, games, strict=True):
            assert op["family_id"] == p["family"] and p["role"] == tag
            pts = sum(score(g, c) for c, g in enumerate(p["games"])) / 2
            key = State.parse(START).board[decode(op["moves"][0])[0]]
            groups.setdefault(key, []).append(pts)
        lo, hi = intervals(groups)
        r = aggregate(games)
        rows[tag] = dict(**r, lo=lo, hi=hi)
        text.append(
            f"| {NAMES[a]} | {NAMES[b]} | {r['w']} | {r['d']} | {r['l']} | {r['score']:.2%} | {r['red']:.2%} | {r['black']:.2%} | [{lo:.2%}, {hi:.2%}] |"
        )
    text += [
        "",
        f"配对结果在 `factor.json`。同一组开局重复用于五场对照，每场单独按首着分层做 20,000 次配对重采样，种子 41903001。各行区间未做多重校正。第二台机器启用目标格反查后重搜全部 2,560 局、开局后 {sum(x['plies'] for x in counts):,} 手，逐着核对静态搜索节点、总节点、搜索深度、分数、着法及裁决。",
    ]
    write_once(root / "factor.json", rows)
    append(ledger, "HL200-factor-" + digest(root / "factor.json"), "\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=["play", "verify", "report"])
    p.add_argument("--part", type=int, choices=[0, 1])
    p.add_argument("--ledger", type=Path, default=LEDGER)
    p.add_argument("--jobs", type=int, default=32)
    a = p.parse_args()
    if a.action == "report":
        report(a.root, a.ledger)
    else:
        if a.part is None:
            p.error("missing part")
        with Pool(a.jobs) as pool:
            work(a.root, a.part, pool, a.action == "verify")

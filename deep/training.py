"""Counterfactual and outcome targets from the same independent games."""

import argparse
import gzip
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import xq_native as xq
from bench.archive import digest, encoded
from deep.mine import BASE
from hl.fit import load, solve, subsets
from hl.layout import W, PRIOR, EXTRA, SOURCE
from hl.tensors import features
from learn.run import save

GROUPS = subsets()
GROUPS.update(
    {
        "战术交换": GROUPS["无根与低值攻击"]
        + GROUPS["攻击关系图"]
        + GROUPS["子力与交换"],
        "将区压力": GROUPS["将门与炮线"]
        + GROUPS["到将距离分桶"]
        + GROUPS["王位和攻王"],
        "轻子协同": GROUPS["兵与仕相位置"] + GROUPS["守护关系图"],
        "残局攻守": GROUPS["残局独立位置表"]
        + GROUPS["将门与炮线"]
        + GROUPS["无根与低值攻击"],
    }
)
METHODS = ("反例排序", "胜负", "难例残差", "时序", "叶子胜负", "分歧胜负")


def extract(task):
    opening, rec = task
    assert rec["family"] == opening["family_id"]
    g = xq.Game()
    for move in opening["moves"]:
        g.push(move)
    outcome = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}[rec["result"]]
    trace = rec["trace"]
    tests = {r["j"]: r for r in rec["probes"]}
    labels = {j: (tag, d, lines[0]) for j, tag, _, d, lines in rec["labels"]}
    rows = []

    def after(pv):
        for m in pv:
            g.push(m)
        x = features(g) if g.verdict()[0] == "*" and not g.state()[3] else None
        for m in pv:
            g.pop()
        return x

    for j, m in enumerate(rec["moves"]):
        if j in labels:
            tag, d, (score, pv, exact) = labels[j]
            if d and exact and abs(score) < 1800:
                s = 1 if (j + len(opening["moves"])) % 2 == 0 else -1
                fast = trace[j][1]
                assert m == fast
                gap = 0
                x = features(g)
                leaf = after(pv)
                diff = [0] * len(x)
                if j in tests:
                    z = tests[j]
                    a, b = z["choices"]
                    assert (
                        a[1][0] == pv[0] and b[1][0] == fast and a[0] - b[0] == z["gap"]
                    )
                    gap = max(-1600, min(z["gap"], 1600))
                    if gap >= 90:
                        # First-ply comparison. Penalize the refuted move even
                        # when it won material immediately. Include checking moves.
                        for k, mv in [(s, pv[0]), (-s, fast)]:
                            g.push(mv)
                            diff = [
                                t + k * u
                                for t, u in zip(diff, features(g), strict=True)
                            ]
                            g.pop()

                def next_score(offset):
                    return (
                        s * trace[j + offset][0]
                        if j + offset < len(trace)
                        else 800 * outcome
                    )

                meta = [
                    rec["index"],
                    j,
                    s,
                    score * s,
                    outcome,
                    gap,
                    int(tag != "phase"),
                    int(pv[0] != m),
                    next_score(4),
                    next_score(12),
                    int(g.state()[3]),
                ]
                rows.append((meta, x, leaf or [0] * len(x), diff))
        g.push(m)
    return rows


def tensor(root):
    folder = root / "tensors"
    folder.mkdir()
    ops = json.loads((root / "pools.json").read_bytes())["train"]
    hashes = {}
    for part in range(2):
        hashes.update(
            json.loads((root / f"checked-{part}.json").read_bytes())["inputs"]
        )
    assert len(hashes) == 16
    manifest = {}
    with Pool(64) as pool:
        for n, (name, h) in enumerate(sorted(hashes.items())):
            f = root / name
            assert digest(f) == h
            records = json.loads(gzip.decompress(f.read_bytes()))
            assert [r["index"] for r in records] == list(range(256 * n, 256 * n + 256))
            result = pool.map(
                extract, [(ops[r["index"]], r) for r in records], chunksize=1
            )
            cols = zip(*(row for batch in result for row in batch))
            out = folder / f"rows{n:02}.npz"
            np.savez_compressed(
                out,
                **{
                    k: np.asarray(v, dtype=np.int16)
                    for k, v in zip(("meta", "x", "leaf", "diff"), cols, strict=True)
                },
            )
            manifest[out.name] = digest(out)
            print(n, sum(map(len, result)), flush=True)
    save(folder / "manifest.json", encoded(manifest))


def fit_one(data, method, idx):
    m = data["meta"].astype(float)
    source = {"反例排序": "diff", "叶子胜负": "leaf"}.get(method, "x")
    x = data[source]
    b = data["score:" + source]
    valid = (np.abs(b) < 1650) & np.any(x != 0, axis=1)
    if source == "diff":
        valid &= m[:, 5] >= 90
    train = valid & (m[:, 0] % 8 != 0)
    held = valid & ~train
    assert held.sum() and train.sum()
    y = m[:, 4]
    hard = (m[:, 5] >= 90) * 3.0 + m[:, 6] + m[:, 7]
    w = np.ones(len(m))
    if method == "反例排序":
        t = 200 * np.tanh((np.clip(m[:, 5], 90, 420) - b) / 200)
        w = np.exp(-np.maximum(b - 200, 0) / 300)
    elif method in ("胜负", "分歧胜负", "叶子胜负"):
        u = np.tanh(b / 580.0)
        curvature = np.maximum(0.18, 1 - u * u)
        t = 580 * (y - u) / curvature
        w = curvature * (1 + hard if method == "分歧胜负" else 1.0)
    elif method == "难例残差":
        t = m[:, 3] - b
        w = (1 + hard) / np.maximum(1, np.abs(t) / 180)
    else:
        assert method == "时序"
        t = 0.5 * m[:, 3] + 0.30 * m[:, 8] + 0.20 * m[:, 9] - b
        w = 1 / np.maximum(1, np.abs(t) / 220)
    a = x[:, idx].astype(float)
    r = a[train]
    reg = np.maximum(1, 8 * np.sqrt((r * r).mean(0))) ** 2 * len(r) / 400
    v = solve(r, t[train], w[train], reg)
    cap = np.select(
        [idx < 350, idx < 357, idx < 377, idx < 727], [38, 38, 12, 32], default=16
    )
    delta = np.rint(
        np.clip(v * (0.36 if "胜负" in method else 0.62), -cap, cap)
    ).astype(int)

    def loss(p):
        if method == "反例排序":
            return np.mean((p > 0) + 0.5 * (p == 0))
        if "胜负" in method:
            return np.mean((np.tanh(p / 580.0) - y[held]) ** 2)
        return np.mean(np.abs(p - m[held, 3]))

    z = b[held]
    stats = dict(
        n=int(train.sum()),
        held=int(held.sum()),
        before=round(float(loss(z)), 6),
        after=round(float(loss(z + a[held] @ delta)), 6),
    )
    return dict(
        stats=stats,
        scope=idx.tolist(),
        weights=[
            [int(W + j if j < 377 else EXTRA + j - 377), int(d)]
            for j, d in zip(idx, delta)
            if d
        ],
    )


def validate_coverage(root, meta, shard_count=16, shard_size=256):
    """Check that the tensors contain every eligible label from verified games.

    Some completed games have no eligible labels, so counting distinct game
    indices in the tensors is not a valid check of source-game coverage.
    """
    openings = json.loads((root / "pools.json").read_bytes())["train"]
    assert len(openings) == shard_count * shard_size
    assert len({op["family_id"] for op in openings}) == len(openings)
    hashes = {}
    for part in range(2):
        inputs = json.loads((root / f"checked-{part}.json").read_bytes())["inputs"]
        assert not hashes.keys() & inputs.keys()
        hashes.update(inputs)
    assert set(hashes) == {f"train-{n:02}.gz" for n in range(shard_count)}
    expected = []
    for n in range(shard_count):
        name = f"train-{n:02}.gz"
        path = root / name
        assert digest(path) == hashes[name]
        records = json.loads(gzip.decompress(path.read_bytes()))
        assert [r["index"] for r in records] == list(
            range(n * shard_size, (n + 1) * shard_size)
        )
        for rec in records:
            i = rec["index"]
            assert rec["family"] == openings[i]["family_id"]
            labels = {r[0]: r for r in rec["labels"]}
            assert len(labels) == len(rec["labels"])
            for j, _, _, depth, lines in labels.values():
                assert 0 <= j < len(rec["moves"])
                score, _, exact = lines[0]
                if depth and exact and abs(score) < 1800:
                    expected.append((i, j))
    actual = [(int(i), int(j)) for i, j in meta[:, :2]]
    assert sorted(actual) == sorted(expected)
    return len(openings) - len({i for i, _ in actual})


def fit(root):
    folder = root / "tensors"
    data = load(folder)
    m = data["meta"]
    games_without_rows = validate_coverage(root, m)
    for k in ["x", "leaf", "diff"]:
        data["score:" + k] = data[k] @ np.array(
            BASE[W:PRIOR] + BASE[EXTRA:SOURCE], dtype=float
        )
    rows = {}
    for method in METHODS:
        for name, ids in GROUPS.items():
            assert len(set(ids)) == len(ids)
            rows[method + name] = fit_one(data, method, np.array(ids))
        print(method, rows[method + "全特征联合"]["stats"], flush=True)
    result = dict(
        rows=rows,
        manifest=digest(folder / "manifest.json"),
        train=int(sum(m[:, 0] % 8 != 0)),
        held=int(sum(m[:, 0] % 8 == 0)),
        hard=int(sum(m[:, 5] >= 90)),
        games_without_rows=games_without_rows,
    )
    save(root / "catalog.json", encoded(result))
    print(len(rows), len(m), digest(root / "catalog.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=["tensor", "fit"])
    a = p.parse_args()
    (tensor if a.action == "tensor" else fit)(a.root)

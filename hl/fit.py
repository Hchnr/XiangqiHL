"""Distinct estimators on grouped training rows. Never fit on development play."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.archive import digest, encoded
from hl.layout import W, PRIOR, EXTRA, SOURCE
from hl.samples import BASE
from learn.run import save


# Feature subsets form the hypotheses. The five losses use different supervision.
def subsets():
    def ids(*ranges):
        return [j for a, b in ranges for j in range(a, b)]

    return {
        "子力与交换": ids((350, 357), (368, 372)),
        "三大子位置": ids((0, 150)),
        "兵与仕相位置": ids((150, 300), (360, 362)),
        "王位和攻王": ids((300, 350), (357, 361)),
        "活动性与受困": ids((362, 368), (372, 377)),
        "残局独立位置表": ids((377, 727)),
        "异种子力交互": ids((727, 776)),
        "守护关系图": ids((776, 825)),
        "攻击关系图": ids((825, 874)),
        "无根与低值攻击": ids((923, 965)),
        "到将距离分桶": ids((874, 923)),
        "将门与炮线": ids((965, 1017)),
        "全局位置残差": ids((0, 377)),
        "攻守联合": ids((362, 377), (776, 874), (923, 965)),
        "残局与兵种协同": ids((150, 200), (727, 776), (965, 1017)),
        "全特征联合": ids((0, 1017)),
    }


OBJECTIVES = ["稳健深搜", "快慢分歧", "胜负校准", "四手时序", "主变叶胜负"]
POLICIES = [
    "随机负例排序",
    "浅搜错着排序",
    "次优反例排序",
    "混合难例排序",
    "方向迁移排序",
]


def load(root):
    parts = []
    for f, h in json.loads((root / "manifest.json").read_bytes()).items():
        assert digest(root / f) == h
        with np.load(root / f) as data:
            parts.append(dict(data))
    return {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}


def solve(x, y, weights, reg):
    a = x.T * weights
    return np.linalg.solve(a @ x + np.diag(reg), a @ y)


def calibrate(m, x, subset, method):
    # All values are red-centric. Standardize the penalties by RMS.
    y = m[:, 3].astype(float)
    b = x[:, :377] @ np.array(BASE[W:PRIOR], dtype=float)
    idx = np.array(subset)
    x = x[:, idx].astype(float)
    ok = (
        (m[:, 0] % 8 != 0)
        & (np.abs(b) < 1500)
        & (np.abs(y) < 1550)
        & (np.abs(x).sum(1) > 0)
    )
    if method == 4:
        ok &= np.abs(x).sum(1) > 0
    a = x[ok]
    z = b[ok]
    y = y[ok]
    meta = m[ok]
    rms = np.sqrt((a * a).mean(0))
    reg = np.maximum(1, 5 * rms) ** 2 * (len(z) / 550)
    if method == 0:
        # Huber reweighting caps tactical outliers in positional training.
        t = y - z
        w = np.where(meta[:, 8] == 0, 1.0, 0.35)
        v = np.zeros(a.shape[1])
        for _ in range(3):
            residual = np.abs(t - a @ v)
            v = solve(a, t, w * np.minimum(1, 80 / np.maximum(1, residual)), reg)
    elif method == 1:
        t = (y - z).clip(-300, 300)
        w = 1 + 2.0 * meta[:, 7] + np.minimum(2.0, abs(y - meta[:, 5]) / 100)
        v = solve(a, t, w, reg)
    elif method in (2, 4):
        # A draw is half a win. Newton updates on a logistic result objective.
        t = meta[:, 4].astype(float)
        v = np.zeros(a.shape[1])
        for _ in range(3):
            u = np.tanh((z + a @ v) / 600)
            curvature = np.maximum(0.15, 1 - u * u)
            target = 600 * (t - u) / curvature + a @ v
            v = solve(a, target, curvature, reg * 5)
    else:
        t = 0.55 * y + 0.45 * meta[:, 10].astype(float).clip(-1800, 1800) - z
        w = 1.0 / (1 + np.abs(meta[:, 10] - y) / 350)
        v = solve(a, t.clip(-240, 240), w, reg)
    limit = np.select(
        [idx < 350, idx < 357, idx < 377, idx < 727, idx < 776],
        [42, 42, 12, 45, 18],
        default=24,
    )
    step = np.rint(
        np.clip(v * ([0.85, 0.55, 0.30, 0.7, 0.32][method]), -limit, limit)
    ).astype(int)
    val = (m[:, 0] % 8 == 0) & (np.abs(b) < 1500) & (np.abs(m[:, 3]) < 1550)
    before = b[val]
    after = before + x[val] @ step

    def loss(s):
        if method in (2, 4):
            return np.mean((np.tanh(s / 600) - m[val, 4]) ** 2)
        return np.mean(abs(s - m[val, 3]))

    return (
        dict(
            n=len(z),
            held=int(val.sum()),
            metric="wdl_mse" if method in (2, 4) else "mae",
            before=round(float(loss(before)), 5),
            after=round(float(loss(after)), 5),
        ),
        [
            [int(W + j if j < 377 else EXTRA + j - 377), int(d)]
            for j, d in zip(idx, step)
            if d
        ],
    )


def ranking(m, choices, kind):
    # Sparse Bradley-Terry comparison with a diagonal curvature approximation.
    source = [9, 3, 6, None, None][kind]
    blocks = []
    for start in [source] if source else [3, 6, 9]:
        ok = choices[:, start] >= 0
        blocks.append(np.c_[m[ok, 0], choices[ok, :3], choices[ok, start : start + 3]])
    pairs = np.concatenate(blocks)
    train = pairs[:, 0] % 8 != 0
    pos = pairs[:, 1:4]
    neg = pairs[:, 4:]
    v = np.zeros(812)
    for _ in range(18):
        gap = (v[pos[train]] - v[neg[train]]).sum(1)
        p = 1 / (1 + np.exp(gap))

        def hist(a, x):
            return np.bincount(
                a[train].ravel(), weights=np.repeat(x, 3), minlength=len(v)
            )

        g = hist(pos, p) - hist(neg, p) - 12 * v
        h = hist(pos, p * (1 - p)) + hist(neg, p * (1 - p)) + 12
        v += 0.4 * g / h
        if kind == 4:
            v[:700] = 0
    score = (v[pos[~train]] - v[neg[~train]]).sum(1)
    return dict(
        n=int(train.sum()),
        held=int((~train).sum()),
        metric="rank",
        before=0.5,
        after=round(float(np.mean((score > 0) + 0.5 * (score == 0))), 5),
    ), [
        [int(PRIOR + i if i < 350 else SOURCE + i - 350), int(t)]
        for i, t in enumerate(np.rint(300 * v).clip(-1600, 1600))
        if t
    ]


def fit(root, out):
    data = load(root)
    m = data["meta"]
    assert len(set(m[:, 0])) <= 4096
    assert not (set(m[m[:, 0] % 8 == 0, 0]) & set(m[m[:, 0] % 8 != 0, 0]))
    rows = {}
    for kind, title in enumerate(OBJECTIVES):
        for name, idx in subsets().items():
            stats, weights = calibrate(m, data["leaf" if kind == 4 else "x"], idx, kind)
            rows[title + name] = dict(
                stats=stats, weights=weights, scope=idx, rank=False
            )
        stats, weights = ranking(m, data["choice"], kind)
        rows[POLICIES[kind]] = dict(stats=stats, weights=weights, rank=True)
        print(title, stats, flush=True)
    result = dict(
        rows=rows,
        train=int((m[:, 0] % 8 != 0).sum()),
        held=int((m[:, 0] % 8 == 0).sum()),
        manifest=digest(root / "manifest.json"),
    )
    save(out, encoded(result))
    print(len(rows), len(m), digest(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    fit(a.root, a.out)

"""Closed-form, regularized corrections to the evaluation and a smoothed move prior."""

import gzip
import json
from collections import Counter
import math
from pathlib import Path
import numpy as np
from arena.referee import State, decode
from learn.model import EVAL, PST, weights, initial, engine
import xq_native as xq


def labels(job):
    row, profile, block = job
    e = engine(profile)
    g = xq.Game()
    sign = {"1-0": 1, "1/2-1/2": 0, "0-1": -1}[row["result"]]
    pick = {j: (s, pv) for j, s, pv, _, _ in row["teacher"]}
    train = []
    policy = []
    for i, m in enumerate(row["moves"]):
        if i in pick:
            s, pv = pick[i]
            if block:
                e.clear()
                t = e.run(g, nodes=32000, depth=64)
                s, pv, _ = t["lines"][0]
            b = State.parse(g.fen()).board
            bins = {}
            for move in g.legal():
                a, d = decode(move)
                if not b[d]:
                    bins[move] = xq.bin(b[a], d)
            if pv[0] in bins and len(bins) > 1:
                policy.append((bins[pv[0]], list(bins.values())))
            red = 1 if i % 2 == 0 else -1
            base = xq.evaluate(g) * red
            if abs(base) < 1600 and abs(s) < 2000 and not g.state()[3]:
                train.append((xq.features(g), s * red, sign, base))
        g.push(m)
    return train, policy


def regression(x, target, regularization):
    gram = x.T @ x
    penalty = np.full(EVAL, regularization)
    penalty[PST : PST + 7] *= 1.5
    penalty[357:362] *= 5
    penalty[362:365] *= 25
    return np.linalg.solve(gram + np.diag(penalty), x.T @ target)


def prior(policy):
    actual, expected = Counter(), Counter()
    for move, options in policy:
        actual[move] += 1
        for m in options:
            expected[m] += 1 / len(options)
    return [
        round(100 * math.log((actual[i] + 5) / (expected[i] + 5))) for i in range(PST)
    ]


def fit(pool, source, profile, block):
    games = json.loads(gzip.decompress(Path(source).read_bytes()))
    # Hold back every tenth family. Rotate training subsets when refreshing the teacher.
    parts = [
        (r, profile, block)
        for i, r in enumerate(games)
        if block == 0 or i % 10 in (0, block * 2 - 1, block * 2)
    ]
    groups = pool.map(labels, parts, chunksize=4)
    sample, valid, policy = [], [], []
    for (game, _, _), (rows, choices) in zip(parts, groups):
        if int(game["id"][1:]) % 10 == 0:
            valid.extend(rows)
        else:
            sample.extend(rows)
            policy.extend(choices)

    def matrices(rows):
        x, s, y, b = map(np.array, zip(*rows))
        return x.astype(float), s, y, b

    x, s, y, b = matrices(sample)
    xv, sv, yv, bv = matrices(valid)
    manual = np.array(weights(initial()))
    assert np.all(x @ manual == b)
    model = dict(
        policy=prior(policy),
        block=block,
        families=len(parts),
        positions=len(sample),
        validation=len(valid),
        choices=len(policy),
        base_mae=float(np.mean(abs(bv - sv))),
        holdout={},
    )
    scale = len(sample) / 16000
    for name, target, reg in [
        ("deep", np.clip(s - b, -250, 250), 160),
        ("sharp", np.clip(s - b, -500, 500), 40),
        ("outcome", 600 * (y - np.tanh(b / 600)), 240),
        ("mixed", 0.6 * np.clip(s - b, -400, 400) + 240 * (y - np.tanh(b / 600)), 90),
    ]:
        delta = regression(x, target, reg * scale)
        delta[:PST] = delta[:PST].clip(-100, 100)
        delta[PST : PST + 7] = delta[PST : PST + 7].clip(-90, 90)
        delta[357:365] = delta[357:365].clip(-15, 15)
        delta[365:] = delta[365:].clip(-60, 60)
        model[name] = np.rint(delta).astype(int).tolist()
        model["holdout"][name] = round(
            float(np.mean(abs(xv @ (manual + model[name]) - sv))), 3
        )
    return model

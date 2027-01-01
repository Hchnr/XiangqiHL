"""Fit a small material table against the opposing palace defenders."""

import argparse
from pathlib import Path

import numpy as np
import xq_native as xq

from bench.archive import durable, encoded
from hl.layout import EXTRA, PRIOR, SIZE, SOURCE, W
from learn.model import engine, identity
from tools.confirm600 import model_bytes
from tune.aligned import confidence
from tune.pooled import archives, leaf_batches, training_shards
from tune.recipes import S70, read

BINS = 225


def indices(openings, records, meta, measure=xq.balance_indices):
    """Recover absolute counts at each PV leaf, including captures within it."""
    result = []
    for r in records:
        ix = r["index"]
        assert openings[ix]["family_id"] == r["family"]
        g = xq.Game()
        for m in openings[ix]["moves"]:
            g.push(m)
        lines = {
            j: pv
            for j, _, _, depth, choices in r["labels"]
            for score, pv, exact in choices[:1]
            if depth and exact and abs(score) < 1800
        }
        for j, move in enumerate(r["moves"]):
            if j in lines:
                assert list(meta[len(result), :2]) == [ix, j]
                for m in lines[j]:
                    g.push(m)
                result.append(measure(g))
                for _ in lines[j]:
                    g.pop()
            g.push(move)
        assert g.fen() == r["final"]
    assert len(result) == len(meta)
    return np.asarray(result, dtype=int)


def samples(roots, base, measure=xq.balance_indices):
    weights = np.array(base[W:PRIOR] + base[EXTRA:SOURCE], dtype=float)
    batches = leaf_batches(roots, weights)
    parts = []
    for season, (root, openings) in enumerate(roots):
        for shard, records in training_shards(root):
            number, m, _, score, valid = next(batches)
            assert number == season
            assert all(r["index"] == shard * 256 + j for j, r in enumerate(records))
            bins = indices(openings, records, m, measure)
            games = 4096 * season + m[:, 0].astype(int)
            parts.append((games[valid], m[valid], score[valid], bins[valid]))
        print(root.name, "complete", flush=True)
    return tuple(np.concatenate(col) for col in zip(*parts, strict=True))


def fit(games, meta, score, bins):
    """One weighted Gauss-Newton update, with two opposite signs per row."""
    y = meta[:, 4]
    pred = np.tanh(score / 550)
    grad = np.maximum(0.12, 1 - pred**2)
    train = games % 8 != 0
    w = train * grad * confidence(meta)["soft"]
    red, black = bins.T
    joint = np.bincount(red * BINS + black, w * grad, minlength=BINS**2)
    joint = joint.reshape(BINS, BINS)
    gram = np.diag(joint.sum(0) + joint.sum(1)) - joint - joint.T
    reg = 0.001 * np.maximum(w.sum(), 4 * np.diag(gram))
    target = 550 * w * (y - pred)
    rhs = np.bincount(red, target, minlength=BINS) - np.bincount(
        black, target, minlength=BINS
    )
    step = np.linalg.solve(gram + np.diag(reg), rhs)
    table = np.rint(np.clip(0.75 * step, -100, 100)).astype(int)
    after = score + table[red] - table[black]
    loss = (np.tanh(np.c_[score, after] / 550) - y[:, None]) ** 2

    def report(mask):
        diff = loss[mask, 1] - loss[mask, 0]
        clusters = np.bincount(games[mask], weights=diff - diff.mean())
        return dict(
            n=len(diff),
            wdl_mse=loss[mask].mean(0).tolist(),
            cluster_se=float(np.linalg.norm(clusters) / len(diff)),
        )

    return table.tolist(), dict(
        train=int(train.sum()),
        held=report(~train),
        matched=report(~train & (meta[:, 7] == 0)),
    )


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    if xq.BALANCE_BINS != BINS:
        raise ValueError("wrong native balance layout")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.out}")
    base = read("models/dev595/s70.txt", S70, SIZE + 6)
    manifest = {}
    table, report = fit(*samples(list(archives(args.cache, manifest)), base))
    v = base + [0] * (2 + xq.CONTEXT_BINS) + table
    engine(v)
    report.update(sha=identity(v), parent=S70, archives=manifest)
    durable(args.out / "balance.txt", model_bytes(v))
    durable(args.out / "report.json", encoded(report))
    print(report)


if __name__ == "__main__":
    main()

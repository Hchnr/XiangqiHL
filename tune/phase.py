"""Fit piece values conditioned on both sides' remaining attacking material."""

import argparse
from pathlib import Path

import numpy as np
import xq_native as xq

from bench.archive import durable, encoded
from hl.layout import SIZE
from learn.model import engine, identity
from tools.confirm600 import model_bytes
from tune.aligned import confidence
from tune.balance import samples
from tune.pooled import archives
from tune.recipes import S156, read

V11 = SIZE + 8 + 588 + 225 + 1
TYPES = "RNCPABK"
BINS = 5 * 5 * len(TYPES)


def measure(game):
    board = game.fen().split()[0]
    counts = [board.count(c) for c in TYPES + TYPES.lower()]
    return [*xq.balance_indices(game), *counts]


def features(counts):
    """Each side contributes its own full counts in the matching seven bins."""
    c = counts.reshape(-1, 2, len(TYPES))
    force = np.minimum(4, 2 * c[:, :, 0] + c[:, :, 1] + c[:, :, 2])
    x = np.zeros((len(c), 25, len(TYPES)), dtype=np.int8)
    rows = np.arange(len(c))
    red, black = force.T
    x[rows, 5 * red + black] = c[:, 0]
    x[rows, 5 * black + red] -= c[:, 1]
    return x.reshape(len(c), BINS)


def fit(games, meta, score, counts):
    return fit_table(games, meta, score, features(counts), steps=4, ridge=0.001)


def fit_table(games, meta, score, x, *, steps, ridge):
    """Damped Gauss-Newton updates for signed corrections to S156."""
    train = games % 8 != 0
    z = x[train].astype(float)
    trust = confidence(meta[train])["soft"]
    y = meta[:, 4]
    table = np.zeros(x.shape[1])
    # Fit only to training games. Regularize the whole correction, not
    # just the current step. Quantize once after the final iteration.
    for _ in range(steps):
        pred = np.tanh((score[train] + z @ table) / 550)
        grad = np.maximum(0.12, 1 - pred**2)
        w = grad * trust
        gram = z.T @ (z * (w * grad)[:, None])
        reg = ridge * np.maximum(w.sum(), 4 * np.diag(gram))
        rhs = z.T @ (550 * w * (y[train] - pred)) - reg * table
        table += 0.75 * np.linalg.solve(gram + np.diag(reg), rhs)
    table = np.rint(np.clip(table, -100, 100)).astype(int)
    after = score + x @ table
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.out}")
    parent = read("models/dev595/s156.txt", S156, V11)
    manifest = {}
    roots = list(archives(args.cache, manifest))
    games, meta, score, rows = samples(roots, parent, measure)
    # The archived tensor gives only the linear part of S156. Restore
    # its v10 material score on the PV leaves before fitting the residuals.
    balance = np.asarray(parent[-226:-1])
    score += balance[rows[:, 0]] - balance[rows[:, 1]]
    table, report = fit(games, meta, score, rows[:, 2:])
    v = parent + [0] * 75 + table
    engine(v)
    report.update(sha=identity(v), parent=S156, archives=manifest)
    durable(args.out / "phase.txt", model_bytes(v))
    durable(args.out / "report.json", encoded(report))
    print(report)


if __name__ == "__main__":
    main()

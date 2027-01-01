"""Reproduce the two low-dimensional leaf fits used by trials 49–52."""

import argparse
from pathlib import Path

import numpy as np

from hl.layout import EXTRA, PRIOR, SOURCE, W
from tune.pooled import archives, leaf_batches
from tune.recipes import CORRECTIONS, PARENT, read


def load(base, roots):
    weights = np.array(base[W:PRIOR] + base[EXTRA:SOURCE], dtype=float)
    batches = []
    for season, meta, features, score, valid in leaf_batches(roots, weights):
        # Keep each season's games separate while preserving the modulo-8 split.
        games = meta[:, 0].astype(int) + 4096 * season
        rows = np.c_[games, meta[:, 4], score, features[:, 350:377]]
        batches.append(rows[valid])
    return np.concatenate(batches)


def fit(x, score, outcome):
    """Five Newton steps for regularized logistic loss, then integer rounding."""
    w = np.zeros(x.shape[1])
    ridge = 0.005 * len(x)
    for _ in range(5):
        pred = np.tanh((score + x @ w) / 550)
        rhs = x.T @ (550 * (outcome - pred)) - ridge * w
        gram = x.T @ (x * (1 - pred**2)[:, None]) + ridge * np.eye(len(w))
        w += np.linalg.solve(gram, rhs)
    return np.rint(w).astype(int)


def estimate(rows, size):
    games, outcome, score = rows[:, :3].T
    test = games.astype(int) % 8 == 0
    x = rows[:, 3 : 3 + size]
    delta = fit(x[~test], score[~test], outcome[~test])
    scores = np.c_[score[test], score[test] + x[test] @ delta]
    loss = (np.tanh(scores / 550) - outcome[test, None]) ** 2
    diff = loss[:, 1] - loss[:, 0]
    # The same game may contribute several correlated leaf positions.
    errors = np.bincount(games[test].astype(int), weights=diff - diff.mean())
    return delta.tolist(), dict(
        train=int((~test).sum()),
        held=int(test.sum()),
        mse=loss.mean(0).tolist(),
        cluster_se=float(np.linalg.norm(errors) / len(diff)),
    )


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    base = read("models/hl600/selected.txt", PARENT)
    rows = load(base, archives(args.cache, {}))
    for name, expected in CORRECTIONS.items():
        delta, report = estimate(rows, len(expected))
        print(name, delta, report)
        if tuple(delta) != expected:
            raise ValueError(f"{name} differs from the screened profile")


if __name__ == "__main__":
    main()

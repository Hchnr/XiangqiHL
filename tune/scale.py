"""Calibrate the evaluation by the remaining attacking material at PV leaves."""

import argparse
from pathlib import Path

import numpy as np

from bench.archive import durable, encoded
from hl.layout import SIZE
from learn.model import engine, identity
from tools.confirm600 import model_bytes
from tune.aligned import confidence
from tune.balance import samples
from tune.pooled import archives
from tune.recipes import S70, S156, read

BINS = 5 * 5 * 3


def indices(balance, score):
    # balance encodes (((5 * rooks + horses + cannons) * 3 + pawns)
    # * 5 + opposing guards). Pawns are already capped at two.
    officers = balance // 15
    force = np.minimum(4, 2 * (officers // 5) + officers % 5)
    ahead = (score < 0).astype(int)
    row = np.arange(len(ahead))
    return (
        (force[row, ahead] * 5 + force[row, 1 - ahead]) * 3
        + balance[row, ahead] // 5 % 3
    )


def fit(games, meta, score, balance):
    train = games % 8 != 0
    idx = indices(balance, score)
    w = train * confidence(meta)["soft"]
    z = score / 550
    y = meta[:, 4]
    factor = np.ones(BINS)
    # Damped Gauss-Newton iterations. A ridge penalty shrinks each
    # factor towards one, leaving bins without training examples intact.
    for _ in range(6):
        pred = np.tanh(factor[idx] * z)
        grad = z * (1 - pred**2)
        error = np.bincount(idx, w * grad * (y - pred), minlength=BINS)
        info = np.bincount(idx, w * grad**2, minlength=BINS)
        factor += 0.65 * (error + 15 * (1 - factor)) / (info + 15)
        factor = np.clip(factor, 0.15, 2.0)
    table = np.rint(256 * (factor - 1)).astype(int)
    # Match C++ division towards zero, including negative evaluations.
    after = np.trunc(score * (256 + table[idx]) / 256)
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
    parser.add_argument("--parent", choices=("S70", "S156"), default="S156")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.out}")
    v11 = SIZE + 8 + 588 + 225 + 1
    sha, size = (S70, SIZE + 6) if args.parent == "S70" else (S156, v11)
    base = read(f"models/dev595/{args.parent.lower()}.txt", sha, size)
    manifest = {}
    games, meta, score, bins = samples(list(archives(args.cache, manifest)), base)
    padded = base + [0] * (v11 - size)
    # leaf_batches evaluates the two linear feature blocks. Add the
    # optional v10 material correction before choosing the stronger side.
    balance = np.asarray(padded[-226:-1])
    score += balance[bins[:, 0]] - balance[bins[:, 1]]
    table, report = fit(games, meta, score, bins)
    v = padded + table
    engine(v)
    report.update(sha=identity(v), parent=sha, archives=manifest)
    durable(args.out / "scale.txt", model_bytes(v))
    durable(args.out / "report.json", encoded(report))
    print(report)


if __name__ == "__main__":
    main()

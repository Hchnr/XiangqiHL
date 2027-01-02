"""Fit crossed attackers against the two wings of the defending palace."""

import argparse
from pathlib import Path

import numpy as np
import xq_native as xq

from bench.archive import durable, encoded
from learn.model import engine, identity
from tools.confirm600 import model_bytes
from tune.balance import samples
from tune.phase import V11, fit_table
from tune.pooled import archives
from tune.recipes import S156, read

EXPAND = str.maketrans({str(i): "." * i for i in range(1, 10)})


def measure(game):
    ranks = game.fen().split()[0].split("/")
    board = "".join(reversed(ranks)).translate(EXPAND)
    return [*xq.balance_indices(game), *board.encode("ascii")]


def features(boards):
    """Signed wing counts, oriented by the attacker's colour and advance."""
    rows = boards.reshape(-1, 10, 9)
    x = np.zeros((len(rows), 16), dtype=np.int8)
    for side, attack, pieces, defenders in (
        (1, rows, b"RNCP", b"ab"),
        (-1, rows[:, ::-1], b"rncp", b"AB"),
    ):
        back = attack[:, 9]
        for t, piece in enumerate(pieces):
            i, r, f = np.where(attack[:, 5:] == piece)
            signs = side * np.sign(f - 4)
            for j, guard in enumerate(defenders):
                gap = (back[:, 3 - j] == guard).astype(int) - (back[:, 5 + j] == guard)
                bins = j * 8 + t * 2 + (r >= 2)
                # Several attackers can contribute to one bin in a single row.
                np.add.at(x, (i, bins), signs * gap[i])
    return x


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
    balance = np.asarray(parent[-226:-1])
    score += balance[rows[:, 0]] - balance[rows[:, 1]]
    x = features(rows[:, 2:])
    table, report = fit_table(games, meta, score, x, steps=1, ridge=0.002)
    v = parent + [0] * (75 + 175 + 2) + table
    engine(v)
    report.update(sha=identity(v), parent=S156, archives=manifest)
    durable(args.out / "wing.txt", model_bytes(v))
    durable(args.out / "report.json", encoded(report))
    print(report)


if __name__ == "__main__":
    main()

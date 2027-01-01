"""Fit five S70 evaluation variants on archived HL300–600 self-play leaves."""

import argparse
from pathlib import Path

import numpy as np

from bench.archive import durable, encoded
from hl.layout import EXTRA, PRIOR, SIZE, SOURCE, W
from learn.model import engine, identity
from tune.pooled import archives, leaf_batches
from tune.recipes import S70, read


def columns(terms, relations):
    """Half-open ranges in the two native tables from engine/model.cpp."""
    return {
        offset + i
        for offset, spans in ((0, terms), (PRIOR - W, relations))
        for lo, hi in spans
        for i in range(lo, hi)
    }


# The king's count cross-products (392–397) duplicate negated material.
MATERIAL = set(range(350, 356))
PARTNERS = columns([(368, 370)], [(350, 392), (629, 632)])
PALACE = columns(
    [(200, 315), (357, 361), (370, 371)],
    [(200, 315), (497, 539), (595, 603), (617, 635)],
)
ADVANCE = columns([(357, 362)], [(588, 640)])
THREATS = columns([(372, 376)], [(399, 497), (546, 588)])
PRESSURE = PARTNERS | PALACE | ADVANCE | {371}
TACTICAL = PARTNERS | ADVANCE | THREATS
COMBINED = PRESSURE | TACTICAL | set(range(362, 368))
PROFILES = dict(
    partners=PARTNERS,
    pressure=PRESSURE,
    combined=COMBINED,
    palace=PALACE,
    tactical=TACTICAL,
)


def fit(base, roots):
    """Accumulate one joint Newton system, then solve each feature subset."""
    weights = np.array(base[W:PRIOR] + base[EXTRA:SOURCE], dtype=float)
    ids = np.array(sorted(COMBINED | MATERIAL))
    gram = np.zeros((len(ids), len(ids)))
    rhs = np.zeros(len(ids))
    square = np.zeros(len(ids))
    count, held = 0, []
    for season, m, x, b, valid in leaf_batches(roots, weights):
        game = 4096 * season + m[:, 0].astype(int)
        test = valid & (game % 8 == 0)
        held.append((game[test], m[test, 4], b[test], x[test][:, ids]))
        train = valid & ~test
        z = x[train][:, ids]
        u = np.tanh(b[train] / 550)
        gram += z.T @ (z * np.maximum(0.12, 1 - u * u)[:, None])
        rhs += z.T @ (550 * (m[train, 4] - u))
        square += (z * z).sum(0)
        count += len(z)
    gram += np.diag(0.008 * count * np.maximum(1, 4 * square / count))
    games, outcome, score, x = (np.concatenate(a) for a in zip(*held))
    for name, group in PROFILES.items():
        # Control for material imbalance in the palace fit, then discard those
        # six coefficients. All deployed models retain S70's base piece values.
        selected = group | MATERIAL if name == "palace" else group
        idx = np.searchsorted(ids, sorted(selected))
        step = np.linalg.solve(gram[np.ix_(idx, idx)], rhs[idx])
        delta = np.zeros(len(ids), dtype=int)
        delta[idx] = np.rint(np.clip(0.60 * step, -32, 32))
        delta[np.isin(ids, list(MATERIAL))] = 0
        model = base.copy()
        for j, d in zip(ids, delta):
            model[W + j if j < PRIOR - W else EXTRA + j - (PRIOR - W)] += int(d)
        scores = np.c_[score, score + x @ delta]
        loss = (np.tanh(scores / 550) - outcome[:, None]) ** 2
        diff = loss[:, 1] - loss[:, 0]
        errors = np.bincount(games, weights=diff - diff.mean())
        yield name, model, dict(
            sha=identity(model),
            train=count,
            held=len(games),
            wdl_mse=loss.mean(0).tolist(),
            cluster_se=float(np.linalg.norm(errors) / len(games)),
        )


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    base = read("models/dev595/s70.txt", S70, SIZE + 6)
    args.out.mkdir(exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.out}")
    manifest, results = {}, {}
    for name, model, stats in fit(base, archives(args.cache, manifest)):
        engine(model)
        durable(args.out / (name + ".txt"), (" ".join(map(str, model)) + "\n").encode())
        results[name] = stats
        print(name, stats, flush=True)
    durable(
        args.out / "report.json",
        encoded(dict(parent=S70, archives=manifest, models=results)),
    )


if __name__ == "__main__":
    main()

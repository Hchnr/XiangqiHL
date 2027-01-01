"""Fit S70 leaf values while accounting for differences from the played game."""

import argparse
from pathlib import Path

import numpy as np

from bench.archive import durable, encoded
from hl.layout import EXTRA, PRIOR, SIZE, SOURCE, W
from learn.model import engine, identity
from tune.pooled import archives, leaf_batches
from tune.recipes import S70, read
from tune.relations import COMBINED, MATERIAL, PALACE, PARTNERS, columns

# Extend the relation fit with both piece-square tables. Keep the king count
# cross-products out since those would duplicate the material coefficients.
PROFILES = {
    "aligned": (COMBINED | columns([(0, 350)], [(0, 350)]), "soft"),
    "aligned_play": (COMBINED - PARTNERS, "soft"),
    "aligned_end": (PALACE | columns([], [(0, 350)]), "matched"),
}


def confidence(meta):
    """How well does the game outcome describe this counterfactual PV?"""
    gap = meta[:, 5].astype(float)
    matched = meta[:, 7] == 0
    # A positive gap means that the actual move lost value on a forced,
    # equal-depth re-search. Zero also encodes a missing re-search.
    soft = np.where(gap == 0, 0.5, 1 / (1 + (np.maximum(0, gap) / 90) ** 2))
    return dict(
        reference=np.ones(len(meta)), soft=np.where(matched, 1, soft), matched=matched
    )


def step(system, group):
    gram, rhs, weight, _ = system
    # Absorb differences in material into six nuisance coefficients and
    # discard those coefficients before quantizing the deployed model.
    ids = np.array(sorted(group | MATERIAL))
    gram = gram[np.ix_(ids, ids)]
    gram += np.diag(0.008 * np.maximum(weight, 4 * np.diag(gram)))
    update = np.linalg.solve(gram, rhs[ids])
    delta = np.zeros(len(rhs), dtype=int)
    delta[ids] = np.rint(np.clip(0.60 * update, -20, 20))
    delta[list(MATERIAL)] = 0
    return delta


def metrics(games, loss):
    # Correlated leaves in a game contribute one cluster. The three columns
    # correspond to S70, the same fit without the mismatch correction, and ours.
    def cluster_se(diff):
        errors = np.bincount(games, weights=diff - diff.mean())
        return float(np.linalg.norm(errors) / len(games))

    return dict(
        held=len(games),
        wdl_mse=loss.mean(0).tolist(),
        cluster_se=cluster_se(loss[:, 2] - loss[:, 0]),
        correction_se=cluster_se(loss[:, 2] - loss[:, 1]),
    )


def fit(base, roots):
    weights = np.array(base[W:PRIOR] + base[EXTRA:SOURCE], dtype=float)
    n = len(weights)
    held = []
    systems = {}
    for season, meta, x, score, valid in leaf_batches(roots, weights):
        # The split and all scored rows are identical across the three fits.
        game = 4096 * season + meta[:, 0].astype(int)
        test = valid & (game % 8 == 0)
        held.append((game[test], meta[test], score[test], x[test]))
        train = valid & ~test
        z = x[train]
        pred = np.tanh(score[train] / 550)
        curvature = np.maximum(0.12, 1 - pred**2)
        target = 550 * (meta[train, 4] - pred)
        for name, trust in confidence(meta[train]).items():
            if name not in systems:
                systems[name] = [np.zeros((n, n)), np.zeros(n), 0.0, 0]
            # One damped Gauss-Newton step on squared WDL error.
            w = trust * curvature
            a = z * np.sqrt(w * curvature)[:, None]
            system = systems[name]
            system[0] += a.T @ a
            system[1] += z.T @ (w * target)
            system[2] += w.sum()
            system[3] += int(np.count_nonzero(trust))
    games, meta, score, x = (np.concatenate(a) for a in zip(*held))
    matched = meta[:, 7] == 0
    for name, (group, source) in PROFILES.items():
        reference = step(systems["reference"], group)
        delta = step(systems[source], group)
        model = base.copy()
        for j in np.flatnonzero(delta):
            k = W + j if j < PRIOR - W else EXTRA + j - (PRIOR - W)
            model[k] += int(delta[j])
        scores = np.c_[score, score + x @ reference, score + x @ delta]
        loss = (np.tanh(scores / 550) - meta[:, 4, None]) ** 2
        yield name, model, dict(
            sha=identity(model),
            train=systems[source][3],
            **metrics(games, loss),
            matched=metrics(games[matched], loss[matched]),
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
    report = dict(
        parent=S70,
        archives=manifest,
        columns=["S70", "uncorrected", "corrected"],
        models=results,
    )
    durable(args.out / "report.json", encoded(report))


if __name__ == "__main__":
    main()

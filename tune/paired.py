"""Fit S156 to score differences between two independently searched moves."""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import xq_native as xq

from bench.archive import digest, durable, encoded
from hl.layout import EXTRA, PRIOR, SIZE, SOURCE, W
from hl.tensors import features
from learn.model import engine, identity
from tools.confirm600 import model_bytes
from tune.pooled import archives, training_shards
from tune.recipes import S156, V15, V17, V18, read
from tune.relations import COMBINED, MATERIAL, TACTICAL, columns

PROFILES = {
    "pair_core": COMBINED | set(range(350)),
    "pair_end": COMBINED | columns([], [(0, 350)]),
    "pair_tactics": TACTICAL,
}
DEPTH = 3


def parent():
    return read("models/dev595/s156.txt", S156, SIZE + 8 + 588 + 225 + 1)


def stable_leaf(search, base, game, move):
    """Return root-side score and Red's features, restoring the real history."""
    row = leaf_terms(search, base, game, move)
    return None if row is None else row[:3]


def leaf_terms(search, base, game, move):
    """Also expose the root-relative tempo, absent from the raw features."""
    search.clear()
    result = search.run(game, nodes=16000, depth=DEPTH, force=move)
    score, pv, exact = result["lines"][0]
    if not exact or result["depth"] != DEPTH or abs(score) >= 1650:
        return None
    assert pv[0] == move
    for m in pv:
        game.push(m)
    # Captures in the PV can cross the threshold, even on the final qply.
    tempo = base[V15] if len(base) > V15 else 0
    if len(base) >= V18:
        threshold, discount = base[V17:V18]
        if threshold and game.captures()[4] <= threshold:
            tempo -= discount
    sign = -1 if len(pv) % 2 else 1
    row = None
    if (
        game.verdict()[0] == "*"
        and not game.state()[3]
        and sign * (xq.model_score(game, base) + tempo) == score
    ):
        row = (
            score,
            np.array(features(game), dtype=np.int16),
            xq.balance_indices(game),
            sign * tempo,
        )
    game.pop()
    if row is not None:
        # Re-enter quiescence with a fresh horizon. These models don't extend a
        # forced root move. Reject a leaf that only stopped due to QDepth.
        search.clear()
        again = search.run(game, nodes=16000, depth=1, force=pv[-1])
        if again["depth"] != 1 or again["lines"] != [(-sign * score, [pv[-1]], True)]:
            row = None
    for _ in pv[1:]:
        game.pop()
    return row


def extract(task):
    season, shard, openings, records = task
    base = parent()
    search = engine(base)
    balance = base[-226:-1]
    rows, differences, held = [], [], []
    assert len(openings) == len(records) == 256
    for offset, (op, r) in enumerate(zip(openings, records, strict=True)):
        ix = shard * 256 + offset
        assert r["index"] == ix and r["family"] == op["family_id"]
        game_id = 4096 * season + ix
        game = xq.Game()
        for m in op["moves"]:
            game.push(m)
        probes = {p["j"]: p for p in r["probes"]}
        assert len(probes) == len(r["probes"])
        for j, played in enumerate(r["moves"]):
            if j in probes:
                p = probes.pop(j)
                (u, a, _), (v, b, _) = p["choices"]
                assert b[0] == played and a[0] != played and u - v == p["gap"]
                if p["depth"] >= DEPTH + 2 and max(abs(u), abs(v)) < 1650:
                    left = stable_leaf(search, base, game, a[0])
                    right = stable_leaf(search, base, game, b[0])
                    if left is not None and right is not None:
                        sa, xa, (ra, ba) = left
                        sb, xb, (rb, bb) = right
                        sign = 1 if (j + len(op["moves"])) % 2 == 0 else -1
                        adj = balance[ra] - balance[ba] - balance[rb] + balance[bb]
                        rows.append((game_id, j, u, v, sa, sb, sign * adj))
                        differences.append(sign * (xa - xb))
                        if ix % 8 == 0:
                            history = op["moves"] + r["moves"][:j]
                            held.append((history, a[0], b[0]))
            game.push(played)
        assert not probes and game.fen() == r["final"]
        assert game.verdict()[:2] == (r["result"], r["reason"])
    return np.asarray(rows, dtype=int), np.asarray(differences), held


def samples(pool, roots, base):
    def tasks():
        for season, (root, openings) in enumerate(roots):
            for shard, records in training_shards(root):
                block = openings[256 * shard : 256 * (shard + 1)]
                yield season, shard, block, records

    meta, data, held = zip(*pool.imap(extract, tasks()), strict=True)
    m, x = np.concatenate(meta), np.concatenate(data)
    assert len(set(zip(m[:, 0], m[:, 1]))) == len(m)
    weights = np.asarray(base[W:PRIOR] + base[EXTRA:SOURCE])
    assert np.array_equal(x @ weights + m[:, 6], m[:, 4] - m[:, 5])
    return m, x, [item for block in held for item in block]


def fit(base, meta, diff):
    # The probe's two forced searches share a depth and root perspective.
    # Keep negative gaps, where the teacher's initial preference reversed.
    train = meta[:, 0] % 8 != 0
    a, b, left, right = meta[train, 2:6].T
    x = diff[train].astype(float)
    target = np.tanh((a - b) / 150)
    pred = np.tanh((left - right) / 150)
    slope = np.maximum(0.15, 1 - pred**2)
    weight = slope**2
    gram = x.T @ (x * weight[:, None])
    rhs = x.T @ (150 * slope * (target - pred))
    for name, group in PROFILES.items():
        ids = sorted(group | MATERIAL)
        sub = gram[np.ix_(ids, ids)]
        reg = 0.008 * np.maximum(weight.sum(), 4 * np.diag(sub))
        raw = np.linalg.solve(sub + np.diag(reg), rhs[ids])
        delta = np.rint(np.clip(0.7 * raw, -24, 24)).astype(int)
        model = base.copy()
        for j, step in zip(ids, delta, strict=True):
            # Material coefficients absorb residuals but stay frozen in play.
            if j not in MATERIAL:
                k = W + j if j < PRIOR - W else EXTRA + j - (PRIOR - W)
                model[k] += int(step)
        engine(model)
        yield name, model


def replay(task):
    models, cases = task
    players = [engine(model) for model in models]
    rows = []
    for history, a, b in cases:
        g = xq.Game()
        for m in history:
            g.push(m)
        row = []
        for search in players:
            for move in (a, b):
                search.clear()
                r = search.run(g, depth=DEPTH, force=move)
                score, pv, exact = r["lines"][0]
                assert exact and r["depth"] == DEPTH and pv[0] == move
                row.append(score)
        rows.append(row)
    return rows


def measure(games, target, scores):
    # Half credit for ties. Regret is the teacher's loss in score from
    # choosing the worse of the two moves. Equal teacher scores cost zero.
    credit = (1 + np.sign(target[:, None]) * np.sign(scores)) / 2
    loss = abs(target[:, None]) * (1 - credit)
    hard = abs(target) >= 90

    def stats(keys, values):
        clusters = len(np.unique(keys))
        if not clusters:
            return [dict(mean=None, se_diff=None) for _ in values.T]
        out = []
        for column in values.T:
            delta = column - values[:, 0]
            sums = np.bincount(keys, weights=delta - delta.mean())
            out.append(
                dict(
                    mean=float(column.mean()),
                    se_diff=(
                        float(np.linalg.norm(sums) / len(delta))
                        if clusters > 1
                        else None
                    ),
                )
            )
        return out

    return dict(
        held=len(games),
        games=len(np.unique(games)),
        hard=int(hard.sum()),
        regret=stats(games, loss),
        hard_credit=stats(games[hard], credit[hard]),
        credit=stats(games, credit),
    )


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.out}")
    native = digest(Path(xq.__file__))
    manifest = {}
    base = parent()
    models = {"S156": base}
    roots = list(archives(args.cache, manifest))
    with Pool(args.workers) as pool:
        meta, data, cases = samples(pool, roots, base)
        models.update(fit(base, meta, data))
        held = meta[meta[:, 0] % 8 == 0]
        assert len(cases) == len(held)
        # Freeze eligibility before fitting. Even a new mate score or an
        # unstable leaf must count against the same set of historical moves.
        blocks = pool.imap(
            replay,
            (
                (list(models.values()), cases[i : i + 64])
                for i in range(0, len(cases), 64)
            ),
        )
        values = np.concatenate(list(blocks))
    if digest(Path(xq.__file__)) != native:
        raise ValueError("native extension changed during fitting")
    assert np.array_equal(values[:, :2], held[:, 4:6])
    scores = values[:, ::2] - values[:, 1::2]
    report = measure(held[:, 0], held[:, 2] - held[:, 3], scores)
    report.update(
        columns=list(models),
        sha={name: identity(v) for name, v in models.items()},
        archives=manifest,
        native=native,
        train=len(meta) - len(held),
    )
    for name in PROFILES:
        durable(args.out / f"{name}.txt", model_bytes(models[name]))
    durable(args.out / "report.json", encoded(report))
    print(report)


if __name__ == "__main__":
    main()

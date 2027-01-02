"""Learn S156 evaluation corrections from its own root moves and deeper searches."""

import argparse
from hashlib import sha256
from itertools import islice
from math import sqrt
from multiprocessing import Pool
from pathlib import Path
from statistics import stdev

import numpy as np
import xq_native as xq

from bench.archive import digest, durable, encoded
from hl.layout import EXTRA, PRIOR, SOURCE, W
from learn.model import engine, identity
from tools.confirm600 import model_bytes
from tune.paired import parent, stable_leaf
from tune.pooled import archives, training_shards
from tune.recipes import S156
from tune.relations import MATERIAL, THREATS

ROOT, DEPTH, CAP = 4000, 7, 96000
PROFILES = ("root_huber", "root_clip")


def rank(record, kind):
    key = f"s156-phase-relabel-v1|{kind}|{record['family']}"
    return sha256(key.encode("ascii")).digest()


def draw(roots):
    """Use each temporal octile once per eight families within each split."""
    for root, openings in roots:
        assert len(openings) == 4096
        for shard, games in training_shards(root):
            groups = {"training": [], "validation": [], "held": []}
            for i, r in enumerate(games, 256 * shard):
                assert i == r["index"] and r["family"] == openings[i]["family_id"]
                name = ("held", "validation", "training")[min(i % 8, 2)]
                groups[name].append(r)
            assert list(map(len, groups.values())) == [192, 32, 32]
            for name, rows in groups.items():
                rows.sort(key=lambda r: rank(r, "draw"))
                for i in range(0, len(rows), 8):
                    block = sorted(rows[i : i + 8], key=lambda r: rank(r, "phase"))
                    for slot, r in enumerate(block):
                        phases = sorted(
                            j for j, tag, *_ in r["labels"] if tag == "phase"
                        )
                        moves = r["moves"]
                        choices = phases or range(len(moves)) or [0]
                        j = choices[(2 * slot + 1) * len(choices) // 16]
                        assert 0 <= j <= len(moves)
                        yield name, openings[r["index"]]["moves"] + moves[:j]


def probe(search, base, history):
    game = xq.Game()
    for move in history:
        game.push(move)
    if game.verdict()[0] != "*":
        return None
    original = game.state()
    # Preserve the actual single-PV choice even when its score is a bound.
    search.clear()
    first = search.run(game, nodes=ROOT, depth=64)["lines"][0][1][0]
    search.clear()
    result = search.run(game, nodes=ROOT, depth=64, multi=2)
    other = next(
        (
            pv[0]
            for _, pv, exact in result["lines"][:2]
            if exact and pv and pv[0] != first
        ),
        None,
    )
    if not result["depth"] or other is None:
        return None
    deep, leaves = [], []
    for move in (first, other):
        search.clear()
        result = search.run(game, nodes=CAP, depth=DEPTH, force=move)
        score, pv, exact = result["lines"][0]
        assert pv[0] == move
        if not exact or result["depth"] != DEPTH or abs(score) >= 1650:
            return None
        leaf = stable_leaf(search, base, game, move)
        assert game.state() == original
        if leaf is None:
            return None
        deep.append(score)
        leaves.append(leaf)
    (a, fa, (ra, ba)), (b, fb, (rb, bb)) = leaves
    sign = -1 if len(history) % 2 else 1
    table = base[-226:-1]
    adj = sign * (table[ra] - table[ba] - table[rb] + table[bb])
    return [*deep, a, b], sign * (fa - fb), adj


def extract(histories):
    base = parent()
    search = engine(base)
    return [row for h in histories if (row := probe(search, base, h)) is not None]


def samples(pool, histories):
    """Return exact deep and shallow score pairs and root-side feature differences."""
    it = iter(histories)
    blocks = iter(lambda: list(islice(it, 32)), [])
    meta, diffs, adjustments = [], [], []
    for rows in pool.imap(extract, blocks):
        for scores, diff, adj in rows:
            meta.append(scores)
            diffs.append(diff)
            adjustments.append(adj)
    base = parent()
    weights = np.asarray(base[W:PRIOR] + base[EXTRA:SOURCE])
    m = np.asarray(meta, dtype=int).reshape(-1, 4)
    x = np.asarray(diffs, dtype=np.int16).reshape(-1, len(weights))
    assert np.array_equal(x @ weights + adjustments, m[:, 2] - m[:, 3])
    return m, x


def fit(base, meta, x, name):
    """Correct depth-three differences without altering base piece values."""
    deep = meta[:, 0] - meta[:, 1]
    shallow = meta[:, 2] - meta[:, 3]
    if name == "root_huber":
        # One Huber IRLS step, suppressing exceptional changes in score.
        error = deep - shallow
        weights = 75 / np.maximum(75, abs(error))
        ridge = 0.016
    elif name == "root_clip":
        error = np.clip(deep, -200, 200) - np.clip(shallow, -200, 200)
        weights = np.ones(len(x))
        ridge = 0.004
    else:
        raise ValueError(name)
    ids = sorted(THREATS | MATERIAL)
    z = x[:, ids].astype(float)
    gram = z.T @ (z * weights[:, None])
    rhs = z.T @ (weights * error)
    reg = ridge * np.maximum(weights.sum(), 4 * np.diag(gram))
    step = np.linalg.solve(gram + np.diag(reg), rhs)
    v = base.copy()
    for j, value in zip(ids, np.rint(np.clip(step, -36, 36)), strict=True):
        if j not in MATERIAL:
            k = W + j if j < PRIOR - W else EXTRA + j - (PRIOR - W)
            v[k] += int(value)
    engine(v)
    return v


def _validate_block(task):
    profiles, histories = task
    players = [engine(v) for v in profiles]
    rows = []
    for history in histories:
        g = xq.Game()
        for m in history:
            g.push(m)
        moves = []
        for search in players:
            search.clear()
            r = search.run(g, nodes=ROOT, depth=64, multi=1)
            # Use the actual selected move, including partial root rankings.
            _, pv, _ = r["lines"][0]
            if not pv or not (
                0 < r["nodes"] <= ROOT and (r["nodes"] == ROOT or r["depth"] == 64)
            ):
                raise ValueError("invalid held root search")
            moves.append(pv[0])
        scores = {}
        distinct = dict.fromkeys(moves)
        if len(distinct) > 1:
            for move in distinct:
                players[0].clear()
                r = players[0].run(g, nodes=CAP, depth=DEPTH, force=move)
                score, pv, exact = r["lines"][0]
                if pv[:1] != [move] or not 0 < r["nodes"] <= CAP:
                    raise ValueError("invalid forced reference search")
                scores[move] = score if r["depth"] == DEPTH and exact else None
        rows.append((moves, scores))
    return rows


def _move_stats(rows, column):
    """W/D/L count completed changes. Unchanged and unresolved roots contribute
    zero to the full-cohort estimate and SE. Bounds cover all unresolved scores.
    """
    n, changed, gaps = len(rows), 0, []
    for moves, scores in rows:
        if moves[column] != moves[0]:
            changed += 1
            a, b = scores[moves[0]], scores[moves[column]]
            if a is not None and b is not None:
                gaps.append(b - a)
    missing = changed - len(gaps)
    delta = [max(-200, min(200, x)) for x in gaps] + [0] * (n - len(gaps))
    total = sum(delta)
    up, down = sum(x >= 90 for x in gaps), sum(x <= -90 for x in gaps)
    return dict(
        changed=changed,
        incomplete=missing,
        w=sum(x > 0 for x in gaps),
        d=gaps.count(0),
        l=sum(x < 0 for x in gaps),
        gain90=up,
        loss90=down,
        net90=up - down,
        mean=total / n,
        se=stdev(delta) / sqrt(n) if n > 1 else None,
        worst_mean=(total - 200 * missing) / n,
        best_mean=(total + 200 * missing) / n,
    )


def evaluate(pool, models, histories):
    """Score fixed models on all held roots. No training filters apply."""
    if next(iter(models), None) != "S156" or identity(models["S156"]) != S156:
        raise ValueError("first model must be frozen S156")
    if not histories:
        raise ValueError("empty held group")
    profiles = list(models.values())
    jobs = ((profiles, histories[i : i + 8]) for i in range(0, len(histories), 8))
    rows = [row for block in pool.imap(_validate_block, jobs) for row in block]
    if len(rows) != len(histories):
        raise ValueError("incomplete held group")
    return dict(
        n=len(rows),
        root_nodes=ROOT,
        depth=DEPTH,
        cap=CAP,
        reference_moves=sum(len(s) for _, s in rows),
        incomplete_moves=sum(v is None for _, s in rows for v in s.values()),
        models={name: _move_stats(rows, i) for i, name in enumerate(models)},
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
    groups = {"training": [], "validation": [], "held": []}
    for split, history in draw(archives(args.cache, manifest)):
        groups[split].append(history)
    assert [len(rows) for rows in groups.values()] == [12288, 2048, 2048]
    base = parent()
    models = {"S156": base}
    with Pool(args.workers) as pool:
        # Once the recipe is frozen, include validation in the final fit.
        meta, x = samples(pool, groups["training"] + groups["validation"])
        for name in PROFILES:
            models[name] = fit(base, meta, x, name)
        report = evaluate(pool, models, groups["held"])
    if digest(Path(xq.__file__)) != native:
        raise ValueError("native extension changed during fitting")
    report.update(
        train=len(meta),
        sha={name: identity(v) for name, v in models.items()},
        archives=manifest,
        native=native,
    )
    for name in PROFILES:
        durable(args.out / f"{name}.txt", model_bytes(models[name]))
    durable(args.out / "report.json", encoded(report))
    print(report)


if __name__ == "__main__":
    main()

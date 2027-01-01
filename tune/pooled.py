"""Fit R595 challengers using HL300–600 self-play. Run from the repository root."""

import argparse
import gzip
import json
from array import array
from functools import lru_cache
from pathlib import Path

import numpy as np
import xq_native as xq
from arena.referee import SQUARE, State, decode
from bench.archive import digest, durable, encoded
from hl.layout import DIRECTION, EXTRA, PRIOR, SIZE, SOURCE, V4, W
from learn.model import O, engine, identity

from tune.recipes import PARENT

SEASONS = (300, 400, 500, 600)


def read(path):
    return json.loads(path.read_bytes())


def archives(cache, manifest):
    families = set()
    for season in SEASONS:
        root = cache / f"hl{season}"
        config = root / "series/config.json"
        frozen = read(config)["inputs"]
        manifest[root.name] = digest(config)
        # The original absolute archive path may have changed.
        for name in (
            "pools.json",
            "checked-0.json",
            "checked-1.json",
            "tensors/manifest.json",
        ):
            expected = [
                v for k, v in frozen.items() if k.endswith(f"/{root.name}/{name}")
            ]
            if expected != [digest(root / name)]:
                raise ValueError(f"{root.name}/{name} differs from frozen inputs")
        train = read(root / "pools.json")["train"]
        if len(train) != 4096:
            raise ValueError(f"bad self-play coverage in {root}")
        for opening in train:
            family = opening["family_id"]
            if family in families:
                raise ValueError(f"duplicate training family {family}")
            families.add(family)
        yield root, train


def leaf_batches(roots, weights):
    """Verify each leaf shard once and expose the common R595 sample filter."""
    for season, (root, _) in enumerate(roots):
        folder = root / "tensors"
        shards = read(folder / "manifest.json")
        assert set(shards) == {f"rows{i:02}.npz" for i in range(16)}
        for i, (name, sha) in enumerate(sorted(shards.items())):
            assert digest(folder / name) == sha
            with np.load(folder / name) as data:
                m, x = data["meta"], data["leaf"].astype(float)
            assert m.shape == (len(x), 11) and np.all(m[:, 0] // 256 == i)
            b = x @ weights
            valid = (abs(b) < 1650) & np.any(x != 0, axis=1)
            yield season, m, x, b, valid


def fit_leaf(base, roots):
    """One regularized Newton update using red-centric outcomes at the PV leaves."""
    weights = np.array(base[W:PRIOR] + base[EXTRA:SOURCE], dtype=float)
    gram = np.zeros((weights.size, weights.size))
    rhs = np.zeros_like(weights)
    square = np.zeros_like(weights)
    held = []
    count = 0
    for _, m, x, b, valid in leaf_batches(roots, weights):
        test = valid & (m[:, 0] % 8 == 0)
        held.append((x[test], b[test], m[test, 4]))
        train = valid & ~test
        x, b, y = x[train], b[train], m[train, 4]
        count += len(x)
        u = np.tanh(b / 550)
        curvature = np.maximum(0.18, 1 - u * u)
        gram += x.T @ (x * curvature[:, None])
        square += (x * x).sum(0)
        rhs += x.T @ (550 * (y - u))
    reg = np.maximum(1, 64 * square / count) * count / 400
    update = np.linalg.solve(gram + np.diag(reg), rhs)
    i = np.arange(weights.size)
    cap = np.select([i < 357, i < 377, i < 727], [38, 12, 32], default=16)
    delta = np.rint(np.clip(update * 0.65, -cap, cap)).astype(int)
    candidate = base.copy()
    for j, change in enumerate(delta):
        candidate[W + j if j < PRIOR - W else EXTRA + j - (PRIOR - W)] += int(change)
    losses = np.concatenate(
        [
            (np.tanh(np.stack((b, b + x @ delta), axis=1) / 550) - y[:, None]) ** 2
            for x, b, y in held
        ]
    )
    return candidate, dict(
        train=count, held=len(losses), wdl_mse=losses.mean(0).tolist()
    )


@lru_cache(None)
def features(piece, move):
    src, dst = decode(move)
    return (
        xq.bin(piece, dst),
        V4 - PRIOR + xq.bin(piece, src),
        DIRECTION - SOURCE + V4 - PRIOR + xq.direction(piece, move),
    )


def training_shards(root):
    """Read the sixteen frozen game shards in their original index order."""
    shards = {}
    for part in range(2):
        files = read(root / f"checked-{part}.json")["inputs"]
        assert set(files) == {f"train-{i:02}.gz" for i in range(part, 16, 2)}
        shards.update(files)
    for i, (name, sha) in enumerate(sorted(shards.items())):
        assert digest(root / name) == sha
        games = json.loads(gzip.decompress((root / name).read_bytes()))
        assert len(games) == 256
        yield i, games


def quiet_choices(roots):
    """Each row contains the teacher move first, then all other legal quiets."""
    choices, meta = array("H"), []
    for root, openings in roots:
        for i, games in training_shards(root):
            for ix, record in enumerate(games, i * 256):
                assert (
                    ix == record["index"]
                    and openings[ix]["family_id"] == record["family"]
                )
                game = xq.Game()
                for move in openings[ix]["moves"]:
                    game.push(move)
                board = list(State.parse(game.fen()).board)
                labels = {
                    j: lines[0][1][0]
                    for j, _, _, depth, lines in record["labels"]
                    if depth and lines[0][2] and abs(lines[0][0]) < 1800
                }
                for j, move in enumerate(record["moves"]):
                    best = labels.get(j)
                    if best and not board[SQUARE[best[2:]]] and not game.state()[3]:
                        quiet = [m for m in game.legal() if not board[SQUARE[m[2:]]]]
                        if len(quiet) > 1:
                            quiet.remove(best)
                            quiet.insert(0, best)
                            fast = record["trace"][j][1]
                            other = (
                                quiet.index(fast)
                                if fast in quiet and fast != best
                                else -1
                            )
                            meta.append((ix, len(quiet), other))
                            for mv in quiet:
                                choices.extend(features(board[SQUARE[mv[:2]]], mv))
                    src, dst = decode(move)
                    board[dst], board[src] = board[src], ""
                    game.push(move)
                assert game.fen() == record["final"]
    return np.asarray(meta), np.frombuffer(choices, dtype=np.uint16).reshape(-1, 3)


def subset(meta, choices, mask):
    _, counts, rival = meta[mask].T
    start = np.cumsum(counts) - counts
    return counts, start, rival, choices[np.repeat(mask, meta[:, 1])].astype(np.int32)


def rank_metrics(scores, counts, start, rival):
    """Ties contribute their expected credit under a uniform tie break."""
    best = np.repeat(scores[start], counts)
    better = np.add.reduceat((scores > best).astype(int), start)
    tied = np.add.reduceat((scores == best).astype(int), start)
    disagree = rival >= 0
    target = start[disagree]
    wins = 0.5 + 0.5 * np.sign(scores[target] - scores[target + rival[disagree]])
    return dict(
        top5=float(np.clip((5 - better) / tied, 0, 1).mean()),
        disagreements=len(wins),
        vs_fast=float(wins.mean()),
    )


def fit_order(base, meta, choices, contrast):
    """Fit a softmax over quiet moves, optionally ranking against shallow misses."""
    train = meta[:, 0] % 8 != 0
    counts, start, rival, x = subset(meta, choices, train)
    coeff = np.zeros(V4 - PRIOR + SIZE - SOURCE)
    target = np.bincount(x[start].ravel(), minlength=coeff.size)
    miss = rival >= 0
    teacher, fast = x[start[miss]], x[start[miss] + rival[miss]]
    reg, iterations, scale = (40, 24, 240) if contrast else (16, 18, 180)

    def hist(ids, w):
        return np.bincount(ids.ravel(), weights=np.repeat(w, 3), minlength=coeff.size)

    for _ in range(iterations):
        s = np.exp(coeff[x].sum(1))
        p = s / np.repeat(np.add.reduceat(s, start), counts)
        g = target - hist(x, p) - reg * coeff
        h = hist(x, p * (1 - p)) + reg
        if contrast:
            z = 1 / (1 + np.exp((coeff[teacher] - coeff[fast]).sum(1)))
            g += 12 * (hist(teacher, z) - hist(fast, z))
            h += 12 * (hist(teacher, z * (1 - z)) + hist(fast, z * (1 - z)))
        coeff += 0.4 * g / h
    prior = np.rint(coeff * scale).clip(-1400, 1400).astype(int)
    candidate = base.copy()
    candidate[O["policy"]] = 1
    candidate[PRIOR:V4] = prior[: V4 - PRIOR].tolist()
    candidate[SOURCE:] = prior[V4 - PRIOR :].tolist()
    counts, start, rival, x = subset(meta, choices, ~train)
    metrics = rank_metrics(prior[x].sum(1), counts, start, rival)
    return candidate, dict(train=int(train.sum()), held=len(counts), **metrics)


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    base = list(map(int, Path("models/hl600/selected.txt").read_text().split()))
    if identity(base) != PARENT:
        raise ValueError("unexpected R595 parent")
    args.out.mkdir()
    manifest, results = {}, {}
    roots = list(archives(args.cache, manifest))

    def save(name, model, stats):
        engine(model)
        durable(args.out / (name + ".txt"), (" ".join(map(str, model)) + "\n").encode())
        results[name] = dict(sha=identity(model), **stats)
        print(name, results[name], flush=True)

    save("leaf", *fit_leaf(base, roots))
    meta, choices = quiet_choices(roots)
    for mode in ("order", "contrast"):
        save(mode, *fit_order(base, meta, choices, mode == "contrast"))
    durable(
        args.out / "report.json",
        encoded(dict(parent=PARENT, archives=manifest, models=results)),
    )


if __name__ == "__main__":
    main()

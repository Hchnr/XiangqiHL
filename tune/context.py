"""Fit quiet move ordering using geometric safety and direct threats."""

import argparse
from array import array
from pathlib import Path

import numpy as np
import xq_native as xq

from arena.referee import SQUARE, State, decode
from bench.archive import durable, encoded
from hl.layout import PRIOR, SIZE, SOURCE, V4
from learn.model import engine, identity
from tools.confirm600 import model_bytes
from tune.pooled import archives, features, rank_metrics, training_shards
from tune.recipes import S70, read

STATIC = V4 - PRIOR + SIZE - SOURCE
SAFETY = 196
CONTEXT = 588


def group(game, board, lines, fast):
    """Return teacher first. Keep the runner-up only for an exact quiet pair."""
    score, pv, exact = lines[0]
    if not exact or abs(score) >= 1800 or board[SQUARE[pv[0][2:]]] or game.state()[3]:
        return
    quiet = xq.quiet_context(game)
    if len(quiet) < 2:
        return
    moves = list(quiet)
    moves.remove(pv[0])
    moves.insert(0, pv[0])
    rival = moves.index(fast) if fast in quiet and fast != pv[0] else -1
    second, gap = -1, 0
    if len(lines) > 1:
        other, reply, valid = lines[1]
        if valid and abs(other) < 1800 and reply[0] in quiet:
            second = moves.index(reply[0])
            gap = score - other
            if second == 0 or gap < 0:
                raise ValueError("unexpected teacher ranking")
    choices = []
    for move in moves:
        src, _ = decode(move)
        choices.extend(features(board[src], move))
        choices.extend(STATIC + k for k in quiet[move])
    return (len(moves), rival, second, gap), choices


def samples(roots):
    if xq.CONTEXT_BINS != CONTEXT:
        raise ValueError("wrong native context layout")
    choices, meta = array("H"), []
    for root, openings in roots:
        for i, games in training_shards(root):
            for ix, record in enumerate(games, i * 256):
                assert ix == record["index"]
                assert openings[ix]["family_id"] == record["family"]
                game = xq.Game()
                for m in openings[ix]["moves"]:
                    game.push(m)
                board = list(State.parse(game.fen()).board)
                labels = {j: lines for j, _, _, d, lines in record["labels"] if d}
                for j, move in enumerate(record["moves"]):
                    if j in labels:
                        row = group(game, board, labels[j], record["trace"][j][1])
                        if row:
                            fields, x = row
                            meta.append((ix, *fields))
                            choices.extend(x)
                    src, dst = decode(move)
                    board[dst], board[src] = board[src], ""
                    game.push(move)
                assert game.fen() == record["final"]
            if i % 4 == 3:
                print(root.name, i + 1, "shards,", len(meta), "positions", flush=True)
    return np.asarray(meta), np.frombuffer(choices, dtype=np.uint16).reshape(-1, 7)


def target_counts(meta, x, soft):
    """Most mass goes to the winner. Share close, exact calls with second."""
    n, second, gap = meta[:, 1], meta[:, 3], meta[:, 4]
    start = np.cumsum(n) - n
    mass = np.zeros(n.sum())
    mass[start] = 1
    if soft:
        valid = second >= 1
        fraction = 1 / (1 + np.exp(gap[valid] / 45))
        mass[start[valid]] -= fraction
        mass[start[valid] + second[valid]] = fraction
    return sum(np.bincount(col, mass, minlength=STATIC + CONTEXT) for col in x)


def fit(meta, choices, soft):
    """Regularized softmax. One group contains all quiet options at that ply."""
    train = meta[:, 0] % 8 != 0
    x = choices[np.repeat(train, meta[:, 1])]
    x = np.ascontiguousarray(x.T, dtype=np.intp)
    n = meta[train, 1]
    start = np.cumsum(n) - n
    target = target_counts(meta[train], x, soft)
    weights = np.zeros(STATIC + CONTEXT)
    reg = 16
    for _ in range(32):
        raw = sum(weights[col] for col in x)
        raw -= np.repeat(np.maximum.reduceat(raw, start), n)
        p = np.exp(raw)
        p /= np.repeat(np.add.reduceat(p, start), n)
        g = target - reg * weights
        h = np.full_like(weights, reg)
        var = p * (1 - p)
        for col in x:
            g -= np.bincount(col, p, minlength=weights.size)
            h += np.bincount(col, var, minlength=weights.size)
        weights += 0.20 * g / h
    return np.rint(180 * weights).clip(-1400, 1400).astype(int)


def packed(base, weights):
    """Replace the existing quiet prior and append only the new context terms."""
    if len(base) != SIZE + 6 or len(weights) != STATIC + CONTEXT:
        raise ValueError("wrong model layout")
    v = base.copy()
    v[PRIOR:V4] = weights[: V4 - PRIOR].tolist()
    v[SOURCE:SIZE] = weights[V4 - PRIOR : STATIC].tolist()
    return v + [0, 0] + weights[STATIC:].tolist()


def measure(meta, choices, weights):
    held = meta[:, 0] % 8 == 0
    n, rival = meta[held, 1], meta[held, 2]
    start = np.cumsum(n) - n
    x = choices[np.repeat(held, meta[:, 1])]
    return rank_metrics(weights[x].sum(1), n, start, rival)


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
    base = read("models/dev595/s70.txt", S70, SIZE + 6)
    inputs = {}
    meta, choices = samples(archives(args.cache, inputs))
    train = meta[:, 0] % 8 != 0
    paired = meta[:, 3] >= 1
    counts = dict(
        train=int(train.sum()),
        held=int((~train).sum()),
        train_pairs=int((train & paired).sum()),
        held_pairs=int((~train & paired).sum()),
    )
    old = np.array(base[PRIOR:V4] + base[SOURCE:SIZE] + [0] * CONTEXT)
    stats = {"s70": measure(meta, choices, old)}
    for name in ("hard", "soft"):
        weights = fit(meta, choices, name == "soft")
        model = packed(base, weights)
        engine(model)
        durable(args.out / f"{name}.txt", model_bytes(model))
        stats[name] = dict(sha=identity(model), **measure(meta, choices, weights))
        print(name, stats[name], flush=True)
        for label, block in (
            ("safety", slice(STATIC + SAFETY, None)),
            ("contacts", slice(STATIC, STATIC + SAFETY)),
        ):
            subset = weights.copy()
            subset[block] = 0
            stats[f"{name}_{label}"] = measure(meta, choices, subset)
    durable(
        args.out / "report.json",
        encoded(dict(parent=S70, archives=inputs, samples=counts, models=stats)),
    )


if __name__ == "__main__":
    main()

"""Frozen independent opening sampler. No engine scores or external labels."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from xq_native import Game

from arena.referee import State, decode

SEED = 2026123003
POOLS = {"train": 2000, "dev": 128, "sealed": 1024, "human": 256}
PIECES = dict(r=9, n=4, b=2, a=2, c=4, p=1, k=0)


def canonical(fen):
    layout, turn = fen.split()[:2]
    rows = layout.split("/")
    # Red-to-move convention quotients rotation + colour swap.
    if turn == "b":
        rows = [r[::-1].swapcase() for r in reversed(rows)]
    return min("/".join(rows), "/".join(r[::-1] for r in rows))


def keys(moves):
    g = Game()
    for i, m in enumerate(moves, 1):
        g.push(m)
        if i >= 8:
            yield canonical(g.fen())


def loose(g):
    """Reject material hanging to an immediate capture without compensation."""
    b = State.parse(g.fen()).board
    for m in g.legal():
        a, t = decode(m)
        if not b[t]:
            continue
        if PIECES[b[t].lower()] > PIECES[b[a].lower()]:
            return True
        g.push(m)
        can = any(r[2:] == m[2:] for r in g.legal())
        g.pop()
        if not can:
            return True
    return False


def sample(seed):
    rng = random.Random(seed)
    g = Game()
    used = set()
    moves = []
    # Generate quiet, balanced developments; no fixed book or B0 evaluation.
    for ply in range(rng.randint(8, 16)):
        s = State.parse(g.fen())
        options = []
        for m in g.legal():
            a, t = decode(m)
            p = s.board[a].lower()
            if s.board[t] or p == "k" or g.state()[1][a] in used:
                continue
            if p == "c" and not 1 <= t // 9 <= 8:
                continue
            weight = {"r": 3, "n": 8, "c": 2, "p": 5, "b": 4, "a": 2}[p]
            options.append((rng.random() ** (1 / weight), m))
        for _, m in sorted(options, reverse=True):
            g.push(m)
            if not g.state()[3] and g.verdict()[0] == "*" and not loose(g):
                used.add(g.state()[1][decode(m)[1]])
                moves.append(m)
                break
            g.pop()
        else:
            return None
    return moves


def generate(folder):
    folder.mkdir()
    seen = set()
    counts = Counter()
    pools = [p for p, n in POOLS.items() for _ in range(n)]
    rng = random.Random(SEED)
    rng.shuffle(pools)
    files = {p: (folder / (p + ".jsonl")).open("x") for p in POOLS}
    for i in range(50000):
        moves = sample(SEED + i)
        if not moves:
            counts["filter"] += 1
            continue
        states = set(keys(moves))
        if seen & states:
            counts["duplicate"] += 1
            continue
        seen.update(states)
        family = hashlib.sha256(next(keys(moves)).encode()).hexdigest()[:24]
        split = pools.pop()
        item = dict(
            family_id=family,
            origin="quiet-v1",
            split=split,
            moves=moves,
            seed=SEED + i,
            category=State.parse(Game().fen()).board[decode(moves[0])[0]],
        )
        print(json.dumps(item), file=files[split])
        counts[split] += 1
        if not pools:
            break
    for f in files.values():
        f.close()
    if pools:
        raise RuntimeError("insufficient supply")
    print(dict(counts), len(seen))
    (folder / "stats.json").write_text(json.dumps(dict(counts, unique_keys=len(seen))))


def verify(folder):
    seen = set()
    for p, n in POOLS.items():
        lines = (folder / (p + ".jsonl")).read_text().splitlines()
        assert len(lines) == n
        for line in lines:
            row = json.loads(line)
            moves = row["moves"]
            assert row["split"] == p and 8 <= len(moves) <= 16
            k = list(keys(moves))
            assert (
                not seen.intersection(k)
                and row["family_id"] == hashlib.sha256(k[0].encode()).hexdigest()[:24]
            )
            seen.update(k)
    print("verified families", sum(POOLS.values()), "canonical positions", len(seen))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not args.check:
        generate(args.folder)
    verify(args.folder)

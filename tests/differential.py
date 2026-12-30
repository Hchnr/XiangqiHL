"""Reproducible random legal paths, full-state checks and reverse replay."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pyffish
from xq_native import Game

from arena.referee import ONGOING, START, Referee
from tests.vectors import from_ff, to_ff


def require(ok, **details):
    if not ok:
        raise AssertionError(details)


def compare(engine, ref):
    state = ref.state
    expected = (
        state.fen(),
        list(state.ids),
        [state.board.index("K"), state.board.index("k")],
        state.check,
        list(state.checks),
        state.skip,
    )
    actual = engine.state()
    require(actual == expected, expected=expected, actual=actual)
    return actual


def run(n=10000, seed=20261230, save=None):
    require(pyffish.version() == (0, 0, 91), version=pyffish.version())
    require(pyffish.start_fen("xiangqi") == START, fen=START)
    rng = random.Random(seed)
    seen = set()
    traces = []
    digest = hashlib.sha256()
    metrics = Counter()
    while len(seen) < n:
        g = Game()
        ref = Referee()
        ffpath = []
        snapshots = []
        try:
            while True:
                state = compare(g, ref)
                ours = g.legal()
                slow = ref.legal()
                external = pyffish.legal_moves("xiangqi", START, ffpath)
                ff = [from_ff(m) for m in external]
                require(
                    sorted(ours) == sorted(slow) == sorted(ff)
                    and len(set(ours)) == len(ours),
                    native=ours,
                    referee=slow,
                    external=ff,
                )
                placement = tuple(g.fen().split()[:2])
                require(
                    placement
                    == tuple(pyffish.get_fen("xiangqi", START, ffpath).split()[:2]),
                    board=placement,
                )
                outcome = g.verdict()
                require(
                    outcome == ref.verdict(slow), native=outcome, slow=ref.verdict(slow)
                )
                if outcome != ONGOING or len(ffpath) >= 320 or len(seen) == n:
                    break
                if placement not in seen:
                    seen.add(placement)
                    digest.update(
                        (g.fen() + " " + " ".join(sorted(ours)) + "\n").encode()
                    )
                    count = g.verify_undo()
                    require(count == len(ours), branches=count)
                    metrics["branch_undo"] += count
                    metrics["red" if ref.state.red else "black"] += 1
                    metrics["in_check"] += int(ref.state.check)
                move = rng.choice(sorted(ours))
                snapshots.append((state, move, ref.state))
                ffpath.append(to_ff(move))
                g.push(move)
                ref.push(move)
            traces.append(
                {"moves": list(ref.moves), "end": g.fen(), "verdict": outcome}
            )
            for state, move, old in reversed(snapshots):
                require(g.pop() == ref.pop() == move, move=move)
                require(compare(g, ref) == state and ref.state == old, move=move)
                metrics["path_undo"] += 1
            require(not ref.moves and g.fen() == START, restored=g.fen())
        except Exception as exc:
            raise AssertionError(
                {"seed": seed, "game": len(traces), "fen": g.fen(), "prefix": ref.moves}
            ) from exc
    if save:
        Path(save).write_text(json.dumps(traces, separators=(",", ":")) + "\n")
    return dict(
        seed=seed,
        unique=len(seen),
        games=len(traces),
        sha256=digest.hexdigest(),
        **metrics,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--save")
    args = parser.parse_args()
    if args.positions < 1:
        parser.error("positive sample size required")
    print(json.dumps(run(args.positions, args.seed, args.save), sort_keys=True))

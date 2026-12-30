"""Independent legal-move oracle for the optional target-centric exchange scanner."""

import argparse
import json
from pathlib import Path
from hashlib import sha256

import xq_native as xq

from arena.referee import State, can_capture, decode, relocate

COST = dict(r=900, n=400, c=450, p=100, a=200, b=200, k=10000)


def reply(board, square, remaining):
    if not remaining:
        return 0
    # Exchange ordering depends only on the placement, never on repetition.
    value = COST[board[square].lower()]
    if value == 10000:
        return 0
    candidates = [src for src in range(90) if can_capture(board, src, square)]
    if not candidates:
        return 0
    src = min(candidates, key=lambda i: (COST[board[i].lower()], i))
    return max(
        0, value - reply(relocate(board, src, square, ""), square, remaining - 1)
    )


def check(paths):
    count = total = 0
    acc = sha256()
    seen = set()
    for row in json.loads(paths.read_bytes()):
        g = xq.Game()
        for step in row["moves"]:
            if g.verdict()[0] != "*":
                break
            s = State.parse(g.fen())
            if (s.board, s.red) not in seen:
                seen.add((s.board, s.red))
                count += 1
                for m in g.legal():
                    v = xq.exchange(g, m)
                    src, dst = decode(m)
                    piece = s.board[dst]
                    expected = (COST[piece.lower()] if piece else 0) - reply(
                        relocate(s.board, src, dst, ""), dst, 5
                    )
                    if v != expected:
                        raise ValueError((s.fen(), m, v, expected))
                    acc.update(f"{m}={v},".encode())
                    total += 1
            g.push(step)
    return dict(positions=count, moves=total, sha=acc.hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path)
    print(json.dumps(check(p.parse_args().paths)))

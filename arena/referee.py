"""Slow reference referee for the 2023-11-22 computer rules.

No engine bindings. This deliberately uses centre-to-centre geometry and
immutable game snapshots, independently of the C++ ray generator.
"""

import re
from dataclasses import dataclass
from functools import lru_cache

START = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"
RULES = "computer-20231122"
NAMES = tuple(f"{chr(97 + s % 9)}{s // 9}" for s in range(90))
SQUARE = {s: i for i, s in enumerate(NAMES)}
ONGOING = ("*", "ongoing", -1, "", "")


def decode(move):
    if (
        not isinstance(move, str)
        or len(move) != 4
        or move[:2] not in SQUARE
        or move[2:] not in SQUARE
    ):
        raise ValueError(f"invalid UCI move {move!r}")
    return SQUARE[move[:2]], SQUARE[move[2:]]


def home(red, square):
    return (square < 45) == red


def palace(red, square):
    return 3 <= square % 9 <= 5 and (square < 27 if red else square >= 63)


@lru_cache(None)
def geometry(piece, src):
    """For each possible destination precompute the intervening squares."""
    red = piece.isupper()
    kind = piece.lower()
    x, y = src % 9, src // 9
    paths = {}
    for dst in range(90):
        if dst == src:
            continue
        dx, dy = dst % 9 - x, dst // 9 - y
        a, b = abs(dx), abs(dy)
        if kind in "rc" and a * b == 0:
            step = (dst - src) // (a + b)
            paths[dst] = tuple(range(src + step, dst, step))
        if kind == "p" and (
            (dx == 0 and dy == (1 if red else -1))
            or (a == 1 and b == 0 and not home(red, src))
        ):
            paths[dst] = ()
        if kind == "n" and a * b == 2:
            paths[dst] = (src + (dx // 2 if a == 2 else 9 * (dy // 2)),)
        if kind == "b" and a == b == 2 and home(red, dst):
            paths[dst] = ((src + dst) // 2,)
        if kind == "a" and a == b == 1 and palace(red, dst):
            paths[dst] = ()
        if kind == "k" and a + b == 1 and palace(red, dst):
            paths[dst] = ()
    return paths


def reachable(board, src, dst):
    p = board[src]
    through = geometry(p, src).get(dst)
    if through is None:
        return False
    screens = int(p in "cC" and bool(board[dst]))
    return sum(bool(board[i]) for i in through) == screens


def relocate(items, src, dst, empty):
    new = list(items)
    new[dst] = new[src]
    new[src] = empty
    return tuple(new)


def checked(board, red):
    k = board.index("K" if red else "k")
    other = board.index("k" if red else "K")
    if k % 9 == other % 9 and not any(board[min(k, other) + 9 : max(k, other) : 9]):
        return True
    return any(
        p and p.isupper() != red and reachable(board, i, k) for i, p in enumerate(board)
    )


def can_capture(board, src, dst):
    return (
        bool(board[src])
        and bool(board[dst])
        and board[src].isupper() != board[dst].isupper()
        and board[dst] not in "kK"
        and reachable(board, src, dst)
        and not checked(relocate(board, src, dst, ""), board[src].isupper())
    )


def legal(board, red):
    for src, p in enumerate(board):
        if not p or p.isupper() != red:
            continue
        for dst, path in geometry(p, src).items():
            q = board[dst]
            if q and (q.isupper() == red or q in "kK"):
                continue
            if sum(bool(board[i]) for i in path) != int(p in "cC" and bool(q)):
                continue
            if not checked(relocate(board, src, dst, ""), red):
                yield NAMES[src] + NAMES[dst]


@dataclass(frozen=True)
class State:
    board: tuple
    ids: tuple
    red: bool
    clock: int
    number: int
    check: bool
    checks: tuple = (0, 0)
    skip: bool = False

    @classmethod
    def parse(cls, fen):
        parts = fen.split()
        if len(parts) == 2:
            parts += ["-", "-", "0", "1"]
        if len(parts) != 6 or parts[1] not in ("w", "b") or parts[2:4] != ["-", "-"]:
            raise ValueError("invalid FEN fields")
        clock, number = map(int, parts[4:])
        if not (0 <= clock <= 120 and 1 <= number <= 100000000):
            raise ValueError("invalid FEN counters")
        ranks = parts[0].split("/")
        if len(ranks) != 10:
            raise ValueError("expected ten ranks")
        cells = []
        for rank in reversed(ranks):
            if not re.fullmatch(r"[1-9rkacbnpRKACBNP]+", rank):
                raise ValueError("unknown piece")
            row = [v for p in rank for v in ([""] * int(p) if p.isdigit() else [p])]
            if len(row) != 9:
                raise ValueError("expected nine files")
            cells += row
        board = tuple(cells)
        red = parts[1] == "w"
        for k in "Kk":
            if board.count(k) != 1 or not palace(k == "K", board.index(k)):
                raise ValueError("invalid general")
        pawn_files = set()
        for i, p in enumerate(board):
            if not p:
                continue
            if board.count(p) > (5 if p.lower() == "p" else 2):
                raise ValueError("too many pieces")
            x, y = i % 9, i // 9 if p.isupper() else 9 - i // 9
            if p.lower() == "a" and (x, y) not in {
                (3, 0),
                (5, 0),
                (4, 1),
                (3, 2),
                (5, 2),
            }:
                raise ValueError("invalid guard")
            if p.lower() == "b" and (x, y) not in {
                (2, 0),
                (6, 0),
                (0, 2),
                (4, 2),
                (8, 2),
                (2, 4),
                (6, 4),
            }:
                raise ValueError("invalid elephant")
            if p.lower() == "p" and y < 5:
                if y < 3 or x % 2 or (p, x) in pawn_files:
                    raise ValueError("invalid soldier")
                pawn_files.add((p, x))
        if checked(board, not red):
            raise ValueError("nonmoving general in check")
        return cls(
            board,
            tuple(i + 1 if p else 0 for i, p in enumerate(board)),
            red,
            clock,
            number,
            checked(board, red),
        )

    def fen(self):
        ranks = []
        for r in range(9, -1, -1):
            line = "".join(p or "." for p in self.board[9 * r : 9 * r + 9])
            ranks.append(re.sub(r"\.+", lambda m: str(len(m[0])), line))
        return f"{'/'.join(ranks)} {'w' if self.red else 'b'} - - {self.clock} {self.number}"

    def play(self, move):
        src, dst = decode(move)
        board = relocate(self.board, src, dst, "")
        check = checked(board, not self.red)
        if self.board[dst]:
            clock, counts, skip = 0, (0, 0), False
        else:
            counts = list(self.checks)
            counts[int(not self.red)] += int(check)
            skip = check and counts[int(not self.red)] > 10
            clock = self.clock + int(not (skip or self.skip))
        return State(
            board,
            relocate(self.ids, src, dst, 0),
            not self.red,
            clock,
            self.number + int(not self.red),
            check,
            tuple(counts),
            skip,
        )

    def chased(self, red):
        b = self.board
        for target, v in enumerate(b):
            if not v or v.isupper() == red or v in "Kk":
                continue
            if v.lower() == "p" and home(not red, target):
                continue
            for src, p in enumerate(b):
                if (
                    not p
                    or p.isupper() != red
                    or p in "kKpP"
                    or not can_capture(b, src, target)
                ):
                    continue
                if p.lower() == v.lower() and can_capture(b, target, src):
                    continue
                protected_exception = (
                    p.lower() in "nc"
                    and v.lower() == "r"
                    or p.lower() in "ab"
                    and v.lower() in "ncr"
                )
                after = relocate(b, src, target, "")
                if protected_exception or not any(
                    can_capture(after, i, target) for i in range(90)
                ):
                    yield self.ids[target]
                    break


def classify(interval, red):
    own = interval[1:]  # the first position is before the first move
    if any(s.check for s in own):
        return 2 if all(s.check for s in own if s.red != red) else 0
    caught = None
    still_attacked = set()
    for state in interval:
        ids = set(state.chased(red))
        if state.red == red:
            still_attacked.update(ids)  # targets still under attack did not escape
        else:
            caught = ids if caught is None else caught & ids
    return int(bool(caught - still_attacked))


class Referee:
    def __init__(self, fen=START):
        self.history = [State.parse(fen)]
        self.moves = []

    @property
    def state(self):
        return self.history[-1]

    def legal(self):
        return list(legal(self.state.board, self.state.red))

    def push(self, move):
        choices = self.legal()
        if self.verdict(choices) != ONGOING:
            raise ValueError("game already ended")
        if move not in choices:
            raise ValueError(f"illegal move {move!r}")
        self.history.append(self.state.play(move))
        self.moves.append(move)

    def pop(self):
        if not self.moves:
            raise IndexError("empty game")
        self.history.pop()
        return self.moves.pop()

    def verdict(self, choices=None):
        s = self.state
        if not (self.legal() if choices is None else choices):
            return (
                "0-1" if s.red else "1-0",
                "checkmate" if s.check else "stalemate",
                -1,
                "",
                "",
            )
        if not any(p and p in "rcnpRCNP" for p in s.board):
            return ("1/2-1/2", "insufficient", -1, "", "")
        indices = [
            i
            for i, h in enumerate(self.history)
            if h.red == s.red and h.board == s.board
        ]
        if len(indices) >= 3:
            start = indices[0]
            red, black = (
                classify(self.history[start:], side) for side in (True, False)
            )
            outcome = "1/2-1/2" if red == black else "1-0" if black > red else "0-1"
            labels = ("free", "chase", "check")
            return (outcome, "repetition", start, labels[red], labels[black])
        if s.clock >= 120:
            return ("1/2-1/2", "limit", -1, "", "")
        return ONGOING

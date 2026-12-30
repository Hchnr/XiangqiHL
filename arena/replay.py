"""Record and verify games with the independent arbiter, without engine access."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from .referee import RULES, START, Referee


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def record(initial, moves):
    game = Referee(initial)
    frames = []
    for ply, move in enumerate(moves, 1):
        try:
            game.push(move)
        except ValueError as exc:
            raise ValueError(f"ply {ply} at {game.state.fen()}: {exc}") from exc
        s = game.state
        frame = [s.fen(), s.ids, s.check, s.checks, s.skip]
        frames.append([move, sha256(canonical(frame).encode()).hexdigest()])
    return {
        "schema": 1,
        "rules": RULES,
        "history": "complete"
        if game.history[0].fen() == START
        else "unknown-before-fen",
        "initial": game.history[0].fen(),
        "frames": frames,
        "final": game.state.fen(),
        "verdict": list(game.verdict()),
    }


def replay(data):
    expected = record(data["initial"], [frame[0] for frame in data["frames"]])
    for i, (want, got) in enumerate(zip(expected["frames"], data["frames"]), 1):
        if got != want:
            raise ValueError(f"state mismatch on ply {i}")
    if canonical(expected) != canonical(data):
        raise ValueError("record metadata or adjudication mismatch")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--fen", default=START)
    parser.add_argument(
        "--moves", nargs="*", help="write a new record instead of checking"
    )
    args = parser.parse_args()
    if args.moves is not None:
        data = record(args.fen, args.moves)
        with args.file.open("x") as out:
            print(canonical(data), file=out)
    else:
        data = json.loads(args.file.read_text())
    print(canonical(replay(data)["verdict"]))


if __name__ == "__main__":
    main()

"""Check the last quiet ply in HL300–600 self-play against the Python referee."""

import argparse
from collections import Counter
import json
from pathlib import Path

import xq_native as xq

from arena.referee import ONGOING, SQUARE, Referee
from hl.layout import SIZE
from learn.model import engine
from tune.pooled import archives, training_shards
from tune.recipes import S70, read


def sample(moves, record, *, initial=xq.START):
    """Filter played 118->119->120 endings, preserving the full game history."""
    if int(record["final"].split()[4]) != 120:
        return
    game = xq.Game(initial)
    for move in moves[:-2]:
        game.push(move)
    if int(game.fen().split()[4]) != 118 or game.state()[5]:
        return
    force, played = moves[-2:]
    game.push(force)
    fen, _, _, check, checks, skip = game.state()
    if (
        int(fen.split()[4]) != 119
        or check
        or skip
        or checks[int(fen.split()[1] == "b")] >= 10
        or game.captures()[0]
    ):
        return
    ref = Referee(initial)
    for move in moves[:-1]:
        ref.push(move)
    s = ref.state
    assert s.fen() == fen and s.checks == tuple(checks)
    assert not s.skip and not s.check and ref.verdict() == ONGOING
    replies = ref.legal()
    assert sorted(replies) == sorted(game.legal()) and played in replies
    assert not any(s.board[SQUARE[m[2:]]] for m in replies)
    game.pop()
    mine = "0-1" if s.red else "1-0"
    truth = {}
    events = Counter()
    for reply in replies:
        ref.push(reply)
        result, reason, *_ = ref.verdict()
        assert ref.state.clock == 120 and result != "*"
        if reply == played:
            assert ref.state.fen() == record["final"]
            assert (result, reason) == (record["result"], record["reason"])
        events[f"{reason} {result}"] += 1
        truth[reply] = 0 if result == "1/2-1/2" else 29998 if result == mine else -29998
        ref.pop()
    return game, force, truth, events


def audit(cache):
    parent = read("models/dev595/s70.txt", S70, SIZE + 6)
    trial = parent.copy()
    trial[-2] = 11
    players = {"S70": engine(parent), "mode11": engine(trial)}
    totals = {name: Counter() for name in players}
    counts, events, inputs = Counter(), Counter(), {}
    for root, openings in archives(cache, inputs):
        for i, games in training_shards(root):
            for index, record in enumerate(games, 256 * i):
                if index % 8 == 0:  # Leave the held-out split untouched.
                    continue
                opening = openings[index]
                assert index == record["index"]
                assert opening["family_id"] == record["family"]
                counts["games"] += 1
                case = sample(opening["moves"] + record["moves"], record)
                if case is None:
                    continue
                game, force, truth, verdicts = case
                counts[root.name] += 1
                events.update(verdicts)
                best = min(truth.values())
                for name, search in players.items():
                    search.clear()
                    result = search.run(game, force=force, depth=1)
                    score, pv, exact = result["lines"][0]
                    assert exact and result["depth"] == 1 and pv[0] == force
                    complete = len(pv) == 2 and truth[pv[1]] == best
                    totals[name].update(
                        correct=int(score == best),
                        optimal_pv=int(complete),
                        nodes=result["nodes"],
                        absolute_error=abs(score - best),
                    )
                    if name == "mode11":
                        assert score == best and complete
                        assert result["nodes"] == 2 + len(truth)
    return dict(inputs=inputs, counts=counts, events=events, scores=totals)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    print(json.dumps(audit(parser.parse_args().cache), indent=2))

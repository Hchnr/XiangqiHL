"""Recompute post-screen results from the published scores of swapped games."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from tools.confirm600 import paired_diff, resample


def results(path):
    groups = defaultdict(list)
    seen = set()
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            key = row["stage"], row["player"], row["opponent"]
            seed, piece = int(row["seed"]), row["piece"]
            red, black = float(row["red"]), float(row["black"])
            if any(v not in (0, 0.5, 1) for v in (red, black)):
                raise ValueError("invalid game score")
            if piece not in {"R", "N", "B", "A", "C", "P"}:
                raise ValueError("unknown first piece")
            groups[key].append((seed, piece, red, black))
    if not groups:
        raise ValueError("empty score table")
    reports, external = {}, {}
    for key, group in groups.items():
        stage, player, opponent = key
        if stage not in {"retest", "smoke", "pre", "confirm", "ablate", "target"}:
            raise ValueError("unknown stage")
        if len(group) != (64 if stage == "smoke" else 256):
            raise ValueError(f"incomplete group {key}")
        seeds, pieces, red, black = zip(*group)
        # All external groups must have identical openings in the same
        # order. Count them once when checking the other pool boundaries.
        if stage != "target" or player == "S46":
            if len(set(seeds)) != len(group) or seen.intersection(seeds):
                raise ValueError("duplicate opening")
            seen.update(seeds)
        games = red + black
        values = [(r + b) / 2 for r, b in zip(red, black)]
        report = dict(
            w=games.count(1),
            d=games.count(0.5),
            l=games.count(0),
            score=mean(games),
            red=mean(red),
            black=mean(black),
        )
        reports[key] = report
        if stage == "target":
            if opponent != "Pikafish300":
                raise ValueError("unexpected calibration opponent")
            external[player] = (seeds, pieces, values)
        else:
            lo, lower, hi = resample(values, pieces, (0.025, 0.05, 0.975))
            report.update(lower95=lower, ci95=[lo, hi])
    if external:
        players = ("R595", "S46", "S70", "S156", "S225", "S244", "S259", "S266")
        chain = players[: len(external)]
        if len(chain) < 2 or set(external) != set(chain):
            raise ValueError("unpaired external results")
        for i, player in enumerate(chain[1:], 1):
            for opponent in reversed(chain[:i]):
                if external[player][:2] != external[opponent][:2]:
                    raise ValueError("unpaired external results")
                _, pieces, values = external[player]
                reports["target", player, opponent] = paired_diff(
                    values, external[opponent][2], pieces
                )
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, nargs="?", default=Path("bench/dev595-pairs.csv")
    )
    args = parser.parse_args()
    for key, report in results(args.path).items():
        print(*key, report)

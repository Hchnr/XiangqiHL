import csv
import re
from pathlib import Path

from arena.referee import START

A = "4k4/9/4N4/9/9/C8/1r7/9/9/3K5 w - - 0 1"
B = "4k4/9/4N4/1r7/9/C8/9/9/9/3K5 w - - 0 1"
C = A.replace(" w ", " b ")
PERFT = {
    START: [44, 1920, 79666],
    A: [27, 437, 9538],
    B: [27, 431, 9432],
    C: [18, 418, 6552],
}


def cases():
    with Path(__file__).with_name("chapter3.tsv").open() as f:
        yield from csv.DictReader(f, delimiter="\t")


def to_ff(move):
    return re.sub(r"[0-9]", lambda m: str(int(m[0]) + 1), move)


def from_ff(move):
    if not re.fullmatch(r"(?:[a-i](?:10|[1-9])){2}", move):
        raise ValueError(f"bad Fairy-Stockfish move {move!r}")
    return re.sub(r"\d+", lambda m: str(int(m[0]) - 1), move)

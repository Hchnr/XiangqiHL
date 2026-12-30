"""Feature and search parameter layout shared with engine/model.hpp."""

import xq_native as xq
from hashlib import sha256
from bench.archive import encoded

OPTIONS = "qdepth pvs history killer lmr delta check position policy mobility late recapture counter tactical".split()
EVAL = 377
PST = 350
OFFSET = len(OPTIONS)
O = {name: i for i, name in enumerate(OPTIONS)}


def initial():
    w = [0] * EVAL
    w[PST : PST + 7] = [900, 400, 450, 100, 200, 200, 0]
    for p in "RNCPABK":
        for i in range(90):
            y, f = divmod(i, 9)
            c = min(f, 8 - f)
            w[xq.bin(p, i)] = {
                "R": 2 * c + min(y, 5),
                "N": 6 * c + 4 * min(y, 9 - y),
                "C": 2 * c + min(y, 5),
                "P": 3 * y + (70 + 5 * c if y >= 5 else 0),
                "K": -20 * y - 8 * (4 - c),
            }.get(p, 0)
    return [4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0] + w + [0] * PST


def identity(profile):
    return sha256(encoded(profile)).hexdigest()


def weights(profile):
    return profile[OFFSET : OFFSET + EVAL]


def engine(profile):
    e = xq.Search()
    if profile:
        e.configure(profile)
    return e

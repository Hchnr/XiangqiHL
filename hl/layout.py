"""Layout of the optional post-R096 method and feature tables."""

from hl.samples import BASE
from learn.model import identity

METHODS = """partial effort qreject seeorder qrecap futility reverse lmp
reduce onereply checkextend retake qlimit penalty dual capturehistory
continuation escape drop centercheck passed razor iid qhint
qfutility fastroot improve protectpv kexchange quietsee qsafety rootcheck""".split()
V4 = len(BASE)
EXTRA = V4 + len(METHODS)
SOURCE = EXTRA + 640
DIRECTION = SOURCE + 350
SIZE = DIRECTION + 112
W = 14
PRIOR = W + 377


def initial():
    return BASE + [0] * (SIZE - V4)


def flags(v):
    return [m for i, m in enumerate(METHODS) if v[V4 + i]]


def variant_id(v):
    return identity(v[:V4] if not any(v[V4:]) else v)

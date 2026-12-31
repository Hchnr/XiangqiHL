"""Frozen fourth-batch identity: R294 parent and the build6 extraction native."""

from pathlib import Path

import xq_native as xq
from bench.archive import digest
from hl import samples
from learn.model import identity

BASE = list(map(int, Path("models/hl300/selected.txt").read_text().split()))
PARENT = "5991a268d3764055d7354d686ae64af94213f1ec771b147aaa06c7d1e105698f"
assert identity(BASE) == PARENT, "unexpected R294 model"
NATIVE = "dccbfd3558b1b1882bb9cad6c7d55b65882f74101c5a5509de92c12fbd8c4c19"
assert digest(Path(xq.__file__)) == NATIVE, "unexpected xq_native build"
SIZES = dict(samples.SIZES, target=256)
START = 101532001
FIRST = 301
LAST = 400

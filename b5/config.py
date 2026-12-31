"""Frozen fifth-batch identity: R397 parent and the build6 extraction native."""

from pathlib import Path

import xq_native as xq
from bench.archive import digest
from hl import samples
from learn.model import identity

BASE = list(map(int, Path("models/hl400/selected.txt").read_text().split()))
PARENT = "0a9bc071fe0b64058ae2708b7cf53721fa692f8e48c76219ad15e711d5c51168"
assert identity(BASE) == PARENT, "unexpected R397 model"
NATIVE = "dccbfd3558b1b1882bb9cad6c7d55b65882f74101c5a5509de92c12fbd8c4c19"
assert digest(Path(xq.__file__)) == NATIVE, "unexpected xq_native build"
SIZES = dict(samples.SIZES, target=256)
START = 111532001
FIRST = 401
LAST = 500

"""Tensor extraction and fitting for the R501-R600 batch on the R397 baseline."""

import argparse
from pathlib import Path

import xq_native as xq
import deep.training as training
from b6.config import BASE, NATIVE, PARENT
from bench.archive import digest
from learn.model import identity


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=["tensor", "fit"])
    a = p.parse_args()
    assert __debug__ and identity(BASE) == PARENT
    assert digest(Path(xq.__file__)) == NATIVE
    training.BASE = BASE
    (training.tensor if a.action == "tensor" else training.fit)(a.root)

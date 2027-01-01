"""Test dependencies for archived series that bind a specific native build."""

import unittest
from pathlib import Path

import xq_native
from bench.archive import digest


def require_build6():
    # Importing b4/b5/b6.config with a different binary aborts by design.
    # Keep those archives immutable, and run their tests with the pinned build.
    if digest(Path(xq_native.__file__)) != (
        "dccbfd3558b1b1882bb9cad6c7d55b65882f74101c5a5509de92c12fbd8c4c19"
    ):
        raise unittest.SkipTest("requires the frozen build/6 extension for R301–R600")

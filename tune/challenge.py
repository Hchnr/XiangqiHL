"""Compare the S68–83 retest winner and S46 on one build at 10+0.1."""

import argparse
import fcntl
import os
from multiprocessing import Pool
from pathlib import Path

import xq_native as xq

from bench.archive import digest
from hl.layout import SIZE
from learn.model import identity
from tools.confirm600 import CLOCK, model_bytes, write_once
from tune import timed
from tune.openings import PROBE_SHA, PROBE_SIZES
from tune.recipes import S46, read
from tune.retest import plan
from tune.screen import load_series

STAGES = ("pre", "confirm")


def run(root, binary, workers, through):
    stages = STAGES[: STAGES.index(through) + 1]
    pools, _, recipes = load_series(root, True)
    # Require the existing selection. plan checks it against all 16 screening
    # archives. The native extension must match the retests, not the timed build.
    selection = digest(root / "refinements.json")
    with Pool(workers) as pool:
        blocks = plan(root, pool, probes=True)
        slot, v, reports = timed.select_retests(
            root, pools["retest"], recipes, blocks, pool=pool
        )
    if digest(root / "refinements.json") != selection:
        raise ValueError("selection changed during verification")
    role = f"S{slot}"
    roles = [role, "S46"]
    version = {SIZE + 4: 6, SIZE + 6: 7}[len(v)]
    names = {role: f"XiangqiHL HL v0.0.{version}", "S46": "XiangqiHL HL v0.0.6"}
    parent = Path("models/dev595/s46.txt").resolve()
    read(parent, S46, SIZE + 4)
    dest = root / "challenge"
    dest.mkdir(exist_ok=True)
    with (dest / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        timed.preflight(dest, STAGES, PROBE_SIZES)
        candidate = dest / "trial.txt"
        write_once(candidate, model_bytes(v))
        commands = {
            role: [str(binary), "--model", str(candidate)],
            "S46": [str(binary), "--model", str(parent)],
        }
        paths = [binary, candidate, parent, Path(xq.__file__)]
        frozen = [digest(p) for p in paths]
        write_once(
            dest / "manifest.json",
            dict(
                slot=slot,
                model=identity(v),
                parent=S46,
                files=frozen,
                pools=PROBE_SHA,
                selection=selection,
                reports=reports,
                clock=CLOCK,
                stages=STAGES,
                host=os.uname().nodename,
                roles=roles,
                names=names,
            ),
        )
        print(role, "vs S46", stages, "build", frozen[0], flush=True)
        timed.run_stages(
            pools,
            dest,
            commands,
            paths,
            frozen,
            workers,
            stages,
            roles=roles,
            names=names,
            sizes=PROBE_SIZES,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--through", choices=STAGES, default="pre")
    args = parser.parse_args()
    run(args.root.resolve(), args.binary.resolve(), args.workers, args.through)

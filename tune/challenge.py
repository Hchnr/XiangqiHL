"""Compare the retest winner and its frozen parent on one build at 10+0.1."""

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
from tune.openings import FOLLOWUP_SHA, FOLLOWUP_SIZES, PROBE_SHA, PROBE_SIZES
from tune.recipes import S46, S70, read
from tune.retest import plan
from tune.screen import load_series

STAGES = ("pre", "confirm")


def run(root, binary, workers, through, *, followups=False):
    stages = STAGES[: STAGES.index(through) + 1]
    if followups:
        flags = dict(followups=True)
        opponent, parent_id, size = "S70", S70, SIZE + 6
        pool_id, sizes = FOLLOWUP_SHA, FOLLOWUP_SIZES
    else:
        flags = dict(probes=True)
        opponent, parent_id, size = "S46", S46, SIZE + 4
        pool_id, sizes = PROBE_SHA, PROBE_SIZES
    pools, _, recipes = load_series(root, **flags)
    # Require the existing selection. plan checks it against all screening
    # archives. The native extension must match the retests, not the timed build.
    selection = digest(root / "refinements.json")
    with Pool(workers) as pool:
        blocks = plan(root, pool, **flags)
        slot, v, reports = timed.select_retests(
            root, pools["retest"], recipes, blocks, pool=pool
        )
    if digest(root / "refinements.json") != selection:
        raise ValueError("selection changed during verification")
    role = f"S{slot}"
    roles = [role, opponent]
    versions = {SIZE + 4: "XiangqiHL HL v0.0.6", SIZE + 6: "XiangqiHL HL v0.0.7"}
    names = {role: versions[len(v)], opponent: versions[size]}
    parent = Path(f"models/dev595/{opponent.lower()}.txt").resolve()
    read(parent, parent_id, size)
    dest = root / "challenge"
    dest.mkdir(exist_ok=True)
    with (dest / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        timed.preflight(dest, STAGES, sizes)
        candidate = dest / "trial.txt"
        write_once(candidate, model_bytes(v))
        commands = {
            role: [str(binary), "--model", str(candidate)],
            opponent: [str(binary), "--model", str(parent)],
        }
        paths = [binary, candidate, parent, Path(xq.__file__)]
        frozen = [digest(p) for p in paths]
        write_once(
            dest / "manifest.json",
            dict(
                slot=slot,
                model=identity(v),
                parent=parent_id,
                files=frozen,
                pools=pool_id,
                selection=selection,
                reports=reports,
                clock=CLOCK,
                stages=STAGES,
                host=os.uname().nodename,
                roles=roles,
                names=names,
            ),
        )
        print(role, "vs", opponent, stages, "build", frozen[0], flush=True)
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
            sizes=sizes,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--through", choices=STAGES, default="pre")
    parser.add_argument(
        "--followups", action="store_true", help="compare S84–87 winner against S70"
    )
    args = parser.parse_args()
    run(
        args.root.resolve(),
        args.binary.resolve(),
        args.workers,
        args.through,
        followups=args.followups,
    )

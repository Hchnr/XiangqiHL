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
from tune.recipes import (
    S46,
    S70,
    S156,
    S225,
    S244,
    S259,
    V11,
    V15,
    V16,
    V17,
    V18,
    parent_sha,
    read,
)
from tune.retest import plan
from tune.screen import SERIES, load_series

STAGES = ("pre", "confirm")
PARENTS = {
    S46: ("S46", SIZE + 4),
    S70: ("S70", SIZE + 6),
    S156: ("S156", V11),
    S225: ("S225", V11),
    S244: ("S244", V16),
    S259: ("S259", V16),
}
VERSIONS = {
    SIZE + 4: "XiangqiHL HL v0.0.6",
    SIZE + 6: "XiangqiHL HL v0.0.7",
    SIZE + 8: "XiangqiHL HL v0.0.8",
    SIZE + 8 + 588: "XiangqiHL HL v0.0.9",
    SIZE + 8 + 588 + 225: "XiangqiHL HL v0.0.10",
    V11: "XiangqiHL HL v0.0.11",
    SIZE + 8 + 588 + 225 + 1 + 75: "XiangqiHL HL v0.0.12",
    SIZE + 8 + 588 + 225 + 1 + 75 + 175: "XiangqiHL HL v0.0.13",
    SIZE + 8 + 588 + 225 + 1 + 75 + 175 + 2: "XiangqiHL HL v0.0.14",
    V15: "XiangqiHL HL v0.0.15",
    V16: "XiangqiHL HL v0.0.16",
    V17: "XiangqiHL HL v0.0.17",
    V18: "XiangqiHL HL v0.0.18",
}


def run(root, binary, workers, through, *, group="probes"):
    stages = STAGES[: STAGES.index(through) + 1]
    spec = SERIES[group]
    if "retest" not in spec.sizes:
        raise ValueError("challenge requires an independent retest split")
    parent_id = parent_sha(spec.slots.start)
    opponent, size = PARENTS[parent_id]
    pools, _, recipes = load_series(root, group)
    # Require the existing selection. plan checks it against all screening
    # archives. The native extension must match the retests, not the timed build.
    selection = digest(root / "refinements.json")
    with Pool(workers) as pool:
        blocks = plan(root, pool, group=group)
        slot, v, reports = timed.select_retests(
            root, pools["retest"], recipes, blocks, pool=pool
        )
    if digest(root / "refinements.json") != selection:
        raise ValueError("selection changed during verification")
    role = f"S{slot}"
    roles = [role, opponent]
    names = {role: VERSIONS[len(v)], opponent: VERSIONS[size]}
    parent = Path(f"models/dev595/{opponent.lower()}.txt").resolve()
    read(parent, parent_id, size)
    dest = root / "challenge"
    dest.mkdir(exist_ok=True)
    with (dest / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        timed.preflight(dest, STAGES, spec.sizes)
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
                pools=spec.sha,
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
            sizes=spec.sizes,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--through", choices=STAGES, default="pre")
    groups = parser.add_mutually_exclusive_group()
    parser.set_defaults(group="probes")
    for name, spec in SERIES.items():
        if "retest" not in spec.sizes or name == "probes":
            continue
        slots = spec.slots
        label = f"S{slots.start}"
        if len(slots) > 1:
            label += f"–{slots.stop - 1} winner"
        groups.add_argument(
            f"--{name}",
            dest="group",
            action="store_const",
            const=name,
            help=f"compare {label} against {PARENTS[parent_sha(slots.start)][0]}",
        )
    args = parser.parse_args()
    run(
        args.root.resolve(),
        args.binary.resolve(),
        args.workers,
        args.through,
        group=args.group,
    )

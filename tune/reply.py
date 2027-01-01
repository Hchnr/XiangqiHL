"""Paired 10+0.1 tests of FastReply or two different binaries with S70 weights."""

import argparse
import fcntl
import json
import os
from pathlib import Path

import xq_native as xq

from bench.archive import digest
from hl.layout import SIZE
from tools.confirm600 import CLOCK, write_once
from tune import timed
from tune.openings import BUILD_SHA, BUILD_SIZES, REPLY_SHA, REPLY_SIZES
from tune.recipes import S70, read

ROLES = ["FastReply", "S70"]
OPTIONS = {role: {"FastReply": role == "FastReply"} for role in ROLES}
NAMES = dict.fromkeys(ROLES, "XiangqiHL HL v0.0.7")
STAGES = tuple(REPLY_SIZES)


def run(root, binary, workers, through, *, baseline=None):
    pool = root / "pools.json"
    expected, sizes = (
        (REPLY_SHA, REPLY_SIZES) if baseline is None else (BUILD_SHA, BUILD_SIZES)
    )
    if digest(pool) != expected:
        raise ValueError("unexpected opening pool")
    pools = json.loads(pool.read_bytes())
    model = Path("models/dev595/s70.txt").resolve()
    read(model, S70, SIZE + 6)
    if baseline is None:
        roles, names, options = ROLES, NAMES, OPTIONS
        binaries = [binary]
        dest = root / "reply"
    else:
        roles = ["NativeS70", "S70"]
        names = dict.fromkeys(roles, NAMES["S70"])
        options = None
        binaries = [binary, baseline]
        dest = root / "builds"
    paths = [*binaries, model, pool, Path(xq.__file__)]
    frozen = [digest(p) for p in paths]
    if baseline is not None and frozen[0] == frozen[1]:
        raise ValueError("expected two different binaries")
    commands = {
        roles[0]: [str(binary), "--model", str(model)],
        roles[1]: [str(binaries[-1]), "--model", str(model)],
    }
    dest.mkdir(exist_ok=True)
    with (dest / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        timed.preflight(dest, STAGES, sizes)
        write_once(
            dest / "manifest.json",
            dict(
                model=S70,
                files=frozen,
                pools=expected,
                clock=CLOCK,
                stages=STAGES,
                host=os.uname().nodename,
                roles=roles,
                names=names,
                options=options,
            ),
        )
        for stage in STAGES[: STAGES.index(through) + 1]:
            timed.run_stages(
                pools,
                dest,
                commands,
                paths,
                frozen,
                workers,
                [stage],
                roles=roles,
                names=names,
                sizes=sizes,
                options=options,
            )
            report = json.loads((dest / f"{stage}.json").read_bytes())
            if stage == "smoke" and report["score"] < 0.546875:
                break
            if stage == "pre" and report["score"] <= 0.5:
                break


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument(
        "--baseline",
        type=Path,
        help="compare the native binary with this baseline on the builds pool",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--through", choices=STAGES, default="smoke")
    args = parser.parse_args()
    run(
        args.root.resolve(),
        args.binary.resolve(),
        args.workers,
        args.through,
        baseline=args.baseline.resolve() if args.baseline else None,
    )

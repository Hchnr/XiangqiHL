"""Paired 10+0.1 test of FastReply with identical S70 binaries and weights."""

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
from tune.openings import REPLY_SHA, REPLY_SIZES
from tune.recipes import S70, read

ROLES = ["FastReply", "S70"]
OPTIONS = {role: {"FastReply": role == "FastReply"} for role in ROLES}
NAMES = dict.fromkeys(ROLES, "XiangqiHL HL v0.0.7")
STAGES = tuple(REPLY_SIZES)


def run(root, binary, workers, through):
    pool = root / "pools.json"
    if digest(pool) != REPLY_SHA:
        raise ValueError("unexpected opening pool")
    pools = json.loads(pool.read_bytes())
    model = Path("models/dev595/s70.txt").resolve()
    read(model, S70, SIZE + 6)
    paths = [binary, model, pool, Path(xq.__file__)]
    frozen = [digest(p) for p in paths]
    commands = {role: [str(binary), "--model", str(model)] for role in ROLES}
    dest = root / "reply"
    dest.mkdir(exist_ok=True)
    with (dest / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        timed.preflight(dest, STAGES, REPLY_SIZES)
        write_once(
            dest / "manifest.json",
            dict(
                model=S70,
                files=frozen,
                pools=REPLY_SHA,
                clock=CLOCK,
                stages=STAGES,
                host=os.uname().nodename,
                roles=ROLES,
                names=NAMES,
                options=OPTIONS,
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
                roles=ROLES,
                names=NAMES,
                sizes=REPLY_SIZES,
                options=OPTIONS,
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
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--through", choices=STAGES, default="smoke")
    args = parser.parse_args()
    run(args.root.resolve(), args.binary.resolve(), args.workers, args.through)

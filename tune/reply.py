"""Paired 10+0.1 tests of FastReply, AdaptiveTime or two different binaries."""

import argparse
import fcntl
import json
import os
from pathlib import Path

import xq_native as xq

from bench.archive import digest
from tools.confirm600 import CLOCK, write_once
from tune import timed
from tune.challenge import PARENTS, VERSIONS
from tune.openings import (
    ADAPTIVE_SHA,
    ADAPTIVE_SIZES,
    BUILD_SHA,
    BUILD_SIZES,
    BUILD259_SHA,
    BUILD259_SIZES,
    REPLY_SHA,
    REPLY_SIZES,
)
from tune.recipes import S70, S156, S259, read


def policy(option, parent):
    opponent, size = PARENTS[parent]
    roles = [option, opponent]
    options = {role: {option: role == option} for role in roles}
    return roles, dict.fromkeys(roles, VERSIONS[size]), options


ROLES, NAMES, OPTIONS = policy("FastReply", S70)
ADAPTIVE_ROLES, ADAPTIVE_NAMES, ADAPTIVE_OPTIONS = policy("AdaptiveTime", S156)
STAGES = tuple(REPLY_SIZES)


def run(
    root, binary, workers, through, *, baseline=None, adaptive=False, s259_baseline=None
):
    if baseline is not None and s259_baseline is not None:
        raise ValueError("choose one build comparison")
    if adaptive and (baseline is not None or s259_baseline is not None):
        raise ValueError("AdaptiveTime requires one shared binary")
    if adaptive:
        expected, sizes, parent = ADAPTIVE_SHA, ADAPTIVE_SIZES, S156
        roles, names, options = ADAPTIVE_ROLES, ADAPTIVE_NAMES, ADAPTIVE_OPTIONS
        dest = root / "adaptive"
    elif s259_baseline is not None:
        baseline = s259_baseline
        expected, sizes, parent = BUILD259_SHA, BUILD259_SIZES, S259
        roles = ["BuildS259", "S259"]
        names = dict.fromkeys(roles, VERSIONS[PARENTS[parent][1]])
        options = None
        dest = root / "build259"
    elif baseline is None:
        expected, sizes, parent = REPLY_SHA, REPLY_SIZES, S70
        roles, names, options = ROLES, NAMES, OPTIONS
        dest = root / "reply"
    else:
        expected, sizes, parent = BUILD_SHA, BUILD_SIZES, S70
        roles = ["NativeS70", "S70"]
        names = dict.fromkeys(roles, NAMES["S70"])
        options = None
        dest = root / "builds"
    pool = root / "pools.json"
    if digest(pool) != expected:
        raise ValueError("unexpected opening pool")
    pools = json.loads(pool.read_bytes())
    opponent, size = PARENTS[parent]
    model = Path(f"models/dev595/{opponent.lower()}.txt").resolve()
    read(model, parent, size)
    binaries = [binary] if baseline is None else [binary, baseline]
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
                model=parent,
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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--baseline",
        type=Path,
        help="compare the native binary with this baseline on the builds pool",
    )
    modes.add_argument(
        "--s259-baseline",
        type=Path,
        help="compare two builds loading S259 on the build259 pool",
    )
    modes.add_argument(
        "--adaptive",
        action="store_true",
        help="compare AdaptiveTime on and off using S156 and the adaptive pool",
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
        adaptive=args.adaptive,
        s259_baseline=args.s259_baseline.resolve() if args.s259_baseline else None,
    )

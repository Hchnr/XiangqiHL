"""Measure simultaneous games after warmup, including IPC, excluding launch."""

import json
import multiprocessing as mp
import statistics as st
import time
from contextlib import ExitStack
from pathlib import Path
from bench.batch import slots
from bench.match import start_engine, think
from arena.referee import Referee, ONGOING


def game(i):
    r = Referee()
    for m in openings[i]["moves"]:
        r.push(m)
    with ExitStack() as stack:
        us = [start_engine(stack, "B0", c, 1) for c in cpus[2 * i : 2 * i + 2]]
        for u in us:
            think(u, r, r.legal(), "go nodes 2000")
            u.new_game()
        gate.wait(timeout=90)
        t = time.monotonic()
        moves = []
        for j in range(48):
            if r.verdict() != ONGOING:
                break
            m, h = think(us[int(not r.state.red)], r, r.legal(), "go nodes 32000")
            r.push(m)
            moves.append([m, h["elapsed_ns"], h["nodes"]])
        end = time.monotonic()
    assert all(not u.proc.returncode for u in us)
    return t, end, moves


def cpu():
    return {
        k: int(v)
        for k, v in (
            s.split() for s in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines()
        )
    }


if __name__ == "__main__":
    cpus = slots()
    openings = [json.loads(s) for s in Path("pools/dev.jsonl").read_text().splitlines()]
    for jobs in (8, 16, 32, 64):
        gate = mp.Barrier(jobs)
        base = cpu()
        with mp.Pool(jobs) as p:
            games = p.map(game, range(jobs), chunksize=1)
        diff = {k: v - base[k] for k, v in cpu().items()}
        elapsed = max(r[1] for r in games) - min(r[0] for r in games)
        times = [v[1] / 1e6 for r in games for v in r[2]]
        nodes = sum(v[2] for r in games for v in r[2])
        print(
            json.dumps(
                dict(
                    jobs=jobs,
                    elapsed=elapsed,
                    plies=len(times),
                    pps=len(times) / elapsed,
                    nps=nodes / elapsed,
                    p50=st.median(times),
                    p95=st.quantiles(times, n=100)[94],
                    max_ms=max(times),
                    timeouts=0,
                    cpu=diff,
                    cpus=cpus[: 2 * jobs],
                    games=games,
                )
            ),
            flush=True,
        )

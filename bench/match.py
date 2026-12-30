"""Bounded UCI matches with full histories, fresh processes and monotonic clocks."""

import os
import re
import time
from contextlib import ExitStack
from pathlib import Path

from xq_native import Game

from arena.referee import ONGOING, RULES, START, Referee
from arena.uci import UCI, ProtocolError, position_command
from tests.pikafish import ENGINE, NNUE


def debit(remaining, elapsed, inc):
    return remaining - elapsed + inc if elapsed <= remaining else -1


def command(turn, clocks, inc, budget):
    if budget:
        return f"go nodes {budget}"
    w, b = [max(1, c // 1000000) for c in clocks]
    return f"go wtime {w} btime {b} winc {inc // 1000000} binc {inc // 1000000}"


def think(u, r, choices, cmd):
    pos = position_command(r)
    start = time.monotonic_ns()
    u._send(pos)
    u._send(cmd)
    reply = u._until(lambda s: s.startswith("bestmove"))
    elapsed = time.monotonic_ns() - start
    last = reply[-1].split()
    if len(last) < 2 or last[0] != "bestmove" or last[1] not in choices:
        raise ProtocolError(f"illegal {last!r} at {r.state.fen()}")
    nodes = None
    qnodes = None
    depth = None
    for line in reply:
        d = re.search(r"^info depth (\d+)", line)
        if d:
            depth = int(d[1])
        n = re.search(r"\bnodes (\d+)", line)
        if n:
            nodes = int(n[1])
        q = re.search(r"\bqnodes (\d+)", line)
        if q:
            qnodes = int(q[1])
    if nodes is None:
        raise ProtocolError(f"missing node counter {reply[-4:]}")
    u.log.clear()
    return last[1], dict(
        nodes=nodes, depth=depth, qnodes=qnodes, elapsed_ns=elapsed, go=cmd
    )


def start_engine(stack, engine, cpu, mib, commands=None):
    pk = Path(os.environ["PK"]).resolve()
    exe = str(pk / ENGINE) if engine == "pika" else "build/b0"
    argv = (commands or {}).get(engine, [exe])
    u = stack.enter_context(UCI(["taskset", "-c", str(cpu), *argv], timeout=45))
    if engine == "pika":
        assert u.name == "Pikafish 2026-09-06"
        u.configure(
            Threads=1,
            Hash=mib,
            Ponder=False,
            EvalFile=pk / NNUE,
            **{"Move Overhead": 50},
        )
    elif engine in ("HL", "NoFit", "R096", "Trial", "Control"):
        assert u.name == (
            "XiangqiHL HL v0.0.5"
            if engine in ("Trial", "Control")
            else "XiangqiHL HL v0.0.4"
        )
        u.configure(Hash=mib)
    else:
        assert u.name == "XiangqiHL B0 v0.0.3"
        u.configure(
            Hash=mib,
            Ordering=engine != "plain",
            Table=engine != "plain",
            QSearch=engine != "plain",
        )
    u.new_game()
    return u


def header(opening, pair, color, players, clock):
    return dict(
        game_id=pair + "-" + color,
        pair_id=pair,
        color=color,
        colors=dict(zip("wb", players)),
        engine_ids=players,
        rule_id=RULES,
        family_id=opening["family_id"],
        origin=opening["origin"],
        start_fen=START,
        moves=list(opening["moves"]),
        prefix=len(opening["moves"]),
        seed=opening["seed"],
        split=opening["split"],
        clock=clock,
        trace=[],
    )


def play(opening, pair, color, mode, cpus, *, matchup=None, commands=None):
    opponent = "plain" if mode in ("plain", "smoke") else "pika"
    players = (matchup or ["B0", opponent])[:: 1 if color == "w" else -1]
    base, bonus = {"timed": (60000, 600), "smoke": (10000, 100)}.get(mode, (0, 0))
    clock = [base * 1000000] * 2
    inc = bonus * 1000000
    data = header(opening, pair, color, players, [base, bonus])
    r, g = Referee(), Game()
    for m in data["moves"]:
        r.push(m)
        g.push(m)
    with ExitStack() as stack:
        engines = [
            start_engine(stack, p, c, 128 if base or p == "pika" else 1, commands)
            for p, c in zip(players, cpus)
        ]
        data["uci"] = [list(u.log) for u in engines]
        for u in engines:
            u.timeout = 90
        while True:
            choices = r.legal()
            verdict = r.verdict(choices)
            if verdict != g.verdict() or sorted(choices) != sorted(g.legal()):
                raise RuntimeError("referee conflict")
            if verdict != ONGOING:
                break
            i = int(not r.state.red)
            budget = 0 if base else (int(mode) if players[i] == "pika" else 32000)
            cmd = command(i, clock, inc, budget)
            try:
                m, info = think(engines[i], r, choices, cmd)
            except (TimeoutError, ProtocolError) as exc:
                verdict = ("0-1" if i == 0 else "1-0", type(exc).__name__)
                data["failure"] = dict(
                    side=i, error=str(exc), tail=engines[i].log[-12:]
                )
                break
            if base:
                clock[i] = debit(clock[i], info["elapsed_ns"], inc)
                info["left_ns"] = clock[i]
                if clock[i] < 0:
                    verdict = ("0-1" if i == 0 else "1-0", "timeout")
                    data["failure"] = dict(side=i, move=m, info=info)
                    break
            elif players[i] != "pika" and (
                not 0 < info["nodes"] <= budget
                or (info["nodes"] < budget and info["depth"] != 64)
            ):
                raise RuntimeError("wrong B0 node count")
            r.push(m)
            g.push(m)
            data["moves"].append(m)
            data["trace"].append(info)
        data.update(result=verdict[0], reason=verdict[1], final=g.fen(), cpus=cpus)
    data["exit"] = [u.proc.returncode for u in engines]
    return data

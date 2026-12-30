"""Post-selection independent UCI matches. One process owns each swapped pair."""

import argparse
import gzip
import json
import os
import time
from multiprocessing import Pool, Queue
from pathlib import Path

from arena.referee import START, Referee, State, decode
from bench import batch
from bench.archive import digest, encoded
from bench.batch import slots
from bench.match import command, debit, play
from learn.duel import score
from learn.model import identity
from learn.run import save
from tests.pikafish import ENGINE, HASHES, NNUE

TIERS = ["100", "300", "1000", "10000", "100000"]
B0 = "c01cb717831ded0a62b3150bb02bf8677644ae138ff737e6de8f959378e8df1b"
SEED = 41903001
R096_BINARY = "d74cdab3f0f446e0211bc54a06b1b66076e82be67bfaac0d4f6069c8ed5dc524"
R096 = "72107d8fb6857a263015c467742d0ca2401d8744290d2a1693295e5dfb3d6564"


def roles(stage, second):
    parent, candidate, control = (
        ("R096", "Trial", "Control") if second else ("B0", "HL", "NoFit")
    )
    left = parent if stage == "baseline" else candidate
    right = (
        "pika"
        if stage in TIERS or stage in ("ladder", "baseline")
        else control
        if stage == "ablate"
        else parent
    )
    return left, right


def check(g):
    r = Referee()
    ms, bonus = g["clock"]
    clocks = [ms * 1000000] * 2
    assert g["start_fen"] == START and len(g["moves"]) == g["prefix"] + len(g["trace"])
    for ply, m in enumerate(g["moves"]):
        if ms and ply >= g["prefix"]:
            t = g["trace"][ply - g["prefix"]]
            assert t["go"] == command(ply % 2, clocks, bonus * 1000000, 0)
            clocks[ply % 2] = debit(clocks[ply % 2], t["elapsed_ns"], bonus * 1000000)
            assert clocks[ply % 2] == t["left_ns"] >= 0
        r.push(m)
    assert r.state.fen() == g["final"]
    if "failure" in g:
        assert g["result"] == ("0-1" if g["failure"]["side"] == 0 else "1-0")
    else:
        assert r.verdict()[:2] == (g["result"], g["reason"]) and not any(g["exit"])


def work(task):
    stage, i, player = task
    op = pools["ladder" if stage in TIERS else stage][i]
    pair = f"{stage}-{i:03}"
    mode = stage if stage in TIERS else "smoke"
    _, opp = roles(stage, player in ("Trial", "R096"))
    games = []
    for c in "wb" if op["seed"] % 2 else "bw":
        g = play(
            op, pair, c, mode, batch.cores, matchup=[player, opp], commands=commands
        )
        check(g)
        if stage in TIERS and "failure" not in g:
            replay = play(
                op, pair, c, mode, batch.cores, matchup=[player, opp], commands=commands
            )
            assert g["moves"] == replay["moves"] and g["result"] == replay["result"]
            assert [h["nodes"] for h in replay["trace"]] == [
                h["nodes"] for h in g["trace"]
            ]
        games.append(g)
    games.sort(key=lambda g: g["color"] != "w")
    return pair, games


def partition(stage, part, second=False):
    player, _ = roles(stage, second)
    if stage in ("ladder", "baseline"):
        return [
            (s, i, player) for i in range(part, len(pools["ladder"]), 2) for s in TIERS
        ]
    return [(stage, i, player) for i in range(part, len(pools[stage]), 2)]


def run(root, part, stages, jobs):
    global commands, pools
    commands = {}
    pools = json.loads(Path("pools.json").read_bytes())
    assert all(digest(Path(os.environ["PK"]) / f) == HASHES[f] for f in (ENGINE, NNUE))
    cfg = json.loads((root / "series/config.json").read_bytes())
    second = "parent" in cfg
    if second:
        assert cfg["parent"] == R096
        path = Path(os.environ["R096_BINARY"]).resolve()
        model = Path("models/hl100/selected.txt").resolve()
        assert digest(path) == R096_BINARY
        assert identity(list(map(int, model.read_text().split()))) == R096
        commands["R096"] = [str(path), "--model", str(model)]
    else:
        commands["B0"] = [str(Path(os.environ["B0"]).resolve())]
        assert digest(Path(commands["B0"][0])) == B0
    for f in ("build/b0", "pools.json"):
        assert cfg["inputs"][f] == digest(Path(f))
    w = json.loads((root / "series/winner.json").read_bytes())
    for name, key in zip(roles("ablate", second), ["v", "manual"], strict=True):
        model = Path(name + ".txt").resolve()
        model.write_text(" ".join(map(str, w[key])) + "\n")
        commands[name] = ["build/b0", "--model", str(model)]
    cpus = slots()
    assert jobs * 2 <= len(cpus)
    q = Queue()
    for i in range(jobs):
        q.put(cpus[2 * i : 2 * i + 2])
    with Pool(jobs, initializer=batch.init, initargs=(q,)) as p:
        for stage in stages:
            out = root / f"{stage}.{part}.gz"
            if out.exists():
                continue
            tasks = partition(stage, part, second)
            t = time.monotonic()
            results = {}
            for pair, games in p.imap_unordered(work, tasks):
                results[pair] = games
                if len(results) % 8 == 0:
                    print(
                        stage,
                        part,
                        len(results),
                        round(time.monotonic() - t, 2),
                        flush=True,
                    )
            payload = {
                "inputs": cfg["inputs"],
                "stage": stage,
                "part": part,
                "host": os.uname().nodename,
                "winner": identity(w["v"]),
                "manual": identity(w["manual"]),
                "games": results,
                "elapsed": time.monotonic() - t,
            }
            if second:
                payload["parent_binary"] = R096_BINARY
            save(out, gzip.compress(encoded(payload), compresslevel=2, mtime=0))
            print(stage, part, "done", digest(out), flush=True)


def summary(root, stage, pool_path=Path("pools.json")):
    import numpy as np

    parts = [
        json.loads(gzip.decompress((root / f"{stage}.{i}.gz").read_bytes()))
        for i in range(2)
    ]
    w = json.loads((root / "series/winner.json").read_bytes())
    assert (
        digest(pool_path)
        == parts[0]["inputs"]["pools.json"]
        == parts[1]["inputs"]["pools.json"]
    )
    pools = json.loads(pool_path.read_bytes())
    assert parts[0]["host"] != parts[1]["host"]
    cfg = json.loads((root / "series/config.json").read_bytes())
    second = "parent" in cfg
    if second:
        assert cfg["parent"] == R096 and all(
            p["parent_binary"] == R096_BINARY for p in parts
        )
    pool_name = "ladder" if stage == "baseline" else stage
    tags = TIERS if pool_name == "ladder" else [stage]
    for n, part in enumerate(parts):
        assert part["part"] == n and part["stage"] == stage
        assert part["inputs"] == cfg["inputs"]
        expected = {
            f"{t}-{i:03}" for t in tags for i in range(n, len(pools[pool_name]), 2)
        }
        assert set(part["games"]) == expected
    assert all(
        p["winner"] == identity(w["v"]) and p["manual"] == identity(w["manual"])
        for p in parts
    )
    report = {}
    for tag in tags:
        values = []
        strata = {}
        fails = []
        nodes = [[], []]
        elapsed = [[], []]
        for i, op in enumerate(pools["ladder" if tag in TIERS else tag]):
            pair = parts[i % 2]["games"][f"{tag}-{i:03}"]
            assert [g["color"] for g in pair] == ["w", "b"]
            for c, g in enumerate(pair):
                assert (
                    g["moves"][: g["prefix"]] == op["moves"]
                    and op["family_id"] == g["family_id"]
                )
                assert (g["engine_ids"][c], g["engine_ids"][1 - c]) == roles(
                    stage, second
                )
                assert g["pair_id"] == f"{tag}-{i:03}" and g["seed"] == op["seed"]
                assert g["cpus"] == pair[0]["cpus"]
                assert g["clock"] == ([0, 0] if tag in TIERS else [10000, 100])
                if "failure" in g:
                    fails.append(g["game_id"])
                for ply, t in enumerate(g["trace"], g["prefix"]):
                    k = int(ply % 2 != c)
                    if tag in TIERS:
                        assert t["go"] == f"go nodes {int(tag) if k else 32000}"
                    nodes[k].append(t["nodes"])
                    elapsed[k].append(t["elapsed_ns"] / 1e6)
            values.append([score(g, c) for c, g in enumerate(pair)])
            opening = State.parse(START).board[decode(op["moves"][0])[0]]
            strata.setdefault(opening, []).append(sum(values[-1]) * 0.5)
        rng = np.random.default_rng(SEED)
        totals = np.zeros(20000)
        for group in strata.values():
            totals += rng.choice(group, (20000, len(group))).sum(1)
        a = np.array(values)
        report[tag] = {
            "pairs": len(values),
            "w": int((a == 1).sum()),
            "d": int((a == 0.5).sum()),
            "l": int((a == 0).sum()),
            "red": a[:, 0].mean(),
            "black": a[:, 1].mean(),
            "score": a.mean(),
            "lower95": float(np.quantile(totals / len(values), 0.05)),
            "failures": fails,
            "avg_nodes": [np.mean(ns) for ns in nodes],
            "avg_ms": [np.mean(t) for t in elapsed],
        }
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("action", choices=["run", "summary"])
    ap.add_argument(
        "stages",
        nargs="+",
        choices=["smoke", "pre", "confirm", "ablate", "ladder", "baseline"],
    )
    ap.add_argument("--part", type=int, choices=[0, 1], default=0)
    ap.add_argument("--jobs", type=int, default=44)
    a = ap.parse_args()
    if a.action == "run":
        run(a.root, a.part, a.stages, a.jobs)
    else:
        for stage in a.stages:
            rep = summary(a.root, stage)
            path = a.root / f"{stage}.json"
            if path.exists():
                assert json.loads(path.read_bytes()) == rep
            else:
                save(path, encoded(rep))

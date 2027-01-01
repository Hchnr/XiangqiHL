"""Independent timed confirmation and external calibration for R501-R600.

Sixth batch of post-selection play (hl600). The winner comes from
<root>/series/winner.json, which contains only {id, v}; the fixed parent is
R397 in models/hl400/selected.txt and the new binary is build/6/b0. The
ablation control is derived from the winner vector instead of being read from
a stored field. Every stage uses its own opening pool from <root>/pools.json.
All outputs stay under <root>/confirm600/.
"""

import argparse
import gzip
import json
import os
import time
from collections import Counter
from contextlib import ExitStack
from multiprocessing import Pool, Queue
from pathlib import Path

import xq_native as xq

from arena.referee import ONGOING, START, Referee, State, decode
from arena.uci import UCI, ProtocolError
from bench import batch
from bench.archive import digest, encoded
from bench.batch import slots
from bench.match import command, debit, header, think
from hl.layout import EXTRA, SIZE, V4
from learn.duel import score
from learn.model import identity
from learn.run import save
from tests.pikafish import ENGINE, HASHES, NNUE

# Frozen identities from the handover. R397 is the original vector in the
# selected model file; both builds load the same 1,875-integer layout.
R397_ID = "0a9bc071fe0b64058ae2708b7cf53721fa692f8e48c76219ad15e711d5c51168"
R397_MODEL = Path("models/hl400/selected.txt")
R397_SHA = "31066c68f3a971a1842e0d3d316f12f82353facf4c2b4cb490f9238ffd75172c"
BUILD = "build/6/b0"
BUILD_SHA = "b1d78f4dfd913b655a8360c04fd908388e7482f6c58e56ba184bee6bbeabc84e"
NATIVE_SHA = "dccbfd3558b1b1882bb9cad6c7d55b65882f74101c5a5509de92c12fbd8c4c19"
POOLS_SHA = "f55666fb56e554bc862d10310a3b8aba7ef3fa6e6e863e1146c195207a21d991"
POOLS = "pools.json"
OUT = "confirm600"
ROLE_NAME = "XiangqiHL HL v0.0.5"
TIERS = ["100", "300", "1000", "10000", "100000"]
SEED = 41903001
REPS = 20000
NODES = 32000
CLOCK = (10000, 100)
SIZES = dict(smoke=64, pre=256, confirm=256, ablate=256, target=256, ladder=64)

# Pre-registered rules. Fixed before any game is played; a single look.
CRITERIA = dict(
    batch="hl600",
    clocks=dict(base_ms=CLOCK[0], increment_ms=CLOCK[1]),
    pools=SIZES,
    smoke="64 pairs over the smoke pool; infrastructure only, no gate",
    pre="256 pairs over the pre pool; score > 50% required to run confirmation",
    confirm="256 pairs over the confirm pool; one-sided 95% lower bound > 50%",
    ablate="256 pairs over the ablate pool against the derived control",
    external=(
        "target pool: 256 new openings swapped, 512 games at 32,000 nodes per move "
        "against pinned Pikafish 300 nodes, for both R397 and the winner; report "
        "point estimate and one-sided lower bound separately"
    ),
    ladder="ladder pool: 64 openings, five Pikafish tiers, descriptive only",
    faults="promotion requires zero infrastructure or rule failures in every stage",
    bootstrap=dict(reps=REPS, seed=SEED, strata="piece of the first move"),
)

STAGES = {
    "smoke": dict(pool="smoke", left="Trial", right="R397", modes=("timed",)),
    "pre": dict(pool="pre", left="Trial", right="R397", modes=("timed",)),
    "confirm": dict(pool="confirm", left="Trial", right="R397", modes=("timed",)),
    "ablate": dict(pool="ablate", left="Trial", right="Control", modes=("timed",)),
    "target397": dict(pool="target", left="R397", right="pika", modes=("300",)),
    "target": dict(pool="target", left="Trial", right="pika", modes=("300",)),
    "ladder397": dict(pool="ladder", left="R397", right="pika", modes=tuple(TIERS)),
    "ladder": dict(pool="ladder", left="Trial", right="pika", modes=tuple(TIERS)),
}


def read(path):
    return json.loads(path.read_bytes())


def output(root):
    return root / OUT


def write_once(path, data):
    raw = data if isinstance(data, bytes) else encoded(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"conflicting archive: {path}")
        return
    try:
        save(path, raw)
    except FileExistsError:
        if path.read_bytes() != raw:
            raise ValueError(f"conflicting archive: {path}") from None


def model_bytes(v):
    return (" ".join(map(str, v)) + "\n").encode()


def controls(v, base):
    """Ablation control: keep the new search switches, drop new learning.

    If the winner only changed its fitted tables, keep_search reproduces v and
    the control instead keeps the learning and removes the new search
    switches, mirroring the second batch. Returns
    (chosen, kind, alternative, alternative_kind).
    """
    keep_search = list(base)
    keep_search[V4:EXTRA] = v[V4:EXTRA]
    drop_search = list(v)
    drop_search[V4:EXTRA] = base[V4:EXTRA]
    if keep_search != v:
        return keep_search, "learning", drop_search, "search"
    return drop_search, "search", keep_search, "learning"


def resample(values, keys, quantiles, reps=REPS, seed=SEED):
    """Whole-pair resampling within first-move piece strata."""
    import numpy as np

    groups = {}
    for value, key in zip(values, keys, strict=True):
        groups.setdefault(key, []).append(value)
    rng = np.random.default_rng(seed)
    totals = np.zeros(reps)
    for key in sorted(groups):
        block = np.asarray(groups[key])
        # Preserve the row-major draw stream, keeping each temporary sample
        # matrix below 1 MiB even for the 256-pair comparison.
        rows = max(1, 65536 // len(block))
        for start in range(0, reps, rows):
            part = totals[start : start + rows]
            part += rng.choice(block, (len(part), len(block))).sum(1)
    return [float(np.quantile(totals / len(values), q)) for q in quantiles]


def lineage(root, cfg, winner):
    """Replay the proposal cursor and return every round's exact delta."""
    from b6.series import apply

    rows = read(root / "catalog.json")["rows"]
    recipes = cfg["recipes"]
    base = list(map(int, R397_MODEL.read_text().split()))
    parent, pid, cursor, seen = base, 500, 0, {R397_ID}
    rounds = []
    for n in range(501, 601):
        folder = root / "series" / f"r{n}"
        r = read(folder / "round.json")
        assert r["n"] == n and r["parent"] == pid
        for step, reason in r["skipped"]:
            assert cursor < len(recipes) and reason in ("duplicate", "identical")
            trial = apply(parent, recipes[cursor], rows)
            cursor += 1
            assert step == cursor
            if reason == "duplicate":
                assert identity(trial) in seen
            else:
                assert identity(trial) not in seen
        assert cursor < len(recipes)
        spec = recipes[cursor]
        cursor += 1
        v = apply(parent, spec, rows)
        sha = identity(v)
        assert r["cursor"] == cursor and r["recipe"] == list(spec)
        assert r["candidate"] == dict(id=n, v=v) and r["sha"] == sha
        assert sha not in seen
        delta = [i for i, (a, b) in enumerate(zip(parent, v, strict=True)) if a != b]
        assert len(delta) == r["changed"] > 0
        assert digest(folder / "pairs.gz") == r["games"]
        rounds.append(
            dict(
                n=n,
                parent=pid,
                kept=r["kept"],
                sha=sha,
                changed=len(delta),
                delta=delta,
                recipe=r["recipe"],
                games=r["games"],
            )
        )
        seen.add(sha)
        if r["kept"]:
            parent, pid = v, n
    assert pid == winner["id"] and parent == winner["v"]
    return rounds


def binding(root):
    """Bind the winner, R397, the control and the new build to frozen digests."""
    cfg = read(root / "series/config.json")
    for name, sha in cfg["inputs"].items():
        path = Path(xq.__file__) if name == "xq_native" else Path(name)
        assert digest(path) == sha, f"frozen input changed: {name}"
    assert cfg["parent"] == R397_ID and cfg["nodes"] == 2000 and cfg["rounds"] == 100
    assert digest(R397_MODEL) == R397_SHA
    base = list(map(int, R397_MODEL.read_text().split()))
    assert len(base) == SIZE and identity(base) == R397_ID
    assert digest(Path(BUILD)) == BUILD_SHA
    assert digest(Path(xq.__file__)) == NATIVE_SHA
    pk = Path(os.environ["PK"]).resolve()
    assert all(digest(pk / f) == HASHES[f] for f in (ENGINE, NNUE))
    assert digest(root / POOLS) == POOLS_SHA
    winner = read(root / "series/winner.json")
    assert set(winner) == {"id", "v"} and 501 <= winner["id"] <= 600
    v = winner["v"]
    assert len(v) == SIZE and identity(v) != R397_ID
    audit = read(root / "audit.json")
    assert audit["games"] == 16000 and len(audit["rounds"]) == 100
    assert audit["winner"] == winner["id"]
    entry = audit["rounds"][winner["id"] - 501]
    assert entry["n"] == winner["id"] and entry["sha"] == identity(v)
    assert entry["manifest"] == digest(
        root / "series" / f"r{winner['id']}" / "round.json"
    )
    chosen, kind, alternate, alternate_kind = controls(v, base)
    assert chosen != v and identity(chosen) != identity(v)
    out = output(root)
    write_once(out / "Trial.txt", model_bytes(v))
    write_once(out / "Control.txt", model_bytes(chosen))
    rounds = lineage(root, cfg, winner)
    write_once(out / "lineage.json", encoded(rounds))
    models = dict(Trial=identity(v), R397=R397_ID, Control=identity(chosen))
    info = dict(
        cfg=cfg,
        winner=winner,
        rounds=rounds,
        models=models,
        control=dict(
            kind=kind,
            sha=identity(chosen),
            alternative=dict(kind=alternate_kind, sha=identity(alternate)),
        ),
        build=dict(b0=BUILD_SHA, native=NATIVE_SHA),
        commands={
            "Trial": [str(Path(BUILD).resolve()), "--model", str(out / "Trial.txt")],
            "R397": [str(Path(BUILD).resolve()), "--model", str(R397_MODEL.resolve())],
            "Control": [
                str(Path(BUILD).resolve()),
                "--model",
                str(out / "Control.txt"),
            ],
        },
    )
    manifest = dict(
        batch="hl600",
        winner=dict(id=winner["id"], sha=identity(v)),
        r397=dict(sha=R397_ID, model_sha=R397_SHA),
        models=models,
        control=info["control"],
        build=info["build"],
        pools=POOLS_SHA,
        inputs=identity(cfg["inputs"]),
        rounds=len(rounds),
        kept=[r["n"] for r in rounds if r["kept"]],
        lineage=identity(rounds),
        criteria=CRITERIA,
    )
    write_once(out / "manifest.json", encoded(manifest))
    info["manifest"] = manifest
    return info


def start_engine(stack, role, cpu, mib, commands):
    pk = Path(os.environ["PK"]).resolve()
    if role == "pika":
        argv = ["taskset", "-c", str(cpu), str(pk / ENGINE)]
        u = stack.enter_context(UCI(argv, timeout=45))
        assert u.name == "Pikafish 2026-09-06"
        u.configure(
            Threads=1,
            Hash=mib,
            Ponder=False,
            EvalFile=pk / NNUE,
            **{"Move Overhead": 50},
        )
    else:
        argv = ["taskset", "-c", str(cpu), *commands[role]]
        u = stack.enter_context(UCI(argv, timeout=45))
        assert u.name == ROLE_NAME, u.name
        u.configure(Hash=mib)
    u.new_game()
    return u


def play(opening, pair, color, mode, cpus, players, commands, *, connect=start_engine):
    """One game. `mode` is "timed" (10 s + 0.1 s) or a Pikafish node budget."""
    timed = mode == "timed"
    base, bonus = CLOCK if timed else (0, 0)
    clock = [base * 1000000] * 2
    inc = bonus * 1000000
    players = players[:: 1 if color == "w" else -1]
    data = header(opening, pair, color, players, [base, bonus])
    r = Referee()
    g = xq.Game()
    for m in data["moves"]:
        r.push(m)
        g.push(m)
    with ExitStack() as stack:
        engines = [
            connect(stack, p, c, 128 if timed or p == "pika" else 1, commands)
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
            budget = 0 if timed else (int(mode) if players[i] == "pika" else NODES)
            cmd = command(i, clock, inc, budget)
            try:
                m, info = think(engines[i], r, choices, cmd)
            except (TimeoutError, ProtocolError) as exc:
                verdict = ("0-1" if i == 0 else "1-0", type(exc).__name__)
                data["failure"] = dict(
                    side=i, error=str(exc), tail=engines[i].log[-12:]
                )
                break
            if timed:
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
                raise RuntimeError("wrong node count")
            r.push(m)
            g.push(m)
            data["moves"].append(m)
            data["trace"].append(info)
        data.update(result=verdict[0], reason=verdict[1], final=g.fen(), cpus=cpus)
    data["exit"] = [u.proc.returncode for u in engines]
    return data


def fault_kind(g):
    f = g["failure"]
    if "info" in f:
        return "timeout"
    text = f.get("error", "")
    if text.startswith("UCI deadline"):
        return "uci_deadline"
    if text.startswith(("unexpected UCI EOF", "engine has exited", "broken UCI")):
        return "engine_exit"
    return "protocol"


def check(g, op, stage, mode):
    """Recheck a stored game: rules, verdict, fault convention and clock."""
    spec = STAGES[stage]
    left, right = spec["left"], spec["right"]
    expected = [left, right] if g["color"] == "w" else [right, left]
    assert g["engine_ids"] == expected
    assert g["start_fen"] == START and g["moves"][: g["prefix"]] == op["moves"]
    assert g["family_id"] == op["family_id"] and g["seed"] == op["seed"]
    assert len(g["moves"]) == g["prefix"] + len(g["trace"])
    timed = mode == "timed"
    assert g["clock"] == (list(CLOCK) if timed else [0, 0])
    ms, bonus = g["clock"]
    clocks = [ms * 1000000] * 2
    r = Referee()
    for ply, m in enumerate(g["moves"]):
        if timed and ply >= g["prefix"]:
            t = g["trace"][ply - g["prefix"]]
            assert t["go"] == command(ply % 2, clocks, bonus * 1000000, 0)
            clocks[ply % 2] = debit(clocks[ply % 2], t["elapsed_ns"], bonus * 1000000)
            assert clocks[ply % 2] == t["left_ns"] >= 0
        r.push(m)
    assert r.state.fen() == g["final"]
    for ply, t in enumerate(g["trace"], g["prefix"]):
        i = ply % 2
        if not timed:
            budget = int(mode) if g["engine_ids"][i] == "pika" else NODES
            assert t["go"] == f"go nodes {budget}"
            if g["engine_ids"][i] != "pika":
                assert 0 < t["nodes"] <= budget
                if t["nodes"] < budget:
                    assert t["depth"] == 64
    if "failure" in g:
        assert g["result"] == ("0-1" if g["failure"]["side"] == 0 else "1-0")
    else:
        assert r.verdict()[:2] == (g["result"], g["reason"]) and not any(g["exit"])


def pair_id(stage, mode, i, spec):
    if len(spec["modes"]) == 1:
        return f"{stage}-{i:03}"
    return f"{stage}-{mode}-{i:03}"


def plan(stage, part):
    spec = STAGES[stage]
    return [(stage, i) for i in range(part, len(pools[spec["pool"]]), 2)]


def work(task):
    stage, i = task
    spec = STAGES[stage]
    op = pools[spec["pool"]][i]
    players = [spec["left"], spec["right"]]
    produced = []
    for mode in spec["modes"]:
        pair = pair_id(stage, mode, i, spec)
        games = []
        for c in "wb" if op["seed"] % 2 else "bw":
            g = play(op, pair, c, mode, batch.cores, players, commands)
            check(g, op, stage, mode)
            games.append(g)
        games.sort(key=lambda g: g["color"] != "w")
        produced.append((pair, games))
    return produced


def run(root, part, stages, jobs):
    global commands, pools
    info = binding(root)
    commands = info["commands"]
    pools = read(root / POOLS)
    for name, count in SIZES.items():
        assert len(pools[name]) == count, name
    families = [op["family_id"] for name in SIZES for op in pools[name]]
    assert len(families) == len(set(families))
    cpus = slots()
    assert jobs * 2 <= len(cpus)
    q = Queue()
    for i in range(jobs):
        q.put(cpus[2 * i : 2 * i + 2])
    with Pool(jobs, initializer=batch.init, initargs=(q,)) as workers:
        for stage in stages:
            out = output(root) / f"{stage}.{part}.gz"
            if out.exists():
                continue
            tasks = plan(stage, part)
            t = time.monotonic()
            results = {}
            expected = len(tasks) * len(STAGES[stage]["modes"])
            for produced in workers.imap_unordered(work, tasks):
                for pair, games in produced:
                    results[pair] = games
                if len(results) % 8 == 0:
                    print(stage, part, len(results), round(time.monotonic() - t, 2), flush=True)
            assert len(results) == expected
            payload = dict(
                inputs=info["cfg"]["inputs"],
                stage=stage,
                part=part,
                host=os.uname().nodename,
                pool=POOLS_SHA,
                models=info["models"],
                build=info["build"],
                games=results,
                elapsed=time.monotonic() - t,
            )
            save(out, gzip.compress(encoded(payload), compresslevel=2, mtime=0))
            print(stage, part, "done", digest(out), flush=True)


def summary(root, stage):
    """Aggregate two finished shards. Assumes workers already checked games."""
    import numpy as np

    info = binding(root)
    cfg = info["cfg"]
    spec = STAGES[stage]
    out = output(root)
    pools_ = read(root / POOLS)
    pool = pools_[spec["pool"]]
    parts = [
        json.loads(gzip.decompress((out / f"{stage}.{n}.gz").read_bytes()))
        for n in (0, 1)
    ]
    for n, part in enumerate(parts):
        assert part["stage"] == stage and part["part"] == n
        assert part["inputs"] == cfg["inputs"] and part["pool"] == POOLS_SHA
        assert part["models"] == info["models"] and part["build"] == info["build"]
        expected = {
            pair_id(stage, mode, i, spec)
            for i in range(n, len(pool), 2)
            for mode in spec["modes"]
        }
        assert set(part["games"]) == expected
    assert parts[0]["host"] != parts[1]["host"]
    tags = spec["modes"] if len(spec["modes"]) > 1 else (stage,)
    report = {}
    for mode, tag in zip(spec["modes"], tags):
        values, pieces, failures, faults = [], [], [], Counter()
        nodes, elapsed = [[], []], [[], []]
        plies = 0
        for i, op in enumerate(pool):
            pair = pair_id(stage, mode, i, spec)
            games = parts[i % 2]["games"][pair]
            assert [g["color"] for g in games] == ["w", "b"]
            for c, g in enumerate(games):
                assert g["pair_id"] == pair and g["cpus"] == games[0]["cpus"]
                expected = (
                    [spec["left"], spec["right"]]
                    if g["color"] == "w"
                    else [spec["right"], spec["left"]]
                )
                assert g["engine_ids"] == expected
                assert g["start_fen"] == START and g["moves"][: g["prefix"]] == op["moves"]
                assert g["family_id"] == op["family_id"] and g["seed"] == op["seed"]
                assert g["clock"] == (list(CLOCK) if mode == "timed" else [0, 0])
                assert len(g["moves"]) == g["prefix"] + len(g["trace"])
                if "failure" in g:
                    failures.append(g["game_id"])
                    faults[fault_kind(g)] += 1
                plies += len(g["trace"])
                for k, t in enumerate(g["trace"], g["prefix"]):
                    ours = int(k % 2 != c)
                    nodes[ours].append(t["nodes"])
                    elapsed[ours].append(t["elapsed_ns"] / 1e6)
                    if mode != "timed":
                        budget = int(mode) if g["engine_ids"][k % 2] == "pika" else NODES
                        assert t["go"] == f"go nodes {budget}"
            values.append([score(g, c) for c, g in enumerate(games)])
            pieces.append(State.parse(START).board[decode(op["moves"][0])[0]])
        a = np.array(values)
        diffs = [float(x) for x in a.mean(1)]
        low, high = resample(diffs, pieces, (0.05, 0.95))
        report[tag] = dict(
            stage=stage,
            mode=mode,
            pairs=len(values),
            w=int((a == 1).sum()),
            d=int((a == 0.5).sum()),
            l=int((a == 0).sum()),
            red=float(a[:, 0].mean()),
            black=float(a[:, 1].mean()),
            score=float(a.mean()),
            lower95=low,
            upper95=high,
            point_over_50=bool(a.mean() > 0.5),
            lower_over_50=bool(low > 0.5),
            per_opening=[round(x, 4) for x in diffs],
            failures=failures,
            faults=dict(faults),
            avg_nodes=[float(np.mean(ns)) for ns in nodes],
            avg_ms=[float(np.mean(ts)) for ts in elapsed],
            max_ms=[float(np.max(ts)) for ts in elapsed],
            plies=plies,
        )
    return report


PARTS = None
POOLS_CACHE = None


def verify_task(task):
    stage, i = task
    spec = STAGES[stage]
    op = POOLS_CACHE[spec["pool"]][i]
    plies = 0
    failures = []
    for mode in spec["modes"]:
        pair = pair_id(stage, mode, i, spec)
        games = PARTS[stage][i % 2]["games"][pair]
        assert [g["color"] for g in games] == ["w", "b"]
        for c, g in enumerate(games):
            check(g, op, stage, mode)
            assert g["pair_id"] == pair and g["cpus"] == games[0]["cpus"]
            if "failure" in g:
                failures.append(g["game_id"])
            plies += len(g["trace"])
    return stage, i, plies, failures


def audit(root, jobs):
    """Second-host recheck of every stored game, verdict, fault and clock."""
    global PARTS, POOLS_CACHE
    info = binding(root)
    out = output(root)
    pools = read(root / POOLS)
    POOLS_CACHE = pools
    PARTS = {}
    present = [stage for stage in STAGES if (out / f"{stage}.json").exists()]
    assert "smoke" in present and "pre" in present, present
    for stage in present:
        parts = [
            json.loads(gzip.decompress((out / f"{stage}.{n}.gz").read_bytes()))
            for n in (0, 1)
        ]
        for n, part in enumerate(parts):
            assert part["stage"] == stage and part["part"] == n
            assert part["inputs"] == info["cfg"]["inputs"] and part["pool"] == POOLS_SHA
            assert part["models"] == info["models"] and part["build"] == info["build"]
        assert parts[0]["host"] != parts[1]["host"]
        PARTS[stage] = parts
    tasks = [
        (stage, i)
        for stage in present
        for i in range(len(pools[STAGES[stage]["pool"]]))
    ]
    with Pool(jobs) as workers:
        results = workers.map(verify_task, tasks, chunksize=1)
    stages = {}
    for stage, i, plies, failures in results:
        entry = stages.setdefault(
            stage, dict(pairs=0, games=0, plies=0, failures=[], ok=True)
        )
        width = len(STAGES[stage]["modes"])
        entry["pairs"] += width
        entry["games"] += 2 * width
        entry["plies"] += plies
        entry["failures"] += failures
    for stage in present:
        entry = stages[stage]
        assert entry["pairs"] == len(pools[STAGES[stage]["pool"]]) * len(
            STAGES[stage]["modes"]
        )
        entry["shards"] = {
            str(n): digest(out / f"{stage}.{n}.gz") for n in (0, 1)
        }
        entry["hosts"] = [PARTS[stage][n]["host"] for n in (0, 1)]
    payload = dict(
        ok=True,
        stages=stages,
        models=info["models"],
        build=info["build"],
        pool=POOLS_SHA,
        winner=info["winner"]["id"],
    )
    write_once(out / "audit.json", payload)
    return payload


def paired_diff(a, b, keys):
    diff = [x - y for x, y in zip(a, b, strict=True)]
    low, high = resample(diff, keys, (0.025, 0.975))
    return dict(mean=sum(diff) / len(diff), low=low, high=high)


def pieces_of(pool):
    return [
        State.parse(START).board[decode(op["moves"][0])[0]] for op in pool
    ]


def external(stages, pools):
    result = {}
    for stage in ("target397", "target"):
        if stage in stages:
            result[stage] = stages[stage][stage]
    if "target" in stages and "target397" in stages:
        keys = pieces_of(pools["target"])
        result["target_diff"] = paired_diff(
            stages["target"]["target"]["per_opening"],
            stages["target397"]["target397"]["per_opening"],
            keys,
        )
    if "ladder" in stages and "ladder397" in stages:
        keys = pieces_of(pools["ladder"])
        result["ladder_diff"] = {
            tier: paired_diff(
                stages["ladder"][tier]["per_opening"],
                stages["ladder397"][tier]["per_opening"],
                keys,
            )
            for tier in TIERS
            if tier in stages["ladder"] and tier in stages["ladder397"]
        }
    return result


def gate(stages, audit_payload):
    pre = stages["pre"]["pre"]
    faults = {
        stage: sum(len(rep["failures"]) for rep in stages[stage].values())
        for stage in stages
    }
    total = sum(faults.values())
    confirm = stages.get("confirm", {}).get("confirm")
    result = dict(
        pre_score=pre["score"],
        pre_point_over_50=bool(pre["score"] > 0.5),
        confirm_score=None if confirm is None else confirm["score"],
        confirm_lower95=None if confirm is None else confirm["lower95"],
        confirm_point_over_50=None if confirm is None else bool(confirm["score"] > 0.5),
        confirm_lower_over_50=None
        if confirm is None
        else bool(confirm["lower95"] > 0.5),
        failures=faults,
        total_failures=total,
        records_verified=bool(audit_payload["ok"]),
    )
    result["promote"] = bool(
        result["pre_point_over_50"]
        and result["confirm_lower_over_50"]
        and total == 0
        and result["records_verified"]
    )
    result["decision"] = "晋级" if result["promote"] else "维持 R397"
    return result


def report(root):
    info = binding(root)
    out = output(root)
    pools = read(root / POOLS)
    stages = {}
    for stage in STAGES:
        path = out / f"{stage}.json"
        if path.exists():
            stages[stage] = read(path)
    for stage in ("smoke", "pre"):
        assert stage in stages, stage
    audit_payload = read(out / "audit.json")
    result = dict(
        batch="hl600",
        winner=dict(id=info["winner"]["id"], sha=info["models"]["Trial"]),
        r397=dict(sha=R397_ID, model_sha=R397_SHA),
        models=info["models"],
        control=info["control"],
        build=info["build"],
        pools=POOLS_SHA,
        criteria=CRITERIA,
        gate=gate(stages, audit_payload),
        external=external(stages, pools),
        stages=stages,
    )
    write_once(out / "report.json", result)
    print(json.dumps(result["gate"], ensure_ascii=False), flush=True)
    for tag, rep in result["external"].items():
        if tag.endswith("diff"):
            print(tag, json.dumps(rep), flush=True)
        else:
            print(
                tag,
                json.dumps(
                    dict(
                        w=rep["w"],
                        d=rep["d"],
                        l=rep["l"],
                        red=rep["red"],
                        black=rep["black"],
                        score=rep["score"],
                        lower95=rep["lower95"],
                        point_over_50=rep["point_over_50"],
                        lower_over_50=rep["lower_over_50"],
                        failures=len(rep["failures"]),
                    )
                ),
                flush=True,
            )
    return result


def selftest():
    """Synthetic checks of control semantics, scoring and resampling."""
    base = [7] * SIZE
    base[V4:EXTRA] = [0] * (EXTRA - V4)
    v = list(base)
    v[20] += 5
    c, kind, alt, alt_kind = controls(v, base)
    assert kind == "learning" and alt_kind == "search"
    assert c == base and c != v and alt == v
    v = list(base)
    v[V4 + 3] = 1
    c, kind, alt, alt_kind = controls(v, base)
    assert kind == "search" and c == base and c != v
    assert alt == v and alt_kind == "learning"
    v = list(base)
    v[V4 + 3] = 1
    v[25] = -9
    c, kind, alt, alt_kind = controls(v, base)
    assert kind == "learning" and c[V4 + 3] == 1 and c[25] == base[25] and c != v
    assert alt_kind == "search" and alt[25] == -9 and alt[V4 + 3] == base[V4 + 3]
    assert alt != v and c != base
    assert identity(c) != identity(v) and identity(alt) != identity(c)
    assert score(dict(result="1-0"), 0) == 1 and score(dict(result="1-0"), 1) == 0
    assert score(dict(result="0-1"), 0) == 0 and score(dict(result="0-1"), 1) == 1
    assert score(dict(result="1/2-1/2"), 0) == 0.5 == score(dict(result="1/2-1/2"), 1)
    values = [1.0, 0.5, 0.0, 0.75, 0.25, 0.5]
    keys = ["p", "p", "n", "n", "c", "c"]
    x = resample(values, keys, (0.05, 0.95))
    assert x == resample(values, keys, (0.05, 0.95))
    assert 0 <= x[0] <= x[1] <= 1
    assert pair_id("confirm", "timed", 3, STAGES["confirm"]) == "confirm-003"
    assert pair_id("ladder", "300", 3, STAGES["ladder"]) == "ladder-300-003"
    assert set(STAGES) == {
        "smoke",
        "pre",
        "confirm",
        "ablate",
        "target397",
        "target",
        "ladder397",
        "ladder",
    }
    assert all(pool in SIZES for spec in STAGES.values() for pool in [spec["pool"]])
    print("selftest ok", SIZE, V4, EXTRA)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument(
        "action", choices=["bind", "run", "summary", "audit", "report", "selftest"]
    )
    ap.add_argument("stages", nargs="*", choices=list(STAGES))
    ap.add_argument("--part", type=int, choices=[0, 1], default=0)
    ap.add_argument("--jobs", type=int, default=44)
    a = ap.parse_args()
    if a.action == "selftest":
        selftest()
    elif a.action == "bind":
        info = binding(a.root)
        print(
            json.dumps(
                dict(
                    winner=info["winner"]["id"],
                    models=info["models"],
                    control=info["control"],
                    build=info["build"],
                    kept=info["manifest"]["kept"],
                )
            ),
            flush=True,
        )
    elif a.action == "run":
        assert a.stages, "stages required"
        run(a.root, a.part, a.stages, a.jobs)
    elif a.action == "audit":
        payload = audit(a.root, a.jobs)
        print(json.dumps({k: v["games"] for k, v in payload["stages"].items()}), flush=True)
    elif a.action == "report":
        report(a.root)
    else:
        assert a.stages, "stages required"
        for stage in a.stages:
            rep = summary(a.root, stage)
            write_once(output(a.root) / f"{stage}.json", rep)
            print(json.dumps(rep), flush=True)

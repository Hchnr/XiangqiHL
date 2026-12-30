"""Recompute the complete acceptance evidence, fail closed on partial or mixed runs."""

import argparse, json, multiprocessing as mp
from pathlib import Path
from collections import Counter
from statistics import mean, median
from bench.batch import tasks, slots, init
from bench import archive, batch
from bench.match import play, command, debit
from bench.selfplay import train
from arena.referee import Referee, RULES, ONGOING, START
from xq_native import Game


def validate(task):
    pair, mode, i = task
    meta, games = archive.read(root, root / index[pair]["path"])
    assert meta["sha256"] == index[pair]["sha256"]
    op = pool[i]
    summary = []
    for g in games:
        c = g["color"]
        assert (
            g["game_id"] == pair + "-" + c
            and g["family_id"] == op["family_id"]
            and g["split"] == op["split"]
        )
        assert g["moves"][: g["prefix"]] == op["moves"] and g["seed"] == op["seed"]
        assert (
            len(g["trace"]) + g["prefix"] == len(g["moves"])
            and g["rule_id"] == RULES
            and g["start_fen"] == START
        )
        assert "failure" not in g and not any(g.get("exit", [])), (
            pair,
            c,
            g.get("failure"),
        )
        r, board = Referee(), Game()
        base, bonus = g["clock"]
        clocks = [base * 1000000] * 2
        for j, m in enumerate(g["moves"]):
            if base and j >= g["prefix"]:
                t = g["trace"][j - g["prefix"]]
                assert t["go"] == command(j % 2, clocks, bonus * 1000000, 0)
                clocks[j % 2] = debit(clocks[j % 2], t["elapsed_ns"], bonus * 1000000)
                assert clocks[j % 2] == t["left_ns"] >= 0
            assert board.verdict() == ONGOING
            board.push(m)
            r.push(m)
        assert r.state.fen() == g["final"] == board.fen()
        assert (
            r.verdict() == board.verdict()
            and r.verdict()[:2] == (g["result"], g["reason"])
            and g["result"] != "*"
        )
        if not base:
            if mode == "self":
                check = train(op, pair)
                for a, b in zip(check["trace"], g["trace"], strict=True):
                    b["elapsed_us"] = a["elapsed_us"]
                    assert json.loads(json.dumps(a)) == b, (pair, a["ply"])
            else:
                check = play(op, pair, c, mode, batch.cores)
                assert "failure" not in check and not any(check["exit"])
                assert check["colors"] == g["colors"]
                assert [t["nodes"] for t in check["trace"]] == [
                    t["nodes"] for t in g["trace"]
                ], (pair, c, "nodes")
            assert check["moves"] == g["moves"] and check["final"] == g["final"], (
                pair,
                c,
                "replay",
            )
        row = dict(
            mode=mode,
            color=c,
            plies=len(g["trace"]),
            reason=g["reason"],
            family_id=g["family_id"],
            game_id=g["game_id"],
            result=g["result"],
        )
        if mode == "self":
            row.update(
                depth=dict(Counter(t["depth_done"] for t in g["trace"])),
                nodes=sum(t["nodes"] for t in g["trace"]),
                exploration=sum(t["exploration"] for t in g["trace"]),
                early=sum(t["nodes"] < 2000 for t in g["trace"]),
            )
        else:
            row.update(
                wdl="D"
                if g["result"] == "1/2-1/2"
                else ("W" if (g["result"] == "1-0") == (c == "w") else "L")
            )
            for role in ("us", "them"):
                ts = [
                    t
                    for j, t in enumerate(g["trace"], g["prefix"])
                    if ((j % 2 == 0) == (c == "w")) == (role == "us")
                ]
                row[role] = [
                    len(ts),
                    sum(t["nodes"] for t in ts),
                    sum(t["elapsed_ns"] for t in ts) / 1e9,
                ]
        summary.append(row)
    return summary


def summarize(rows):
    data = {}
    for mode in sorted({r["mode"] for r in rows}):
        batch = [r for r in rows if r["mode"] == mode]
        info = dict(
            games=len(batch),
            plies=sum(r["plies"] for r in batch),
            families=len(set(r["family_id"] for r in batch)),
            reasons=dict(Counter(r["reason"] for r in batch)),
        )
        if mode == "self":
            depths = Counter()
            for g in batch:
                depths.update(g["depth"])
            info.update(
                depth=dict(depths),
                exploration=sum(r["exploration"] for r in batch),
                early=sum(r["early"] for r in batch),
                results=dict(Counter(r["result"] for r in batch)),
                nodes=sum(r["nodes"] for r in batch),
            )
        else:
            wdl = Counter(r["wdl"] for r in batch)
            scores = [
                (1 if r["wdl"] == "W" else 0 if r["wdl"] == "L" else 0.5) for r in batch
            ]
            info.update(
                wdl=dict(wdl),
                score=mean(scores),
                avg_seconds=mean(r["us"][2] + r["them"][2] for r in batch),
                median_seconds=median(r["us"][2] + r["them"][2] for r in batch),
                by_color={
                    c: mean(s for r, s in zip(batch, scores) if r["color"] == c)
                    for c in "wb"
                },
            )
            for role in ("us", "them"):
                n, nodes, sec = map(sum, zip(*(g[role] for g in batch)))
                info[role] = dict(nodes=nodes / n, ms=1000 * sec / n, nps=nodes / sec)
        data[mode] = info
    return data


def run(folder, jobs):
    global root, index, pool
    root = folder
    cfg = json.loads((root / "run.json").read_text())
    kind = cfg["search_config"]
    items = tasks(kind)
    assert cfg["binary_sha"] == archive.digest(Path("build/b0"))
    assert cfg["source_sha"] == archive.digest(Path("freeze.sha256"))
    split = "train" if items[0][1] == "self" else "dev"
    file = Path("pools") / (split + ".jsonl")
    assert archive.digest(file) == cfg["pool_sha"]
    pool = [json.loads(s) for s in file.read_text().splitlines()]
    index = archive.merge(root)
    q = mp.Queue()
    cpus = slots()
    width = 2 if split == "dev" else 1
    for i in range(jobs):
        q.put(cpus[i * width : i * width + width])
    with mp.Pool(jobs, initializer=init, initargs=(q,)) as workers:
        rows = [r for group in workers.imap_unordered(validate, items) for r in group]
    result = summarize(rows)
    assert len(rows) == len(items) * (1 if split == "train" else 2)
    assert len(set(r["family_id"] for r in rows)) == (
        64 if kind == "ladder" else len(items)
    )
    summary = dict(
        run=root.name,
        index=archive.digest(root / "index.json"),
        games=len(rows),
        report=result,
        plies=sum(r["plies"] for r in rows),
        replay="complete search" if kind not in ("timed", "smoke") else "clock+referee",
    )
    print(json.dumps(summary), flush=True)
    archive.durable(root / "pass.json", archive.encoded(summary))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("jobs", type=int)
    args = ap.parse_args()
    run(args.folder, args.jobs)

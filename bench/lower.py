"""Exploratory calibration only after saturation of the top two M1 tiers."""

import multiprocessing as mp
import os, json, socket, random
from pathlib import Path
from bench import batch, archive
from bench.match import play
from bench.check import summarize


def match(task):
    tier, i = task
    op = pool[i]
    pair = f"{tier}-{i:02d}"
    colors = list("wb")
    random.Random(op["seed"]).shuffle(colors)
    games = [play(op, pair, c, tier, batch.cores) for c in colors]
    archive.publish(root, socket.gethostname(), pair, games)
    rows = []
    for g, c in zip(games, colors):
        again = play(op, pair, c, tier, batch.cores)
        for game in (g, again):
            assert not any(game["exit"]) and "failure" not in game
        assert g["moves"] == again["moves"] and g["result"] == again["result"]
        assert [t["nodes"] for t in g["trace"]] == [t["nodes"] for t in again["trace"]]
        row = dict(
            mode=tier,
            color=c,
            plies=len(g["trace"]),
            reason=g["reason"],
            family_id=g["family_id"],
            wdl="D"
            if g["result"] == "1/2-1/2"
            else ("W" if (g["result"] == "1-0") == (c == "w") else "L"),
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
        rows.append(row)
    return rows


if __name__ == "__main__":
    base = Path(os.environ["M"])
    parent = json.loads((base / "ladder2" / "pass.json").read_text())
    assert all(parent["report"][tier]["score"] == 0 for tier in ("10000", "100000"))
    root = base / "lower"
    pool = [json.loads(s) for s in Path("pools/dev.jsonl").read_text().splitlines()]
    items = [(tier, i) for i in range(64) for tier in ("100", "300")]
    archive.create(
        root,
        dict(
            expected=[f"{tier}-{i:02d}" for tier, i in items],
            colors=["b", "w"],
            source_sha=archive.digest(Path("freeze.sha256")),
            runner=archive.digest(Path(__file__)),
            parent=parent["index"],
        ),
    )
    q = mp.Queue()
    cpus = batch.slots()
    for i in range(40):
        q.put(cpus[2 * i : 2 * i + 2])
    with mp.Pool(40, initializer=batch.init, initargs=(q,)) as p:
        rows = [r for pair in p.imap_unordered(match, items) for r in pair]
    assert len(archive.merge(root)) == 128
    summary = summarize(rows)
    archive.durable(root / "pass.json", archive.encoded(summary))
    print(json.dumps(summary))

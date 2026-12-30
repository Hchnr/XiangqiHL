"""Cross-check the pilot denominator and aggregate both acceptance and compute costs."""

import argparse
from collections import Counter
from pathlib import Path
import json
from bench.archive import read, digest


def wilson(x, n):
    z = 1.96
    mid = x + z * z / 2
    half = z * (x * (1 - x / n) + z * z / 4) ** 0.5
    return [round((mid + sign * half) / (n + z * z), 5) for sign in (-1, 1)]


def themes(root):
    cfg = json.loads((root / "run.json").read_text())
    ix = json.loads((root / "index.json").read_text())
    assert len(ix) == 256 and set(ix) == set(cfg["expected"])
    counts = Counter()
    families = Counter()
    reviews = []
    total = controls = 0
    for pair, idx in ix.items():
        meta, records = read(root, root / idx["path"])
        assert meta["sha256"] == idx["sha256"] and pair == meta["pair_id"]
        record = records[0]
        rows = record["observations"]
        total += len(rows)
        controls += len(record["controls"])
        assert Counter(t for row in rows for t in row["theme"]) == record["counts"]
        counts.update(record["counts"])
        families.update(record["counts"].keys())
        reviews += record["reviews"]
    summary = dict(
        positions=total,
        counts=dict(counts),
        families=dict(families),
        control_phases=controls,
    )
    for theme in ("guard", "cannon"):
        sample = [r for r in reviews if r["theme"] == theme]
        assert len(sample) == families[theme]
        n = sum(r["stable"] for r in sample)
        misses = sum(r["missed"] for r in sample)
        recover = sum(r["recoverable"] for r in sample)
        nodes = sum(p["nodes"] for r in sample for p in r["probes"])
        summary[theme] = dict(
            scored=n,
            interval=wilson(n, 256),
            opportunities_per_1000=counts[theme] * 1000 / 256,
            missed=misses,
            recoverable=recover,
            errors_per_1000=recover * 1000 / 256,
            full=sum(r["full"] for r in sample),
            cost_seconds=sum(r["cost_us"] for r in sample) / 1e6,
            nodes=nodes,
            major=sum(r["observed_major"] for r in sample),
            probe_count=sum(len(r["probes"]) for r in sample),
        )
    return summary


def report(folder):
    results = {}
    for kind, n in zip(
        ["smoke", "pilot2", "rest2", "timed2", "ladder2"], [20, 256, 1744, 32, 512]
    ):
        path = folder / kind
        summary = json.loads((path / "pass.json").read_text())
        assert summary["index"] == digest(path / "index.json") and summary["games"] == n
        results[kind] = summary
    pilot = json.loads((folder / "themes.json").read_text())
    assert pilot["positions"] == results["pilot2"]["plies"]
    results["themes"] = pilot
    curves = {}
    for node in (2, 3):
        rows = [
            json.loads(s)
            for s in (folder / f"curve{node}.jsonl").read_text().splitlines()
        ]
        assert [r["jobs"] for r in rows] == [8, 16, 32, 64] and not any(
            r["timeouts"] for r in rows
        )
        for row in rows:
            assert len(row.pop("games")) == row["jobs"]
            row.pop("cpus")
        curves[str(node)] = rows
    results["curves"] = curves
    deep = [json.loads(s) for s in (folder / "deep.jsonl").read_text().splitlines()]
    assert Counter((r["stage"], r["depth"]) for r in deep) == {
        ("opening", 4): 4,
        ("middle", 4): 4,
        ("end", 4): 4,
        ("end", 5): 4,
    }
    results["perft"] = dict(
        rows=len(deep),
        edges=sum(len(r["branches"]) for r in deep),
        leaves=sum(r["total"] for r in deep),
    )
    assert "PASS M0 v0.0.2" in (folder / "regression2.log").read_text()
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--themes", action="store_true")
    a = ap.parse_args()
    print(
        json.dumps(
            themes(a.folder / "themes") if a.themes else report(a.folder),
            ensure_ascii=False,
            indent=2,
        )
    )

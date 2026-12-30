"""Export measured integer deltas or reconstruct a UCI profile without NumPy."""

import argparse
import json
from pathlib import Path
from bench.archive import encoded, digest, durable
from learn.model import initial, identity
from learn.run import load

DEFAULT = Path(__file__).resolve().parents[1] / "models" / "hl100"


def restore(folder):
    versions = {0: initial()}
    for line in (folder / "profiles.jsonl").read_text().splitlines():
        spec = json.loads(line)
        if spec["id"] != len(versions):
            raise ValueError("missing or duplicate round")
        profile = versions[spec["parent"]].copy()
        for i, w in spec["set"]:
            profile[i] = w
        if identity(profile) != spec["sha"]:
            raise ValueError("bad model digest")
        versions[spec["id"]] = profile
    return versions


def model_bytes(v):
    return (" ".join(map(str, v)) + "\n").encode()


def export(root, folder):
    audits = json.loads((root / "audit.json").read_bytes())
    winner = json.loads((root / "series/winner.json").read_bytes())
    if audits["winner"] != winner["id"] or len(audits["rounds"]) != 100:
        raise ValueError("incomplete audit")
    profiles = {0: initial()}
    rows = []
    for i, entry in enumerate(audits["rounds"], 1):
        sub = root / f"series/r{i:03}"
        r = load(sub)
        if digest(sub / "round.json") != entry["manifest"] or entry["sha"] != r["sha"]:
            raise ValueError("archive changed after replay")
        v = r["candidate"]["v"]
        before = profiles[r["parent"]]
        profiles[i] = v
        delta = [[k, x] for k, x in enumerate(v) if before[k] != x]
        assert len(delta) == r["proposal"]["changed"] > 0
        rows.append(encoded(dict(id=i, parent=r["parent"], sha=r["sha"], set=delta)))
    folder.mkdir(parents=True)
    durable(folder / "profiles.jsonl", b"\n".join(rows) + b"\n")
    assert profiles == restore(folder) and winner["v"] == profiles[winner["id"]]
    durable(folder / "selected.txt", model_bytes(winner["v"]))
    durable(folder / "no_fit.txt", model_bytes(winner["manual"]))
    print("selected", winner["id"], identity(winner["v"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=DEFAULT)
    args = ap.add_mutually_exclusive_group(required=True)
    args.add_argument("--export", type=Path)
    args.add_argument("--round", type=int, choices=range(101))
    a = ap.parse_args()
    if a.export:
        export(a.export, a.folder)
    else:
        print(*restore(a.folder)[a.round])

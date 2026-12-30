"""Verify and export the measured R096 descendants, including rejected trials."""

import argparse
import json
from pathlib import Path

from bench.archive import digest, durable, encoded
from bench.profiles import model_bytes
from hl.layout import initial, variant_id
from learn.run import load

DEFAULT = Path(__file__).resolve().parents[1] / "models/hl200"


def restore(folder=DEFAULT):
    versions = {96: initial()}
    seen = {variant_id(versions[96])}
    incumbent = 96
    for n, line in enumerate((folder / "profiles.jsonl").read_text().splitlines(), 101):
        item = json.loads(line)
        if item["id"] != n or item["parent"] != incumbent:
            raise ValueError("lineage")
        v = versions[incumbent].copy()
        for j, x in item["set"]:
            if not 0 <= j < len(v) or v[j] == x:
                raise ValueError("invalid delta")
            v[j] = x
        if variant_id(v) != item["sha"] or item["sha"] in seen:
            raise ValueError("profile digest")
        seen.add(item["sha"])
        versions[n] = v
        if item["kept"]:
            incumbent = n
    if len(versions) != 101:
        raise ValueError("incomplete season")
    return versions, incumbent


def audited(root):
    audit = json.loads((root / "audit.json").read_bytes())
    if len(audit["rounds"]) != 100 or audit["games"] != 16000:
        raise ValueError("incomplete audit")
    runs = []
    for n, a in enumerate(audit["rounds"], 101):
        path = root / f"series/r{n}"
        r = load(path)
        if (
            n != r["n"]
            or n != a["n"]
            or digest(path / "round.json") != a["manifest"]
            or r["sha"] != a["sha"]
        ):
            raise ValueError("round changed")
        runs.append(r)
    return runs, audit


def export(root, folder):
    runs, audit = audited(root)
    w = json.loads((root / "series/winner.json").read_bytes())
    versions = {96: initial()}
    out = []
    for r in runs:
        v = r["candidate"]["v"]
        values = [
            [i, b]
            for i, (a, b) in enumerate(zip(versions[r["parent"]], v, strict=True))
            if a != b
        ]
        if len(values) != r["changed"]:
            raise ValueError("delta size")
        versions[r["n"]] = v
        out.append(
            encoded(
                dict(
                    id=r["n"],
                    parent=r["parent"],
                    recipe=r["recipe"],
                    kept=r["kept"],
                    sha=r["sha"],
                    set=values,
                )
            )
        )
    folder.mkdir(parents=True)
    durable(folder / "profiles.jsonl", b"\n".join(out) + b"\n")
    decoded, incumbent = restore(folder)
    if (
        versions != decoded
        or audit["winner"] != incumbent
        or w["id"] != incumbent
        or w["v"] != decoded[incumbent]
    ):
        raise ValueError("wrong finalist")
    for name, k in [("selected", "v"), ("control", "manual")]:
        durable(folder / f"{name}.txt", model_bytes(w[k]))
    print(incumbent, variant_id(w["v"]), variant_id(w["manual"]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=DEFAULT)
    task = p.add_mutually_exclusive_group(required=True)
    task.add_argument("--export", type=Path)
    task.add_argument("--round", type=int, choices=[96, *range(101, 201)])
    a = p.parse_args()
    if a.export:
        export(a.export, a.folder)
    else:
        print(*restore(a.folder)[0][a.round])

"""Read-only verification of a previously completed M1 archive."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
from bench.archive import digest, read
from bench.report import report, themes


def check_one(job):
    root, pair, entry, colors = job
    meta, games = read(root, root / entry["path"])
    assert meta["pair_id"] == pair and entry["sha256"] == meta["sha256"]
    assert sorted(g["color"] for g in games) == colors
    assert len({g["family_id"] for g in games}) == 1
    assert all(
        g["pair_id"] == pair and not g.get("failure") and not any(g.get("exit", []))
        for g in games
    )
    return len(games)


def verify(folder):
    if not __debug__:
        raise RuntimeError("enable assertions")
    for row in (folder / "openings.sha256").read_text().splitlines():
        sha, path = row.split()
        assert digest(folder / path) == sha
    data = report(folder)
    assert data == json.loads((folder / "summary.json").read_text())
    assert themes(folder / "themes") == data["themes"]
    for key in ("smoke", "ladder2", "timed2", "pilot2", "rest2", "themes", "lower"):
        root = folder / key
        if key == "lower" and not root.exists():
            continue
        cfg = json.loads((root / "run.json").read_text())
        index = json.loads((root / "index.json").read_text())
        assert cfg["run_id"] == key and sorted(cfg["expected"]) == sorted(index)
        paths = {
            str(p.parent.relative_to(root))
            for p in root.glob("*/*/manifest.json")
            if not p.parent.name.startswith(".")
        }
        assert paths == {v["path"] for v in index.values()}, (
            f"new or missing attempt {key}"
        )
        if key in data and key != "themes":
            assert cfg["binary_sha"] == digest(Path("build/b0"))
        with ThreadPoolExecutor(16) as p:
            count = sum(
                p.map(
                    check_one, ((root, k, v, cfg["colors"]) for k, v in index.items())
                )
            )
        if key == "lower":
            extra = json.loads((root / "pass.json").read_text())
            assert sum(x["games"] for x in extra.values()) == count == 256
        elif key == "themes":
            assert count == 256
        else:
            assert count == data[key]["games"]
        print(key, count, flush=True)
    print("PASS M1 v0.0.3")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    verify(ap.parse_args().folder)

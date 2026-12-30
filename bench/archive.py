"""One publisher per attempt. Only complete, matching pairs enter the index."""

import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def durable(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def encoded(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def create(root, settings):
    root.mkdir()
    durable(root / "run.json", encoded(dict(settings, run_id=root.name)))
    sync_dir(root)


def publish(root, node, pair, games):
    parent = root / node
    parent.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=parent, prefix=".pending-"))
    file = tmp / "games.json.gz"
    durable(file, gzip.compress(encoded(games), compresslevel=2, mtime=0))
    durable(
        tmp / "manifest.json",
        encoded(
            dict(
                pair_id=pair,
                run_id=root.name,
                config=digest(root / "run.json"),
                sha256=digest(file),
            )
        ),
    )
    sync_dir(tmp)
    dest = parent / (pair + "-" + tmp.name[9:])
    tmp.rename(dest)
    sync_dir(parent)
    return dest


def read(root, folder):
    meta = json.loads((folder / "manifest.json").read_bytes())
    file = folder / "games.json.gz"
    if (
        meta["run_id"] != root.name
        or meta["config"] != digest(root / "run.json")
        or digest(file) != meta["sha256"]
    ):
        raise ValueError(f"bad digest {folder}")
    return meta, json.loads(gzip.decompress(file.read_bytes()))


def merge(root):
    cfg = json.loads((root / "run.json").read_bytes())
    pending = set(cfg["expected"])
    index = {}
    for path in sorted(root.glob("*/*/manifest.json")):
        if path.parent.name.startswith("."):
            continue
        meta, games = read(root, path.parent)
        pair = meta["pair_id"]
        if pair not in cfg["expected"]:
            raise ValueError("unexpected pair")
        if (
            sorted(g["color"] for g in games) != cfg["colors"]
            or any(g["pair_id"] != pair for g in games)
            or len({g["family_id"] for g in games}) != 1
        ):
            raise ValueError("incomplete pair")
        if pair in index and meta["sha256"] != index[pair]["sha256"]:
            raise ValueError(f"conflicting attempts, quarantine {pair}")
        pending.discard(pair)
        if pair in index:
            continue
        index[pair] = dict(
            path=str(path.parent.relative_to(root)), sha256=meta["sha256"]
        )
    if pending:
        raise ValueError(f"missing {len(pending)} pairs")
    out = encoded(index)
    if (root / "index.json").exists():
        if (root / "index.json").read_bytes() != out:
            raise ValueError("late change")
    else:
        durable(root / "index.json", out)
    return index

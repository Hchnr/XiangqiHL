"""Paired external calibration, using only the post-R595 target openings."""

import argparse
import fcntl
import gzip
import json
import os
from functools import partial
from hashlib import sha256
from multiprocessing import Pool, Queue
from pathlib import Path

from bench import batch
from bench.archive import digest
from hl.layout import SIZE
from learn.duel import aggregate, score
from tests.pikafish import HASHES
from tools.confirm600 import BUILD_SHA, CLOCK, NODES, paired_diff, pieces_of, write_once
from tune.challenge import VERSIONS
from tune.openings import (
    CAPTURES_SHA,
    PROBE_SHA,
    QDEPTH_SHA,
    RELABEL_SHA,
    SHA,
    SIZES,
    TEMPO_SHA,
    WINDOW_SHA,
)
from tune.recipes import PARENT, S46, S70, S156, S225, S244, S259, S266, V15, read
from tune.timed import NAMES, ROLES, verify, work

BUDGET = "300"
CHALLENGE = ["S70", "Trial"]
WINDOW = ["S156", "S70"]
RELABEL = ["S225", "S156"]
TEMPO = ["S244", "S225"]
QDEPTH = ["S259", "S225"]
CAPTURES = ["S266", "S259"]
WINDOW_SIZE = SIZE + 8 + 588 + 225 + 1
ENGINE_NAMES = {
    **NAMES,
    "S70": VERSIONS[SIZE + 6],
    "S156": VERSIONS[WINDOW_SIZE],
    "S225": VERSIONS[WINDOW_SIZE],
    "S244": VERSIONS[V15 + 1],
    "S259": VERSIONS[V15 + 1],
    "S266": VERSIONS[V15 + 1],
}


def summarize(ops, records, roles=ROLES):
    result, values = {}, []
    families = [op["family_id"] for op in ops]
    for role in roles:
        pairs, files = zip(*records[role])
        if [p["family"] for p in pairs] != families:
            raise ValueError("unpaired external comparison")
        if any("failure" in g for p in pairs for g in p["games"]):
            raise ValueError("fault during calibration")
        values.append(
            [sum(score(g, i) for i, g in enumerate(p["games"])) / 2 for p in pairs]
        )
        result[role] = dict(**aggregate(pairs), files=list(files))
    result["difference"] = paired_diff(*values, pieces_of(ops))
    return result


def init_worker(queue):
    cpu = queue.get()
    os.sched_setaffinity(0, {cpu})
    batch.cores = [cpu, cpu]  # Alternating turns, fixed-node search.


def compact(pair, sha, key):
    if any("failure" in g for g in pair["games"]):
        raise RuntimeError(f"inspect failed pair {key}")
    # Keep full traces on disk. The parent only needs results and real moves.
    games = [dict(result=g["result"], moves=g["moves"]) for g in pair["games"]]
    return dict(family=pair["family"], games=games), sha


def replay(task, *, role="Trial"):
    """Old pairs are strictly read-only. work would play a missing one."""
    i, op, source, expected = task
    key = f"{role}-{i:03}"
    raw = (source / f"{key}.gz").read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"changed pair {key}")
    games = json.loads(gzip.decompress(raw))
    pair = verify(op, key, games, roles=[role, "pika"], mode=BUDGET)
    return compact(pair, expected, key)


def family(task, *, roles=ROLES):
    i, op, dest, commands, expected = task
    result = {}
    for role in roles[:: 1 if i % 2 == 0 else -1]:
        key = f"{role}-{i:03}"
        if expected is not None and expected[role] != digest(dest / f"{key}.gz"):
            raise ValueError(f"changed pair {key}")
        pair, sha = work(
            (op, key, dest, commands),
            roles=[role, "pika"],
            mode=BUDGET,
            names=ENGINE_NAMES,
        )
        result[role] = compact(pair, sha, key)
    return result


def reference_inputs(root, challenge):
    old = root / "calibration"
    if old.resolve() == (challenge / "calibration").resolve():
        raise ValueError("challenge requires a separate calibration directory")
    model = Path("models/dev595/s70.txt").resolve()
    control = Path("models/dev595/s46.txt").resolve()
    read(model, S70, SIZE + 6)
    read(control, S46, SIZE + 4)
    clock = challenge / "challenge/manifest.json"
    paths = [model, control, clock, old / "manifest.json", old / "report.json"]
    frozen = [digest(p) for p in paths]
    binding = json.loads(clock.read_bytes())
    if (
        binding["slot"] != 70
        or binding["roles"] != ["S70", "S46"]
        or binding["clock"] != list(CLOCK)
        or binding["model"] != S70
        or binding["parent"] != S46
        or binding["pools"] != PROBE_SHA
        or binding["files"][1:3] != frozen[:2]
    ):
        raise ValueError("wrong S70 challenge binding")
    # A fresh rerun gets different timing fields and archive hashes. Check
    # its provenance, then pin both reference files in the new manifest.
    config = json.loads(paths[-2].read_bytes())
    previous = json.loads((root / "timed/manifest.json").read_bytes())
    if (
        previous.get("model") != S46
        or previous.get("parent") != PARENT
        or previous.get("pools") != SHA
        or len(config.get("files", [])) != 4
        or config["files"] != previous["files"][:4]
        or config["files"][1] != BUILD_SHA
    ):
        raise ValueError("changed reference calibration")
    trial = json.loads(paths[-1].read_bytes())["Trial"]
    if (
        config["files"][2] != frozen[1]
        or config["roles"] != ROLES
        or config["pika"] != HASHES
        or config["pools"] != SHA
        or config["nodes"] != [NODES, int(BUDGET)]
        or config["families"] != len(trial["files"])
        or len(trial["files"]) != SIZES["target"]
    ):
        raise ValueError("wrong reference calibration")
    return paths, frozen, trial, binding["files"][0]


def challenge_inputs(root, challenge, binary):
    paths, frozen, trial, build = reference_inputs(root, challenge)
    if digest(binary) != build:
        raise ValueError("wrong S70 challenge binding")
    return [binary, *paths], [build, *frozen], trial


def calibration_manifest(files, roles):
    return dict(
        files=files,
        pika=HASHES,
        pools=SHA,
        roles=roles,
        nodes=[NODES, int(BUDGET)],
        families=SIZES["target"],
    )


def timed_inputs(
    current, previous, roles, identity, parent, pools, *, size=WINDOW_SIZE
):
    """Bind the timed opponent by name, preserving the archived file order."""
    role = roles[0]
    model = Path(f"models/dev595/{role.lower()}.txt").resolve()
    control = Path(f"models/dev595/{roles[1].lower()}.txt").resolve()
    read(model, identity, size)
    clock = current / "challenge/manifest.json"
    paths = [model, *previous, clock, current / "challenge/trial.txt"]
    frozen = [digest(p) for p in paths]
    binding = json.loads(clock.read_bytes())
    if (
        binding["slot"] != int(role[1:])
        or binding["roles"] != roles
        or binding["names"] != {r: ENGINE_NAMES[r] for r in roles}
        or binding["clock"] != list(CLOCK)
        or binding["model"] != identity
        or binding["parent"] != parent
        or binding["pools"] != pools
        or binding["files"][1:3] != [frozen[0], frozen[paths.index(control)]]
        or frozen[-1] != frozen[0]
    ):
        raise ValueError(f"wrong {role} challenge binding")
    return paths, frozen, binding["files"][0]


def prior_calibration(directory, files, roles):
    source = directory / "calibration"
    config = source / "manifest.json"
    if json.loads(config.read_bytes()) != calibration_manifest(files, roles):
        raise ValueError(f"changed {roles[0]} calibration")
    return config, source / "report.json"


def window_reference(root, prior, window):
    """Validate the S156 chain without needing earlier executables on disk."""
    if len({(d / "calibration").resolve() for d in (root, prior, window)}) != 3:
        raise ValueError("S156 requires separate calibration directories")
    old, hashes, trial, build = reference_inputs(root, prior)
    config, report = prior_calibration(prior, [build, *hashes], CHALLENGE)
    base = Path("models/hl600/selected.txt").resolve()
    read(base, PARENT)
    baseline = json.loads((root / "calibration/manifest.json").read_bytes())
    if baseline["files"][3] != digest(base):
        raise ValueError("changed R595 model")
    first = json.loads((root / "calibration/report.json").read_bytes())
    second = json.loads(report.read_bytes())
    if second["Trial"] != trial or any(
        len(row["files"]) != SIZES["target"] for row in (first["R595"], second["S70"])
    ):
        raise ValueError("unpaired S70 calibration")
    previous = [*old, base, root / "timed/manifest.json", config, report]
    paths, frozen, build = timed_inputs(window, previous, WINDOW, S156, S70, WINDOW_SHA)
    return paths, frozen, build, first, second


def window_inputs(root, prior, window, binary):
    paths, frozen, build, first, second = window_reference(root, prior, window)
    if digest(binary) != build:
        raise ValueError("wrong S156 challenge binding")
    return [binary, *paths], [build, *frozen], first, second


def relabel_reference(root, prior, window, relabel):
    """Validate the S225 chain without requiring the old executables."""
    if (
        len({(d / "calibration").resolve() for d in (root, prior, window, relabel)})
        != 4
    ):
        raise ValueError("S225 requires separate calibration directories")
    old, hashes, build, first, second = window_reference(root, prior, window)
    config, report = prior_calibration(window, [build, *hashes], WINDOW)
    third = json.loads(report.read_bytes())
    if third["S70"] != second["S70"] or len(third["S156"]["files"]) != SIZES["target"]:
        raise ValueError("unpaired S156 calibration")
    pool = relabel / "pools.json"
    if digest(pool) != RELABEL_SHA:
        raise ValueError("wrong S225 opening pool")
    previous = [*old, config, report, pool]
    paths, frozen, build = timed_inputs(
        relabel, previous, RELABEL, S225, S156, RELABEL_SHA
    )
    return paths, frozen, build, first, second, third


def relabel_inputs(root, prior, window, relabel, binary):
    paths, frozen, build, *history = relabel_reference(root, prior, window, relabel)
    if digest(binary) != build:
        raise ValueError("wrong S225 challenge binding")
    return [binary, *paths], [build, *frozen], *history


def _v16_inputs(root, prior, window, relabel, binary, directories):
    """Replay calibrations in order. Timed opponents need not be consecutive."""
    stages = (
        (TEMPO, S244, S225, TEMPO_SHA),
        (QDEPTH, S259, S225, QDEPTH_SHA),
        (CAPTURES, S266, S259, CAPTURES_SHA),
    )
    paths, frozen, build, *history = relabel_reference(root, prior, window, relabel)
    seen = {(d / "calibration").resolve() for d in (root, prior, window, relabel)}
    source, previous = relabel, RELABEL
    for current, (roles, model, parent, pool_sha) in zip(
        directories, stages[: len(directories)], strict=True
    ):
        dest = (current / "calibration").resolve()
        if dest in seen:
            raise ValueError(f"{roles[0]} requires separate calibration directories")
        seen.add(dest)
        config, report = prior_calibration(source, [build, *frozen], previous)
        data = json.loads(report.read_bytes())
        player, control = previous
        if (
            data[control] != history[-1][control]
            or len(data[player]["files"]) != SIZES["target"]
        ):
            raise ValueError(f"unpaired {player} calibration")
        history.append(data)
        pool = current / "pools.json"
        if digest(pool) != pool_sha:
            raise ValueError(f"wrong {roles[0]} opening pool")
        paths, frozen, build = timed_inputs(
            current,
            [*paths, config, report, pool],
            roles,
            model,
            parent,
            pool_sha,
            size=V15 + 1,
        )
        source, previous = current, roles
    if digest(binary) != build:
        raise ValueError(f"wrong {roles[0]} challenge binding")
    return [binary, *paths], [build, *frozen], *history


def tempo_inputs(root, prior, window, relabel, tempo, binary):
    return _v16_inputs(root, prior, window, relabel, binary, [tempo])


def qdepth_inputs(root, prior, window, relabel, tempo, qdepth, binary):
    return _v16_inputs(root, prior, window, relabel, binary, [tempo, qdepth])


def captures_inputs(root, prior, window, relabel, tempo, qdepth, captures, binary):
    return _v16_inputs(root, prior, window, relabel, binary, [tempo, qdepth, captures])


def run(
    root,
    trial,
    parent,
    cpus,
    *,
    challenge=None,
    window=None,
    relabel=None,
    tempo=None,
    qdepth=None,
    captures=None,
):
    choices = (challenge, window, relabel, tempo, qdepth, captures)
    if sum(mode is not None for mode in choices) > 1:
        raise ValueError("choose only one calibration mode")
    if (
        not cpus
        or len(cpus) != len(set(cpus))
        or not set(cpus) <= os.sched_getaffinity(0)
    ):
        raise ValueError("choose distinct available CPUs for fixed-node play")
    pk = Path(os.environ["PK"]).resolve()
    raw = (root / "pools.json").read_bytes()
    if sha256(raw).hexdigest() != SHA or any(
        digest(pk / name) != sha for name, sha in HASHES.items()
    ):
        raise ValueError("wrong external engine or opening pools")
    ops = json.loads(raw)["target"]
    if len(ops) != SIZES["target"]:
        raise ValueError("incomplete target pool")
    references, reports = {}, []
    modes = (
        (window, window_inputs, WINDOW),
        (relabel, relabel_inputs, RELABEL),
        (tempo, tempo_inputs, TEMPO),
        (qdepth, qdepth_inputs, QDEPTH),
        (captures, captures_inputs, CAPTURES),
    )
    selected = next((spec for spec in modes if spec[0] is not None), None)
    if selected is not None:
        chain, inputs, roles = selected
        paths, frozen, *history = inputs(root, *chain, trial)
        previous_roles = (ROLES, CHALLENGE, WINDOW, RELABEL, TEMPO, QDEPTH)[: len(chain)]
        reports = list(zip(previous_roles, history, strict=True))
        for source, (players, data) in zip((root, *chain[:-1]), reports, strict=True):
            # Later reports repeat the control statistics. The game files
            # always live in the first archive for each player.
            for role in players:
                references.setdefault(role, (source / "calibration", data[role]))
        dest = chain[-1] / "calibration"
        active = [roles[0]]
        commands = {roles[0]: [str(trial), "--model", str(paths[1])]}
    elif challenge is None:
        a = Path("models/dev595/s46.txt").resolve()
        b = Path("models/hl600/selected.txt").resolve()
        read(a, S46, SIZE + 4)
        read(b, PARENT)
        paths = [trial, parent, a, b]
        frozen = [digest(p) for p in paths]
        binding = json.loads((root / "timed/manifest.json").read_bytes())
        if (
            frozen[1] != BUILD_SHA
            or frozen != binding["files"][:4]
            or binding["model"] != S46
        ):
            raise ValueError("wrong engines or models")
        dest = root / "calibration"
        roles = active = ROLES
        commands = dict(
            Trial=[str(trial), "--model", str(a)], R595=[str(parent), "--model", str(b)]
        )
    else:
        paths, frozen, reference = challenge_inputs(root, challenge, trial)
        dest = challenge / "calibration"
        roles, active = CHALLENGE, ["S70"]
        references["Trial"] = (root / "calibration", reference)
        commands = dict(S70=[str(trial), "--model", str(paths[1])])
    dest.mkdir(exist_ok=True)
    with (dest / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = dest / "manifest.json"
        if not manifest.exists() and (
            any(dest.glob("*.gz")) or (dest / "report.json").exists()
        ):
            raise ValueError("missing calibration manifest")
        write_once(manifest, calibration_manifest(frozen, roles))
        records = {role: [] for role in roles}
        report = dest / "report.json"
        previous = json.loads(report.read_bytes()) if report.exists() else None
        queue = Queue()
        for cpu in cpus:
            queue.put(cpu)
        tasks = []
        for i, op in enumerate(ops):
            expected = (
                None
                if previous is None
                else {role: previous[role]["files"][i] for role in active}
            )
            tasks.append((i, op, dest, commands, expected))
        with Pool(len(cpus), initializer=init_worker, initargs=(queue,)) as pool:
            for role, (source, reference) in references.items():
                jobs = [
                    (i, op, source, reference["files"][i]) for i, op in enumerate(ops)
                ]
                records[role] = pool.map(partial(replay, role=role), jobs, chunksize=1)
                pairs, files = zip(*records[role])
                if dict(**aggregate(pairs), files=list(files)) != reference:
                    raise ValueError("reference results disagree")
            for previous_roles, report_data in reports:
                if summarize(ops, records, previous_roles) != report_data:
                    raise ValueError("reference comparisons disagree")
            worker = partial(family, roles=active)
            for n, row in enumerate(pool.imap(worker, tasks, chunksize=1), 1):
                for role in active:
                    records[role].append(row[role])
                if n % 8 == 0:
                    print(n, "families checked", flush=True)
        if (
            frozen != [digest(p) for p in paths]
            or digest(root / "pools.json") != SHA
            or any(digest(pk / name) != sha for name, sha in HASHES.items())
        ):
            raise ValueError("input changed during calibration")
        if any(
            digest(source / f"{role}-{i:03}.gz") != sha
            for role, (source, reference) in references.items()
            for i, sha in enumerate(reference["files"])
        ):
            raise ValueError("reference pair changed during calibration")
        result = summarize(ops, records, roles)
        write_once(report, result)
        print(
            {k: {x: y for x, y in v.items() if x != "files"} for k, v in result.items()}
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trial", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--parent", type=Path, default=Path("build/6/b0"))
    mode.add_argument(
        "--challenge",
        type=Path,
        help="S70 challenge root for comparison against archived S46",
    )
    mode.add_argument(
        "--window",
        type=Path,
        nargs=2,
        metavar=("S70_ROOT", "S156_ROOT"),
        help="play only S156 after replaying archived S46, R595 and S70",
    )
    mode.add_argument(
        "--relabel",
        type=Path,
        nargs=3,
        metavar=("S70_ROOT", "S156_ROOT", "S225_ROOT"),
        help="play only S225 after replaying archived S46, R595, S70 and S156",
    )
    mode.add_argument(
        "--tempo",
        type=Path,
        nargs=4,
        metavar=("S70_ROOT", "S156_ROOT", "S225_ROOT", "S244_ROOT"),
        help="play only S244 after replaying archived R595 through S225",
    )
    mode.add_argument(
        "--qdepth",
        type=Path,
        nargs=5,
        metavar=("S70_ROOT", "S156_ROOT", "S225_ROOT", "S244_ROOT", "S259_ROOT"),
        help="play only S259 against Pikafish after replaying R595 through S244",
    )
    mode.add_argument(
        "--captures",
        type=Path,
        nargs=6,
        metavar=(
            "S70_ROOT", "S156_ROOT", "S225_ROOT", "S244_ROOT", "S259_ROOT", "S266_ROOT"
        ),
        help="play only S266 against Pikafish after replaying R595 through S259",
    )
    parser.add_argument("--cpu", type=int, required=True, nargs="+")
    args = parser.parse_args()
    run(
        args.root.resolve(),
        args.trial.resolve(),
        args.parent.resolve(),
        args.cpu,
        challenge=args.challenge.resolve() if args.challenge else None,
        window=tuple(p.resolve() for p in args.window) if args.window else None,
        relabel=tuple(p.resolve() for p in args.relabel) if args.relabel else None,
        tempo=tuple(p.resolve() for p in args.tempo) if args.tempo else None,
        qdepth=tuple(p.resolve() for p in args.qdepth) if args.qdepth else None,
        captures=tuple(p.resolve() for p in args.captures) if args.captures else None,
    )

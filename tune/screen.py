"""Run or replay a fixed opening slot with a fixed main opponent and R595 anchor."""

import argparse
import gzip
import json
from hashlib import sha256
from multiprocessing import Pool
from string import hexdigits
from pathlib import Path
from typing import Callable, NamedTuple

import xq_native as xq

from arena.referee import Referee
from bench.archive import digest, encoded
from bench.audit_hl import verify_pair
from learn.duel import NODES, aggregate, pair
from learn.model import engine, identity
from learn.run import save
from tune.openings import (
    BALANCE_SHA,
    BALANCE_SIZES,
    BONUS_SHA,
    BONUS_SIZES,
    CAPTURES_SHA,
    CAPTURES_SIZES,
    COMBINED_SHA,
    COMBINED_SIZES,
    CONTEXT_SHA,
    CONTEXT_SIZES,
    CONTINUATION_SHA,
    CONTINUATION_SIZES,
    ENDTEMPO_SHA,
    ENDTEMPO_SIZES,
    EXPOSURE_SHA,
    EXPOSURE_SIZES,
    FOLLOWUP_SHA,
    FOLLOWUP_SIZES,
    FORCING_SHA,
    FORCING_SIZES,
    FORK_SHA,
    FORK_SIZES,
    FRONTIER_SHA,
    FRONTIER_SIZES,
    HORIZON_SHA,
    HORIZON_SIZES,
    PAIRED_SHA,
    PAIRED_SIZES,
    PHASE_SHA,
    PHASE_SIZES,
    PROBE_SHA,
    PROBE_SIZES,
    PROTECT_SHA,
    PROTECT_SIZES,
    QDEPTH_SHA,
    QDEPTH_SIZES,
    QFILTER_SHA,
    QFILTER_SIZES,
    QREPLY_SHA,
    QREPLY_SIZES,
    QTEMPO_SHA,
    QTEMPO_SIZES,
    RELABEL_SHA,
    RELABEL_SIZES,
    RESIDUAL_SHA,
    RESIDUAL_SIZES,
    RETREAT_SHA,
    RETREAT_SIZES,
    ROOT_REDUCTION_SHA,
    ROOT_REDUCTION_SIZES,
    SCALE_SHA,
    SCALE_SIZES,
    SCOUT_SHA,
    SCOUT_SIZES,
    SHA,
    SIZES,
    TEMPO_SHA,
    TEMPO_SIZES,
    WINDOW_SHA,
    WINDOW_SIZES,
    WING_SHA,
    WING_SIZES,
)
from tune.recipes import (
    BALANCE,
    BONUS,
    CAPTURES,
    COMBINED,
    CONTEXT,
    CONTINUATION,
    FOLLOWUPS,
    ENDTEMPO,
    EXPOSURE,
    FORCING,
    FORKS,
    FRONTIER,
    HORIZON,
    NEXT,
    PAIRED,
    PARENT,
    PHASE,
    PROBES,
    PROTECT,
    QDEPTH,
    QFILTER,
    QREPLY,
    QTEMPO,
    RELABEL,
    RESIDUAL,
    RETREAT,
    ROOT_REDUCTION,
    SCALE,
    SCOUT,
    TEMPO,
    WINDOW,
    WING,
    balance_variants,
    bonus_variants,
    capture_variants,
    combined_variants,
    context_variants,
    continuation_variants,
    endtempo_variants,
    exposure_variants,
    followup_variants,
    forcing_variants,
    fork_variants,
    frontier_variants,
    horizon_variants,
    paired_variants,
    parent_sha,
    phase_variants,
    primary,
    probe_variants,
    protect_variants,
    qdepth_variants,
    qfilter_variants,
    qreply_variants,
    qtempo_variants,
    relabel_variants,
    residual_variants,
    retreat_variants,
    root_reduction_variants,
    scale_variants,
    scout_variants,
    tempo_variants,
    variants,
    window_variants,
    wing_variants,
)


class Series(NamedTuple):
    slots: range
    sha: str
    sizes: dict
    models: Callable


# The first pool also holds S00–52. Only S53–67 enter the refinements ranking.
SERIES = {
    "refinements": Series(range(PROBES.start), SHA, SIZES, variants),
    "probes": Series(PROBES, PROBE_SHA, PROBE_SIZES, probe_variants),
    "followups": Series(FOLLOWUPS, FOLLOWUP_SHA, FOLLOWUP_SIZES, followup_variants),
    "frontier": Series(FRONTIER, FRONTIER_SHA, FRONTIER_SIZES, frontier_variants),
    "forcing": Series(FORCING, FORCING_SHA, FORCING_SIZES, forcing_variants),
    "horizon": Series(HORIZON, HORIZON_SHA, HORIZON_SIZES, horizon_variants),
    "context": Series(CONTEXT, CONTEXT_SHA, CONTEXT_SIZES, context_variants),
    "balance": Series(BALANCE, BALANCE_SHA, BALANCE_SIZES, balance_variants),
    "window": Series(WINDOW, WINDOW_SHA, WINDOW_SIZES, window_variants),
    "scale": Series(SCALE, SCALE_SHA, SCALE_SIZES, scale_variants),
    "forks": Series(FORKS, FORK_SHA, FORK_SIZES, fork_variants),
    "paired": Series(PAIRED, PAIRED_SHA, PAIRED_SIZES, paired_variants),
    "phase": Series(PHASE, PHASE_SHA, PHASE_SIZES, phase_variants),
    "combined": Series(COMBINED, COMBINED_SHA, COMBINED_SIZES, combined_variants),
    "scout": Series(SCOUT, SCOUT_SHA, SCOUT_SIZES, scout_variants),
    "retreat": Series(RETREAT, RETREAT_SHA, RETREAT_SIZES, retreat_variants),
    "wing": Series(WING, WING_SHA, WING_SIZES, wing_variants),
    "relabel": Series(RELABEL, RELABEL_SHA, RELABEL_SIZES, relabel_variants),
    "residual": Series(RESIDUAL, RESIDUAL_SHA, RESIDUAL_SIZES, residual_variants),
    "tempo": Series(TEMPO, TEMPO_SHA, TEMPO_SIZES, tempo_variants),
    "bonus": Series(BONUS, BONUS_SHA, BONUS_SIZES, bonus_variants),
    "qdepth": Series(QDEPTH, QDEPTH_SHA, QDEPTH_SIZES, qdepth_variants),
    "captures": Series(CAPTURES, CAPTURES_SHA, CAPTURES_SIZES, capture_variants),
    "continuation": Series(
        CONTINUATION, CONTINUATION_SHA, CONTINUATION_SIZES, continuation_variants
    ),
    "protect": Series(PROTECT, PROTECT_SHA, PROTECT_SIZES, protect_variants),
    "rootreduction": Series(
        ROOT_REDUCTION, ROOT_REDUCTION_SHA, ROOT_REDUCTION_SIZES, root_reduction_variants
    ),
    "qfilter": Series(QFILTER, QFILTER_SHA, QFILTER_SIZES, qfilter_variants),
    "exposure": Series(EXPOSURE, EXPOSURE_SHA, EXPOSURE_SIZES, exposure_variants),
    "qreply": Series(QREPLY, QREPLY_SHA, QREPLY_SIZES, qreply_variants),
    "qtempo": Series(QTEMPO, QTEMPO_SHA, QTEMPO_SIZES, qtempo_variants),
    "endtempo": Series(ENDTEMPO, ENDTEMPO_SHA, ENDTEMPO_SIZES, endtempo_variants),
}


def slot_series(slot):
    for name, spec in SERIES.items():
        if slot in spec.slots:
            return name
    raise ValueError("unknown candidate")


def pool_sha(slot):
    return SERIES[slot_series(slot)].sha


def load_series(root, group):
    spec = SERIES[group]
    raw = (root / "pools.json").read_bytes()
    if sha256(raw).hexdigest() != spec.sha:
        raise ValueError("unexpected opening pool")
    base, recipes = spec.models()
    if group == "refinements":
        recipes = dict(enumerate(recipes))
    if set(recipes) != set(spec.slots):
        raise ValueError("unexpected candidate slots")
    return json.loads(raw), base, recipes


def jobs(pools, slot, candidate, base):
    index = SERIES[slot_series(slot)].slots.index(slot)
    result = []
    for role, width in (("screen", 64), ("anchor", 16)):
        group = pools[role][index * width : (index + 1) * width]
        if len(group) != width:
            raise ValueError("incomplete opening block")
        opponent = primary(slot, base) if role == "screen" else base
        result.extend((op, candidate, opponent, role) for op in group)
    if len({job[0]["family_id"] for job in result}) != len(result):
        raise ValueError("duplicate opening family")
    return result


def summarize(tasks, pairs):
    if len(tasks) != 80:
        raise ValueError("expected 64 screen and 16 anchor pairs")
    for (op, _, _, role), p in zip(tasks, pairs, strict=True):
        if p["family"] != op["family_id"] or p["role"] != role or len(p["games"]) != 2:
            raise ValueError("wrong opening, role or pair size")
    p, a = aggregate(pairs[:64]), aggregate(pairs[64:])
    passed = bool(p["different"] and p["score"] >= 0.546875 and a["score"] >= 0.4375)
    return dict(screen=p, anchor=a, passed=passed)


def verify_record(data, slot, tasks):
    scores = summarize(tasks, data["pairs"])
    expected = dict(i=slot, model=identity(tasks[0][1]), **scores)
    # The initial development run predates the combined CLI. Replaying its
    # moves verifies the search budget even when the header omits it.
    for k in ("i", "model", "screen", "anchor"):
        if data[k] != expected[k]:
            raise ValueError(f"mismatched {k} for experiment {slot}")
    if slot >= NEXT:
        if data.get("parent") != parent_sha(slot) or data.get("anchor_model") != PARENT:
            raise ValueError("wrong primary or R595 binding")
        native = data.get("native", "")
        if (
            not isinstance(native, str)
            or len(native) != 64
            or any(c not in hexdigits for c in native)
            or not {"pools", "nodes", "passed"} <= data.keys()
        ):
            raise ValueError("incomplete screening header")
        for task, p in zip(tasks, data["pairs"], strict=True):
            validate_games(task[0], p, NODES, replay=False)
    for k, value in dict(
        parent=identity(tasks[0][2]),
        anchor_model=PARENT,
        pools=pool_sha(slot),
        nodes=NODES,
        passed=scores["passed"],
        v=tasks[0][1],
    ).items():
        if k in data and data[k] != value:
            raise ValueError(f"mismatched {k} for experiment {slot}")
    return scores


def validate_games(op, pair, budget, *, replay):
    """Check node accounting and optionally use the Python rules for every move."""
    for g in pair["games"]:
        if (
            g["result"] not in {"1-0", "0-1", "1/2-1/2"}
            or not g["moves"]
            or len(g["moves"]) != len(g["trace"])
        ):
            raise ValueError("incomplete game")
        for n, q, depth, _ in g["trace"]:
            if not (
                0 <= q <= n
                and 0 < n <= budget
                and 0 <= depth <= 64
                and (n == budget or depth == 64)
            ):
                raise ValueError("wrong node budget")
        if replay:
            ref = Referee()
            for move in op["moves"] + g["moves"]:
                ref.push(move)
            if ref.state.fen() != g["final"] or ref.verdict()[:2] != (
                g["result"],
                g["reason"],
            ):
                raise ValueError("independent referee disagrees")
    return sum(len(g["moves"]) for g in pair["games"])


def replay_pair(entry):
    task, pair = entry
    return validate_games(task[0], pair, NODES, replay=True)


def run(root, pool, slots, audit, replay=False, resume=False):
    groups = {slot_series(i) for i in slots}
    if len(groups) != 1:
        raise ValueError("expected one series, got empty or mixed opening pools")
    pools, base, recipes = load_series(root, groups.pop())
    for i in slots:
        label, v = recipes[i]
        engine(v)  # Reject unsupported formats before launching worker jobs.
        tasks = jobs(pools, i, v, base)
        path = root / f"pilot{i:02}.gz"
        if audit or replay or (resume and path.exists()):
            data = json.loads(gzip.decompress(path.read_bytes()))
            pairs = data["pairs"]
            scores = verify_record(data, i, tasks)
            counts = pool.map(
                verify_pair if audit else replay_pair,
                list(zip(tasks, pairs, strict=True)),
                chunksize=1,
            )
            print(
                i, "verified" if audit else "replayed", sum(counts), "plies", flush=True
            )
        else:
            if path.exists():
                raise FileExistsError(path)
            pairs = pool.map(pair, tasks, chunksize=1)
            scores = summarize(tasks, pairs)
            data = dict(
                i=i,
                changes=label,
                model=identity(v),
                parent=identity(tasks[0][2]),
                anchor_model=PARENT,
                nodes=NODES,
                pools=pool_sha(i),
                native=digest(Path(xq.__file__)),
                pairs=pairs,
                **scores,
            )
            save(path, gzip.compress(encoded(data), compresslevel=2, mtime=0))
        print(i, label, scores, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("replay requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("slots", nargs="+", type=int)
    parser.add_argument("--workers", type=int, default=4)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--audit", action="store_true", help="repeat the search and replay the games"
    )
    action.add_argument(
        "--replay",
        action="store_true",
        help="check saved games without searching again",
    )
    action.add_argument(
        "--resume",
        action="store_true",
        help="replay existing archives and play only missing candidates",
    )
    args = parser.parse_args()
    with Pool(args.workers) as pool:
        run(args.root, pool, args.slots, args.audit, args.replay, args.resume)

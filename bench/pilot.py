"""Exploratory train split only. Count opportunities before looking at mistakes."""

import json, random, os, socket
import multiprocessing as mp
from collections import Counter
from pathlib import Path
from arena.referee import State, decode, relocate, geometry, reachable, NAMES
from xq_native import Game, Search
from bench import archive
from bench.selfplay import probe
from bench.batch import slots
from bench.protocol import SEED


def cannon(g, b, red, k, legal, only=None):
    """Return the checking move, geometric and legal responses on the same ray."""
    c, r = ("C", "r") if red else ("c", "R")
    for m in legal:
        a, t = decode(m)
        if b[a] != c:
            continue
        ray = geometry(c, t).get(k)
        if not ray:
            continue
        z = relocate(b, a, t, "")
        screen = [s for s in ray if z[s]]
        if len(screen) != 1:
            continue
        geometric = []
        for src, p in enumerate(z):
            if p != r or (only is not None and src != only):
                continue
            for d in ray:
                distance = abs(src % 9 - d % 9) + abs(src // 9 - d // 9)
                if not z[d] and distance >= 3 and reachable(z, src, d):
                    geometric.append(NAMES[src] + NAMES[d])
        if not geometric:
            continue
        g.push(m)
        replies = g.legal() if g.verdict()[0] == "*" else []
        g.pop()
        classes = set()
        for reply in replies:
            x, y = decode(reply)
            classes.add(
                "take"
                if y == t
                else "king"
                if x == k
                else "remove"
                if x == screen[0]
                else "block"
                if y in ray
                else "other"
            )
        valid = sorted(set(replies) & set(geometric))
        yield dict(
            check=m,
            screen=NAMES[screen[0]],
            legal=valid,
            illegal=sorted(set(geometric) - set(valid)),
            responses=sorted(classes),
            n=len(replies),
        )


def identify(g):
    s = State.parse(g.fen())
    b, red = s.board, s.red
    c, r, k = ("c", "R", "K") if red else ("C", "r", "k")
    king = b.index(k)
    moves = sorted(g.legal())
    if len(moves) < 2:
        return
    for ev in cannon(g, b, red, b.index(k.swapcase()), moves):
        yield "cannon", ev["check"], dict(role="attack", **ev)
    for m in moves:
        a, t = decode(m)
        if b[t]:
            z = relocate(b, a, t, "")
            geometric = [
                NAMES[i] + NAMES[t]
                for i, p in enumerate(z)
                if p and p.isupper() != red and reachable(z, i, t)
            ]
            if geometric:
                g.push(m)
                if g.verdict()[0] == "*":
                    valid = sorted(set(geometric) & set(g.legal()))
                    yield (
                        "guard",
                        m,
                        dict(
                            role="real" if valid else "false",
                            legal=valid,
                            illegal=sorted(set(geometric) - set(valid)),
                        ),
                    )
                g.pop()
        if b[a] == r and c in b:
            z = relocate(b, a, t, "")
            if c not in z:
                continue
            g.push(m)
            if g.verdict()[0] == "*":
                for ev in cannon(g, z, not red, king, sorted(g.legal()), only=t):
                    yield "cannon", m, dict(role="defend", **ev)
            g.pop()


def phase(g):
    n = sum(c.isalpha() for c in g.fen().split()[0])
    return "early" if n >= 26 else "middle" if n >= 14 else "late"


def scan(game):
    assert game["split"] == "train"
    g = Game()
    rows = []
    first = {}
    counts = Counter()
    for j, m in enumerate(game["moves"]):
        if j >= game["prefix"]:
            hits = list(identify(g))
            tags = set()
            for theme, move, ev in hits:
                tags.update([theme, theme + "." + ev["role"]])
                if ev["illegal"]:
                    tags.add(theme + ".illegal")
                if ev["legal"]:
                    tags.add(theme + ".legal")
                for kind in ev.get("responses", []):
                    tags.add(theme + "." + kind)
                first.setdefault(theme, (j, move, ev))
            counts.update(tags)
            stage = phase(g)
            if not tags and len(g.legal()) >= 2:
                first.setdefault("control." + stage, (j, None, None))
            rows.append(
                dict(
                    game_id=game["game_id"],
                    ply=j,
                    history_ref=game["game_id"] + ":" + str(j),
                    side="w" if j % 2 == 0 else "b",
                    stage=stage,
                    sample_reason="all",
                    theme=sorted(tags),
                    opportunity=bool(hits),
                    scoreable=None,
                    exclusion="no opportunity" if not hits else "not first",
                    witness=hits,
                )
            )
        g.push(m)
    return rows, first, counts


def review(game, theme, ply, witness, evidence, full):
    g = Game()
    for m in game["moves"][:ply]:
        g.push(m)
    e = Search()
    ident = game["game_id"]
    moves = sorted(g.legal())
    rng = random.Random(f"{SEED}-{ident}-{theme}")

    def run(n, tag, force="", multi=1):
        return probe(e, g, n, ident, ply, theme + "." + tag, force, multi)

    fast = run(2000, "fast")
    samples = [fast, run(2000, "multi", multi=3), run(32000, "multi", multi=3)]
    played = game["moves"][ply]
    candidates = {pv[0] for sample in samples for _, pv, _ in sample["top_moves"]}
    candidates.update([witness, played])
    others = sorted(set(moves) - candidates)
    if others:
        candidates.add(rng.choice(others))
    if full:
        candidates = set(moves)
    checks = {
        m: [run(n, "forced", m) for n in (64000, 128000)] for m in sorted(candidates)
    }
    best = [max(p[i]["score"] for p in checks.values()) for i in (0, 1)]
    gap = {
        m: [best[i] - v["score"] for i, v in enumerate(p)] for m, p in checks.items()
    }
    good = [m for m, v in gap.items() if max(v) <= 25]
    bad = [m for m, v in gap.items() if min(v) > 25]
    stable = bool(good and bad) and all(
        r["bound"] == "exact" for p in checks.values() for r in p
    )
    choice = fast["root_move"]
    missed = stable and choice in bad and fast["bound"] == "exact"
    loss = missed and (witness in good or choice == witness)
    p = checks[played]
    major = (
        stable
        and min(gap[played]) >= 100
        and p[0]["best_reply"] is not None
        and p[0]["best_reply"] == p[1]["best_reply"]
    )
    probes = samples + [r for v in checks.values() for r in v]
    return dict(
        game_id=ident,
        ply=ply,
        theme=theme,
        witness=witness,
        evidence=evidence,
        full=full,
        probes=probes,
        acceptable_moves=good,
        unacceptable=bad,
        budgets=[64000, 128000],
        stable=stable,
        proof="two-budget sample",
        failure_type="theme-linked" if loss else "other miss" if missed else None,
        first_stable_error=None,
        observed_major=major,
        played=played,
        choice=choice,
        missed=missed,
        recoverable=loss,
        gap=gap,
        cost_us=sum(r["elapsed_us"] for r in probes),
    )


def worker(pair):
    game = archive.read(root, root / index[pair]["path"])[1][0]
    rows, first, counts = scan(game)
    reviews = []
    for theme in ("cannon", "guard"):
        if theme not in first:
            continue
        j, move, ev = first[theme]
        r = review(game, theme, j, move, ev, pair in audits[theme])
        reviews.append(r)
        row = rows[j - game["prefix"]]
        if row["scoreable"] is None:
            row["scoreable"] = {}
        row["scoreable"][theme] = r["stable"]
        row["sample_reason"] = "first"
        row["exclusion"] = None
    result = dict(
        pair_id=pair,
        color="self",
        family_id=game["family_id"],
        observations=rows,
        counts=counts,
        controls={k: v[0] for k, v in first.items() if k.startswith("control")},
        reviews=reviews,
        first_observed_error=min(
            (r["ply"] for r in reviews if r["observed_major"]), default=None
        ),
    )
    archive.publish(out, socket.gethostname(), pair, [result])
    return pair, len(rows), len(reviews)


if __name__ == "__main__":
    base = Path(os.environ["M"])
    root = base / "pilot2"
    index = json.loads((root / "index.json").read_bytes())
    out = base / "themes"
    audits = {
        t: random.Random(f"{SEED}.{t}").sample(sorted(index), 26)
        for t in ("cannon", "guard")
    }
    archive.create(
        out,
        dict(
            expected=sorted(index),
            colors=["self"],
            audit=audits,
            source=archive.digest(Path(__file__)),
            parent=archive.digest(root / "index.json"),
        ),
    )
    os.sched_setaffinity(0, slots()[:72])
    with mp.Pool(64) as p:
        for rec in p.imap_unordered(worker, sorted(index)):
            print(*rec, flush=True)
    print("verified", len(archive.merge(out)))

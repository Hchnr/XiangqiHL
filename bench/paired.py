"""Compare two external calibration runs using the same swapped opening pairs."""

import argparse
import gzip
import json
from pathlib import Path

from arena.referee import START, State, decode
from bench.archive import digest, encoded
from bench.confirm import SEED, TIERS, summary
from bench.ledger import LEDGER, append
from learn.duel import score
from learn.run import save


def intervals(groups):
    import numpy as np

    rng = np.random.default_rng(SEED)
    totals = np.zeros(20000)
    for group in groups.values():
        totals += rng.choice(group, (20000, len(group))).sum(1)
    return list(np.quantile(totals / sum(map(len, groups.values())), [0.025, 0.975]))


def report(root, ledger):
    pool = root / "pools.json"
    openings = json.loads(pool.read_bytes())["ladder"]
    assert len({op["family_id"] for op in openings}) == len(openings) == 64
    stats, archives = {}, {}
    for stage in ["baseline", "ladder"]:
        stats[stage] = summary(root, stage, pool)
        assert stats[stage] == json.loads((root / f"{stage}.json").read_bytes())
        archives[stage] = [
            json.loads(gzip.decompress((root / f"{stage}.{n}.gz").read_bytes()))[
                "games"
            ]
            for n in range(2)
        ]
    result = {}
    lines = [
        "### 同开局补测 · 对皮卡鱼的进展",
        "",
        "用本次校准的 64 个开局重新跑原始 B0。每版每档交换红黑共 128 局，己方均为 32,000 节点。下表给出 B0 补测结果和入选版相对 B0 的得分率变化。正值有利于入选版。",
        "",
        "| 皮卡鱼节点 | B0 胜/和/负 | B0 得分 | 入选版得分 | 差值（百分点） | 95% 区间（百分点） | B0 故障局 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for tag in TIERS:
        groups = {}
        for i, op in enumerate(openings):
            key = f"{tag}-{i:03}"
            a, b = (archives[k][i % 2][key] for k in ["baseline", "ladder"])
            diff = sum(score(b[c], c) - score(a[c], c) for c in range(2)) / 2
            piece = State.parse(START).board[decode(op["moves"][0])[0]]
            groups.setdefault(piece, []).append(diff)
        q = stats["baseline"][tag]
        new = stats["ladder"][tag]["score"]
        d = new - q["score"]
        assert d == sum(map(sum, groups.values())) / len(openings)
        lo, hi = intervals(groups)
        result[tag] = {"diff": d, "low": lo, "high": hi}
        lines.append(
            f"| {int(tag):,} | {q['w']}/{q['d']}/{q['l']} | {q['score']:.2%} | {new:.2%} | {100 * d:+.2f} | [{100 * lo:+.2f}, {100 * hi:+.2f}] | {len(q['failures'])} |"
        )
    lines += [
        "",
        "此为追加的描述性对照，未参与筛选。差值按首着子类分层，配对重采样 20,000 次，报告各档双侧 95% 区间，未做多重比较校正。两版均零分时经验区间退化，不能据此认定等强。补测在 `baseline.0.gz` 与 `baseline.1.gz`。",
    ]
    out = root / "paired.json"
    if out.exists():
        assert json.loads(out.read_bytes()) == result
    else:
        save(out, encoded(result))
    second = "parent" in json.loads((root / "series/config.json").read_bytes())
    if second:
        lines = [line.replace("B0", "R096") for line in lines]
        lines[0] = "### R101–R200 · 同开局对照皮卡鱼"
    append(
        ledger,
        ("HL200" if second else "HL100") + "-paired-" + digest(out),
        "\n".join(lines),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    args = parser.parse_args()
    report(args.root, args.ledger)

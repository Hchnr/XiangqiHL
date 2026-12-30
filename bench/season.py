"""Append independent, verified UCI evidence to the HL100 ledger in fixed order."""

import argparse
import json
from pathlib import Path
from statistics import mean

from bench.archive import digest
from bench.confirm import TIERS, summary
from bench.ledger import LEDGER, append
from learn.model import identity
from learn.run import load, row

LABEL = {
    "smoke": "试运行",
    "pre": "预选",
    "confirm": "独立确认",
    "ablate": "拟合消融",
    "ladder": "外部校准",
}


def rows(root):
    runs = [load(root / f"series/r{i:03}") for i in range(1, 101)]
    audit = json.loads((root / "audit.json").read_bytes())
    for r, a in zip(runs, audit["rounds"], strict=True):
        assert (
            r["sha"] == a["sha"]
            and digest(root / f"series/r{r['n']:03}/round.json") == a["manifest"]
        )
    assert len({r["sha"] for r in runs}) == len(runs)
    return runs, audit


def details(runs, audit, root):
    w = runs[audit["winner"] - 1]["candidate"]
    changes = sum(a != b for a, b in zip(w["v"], w["manual"]))
    keep = [r["n"] for r in runs if r["kept"]]
    count = min(r["parent_score"]["different"] for r in runs)
    lines = [
        "### 开发赛复核",
        "",
        f"完成 {len(runs)} 轮，{len(keep)} 轮达到开发暂留线。选定第 {w['id']} 轮，参数摘要为 `{identity(w['v'])}`。模型与关闭拟合后的版本相差 {changes} 个整数权重。",
        "",
        "暂留路径为 B0 → " + " → ".join(map(str, keep)) + "。",
        "",
        f"另一节点重搜 {audit['games']:,} 局，独立裁判复核开局后 {sum(a['plies'] for a in audit['rounds']):,} 手。所有模型摘要唯一，最少有 {count} 对实走产生差异。每一轮的胜负均为开发证据。",
        "",
        "| 轮次 | 暂留次数 | 对当轮父版得分率 | 对固定 B0 得分率 |",
        "|---|---:|---:|---:|",
    ]
    for i in range(0, 100, 10):
        group = runs[i : i + 10]
        p, a = [
            mean(r[f"{key}_score"]["score"] for r in group)
            for key in ("parent", "anchor")
        ]
        lines.append(
            f"| {i + 1}–{i + 10} | {sum(r['kept'] for r in group)} | {p:.2%} | {a:.2%} |"
        )
    lines += [
        "",
        "每行汇总十个不同的候选，每个候选使用独立开局。末十轮平均分与冻结版单独测出的棋力含义不同。",
        "",
        f"根目录为 `{root.resolve()}`。逐轮配置与棋谱在 `series/rNNN/`，模型通过 `python -m bench.profiles --round N` 导出。",
    ]
    return "\n".join(lines)


def evidence(root, ledger):
    runs, audit = rows(root)
    raw = ledger.read_text()
    if not all(raw.count(row(r)) == 1 for r in runs):
        raise ValueError("incomplete round history")
    if not __debug__:
        raise RuntimeError("assertions required")
    append(
        ledger, "HL100-audit-" + digest(root / "audit.json"), details(runs, audit, root)
    )
    for stage, title in LABEL.items():
        path = root / f"{stage}.json"
        if not path.exists():
            continue
        data = summary(root, stage, root / "pools.json")
        assert data == json.loads(path.read_text())
        lines = [
            f"### 第 {audit['winner']} 轮 · {title}",
            "",
            "| 对手 | 预算 | 对数 | 胜 | 和 | 负 | 得分率 | 执红 | 执黑 | 单侧 95% 下界 | 故障局 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for t in TIERS if stage == "ladder" else [stage]:
            v = data[t]
            if t in TIERS:
                op, clock = "皮卡鱼 2026-09-06", f"32k / {int(t):,} 节点"
            else:
                op, clock = ("关闭拟合" if t == "ablate" else "B0"), "10+0.1"
            lines.append(
                f"| {op} | {clock} | {v['pairs']} | {v['w']} | {v['d']} | {v['l']} | {v['score']:.3%} | {v['red']:.2%} | {v['black']:.2%} | {v['lower95']:.2%} | {len(v['failures'])} |"
            )
        lines += [
            "",
            f"分片为 `{stage}.0.gz`、`{stage}.1.gz`。按起手子类分层，整对重采样 20,000 次，种子 41903001。",
        ]
        if stage == "ladder":
            lines += [
                "",
                "各档共用新开局，未与 M1 同开局逐对比较。极端比分的经验重采样区间可能退化。",
            ]
        if stage == "ablate":
            lines += [
                "",
                "保留同一搜索及入选路径的手工调整，仅移除拟合项。该结果衡量组合贡献，未分解单项。",
            ]
        append(ledger, "HL100-" + stage + "-" + digest(path), "\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--ledger", type=Path, default=LEDGER)
    a = ap.parse_args()
    evidence(a.root, a.ledger)

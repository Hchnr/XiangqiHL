"""Single writer for the audited season. Summarize finished pairs, never partial shards."""

import argparse
import time
from collections import Counter
from pathlib import Path
from statistics import mean

from bench.archive import digest
from bench.confirm import TIERS, summary
from bench.ledger import LEDGER, append
from bench.paired import report
from bench.profiles200 import audited
from hl.layout import flags, variant_id
from hl.recipes import without_fit
from hl.series import read, row, write_once

STAGES = {
    "smoke": "等时试运行",
    "pre": "等时预选",
    "confirm": "等时独立确认",
    "ablate": "等时消融",
    "ladder": "外部校准",
    "baseline": "同开局参考版",
}


def audit_record(root, ledger):
    runs, audit = audited(root)
    winner = read(root / "series/winner.json")
    assert winner["id"] == audit["winner"]
    assert read(root / "series/config.json")["inputs"]["catalog.json"] == digest(
        root / "catalog.json"
    )
    history = ledger.read_text()
    assert all(history.count(row(r)) == 1 for r in runs)
    kept = [r for r in runs if r["kept"]]
    search = sum(r["recipe"][0] == "search" for r in runs)
    stats = Counter()
    for part in range(2):
        stats.update(read(root / f"checked-{part}.json")["stats"])
    fit = read(root / "catalog.json")
    extra = sum(len(r["skipped"]) for r in runs)
    body = [
        "### R101–R200 · 独立复核",
        "",
        f"新自弈 {stats['games']:,} 局，共 {stats['moves']:,} 手。深搜标注 {stats['labels']:,} 次，其中分阶段抽样 {stats['phase']:,} 次，分数突变 {stats['swing']:,} 次，搜索与静态估值分歧 {stats['tension']:,} 次。冷表深搜与快搜首选不同 {stats['disagree']:,} 次。跨机器重建全部训练对局和标签，用慢裁判复核。过滤后 {fit['train']:,} 条用于拟合，按开局族留出 {fit['held']:,} 条。训练局不计入评测局数。",
        "",
        f"100 个有效实验中，搜索 {search} 轮、学习 {100 - search} 轮，跳过 {extra} 个重复或无效果的提案。换色后实走不同的父版对照至少 {min(r['parent_score']['different'] for r in runs)} 对。另一台机器独立重搜 {audit['games']:,} 局、开局后 {sum(a['plies'] for a in audit['rounds']):,} 手，复核模型摘要、父版、判决和筛选结果。",
        "",
        f"暂留 {len(kept)} 轮。路径为 R096 → "
        + " → ".join("R" + str(r["n"]) for r in kept)
        + "。",
        "",
        f"冻结 R{winner['id']}，摘要为 `{variant_id(winner['v'])}`。启用的新增搜索机制为 `{' '.join(flags(winner['v']))}`。对照相差 {sum(x != y for x, y in zip(winner['v'], winner['manual'], strict=True))} 个整数项。",
        "",
        "| 轮次 | 暂留数 | 对当轮父版平均得分 | 对固定 R096 平均得分 |",
        "|---|---:|---:|---:|",
    ]
    for a in range(0, 100, 10):
        batch = runs[a : a + 10]
        body.append(
            f"| {101 + a}–{110 + a} | {sum(r['kept'] for r in batch)} | {mean(r['parent_score']['score'] for r in batch):.2%} | {mean(r['anchor_score']['score'] for r in batch):.2%} |"
        )
    body += [
        "",
        "每行包含 10 个候选，不能作为任一固定版本的无偏棋力估计。",
        "",
        f"归档根目录为 `{root.resolve()}`，逐轮配置与棋谱在 `series/rNNN/`。用 `python -m bench.profiles200 --round N` 导出。",
    ]
    append(ledger, "HL200-audit-" + digest(root / "audit.json"), "\n".join(body))
    return winner


def ready(files, wait):
    deadline = time.monotonic() + 3600
    while not all(p.is_file() and p.stat().st_size > 0 for p in files):
        if not wait:
            return False
        if time.monotonic() > deadline:
            raise TimeoutError(files)
        time.sleep(3)
    return True


def run(root, ledger, wait):
    if not ready([root / "audit.json"], wait):
        raise ValueError("pending replay")
    w = audit_record(root, ledger)
    print("audited", w["id"], flush=True)
    for stage, title in STAGES.items():
        files = [root / f"{stage}.{n}.gz" for n in range(2)]
        if not ready(files, wait):
            break
        data = summary(root, stage, root / "pools.json")
        out = root / f"{stage}.json"
        write_once(out, data)
        if stage == "baseline":
            report(root, ledger)
            break
        lines = [
            f"### R{w['id']} · {title}",
            "",
            "| 对手 | 预算 | 对数 | 胜 | 和 | 负 | 得分率 | 执红 | 执黑 | 单侧 95% 下界 | 故障局 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k in TIERS if stage == "ladder" else [stage]:
            v = data[k]
            name = "R096"
            budget = "10+0.1"
            if k in TIERS:
                name, budget = "皮卡鱼 2026-09-06", f"32k / {int(k):,} 节点"
            if k == "ablate":
                name = (
                    "移除本批拟合"
                    if without_fit(w["v"]) != w["v"]
                    else "移除本批搜索改动"
                )
            lines.append(
                f"| {name} | {budget} | {v['pairs']} | {v['w']} | {v['d']} | {v['l']} | {v['score']:.3%} | {v['red']:.2%} | {v['black']:.2%} | {v['lower95']:.2%} | {len(v['failures'])} |"
            )
        lines += [
            "",
            f"分片为 `{files[0].name}` 和 `{files[1].name}`。按首着子类分层，整对重采样 20,000 次，种子 41903001。",
        ]
        if stage != "ladder":
            lines += [
                "",
                f"双方平均每着节点 {v['avg_nodes'][0]:,.0f} / {v['avg_nodes'][1]:,.0f}，耗时 {v['avg_ms'][0]:.2f} / {v['avg_ms'][1]:.2f} 毫秒，含通信。",
            ]
        append(ledger, "HL200-" + stage + "-" + digest(out), "\n".join(lines))
        print("recorded", stage, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--ledger", type=Path, default=LEDGER)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    run(args.root, args.ledger, args.wait)

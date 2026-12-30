"""Append verified match rows once. Run on the single reporting node."""

import argparse
import json
import os
import tempfile
from datetime import date
from pathlib import Path
from bench.archive import digest, sync_dir

LEDGER = Path("plans/v0.0.1_kickoff/eval_record_v1_20161230.md")
HEAD = """# XiangqiHL 历版对局记录

本表按实际比赛日期登记。文件名沿用指定的 `20161230`。每次冻结一个选手，按预算与对手分别列出结果。比赛验收后追加，复跑只作核对。纠错时保留原条目并说明替代关系。失败尝试与未完成对局单列。

胜、和、负均从本项目参赛版本看。得分率为（胜 + 和 × 0.5）÷ 局数。红、黑指本版本执红和执黑时的得分率。固定节点比较用于测阶段进展，不作等时表现分。自弈只报告红黑分布。

| 版本 | 已有证据 |
|---|---|
| v0.0.1 | 立项与调研，无选手 |
| v0.0.2 · M0 | 规则和协议验收。外部引擎短序列没有完整赛果，不进入战绩 |

"""


def block(summary, lower, version, when, archive):
    reports = {k: r["report"] for k, r in summary.items() if "report" in r}
    stages = [
        ("协议与时钟", "关闭优化", "10+0.1", "smoke", reports["smoke"]["smoke"]),
        ("固定节点", "关闭优化", "32k / 32k", "ladder2", reports["ladder2"]["plain"]),
    ]
    for tier in ("100", "300", "1000", "10000", "100000"):
        extra = tier in lower
        stages.append(
            (
                "追加低档" if extra else "固定节点",
                "皮卡鱼",
                f"32k / {int(tier):,}",
                "lower" if extra else "ladder2",
                (lower if extra else reports["ladder2"])[tier],
            )
        )
    stages.append(
        ("全强摸底", "皮卡鱼", "60+0.6", "timed2", reports["timed2"]["timed"])
    )
    rows = [
        f"## {when} · {version}",
        "",
        "| 用途 | 对手 | 双方预算（己 / 对） | 对数 | 胜 | 和 | 负 | 得分率 | 执红 | 执黑 | 运行目录 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    cost = [
        "",
        "### 实际开销",
        "",
        "| 对手 | 预算 | 本方节点/着 | 对手节点/着 | 本方毫秒/着 | 对手毫秒/着 | 两方每局合计秒 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, opp, budget, run, r in stages:
        w, d, l = (r["wdl"].get(k, 0) for k in "WDL")
        if (
            w + d + l != r["games"]
            or r["games"] != 2 * r["families"]
            or (w + d * 0.5) / r["games"] != r["score"]
        ):
            raise ValueError("invalid matched summary")
        rows.append(
            f"| {label} | {opp} | {budget} | {r['families']} | {w} | {d} | {l} | {r['score']:.2%} | {r['by_color']['w']:.2%} | {r['by_color']['b']:.2%} | `{run}` |"
        )
        cost.append(
            f"| {opp} | {budget} | {r['us']['nodes']:,.1f} | {r['them']['nodes']:,.1f} | {r['us']['ms']:.2f} | {r['them']['ms']:.2f} | {r['avg_seconds']:.1f} |"
        )
    rows += [
        "",
        "固定节点六档共用 64 个开发开局族，每档各换色一对。低档在观察主梯度后追加，只用于校准。时钟试运行和全强摸底另用 10、16 族。不得将不同预算的胜负合并报 Elo。",
    ] + cost
    rows += [
        "",
        "### 探索自弈",
        "",
        "| 批次 | 局数 | 红胜 | 和 | 黑胜 | 开局之后的半回合 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    selfplay = []
    for name in ("pilot2", "rest2"):
        r = reports[name]["self"]
        selfplay.append(
            [
                r["games"],
                *(r["results"].get(k, 0) for k in ("1-0", "1/2-1/2", "0-1")),
                r["plies"],
            ]
        )
        rows.append("| " + name + " | " + " | ".join(map(str, selfplay[-1])) + " |")
    rows.append("| 合计 | " + " | ".join(f"{sum(x):,}" for x in zip(*selfplay)) + " |")
    rows += [
        "",
        "自弈双方均为每着 2k 节点，前六手在近等候选间探索。未参与对外评分。",
        "",
        f"归档根目录为 `{archive}`。各批的 `run.json`、`index.json`、`pass.json` 分别记录登记、逐对定位与复验。用时从发出局面到收回着法，含通信。",
        "",
    ]
    return "\n".join(rows)


def append(path, key, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    old = path.read_text() if path.exists() else HEAD
    marker = f"<!-- evaluation {key} -->"
    if marker in old:
        if marker + "\n" + body not in old:
            raise ValueError("existing run changed")
        return False
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        f.write(old.rstrip() + "\n\n" + marker + "\n" + body + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    sync_dir(path.parent)
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--version", required=True)
    ap.add_argument("--date", required=True, type=date.fromisoformat)
    ap.add_argument("--path", type=Path, default=LEDGER)
    a = ap.parse_args()
    root = a.archive.resolve()
    summary = json.loads((root / "summary.json").read_text())
    for name in ("pilot2", "rest2", "smoke", "ladder2", "timed2"):
        if (
            digest(root / name / "index.json") != summary[name]["index"]
            or json.loads((root / name / "pass.json").read_text()) != summary[name]
        ):
            raise ValueError("unverified input " + name)
    lower = (
        json.loads((root / "lower/pass.json").read_text())
        if (root / "lower/pass.json").exists()
        else {}
    )
    print(
        "appended"
        if append(
            a.path,
            summary["ladder2"]["index"],
            block(summary, lower, a.version, a.date, root),
        )
        else "already recorded"
    )

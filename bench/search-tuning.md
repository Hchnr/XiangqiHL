# R595 搜索开发赛

正式模型仍是 `models/hl600/selected.txt`。这里记录第六批之后的开发实验。每个候选单独挑战 R595，共用同一个父版，不向 R601 起的正式轮次记局。

## 可选搜索参数

旧文件无需转换。v0.0.6 模型在 v0.0.5 的 1,875 个整数后追加以下 4 个整数。全零时保持旧搜索，加载旧模型后清除全部新增选项。默认 B0 与已有 UCI 版本名不变。

| 顺序 | 名称 | 含义 |
|---|---|---|
| 1 | RootLate | 首先正常搜索的根着数，1–64。0 关闭根着减深 |
| 2 | RootDepth | 开始尝试减深的深度，开启时 2–8，关闭时必须为 0 |
| 3 | QuietTail | 还剩一层时只在排序前 1–64 着内常规搜索普通安静着，0 关闭此项 |
| 4 | QCount | 1 让 QLimit 只计真正搜过的非回吃，0 沿用排序下标 |

单主变搜索完成上一轮后，对排在 RootLate 之后的普通安静根着先减一层做零窗试探。若有机会超过当前最佳分，必须按原深度重搜后才能替换。吃子、应将、将军、延伸、上轮主变与提示着均不减深。未开启排序、全宽、多主变或指定唯一根着时不做根着减深。降低深度可能错过好着，根着试探结果不能视为全宽证明。

QuietTail 仅作用在非根节点，保护首着、将军、应将、吃子和受保护着，裁决仍先于舍弃。QCount 依赖原来的 QLimit 开关。三项都是实验选项，须用独立的等时赛评估。

下面的例子只开启根着减深，保留前 5 着，从深度 3 开始。编译方法见 [README](../README.md)。

```bash
trial=$(mktemp)
cat models/hl600/selected.txt > "$trial"
printf '\n5 3 0 0\n' >> "$trial"
printf 'uci\nisready\nucinewgame\nposition startpos\ngo nodes 32000\nquit\n' | build-engine/b0 --model "$trial"
```

## 开局与判定

调用 `b6.mine.prepare` 生成 9,280 个开局族。种子从 137532001 开始，按从第 8 个半回合起的规范化前缀去重，排除 M1 和 HL100–600 全部旧池。新开局池摘要为 `11077462a59c7b0c34950430da848a05e344e29bad73cddaaf2fa318311e1fdf`。用 Python 3.12 和开启 `-DXQ_PYTHON=ON` 构建的扩展即可从种子重建。下面的命令要求输出文件尚不存在。

```bash
export PYTHONPATH="$PWD/build-engine"
python3 -m tune.openings /tmp/search-pools.json --workers 4
```

每个试验编号固定分配 64 个 screen 开局和 16 个 anchor 开局，各自换色，双方每着 2,000 节点，不同编号的开局族不重叠。两组对手均为 R595。分别达到 54.6875% 和 43.75% 且改变实走才进入下一轮验证。开发池用于探索，不作正式晋级或 Elo 声明。独立时钟赛继续按 [HL 协议](../hl/PROTOCOL.md) 判定。

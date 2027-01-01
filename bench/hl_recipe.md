# HL100 复验步骤

## 直接使用模型

在仓库根目录构建支持模型的引擎。运行时只需要整数模型和可执行文件。默认不传参数会走原来的 B0 算法。导出历史版本需要先构建 Python 扩展。

```bash
export PYTHONDONTWRITEBYTECODE=1
export XQ="${XQ:-$HOME/.cache/xiangqihl/m0}"
cmake -S . -B build/4 -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$XQ/venv/bin/python"
cmake --build build/4 -j2
ctest --test-dir build/4 --output-on-failure
printf 'uci\nisready\nposition startpos\ngo nodes 32000\nquit\n' | build/4/b0 --model models/hl100/selected.txt
PYTHONPATH=build/4 "$XQ/venv/bin/python" -m bench.profiles --round 20 > /tmp/hl-r020.txt
```

模型依次包含 14 个搜索开关或系数、377 个静态估值权重与 350 个安静着目的地偏好。7 类棋子各用 10 行、5 个左右对称列。黑方纵坐标反转。训练以红方视角表示特征，搜索按行棋方取符号。`no_fit.txt` 保留入选谱系中的手工搜索和估值调整，去掉自弈拟合增量。它也受到同一次版本筛选的间接影响。不能由此归因某一张表的单独贡献。

## 从 M1 自弈复做

按 [README](../README.md) 的 Linux 说明准备 `XQ` 及完整 M1 归档 `M`。以下为两台 96 物理核节点的开发流程。两台都指定相同的新共享实验目录 `H`，训练节点是战绩表的唯一写入者。先保留 M1 原始程序，M1 默认构建路径与新构建路径分开。需要使用原 M1 提交或归档中的同一份 B0 进行正式时钟比较。

```bash
export H="$HOME/.cache/xiangqihl/hl100-new"
export PYTHON="$XQ/venv/bin/python"
export M="${M:-$HOME/.cache/xiangqihl/m1}"
base="$M/release/build"
if [ -d "$M/b003b/build" ]; then base="$M/b003b/build"; fi
export B0="$base/b0" PK="$XQ/pk"
export OPENBLAS_NUM_THREADS=1
# 以下只在准备数据的节点执行。
mkdir "$H"
uv pip install --python "$PYTHON" --target "$H/py312" -r requirements-learn.txt
PYTHONPATH="$base" "$PYTHON" -m learn.data teachers "$M" "$H/train.gz"
PYTHONPATH="$base" "$PYTHON" -m learn.data openings "$M" "$H/pools.json"
```

为防止训练读取保留池，仅开局生成时使用旧开局的规范化键排碰撞。两个节点各自复制相同输入，在本地临时盘执行，实验目录只用于结果。作业使用 Python 3.12、Linux 的 fork 进程池。与旧归档按字节复核时须固定编译器及二进制。

```bash
work=$(mktemp -d)
cp -r learn arena bench "$work/"
mkdir "$work/build"
cp build/4/b0 build/4/xq_native*.so "$work/build/"
cp "$H/train.gz" "$H/pools.json" "$work/"
cp -r tests "$work/"
cd "$work"
export PYTHONPATH="$work/build:$H/py312"
```

在上述各自的工作目录中执行。每一行前的注释指明运行节点。节点 1 在节点 0 启动后运行审计，审计通过后两台同时开始时钟赛。节点 0 负责汇总。

```bash
# 节点 0，使用新路径，避免覆盖已有赛季记录
printf '# HL100\n' > "$H/ledger.md"
"$PYTHON" -m learn.run "$H/series" --ledger "$H/ledger.md"
# 节点 1，看到 series/config.json 后即可并行开始
"$PYTHON" -m bench.audit_hl "$H/series" "$H/audit.json"
# 节点 0
bash bench/confirm_hl.sh 0
# 节点 1
bash bench/confirm_hl.sh 1
# 两个分片都完成后，节点 0 从共享归档复核并更新同一份记录
"$PYTHON" -m bench.season "$H" --ledger "$H/ledger.md"
"$PYTHON" -m bench.profiles --export "$H" --folder "$H/models"
```

保留共享目录中的 `pools.json`，汇总时会校验开局摘要。训练和汇总均接受 `--ledger`，可以指向已有的 Markdown 文件。每轮结果在 `series/rNNN/round.json`，逐局棋谱、节点、静态搜索节点、深度和分数在同目录 `pairs.gz`。每次刷新只对同一批训练棋谱重新搜索。保留每十个开局族中的一个作误差诊断。不可把刷新次数当成新增自弈局数。首批使用 B0 的标签，后四批由当时的父版对轮换子集重新标注。拟合只依赖训练集。每批以岭回归求解深搜分数与手工估值的截断残差、终局胜负残差以及二者的混合，另按合法安静着的可选频率平滑校正实际选择频率。未参与选型的确认开局只在冻结后使用。

统计口径见 [预先固定的协议](../learn/PROTOCOL.md)。候选在同一搜索代码下以参数表形式执行。每一轮从当前暂留版本出发，一次尝试一个方向。若修改过的搜索参数对其余开关无效，或未改变任何配对实走，就继续试其他变化。只使用对局数据决定是否保留。进入下一阶段前由另一节点独立核验每局数据并重放所有走法。正式时钟赛使用独立的 UCI 进程并验证时钟，跨机器重跑不能保证相同着法。

## 追加同开局对照

外部校准结束后，在两台节点各自的工作目录中，用原始 B0 重跑本次的五档开局。新结果与本次入选版逐对比较，只作进展诊断。请在两份 B0 分片到齐后再汇总。

```bash
# 节点 0
"$PYTHON" -m bench.confirm "$H" run baseline --part 0
# 节点 1
"$PYTHON" -m bench.confirm "$H" run baseline --part 1
# 两份分片完成后，节点 0
"$PYTHON" -m bench.confirm "$H" summary baseline
"$PYTHON" -m bench.paired "$H" --ledger "$H/ledger.md"
```

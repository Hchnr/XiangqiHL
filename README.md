# XiangqiHL

M0 提供可撤销的 C++20 象棋棋盘、独立 Python 裁判、UCI 客户端、确定性棋谱回放和验收套件。M1 提供独立运行的 B0 基线和分档评测工具。当前优先提升整盘棋力。棋规、历史约束和与外库的差异见 [rules/README.md](rules/README.md)。

## 本地构建

所有构建产物放在 `build/` 下。Linux 上可以直接用 [CMake 预设](CMakePresets.json)，需要 CMake 3.20 或更高版本、Make 和 C++20 编译器。

| 用途 | 目录 | 使用方式 |
|---|---|---|
| 独立引擎 | `build/engine/` | `cmake --preset engine && cmake --build --preset engine -j2` |
| 当前 CPU 专用引擎 | `build/native/` | `cmake --preset native && cmake --build --preset native -j2` |
| Python 扩展与回归测试 | `build/dev/` | 见[单独调试](#单独调试) |
| 单独试验 | `build/<名称>/` | 配置时指定 `-B build/<名称>` |
| 历史复验 | `build/6/` | 只放原始引擎和扩展，请勿用当前源码覆盖 |
| 旧构建 | `build/archive/` | 保留历史二进制，移动后的 CMake 缓存含旧绝对路径 |

`native` 使用 GCC 或 Clang 的 `-march=native`，适合在编译机器上进行对局。换到指令集不同的机器时请重编，或使用通用的 `engine` 预设。两种构建采用相同模型和搜索规则。

同一构建目录只能使用一种 CMake 生成器。预设使用 Unix Makefiles。使用 Ninja 时单独配置到 `build/engine-ninja/`，可以与预设并存。

```bash
cmake -S . -G Ninja -B build/engine-ninja -DCMAKE_BUILD_TYPE=Release -DXQ_PYTHON=OFF
cmake --build build/engine-ninja -j2
```

## 运行 S259（等时开发赛推荐）

[S259](models/dev595/s259.txt) 沿用 [S225](models/dev595/s225.txt) 的估值权重，在搜索中给当前行棋方加 24 分，并把静态搜索的深度上限从 4 提高到 6。它在每方 10 秒、每着加 0.1 秒的独立确认中对 S225 得分 **54.79%**。固定节点对皮卡鱼时，S266 和 S225 的得分都高于 S259，详见下表。

运行时只需引擎和一个整数模型文件。下列模型共用同一个可执行文件。要切回 S225，将命令中的文件名改为 `s225.txt`。

```bash
cmake --preset engine
cmake --build --preset engine -j2
printf 'uci\nisready\nucinewgame\nposition startpos\ngo nodes 32000\nquit\n' | build/engine/b0 --model models/dev595/s259.txt
```

每方 10 秒加每着 0.1 秒。每场预选和确认各用 256 个独立开局换色，各 512 局，均无故障。得分按胜 1 分、和 0.5 分、负 0 分计算。

| 对局 | 每着 4,000 节点复测 | 等时预选 | 等时确认胜/和/负 | 确认得分 | 单侧 95% 下界 |
|---|---:|---:|---|---:|---:|
| S259 对 S225 | 56.84% | 54.59% | 213/135/164 | **54.785%** | **51.758%** |
| S225 对 S156 | 56.05% | 54.30% | 205/134/173 | 53.125% | 50.195% |
| S156 对 S70 | 56.64% | 55.08% | 230/113/169 | 55.96% | 52.93% |
| S70 对 S46 | 57.71% | 53.91% | 229/120/163 | 56.45% | 53.42% |
| S46 对原始 R595 | 57.32% | 56.05% | 248/98/166 | 58.01% | 54.98% |

晋级要求预选得分和独立确认单侧 95% 下界都超过 50%，全程零故障。S259 对 S225 的确认得分双侧 95% 区间为 51.17%–58.40%。五场均为单机开发赛。前四场各自使用同一个程序加载两份模型。最早 S46 对原始 R595 的比赛还包含程序加速的影响。

[S266](models/dev595/s266.txt) 对 S259 在每着 4,000 节点的复测中得分 54.98%，等时预选得分 48.63%，独立确认得分 51.46%（单侧 95% 下界 48.63%）。预选得分和确认下界都未过线，因此保留 S259。

另取 256 个新开局换色，S259 和 R595 使用同一版引擎，每着 4,000 节点直接交手，S259 取得 301 胜、84 和、127 负，得分 **66.99%**。[S244](models/dev595/s244.txt) 的 +16 先手分试验、S225 的估值修正及各轮完整数据见[开发记录](bench/search-tuning.md)。

外部校准使用同一批 256 个开局换色，每个模型对皮卡鱼各下 512 局。本引擎每着 32,000 节点，皮卡鱼每着指定 300 节点。

| 模型 | [S266](models/dev595/s266.txt) | [S259](models/dev595/s259.txt) | S244 | S225 | S156 | S70 | S46 | R595 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 得分率 | **75.00%** | 68.75% | 71.09% | 74.41% | 71.09% | 66.50% | 60.84% | 59.67% |

在这一对手和预算下，S266 比 S259 高 6.25 个百分点，双侧 95% 区间为 +1.46 至 +11.04。S266 比 S225 高 0.59 个百分点，区间为 −4.10 至 +5.37，尚不能判断两者谁更强。S259 比 S225 低 5.66 个百分点，区间为 −10.94 至 −0.39。各区间按相同开局配对计算，未校正多重比较。

第六批正式模型仍为 R595，默认不加载模型时运行 B0。详见[开发记录与复跑方法](bench/search-tuning.md)和[逐开局得分](bench/dev595-pairs.csv)。

## 运行 R595

第六批以 R397 为父版，完成第 501–600 轮实验。最终暂留 R595。引擎依靠本地计算与整数权重独立下棋。默认不带参数仍为 B0。确认与消融均在每方 10 秒、每着加 0.1 秒的独立时钟赛完成，外部校准为每着 32,000 节点对皮卡鱼分档。

```bash
printf 'uci\nisready\nucinewgame\nposition startpos\ngo nodes 32000\nquit\n' | build/engine/b0 --model models/hl600/selected.txt
```

模型和对照位于 `models/hl600/`，对照只移除本批新增的拟合权重并保留新增搜索开关。全部候选都可以用差分还原。详见[复验步骤](bench/hl600.md)与[选型协议](hl/PROTOCOL.md)。

## 运行 R397

第四批以 R294 为父版，完成第 301–400 轮实验。最终暂留 R397。引擎依靠本地计算与整数权重独立下棋。默认不带参数仍为 B0。确认与消融均在每方 10 秒、每着加 0.1 秒的独立时钟赛完成，外部校准为每着 32,000 节点对皮卡鱼分档。

```bash
printf 'uci\nisready\nucinewgame\nposition startpos\ngo nodes 32000\nquit\n' | build/engine/b0 --model models/hl400/selected.txt
```

模型和对照位于 `models/hl400/`，对照只移除本批新增的拟合权重并保留新增搜索开关。全部候选都可以用差分还原。详见[复验步骤](bench/hl400.md)与[选型协议](hl/PROTOCOL.md)。第五批 R401–R500 未晋级，记录见[第五批复验与记录](bench/hl500.md)；第六批 R501–R600 晋级 R595，最新正式模型为 R595，记录见[第六批复验与记录](bench/hl600.md)。

## 运行 R294

第三批以 R196 为父版，完成第 201–300 轮实验。最终暂留 R294。引擎依靠本地计算与整数权重独立下棋。默认不带参数仍为 B0。确认与消融均在每方 10 秒、每着加 0.1 秒的独立时钟赛完成，外部校准为每着 32,000 节点对皮卡鱼分档。

```bash
printf 'uci\nisready\nucinewgame\nposition startpos\ngo nodes 32000\nquit\n' | build/engine/b0 --model models/hl300/selected.txt
```

模型和对照位于 `models/hl300/`，对照只移除本批新增的拟合权重并保留新增搜索开关。全部候选都可以用差分还原。详见[复验步骤](bench/hl300.md)与[选型协议](hl/PROTOCOL.md)。

## 运行 R196

第二批以 R096 为父版，完成第 101–200 轮实验，40 轮搜索、60 轮学习。最终暂留 R196。引擎依靠本地计算与整数权重独立下棋。默认不带参数仍为 B0。下列命令运行与等时赛相同的配置。

```bash
printf 'uci\nisready\nucinewgame\nposition startpos\ngo nodes 32000\nquit\n' | build/engine/b0 --model models/hl200/selected.txt
```

构建默认开启 `-DXQ_TARGETED_EXCHANGE=ON` 并共享增量射线，与等时确认所用版本搜索值一致。传 `-DXQ_TARGETED_EXCHANGE=OFF` 可回到只保留共享射线的构建。模型和对照位于 `models/hl200/`。全部候选都可以用差分还原。详见[复验步骤](bench/hl200.md)与[选型协议](hl/PROTOCOL.md)。

## 运行 R096（v0.0.4）

HL100 完成了 100 个不同参数版本的开发对战，最后保留第 96 轮。每个候选从当时的父版出发，尝试一个搜索或学习方向。冻结程序使用整数位置表、子力、将区、活动性、保护、攻击与历史排序。训练只使用 M1 自弈和本引擎的深搜信号。模型很小，运行时无需 Python 或外部引擎。

```bash
printf 'uci\nisready\nucinewgame\nposition startpos\ngo nodes 32000\nquit\n' | build/engine/b0 --model models/hl100/selected.txt
```

复验原版二进制请检出 `b572003`。完整实验流程见[复验说明](bench/hl_recipe.md)和[筛选协议](learn/PROTOCOL.md)。`models/hl100/profiles.jsonl` 按谱系保存了全部候选相对父版的实际改动，`no_fit.txt` 用于关闭拟合项的对照。只想使用入选选手时加载 `selected.txt` 即可。

## 运行 B0

按[本地构建](#本地构建)编译独立引擎。仅引擎模式无需 Python、权重或网络。

```bash
printf 'uci\nisready\nucinewgame\nposition startpos\ngo nodes 32000\nquit\n' | build/engine/b0
```

B0 实现同步、有界的 UCI 命令子集。支持 `position startpos moves …`、六字段 FEN、`go nodes`、`go depth`、`go movetime` 和双边剩余时间与增益。引擎单线程，未实现异步 stop 和 ponder。节点预算含静态搜索，另有 64 层默认深度上限。表中只借合法着排序，分数始终按完整历史重算。

| 选项 | 默认值 | 含义 |
|---|---|---|
| Ordering | true | 上轮主变和吃子排序 |
| Table | true | 允许使用置换表走法 |
| QSearch | true | 静态搜索，受将时遍历应将 |
| FastReply | false | 整盘时钟下，只有一个合法应手时完成第一轮即返回 |
| Hash | 1 | 提示表容量，MiB |
| MultiPV | 1 | 精确搜索前 K 个候选 |

## 复跑规则和搜索测试

进入仓库根目录。在已准备好的 Linux x86-64 工作节点上运行以下命令。全套验收不需要网络或 GPU。同一共享构建目录只从一台节点构建。

```bash
bash tests/accept_m0.sh
```

默认使用 `$HOME/.cache/xiangqihl/m0` 的 `venv` 和 `pk`，可用 `XQ` 指定缓存根目录。也可分别指定 `PYTHON`、`BUILD_DIR` 和 `PIKAFISH_DIR`。脚本的可选位置参数为尚不存在的结果目录。脚本失败即停，全部通过时打印 `PASS M0 v0.0.2`。同名结果不会覆盖。

- 回归测试覆盖 4 组 perft、特殊棋规、39 组循环及 78 组变形、11 例外库裁决差异、历史与回放、协议错误及超时。
- 真引擎阶段校验[官方发行版](https://github.com/official-pikafish/Pikafish/releases/tag/Pikafish-2026-09-06)和 NNUE，复算 12 组 perft 和全部根分支，检查将死与唯一应将，两次重置后分别走 12 个半回合。`uci.log` 为握手和完整指令，`sample.json` 可脱离引擎验证。
- 随机阶段固定种子 20261230。每局从标准初始阵形出发，从排好序的合法着中均匀采样，至终局或 320 个半回合止。按盘面和走方去重，保留 10,000 个非终局。比较 C++、慢裁判和 pyffish 的走法集合、两边的状态与裁决，对每个合法分支验证 C++ 全历史撤销，再把抽样路径逐着倒回起点。原始路径在 `paths.json`，指标在 `differential.json`。这些测试局不用于估计棋力。

## 新机器准备

需要 Python 3.12 和开发头文件、CMake ≥ 3.20、C++20 编译器，以及 uv、curl。下面的示例采用与参考环境相同的 Linux 发行包，只在本机缓存下载。先核对 GitHub 公布的归档摘要，再提取并使用。上游许可证留在缓存。

```bash
set -e
export XQ="$HOME/.cache/xiangqihl/m0"
mkdir -p "$XQ/pk"
uv venv --python /usr/bin/python3 "$XQ/venv"
py="$XQ/venv/bin/python"
uv pip install --python "$py" -r requirements-m0.txt py7zr==1.1.5
curl -fL --retry 2 -o "$XQ/pikafish.7z" \
  https://github.com/official-pikafish/Pikafish/releases/download/Pikafish-2026-09-06/Pikafish.2026-09-06.7z
echo "41952bbfe2520faceb5902c69e6ab4845cc999841d2b49a95cc1be7867a25e5b  $XQ/pikafish.7z" | sha256sum -c -
"$py" - "$XQ" <<'PY'
import sys, py7zr
from pathlib import Path
base = Path(sys.argv[1])
with py7zr.SevenZipFile(base/'pikafish.7z') as archive:
    archive.extract(path=base/'pk', targets=['pikafish.nnue','Pikafish-Linux-x86-64-universal','Copying.txt','NNUE-License.md'])
PY
chmod +x "$XQ/pk/Pikafish-Linux-x86-64-universal"
bash tests/accept_m0.sh
```

## 单独调试

CTest 会禁止 Python 在源码目录写入字节码。手动运行 Python 模块时可加 `-B`，或在当前终端执行 `export PYTHONDONTWRITEBYTECODE=1`。

```bash
py="$HOME/.cache/xiangqihl/m0/venv/bin/python"
cmake --preset dev -DPython_EXECUTABLE="$py"
cmake --build --preset dev -j2
ctest --preset dev
PYTHONPATH=build/dev "$py" -B -m tests.differential --positions 10000 --seed 1733
```

仅用 Python 标准库就能录制和回放。坐标从红方左下角 a0 到右上角 i9，马、象用 N、B，红先用 w。pyffish 的纵坐标为 1 至 10，只有外部测试适配层做转换。回放逐步比对状态摘要、最终 FEN 和裁决，不包含搜索或时钟。

```bash
tmpdir=$(mktemp -d)
python3 -B -m arena.replay "$tmpdir/mate.json" --fen '4k4/9/4N4/9/9/C8/1r7/9/9/3K5 w - - 0 1' --moves a4e4
python3 -B -m arena.replay "$tmpdir/mate.json"
```

## M1 完整验收

完整实验使用 Linux、Python 3.12、taskset、GNU coreutils 和上面的依赖。两台计算节点共享仓库与归档，每台需要 96 个物理核、192 个逻辑核来按原配置完成压力测试。单元测试和引擎本身不要求大型节点。M1 历史归档要求精确匹配原二进制，单独复跑 v0.0.3 时请使用提交 `066d574`。已有同一构建及验收归档时直接运行 `bash tests/accept_m1.sh verify`，逐个核对摘要、每对完整性、归档统计及回归测试。

要从空目录复跑，先完成上面的环境准备。每台机器都把 `M` 设为同一条全新共享路径，保留默认的 `XQ` 或让它指向已安装的依赖与发行包。归档不放在 Git 工作树内。

```bash
export M="$HOME/.cache/xiangqihl/m1-new"
# 唯一构建节点
bash tests/accept_m1.sh prepare
# 两个大节点各执行一行
bash tests/accept_m1.sh curve 2
bash tests/accept_m1.sh curve 3
# 两份曲线就绪后，在一台大节点完成对局、重搜、复验
bash tests/accept_m1.sh play
```

- 开局生成器独立于选手，在 8–16 个半回合内采均衡非吃子前缀，过滤立即丢子的变化，按镜像、旋转换色与转置去重。训练与开发池独立。保留池不下发给训练进程。
- 每路使用两个独立进程，按核绑定。批量赛默认 32 路。吞吐测试单独测 8、16、32、64 路，64 路包含同核超线程。每局重置引擎，按完整着法史校验棋规。固定节点逐着重搜，计时局复算时钟和裁决。
- 主分档按 64 个开发开局换色，比较关闭优化的同版与 1k、10k、100k 节点皮卡鱼。额外的低档校准只在高档饱和时启动。全强 16 对只作摸底。开发集重复使用，不能作正式强度声明。
- 训练先检查 256 个独立族，逐着统计炮线和交换主题，另做冷表逐着复核。其余 1,744 局与先导使用相同采样策略。候选记录的分数标明精确值或上界，提前截断的局面单列。
- 每批以独立目录登记开局、种子和版本。新结果先写独占临时目录再发布。校验失败保留原尝试，排除故障后另开归档。仅在 `PASS M1 v0.0.3` 后登记战绩，示例命令如下。维护者单点写入，按比赛索引摘要去重，重搜不重复计局。

```bash
python3 -B -m bench.ledger "$M" --version "v0.0.3 · B0" --date "$(date +%F)"
```

`bench.ledger` 默认维护本地研究目录的历史表，用 `--path` 可指定其他 Markdown 文件。研究记录、对局明细、二进制和外部权重都不随仓库分发。

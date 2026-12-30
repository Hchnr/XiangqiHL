# XiangqiHL · v0.0.2

M0 提供可撤销的 C++20 象棋棋盘、独立 Python 裁判、UCI 客户端、确定性棋谱回放和验收套件。还没有本项目的搜索选手。棋规、历史约束和与外库的差异见 [rules/README.md](rules/README.md)。

## 在四个工作节点复跑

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

```bash
py="$HOME/.cache/xiangqihl/m0/venv/bin/python"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$py"
cmake --build build -j2
ctest --test-dir build -V
PYTHONPATH=build "$py" -m tests.differential --positions 10000 --seed 1733
```

仅用标准库就能录制和回放。坐标从红方左下角 a0 到右上角 i9，马、象用 N、B，红先用 w。pyffish 的纵坐标为 1 至 10，只有外部测试适配层做转换。回放逐步比对状态摘要、最终 FEN 和裁决，不包含搜索或时钟。

```bash
tmpdir=$(mktemp -d)
python3 -m arena.replay "$tmpdir/mate.json" --fen '4k4/9/4N4/9/9/C8/1r7/9/9/3K5 w - - 0 1' --moves a4e4
python3 -m arena.replay "$tmpdir/mate.json"
```

只构建静态 C++ 库可用 `-DXQ_PYTHON=OFF`。协议层目前支持固定节点测试，赛钟、批量配对和搜索性能属于后续里程碑。

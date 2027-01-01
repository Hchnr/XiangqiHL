#!/usr/bin/env bash
# Full Linux/x86-64 M0 acceptance. No network, no strength games.
set -euo pipefail
cd "$(dirname "$0")/.."
base=${XQ:-"$HOME/.cache/xiangqihl/m0"}
python=${PYTHON:-"$base/venv/bin/python"}
build=${BUILD_DIR:-"$PWD/build/dev"}
pk=${PIKAFISH_DIR:-"$base/pk"}
out=${1:-"$base/accept-$(date -u +%Y%m%dT%H%M%SZ)-$(hostname)"}
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(realpath "$out")
echo "Results in $out"
exec > >(tee "$out/accept.log") 2>&1
date -u
hostname
"$python" --version
"$python" -c 'import pybind11,pyffish; print("pybind11",pybind11.__version__,"pyffish",pyffish.version())'
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DXQ_PYTHON=ON -DPython_EXECUTABLE="$python"
cmake --build "$build" --parallel 2
export PYTHONPATH="$build"
export PYTHONDONTWRITEBYTECODE=1
sha256sum CMakeLists.txt requirements-m0.txt rules/*.{cpp,hpp} arena/*.py tests/*.{py,tsv,sh} > "$out/source.sha256"
sha256sum "$build"/xq_native*.so > "$out/build.sha256"
ctest --test-dir "$build" -V --output-on-failure
"$python" -m tests.pikafish "$pk" "$out" | tee "$out/pikafish.json"
"$python" -m arena.replay "$out/sample.json"
"$python" -m tests.differential --positions 10000 --seed 20261230 --save "$out/paths.json" | tee "$out/differential.json"
sha256sum --check --quiet "$out/source.sha256"
sha256sum --check --quiet "$out/build.sha256"
echo "PASS M0 v0.0.2"
date -u

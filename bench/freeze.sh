#!/usr/bin/env bash
# From the repository root, on the single publishing node.
set -euo pipefail
dest=$1
M=${M:-"$HOME/.cache/xiangqihl/m1"}
XQ=${XQ:-"$HOME/.cache/xiangqihl/m0"}
mkdir "$dest"
tar -cf - CMakeLists.txt requirements-m0.txt engine/*.cpp engine/*.hpp rules/*.{cpp,hpp} tests/*.{py,tsv,sh} arena/*.py bench/*.{sh,py} build/b0 build/xq_native*.so | tar -C "$dest" -xf -
mkdir "$dest"/{pk,pools}
(cd "$M" && sha256sum -c --quiet openings.sha256)
cp "$M"/pools/{train,dev}.jsonl "$dest/pools"
cp "$XQ"/pk/{Pikafish-Linux-x86-64-universal,pikafish.nnue} "$dest/pk"
cd "$dest"
sha256sum CMakeLists.txt requirements-m0.txt engine/* rules/* tests/* arena/* bench/* build/* pools/* pk/* >freeze.sha256
sha256sum freeze.sha256

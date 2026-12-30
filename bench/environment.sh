# Source from the verified node-local copy
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/build"
export PK="$PWD/pk"
export XQ=${XQ:-"$HOME/.cache/xiangqihl/m0"}
export M=${M:-"$HOME/.cache/xiangqihl/m1"}
py="$XQ/venv/bin/python"
sha256sum -c --quiet freeze.sha256

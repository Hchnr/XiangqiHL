#!/usr/bin/env bash
# Run on both machines in verified, node-local copies, passing 0 and 1.
set -euo pipefail
: "${H:?shared result folder}" "${B0:?frozen M1 executable}" "${PK:?Pikafish folder}"
part=${1:?part}
[[ "$part" = 0 || "$part" = 1 ]]
python=${PYTHON:-python3}
export PYTHONPATH="$PWD/build${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
unset PYTHONOPTIMIZE
waitfile() {
    for ((tick=0;tick<1200;tick++)); do
        if [[ -s "$1" ]]; then return; fi
        sleep 1
    done
    echo "Timed out waiting for $1" >&2
    exit 1
}
waitfile "$H/audit.json"
"$python" - "$H" <<'PY'
import json,sys
from pathlib import Path
h=Path(sys.argv[1])
a=json.loads((h/"audit.json").read_bytes())
assert len(a["rounds"])==100 and a["games"]==16000
assert a["winner"]==json.loads((h/"series/winner.json").read_bytes())["id"]
PY
for stage in smoke pre confirm ablate ladder; do
    if [[ "$stage" = confirm ]]; then
        waitfile "$H/pre.json"
        if ! "$python" -c 'import sys,json;sys.exit(json.load(open(sys.argv[1]))["pre"]["score"]<=.5)' "$H/pre.json"; then
            echo "Preselection did not clear 50%, omitting confirmation"
            continue
        fi
    fi
    date -u
    "$python" -u -m bench.confirm "$H" run "$stage" --part "$part" --jobs "${JOBS:-44}"
    if [[ "$part" = 0 ]]; then
        waitfile "$H/$stage.1.gz"
        "$python" -u -m bench.confirm "$H" summary "$stage"
    fi
done
date -u

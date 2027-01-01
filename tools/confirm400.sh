#!/usr/bin/env bash
# Fourth-batch confirmation (hl400 R301-R400). Run from the repository root on
# both compute nodes, passing 0 and 1. Waits for the series audit, binds the
# winner and the derived control, then plays smoke/pre/confirm/ablate on the
# 10 s + 0.1 s clock and the external Pikafish stages. Outputs stay under
# "$L/confirm400/".
set -euo pipefail
: "${L:?archive root}" "${H:?hl100 root}" "${PK:?pinned Pikafish directory}" "${PYTHON:?python}"
part=${1:?part 0 or 1}
[[ "$part" = 0 || "$part" = 1 ]]
# The module must live outside the frozen directories (deep/ hl/ learn/ arena/
# bench/). Default: a new tools/ directory at the repository root.
module=${CONFIRM400:-"$PWD/tools/confirm400.py"}
export PYTHONPATH="$PWD:$PWD/build/6:$H/py312${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
out="$L/confirm400"
wait_file() {
    local ticks=$(( ${WAIT_SECONDS:-3600} / 3 ))
    for ((tick = 0; tick < ticks; tick++)); do
        [[ -s "$1" ]] && return 0
        sleep 3
    done
    echo "Timed out waiting for $1" >&2
    exit 1
}
run_stage() {
    date -u
    "$PYTHON" -u "$module" "$L" run "$1" --part "$part" --jobs "${JOBS:-44}"
    if [[ "$part" = 0 ]]; then
        wait_file "$out/$1.1.gz"
        "$PYTHON" -u "$module" "$L" summary "$1"
    fi
    wait_file "$out/$1.json"
}
wait_file "$L/series/winner.json"
wait_file "$L/audit.json"
"$PYTHON" -u "$module" "$L" bind
for stage in smoke pre; do
    run_stage "$stage"
done
if "$PYTHON" -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["pre"]["score"] <= .5)' "$out/pre.json"; then
    for stage in confirm ablate; do
        run_stage "$stage"
    done
else
    echo "Pre score did not clear 50%, omitting confirmation and ablation" >&2
fi
for stage in target294 target ladder294 ladder; do
    run_stage "$stage"
done
if [[ "$part" = 0 ]]; then
    "$PYTHON" -u "$module" "$L" audit --jobs "${JOBS:-44}"
    "$PYTHON" -u "$module" "$L" report
fi
date -u

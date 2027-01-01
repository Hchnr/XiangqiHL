#!/usr/bin/env bash
# A new run never reuses existing shards. See README for the two-host protocol.
set -euo pipefail
cd "$(dirname "$0")/.."
export XQ=${XQ:-"$HOME/.cache/xiangqihl/m0"}
export M=${M:-"$HOME/.cache/xiangqihl/m1"}
export BUILD_DIR=${BUILD_DIR:-"$PWD/build/dev"}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$BUILD_DIR"
unset PYTHONOPTIMIZE
py="$XQ/venv/bin/python"
case "${1:-verify}" in
verify)
  ctest --test-dir "$BUILD_DIR" --output-on-failure
  # The frozen verifier checks build/b0 relative to its working directory.
  tmp=$(mktemp -d)
  trap 'rm -f "$tmp/build"; rmdir "$tmp"' EXIT
  ln -s "$(realpath "$BUILD_DIR")" "$tmp/build"
  export PYTHONPATH="$PWD:$tmp/build"
  M=$(realpath "$M")
  py=$(realpath -s "$py")
  (cd "$tmp" && "$py" -m bench.verify "$M")
  ;;
prepare)
  mkdir "$M"
  bash tests/accept_m0.sh "$M/regression2"
  cp "$M/regression2/accept.log" "$M/regression2.log"
  "$py" -m tests.deep "$XQ/pk" "$M/regression2/paths.json" > "$M/deep.jsonl"
  "$py" -m bench.openings "$M/pools"
  (cd "$M" && sha256sum pools/* > openings.sha256)
  bash bench/freeze.sh "$M/release"
  ;;
curve|play)
  mode=$1
  tmp=$(mktemp -d)
  cp -r "$M/release/." "$tmp/"
  cd "$tmp"
  source bench/environment.sh
  if [[ "$mode" = curve ]]; then
    [[ "$2" = 2 || "$2" = 3 ]]
    (set -C; "$py" -m bench.curve > "$M/curve$2.jsonl")
    exit
  fi
  jobs=${JOBS:-32}
  for entry in smoke:smoke pilot:pilot2 ladder:ladder2 timed:timed2 rest:rest2; do
    kind=${entry%:*}
    run=$M/${entry#*:}
    "$py" -m bench.batch "$kind" "$run" 1 --register
    "$py" -m bench.batch "$kind" "$run" "$jobs" | tee "$run.log"
    "$py" -m bench.check "$run" "$jobs" | tee "$run.check"
    if [[ "$kind" = pilot ]]; then
      "$py" -m bench.pilot > "$M/themes.log"
      "$py" -m bench.report "$M" --themes > "$M/themes.json"
    fi
  done
  if "$py" -c 'import sys,json; report=json.load(open(sys.argv[1]))["report"]; sys.exit(not all(report[t]["score"]==0 for t in ("10000","100000")))' "$M/ladder2/pass.json"; then
    "$py" -m bench.lower > "$M/lower.check"
  fi
  "$py" -m bench.report "$M" > "$M/summary.json"
  "$py" -m bench.verify "$M"
  ;;
*) echo 'usage: tests/accept_m1.sh {verify|prepare|curve 2|curve 3|play}' >&2; exit 2 ;;
esac

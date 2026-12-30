#!/usr/bin/env bash
# Start both shards after freezing the binaries. They wait for the second-host audit.
set -euo pipefail
: "${J:?shared v5 results}" "${R096_BINARY:?original executable}" "${PK:?pinned Pikafish directory}"
part=${1:?part}
[[ "$part" = 0 || "$part" = 1 ]]
export PYTHONPATH="$PWD/build${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1
unset PYTHONOPTIMIZE
py=${PYTHON:-python3}
for ((n=0;n<1800;n++));do [[ -s "$J/audit.json" ]] && break; sleep 1; done
"$py" - "$J" <<'PY'
import json,sys
from pathlib import Path
from bench.archive import digest
from hl.layout import variant_id
j=Path(sys.argv[1])
a=json.loads((j/'audit.json').read_bytes())
w=json.loads((j/'series/winner.json').read_bytes())
assert a['games']==16000 and len(a['rounds'])==100 and a['winner']==w['id']
assert a['rounds'][w['id']-101]['sha']==variant_id(w['v'])
for name,sha in json.loads((j/'series/config.json').read_bytes())['inputs'].items():
    assert digest(Path(name))==sha,name
PY
date -u
"$py" -u -m bench.confirm "$J" run smoke pre confirm ablate ladder baseline --part "$part" --jobs "${JOBS:-44}"
date -u

# R201–R300 experiment recovery

The fixed parent is R196. The 4,096 training games and their cross-host
verification manifests must exist before extracting tensors and fitting a
catalog. Keep the original archives and failed logs. `deep.training fit`
verifies source-game coverage and the tensor manifest; a game may have no
eligible training rows. The catalog records that count.

Run from the repository root using the frozen extension and learning
dependencies. The paths below follow the handover's shared-cache layout.

```sh
export CACHE=/share-mixed/project/eai_pwm/home/hcr/.cache/xiangqihl
export L="$CACHE/hl300" H="$CACHE/hl100"
export PYTHON="$CACHE/m0/venv/bin/python"
export PYTHONPATH="$PWD/build/6:$H/py312" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LEDGER="$PWD/plans/v0.0.1_kickoff/eval_record_v1_20161230.md"
"$PYTHON" -m deep.series "$L/series" --ledger "$LEDGER" --workers 80
```

Only one process may write the series and ledger. The writer locks the series,
freezes its input digests, and publishes a round only after both 40-pair shards
are complete. On restart it validates the archived proposals, shards, scores,
and decisions before continuing. Incomplete or identical proposals remain in
the attempt archive. Do not replace or edit an existing archive to resume.

On the other designated computation node, use the same frozen source and an
extension with the same digest, then run:

```sh
"$PYTHON" -m deep.audit "$L" --workers 80
```

The audit replays the searches and checks the results with the independent
referee. `audit.json` is written only after all 100 rounds and the winner have
been checked. An interrupted audit can be restarted; replay does not add games
to the results. The round table is provisional until this audit succeeds.

Each valid round uses 64 swapped pairs against its current parent and 16
against unchanged R196, at 2,000 nodes per side per move. Retention requires
54.6875% and 43.75%, respectively. A duplicate model or an attempt with no
changed parent-match moves is not a valid round. After the 100 rounds, complete
the independent timed confirmation and external calibration specified in the
handover before drawing a release conclusion.

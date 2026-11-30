#!/bin/bash
# Phase 8 sweep (docs/field3.md §4): R, D, DT, DB x 3 seeds; DTB only if DT and DB both beat D
set -uo pipefail
PY=.venv/bin/python
$PY -m leafdx.field.phase8 reference
for method in D DT DB; do
  for seed in 0 1 2; do
    $PY -m leafdx.field.phase8 run --method $method --seed $seed
  done
done
if $PY - <<'PYEOF'
import json, glob, numpy as np, sys
def mean(m):
    return np.mean([json.load(open(f))["metrics"]["selection_tta"] for f in glob.glob(f"results/p8_{m}/seed*/metrics.json")])
d, dt, db = mean("D"), mean("DT"), mean("DB")
print("mean selection (TTA): D", d, "DT", dt, "DB", db)
sys.exit(0 if (dt > d and db > d) else 1)
PYEOF
then
  for seed in 0 1 2; do $PY -m leafdx.field.phase8 run --method DTB --seed $seed; done
else
  echo "DTB not run: condition not met"
fi
$PY -m leafdx.field.phase8 diagnose
$PY -m leafdx.field.phase8 report
echo FINISHED

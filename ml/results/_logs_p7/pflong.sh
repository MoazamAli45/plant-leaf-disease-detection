#!/usr/bin/env bash
# PF-long for EfficientNetB0: its PF condition was met (best epoch >= 13 in seeds 1 and 2;
# docs/field2.md §4). Then the finishing steps.
set -uo pipefail
PY=.venv/bin/python
while pgrep -f "_logs_p7/sweep.sh" >/dev/null; do sleep 30; done
for seed in 0 1 2; do
  $PY -m leafdx.field.phase7 run --model p3_efficientnet_b0 --method PF-long --seed $seed
done
$PY -m leafdx.field.phase7 add-cds
$PY -m leafdx.field.phase7 diagnose
$PY -m leafdx.field.phase7 report
echo FINISHED

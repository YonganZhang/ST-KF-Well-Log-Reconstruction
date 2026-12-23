#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
export RV2_TARGETS=paper CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" source_check.py
"$PY" -u summarize.py --include-lgb >summary.log 2>&1
"$PY" -u verify.py >verify.log 2>&1
sha256sum inputs/*.npz >inputs.sha256
sha256sum pred/*.npz >pred.sha256
sha256sum *.py *.sh *.csv *.json >outputs.sha256
cat verify.log
head -10 summary.log

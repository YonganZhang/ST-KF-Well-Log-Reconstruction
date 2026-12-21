#!/usr/bin/env bash
# 泛化实验（NPHI/PEF）冻结后一次性盲测：零训练推理（含三测试集）→ 逐运行评测 → 汇总。
# 前置：reports/other_targets/FROZEN.md 已提交。用法: bash scripts/run_ot_frozen.sh <gpu>
set -euo pipefail
cd "$(dirname "$0")/.."
export RV2_TARGETS=nphi_pef CUDA_VISIBLE_DEVICES=${1:-4}
git log --oneline -- reports/other_targets/FROZEN.md | grep -q . || { echo "FROZEN.md 未提交"; exit 1; }
FZ="Frozen configuration blind test evaluation"
ROLES=val,id_test,spatial_blind,official_hidden
PY=.venv/bin/python
for s in 0 1 2 3 4; do
  $PY scripts/infer_val_variant.py ot_stkf_s$s ot_stkf_m14_s$s x_despike=True br_clean=True head.shrink=firm head.irls=True --roles $ROLES --frozen "$FZ"
  for m in transformer saits bigru; do
    $PY scripts/infer_val_variant.py ot_${m}_s$s ot_${m}_frz_s$s --roles $ROLES --frozen "$FZ"
  done
done
first=1
for r in runs/ot_stkf_m14_s? runs/ot_transformer_frz_s? runs/ot_saits_frz_s? runs/ot_bigru_frz_s?; do
  if [ $first = 1 ]; then $PY scripts/evaluate.py $r --out part_ot_$(basename $r).csv; first=0
  else $PY scripts/evaluate.py $r --out part_ot_$(basename $r).csv --no-linear; fi
done
$PY scripts/summarize_ot.py
echo OT_FROZEN_DONE

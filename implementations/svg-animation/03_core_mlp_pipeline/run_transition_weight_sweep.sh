#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p ../outputs/logs

# Usage:
#   bash run_transition_weight_sweep.sh
#   CUDA_VISIBLE_DEVICES=1 bash run_transition_weight_sweep.sh
# Optional env overrides:
#   EXPS="smoke campfire" N_ITERS=3000 INTER_DIM=128 MASK=1 bash run_transition_weight_sweep.sh

EXPS_STR=${EXPS:-"smoke campfire balloon"}
N_ITERS=${N_ITERS:-3000}
INTER_DIM=${INTER_DIM:-128}
LR=${LR:-0.002}
LR_FINAL=${LR_FINAL:-0.0008}
MASK=${MASK:-1}
TRANS_VALUES_STR=${TRANS_VALUES:-"100 500 1000"}

read -r -a EXPS <<< "$EXPS_STR"
read -r -a TRANS_VALUES <<< "$TRANS_VALUES_STR"

for exp in "${EXPS[@]}"; do
  for tw in "${TRANS_VALUES[@]}"; do
    tag="${exp}_mlp_trans${tw}_n${N_ITERS}"
    if [[ "$MASK" == "1" ]]; then
      tag="${tag}_masked"
    fi

    echo ""
    echo "============================================"
    echo "START: ${tag}  $(date)"
    echo "============================================"

    cmd=(conda run -n svg_smoke python train_mlp_pipeline.py
      --exp "$exp"
      --inter_dim "$INTER_DIM"
      --n_iters "$N_ITERS"
      --lr "$LR"
      --lr_final "$LR_FINAL"
      --trans_w "$tw"
    )

    if [[ "$MASK" == "1" ]]; then
      cmd+=(--mask)
    fi

    "${cmd[@]}" 2>&1 | tee "../outputs/logs/${tag}.log"

    echo "DONE:  ${tag}  $(date)"
  done
done

echo ""
echo "=== transition sweep 완료 ==="

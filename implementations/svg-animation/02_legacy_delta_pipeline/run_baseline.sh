#!/bin/bash
set -o pipefail
cd "$(dirname "$0")"
mkdir -p ../outputs/logs
EXPS=(smoke campfire balloon)

for exp in "${EXPS[@]}"; do
    tag="${exp}_flat_baseline_v2"
    echo ""
    echo "============================================"
    echo "START: ${tag}  $(date)"
    echo "============================================"
    conda run -n svg_smoke python train_delta_pipeline.py \
        --exp "$exp" \
        --delta_mode flat \
        --vmc_mode off \
        2>&1 | tee "../outputs/logs/${tag}.log"
    echo "DONE:  ${tag}  $(date)"
done

echo ""
echo "=== 전체 완료 ==="

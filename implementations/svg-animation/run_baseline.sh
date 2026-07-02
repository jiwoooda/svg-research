#!/bin/bash
set -o pipefail
cd /mnt/8TB_1/JIU/projects/svg_smoke
EXPS=(smoke campfire balloon)

for exp in "${EXPS[@]}"; do
    tag="${exp}_flat_baseline_v2"
    echo ""
    echo "============================================"
    echo "START: ${tag}  $(date)"
    echo "============================================"
    conda run -n svg_smoke python train_delta.py \
        --exp "$exp" \
        --delta_mode flat \
        --vmc_mode off \
        2>&1 | tee "outputs/logs/${tag}.log"
    echo "DONE:  ${tag}  $(date)"
done

echo ""
echo "=== 전체 완료 ==="

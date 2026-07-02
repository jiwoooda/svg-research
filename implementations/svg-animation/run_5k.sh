#!/bin/bash
# pure baseline (마스킹 없음) — 5000 iterations
cd /mnt/8TB_1/JIU/projects/svg_smoke
for exp in smoke campfire balloon; do
    tag="${exp}_flat_5k"
    echo ""; echo "=== START: $tag  $(date) ==="
    conda run -n svg_smoke env CUDA_VISIBLE_DEVICES=1 python train_delta.py \
        --exp "$exp" --delta_mode flat --vmc_mode off --n_iters 5000 \
        2>&1 | tee "outputs/logs/${tag}.log"
    echo "=== DONE:  $tag  $(date) ==="
done
echo "=== 전체 완료 ==="

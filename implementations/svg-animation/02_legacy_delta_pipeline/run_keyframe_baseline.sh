#!/bin/bash
# CSS Keyframe (group delta) baseline — 3 experiments, 1000 iters, GPU 0
cd "$(dirname "$0")"
mkdir -p ../outputs/logs

for exp in smoke campfire balloon; do
    tag="${exp}_kf4_initzeros"
    echo ""; echo "=== START: $tag  $(date) ==="
    conda run -n svg_smoke env CUDA_VISIBLE_DEVICES=0 python train_delta_pipeline.py \
        --exp "$exp" --keyframe --n_keyframes 4 --vmc_mode off \
        2>&1 | tee "../outputs/logs/${tag}.log"
    echo "=== DONE:  $tag  $(date) ==="
done
echo "=== 전체 완료 ==="

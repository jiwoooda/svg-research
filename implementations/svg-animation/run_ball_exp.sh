#!/bin/bash
set -o pipefail
cd /mnt/8TB_1/JIU/projects/svg_smoke
conda run -n svg_smoke python ball_sds_experiment.py \
    2>&1 | tee outputs/logs/ball_sds_experiment.log

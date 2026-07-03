#!/bin/bash
set -o pipefail
cd "$(dirname "$0")"
mkdir -p ../outputs/logs
conda run -n svg_smoke python ball_direction_experiment.py \
    2>&1 | tee ../outputs/logs/ball_direction_experiment.log

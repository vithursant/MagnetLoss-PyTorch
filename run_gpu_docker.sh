#!/usr/bin/env bash
# Usage: ./run_gpu_docker.sh <image> [extra magnet_loss_test.py args]
image=${1:-magnetloss}
shift || true
docker run --rm -it --gpus all -v "$(pwd)/data:/workspace/MagnetLoss/data" -v "$(pwd)/runs:/workspace/MagnetLoss/runs" \
    "$image" python magnet_loss_test.py --mnist "$@"

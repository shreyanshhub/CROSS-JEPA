#!/bin/bash
set -eu
g=$1; shift
docker run --rm --user "$(id -u):$(id -g)" --gpus "device=$g" --ipc=host \
 -e CUDA_CACHE_PATH=/tmp/cuda -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
 -e OPENBLAS_NUM_THREADS=8 -e OMP_NUM_THREADS=8 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
 -e PYTHONPATH=/workspace/third_party/ijepa:/workspace \
 -v "$PWD:/workspace" \
 \
 -v "$PWD/alternate:/alt:ro" -w /workspace cross-jepa:1 python -m "$@"

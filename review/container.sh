#!/bin/bash
set -eu
gpu=$1
shift
opts=()
if [ "$gpu" != cpu ]; then opts+=(--gpus "device=$gpu"); fi
if [ "$1" = review.archive_cross ]; then opts+=(-v "$HOME/SCORE_JEPA_v2_rank:/archive:ro"); fi
docker run --rm --network none --user "$(id -u):$(id -g)" --ipc=host "${opts[@]}" \
 -e OPENBLAS_NUM_THREADS=3 -e OMP_NUM_THREADS=3 -e MKL_NUM_THREADS=3 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
 -e PYTHONPATH=/workspace:/workspace/third_party/ijepa \
 -e PREFIXES -e REQUEST_CLASS -e VARIANT -v "$HOME/nack_complaint_adaptation/data/imagenet-r:/ood:ro" \
 -v "$PWD:/workspace" -v "$HOME/cpt-jepa:/base:ro" -v "$HOME/cpt-jepa/data:/workspace/data:ro" \
 -v "$HOME/cpt-jepa/third_party/ijepa:/workspace/third_party/ijepa:ro" \
 -v "$HOME/cpt-jepa/artifacts/checkpoints/pristine:/workspace/artifacts/checkpoints/pristine:ro" \
 -v "$HOME/cpt-jepa/results/benchmark_protocol:/workspace/results/benchmark_protocol:ro" \
 -w /workspace cpt-jepa:0.1 python -m "$@"

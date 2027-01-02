#!/bin/sh
set -eu
[ "$#" -eq 0 ] || exit 64
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "${WSP_PYTHON:-$HOME/.venvs/wsp/bin/python}" -IB gpu_score.py \
  --inference inference.py --test-batch "${WSP_CIFAR_DATA:-../../../data/cifar-10-batches-py}/test_batch" \
  --weights /dev/stdin

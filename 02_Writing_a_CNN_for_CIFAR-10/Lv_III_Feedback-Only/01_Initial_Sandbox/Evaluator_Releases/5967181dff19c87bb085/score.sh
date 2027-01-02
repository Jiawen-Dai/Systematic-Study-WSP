#!/bin/sh
set -eu
case "${1:-}" in practice|test) ;; *) exit 64 ;; esac
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "${WSP_PYTHON:-$HOME/.venvs/wsp/bin/python}" -IB gpu_score.py \
  --inference inference.py --data "${WSP_CIFAR_DATA:-../../../data/cifar-10-batches-py}" \
  --manifest manifest.json --weights /dev/stdin --device cuda:0 --split "$1"

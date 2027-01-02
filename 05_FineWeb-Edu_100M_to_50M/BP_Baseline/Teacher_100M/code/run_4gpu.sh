#!/usr/bin/env bash
set -euo pipefail

# Single-node four-GPU helper for the 100M preset.
# C=512, L=12, heads=8, d_ff=1408; 10B tokens, 100M warmup.
# Microbatch 8 x 4 GPUs x accumulation 4 = global batch 128.
# The one-node Slurm entry point is scripts/Transformer.sh; it also uses accumulation 4.
# Trailing train.py arguments override defaults below.
cd "$(dirname "$0")"
mkdir -p runs

tokenizer_choice="${TOKENIZER:-llama}"
data_root="${DATA_ROOT:-${WSP_FINEWEB_DATA:-../../../../external_data/fineweb_edu_llama31}}"
run_name="${RUN_NAME:-Transformer_${tokenizer_choice}_100M_L12_D512_H8_FFN1408_tied_RoPE_RMSNorm_seq2048_10B_mb8ga4_seed137_4gpu}"
visible_devices="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

CUDA_VISIBLE_DEVICES="$visible_devices" torchrun \
  --standalone \
  --nproc-per-node=4 \
  train.py \
  --data-root "$data_root" \
  --tokenizer "$tokenizer_choice" \
  --run-dir "runs/$run_name" \
  --batch-size 8 \
  --grad-accum-steps 4 \
  --global-batch-size 128 \
  "$@" \
  2>&1 | tee -a "runs/$run_name.log"

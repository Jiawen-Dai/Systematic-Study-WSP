#!/usr/bin/env bash
#SBATCH --job-name=Transformer_100M_GB128
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --export=ALL

set -euo pipefail

# Slurm: match AttractorV1Trig.sh / AttractorV2Trig.sh, 1 node x 4 GPUs.
# Activate your training environment, then submit from the Transformer-Text_100 project root:
#   sbatch scripts/Transformer.sh [train.py arguments]
# First check the activated environment on the login node:
#   python scripts/check_env.py --check-data [train.py arguments]
# Add Slurm options (e.g. --partition) before the script path if needed.
# In an existing allocation, run once: bash scripts/Transformer.sh
# This launcher starts srun itself. Global batch = 1 x 4 x 8 x 4 = 128.
# Trailing train.py arguments override the explicit defaults below.

profile="Transformer_100M_GB128"

if [[ -z "${SLURM_JOB_ID:-}" || -z "${SLURM_JOB_NODELIST:-}" ]]; then
  printf 'A Slurm allocation of 1 node with 4 GPUs is required. Submit with sbatch from the project root after activating your environment.\n' >&2
  exit 2
fi
case "${SLURM_STEP_ID:-}" in
  ""|batch|extern) ;;
  *)
    printf 'Run this launcher once directly inside the allocation; it starts srun itself.\n' >&2
    exit 2
    ;;
esac

node_list="$(scontrol show hostnames "$SLURM_JOB_NODELIST")"
mapfile -t allocated_nodes <<< "$node_list"
if [[ "${#allocated_nodes[@]}" -ne 1 || -z "${allocated_nodes[0]}" ]]; then
  printf 'Expected exactly 1 allocated node; received: %s\n' "$SLURM_JOB_NODELIST" >&2
  exit 2
fi

# sbatch copies scripts into its spool directory; resolve the shared project
# from the submission directory in that case.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${TRANSFORMER_PROJECT_DIR:-}" ]]; then
  project_dir="$TRANSFORMER_PROJECT_DIR"
elif [[ -f "$script_dir/../train.py" ]]; then
  project_dir="$script_dir/.."
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/train.py" ]]; then
  project_dir="$SLURM_SUBMIT_DIR"
else
  printf 'Cannot locate train.py. Submit from the project root, or export TRANSFORMER_PROJECT_DIR.\n' >&2
  exit 2
fi
cd -- "$project_dir"
if [[ ! -f train.py ]]; then
  printf 'No train.py in %s\n' "$PWD" >&2
  exit 2
fi
export TRANSFORMER_PROJECT_DIR="$PWD"

# Resolve the activated environment once, for the allocated node on the shared filesystem.
export TRANSFORMER_PYTHON
TRANSFORMER_PYTHON="$(python -c 'import sys; print(sys.executable)')"
export MASTER_ADDR="${allocated_nodes[0]}"
export MASTER_PORT="${TRANSFORMER_MASTER_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"
# All ranks receive one run directory, generated before srun starts.
export TRANSFORMER_RUN_DIR="${TRANSFORMER_RUN_DIR:-runs/${profile}_job${SLURM_JOB_ID}_$(date +%Y%m%d_%H%M%S)_$$}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${TRANSFORMER_OMP_NUM_THREADS:-1}"

printf 'Slurm launch | nodes=%s | GPUs=1x4 | master=%s:%s | python=%s\n' \
  "${allocated_nodes[0]}" "$MASTER_ADDR" "$MASTER_PORT" "$TRANSFORMER_PYTHON"

exec srun \
  --nodes=1 \
  --ntasks=1 \
  --ntasks-per-node=1 \
  --gres=gpu:4 \
  --cpus-per-task=80 \
  --cpu-bind=none \
  --gpu-bind=none \
  --kill-on-bad-exit=1 \
  --export=ALL \
  bash -c '
    set -euo pipefail
    cd -- "$TRANSFORMER_PROJECT_DIR"
    "$TRANSFORMER_PYTHON" scripts/check_env.py --require-gpus 4 --check-data "$@"
    exec "$TRANSFORMER_PYTHON" -m torch.distributed.run \
      --nnodes=1 \
      --nproc-per-node=4 \
      --node-rank="$SLURM_PROCID" \
      --master-addr="$MASTER_ADDR" \
      --master-port="$MASTER_PORT" \
      --max-restarts=0 \
      train.py "$@"
  ' training-worker \
      --run-dir "$TRANSFORMER_RUN_DIR" \
      --data-root "${WSP_FINEWEB_DATA:-../../../../external_data/fineweb_edu_llama31}" \
      --tokenizer llama \
      --sequence-length 2048 \
      --batch-size 8 \
      --global-batch-size 128 \
      --grad-accum-steps 4 \
      --eval-batch-size 4 \
      --num-workers 4 \
      --train-samples 2000000000 \
      --max-eval-samples 256 \
      --d-model 512 \
      --num-layers 12 \
      --num-heads 8 \
      --d-ff 1408 \
      --linear-bias false \
      --rope-base 10000 \
      --rms-eps 1e-6 \
      --tie-word-embeddings true \
      --embedding-dropout 0.0 \
      --attention-dropout 0.0 \
      --residual-dropout 0.0 \
      --initializer-range 0.02 \
      --max-tokens 10000000000 \
      --warmup-tokens 100000000 \
      --learning-rate 3e-4 \
      --min-learning-rate 3e-5 \
      --weight-decay 0.005 \
      --beta1 0.9 \
      --beta2 0.95 \
      --clip-grad-norm 1.0 \
      --fused-adamw false \
      --seed 137 \
      --deterministic false \
      --device cuda \
      --amp true \
      --amp-dtype bf16 \
      --allow-tf32 true \
      --compile true \
      --compile-mode default \
      --ddp-timeout-minutes 30 \
      --log-every-steps 20 \
      --eval-every-tokens 500000000 \
      --save-every-tokens 1000000000 \
      "$@"

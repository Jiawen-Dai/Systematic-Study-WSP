#!/usr/bin/env bash
# From-scratch BP baseline on one H100. Pass --output NEW_RUN_DIR.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
data="${WSP_CIFAR_DATA:-$here/../../../Shared_Data/cifar-10-batches-py}"
exec "${WSP_PYTHON:-python3}" -B "$here/train_cifar10_vit.py" \
    --data "$data" "$@"

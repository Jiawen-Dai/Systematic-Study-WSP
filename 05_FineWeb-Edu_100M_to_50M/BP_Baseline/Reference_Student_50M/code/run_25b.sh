#!/usr/bin/env bash
set -euo pipefail
# Compatibility alias only; the active preset and budget are in run_4gpu.sh.
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_4gpu.sh" "$@"
